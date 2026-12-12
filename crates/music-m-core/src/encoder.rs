//! SpectroStream encoder on the CPU: 48 kHz stereo in, 12 RVQ codes per
//! 40 ms frame out, streaming. Matches the MLX `layer()` path: code frame t
//! needs audio up to sample 1920 t + 2400, so it comes out one push later.

use crate::codec::{CausalConv, Conv, Frame, add, elu, pointwise};
use crate::store::Store;
use anyhow::{Result, anyhow};
use std::borrow::Cow;

/// STFT geometry, exported so an offloaded STFT produces frames the encoder
/// accepts without the caller hard-coding them.
pub const STFT_N: usize = 960;
pub const STFT_HOP: usize = 480;
pub const STFT_BINS: usize = 480;

const N_FFT: usize = STFT_N;
const HOP: usize = STFT_HOP;
const BINS: usize = STFT_BINS;

/// Time and frequency strides of encoder_0..encoder_6.
const STRIDES: [(usize, usize); 7] = [(1, 2), (1, 2), (1, 3), (1, 2), (1, 2), (2, 2), (2, 1)];

/// A downsampling residual block: elu → 3x3 conv → elu → strided conv,
/// plus a shortcut of average pooling and a 1x1 conv when channels change.
struct DownBlock<'a> {
    conv: CausalConv<'a>,
    down: CausalConv<'a>,
    shortcut: Option<Conv<'a>>,
    st: usize,
    sf: usize,
    pool: Vec<Frame>,
}

impl<'a> DownBlock<'a> {
    fn load(s: &'a Store, d: &str, name: &str, st: usize, sf: usize) -> Result<Self> {
        let prefix = format!("{d}/{name}/conv2d_");
        let down = s
            .names()
            .find(|n| n.starts_with(&prefix) && n.contains("_a/conv/kernel"))
            .cloned()
            .ok_or_else(|| anyhow!("missing strided conv of {name}"))?;
        let sc = format!("{d}/{name}/shortcut_layer/conv1x1/conv");
        Ok(Self {
            conv: CausalConv::strided(Conv::load(s, &format!("{d}/{name}/conv2d_3x3/conv"))?, 1, 1),
            down: CausalConv::strided(Conv::load(s, down.trim_end_matches("/kernel"))?, st, sf),
            shortcut: if s.contains(&format!("{sc}/kernel")) {
                Some(Conv::load(s, &sc)?)
            } else {
                None
            },
            st,
            sf,
            pool: Vec::new(),
        })
    }

    fn step(&mut self, x: &[Frame]) -> Vec<Frame> {
        let h = self.conv.step(&elu(x));
        let mut y = self.down.step(&elu(&h));
        // Shortcut: average over st x sf cells (time blocks start at frame 0).
        let mut sc = Vec::new();
        for fr in x {
            self.pool.push(fr.clone());
            if self.pool.len() < self.st {
                continue;
            }
            let fout = fr.f / self.sf;
            let mut p = Frame::zeros(fout, fr.c);
            let n = (self.st * self.sf) as f32;
            for t in &self.pool {
                for f in 0..fr.f {
                    let o = (f / self.sf) * fr.c;
                    for (a, b) in p.v[o..o + fr.c].iter_mut().zip(t.at(f)) {
                        *a += b;
                    }
                }
            }
            p.v.iter_mut().for_each(|v| *v /= n);
            sc.push(p);
            self.pool.clear();
        }
        let sc = match &self.shortcut {
            Some(c) => pointwise(c, &sc),
            None => sc,
        };
        add(&mut y, &sc);
        y
    }
}

/// A stride-1 residual block (the bottleneck): elu → 3x3 → elu → 3x3, plus x.
struct Bottleneck<'a> {
    a: CausalConv<'a>,
    b: CausalConv<'a>,
}

/// One stereo half of the front blocks (weights shared, state separate).
struct Half<'a> {
    first: CausalConv<'a>,
    blocks: Vec<DownBlock<'a>>,
}

pub struct Encoder<'a> {
    halves: [Half<'a>; 2],
    block6: DownBlock<'a>,
    bottleneck: Bottleneck<'a>,
    last: Conv<'a>,
    b1: Conv<'a>,
    b2: Conv<'a>,
    rvq: Cow<'a, [f32]>,
    rvq_norms: Vec<f32>,
    levels: usize,
    window: Vec<f64>,
    cos: Vec<f64>,
    sin: Vec<f64>,
    /// Interleaved stereo samples not yet framed (starts at a hop boundary).
    buf: Vec<f32>,
    pushed: usize,
}

impl<'a> Encoder<'a> {
    /// `prefix` holds `encoder/...` and `quantizer/embedding`; `levels` RVQ levels out.
    pub fn load(s: &'a Store, prefix: &str, levels: usize) -> Result<Self> {
        let d = format!("{prefix}encoder");
        let half = || -> Result<Half<'a>> {
            Ok(Half {
                first: CausalConv::strided(
                    Conv::load(s, &format!("{d}/base_conv_first/conv"))?,
                    1,
                    1,
                ),
                blocks: (0..6)
                    .map(|i| {
                        DownBlock::load(s, &d, &format!("encoder_{i}"), STRIDES[i].0, STRIDES[i].1)
                    })
                    .collect::<Result<_>>()?,
            })
        };
        let conv = |n: &str| Conv::load(s, &format!("{d}/{n}/conv"));
        let rvq = s.f32(&format!("{prefix}quantizer/embedding"))?;
        let rvq_norms = rvq
            .chunks(256)
            .map(|r| r.iter().map(|v| v * v).sum())
            .collect();
        let window = (0..N_FFT)
            .map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos())
            .collect();
        let cos = (0..N_FFT)
            .map(|k| (2.0 * std::f64::consts::PI * k as f64 / N_FFT as f64).cos())
            .collect();
        let sin = (0..N_FFT)
            .map(|k| (2.0 * std::f64::consts::PI * k as f64 / N_FFT as f64).sin())
            .collect();
        Ok(Self {
            halves: [half()?, half()?],
            block6: DownBlock::load(s, &d, "encoder_6", STRIDES[6].0, STRIDES[6].1)?,
            bottleneck: Bottleneck {
                a: CausalConv::strided(conv("bottleneck/conv2d_3x3")?, 1, 1),
                b: CausalConv::strided(conv("bottleneck/conv2d_3x3_a")?, 1, 1),
            },
            last: conv("output_convs/conv1x1_last")?,
            b1: conv("output_convs/shortcut_layer/conv1x1_b1")?,
            b2: conv("output_convs/shortcut_layer/conv1x1_b2")?,
            rvq,
            rvq_norms,
            levels,
            window,
            cos,
            sin,
            buf: Vec::new(),
            pushed: 0,
        })
    }

    /// One STFT frame of 960 interleaved stereo samples: `[480 bins][re_l, im_l, re_r, im_r]`.
    pub fn stft_frame(&self, samples: &[f32]) -> Frame {
        let mut v = vec![0.0f32; BINS * 4];
        for ch in 0..2 {
            let x: Vec<f64> = (0..N_FFT)
                .map(|n| samples[n * 2 + ch] as f64 * self.window[n])
                .collect();
            for k in 0..BINS {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (n, &xn) in x.iter().enumerate() {
                    let i = (k * n) % N_FFT;
                    re += xn * self.cos[i];
                    im -= xn * self.sin[i];
                }
                v[k * 4 + ch * 2] = re as f32;
                v[k * 4 + ch * 2 + 1] = im as f32;
            }
        }
        Frame { f: BINS, c: 4, v }
    }

    /// Runs STFT frames through the network; returns embeddings, one per 4 frames.
    pub fn embed_frames(&mut self, spec: &[Frame]) -> Vec<Vec<f32>> {
        let mut parts = Vec::new();
        for (g, half) in self.halves.iter_mut().enumerate() {
            let mut h: Vec<Frame> = spec
                .iter()
                .map(|fr| {
                    let mut v = Vec::with_capacity(fr.f * 2);
                    for f in 0..fr.f {
                        v.extend_from_slice(&fr.at(f)[g * 2..g * 2 + 2]);
                    }
                    Frame { f: fr.f, c: 2, v }
                })
                .collect();
            h = half.first.step(&h);
            for b in half.blocks.iter_mut() {
                h = b.step(&h);
            }
            parts.push(h);
        }
        // Concatenate the halves' channels: [10][256 | 256].
        let joined: Vec<Frame> = (0..parts[0].len())
            .map(|t| {
                let (a, b) = (&parts[0][t], &parts[1][t]);
                let mut v = Vec::with_capacity(a.f * (a.c + b.c));
                for f in 0..a.f {
                    v.extend_from_slice(a.at(f));
                    v.extend_from_slice(b.at(f));
                }
                Frame {
                    f: a.f,
                    c: a.c + b.c,
                    v,
                }
            })
            .collect();
        let h = self.block6.step(&joined);
        let mut y = self
            .bottleneck
            .b
            .step(&elu(&self.bottleneck.a.step(&elu(&h))));
        add(&mut y, &h);
        // Flatten [5][256] to [1][1280], then the output residual.
        let flat: Vec<Frame> = y
            .iter()
            .map(|fr| Frame {
                f: 1,
                c: fr.f * fr.c,
                v: fr.v.clone(),
            })
            .collect();
        let mut out = pointwise(&self.last, &flat);
        let sc = pointwise(&self.b2, &elu(&pointwise(&self.b1, &elu(&flat))));
        add(&mut out, &sc);
        out.into_iter().map(|f| f.v).collect()
    }

    /// Residual vector quantization of one 256-d embedding.
    pub fn quantize(&self, emb: &[f32]) -> Vec<i32> {
        let mut r = emb.to_vec();
        let mut codes = Vec::with_capacity(self.levels);
        for level in 0..self.levels {
            let r2: f32 = r.iter().map(|v| v * v).sum();
            let mut best = (f32::INFINITY, 0usize);
            for c in 0..1024 {
                let row = level * 1024 + c;
                let e = &self.rvq[row * 256..(row + 1) * 256];
                let dot: f32 = r.iter().zip(e).map(|(a, b)| a * b).sum();
                let d = r2 - 2.0 * dot + self.rvq_norms[row];
                if d < best.0 {
                    best = (d, c);
                }
            }
            let e = &self.rvq[(level * 1024 + best.1) * 256..][..256];
            r.iter_mut().zip(e).for_each(|(a, b)| *a -= b);
            codes.push(best.1 as i32);
        }
        codes
    }

    /// Pushes interleaved stereo samples; returns the code frames now complete.
    pub fn push(&mut self, samples: &[f32]) -> Vec<Vec<i32>> {
        self.buf.extend_from_slice(samples);
        self.pushed += samples.len() / 2;
        crate::pools::with_encode(|| {
            let mut spec = Vec::new();
            while self.buf.len() >= N_FFT * 2 {
                spec.push(self.stft_frame(&self.buf[..N_FFT * 2]));
                self.buf.drain(..HOP * 2);
            }
            self.embed_frames(&spec)
                .iter()
                .map(|e| self.quantize(e))
                .collect()
        })
    }

    /// Pushes STFT frames computed elsewhere (the GPU STFT, for example)
    /// through the network and quantizer. The caller owns the sample buffer;
    /// the encoder's own `buf` stays empty in that mode.
    pub fn push_frames(&mut self, spec: Vec<Frame>) -> Vec<Vec<i32>> {
        crate::pools::with_encode(|| {
            self.embed_frames(&spec)
                .iter()
                .map(|e| self.quantize(e))
                .collect()
        })
    }

    /// Zero-pads the end like the offline encoder and returns the last codes.
    pub fn flush(&mut self) -> Vec<Vec<i32>> {
        // Offline: ceil(n / 480) STFT frames, the network keeps whole 4-frame groups.
        let total_frames = self.pushed.div_ceil(HOP);
        let done = (self.pushed - self.buf.len() / 2) / HOP;
        let mut out = Vec::new();
        let mut tail = std::mem::take(&mut self.buf);
        tail.resize((total_frames - done + 1) * HOP * 2, 0.0);
        let mut spec = Vec::new();
        for i in 0..total_frames - done {
            spec.push(self.stft_frame(&tail[i * HOP * 2..i * HOP * 2 + N_FFT * 2]));
        }
        for e in self.embed_frames(&spec) {
            out.push(self.quantize(&e));
        }
        out
    }
}
