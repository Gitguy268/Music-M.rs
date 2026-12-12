//! SpectroStream decoder on the CPU: 12 RVQ codes per 40 ms frame in,
//! 1920 stereo samples at 48 kHz out, streaming.
//!
//! Follows `magenta_rt/mlx/spectrostream/modeling.py` (Apache-2.0) and the
//! streaming convolution and inverse-STFT layers of google/sequence-layers.
//! Activations are `[freq][channel]` per time frame.

use crate::config::FRAME_SAMPLES;
use crate::store::Store;
use anyhow::{Result, ensure};
use std::borrow::Cow;
use std::collections::VecDeque;

/// One time frame of activations, `[freq][channel]`.
#[derive(Clone, Debug)]
pub struct Frame {
    pub f: usize,
    pub c: usize,
    pub v: Vec<f32>,
}

impl Frame {
    pub fn zeros(f: usize, c: usize) -> Self {
        Self {
            f,
            c,
            v: vec![0.0; f * c],
        }
    }
    pub(crate) fn at(&self, f: usize) -> &[f32] {
        &self.v[f * self.c..(f + 1) * self.c]
    }
}

pub(crate) fn elu(frames: &[Frame]) -> Vec<Frame> {
    frames
        .iter()
        .map(|fr| Frame {
            f: fr.f,
            c: fr.c,
            v: fr
                .v
                .iter()
                .map(|&x| if x > 0.0 { x } else { x.exp_m1() })
                .collect(),
        })
        .collect()
}

/// Counters for the codec's matrix multiplies, so a slow path can be traced to
/// kernel shape rather than guessed at. Off unless someone reads them.
pub mod gemm_stats {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    pub static CALLS: AtomicUsize = AtomicUsize::new(0);
    /// Calls whose row count is small enough that a tuned kernel cannot fill its pipeline.
    pub static NARROW: AtomicUsize = AtomicUsize::new(0);
    pub static MACS: AtomicU64 = AtomicU64::new(0);

    static LOG: AtomicBool = AtomicBool::new(false);
    /// `(m, k, n, rsa, rsc)` — the strides matter: a causal conv's A rows
    /// overlap, so its leading dimension is smaller than k.
    static SHAPES: Mutex<Vec<(usize, usize, usize, usize, usize)>> = Mutex::new(Vec::new());

    /// Testing aid: record the exact GEMM shapes of one decode/encode frame,
    /// so a GPU offload benchmark measures the real workload. Off by default.
    pub fn log_shapes(on: bool) {
        LOG.store(on, Ordering::Relaxed);
    }

    pub fn take_shapes() -> Vec<(usize, usize, usize, usize, usize)> {
        std::mem::take(&mut *SHAPES.lock().unwrap())
    }

    pub fn reset() {
        CALLS.store(0, Ordering::Relaxed);
        NARROW.store(0, Ordering::Relaxed);
        MACS.store(0, Ordering::Relaxed);
    }

    /// (calls, narrow calls, multiply-accumulates)
    pub fn snapshot() -> (usize, usize, u64) {
        (
            CALLS.load(Ordering::Relaxed),
            NARROW.load(Ordering::Relaxed),
            MACS.load(Ordering::Relaxed),
        )
    }

    pub(crate) fn record(m: usize, k: usize, n: usize, rsa: usize, rsc: usize) {
        CALLS.fetch_add(1, Ordering::Relaxed);
        if m <= 16 {
            NARROW.fetch_add(1, Ordering::Relaxed);
        }
        MACS.fetch_add((m as u64) * (k as u64) * (n as u64), Ordering::Relaxed);
        if LOG.load(Ordering::Relaxed) {
            SHAPES.lock().unwrap().push((m, k, n, rsa, rsc));
        }
    }
}

/// `C[m][n] += A[m][k] · B[k][n]`, with row strides `rsa`, `n` for B and
/// `rsc` (all columns contiguous).
#[allow(clippy::too_many_arguments)]
fn gemm_acc(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    rsa: usize,
    b: &[f32],
    c: &mut [f32],
    rsc: usize,
) {
    if m == 0 {
        return;
    }
    gemm_stats::record(m, k, n, rsa, rsc);
    assert!(a.len() > (m - 1) * rsa + k - 1 && b.len() >= k * n && c.len() > (m - 1) * rsc + n - 1);
    #[cfg(target_os = "macos")]
    if !matches!(std::env::var("MUSIC_M_NO_ACCELERATE").as_deref(), Ok("1")) {
        // SAFETY: as above; Accelerate reads row-major A (lda = rsa), B (ldb = n) and writes C (ldc = rsc).
        unsafe {
            accelerate::cblas_sgemm(
                101,
                111,
                111,
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                rsa as i32,
                b.as_ptr(),
                n as i32,
                1.0,
                c.as_mut_ptr(),
                rsc as i32,
            )
        };
        return;
    }
    // The `gemm` crate keeps a runtime-dispatched SIMD kernel and, unlike
    // matrixmultiply, does not cap its owner thread pool at four threads.
    // `MUSIC_M_GEMM=mm` restores the old path for A/B measurement.
    #[cfg(not(target_arch = "wasm32"))]
    if !matches!(std::env::var("MUSIC_M_GEMM").as_deref(), Ok("mm")) {
        // SAFETY: the bounds above cover every element the strides address, and
        // the destination is a distinct mutable slice.
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                c.as_mut_ptr(),
                1,
                rsc as isize,
                true,
                a.as_ptr(),
                1,
                rsa as isize,
                b.as_ptr(),
                1,
                n as isize,
                1.0f32,
                1.0f32,
                false,
                false,
                false,
                par(),
            );
        }
        return;
    }
    // SAFETY: the bounds above cover every element the strides address.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            rsa as isize,
            1,
            b.as_ptr(),
            n as isize,
            1,
            1.0,
            c.as_mut_ptr(),
            rsc as isize,
            1,
        );
    }
}

#[cfg(target_os = "macos")]
mod accelerate {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn cblas_sgemm(
            order: i32,
            ta: i32,
            tb: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }
}

/// A frame filled with the bias in every frequency row.
fn bias_frame(f: usize, b: &[f32]) -> Frame {
    let mut v = Vec::with_capacity(f * b.len());
    for _ in 0..f {
        v.extend_from_slice(b);
    }
    Frame { f, c: b.len(), v }
}

/// A 2D convolution kernel `[kt][kf][in][out]` (JAX HWIO) with bias.
pub(crate) struct Conv<'a> {
    w: Cow<'a, [f32]>,
    b: Cow<'a, [f32]>,
    kt: usize,
    kf: usize,
    cin: usize,
    cout: usize,
}

impl<'a> Conv<'a> {
    pub(crate) fn load(s: &'a Store, p: &str) -> Result<Self> {
        let shape = s.shape(&format!("{p}/kernel"))?.to_vec();
        ensure!(shape.len() == 4, "{p}: expected a 4D kernel");
        Ok(Self {
            w: s.f32(&format!("{p}/kernel"))?,
            b: s.f32(&format!("{p}/bias"))?,
            kt: shape[0],
            kf: shape[1],
            cin: shape[2],
            cout: shape[3],
        })
    }

    fn tap(&self, t: usize, f: usize) -> &[f32] {
        let n = self.cin * self.cout;
        let at = (t * self.kf + f) * n;
        &self.w[at..at + n]
    }
}

/// Convolution, semicausal in time (block-causal when strided) and
/// "same"-style in frequency: pad `max(kf - sf, 0)` split low/high.
pub(crate) struct CausalConv<'a> {
    conv: Conv<'a>,
    st: usize,
    sf: usize,
    history: VecDeque<Frame>,
    pending: usize,
}

impl<'a> CausalConv<'a> {
    fn new(conv: Conv<'a>) -> Self {
        Self::strided(conv, 1, 1)
    }

    pub(crate) fn strided(conv: Conv<'a>, st: usize, sf: usize) -> Self {
        Self {
            conv,
            st,
            sf,
            history: VecDeque::new(),
            pending: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.history.clear();
        self.pending = 0;
    }

    pub(crate) fn step(&mut self, input: &[Frame]) -> Vec<Frame> {
        let c = &self.conv;
        let pad_l = c.kf.saturating_sub(self.sf) / 2;
        let mut out = Vec::new();
        // Halo buffer reused across frames and layers: `pad_l` zero rows in front,
        // `kf` behind. With it, every output row reads a contiguous run of `kf`
        // input rows, so all frequency taps collapse into one GEMM per time tap.
        let mut halo: Vec<f32> = Vec::new();
        let weight_row = c.cin * c.cout;
        for x in input {
            if self.history.is_empty() {
                for _ in 0..c.kt.saturating_sub(self.st) {
                    self.history.push_back(Frame::zeros(x.f, x.c));
                }
            }
            self.history.push_back(x.clone());
            self.pending += 1;
            if self.pending < self.st {
                continue;
            }
            self.pending = 0;
            // The window is the last kt frames (oldest first).
            let base = self.history.len() - c.kt;
            let fout = x.f / self.sf;
            let mut y = bias_frame(fout, &c.b);
            for kt in 0..c.kt {
                let src = &self.history[base + kt];
                let body = pad_l * c.cin;
                let need = body + src.v.len() + c.kf * c.cin;
                if halo.len() < need {
                    halo.resize(need, 0.0);
                }
                halo[..body].fill(0.0);
                halo[body..body + src.v.len()].copy_from_slice(&src.v);
                halo[body + src.v.len()..need].fill(0.0);
                // Row 0 of the halo is input row -pad_l, so output row f starts at
                // (f*sf) rows in and steps sf rows at a time.
                gemm_acc(
                    fout,
                    c.kf * c.cin,
                    c.cout,
                    &halo,
                    self.sf * c.cin,
                    &c.w[kt * c.kf * weight_row..(kt + 1) * c.kf * weight_row],
                    &mut y.v,
                    c.cout,
                );
            }
            out.push(y);
            while self.history.len() > c.kt.saturating_sub(self.st) {
                self.history.pop_front();
            }
        }
        out
    }
}

/// Transposed convolution: causal in time, "same" in frequency.
pub struct ConvTranspose<'a> {
    conv: Conv<'a>,
    st: usize,
    sf: usize,
    history: VecDeque<Frame>,
    flip: bool,
    /// Repacked kernel, `[kt][cin][kf*cout]`, flip already applied.
    wb: Vec<f32>,
    /// The flip value `wb` was built for, so a later `set_flip` rebuilds it.
    wb_flip: Option<bool>,
    /// GEMM output, `[fin][kf*cout]`, reused across frames.
    col: Vec<f32>,
}

impl<'a> ConvTranspose<'a> {
    fn new(conv: Conv<'a>, st: usize, sf: usize) -> Self {
        Self {
            conv,
            st,
            sf,
            history: VecDeque::new(),
            flip: true,
            wb: Vec::new(),
            wb_flip: None,
            col: Vec::new(),
        }
    }

    /// Repack the kernel as `[kf][out]` per input channel, with the flip already
    /// applied, so one GEMM produces every tap's contribution at once. Costs one
    /// pass over the weights; the decoder holds twelve of these, once per load.
    fn rebuild_wb(&mut self) {
        let (kt, kf, cin, cout) = (
            self.conv.kt,
            self.conv.kf,
            self.conv.cin,
            self.conv.cout,
        );
        let m = kf * cout;
        let flip = self.flip;
        let mut wb = vec![0.0f32; kt * cin * m];
        for kt_i in 0..kt {
            let src_kt = if flip { kt - 1 - kt_i } else { kt_i };
            for ci in 0..cin {
                for kf_i in 0..kf {
                    let src_kf = if flip { kf - 1 - kf_i } else { kf_i };
                    let s = ((src_kt * kf + src_kf) * cin + ci) * cout;
                    let d = (kt_i * cin + ci) * m + kf_i * cout;
                    wb[d..d + cout].copy_from_slice(&self.conv.w[s..s + cout]);
                }
            }
        }
        self.wb = wb;
        self.wb_flip = Some(flip);
    }

    fn reset(&mut self) {
        self.history.clear();
    }

    fn step(&mut self, input: &[Frame]) -> Vec<Frame> {
        if self.wb_flip != Some(self.flip) {
            self.rebuild_wb();
        }
        let keep = self.conv.kt.div_ceil(self.st);
        let mut out = Vec::new();
        for x in input {
            self.history.push_back(x.clone());
            if self.history.len() > keep {
                self.history.pop_front();
            }
            let fin = x.f;
            let fout = fin * self.sf;
            let n = self.history.len();
            let st = self.st;
            let sf = self.sf;
            let (cin, cout, kf, kt) = (self.conv.cin, self.conv.cout, self.conv.kf, self.conv.kt);
            let m = kf * cout;
            let bias = &self.conv.b;
            // Split borrows so the GEMM can write the column buffer while the
            // history and the repacked weights are read.
            let Self {
                history,
                wb,
                col,
                ..
            } = self;
            for phase in 0..st {
                // Output time index relative to the newest input: tau = t*st + phase.
                let mut y = bias_frame(fout, bias);
                // Inputs back in time: d = 0 is the newest.
                for d in 0..n {
                    let kt_i = d * st + phase;
                    if kt_i >= kt {
                        continue;
                    }
                    let src = &history[n - 1 - d];
                    // One GEMM per time tap covers all frequency taps:
                    // col[g][kf*cout + oc] = sum_cin src[g][cin] * w[kf][cin][oc].
                    let need = fin * m;
                    if col.len() < need {
                        col.resize(need, 0.0);
                    }
                    // col[g][kf*cout + oc] = sum_cin src[g][cin] * w[kf][cin][oc]
                    let need = fin * m;
                    if col.len() < need {
                        col.resize(need, 0.0);
                    }
                    gemm_out(
                        fin,
                        cin,
                        m,
                        &src.v,
                        cin,
                        &wb[kt_i * cin * m..(kt_i + 1) * cin * m],
                        col,
                        m,
                    );
                    // col2im: output row f takes every (g, kf) with f = g*sf + kf - 1.
                    // Contiguous reads: one tap's channels sit together in `col`.
                    for f in 0..fout {
                        let dst = &mut y.v[f * cout..(f + 1) * cout];
                        for kf_i in 0..kf {
                            let num = f as isize + 1 - kf_i as isize;
                            if num < 0 || (num as usize) % sf != 0 {
                                continue;
                            }
                            let g = num as usize / sf;
                            if g >= fin {
                                continue;
                            }
                            let from = &col[g * m + kf_i * cout..][..cout];
                            for (a, b) in dst.iter_mut().zip(from) {
                                *a += *b;
                            }
                        }
                    }
                }
                out.push(y);
            }
        }
        out
    }
}

/// How the `gemm` crate should parallelise a single call.
///
/// The codec is given a small, capped Rayon pool by the CLI (see
/// `MUSIC_M_THREADS`), so entering it is bounded and cannot starve the thread
/// that submits GPU work. `MUSIC_M_GEMM=serial` forces single-threaded calls for
/// A/B measurement.
#[cfg(not(target_arch = "wasm32"))]
fn par() -> gemm::Parallelism {
    match std::env::var("MUSIC_M_GEMM").as_deref() {
        Ok("serial") => gemm::Parallelism::None,
        _ => gemm::Parallelism::Rayon(0),
    }
}

/// `C[m][n] = A[m][k] · B[k][n]`, overwriting C instead of accumulating.
///
/// The transposed convolution reuses one column buffer across time taps, so the
/// stale previous result must not be added in.
fn gemm_out(m: usize, k: usize, n: usize, a: &[f32], rsa: usize, b: &[f32], c: &mut [f32], rsc: usize) {
    if m == 0 || n == 0 {
        return;
    }
    gemm_stats::record(m, k, n, rsa, rsc);
    #[cfg(not(target_arch = "wasm32"))]
    {
        // SAFETY: bounds mirror `gemm_acc`; `read_dst` is false so the stale
        // contents of C are never read.
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                c.as_mut_ptr(),
                1,
                rsc as isize,
                false,
                a.as_ptr(),
                1,
                rsa as isize,
                b.as_ptr(),
                1,
                n as isize,
                1.0f32,
                1.0f32,
                false,
                false,
                false,
                par(),
            );
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        for row in c[..m * rsc].chunks_mut(rsc) {
            row[..n].fill(0.0);
        }
        gemm_acc(m, k, n, a, rsa, b, c, rsc);
    }
}

/// Testing aid: the very CPU kernel a GPU offload would replace, with the
/// same strides and accumulation as the codec. `c` must already hold the bias.
pub fn gemm_cpu_ref(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    rsa: usize,
    b: &[f32],
    c: &mut [f32],
    rsc: usize,
) {
    gemm_acc(m, k, n, a, rsa, b, c, rsc);
}

pub(crate) fn pointwise(conv: &Conv, frames: &[Frame]) -> Vec<Frame> {
    frames
        .iter()
        .map(|x| {
            let mut y = bias_frame(x.f, &conv.b);
            gemm_acc(
                x.f,
                conv.cin,
                conv.cout,
                &x.v,
                conv.cin,
                conv.tap(0, 0),
                &mut y.v,
                conv.cout,
            );
            y
        })
        .collect()
}

fn upsample(frames: &[Frame], st: usize, sf: usize) -> Vec<Frame> {
    let mut out = Vec::new();
    for x in frames {
        let mut y = Frame::zeros(x.f * sf, x.c);
        for f in 0..x.f * sf {
            y.v[f * x.c..(f + 1) * x.c].copy_from_slice(x.at(f / sf));
        }
        for _ in 0..st {
            out.push(y.clone());
        }
    }
    out
}

pub(crate) fn add(a: &mut [Frame], b: &[Frame]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter_mut().zip(b) {
        for (p, q) in x.v.iter_mut().zip(&y.v) {
            *p += q;
        }
    }
}

/// A residual upsampling block: elu → transposed conv → elu → 3x3 conv,
/// plus a shortcut of 1x1 conv (when channels change) and upsampling.
struct UpBlock<'a> {
    up: Option<ConvTranspose<'a>>,
    conv_a: Option<CausalConv<'a>>,
    conv: CausalConv<'a>,
    shortcut: Option<Conv<'a>>,
    st: usize,
    sf: usize,
}

impl<'a> UpBlock<'a> {
    fn reset(&mut self) {
        if let Some(u) = &mut self.up {
            u.reset();
        }
        if let Some(a) = &mut self.conv_a {
            a.reset();
        }
        self.conv.reset();
    }

    fn step(&mut self, x: &[Frame]) -> Vec<Frame> {
        let h = elu(x);
        let h = match (&mut self.up, &mut self.conv_a) {
            (Some(up), _) => up.step(&h),
            (None, Some(a)) => a.step(&h),
            _ => unreachable!(),
        };
        let mut y = self.conv.step(&elu(&h));
        let sc = match &self.shortcut {
            Some(c) => pointwise(c, x),
            None => x.to_vec(),
        };
        let sc = if (self.st, self.sf) != (1, 1) {
            upsample(&sc, self.st, self.sf)
        } else {
            sc
        };
        add(&mut y, &sc);
        y
    }
}

/// One stereo half (the two halves share weights but keep their own state).
struct Group<'a> {
    blocks: Vec<UpBlock<'a>>,
    out_conv: CausalConv<'a>,
}

pub struct Decoder<'a> {
    rvq_table: Cow<'a, [f32]>,
    first: Conv<'a>,
    b1: Conv<'a>,
    b2: Conv<'a>,
    input_unit: UpBlock<'a>,
    block0: UpBlock<'a>,
    groups: [Group<'a>; 2],
    istft: Istft,
    frames_seen: usize,
    /// Decode only one stereo half (0 left, 1 right); the other channel is silent.
    half: Option<usize>,
}

/// Name prefix of the SpectroStream decoder in Google's checkpoint.
pub const CKPT_PREFIX: &str = "params/soundstream/";

/// Time and frequency strides of the upsampling blocks, decoder_0 first.
const STRIDES: [(usize, usize); 7] = [(2, 1), (2, 2), (1, 2), (1, 2), (1, 3), (1, 2), (1, 2)];

impl<'a> Decoder<'a> {
    pub fn load(s: &'a Store, prefix: &str) -> Result<Self> {
        let d = format!("{prefix}decoder");
        let conv = |n: &str| Conv::load(s, &format!("{d}/{n}/conv"));
        let block = |i: usize| -> Result<UpBlock<'a>> {
            let (st, sf) = STRIDES[i];
            let name = format!("decoder_{i}");
            let up_name = s
                .names()
                .find(|n| {
                    n.starts_with(&format!("{d}/{name}/conv2dtranspose_"))
                        && n.ends_with("/conv/kernel")
                })
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing transposed conv of {name}"))?;
            let up = Conv::load(s, up_name.trim_end_matches("/kernel"))?;
            let shortcut = if s.contains(&format!("{d}/{name}/shortcut_layer/conv1x1/conv/kernel"))
            {
                Some(conv(&format!("{name}/shortcut_layer/conv1x1"))?)
            } else {
                None
            };
            Ok(UpBlock {
                up: Some(ConvTranspose::new(up, st, sf)),
                conv_a: None,
                conv: CausalConv::new(conv(&format!("{name}/conv2d_3x3"))?),
                shortcut,
                st,
                sf,
            })
        };
        let group = || -> Result<Group<'a>> {
            Ok(Group {
                blocks: (1..7).map(block).collect::<Result<_>>()?,
                out_conv: CausalConv::new(conv("output_layer/base_conv_last")?),
            })
        };
        Ok(Self {
            rvq_table: s.f32(&format!("{prefix}quantizer/embedding"))?,
            first: conv("input_layer/conv1x1_first")?,
            b1: conv("input_layer/shortcut_layer/conv1x1_b1")?,
            b2: conv("input_layer/shortcut_layer/conv1x1_b2")?,
            input_unit: UpBlock {
                up: None,
                conv_a: Some(CausalConv::new(conv(
                    "input_layers_residual_unit/conv2d_3x3_a",
                )?)),
                conv: CausalConv::new(conv("input_layers_residual_unit/conv2d_3x3")?),
                shortcut: None,
                st: 1,
                sf: 1,
            },
            block0: block(0)?,
            groups: [group()?, group()?],
            istft: Istft::new(),
            frames_seen: 0,
            half: None,
        })
    }

    /// Sets how the transposed convolutions index their kernels (testing aid).
    /// Starts a new stream with the same weights.
    pub fn reset(&mut self) {
        self.input_unit.reset();
        self.block0.reset();
        for g in &mut self.groups {
            for b in &mut g.blocks {
                b.reset();
            }
            g.out_conv.reset();
        }
        self.istft.tail = [vec![0.0; HOP], vec![0.0; HOP]];
        self.frames_seen = 0;
    }

    /// Decodes only the left (0) or right (1) channel, about half the work;
    /// two decoders, one per half, together give the stereo output.
    pub fn set_half(&mut self, half: Option<usize>) {
        self.half = half;
        self.istft.channels = match half {
            Some(0) => [true, false],
            Some(_) => [false, true],
            None => [true, true],
        };
    }

    pub fn set_flip(&mut self, flip: bool) {
        for b in std::iter::once(&mut self.block0)
            .chain(self.groups.iter_mut().flat_map(|g| g.blocks.iter_mut()))
        {
            if let Some(u) = &mut b.up {
                u.flip = flip;
            }
        }
    }

    /// Sum of the RVQ codebook vectors of the given codes (0..1024 per level).
    pub fn embed(&self, codes: &[i32]) -> Vec<f32> {
        let dim = 256;
        let mut e = vec![0.0f32; dim];
        for (level, &c) in codes.iter().enumerate() {
            let row = (level * 1024 + c as usize) * dim;
            for (a, b) in e.iter_mut().zip(&self.rvq_table[row..row + dim]) {
                *a += b;
            }
        }
        e
    }

    /// Spectrogram frames (4 per code frame), `[480 bins][4]`, before the inverse STFT.
    pub fn spectrogram(
        &mut self,
        codes: &[i32],
        mut trace: impl FnMut(&str, &[Frame]),
    ) -> Vec<Frame> {
        let e = self.embed(codes);
        let x = vec![Frame { f: 1, c: 256, v: e }];
        trace("embed", &x);
        let main = pointwise(&self.first, &x);
        let sc = pointwise(&self.b2, &elu(&pointwise(&self.b1, &x)));
        let mut h = main;
        add(&mut h, &sc);
        trace("dec1", &h);
        // Reshape [1, 2560] -> [5, 512].
        let h = vec![Frame {
            f: 5,
            c: 512,
            v: h[0].v.clone(),
        }];
        let h = self.input_unit.step(&h);
        trace("dec3", &h);
        let h = self.block0.step(&h);
        trace("dec4", &h);
        // Split channels into two groups of 512 (left, right).
        let run = |g: usize, group: &mut Group<'a>| -> Vec<Frame> {
            let mut part: Vec<Frame> = h
                .iter()
                .map(|fr| {
                    let mut v = Vec::with_capacity(fr.f * 512);
                    for f in 0..fr.f {
                        v.extend_from_slice(&fr.at(f)[g * 512..(g + 1) * 512]);
                    }
                    Frame { f: fr.f, c: 512, v }
                })
                .collect();
            for b in group.blocks.iter_mut() {
                part = b.step(&part);
            }
            group.out_conv.step(&elu(&part))
        };
        let [g0, g1] = &mut self.groups;
        let silent = |like: &[Frame]| {
            like.iter()
                .map(|f| Frame::zeros(f.f, f.c))
                .collect::<Vec<_>>()
        };
        let halves = match self.half {
            Some(0) => {
                let a = run(0, g0);
                let b = silent(&a);
                [a, b]
            }
            Some(_) => {
                let b = run(1, g1);
                let a = silent(&b);
                [a, b]
            }
            None => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let (a, b) = rayon::join(|| run(0, g0), || run(1, g1));
                    [a, b]
                }
                #[cfg(target_arch = "wasm32")]
                [run(0, g0), run(1, g1)]
            }
        };
        // Concatenate the two halves' channels: [480][4].
        let out: Vec<Frame> = (0..halves[0].len())
            .map(|t| {
                let (a, b) = (&halves[0][t], &halves[1][t]);
                let mut v = Vec::with_capacity(a.f * 4);
                for f in 0..a.f {
                    v.extend_from_slice(a.at(f));
                    v.extend_from_slice(b.at(f));
                }
                Frame { f: a.f, c: 4, v }
            })
            .collect();
        trace("dec5", &out);
        out
    }

    /// One code frame to 1920 stereo samples (interleaved L, R).
    pub fn step(&mut self, codes: &[i32]) -> Vec<f32> {
        crate::pools::with_decode(|| {
            let spec = self.spectrogram(codes, |_, _| {});
            self.finish_frame(&spec)
        })
    }

    /// Inverse STFT of one code frame's spectrogram frames.
    pub fn finish_frame(&mut self, spec: &[Frame]) -> Vec<f32> {
        // Lookahead: the first code frame's output is masked (zeros).
        let valid = self.frames_seen > 0;
        self.frames_seen += 1;
        let mut out = Vec::with_capacity(FRAME_SAMPLES * 2);
        for fr in spec {
            out.extend(self.istft.step(fr, valid));
        }
        out
    }
}

/// Inverse STFT: frame 960, hop 480, periodic Hann with the inverse window,
/// causal overlap-add. Input `[480 bins][re_l, im_l, re_r, im_r]`.
struct Istft {
    window: Vec<f32>,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    tail: [Vec<f32>; 2],
    /// Channels to synthesize (the other gives silence).
    channels: [bool; 2],
}

const N_FFT: usize = 960;
const HOP: usize = 480;

impl Istft {
    fn new() -> Self {
        let hann: Vec<f64> = (0..N_FFT)
            .map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos())
            .collect();
        let window = (0..N_FFT)
            .map(|n| {
                let denom = hann[n] * hann[n] + hann[(n + HOP) % N_FFT] * hann[(n + HOP) % N_FFT];
                if denom == 0.0 {
                    0.0
                } else {
                    (hann[n] / denom) as f32
                }
            })
            .collect();
        let fft = rustfft::FftPlanner::new().plan_fft_inverse(N_FFT);
        Self {
            window,
            fft,
            tail: [vec![0.0; HOP], vec![0.0; HOP]],
            channels: [true, true],
        }
    }

    /// One spectrogram frame in, 480 interleaved stereo samples out.
    fn step(&mut self, fr: &Frame, valid: bool) -> Vec<f32> {
        use rustfft::num_complex::Complex;
        let mut out = vec![0.0f32; HOP * 2];
        let mut buf = vec![Complex::new(0.0f32, 0.0); N_FFT];
        for ch in 0..2 {
            let mut frame = vec![0.0f32; N_FFT];
            if valid && self.channels[ch] {
                // irfft of bins 0..480 (bin 480, Nyquist, is zero): fill the Hermitian spectrum.
                buf.iter_mut().for_each(|c| *c = Complex::new(0.0, 0.0));
                for k in 0..480 {
                    let c = Complex::new(fr.v[k * 4 + ch * 2], fr.v[k * 4 + ch * 2 + 1]);
                    buf[k] = c;
                    if k > 0 {
                        buf[N_FFT - k] = c.conj();
                    }
                }
                buf[0].im = 0.0;
                self.fft.process(&mut buf);
                for (n, s) in frame.iter_mut().enumerate() {
                    *s = buf[n].re / N_FFT as f32 * self.window[n];
                }
            }
            for i in 0..HOP {
                out[i * 2 + ch] = frame[i] + self.tail[ch][i];
            }
            self.tail[ch].copy_from_slice(&frame[HOP..]);
        }
        out
    }
}
