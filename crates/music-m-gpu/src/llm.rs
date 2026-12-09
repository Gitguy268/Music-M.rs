//! The transformer on the GPU: one command pass per 40 ms frame, sampling
//! included; 12 tokens come back per frame.

use crate::gpu::{Gpu, map_read};
use crate::kernels;
use anyhow::{Context, Result, bail, ensure};
use music_m_core::config::{self, DEPTH, Dims, ENCODER, OUT_RVQ, TEMPORAL};
use music_m_core::store::Store;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmt {
    Q4 = 0,
    Q8 = 1,
    F16 = 2,
}

impl Fmt {
    pub fn name(self) -> &'static str {
        match self {
            Fmt::Q4 => "q4",
            Fmt::Q8 => "q8",
            Fmt::F16 => "f16",
        }
    }
}

/// A weight matrix on the GPU, `[rows][cols]`.
struct GMat {
    w: wgpu::Buffer,
    s: Option<wgpu::Buffer>,
    cols: usize,
    fmt: Fmt,
}

/// Collects tensors from one or more safetensors stores (shards) onto the GPU.
pub struct Loader {
    gpu: Arc<Gpu>,
    fmt: Option<Fmt>,
    bufs: HashMap<String, (wgpu::Buffer, Vec<usize>)>,
    cpu: HashMap<String, (Vec<half::f16>, Vec<usize>)>,
}

impl Loader {
    pub fn new(gpu: Arc<Gpu>) -> Self {
        Self {
            gpu,
            fmt: None,
            bufs: HashMap::new(),
            cpu: HashMap::new(),
        }
    }

    /// Uploads every tensor of `store`; conditioning tables stay on the CPU.
    pub fn add(&mut self, store: &Store) -> Result<()> {
        for name in store.names() {
            let bytes = store.bytes(name)?;
            let shape = store.shape(name)?.to_vec();
            if name.starts_with("cond.") {
                self.cpu
                    .insert(name.clone(), (bytemuck::pod_collect_to_vec(bytes), shape));
                continue;
            }
            if name.ends_with(".q4") {
                self.fmt = Some(Fmt::Q4);
            } else if name.ends_with(".q8") {
                self.fmt = Some(Fmt::Q8);
            }
            self.bufs
                .insert(name.clone(), (self.gpu.upload(name, bytes), shape));
        }
        Ok(())
    }

    fn mat(&mut self, name: &str) -> Result<GMat> {
        let (fmt, wname) = if self.bufs.contains_key(&format!("{name}.q4")) {
            (Fmt::Q4, format!("{name}.q4"))
        } else if self.bufs.contains_key(&format!("{name}.q8")) {
            (Fmt::Q8, format!("{name}.q8"))
        } else if self.bufs.contains_key(name) {
            (Fmt::F16, name.to_string())
        } else {
            bail!("missing matrix {name}")
        };
        let (w, shape) = self.bufs.remove(&wname).unwrap();
        let cols = if fmt == Fmt::Q4 {
            shape[1] * 2
        } else {
            shape[1]
        };
        let s = if fmt == Fmt::F16 {
            None
        } else {
            Some(self.take(&format!("{name}.s"))?)
        };
        Ok(GMat { w, s, cols, fmt })
    }

    fn take(&mut self, name: &str) -> Result<wgpu::Buffer> {
        Ok(self
            .bufs
            .remove(name)
            .with_context(|| format!("missing {name}"))?
            .0)
    }

    fn cpu(&mut self, name: &str) -> Result<(Vec<half::f16>, Vec<usize>)> {
        self.cpu
            .remove(name)
            .with_context(|| format!("missing {name}"))
    }
}

struct Cmd {
    pipe: usize,
    bind: wgpu::BindGroup,
    groups: u32,
}

struct Attn {
    pre: wgpu::Buffer,
    post: wgpu::Buffer,
    qkv: Option<GMat>,
    q: Option<GMat>,
    kv: Option<GMat>,
    o: GMat,
    sink: Option<wgpu::Buffer>,
    kc: wgpu::Buffer,
    vc: wgpu::Buffer,
}

struct Ffn {
    pre: wgpu::Buffer,
    post: wgpu::Buffer,
    w1: GMat,
    b1: wgpu::Buffer,
    w2: GMat,
    b2: wgpu::Buffer,
}

struct Layer {
    sa: Attn,
    ca: Option<Attn>,
    ff: Ffn,
}

/// Activation buffers of one stack width.
struct Act {
    x: wgpu::Buffer,
    h: wgpu::Buffer,
    qkv: wgpu::Buffer,
    qo: wgpu::Buffer,
    ctx: wgpu::Buffer,
    y: wgpu::Buffer,
    ff: wgpu::Buffer,
}

impl Act {
    fn new(gpu: &Gpu, d: Dims, tag: &str) -> Self {
        let w = d.heads * d.head_dim;
        Self {
            x: gpu.zeros(&format!("{tag}.x"), d.model),
            h: gpu.zeros(&format!("{tag}.h"), d.model),
            qkv: gpu.zeros(&format!("{tag}.qkv"), 3 * w),
            qo: gpu.zeros(&format!("{tag}.qo"), w),
            ctx: gpu.zeros(&format!("{tag}.ctx"), w),
            y: gpu.zeros(&format!("{tag}.y"), d.model),
            ff: gpu.zeros(&format!("{tag}.ff"), d.hidden),
        }
    }
}

const POS_FRAME: u32 = u32::MAX;
const ROPE_ROW: usize = 128;

/// Rotary cos/sin of one position (64 frequencies), as the CPU path computes them.
fn rope_row(pos: usize) -> Vec<f32> {
    let hd = 128usize;
    let mut row = vec![0.0f32; ROPE_ROW];
    for i in 0..hd / 2 {
        let exponent = 2.0 * i as f32 / hd as f32;
        let r = pos as f32 / config::ROPE_BASE.powf(exponent);
        let (s, c) = r.sin_cos();
        row[i] = c;
        row[64 + i] = s;
    }
    row
}

pub struct GpuLlm {
    gpu: Arc<Gpu>,
    pub fmt: Fmt,
    pipes: Vec<wgpu::ComputePipeline>,
    cmds: Vec<Cmd>,
    cond_style: Vec<half::f16>,
    cond_dense: Vec<half::f16>,
    cond_regular: Vec<half::f16>,
    // Per-frame inputs and outputs.
    enc_in: wgpu::Buffer,
    state: wgpu::Buffer,
    rope_frame: wgpu::Buffer,
    noise: wgpu::Buffer,
    forced: wgpu::Buffer,
    tokens: wgpu::Buffer,
    dbg: wgpu::Buffer,
    caches: Vec<wgpu::Buffer>,
    samp: wgpu::Buffer,
    enc_stream: wgpu::Buffer,
    pub frame: usize,
}

struct Builder<'g> {
    gpu: &'g Gpu,
    pipes: Vec<wgpu::ComputePipeline>,
    keys: HashMap<&'static str, usize>,
    cmds: Vec<Cmd>,
    dummy: wgpu::Buffer,
}

impl<'g> Builder<'g> {
    fn pipe(&mut self, key: &'static str) -> usize {
        if let Some(&i) = self.keys.get(key) {
            return i;
        }
        let src = match key {
            "matvec0" => kernels::MATVEC.replace("__FMT__", "0"),
            "matvec1" => kernels::MATVEC.replace("__FMT__", "1"),
            "matvec2" => kernels::MATVEC.replace("__FMT__", "2"),
            "gather0" => kernels::GATHER.replace("__FMT__", "0"),
            "gather1" => kernels::GATHER.replace("__FMT__", "1"),
            "gather2" => kernels::GATHER.replace("__FMT__", "2"),
            "norm" => kernels::NORM.into(),
            "rope" => kernels::ROPE_STORE.into(),
            "attend" => kernels::ATTEND.into(),
            "sample" => kernels::SAMPLE.into(),
            _ => unreachable!(),
        };
        self.pipes.push(self.gpu.pipeline(key, &src));
        self.keys.insert(key, self.pipes.len() - 1);
        self.pipes.len() - 1
    }

    fn push(&mut self, key: &'static str, bufs: &[&wgpu::Buffer], uniform: &[u32], groups: u32) {
        let pipe = self.pipe(key);
        let u = self.gpu.uniform(uniform);
        let mut entries: Vec<wgpu::BindGroupEntry> = bufs
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: bufs.len() as u32,
            resource: u.as_entire_binding(),
        });
        let bind = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(key),
                layout: &self.pipes[pipe].get_bind_group_layout(0),
                entries: &entries,
            });
        self.cmds.push(Cmd { pipe, bind, groups });
    }

    /// `y[out_off..] = m[row_off..row_off+rows] · x` with flags 1 bias, 2 gelu, 4 soft cap.
    #[allow(clippy::too_many_arguments)]
    fn matvec(
        &mut self,
        m: &GMat,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        bias: Option<&wgpu::Buffer>,
        flags: u32,
        row_off: usize,
        rows: usize,
        out_off: usize,
    ) {
        let dummy = self.dummy.clone();
        let s = m.s.as_ref().unwrap_or(&dummy);
        let b = bias.unwrap_or(&dummy);
        let f = flags | if bias.is_some() { 1 } else { 0 };
        let key = ["matvec0", "matvec1", "matvec2"][m.fmt as usize];
        self.push(
            key,
            &[&m.w, s, x, y, b],
            &[
                rows as u32,
                m.cols as u32,
                row_off as u32,
                f,
                out_off as u32,
                0,
                0,
                0,
            ],
            rows.div_ceil(16) as u32,
        );
    }

    fn norm(
        &mut self,
        x: &wgpu::Buffer,
        scale: &wgpu::Buffer,
        bias: Option<&wgpu::Buffer>,
        y: &wgpu::Buffer,
        n: usize,
        mode: u32,
    ) {
        let dummy = self.dummy.clone();
        self.push(
            "norm",
            &[x, scale, bias.unwrap_or(&dummy), y],
            &[n as u32, mode, config::NORM_EPS.to_bits(), 0],
            1,
        );
    }
}

impl GpuLlm {
    pub fn new(mut ld: Loader) -> Result<Self> {
        let gpu = ld.gpu.clone();
        let fmt = ld.fmt.unwrap_or(Fmt::F16);
        let g = &*gpu;
        let mut b = Builder {
            gpu: g,
            pipes: Vec::new(),
            keys: HashMap::new(),
            cmds: Vec::new(),
            dummy: g.zeros("dummy", 4),
        };

        let mut caches = Vec::new();
        let load_attn = |ld: &mut Loader,
                         p: &str,
                         d: Dims,
                         sink: bool,
                         cross: bool,
                         caches: &mut Vec<wgpu::Buffer>|
         -> Result<Attn> {
            let w = d.heads * d.head_dim;
            let kc = g.zeros(&format!("{p}.kc"), (d.past + 1) * w);
            let vc = g.zeros(&format!("{p}.vc"), (d.past + 1) * w);
            caches.push(kc.clone());
            caches.push(vc.clone());
            Ok(Attn {
                pre: ld.take(&format!("{p}.pre"))?,
                post: ld.take(&format!("{p}.post"))?,
                qkv: if cross {
                    None
                } else {
                    Some(ld.mat(&format!("{p}.qkv"))?)
                },
                q: if cross {
                    Some(ld.mat(&format!("{p}.q"))?)
                } else {
                    None
                },
                kv: if cross {
                    Some(ld.mat(&format!("{p}.kv"))?)
                } else {
                    None
                },
                o: ld.mat(&format!("{p}.o"))?,
                sink: if sink {
                    Some(ld.take(&format!("{p}.sink"))?)
                } else {
                    None
                },
                kc,
                vc,
            })
        };
        let load_ffn = |ld: &mut Loader, p: &str| -> Result<Ffn> {
            Ok(Ffn {
                pre: ld.take(&format!("{p}.pre"))?,
                post: ld.take(&format!("{p}.post"))?,
                w1: ld.mat(&format!("{p}.w1"))?,
                b1: ld.take(&format!("{p}.b1"))?,
                w2: ld.mat(&format!("{p}.w2"))?,
                b2: ld.take(&format!("{p}.b2"))?,
            })
        };
        let layers = |ld: &mut Loader,
                      tag: &str,
                      d: Dims,
                      sink: bool,
                      cross: bool,
                      caches: &mut Vec<wgpu::Buffer>|
         -> Result<Vec<Layer>> {
            (0..d.layers)
                .map(|i| {
                    Ok(Layer {
                        sa: load_attn(ld, &format!("{tag}.{i}.sa"), d, sink, false, caches)?,
                        ca: if cross {
                            Some(load_attn(
                                ld,
                                &format!("{tag}.{i}.ca"),
                                d,
                                sink,
                                true,
                                caches,
                            )?)
                        } else {
                            None
                        },
                        ff: load_ffn(ld, &format!("{tag}.{i}.ff"))?,
                    })
                })
                .collect()
        };
        let enc = layers(&mut ld, "enc", ENCODER, true, false, &mut caches)?;
        let tmp = layers(&mut ld, "tmp", TEMPORAL, true, true, &mut caches)?;
        let dep = layers(&mut ld, "dep", DEPTH, false, false, &mut caches)?;
        let enc_ln = (ld.take("enc.ln.scale")?, ld.take("enc.ln.bias")?);
        let embed = ld.mat("embed")?;
        let adapter = ld.mat("dep.adapter")?;
        let dep_ln = (ld.take("dep.ln.scale")?, ld.take("dep.ln.bias")?);
        let to_logits = ld.mat("dep.logits")?;
        let logits_bias = ld.take("dep.logits_bias")?;
        let (cond_style, _) = ld.cpu("cond.style")?;
        let (cond_dense, _) = ld.cpu("cond.style_dense")?;
        let (cond_regular, _) = ld.cpu("cond.regular")?;

        // Per-frame buffers.
        let enc_in = g.zeros("enc_in", ENCODER.model);
        let state = g.zeros("state", 4);
        let rope_frame = g.zeros("rope_frame", ROPE_ROW);
        let rope_depth = g.upload(
            "rope_depth",
            bytemuck::cast_slice(&(0..OUT_RVQ).flat_map(rope_row).collect::<Vec<f32>>()),
        );
        let keep_t: Vec<f32> = (0..64)
            .map(|d| 1.0 - (config::DAD_RATE - config::DAD_ALPHA.powi(d)).max(0.0))
            .collect();
        let keep_buf = g.upload("dad_keep", bytemuck::cast_slice(&keep_t));
        let noise = g.zeros("noise", OUT_RVQ * 1024);
        let forced = g.zeros("forced", OUT_RVQ);
        let tokens = g.zeros("tokens", OUT_RVQ);
        let dbg = g.zeros("dbg", OUT_RVQ * 1024);
        let samp = g.upload("sampling", bytemuck::cast_slice(&[30.0f32, 1.0, 0.0, 0.0]));
        let logits = g.zeros("logits", 1024);
        let src = g.zeros("enc_out", ENCODER.model);
        let ea = Act::new(g, ENCODER, "enc");
        let ta = Act::new(g, TEMPORAL, "tmp");
        let da = Act::new(g, DEPTH, "dep");
        let gin = g.zeros("depth_in", TEMPORAL.model);

        // One attention sublayer: pre-norm, projections, RoPE + cache, attend, out, post-norm add.
        let attn = |b: &mut Builder,
                    a: &Attn,
                    x: &wgpu::Buffer,
                    act: &Act,
                    source: Option<&wgpu::Buffer>,
                    d: Dims,
                    pos: u32,
                    rope: &wgpu::Buffer,
                    row: usize,
                    dad: bool| {
            let w = d.heads * d.head_dim;
            b.norm(x, &a.pre, None, &act.h, d.model, 0);
            match (source, &a.qkv) {
                (None, Some(qkv)) => {
                    b.matvec(qkv, &act.h, &act.qkv, None, 0, 0, 3 * w, 0);
                    let u = [
                        d.head_dim as u32,
                        w as u32,
                        0,
                        w as u32,
                        (d.past + 1) as u32,
                        row as u32,
                        (1.0 / (d.head_dim as f32).sqrt()).to_bits(),
                        pos,
                    ];
                    b.push(
                        "rope",
                        &[&act.qkv, &act.qkv, &act.qo, &a.kc, &a.vc, rope, &state],
                        &u,
                        d.heads as u32,
                    );
                }
                (Some(src), _) => {
                    // q from the stream into qkv[0..w], k|v from the source into ctx-sized scratch.
                    b.matvec(a.q.as_ref().unwrap(), &act.h, &act.y, None, 0, 0, w, 0);
                    b.matvec(a.kv.as_ref().unwrap(), src, &act.qkv, None, 0, 0, 2 * w, 0);
                    let u = [
                        d.head_dim as u32,
                        w as u32,
                        0,
                        0,
                        (d.past + 1) as u32,
                        row as u32,
                        (1.0 / (d.head_dim as f32).sqrt()).to_bits(),
                        pos,
                    ];
                    b.push(
                        "rope",
                        &[&act.y, &act.qkv, &act.qo, &a.kc, &a.vc, rope, &state],
                        &u,
                        d.heads as u32,
                    );
                }
                _ => unreachable!(),
            }
            let dummy = b.dummy.clone();
            let flags = a.sink.is_some() as u32 | (dad as u32) << 1;
            let u = [
                d.head_dim as u32,
                w as u32,
                (d.past + 1) as u32,
                d.past as u32,
                flags,
                pos,
                0,
                0,
            ];
            b.push(
                "attend",
                &[
                    &act.qo,
                    &a.kc,
                    &a.vc,
                    a.sink.as_ref().unwrap_or(&dummy),
                    &act.ctx,
                    &state,
                    &keep_buf,
                ],
                &u,
                d.heads as u32,
            );
            b.matvec(&a.o, &act.ctx, &act.y, None, 0, 0, d.model, 0);
            b.norm(&act.y, &a.post, None, x, d.model, 1);
        };
        let ffn = |b: &mut Builder, f: &Ffn, x: &wgpu::Buffer, act: &Act, d: Dims| {
            b.norm(x, &f.pre, None, &act.h, d.model, 0);
            b.matvec(&f.w1, &act.h, &act.ff, Some(&f.b1), 2, 0, d.hidden, 0);
            b.matvec(&f.w2, &act.ff, &act.y, Some(&f.b2), 0, 0, d.model, 0);
            b.norm(&act.y, &f.post, None, x, d.model, 1);
        };

        // Encoder (its stream buffer is filled from `enc_in` at the start of each frame).
        for l in &enc {
            attn(
                &mut b,
                &l.sa,
                &ea.x,
                &ea,
                None,
                ENCODER,
                POS_FRAME,
                &rope_frame,
                0,
                false,
            );
            ffn(&mut b, &l.ff, &ea.x, &ea, ENCODER);
        }
        b.norm(&ea.x, &enc_ln.0, Some(&enc_ln.1), &src, ENCODER.model, 2);

        // Temporal decoder input: mean of the previous frame's token embeddings.
        let m = TEMPORAL.model;
        let u = [
            m as u32,
            OUT_RVQ as u32,
            0,
            ((m as f32).sqrt() / OUT_RVQ as f32).to_bits(),
        ];
        let dummy = b.dummy.clone();
        b.push(
            ["gather0", "gather1", "gather2"][embed.fmt as usize],
            &[&embed.w, embed.s.as_ref().unwrap_or(&dummy), &tokens, &ta.x],
            &u,
            (m as u32).div_ceil(256),
        );
        for l in &tmp {
            attn(
                &mut b,
                &l.sa,
                &ta.x,
                &ta,
                None,
                TEMPORAL,
                POS_FRAME,
                &rope_frame,
                0,
                true,
            );
            attn(
                &mut b,
                l.ca.as_ref().unwrap(),
                &ta.x,
                &ta,
                Some(&src),
                TEMPORAL,
                POS_FRAME,
                &rope_frame,
                0,
                false,
            );
            ffn(&mut b, &l.ff, &ta.x, &ta, TEMPORAL);
        }

        // Depth decoder, 12 codebooks.
        for r in 0..OUT_RVQ {
            let input = if r == 0 {
                &ta.x
            } else {
                let u = [m as u32, 1, (r - 1) as u32, (m as f32).sqrt().to_bits()];
                b.push(
                    ["gather0", "gather1", "gather2"][embed.fmt as usize],
                    &[&embed.w, embed.s.as_ref().unwrap_or(&dummy), &tokens, &gin],
                    &u,
                    (m as u32).div_ceil(256),
                );
                &gin
            };
            b.matvec(&adapter, input, &da.x, None, 0, 0, DEPTH.model, 0);
            for l in &dep {
                attn(
                    &mut b,
                    &l.sa,
                    &da.x,
                    &da,
                    None,
                    DEPTH,
                    r as u32,
                    &rope_depth,
                    r,
                    false,
                );
                ffn(&mut b, &l.ff, &da.x, &da, DEPTH);
            }
            b.norm(&da.x, &dep_ln.0, Some(&dep_ln.1), &da.h, DEPTH.model, 2);
            let lo = config::NUM_RESERVED_TOKENS + r * config::CODEBOOK_SIZE;
            b.matvec(
                &to_logits,
                &da.h,
                &logits,
                Some(&logits_bias),
                4,
                lo,
                1024,
                0,
            );
            b.push(
                "sample",
                &[&logits, &noise, &forced, &tokens, &dbg, &samp],
                &[r as u32, lo as u32, 0, 0],
                1,
            );
        }

        ensure!(
            ld.bufs.is_empty(),
            "unused tensors: {:?}",
            ld.bufs.keys().take(5).collect::<Vec<_>>()
        );
        let pipes = std::mem::take(&mut b.pipes);
        let cmds = std::mem::take(&mut b.cmds);
        let enc_stream = ea.x.clone();
        Ok(Self {
            gpu,
            fmt,
            pipes,
            cmds,
            cond_style,
            cond_dense,
            cond_regular,
            enc_in,
            state,
            rope_frame,
            noise,
            forced,
            tokens,
            dbg,
            caches,
            samp,
            enc_stream,
            frame: 0,
        })
    }

    /// Encoder input embedding of one conditioning frame (CPU, f16 tables).
    pub fn embed_conditioning(&self, cond: &[i32; config::COND_CHANNELS]) -> Vec<f32> {
        let m = ENCODER.model;
        let se = config::STYLE_EMBED;
        let mut style = vec![0.0f32; se];
        for r in 0..config::STYLE_RVQ {
            let row = cond[r] as usize + r * config::STYLE_ROWS_PER_LEVEL;
            for (a, b) in style
                .iter_mut()
                .zip(&self.cond_style[row * se..(row + 1) * se])
            {
                *a += b.to_f32();
            }
        }
        let mut out = vec![0.0f32; m];
        for (o, v) in out.iter_mut().enumerate() {
            let row = &self.cond_dense[o * se..(o + 1) * se];
            *v = row.iter().zip(&style).map(|(w, x)| w.to_f32() * x).sum();
        }
        let mut regular = vec![0.0f32; m];
        let mut offset = 0usize;
        for (c, rows) in config::REGULAR_ROWS.iter().enumerate() {
            let row = offset + cond[config::STYLE_RVQ + c] as usize;
            for (a, b) in regular
                .iter_mut()
                .zip(&self.cond_regular[row * m..(row + 1) * m])
            {
                *a += b.to_f32();
            }
            offset += rows;
        }
        let n = config::REGULAR_ROWS.len() as f32;
        out.iter()
            .zip(&regular)
            .map(|(a, b)| 0.5 * (a + b / n))
            .collect()
    }

    /// The GPU in use, for example "Apple M4 (Metal)".
    pub fn adapter(&self) -> String {
        format!("{} ({})", self.gpu.adapter_name, self.gpu.backend)
    }

    /// Clears the stream (caches, previous tokens, frame counter).
    pub fn reset(&mut self) {
        let q = &self.gpu.queue;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for c in &self.caches {
            enc.clear_buffer(c, 0, None);
        }
        enc.clear_buffer(&self.tokens, 0, None);
        q.submit([enc.finish()]);
        self.frame = 0;
    }

    /// One frame. `noise` holds the 12 Gumbel windows (12 x 1024) from
    /// [`music_m_core::sample::Sampler`]; `forced[r] >= 0` replaces sampling.
    /// Returns the 12 tokens (full-vocabulary ids) and, if `logits`, the soft-capped logits.
    pub async fn step(
        &mut self,
        cond: &[i32; config::COND_CHANNELS],
        noise: &[f32],
        forced: &[i32; OUT_RVQ],
        top_k: usize,
        temperature: f32,
        logits: bool,
    ) -> Result<([i32; OUT_RVQ], Option<Vec<f32>>)> {
        ensure!(noise.len() == OUT_RVQ * 1024, "noise must be 12 x 1024");
        let g = &*self.gpu;
        g.queue.write_buffer(
            &self.samp,
            0,
            bytemuck::cast_slice(&[top_k as f32, temperature, 0.0, 0.0]),
        );
        g.queue.write_buffer(
            &self.enc_in,
            0,
            bytemuck::cast_slice(&self.embed_conditioning(cond)),
        );
        g.queue.write_buffer(
            &self.state,
            0,
            bytemuck::cast_slice(&[self.frame as u32, 0, 0, 0]),
        );
        g.queue.write_buffer(
            &self.rope_frame,
            0,
            bytemuck::cast_slice(&rope_row(self.frame)),
        );
        g.queue
            .write_buffer(&self.noise, 0, bytemuck::cast_slice(noise));
        g.queue
            .write_buffer(&self.forced, 0, bytemuck::cast_slice(forced));
        let mut enc = g.device.create_command_encoder(&Default::default());
        // The encoder stream starts from the conditioning embedding.
        enc.copy_buffer_to_buffer(
            &self.enc_in,
            0,
            &self.enc_stream,
            0,
            (ENCODER.model * 4) as u64,
        );
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let mut last = usize::MAX;
            for c in &self.cmds {
                if c.pipe != last {
                    pass.set_pipeline(&self.pipes[c.pipe]);
                    last = c.pipe;
                }
                pass.set_bind_group(0, &c.bind, &[]);
                pass.dispatch_workgroups(c.groups, 1, 1);
            }
        }
        let tok_bytes = (OUT_RVQ * 4) as u64;
        let dbg_bytes = if logits {
            (OUT_RVQ * 1024 * 4) as u64
        } else {
            0
        };
        let staging = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("step readback"),
            size: tok_bytes + dbg_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&self.tokens, 0, &staging, 0, tok_bytes);
        if logits {
            enc.copy_buffer_to_buffer(&self.dbg, 0, &staging, tok_bytes, dbg_bytes);
        }
        g.queue.submit([enc.finish()]);
        let bytes = map_read(g, &staging).await?;
        let toks: Vec<i32> = bytemuck::pod_collect_to_vec(&bytes[..tok_bytes as usize]);
        let lg = logits.then(|| bytemuck::pod_collect_to_vec(&bytes[tok_bytes as usize..]));
        self.frame += 1;
        let mut out = [0i32; OUT_RVQ];
        out.copy_from_slice(&toks);
        Ok((out, lg))
    }
}
