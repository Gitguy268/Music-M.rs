//! F32 GEMM on the GPU, for the SpectroStream codec.
//!
//! The tiled kernel is the standard WebGPU shared-memory tiling used by ONNX
//! Runtime Web (`gemm-dense-f32-tiled-reg.wgsl`) and wgpu's own matmul
//! examples. The direct kernel is the same operation without staging: the
//! codec's matrices are thin (m as small as 1, k up to 1536), so staging can
//! cost more than it saves. `gemmbench` measures both against the CPU `gemm`
//! crate before anything is wired into the decoder.

use crate::gpu::Gpu;
use anyhow::Result;
use std::sync::Arc;
use std::time::Instant;

/// `C[m][n] (+=) A[m][k] · B[k][n]`, with row strides `rsa` / `rsc`.
///
/// The body is shared by both kernels; `flags` bit 0 accumulates, bit 1 adds
/// a per-column bias, bit 2 applies ELU. A is row-major with leading `rsa`,
/// B is dense `[k][n]`, C is row-major with leading `rsc`.
const COMMON: &str = r#"
struct P {
  m: u32, k: u32, n: u32, rsa: u32,
  rsc: u32, flags: u32, a_off: u32, c_off: u32,
}
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<uniform> p: P;

fn finish(v_in: f32, row: u32, col: u32) {
  var v = v_in;
  if ((p.flags & 2u) != 0u) { v = v + bias[col]; }
  if ((p.flags & 4u) != 0u) { if (v <= 0.0) { v = exp(v) - 1.0; } }
  let idx = p.c_off + row * p.rsc + col;
  if ((p.flags & 1u) != 0u) { c[idx] = c[idx] + v; }
  else { c[idx] = v; }
}
"#;

/// ONNX Runtime Web style 16x16 workgroup tiling with workgroup memory.
pub const GEMM_TILED: &str = r#"
const T: u32 = 16u;
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wg.y * T + lid.y;
  let col = wg.x * T + lid.x;
  let li = lid.y * T + lid.x;
  var acc = 0.0;
  let tiles = (p.k + T - 1u) / T;
  for (var t = 0u; t < tiles; t = t + 1u) {
    let ak = t * T + lid.x;
    if (row < p.m && ak < p.k) { ta[li] = a[p.a_off + row * p.rsa + ak]; }
    else { ta[li] = 0.0; }
    let bk = t * T + lid.y;
    if (bk < p.k && col < p.n) { tb[li] = b[bk * p.n + col]; }
    else { tb[li] = 0.0; }
    workgroupBarrier();
    for (var i = 0u; i < T; i = i + 1u) {
      acc = acc + ta[lid.y * T + i] * tb[i * T + lid.x];
    }
    workgroupBarrier();
  }
  if (row < p.m && col < p.n) { finish(acc, row, col); }
}
"#;

/// One invocation per output element, no staging. Often wins on thin shapes.
pub const GEMM_DIRECT: &str = r#"
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = g.x;
  let total = p.m * p.n;
  if (idx >= total) { return; }
  let row = idx / p.n;
  let col = idx - row * p.n;
  var acc = 0.0;
  for (var k = 0u; k < p.k; k = k + 1u) {
    acc = acc + a[p.a_off + row * p.rsa + k] * b[k * p.n + col];
  }
  finish(acc, row, col);
}
"#;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Tiled,
    Direct,
}

/// One matrix multiply. All strides are in elements, not bytes.
pub struct Call<'a> {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub a: &'a [f32],
    pub rsa: usize,
    pub b: &'a [f32],
    /// Initial contents of C. Needed when accumulating into a bias frame.
    pub c0: Option<&'a [f32]>,
    pub rsc: usize,
    pub bias: Option<&'a [f32]>,
    pub accumulate: bool,
    pub elu: bool,
}

impl Call<'_> {
    fn flags(&self) -> u32 {
        (self.accumulate as u32) | ((self.bias.is_some() as u32) << 1) | ((self.elu as u32) << 2)
    }
}

struct Buffers {
    a: wgpu::Buffer,
    b: wgpu::Buffer,
    c: wgpu::Buffer,
    bias: wgpu::Buffer,
}

pub struct Gemm {
    gpu: Arc<Gpu>,
    tiled: wgpu::ComputePipeline,
    direct: wgpu::ComputePipeline,
    /// Same kernel with every storage binding declared `read_write`. wgpu
    /// rejects a pass that binds one buffer as both read-only and read-write,
    /// so a whole-frame graph that reuses activation buffers needs this.
    rw: wgpu::ComputePipeline,
}

impl Gemm {
    pub fn new(gpu: Arc<Gpu>) -> Self {
        let basis = format!("{COMMON}\n");
        let tiled = gpu.pipeline("codec.gemm.tiled", &(basis.clone() + GEMM_TILED));
        let direct = gpu.pipeline("codec.gemm.direct", &(basis + GEMM_DIRECT));
        let basis_rw = COMMON
            .replace("var<storage, read> a", "var<storage, read_write> a")
            .replace("var<storage, read> b", "var<storage, read_write> b")
            .replace("var<storage, read> bias", "var<storage, read_write> bias");
        let rw = gpu.pipeline("codec.gemm.rw", &(basis_rw + "\n" + GEMM_TILED));
        Self {
            gpu,
            tiled,
            direct,
            rw,
        }
    }

    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }

    /// All-`read_write` pipeline and its layout, for a frame graph that
    /// reuses activation buffers inside one compute pass.
    pub fn rw_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.rw
    }

    pub fn rw_layout(&self) -> wgpu::BindGroupLayout {
        self.rw.get_bind_group_layout(0)
    }

    fn pipeline(&self, mode: Mode) -> &wgpu::ComputePipeline {
        match mode {
            Mode::Tiled => &self.tiled,
            Mode::Direct => &self.direct,
        }
    }

    fn groups(&self, mode: Mode, c: &Call) -> (u32, u32, u32) {
        match mode {
            Mode::Tiled => ((c.n as u32).div_ceil(16), (c.m as u32).div_ceil(16), 1),
            Mode::Direct => (((c.m * c.n) as u32).div_ceil(64), 1, 1),
        }
    }

    fn buffers(&self, c: &Call) -> Buffers {
        let g = &self.gpu;
        Buffers {
            a: g.upload("codec.gemm.a", bytemuck::cast_slice(c.a)),
            b: g.upload("codec.gemm.b", bytemuck::cast_slice(c.b)),
            c: match c.c0 {
                Some(v) => g.upload("codec.gemm.c", bytemuck::cast_slice(v)),
                None => g.zeros("codec.gemm.c", c.m * c.rsc),
            },
            bias: match c.bias {
                Some(v) => g.upload("codec.gemm.bias", bytemuck::cast_slice(v)),
                None => g.zeros("codec.gemm.bias", c.n.max(1)),
            },
        }
    }

    fn bind(&self, mode: Mode, c: &Call, b: &Buffers) -> wgpu::BindGroup {
        let p = [
            c.m as u32,
            c.k as u32,
            c.n as u32,
            c.rsa as u32,
            c.rsc as u32,
            c.flags(),
            0,
            0,
        ];
        let u = self.gpu.uniform(&p);
        self.gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("codec.gemm"),
                layout: &self.pipeline(mode).get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: b.a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: b.b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b.c.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: b.bias.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: u.as_entire_binding(),
                    },
                ],
            })
    }

    /// Uploads once, dispatches `reps` times in one command buffer, reads C
    /// back once. `reps = 1` is the full per-call offload cost; large `reps`
    /// amortises the PCIe round trip and approximates a whole frame graph
    /// whose intermediate buffers stay on the GPU.
    pub async fn run_reps_async(
        &self,
        c: &Call<'_>,
        mode: Mode,
        reps: usize,
    ) -> Result<Vec<f32>> {
        let b = self.buffers(c);
        let bind = self.bind(mode, c, &b);
        let (gx, gy, gz) = self.groups(mode, c);
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(self.pipeline(mode));
            pass.set_bind_group(0, &bind, &[]);
            for _ in 0..reps.max(1) {
                pass.dispatch_workgroups(gx, gy, gz);
            }
        }
        self.gpu.queue.submit([enc.finish()]);
        let raw = self.gpu.read(&b.c, (c.m * c.rsc * 4) as u64).await?;
        Ok(raw
            .chunks_exact(4)
            .map(|x| f32::from_ne_bytes([x[0], x[1], x[2], x[3]]))
            .collect())
    }

    pub fn run_reps(&self, c: &Call<'_>, mode: Mode, reps: usize) -> Result<Vec<f32>> {
        pollster::block_on(self.run_reps_async(c, mode, reps))
    }

    pub fn run(&self, c: &Call<'_>, mode: Mode) -> Result<Vec<f32>> {
        self.run_reps(c, mode, 1)
    }
}

/// `(m, k, n, rsa, rsc)`.
pub type Shape = (usize, usize, usize, usize, usize);

struct Step {
    mode: Mode,
    bind: wgpu::BindGroup,
    groups: (u32, u32, u32),
    c: wgpu::Buffer,
    c_f32: usize,
}

/// A frame's worth of GEMMs compiled once: every buffer and bind group is
/// resident on the GPU, so running a frame is one command buffer and one
/// readback. This is the shape a real all-on-GPU codec would have.
pub struct Workload {
    steps: Vec<Step>,
}

fn pseudo(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u64)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed as u64)
                % 9973;
            (x as f32 / 9973.0 - 0.5) * 0.2
        })
        .collect()
}

impl Gemm {
    /// Compile the exact GEMM sequence of one frame. Buffers are created once;
    /// `run` only resubmits them, with no CPU<->GPU traffic in between.
    pub fn compile(&self, shapes: &[Shape], mode: Mode) -> Workload {
        let steps = shapes
            .iter()
            .enumerate()
            .map(|(i, &(m, k, n, rsa, rsc))| {
                let a = pseudo((m - 1) * rsa + k, (m * 31 + k * 17 + n + i) as u32);
                let b = pseudo(k * n, (n * 13 + i * 7) as u32);
                let call = Call {
                    m,
                    k,
                    n,
                    a: &a,
                    rsa,
                    b: &b,
                    c0: None,
                    rsc,
                    bias: None,
                    accumulate: false,
                    elu: false,
                };
                let bufs = self.buffers(&call);
                let bind = self.bind(mode, &call, &bufs);
                Step {
                    mode,
                    bind,
                    groups: self.groups(mode, &call),
                    c: bufs.c,
                    c_f32: m * rsc,
                }
            })
            .collect();
        Workload { steps }
    }

    /// One command buffer, all dispatches, one readback at the end. Returns
    /// the wall time in ms, which includes the GPU sync.
    pub fn run_workload(&self, w: &Workload) -> Result<f64> {
        let t = Instant::now();
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let mut last = None;
            for s in &w.steps {
                if last != Some(s.mode) {
                    pass.set_pipeline(self.pipeline(s.mode));
                    last = Some(s.mode);
                }
                pass.set_bind_group(0, &s.bind, &[]);
                pass.dispatch_workgroups(s.groups.0, s.groups.1, s.groups.2);
            }
        }
        self.gpu.queue.submit([enc.finish()]);
        if let Some(s) = w.steps.last() {
            pollster::block_on(self.gpu.read(&s.c, (s.c_f32 * 4) as u64))?;
        }
        Ok(t.elapsed().as_secs_f64() * 1000.0)
    }

    /// Same workload, but every dispatch gets its own compute pass. A real
    /// codec graph reuses activation buffers, which wgpu forbids binding as
    /// both read and read_write inside one usage scope, so pass isolation is
    /// the safe way to build it. Measuring the cost decides whether that is
    /// affordable.
    pub fn run_workload_passwise(&self, w: &Workload) -> Result<f64> {
        let t = Instant::now();
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for s in &w.steps {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(self.pipeline(s.mode));
            pass.set_bind_group(0, &s.bind, &[]);
            pass.dispatch_workgroups(s.groups.0, s.groups.1, s.groups.2);
        }
        self.gpu.queue.submit([enc.finish()]);
        if let Some(s) = w.steps.last() {
            pollster::block_on(self.gpu.read(&s.c, (s.c_f32 * 4) as u64))?;
        }
        Ok(t.elapsed().as_secs_f64() * 1000.0)
    }

    /// Does one compute pass honour write-then-read ordering between two
    /// dispatches when every storage binding is `read_write`? A whole-frame
    /// codec graph needs exactly this. Returns (max absolute error, ms).
    pub fn chain_test(&self) -> Result<(f32, f64)> {
        let (m, k, n) = (64usize, 64usize, 64usize);
        let a = pseudo(m * k, 1);
        let w1 = pseudo(k * n, 2);
        let w2 = pseudo(k * n, 3);
        let mut c1 = vec![0.0f32; m * n];
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0;
                for q in 0..k {
                    s += a[i * k + q] * w1[q * n + j];
                }
                c1[i * n + j] = s;
            }
        }
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0;
                for q in 0..k {
                    s += c1[i * k + q] * w2[q * n + j];
                }
                want[i * n + j] = s;
            }
        }

        let g = &self.gpu;
        let ab = g.upload("chain.a", bytemuck::cast_slice(&a));
        let w1b = g.upload("chain.w1", bytemuck::cast_slice(&w1));
        let w2b = g.upload("chain.w2", bytemuck::cast_slice(&w2));
        let c1b = g.zeros("chain.c1", m * n);
        let c2b = g.zeros("chain.c2", m * n);
        let bias = g.zeros("chain.bias", 1);
        let u = g.uniform(&[
            m as u32, k as u32, n as u32, k as u32, n as u32, 0, 0, 0,
        ]);
        let layout = self.rw.get_bind_group_layout(0);
        let make = |x: &wgpu::Buffer, y: &wgpu::Buffer, z: &wgpu::Buffer| {
            g.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: x.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: y.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: z.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: bias.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: u.as_entire_binding(),
                    },
                ],
            })
        };
        let b1 = make(&ab, &w1b, &c1b);
        let b2 = make(&c1b, &w2b, &c2b);

        let t = Instant::now();
        let mut enc = g.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.rw);
            pass.set_bind_group(0, &b1, &[]);
            pass.dispatch_workgroups(4, 4, 1);
            pass.set_bind_group(0, &b2, &[]);
            pass.dispatch_workgroups(4, 4, 1);
        }
        g.queue.submit([enc.finish()]);
        let raw = pollster::block_on(g.read(&c2b, (m * n * 4) as u64))?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let got: Vec<f32> = raw
            .chunks_exact(4)
            .map(|x| f32::from_ne_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        let err = got
            .iter()
            .zip(&want)
            .fold(0.0f32, |e, (x, y)| e.max((x - y).abs()));
        Ok((err, ms))
    }

    pub fn len(&self, w: &Workload) -> usize {
        w.steps.len()
    }
}
