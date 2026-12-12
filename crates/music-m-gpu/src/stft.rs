//! The encoder's STFT on the GPU.
//!
//! The CPU version is a direct 480x960 DFT in f64: 3.7M multiply-accumulates
//! per code frame, with no state carried between frames. That makes it the
//! cleanest heavy kernel to move off the CPU: the window/cos/sin tables are
//! uploaded once, a frame's audio goes up in one write, the whole batch of
//! windows is computed in one dispatch, and the spectrogram comes back in one
//! read. Nothing else crosses the bus.

use crate::gpu::Gpu;
use anyhow::{Result, ensure};
use music_m_core::codec::Frame;
use music_m_core::encoder::{STFT_BINS, STFT_HOP, STFT_N};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const N: usize = STFT_N;
const BINS: usize = STFT_BINS;
const WIN_F32: usize = N * 2; // N stereo samples, interleaved
const OUT_F32: usize = BINS * 4; // re_l, im_l, re_r, im_r

const STFT: &str = r#"
struct P { windows: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read_write> cs: array<f32>;
@group(0) @binding(3) var<storage, read_write> sn: array<f32>;
@group(0) @binding(4) var<storage, read_write> win: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let id = g.x;
  let total = p.windows * 960u;   // 2 channels * 480 bins per window
  if (id >= total) { return; }
  let w = id / 960u;
  let r = id - w * 960u;
  let ch = r / 480u;
  let k = r - ch * 480u;
  var re = 0.0;
  var im = 0.0;
  for (var n = 0u; n < 960u; n = n + 1u) {
    let xn = x[w * 1920u + n * 2u + ch] * win[n];
    let i = (k * n) % 960u;
    re += xn * cs[i];
    im -= xn * sn[i];
  }
  let o = w * 1920u + k * 4u + ch * 2u;
  out[o] = re;
  out[o + 1u] = im;
}
"#;

pub struct GpuStft {
    gpu: Arc<Gpu>,
    pipe: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    x: wgpu::Buffer,
    out: wgpu::Buffer,
    u: wgpu::Buffer,
    cap: usize,
}

impl GpuStft {
    /// `cap` is the maximum number of 960-sample windows handled in one call.
    /// The live encoder produces four per 40 ms frame, so eight leaves room.
    pub fn new(gpu: Arc<Gpu>, cap: usize) -> Self {
        let cs: Vec<f32> = (0..N)
            .map(|i| (2.0 * std::f64::consts::PI * i as f64 / N as f64).cos() as f32)
            .collect();
        let sn: Vec<f32> = (0..N)
            .map(|i| (2.0 * std::f64::consts::PI * i as f64 / N as f64).sin() as f32)
            .collect();
        let win: Vec<f32> = (0..N)
            .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N as f64).cos()) as f32)
            .collect();
        let csb = gpu.upload("stft.cos", bytemuck::cast_slice(&cs));
        let snb = gpu.upload("stft.sin", bytemuck::cast_slice(&sn));
        let winb = gpu.upload("stft.win", bytemuck::cast_slice(&win));
        let x = gpu.zeros("stft.x", cap * WIN_F32);
        let out = gpu.zeros("stft.out", cap * OUT_F32);
        let u = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("stft.params"),
                contents: bytemuck::cast_slice(&[0u32; 4]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let pipe = gpu.pipeline("stft", STFT);
        let bind = gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("stft"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: x.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: csb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: snb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: winb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: u.as_entire_binding(),
                    },
                ],
            });
        Self {
            gpu,
            pipe,
            bind,
            x,
            out,
            u,
            cap,
        }
    }

    /// Computes `windows.len()` STFT frames in one dispatch. Each window is
    /// `STFT_N * 2` interleaved stereo samples. Returns `[480 bins][4]`.
    pub fn frames(&self, windows: &[&[f32]]) -> Result<Vec<Frame>> {
        ensure!(
            !windows.is_empty() && windows.len() <= self.cap,
            "STFT batch of {} exceeds capacity {}",
            windows.len(),
            self.cap
        );
        let mut data = Vec::with_capacity(windows.len() * WIN_F32);
        for w in windows {
            ensure!(w.len() == WIN_F32, "STFT window must be {WIN_F32} f32");
            data.extend_from_slice(w);
        }
        self.gpu
            .queue
            .write_buffer(&self.x, 0, bytemuck::cast_slice(&data));
        self.gpu.queue.write_buffer(
            &self.u,
            0,
            bytemuck::cast_slice(&[windows.len() as u32, 0, 0, 0]),
        );
        let groups = (windows.len() * 2 * BINS).div_ceil(64);
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(groups as u32, 1, 1);
        }
        self.gpu.queue.submit([enc.finish()]);
        let raw = pollster::block_on(
            self.gpu
                .read(&self.out, (windows.len() * OUT_F32 * 4) as u64),
        )?;
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|x| f32::from_ne_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        Ok(vals
            .chunks_exact(OUT_F32)
            .map(|c| Frame {
                f: BINS,
                c: 4,
                v: c.to_vec(),
            })
            .collect())
    }
}

/// Samples consumed between successive STFT windows (interleaved f32 count).
pub const WINDOW_STRIDE_F32: usize = STFT_HOP * 2;
