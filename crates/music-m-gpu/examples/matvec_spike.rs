//! Spike: bandwidth of q4 / q8 / f16 matrix-vector kernels on this GPU.
use std::time::Instant;
use wgpu::util::DeviceExt;

const SHADER: &str = r#"
struct P { rows: u32, cols: u32, fmt: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> s: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
const TPR: u32 = TPR_;
const RPW: u32 = 256u / TPR_;
var<workgroup> part: array<f32, 256>;
fn scale(b: u32) -> f32 { return unpack2x16float(s[b >> 1u])[b & 1u]; }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let lane = li % TPR;
  let row = wg.x * RPW + li / TPR;
  let nb = p.cols / 32u;
  var acc = 0.0;
  if (row < p.rows) {
    for (var b = lane; b < nb; b += TPR) {
      let blk = row * nb + b;
      let xb = b * 32u;
      var sum = 0.0;
      if (p.fmt == 0u) { // q4: 4 words per block; word k: low nibbles = 8k..8k+3, high = 8k+4..8k+7
        let xv = xb / 4u;
        for (var k = 0u; k < 4u; k++) {
          let word = w[blk * 4u + k];
          let lo = unpack4x8unorm(word & 0x0f0f0f0fu) * 255.0 - 8.0;
          let hi = unpack4x8unorm((word >> 4u) & 0x0f0f0f0fu) * 255.0 - 8.0;
          sum += dot(lo, x[xv + 2u * k]) + dot(hi, x[xv + 2u * k + 1u]);
        }
        acc += sum * scale(blk);
      } else if (p.fmt == 1u) { // q8: 8 words per block
        for (var k = 0u; k < 8u; k++) {
          let v = unpack4x8snorm(w[blk * 8u + k]);
          sum += dot(v, x[xb / 4u + k]);
        }
        acc += sum * scale(blk);
      } else { // f16: 16 words per block
        for (var k = 0u; k < 8u; k++) {
          let v = vec4<f32>(unpack2x16float(w[blk * 16u + 2u * k]), unpack2x16float(w[blk * 16u + 2u * k + 1u]));
          sum += dot(v, x[xb / 4u + k]);
        }
        acc += sum;
      }
    }
  }
  part[li] = acc;
  workgroupBarrier();
  for (var off = TPR / 2u; off > 0u; off >>= 1u) {
    if (lane < off) { part[li] += part[li + off]; }
    workgroupBarrier();
  }
  if (lane == 0u && row < p.rows) { y[row] = part[li]; }
}
"#;

fn main() {
    pollster::block_on(run());
}

async fn run() {
    let inst = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = inst
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .unwrap();
    println!("adapter: {:?}", adapter.get_info().name);
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
    limits.max_buffer_size = adapter.limits().max_buffer_size;
    let (dev, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        })
        .await
        .unwrap();
    for (rows, cols) in [(8192u32, 3072u32), (3072, 8192), (1024, 1024)] {
        for fmt in [0u32, 1, 2] {
            let words_per_block = [4u32, 8, 16][fmt as usize];
            let nblk = (rows * cols / 32) as usize;
            let wdata: Vec<u32> = (0..nblk * words_per_block as usize)
                .map(|i| (i as u32).wrapping_mul(2654435761))
                .collect();
            let sdata: Vec<u32> = vec![0x3c00_3c00; nblk.div_ceil(2)];
            let x: Vec<f32> = (0..cols).map(|i| (i % 7) as f32 * 0.1).collect();
            let wb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&wdata),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let sb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&sdata),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let xb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&x),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let yb = dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: rows as u64 * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let pb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&[rows, cols, fmt, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bytes = (wdata.len() * 4 + if fmt < 2 { sdata.len() * 4 } else { 0 }) as f64;
            for tpr in [4u32, 8, 16, 32] {
                let src = SHADER.replace("TPR_", &format!("{tpr}u"));
                let m = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
                let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &m,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipe.get_bind_group_layout(0),
                    entries: &[&wb, &sb, &xb, &yb, &pb]
                        .iter()
                        .enumerate()
                        .map(|(i, b)| wgpu::BindGroupEntry {
                            binding: i as u32,
                            resource: b.as_entire_binding(),
                        })
                        .collect::<Vec<_>>(),
                });
                let iters = 200;
                let groups = rows.div_ceil(256 / tpr);
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let mut enc = dev.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&pipe);
                        pass.set_bind_group(0, &bg, &[]);
                        for _ in 0..iters {
                            pass.dispatch_workgroups(groups, 1, 1);
                        }
                    }
                    let t = Instant::now();
                    queue.submit([enc.finish()]);
                    dev.poll(wgpu::PollType::Wait {
                        submission_index: None,
                        timeout: None,
                    })
                    .unwrap();
                    best = best.min(t.elapsed().as_secs_f64());
                }
                println!(
                    "{rows}x{cols} {} tpr {tpr:2}: {:7.1} us/matvec  {:6.1} GB/s",
                    ["q4 ", "q8 ", "f16"][fmt as usize],
                    best / iters as f64 * 1e6,
                    bytes * iters as f64 / best / 1e9
                );
            }
        }
    }
}
