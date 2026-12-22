//! `music-m gemmbench`: is it worth moving the SpectroStream matmuls to the GPU?
//!
//! It records the exact `(m, k, n, rsa, rsc)` of every GEMM in one decode and
//! one encode frame, then times three ways of doing them:
//!
//!   * `cpu`       — the `gemm` crate kernel the codec uses today;
//!   * `offload`   — one upload + one dispatch + one readback per GEMM, i.e.
//!     the naive "put the heavy math on the GPU" reading;
//!   * `resident`  — many dispatches in one command buffer with one readback,
//!     i.e. a whole frame graph whose activations stay on GPU.
//!
//! The last number is the one that matters: the community's wgpu GEMM backends
//! (e.g. oxillama-gpu) found that repeated small dispatches never beat the CPU
//! path once the PCIe round trip is paid, and left those kernels unwired.

use anyhow::{Context, Result};
use music_m_core::codec::{Decoder, gemm_cpu_ref, gemm_stats};
use music_m_core::config::IN_RVQ;
use music_m_core::encoder::Encoder;
use music_m_core::encoder::{STFT_HOP, STFT_N};
use music_m_core::store::Store;
use music_m_gpu::Engine;
use music_m_gpu::GpuStft;
use music_m_gpu::gemm::{Call, Gemm, Mode};
use music_m_gpu::gpu::Gpu;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

type Shape = (usize, usize, usize, usize, usize);

/// Deterministic, small-valued data so f32 accumulation stays in a sane range.
fn fill(n: usize, seed: u32) -> Vec<f32> {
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

fn time_ms<F: FnMut()>(mut f: F, iters: usize) -> f64 {
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    t.elapsed().as_secs_f64() * 1000.0 / iters as f64
}

fn grouped(shapes: &[Shape]) -> Vec<(Shape, usize)> {
    let mut m: BTreeMap<Shape, usize> = BTreeMap::new();
    for &s in shapes {
        *m.entry(s).or_insert(0) += 1;
    }
    m.into_iter().collect()
}

struct Row {
    shape: Shape,
    count: usize,
    cpu_ms: f64,
    offload_tiled: f64,
    offload_direct: f64,
    resident_tiled: f64,
    resident_direct: f64,
    max_abs_err: f32,
    max_rel_err: f32,
}

fn measure(gemm: &Gemm, shape: Shape, count: usize, iters: usize, reps: usize) -> Result<Row> {
    let (m, k, n, rsa, rsc) = shape;
    let a = fill((m - 1) * rsa + k, (m * 31 + k * 17 + n) as u32);
    let b = fill(k * n, (n * 13 + 7) as u32);
    let c0 = fill((m - 1) * rsc + n, 999);

    // Golden: the codec's own CPU kernel, on the same strides.
    let mut cpu = c0.clone();
    gemm_cpu_ref(m, k, n, &a, rsa, &b, &mut cpu, rsc);

    let mut call = Call {
        m,
        k,
        n,
        a: &a,
        rsa,
        b: &b,
        c0: Some(&c0),
        rsc,
        bias: None,
        accumulate: true,
        elu: false,
    };

    // Numerical check for both kernels, against the CPU result.
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for mode in [Mode::Tiled, Mode::Direct] {
        let got = gemm.run(&call, mode)?;
        for (g, e) in got.iter().zip(cpu.iter()) {
            let d = (g - e).abs();
            max_abs = max_abs.max(d);
            max_rel = max_rel.max(d / (e.abs() + 1e-4));
        }
    }

    let cpu_ms = time_ms(
        || {
            let mut c = c0.clone();
            gemm_cpu_ref(m, k, n, &a, rsa, &b, &mut c, rsc);
        },
        iters,
    );

    let offload_tiled = time_ms(
        || {
            gemm.run(&call, Mode::Tiled).unwrap();
        },
        iters,
    );
    let offload_direct = time_ms(
        || {
            gemm.run(&call, Mode::Direct).unwrap();
        },
        iters,
    );

    // Resident activations: accumulate=false so repeated dispatches overwrite
    // instead of growing the values; timing is what we are after here.
    call.accumulate = false;
    call.c0 = None;
    let resident_tiled = time_ms(
        || {
            gemm.run_reps(&call, Mode::Tiled, reps).unwrap();
        },
        iters,
    ) / reps as f64;
    let resident_direct = time_ms(
        || {
            gemm.run_reps(&call, Mode::Direct, reps).unwrap();
        },
        iters,
    ) / reps as f64;

    Ok(Row {
        shape,
        count,
        cpu_ms,
        offload_tiled,
        offload_direct,
        resident_tiled,
        resident_direct,
        max_abs_err: max_abs,
        max_rel_err: max_rel,
    })
}

pub fn run(
    model: &Path,
    iters: usize,
    reps: usize,
    engine: bool,
    json_path: Option<&Path>,
) -> Result<()> {
    let codec = model.join("spectrostream/codec.safetensors");
    let mut s = Store::new();
    s.add_file(&codec, "")
        .with_context(|| format!("read {}", codec.display()))?;
    let s: &'static Store = Box::leak(Box::new(s));

    let mut dec = Decoder::load(s, "")?;
    let mut enc = Encoder::load(s, "", IN_RVQ)?;
    let codes: Vec<i32> = (0..12).map(|i| (i * 77 + 5) % 1024).collect();
    let mut audio = dec.step(&codes);
    enc.push(&audio);
    for _ in 0..4 {
        audio = dec.step(&codes);
        enc.push(&audio);
    }

    gemm_stats::log_shapes(true);
    audio = dec.step(&codes);
    let dec_shapes = gemm_stats::take_shapes();
    enc.push(&audio);
    let enc_shapes = gemm_stats::take_shapes();
    gemm_stats::log_shapes(false);

    let gpu = Arc::new(pollster::block_on(Gpu::new())?);
    let gemm = Gemm::new(gpu.clone());
    let chain = {
        let (err, ms) = gemm.chain_test()?;
        println!("single-pass write->read chain: max abs err {err:.3e} ({ms:.2} ms)");
        println!(
            "  => {}",
            if err < 1e-3 {
                "ordered; a whole-frame graph can use one compute pass"
            } else {
                "NOT ordered; a whole-frame graph needs separate passes"
            }
        );
        json!({ "max_abs_err": err, "ms": ms, "ordered": err < 1e-3 })
    };
    let stft = {
        let audio: Vec<f32> = (0..(STFT_N + 3 * STFT_HOP) * 2)
            .map(|i| ((i as u64).wrapping_mul(7919) % 1000) as f32 / 1000.0 - 0.5)
            .collect();
        let windows: Vec<&[f32]> = (0..4)
            .map(|w| &audio[w * STFT_HOP * 2..w * STFT_HOP * 2 + STFT_N * 2])
            .collect();
        let cpu: Vec<_> = windows.iter().map(|w| enc.stft_frame(w)).collect();
        let gs = GpuStft::new(gpu.clone(), 8);
        let got = gs.frames(&windows)?;
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        for (a, b) in got.iter().zip(cpu.iter()) {
            for (x, y) in a.v.iter().zip(&b.v) {
                let d = (x - y).abs();
                max_abs = max_abs.max(d);
                max_rel = max_rel.max(d / (y.abs() + 1e-3));
            }
        }
        let cpu_ms = time_ms(
            || {
                for w in &windows {
                    enc.stft_frame(w);
                }
            },
            20,
        );
        let gpu_ms = time_ms(
            || {
                gs.frames(&windows).unwrap();
            },
            20,
        );
        println!(
            "STFT (4 windows): CPU f64 {cpu_ms:.3} ms -> GPU f32 {gpu_ms:.3} ms; max abs {max_abs:.3e}, rel {max_rel:.3e}"
        );
        json!({
            "windows": 4,
            "cpu_ms": cpu_ms,
            "gpu_ms": gpu_ms,
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
        })
    };
    let enc_bench = {
        let pcm: Vec<f32> = (0..3840)
            .map(|i| ((i as u64).wrapping_mul(7919) % 1000) as f32 / 1000.0 - 0.5)
            .collect();
        let mut e_cpu = Encoder::load(s, "", IN_RVQ)?;
        let mut e_gpu = Encoder::load(s, "", IN_RVQ)?;
        let gs = GpuStft::new(gpu.clone(), 8);
        let mut buf: Vec<f32> = Vec::new();
        let mut gpu_step = |buf: &mut Vec<f32>| {
            buf.extend_from_slice(&pcm);
            let mut off = 0usize;
            let mut starts = Vec::new();
            while buf.len() - off >= STFT_N * 2 {
                starts.push(off);
                off += STFT_HOP * 2;
            }
            if !starts.is_empty() {
                let spec = {
                    let w: Vec<&[f32]> = starts.iter().map(|&o| &buf[o..o + STFT_N * 2]).collect();
                    gs.frames(&w).unwrap()
                };
                buf.drain(..off);
                e_gpu.push_frames(spec);
            }
        };
        for _ in 0..12 {
            e_cpu.push(&pcm);
            gpu_step(&mut buf);
        }
        let cpu_ms = time_ms(
            || {
                e_cpu.push(&pcm);
            },
            100,
        );
        let gpu_ms = time_ms(|| gpu_step(&mut buf), 100);
        println!(
            "encoder frame: CPU {cpu_ms:.3} ms -> GPU STFT {gpu_ms:.3} ms ({:.2}x)",
            cpu_ms / gpu_ms
        );
        json!({ "cpu_ms": cpu_ms, "gpu_stft_ms": gpu_ms, "speedup": cpu_ms / gpu_ms })
    };
    println!("adapter: {} ({})", gpu.adapter_name, gpu.backend);
    println!(
        "one frame: {} decode GEMMs, {} encode GEMMs; {} distinct shapes; {} iters, {} dispatches per batch\n",
        dec_shapes.len(),
        enc_shapes.len(),
        grouped(&[dec_shapes.clone(), enc_shapes.clone()].concat()).len(),
        iters,
        reps
    );

    let all = [dec_shapes.clone(), enc_shapes.clone()].concat();
    let shapes = grouped(&all);
    let mut rows = Vec::new();
    for (shape, count) in shapes {
        rows.push(measure(&gemm, shape, count, iters, reps)?);
    }

    println!(
        "{:>5} {:>5} {:>5} {:>5} {:>5} {:>4} | {:>8} {:>9} {:>9} {:>9} {:>9} | {:>9}",
        "m",
        "k",
        "n",
        "rsa",
        "rsc",
        "x",
        "cpu ms",
        "off tiled",
        "off dir",
        "res tiled",
        "res dir",
        "max abs"
    );
    for r in &rows {
        let (m, k, n, rsa, rsc) = r.shape;
        println!(
            "{:>5} {:>5} {:>5} {:>5} {:>5} {:>4} | {:>8.3} {:>9.3} {:>9.3} {:>9.3} {:>9.3} | {:>9.2e}",
            m,
            k,
            n,
            rsa,
            rsc,
            r.count,
            r.cpu_ms,
            r.offload_tiled,
            r.offload_direct,
            r.resident_tiled,
            r.resident_direct,
            r.max_abs_err
        );
    }

    let sum = |f: &dyn Fn(&Row) -> f64| -> f64 { rows.iter().map(|r| r.count as f64 * f(r)).sum() };
    let cpu_total = sum(&|r| r.cpu_ms);
    let off_t = sum(&|r| r.offload_tiled);
    let off_d = sum(&|r| r.offload_direct);
    let res_t = sum(&|r| r.resident_tiled);
    let res_d = sum(&|r| r.resident_direct);
    let dec_cpu: f64 = rows
        .iter()
        .map(|r| {
            let c = dec_shapes.iter().filter(|&&s| s == r.shape).count() as f64;
            c * r.cpu_ms
        })
        .sum();
    let enc_cpu: f64 = cpu_total - dec_cpu;

    println!("\nper-frame totals (ms, weighted by calls per frame)");
    println!(
        "  CPU gemm crate          : {cpu_total:.3}  (decode {dec_cpu:.3} / encode {enc_cpu:.3})"
    );
    println!("  GPU, per-GEMM offload   : tiled {off_t:.3} / direct {off_d:.3}");
    println!("  GPU, whole-frame graph  : tiled {res_t:.3} / direct {res_d:.3}");
    println!(
        "  numeric agreement       : max abs {:.3e}, max rel {:.3e}",
        rows.iter().fold(0.0f32, |a, r| a.max(r.max_abs_err)),
        rows.iter().fold(0.0f32, |a, r| a.max(r.max_rel_err))
    );
    if off_t.min(off_d) > cpu_total {
        println!("  => per-GEMM offload is SLOWER than CPU. Do not wire it in.");
    }
    if res_t.min(res_d) < cpu_total {
        println!("  => an all-on-GPU frame graph is worth building.");
    } else {
        println!("  => even a resident frame graph does not beat CPU here.");
    }

    // Does a resident codec frame fit beside the transformer? Two devices
    // give two independent queues, so the workloads can overlap on the GPU
    // instead of queueing behind each other outside the compute cores.
    let mut allocation = None;
    if engine {
        let mut eng = pollster::block_on(Engine::open(&model.join("q8"), 42))?;
        let input: Vec<i32> = (0..IN_RVQ as i32).map(|i| (i * 131 + 7) % 1024).collect();
        for _ in 0..10 {
            pollster::block_on(eng.step(Some(&input)))?;
        }
        let gpu2 = Arc::new(pollster::block_on(Gpu::new())?);
        let gemm2 = Arc::new(Gemm::new(gpu2.clone()));
        let wl = Arc::new(gemm2.compile(&all, Mode::Tiled));
        for _ in 0..3 {
            gemm2.run_workload(&wl)?;
        }

        let n = iters.max(8);
        let t_eng = time_ms(
            || {
                pollster::block_on(eng.step(Some(&input))).unwrap();
            },
            n,
        );
        let t_wl = time_ms(
            || {
                gemm2.run_workload(&wl).unwrap();
            },
            n,
        );
        let t_seq = time_ms(
            || {
                pollster::block_on(eng.step(Some(&input))).unwrap();
                gemm2.run_workload(&wl).unwrap();
            },
            n,
        );
        let t_par = time_ms(
            || {
                let g = gemm2.clone();
                let w = wl.clone();
                let h = std::thread::spawn(move || g.run_workload(&w).unwrap());
                pollster::block_on(eng.step(Some(&input))).unwrap();
                h.join().unwrap();
            },
            n,
        );
        let t_pass = time_ms(
            || {
                gemm2.run_workload_passwise(&wl).unwrap();
            },
            n,
        );
        let t_par_pass = time_ms(
            || {
                let g = gemm2.clone();
                let w = wl.clone();
                let h = std::thread::spawn(move || g.run_workload_passwise(&w).unwrap());
                pollster::block_on(eng.step(Some(&input))).unwrap();
                h.join().unwrap();
            },
            n,
        );
        println!(
            "\nframe on the GPU: {} dispatches, one command buffer, one readback",
            gemm2.len(&wl)
        );
        println!("  transformer alone        : {t_eng:.2} ms");
        println!("  codec frame alone        : {t_wl:.2} ms");
        println!("  codec, isolated passes   : {t_pass:.2} ms");
        println!("  sequential, two devices  : {t_seq:.2} ms");
        println!("  concurrent, two queues   : {t_par:.2} ms");
        println!("  concurrent, passwise     : {t_par_pass:.2} ms");
        if t_par_pass <= 40.0 {
            println!("  => a resident codec frame fits the 40 ms budget beside the transformer.");
        } else {
            println!(
                "  => a resident codec frame does NOT fit the 40 ms budget beside the transformer."
            );
        }
        allocation = Some(json!({
            "dispatches_per_frame": gemm2.len(&wl),
            "transformer_ms": t_eng,
            "codec_frame_ms": t_wl,
            "codec_passwise_ms": t_pass,
            "sequential_ms": t_seq,
            "concurrent_ms": t_par,
            "concurrent_passwise_ms": t_par_pass,
            "fits_40ms": t_par_pass <= 40.0,
        }));
    }

    if let Some(p) = json_path {
        let shapes_json: Vec<_> = rows
            .iter()
            .map(|r| {
                let (m, k, n, rsa, rsc) = r.shape;
                json!({
                    "m": m, "k": k, "n": n, "rsa": rsa, "rsc": rsc,
                    "calls_per_frame": r.count,
                    "cpu_ms": r.cpu_ms,
                    "offload_tiled_ms": r.offload_tiled,
                    "offload_direct_ms": r.offload_direct,
                    "resident_tiled_ms": r.resident_tiled,
                    "resident_direct_ms": r.resident_direct,
                    "max_abs_err": r.max_abs_err,
                    "max_rel_err": r.max_rel_err,
                })
            })
            .collect();
        let out = json!({
            "adapter": gpu.adapter_name,
            "backend": gpu.backend,
            "iters": iters,
            "batch_reps": reps,
            "decode_gemms": dec_shapes.len(),
            "encode_gemms": enc_shapes.len(),
            "per_frame_ms": {
                "cpu": cpu_total,
                "cpu_decode": dec_cpu,
                "cpu_encode": enc_cpu,
                "offload_tiled": off_t,
                "offload_direct": off_d,
                "resident_tiled": res_t,
                "resident_direct": res_d,
            },
            "shapes": shapes_json,
            "chain": chain,
            "stft": stft,
            "encoder_frame": enc_bench,
            "allocation": allocation,
        });
        std::fs::write(p, serde_json::to_string_pretty(&out)?)?;
        println!("\nwrote {}", p.display());
    }
    Ok(())
}
