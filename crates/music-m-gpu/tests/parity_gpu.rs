//! The GPU transformer against upstream MLX (f32) golden data.
//! Weights: MUSIC_M_WEIGHTS (default .cache/out/q4, from `music-m convert`).

use music_m_core::config::{COND_CHANNELS, OUT_RVQ};
use music_m_core::sample::{Sampler, sample_window};
use music_m_core::store::Store;
use music_m_gpu::{Gpu, GpuLlm, Loader};
use std::path::PathBuf;
use std::sync::Arc;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn npy_i64(p: PathBuf) -> Vec<i64> {
    let open = || npyz::NpyFile::new(std::fs::File::open(&p).unwrap()).unwrap();
    open()
        .into_vec::<i64>()
        .or_else(|_| {
            open()
                .into_vec::<i32>()
                .map(|v| v.into_iter().map(i64::from).collect())
        })
        .unwrap()
}

fn npy_f32(p: PathBuf) -> Vec<f32> {
    npyz::NpyFile::new(std::fs::File::open(p).unwrap())
        .unwrap()
        .into_vec::<f32>()
        .unwrap()
}

pub fn load(dir: &std::path::Path) -> GpuLlm {
    let gpu = Arc::new(pollster::block_on(Gpu::new()).unwrap());
    let mut ld = Loader::new(gpu);
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .collect();
    files.sort();
    for f in files.iter().filter(|f| {
        f.extension().is_some_and(|x| x == "safetensors")
            && !f.file_name().unwrap().to_string_lossy().starts_with("._")
    }) {
        let mut s = Store::new();
        s.add_file(f, "").unwrap();
        ld.add(&s).unwrap();
    }
    GpuLlm::new(ld).unwrap()
}

#[test]
fn gpu_matches_mlx() {
    let w = std::env::var("MUSIC_M_WEIGHTS")
        .map(PathBuf::from)
        .unwrap_or(root().join(".cache/out/q4"));
    let g = root().join(".cache/golden");
    if !w.join("config.json").exists() || !g.join("llm_logits.npy").exists() {
        eprintln!("skipped: weights or golden data missing");
        return;
    }
    let t = std::time::Instant::now();
    let mut llm = load(&w);
    eprintln!("{} weights loaded in {:.1?}", llm.fmt.name(), t.elapsed());
    let frames = npy_i64(g.join("llm_frames.npy"));
    let tokens = npy_i64(g.join("llm_tokens.npy"));
    let logits = npy_f32(g.join("llm_logits.npy"));
    let n: usize = std::env::var("MUSIC_M_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(tokens.len() / OUT_RVQ);

    // Teacher-forced: reference tokens in, compare logits and would-be samples.
    let mut sampler = Sampler::new(42, 30, 1.0);
    let (mut worst, mut agree, mut total) = (0.0f32, 0usize, 0usize);
    let mut sum_sq = 0.0f64;
    for f in 0..n {
        let mut cond = [0i32; COND_CHANNELS];
        for i in 0..COND_CHANNELS {
            cond[i] = frames[f * COND_CHANNELS + i] as i32;
        }
        let noise: Vec<f32> = (0..OUT_RVQ).flat_map(|r| sampler.next_noise(r)).collect();
        let mut forced = [0i32; OUT_RVQ];
        for r in 0..OUT_RVQ {
            forced[r] = tokens[f * OUT_RVQ + r] as i32;
        }
        let (_, lg) = pollster::block_on(llm.step(&cond, &noise, &forced, 30, 1.0, true)).unwrap();
        let lg = lg.unwrap();
        for r in 0..OUT_RVQ {
            let got = &lg[r * 1024..(r + 1) * 1024];
            let want = &logits[(f * OUT_RVQ + r) * 1024..(f * OUT_RVQ + r + 1) * 1024];
            for (a, b) in got.iter().zip(want) {
                worst = worst.max((a - b).abs());
                sum_sq += ((a - b) as f64).powi(2);
            }
            let pick = sample_window(got, &noise[r * 1024..(r + 1) * 1024], 30, 1.0);
            let lo = 6 + r * 1024;
            agree += ((lo + pick) as i64 == tokens[f * OUT_RVQ + r]) as usize;
            total += 1;
        }
    }
    let rms = (sum_sq / (total * 1024) as f64).sqrt();
    eprintln!(
        "{} teacher-forced over {n} frames: logits max|d| {worst:.3e} rms {rms:.3e}; sampled-token agreement {agree}/{total} ({:.1}%)",
        llm.fmt.name(),
        100.0 * agree as f64 / total as f64
    );

    // Free-running speed (no logits readback).
    llm.reset();
    let mut sampler = Sampler::new(42, 30, 1.0);
    let t = std::time::Instant::now();
    let mut same_prefix = None;
    for f in 0..n {
        let mut cond = [0i32; COND_CHANNELS];
        for i in 0..COND_CHANNELS {
            cond[i] = frames[f * COND_CHANNELS + i] as i32;
        }
        let noise: Vec<f32> = (0..OUT_RVQ).flat_map(|r| sampler.next_noise(r)).collect();
        let (tok, _) =
            pollster::block_on(llm.step(&cond, &noise, &[-1; OUT_RVQ], 30, 1.0, false)).unwrap();
        if same_prefix.is_none() && (0..OUT_RVQ).any(|r| tok[r] as i64 != tokens[f * OUT_RVQ + r]) {
            same_prefix = Some(f);
        }
    }
    let el = t.elapsed();
    eprintln!(
        "{} free-running: {:.1} ms/frame (RTF {:.2}); identical to MLX for the first {} frames",
        llm.fmt.name(),
        el.as_secs_f64() * 1000.0 / n as f64,
        el.as_secs_f64() / (n as f64 * 0.04),
        same_prefix.unwrap_or(n)
    );
    if llm.fmt.name() == "f16" {
        assert!(
            agree * 100 >= total * 95,
            "f16 gate: teacher-forced token agreement below 95%"
        );
    }
}
