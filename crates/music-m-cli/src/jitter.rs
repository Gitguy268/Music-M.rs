//! `music-m jitter`: the per-frame timing distribution.
//!
//! Live play does not fail on the average frame, it fails on the worst one. A
//! mean of 22 ms with a single 90 ms frame every ten seconds is audible as a
//! stutter, so the numbers worth reporting are p99, max and how many frames
//! crossed the 40 ms budget. This command records every frame instead of
//! dividing a total, and reports the drift across the run so a thermal
//! slowdown shows up as a trend rather than hiding inside the mean.

use anyhow::Result;
use music_m_core::codec::Decoder;
use music_m_core::config::{self, OUT_RVQ};
use music_m_core::encoder::Encoder;
use music_m_core::store::Store;
use music_m_core::system::output_code;
use music_m_gpu::Engine;
use serde_json::json;
use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;

/// The frame budget: 25 frames per second, so 40 ms each.
pub const BUDGET_MS: f64 = 40.0;

#[derive(Clone)]
pub struct Stats {
    pub n: usize,
    pub min: f64,
    pub p50: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    pub mean: f64,
    pub sd: f64,
    pub over: usize,
    /// Mean of the first and last tenth of the run, to expose thermal drift.
    pub first_tenth: f64,
    pub last_tenth: f64,
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

impl Stats {
    pub fn of(v: &[f64]) -> Stats {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = s.len();
        let mean = if n == 0 {
            0.0
        } else {
            s.iter().sum::<f64>() / n as f64
        };
        let sd = if n < 2 {
            0.0
        } else {
            (s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt()
        };
        let tenth = (n / 10).max(1);
        let first = v.iter().take(tenth).sum::<f64>() / tenth as f64;
        let last = v.iter().rev().take(tenth).sum::<f64>() / tenth as f64;
        Stats {
            n,
            min: s.first().copied().unwrap_or(0.0),
            p50: pct(&s, 50.0),
            p90: pct(&s, 90.0),
            p95: pct(&s, 95.0),
            p99: pct(&s, 99.0),
            max: s.last().copied().unwrap_or(0.0),
            mean,
            sd,
            over: v.iter().filter(|x| **x > BUDGET_MS).count(),
            first_tenth: first,
            last_tenth: last,
        }
    }

    fn json(&self) -> serde_json::Value {
        json!({
            "n": self.n, "min_ms": self.min, "p50_ms": self.p50, "p90_ms": self.p90,
            "p95_ms": self.p95, "p99_ms": self.p99, "max_ms": self.max,
            "mean_ms": self.mean, "sd_ms": self.sd,
            "over_budget": self.over, "over_budget_pct": 100.0 * self.over as f64 / self.n.max(1) as f64,
            "first_tenth_ms": self.first_tenth, "last_tenth_ms": self.last_tenth,
            "drift_pct": 100.0 * (self.last_tenth - self.first_tenth) / self.first_tenth.max(1e-9),
        })
    }

    fn row(&self, label: &str) {
        println!(
            "{label:<24}{:>7.1}{:>8.1}{:>8.1}{:>8.1}{:>8.1}{:>8.1}{:>7.1}{:>7}",
            self.p50,
            self.p95,
            self.p99,
            self.max,
            self.mean,
            self.sd,
            self.mean / BUDGET_MS,
            self.over
        );
    }
}

fn histogram(v: &[f64]) -> String {
    const EDGES: [f64; 9] = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0];
    let mut counts = vec![0usize; EDGES.len() + 1];
    let mut labels: Vec<String> = Vec::new();
    for (i, e) in EDGES.iter().enumerate() {
        labels.push(if i == 0 {
            format!("<{e:.0}")
        } else {
            format!("{:.0}-{e:.0}", EDGES[i - 1])
        });
    }
    labels.push("60+".into());
    for x in v {
        let mut placed = false;
        for (i, e) in EDGES.iter().enumerate() {
            if x < e {
                counts[i] += 1;
                placed = true;
                break;
            }
        }
        if !placed {
            counts[EDGES.len()] += 1;
        }
    }
    let peak = counts.iter().copied().max().unwrap_or(1).max(1);
    let mut out = String::new();
    for (label, c) in labels.iter().zip(counts.iter()) {
        let bar = "#".repeat((c * 40 / peak).max(if *c > 0 { 1 } else { 0 }));
        let pct = 100.0 * *c as f64 / v.len().max(1) as f64;
        out.push_str(&format!("  {label:>7} ms {c:>6}  {pct:>5.1}%  {bar}\n"));
    }
    out
}

pub fn run(
    model: &Path,
    quant: &str,
    frames: usize,
    warm: usize,
    json_out: Option<&Path>,
) -> Result<()> {
    let mut eng = pollster::block_on(Engine::open(&model.join(quant), 42))?;
    eng.style = crate::generate::style_tokens(model, &["funk bass and drums".into()], &[])?;
    println!("{} ({}) on {}", quant, eng.format, eng.llm_adapter());
    println!(
        "{frames} frames measured ({:.1} s of music), {warm} warm-up\n",
        frames as f64 * 0.04
    );

    let codec_path = model.join("spectrostream/codec.safetensors");
    let input: Vec<i32> = (0..config::IN_RVQ as i32)
        .map(|i| (i * 131 + 7) % 1024)
        .collect();

    for _ in 0..warm {
        pollster::block_on(eng.step(Some(&input)))?;
    }

    // 1. The transformer on its own.
    let mut gpu_only = Vec::with_capacity(frames);
    for _ in 0..frames {
        let t = Instant::now();
        pollster::block_on(eng.step(Some(&input)))?;
        gpu_only.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // 2. The CPU codec on its own.
    let mut s = Store::new();
    s.add_file(&codec_path, "")?;
    let s: &'static Store = Box::leak(Box::new(s));
    let mut dec = Decoder::load(s, "")?;
    let mut enc = Encoder::load(s, "", config::IN_RVQ)?;
    let codes: Vec<i32> = (0..12).map(|i| (i * 77 + 5) % 1024).collect();
    let mut audio = Vec::new();
    for _ in 0..5 {
        audio = dec.step(&codes);
        enc.push(&audio);
    }
    let mut codec_only = Vec::with_capacity(frames);
    let mut dec_only = Vec::with_capacity(frames);
    let mut enc_only = Vec::with_capacity(frames);
    music_m_core::codec::gemm_stats::reset();
    for _ in 0..frames {
        let t = Instant::now();
        audio = dec.step(&codes);
        dec_only.push(t.elapsed().as_secs_f64() * 1000.0);
        let t = Instant::now();
        enc.push(&audio);
        enc_only.push(t.elapsed().as_secs_f64() * 1000.0);
        codec_only.push(dec_only.last().unwrap() + enc_only.last().unwrap());
    }

    // 3. Both at once, on two threads, as `serve` actually runs them: the
    // decoder owns the generated tokens, the encoder owns the input track, and
    // neither waits for the other. The frame budget is the slower of the two,
    // not their sum.
    let pcm_in = audio.clone();
    let (dtx, drx) = mpsc::channel::<[i32; OUT_RVQ]>();
    let (d_done_tx, d_done_rx) = mpsc::channel::<f64>();
    drop(audio);
    let dec_worker = std::thread::spawn(move || {
        for tokens in drx {
            let c: Vec<i32> = tokens.iter().map(|&t| output_code(t)).collect();
            let t0 = Instant::now();
            let _ = dec.step(&c);
            d_done_tx.send(t0.elapsed().as_secs_f64() * 1000.0).ok();
        }
    });
    let (etx, erx) = mpsc::channel::<Vec<f32>>();
    let (e_done_tx, e_done_rx) = mpsc::channel::<f64>();
    let enc_worker = std::thread::spawn(move || {
        for pcm in erx {
            let t0 = Instant::now();
            let _ = enc.push(&pcm);
            e_done_tx.send(t0.elapsed().as_secs_f64() * 1000.0).ok();
        }
    });

    let mut pipeline = Vec::with_capacity(frames);
    let mut dec_live = Vec::with_capacity(frames);
    let mut enc_live = Vec::with_capacity(frames);
    let t_all = Instant::now();
    for _ in 0..frames {
        let t = Instant::now();
        let tok = pollster::block_on(eng.step(Some(&input)))?;
        pipeline.push(t.elapsed().as_secs_f64() * 1000.0);
        dtx.send(tok).ok();
        etx.send(pcm_in.clone()).ok();
    }
    drop(dtx);
    drop(etx);
    for _ in 0..frames {
        if let Ok(ms) = d_done_rx.recv() {
            dec_live.push(ms);
        }
    }
    for _ in 0..frames {
        if let Ok(ms) = e_done_rx.recv() {
            enc_live.push(ms);
        }
    }
    // Per-frame critical path: whichever stage is slower holds the frame.
    let n = frames.min(dec_live.len()).min(enc_live.len());
    let mut critical: Vec<f64> = (0..n).map(|i| dec_live[i].max(enc_live[i])).collect();
    let wall = t_all.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    dec_worker.join().ok();
    enc_worker.join().ok();
    let st_crit = Stats::of(&critical);
    critical.clear();

    let st_gpu = Stats::of(&gpu_only);
    let st_codec = Stats::of(&codec_only);
    let st_dec = Stats::of(&dec_only);
    let st_enc = Stats::of(&enc_only);
    let st_pipe = Stats::of(&pipeline);
    let _ = st_crit;

    let (calls, narrow, macs) = music_m_core::codec::gemm_stats::snapshot();
    let codec_secs: f64 = (dec_only.iter().sum::<f64>() + enc_only.iter().sum::<f64>()) / 1000.0;
    let gflops = if codec_secs > 0.0 {
        2.0 * macs as f64 / codec_secs / 1e9
    } else {
        0.0
    };

    println!(
        "{:<24}{:>7}{:>8}{:>8}{:>8}{:>8}{:>8}{:>7}{:>7}",
        "", "p50", "p95", "p99", "max", "mean", "sd", "RTF", ">40"
    );
    println!("{}", "-".repeat(84));
    st_gpu.row("transformer alone");
    st_codec.row("codec alone (CPU)");
    st_dec.row("  SpectroStream decode");
    st_enc.row("  SpectroStream encode");
    st_pipe.row("transformer, live");
    st_dec.row("  decode, live thread");
    st_enc.row("  encode, live thread");
    st_crit.row("codec critical path");
    println!("{}", "-".repeat(84));
    println!(
        "end to end: {wall:.1} ms/frame (RTF {:.2}), {} of {frames} frames over budget",
        wall / BUDGET_MS,
        st_crit.over
    );
    println!(
        "critical path: p50 {:.1} / p99 {:.1} / max {:.1} ms (budget {BUDGET_MS:.0})",
        st_crit.p50, st_crit.p99, st_crit.max
    );
    println!(
        "drift: first tenth {:.1} ms -> last tenth {:.1} ms ({:+.1}%)",
        st_pipe.first_tenth,
        st_pipe.last_tenth,
        100.0 * (st_pipe.last_tenth - st_pipe.first_tenth) / st_pipe.first_tenth.max(1e-9)
    );
    println!(
        "codec matmuls: {:.0}/frame, {:.0}% narrower than 17 rows, {:.0} MMAC/frame -> {:.1} GFLOP/s effective",
        calls as f64 / frames as f64,
        100.0 * narrow as f64 / calls.max(1) as f64,
        macs as f64 / frames as f64 / 1e6,
        gflops
    );

    println!("\ntransformer, live, per-frame histogram");
    print!("{}", histogram(&pipeline));

    if let Some(path) = json_out {
        let doc = json!({
            "quant": quant,
            "adapter": eng.llm_adapter(),
            "frames": frames,
            "warm": warm,
            "budget_ms": BUDGET_MS,
            "transformer_alone": st_gpu.json(),
            "codec_alone": st_codec.json(),
            "transformer_live": st_pipe.json(),
            "decode_live": st_dec.json(),
            "encode_live": st_enc.json(),
            "codec_critical_path": st_crit.json(),
            "end_to_end_ms_per_frame": wall,
            "rtf": wall / BUDGET_MS,
        });
        std::fs::write(path, serde_json::to_string_pretty(&doc)?)?;
        println!("\nwrote {}", path.display());
    }
    Ok(())
}
