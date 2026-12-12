//! `music-m`: Magenta RealTime 3 in Rust.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use generate::GenerateArgs;

mod gemmbench;
mod generate;
mod jitter;
mod rt;
mod serve;
use music_m_core::convert::{self, Recipe, ShardWriter};
use music_m_core::store::Store;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "music-m", version, about = "Magenta RealTime 3 in Rust")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Convert Google's checkpoint (a google/magenta-realtime-3 download) to Music-M.rs weights.
    Convert {
        /// Folder of the Google download (holds checkpoints/ and resources/).
        #[arg(long)]
        from: PathBuf,
        /// Output folder.
        #[arg(long)]
        to: PathBuf,
        /// f16, q8, q4, all, or a recipe such as `q4,dep=q8,embed=q8`.
        #[arg(long, default_value = "all")]
        format: String,
        /// Output subfolder name (defaults to the format).
        #[arg(long)]
        name: Option<String>,
        /// Importance file from `music-m calibrate`, used for q4 rounding.
        #[arg(long)]
        imatrix: Option<PathBuf>,
        /// Largest shard in bytes.
        #[arg(long, default_value_t = 500_000_000)]
        shard_bytes: usize,
    },
    /// Make music: text and/or audio style, optionally accompanying an input track.
    Generate(GenerateArgs),
    /// Live mode over a WebSocket on this computer (for webia and other local pages).
    Serve {
        /// Model folder (holds q4/, q8/, f16/, spectrostream/, musiccoca/).
        #[arg(long, default_value = "model")]
        model: PathBuf,
        #[arg(long, default_value = "q4")]
        quant: String,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 7383)]
        port: u16,
    },
    /// Measure speed: the GPU transformer alone, with the CPU codec beside it, and end to end.
    Bench {
        /// Model folder (holds q4/, q8/, f16/, spectrostream/, musiccoca/).
        #[arg(long, default_value = "model")]
        model: PathBuf,
        /// Weights subfolder.
        #[arg(long, default_value = "q4")]
        quant: String,
        /// Frames per measurement (25 frames = 1 s).
        #[arg(long, default_value_t = 100)]
        frames: usize,
    },
    /// Measure the per-frame timing distribution: p99, worst frame, and frames over the 40 ms budget.
    Jitter {
        /// Model folder (holds q4/, q8/, f16/, spectrostream/, musiccoca/).
        #[arg(long, default_value = "model")]
        model: PathBuf,
        /// Weights subfolder.
        #[arg(long, default_value = "q8")]
        quant: String,
        /// Frames measured (500 = 20 s of music; more gives a better p99).
        #[arg(long, default_value_t = 500)]
        frames: usize,
        /// Frames discarded before measuring, so the first-run compile and caches do not count.
        #[arg(long, default_value_t = 30)]
        warm: usize,
        /// Write the full distribution to this JSON file.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Measure whether the codec's GEMMs are worth moving to the GPU.
    Gemmbench {
        /// Model folder (holds spectrostream/codec.safetensors).
        #[arg(long, default_value = "model")]
        model: PathBuf,
        /// Timing iterations per shape and kernel.
        #[arg(long, default_value_t = 12)]
        iters: usize,
        /// Dispatches per command buffer when measuring a resident frame graph.
        #[arg(long, default_value_t = 32)]
        reps: usize,
        /// Also load the transformer and measure a full frame beside it, on a
        /// second GPU queue (needs q8 weights in the model folder).
        #[arg(long)]
        engine: bool,
        /// Write the full per-shape measurements to this JSON file.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Check a WAV: loudness, clipping and MusicCoCa similarity to text prompts.
    Score {
        #[arg(long, default_value = "model")]
        model: PathBuf,
        /// The WAV to check.
        audio: PathBuf,
        /// Prompts to compare against (the first is the intended one).
        #[arg(long)]
        prompt: Vec<String>,
    },
    /// Measure per-column input importance of every matrix on the f32 CPU model (for q4 rounding).
    Calibrate {
        /// Folder of the Google download.
        #[arg(long)]
        from: PathBuf,
        /// A 48 kHz WAV used as the input track in one setting.
        #[arg(long)]
        audio: PathBuf,
        /// Output safetensors file.
        #[arg(long)]
        out: PathBuf,
        /// Frames per setting.
        #[arg(long, default_value_t = 50)]
        frames: usize,
    },
}

fn main() -> Result<()> {
    // Cap the process-wide Rayon pool. The codec wants most of the machine, but
    // not all of it: the thread that submits and drains GPU work runs beside it,
    // and on a laptop the spare cores are also what absorbs thermal throttling.
    let threads: usize = std::env::var("MUSIC_M_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    if threads > 1 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("mrt-codec-{i}"))
            .build_global();
    }
    match Cli::parse().cmd {
        Cmd::Convert {
            from,
            to,
            format,
            name,
            imatrix,
            shard_bytes,
        } => convert_cmd(&from, &to, &format, name, imatrix, shard_bytes),
        Cmd::Generate(a) => generate::run(a),
        Cmd::Serve {
            model,
            quant,
            host,
            port,
        } => serve::run(model, quant, host, port),
        Cmd::Gemmbench {
            model,
            iters,
            reps,
            engine,
            json,
        } => gemmbench::run(&model, iters, reps, engine, json.as_deref()),
        Cmd::Score {
            model,
            audio,
            prompt,
        } => score(&model, &audio, &prompt),
        Cmd::Bench {
            model,
            quant,
            frames,
        } => generate::bench(&model, &quant, frames),
        Cmd::Jitter {
            model,
            quant,
            frames,
            warm,
            json,
        } => jitter::run(&model, &quant, frames, warm, json.as_deref()),
        Cmd::Calibrate {
            from,
            audio,
            out,
            frames,
        } => calibrate(&from, &audio, &out, frames),
    }
}

fn convert_cmd(
    from: &Path,
    to: &Path,
    format: &str,
    name: Option<String>,
    imatrix: Option<PathBuf>,
    shard_bytes: usize,
) -> Result<()> {
    let imp = match &imatrix {
        Some(p) => Some(load_imatrix(p)?),
        None => None,
    };
    let formats: Vec<(String, Recipe)> = if format == "all" {
        ["f16", "q8", "q4"]
            .iter()
            .map(|f| Ok((f.to_string(), Recipe::parse(f)?)))
            .collect::<Result<_>>()?
    } else {
        vec![(
            name.unwrap_or_else(|| format.replace([',', '='], "_")),
            Recipe::parse(format)?,
        )]
    };
    let mut llm = Store::new();
    llm.add_file(&from.join("checkpoints/mrt3_base.safetensors"), "")
        .context("read Google's checkpoint")?;
    for (folder, fmt) in formats {
        let dir = to.join(&folder);
        std::fs::create_dir_all(&dir)?;
        // Old shards would be mixed in with the new ones.
        for e in std::fs::read_dir(&dir)?.flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            if n.starts_with("model") && (n.ends_with(".safetensors") || n.ends_with(".index.json"))
                || n.starts_with("._model")
            {
                std::fs::remove_file(e.path())?;
            }
        }
        let t = std::time::Instant::now();
        let meta = HashMap::from([
            ("format".to_string(), fmt.spec.clone()),
            (
                "source".to_string(),
                "google/magenta-realtime-3 mrt3_base".to_string(),
            ),
        ]);
        let mut w = ShardWriter::new(&dir, "model", shard_bytes, meta);
        let mut fmt = fmt;
        fmt.importance = imp.clone();
        convert::convert_llm(&llm, music_m_core::llm::CKPT_PREFIX, &fmt, &mut |t| {
            w.push(t)
        })?;
        let files = w.finish()?;
        let cfg = serde_json::json!({
            "model_type": "music-m",
            "architectures": ["MagentaRT3"],
            "base_model": "google/magenta-realtime-3",
            "variant": "mrt3_base",
            "format": fmt.spec,
            "imatrix": imatrix.is_some(),
            "block_size": convert::BLOCK,
            "files": files,
            "vocab_size": music_m_core::config::VOCAB,
            "sample_rate": 48000,
            "frame_samples": 1920,
        });
        std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;
        let bytes: u64 = files
            .iter()
            .map(|f| std::fs::metadata(dir.join(f)).map(|m| m.len()).unwrap_or(0))
            .sum();
        println!(
            "{folder} ({}): {} file(s), {:.2} GB in {:.1?}",
            fmt.spec,
            files.len(),
            bytes as f64 / 1e9,
            t.elapsed()
        );
    }
    // Codec: f16 kernels, f32 biases and RVQ table, 12 levels.
    let ss = from.join("resources/spectrostream");
    let mut dec = Store::new();
    dec.add_file(&ss.join("decoder.safetensors"), "")?;
    let mut enc = Store::new();
    enc.add_file(&ss.join("encoder.safetensors"), "")?;
    let dir = to.join("spectrostream");
    std::fs::create_dir_all(&dir)?;
    let meta = HashMap::from([(
        "source".to_string(),
        "google/magenta-realtime-3 resources/spectrostream".to_string(),
    )]);
    let mut w = ShardWriter::new(&dir, "codec", usize::MAX, meta);
    convert::convert_codec(&dec, &enc, 12, true, &mut |t| w.push(t))?;
    w.finish()?;
    println!("spectrostream: codec.safetensors");
    // MusicCoCa runs Google's files unchanged.
    let mc = to.join("musiccoca");
    std::fs::create_dir_all(&mc)?;
    for f in [
        "spm.model",
        "text_encoder.tflite",
        "mapper.tflite",
        "pretrained_vector_quantizer.tflite",
        "audio_preprocessor.tflite",
        "music_encoder.tflite",
    ] {
        std::fs::copy(from.join("resources/musiccoca").join(f), mc.join(f))?;
    }
    println!("musiccoca: 6 files copied");
    Ok(())
}

/// Reads interleaved samples and the sample rate of a WAV file as f32.
pub fn read_wav(path: &Path) -> Result<(Vec<f32>, usize, usize)> {
    let mut r = hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = r.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()?
        }
    };
    Ok((samples, spec.channels as usize, spec.sample_rate as usize))
}

/// Stereo 48 kHz interleaved samples from any WAV.
pub fn wav_48k_stereo(path: &Path) -> Result<Vec<f32>> {
    let (s, ch, rate) = read_wav(path)?;
    let chans: Vec<Vec<f32>> = (0..ch.min(2))
        .map(|c| s.iter().skip(c).step_by(ch).copied().collect())
        .collect();
    let chans: Vec<Vec<f32>> = chans
        .iter()
        .map(|c| music_m_core::resample::resample(c, rate, 48000))
        .collect();
    let (l, r) = (&chans[0], chans.get(1).unwrap_or(&chans[0]));
    Ok(l.iter().zip(r).flat_map(|(a, b)| [*a, *b]).collect())
}

fn load_imatrix(p: &Path) -> Result<std::sync::Arc<HashMap<String, Vec<f32>>>> {
    let mut st = Store::new();
    st.add_file(p, "")?;
    let mut m = HashMap::new();
    for n in st.names() {
        m.insert(n.clone(), st.f32(n)?.to_vec());
    }
    Ok(std::sync::Arc::new(m))
}

fn calibrate(from: &Path, audio: &Path, out: &Path, frames: usize) -> Result<()> {
    use music_m_core::{config, llm::Llm, musiccoca::MusicCoca, sample::Sampler};
    let mut store = Store::new();
    store.add_file(&from.join("checkpoints/mrt3_base.safetensors"), "")?;
    let llm = Llm::load(&store, music_m_core::llm::CKPT_PREFIX)?;
    let coca = MusicCoca::open(&from.join("resources/musiccoca"))?;
    let mut ss = Store::new();
    ss.add_file(
        &from.join("resources/spectrostream/encoder.safetensors"),
        "",
    )?;
    ss.add_file(
        &from.join("resources/spectrostream/decoder.safetensors"),
        "",
    )?;
    let mut enc = music_m_core::encoder::Encoder::load(&ss, "params/", 8)?;
    let wav = wav_48k_stereo(audio)?;
    let start = (wav.len() / 2 / 4).min(48000 * 5) * 2;
    let mut codes = enc.push(&wav[start..(start + (frames + 2) * 1920 * 2).min(wav.len())]);
    codes.extend(enc.flush());

    let mut sums: HashMap<String, (Vec<f64>, usize)> = HashMap::new();
    let settings = [
        ("flute", Some("bass"), true),
        ("disco funk", Some("drums"), false),
        ("warm analog synth bass", None, false),
    ];
    for (si, (prompt, role, with_audio)) in settings.iter().enumerate() {
        let emb = coca.embed_text(prompt, Some(0))?;
        let toks = coca.tokenize(&emb)?;
        let mut style = [config::MASKED; config::STYLE_RVQ];
        style.copy_from_slice(&toks[..12]);
        let role = role.and_then(config::role_index);
        let s = config::Settings::default();
        let mut st = llm.initial_state();
        let mut sampler = Sampler::new(42 + si as u64, s.top_k, s.temperature);
        let t = std::time::Instant::now();
        for f in 0..frames {
            let input: Vec<i32> = if *with_audio && f < codes.len() {
                codes[f][..8].to_vec()
            } else {
                Vec::new()
            };
            let cond = config::cond_frame(&style, &input, role, &s);
            llm.step(&cond, &mut st, &mut sampler, |name, v| {
                let Some((stack, rest)) = name.split_once("_in:") else {
                    return;
                };
                let key = format!("{stack}.{rest}");
                let e = sums.entry(key).or_insert_with(|| (vec![0.0; v.len()], 0));
                for (a, x) in e.0.iter_mut().zip(v) {
                    *a += (*x as f64) * (*x as f64);
                }
                e.1 += 1;
            });
        }
        println!(
            "setting {si} ({prompt}): {frames} frames in {:.1?}",
            t.elapsed()
        );
    }
    let tensors: Vec<(String, Vec<f32>)> = sums
        .into_iter()
        .map(|(k, (s, n))| (k, s.iter().map(|v| (v / n as f64) as f32).collect()))
        .collect();
    let views: Vec<convert::Out> = tensors
        .iter()
        .map(|(k, v)| convert::Out {
            name: k.clone(),
            dtype: safetensors::Dtype::F32,
            shape: vec![v.len()],
            data: bytemuck::cast_slice(v).to_vec(),
        })
        .collect();
    safetensors::serialize_to_file(views.iter().map(|t| (t.name.clone(), t)), None, out)?;
    println!("{} matrices -> {}", views.len(), out.display());
    Ok(())
}

fn score(model: &Path, audio: &Path, prompts: &[String]) -> Result<()> {
    let (s, ch, rate) = read_wav(audio)?;
    let rms = (s.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / s.len().max(1) as f64).sqrt();
    let peak = s.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let clipped = s.iter().filter(|x| x.abs() >= 0.999).count();
    println!(
        "{}: {:.1} s, rms {:.1} dBFS, peak {:.3}, clipped samples {clipped}",
        audio.display(),
        s.len() as f64 / (ch * rate) as f64,
        20.0 * rms.log10(),
        peak
    );
    if prompts.is_empty() {
        return Ok(());
    }
    let coca = music_m_core::musiccoca::MusicCoca::open(&model.join("musiccoca"))?;
    let a = coca.embed_audio(&s, ch, rate)?;
    for p in prompts {
        let t = coca.embed_text(p, None)?;
        let cos: f32 = a.iter().zip(&t).map(|(x, y)| x * y).sum();
        println!("  MusicCoCa cosine to {p:?}: {cos:.3}");
    }
    Ok(())
}
