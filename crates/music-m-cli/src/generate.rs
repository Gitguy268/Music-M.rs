//! `music-m generate` and `music-m bench`: the GPU transformer with the CPU
//! SpectroStream decoder on its own thread, one frame behind.

use anyhow::{Context, Result, bail};
use clap::Args;
use music_m_core::codec::Decoder;
use music_m_core::config::{self, MASKED, OUT_RVQ, STYLE_RVQ, Settings};
use music_m_core::encoder::Encoder;
use music_m_core::musiccoca::{MusicCoca, l2_normalize};
use music_m_core::store::Store;
use music_m_core::system::{output_code, to_int16};
use music_m_gpu::Engine;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

#[derive(Args, Debug)]
pub struct GenerateArgs {
    /// Model folder (holds q4/, q8/, f16/, spectrostream/, musiccoca/).
    #[arg(long, default_value = "model")]
    pub model: PathBuf,
    /// Weights subfolder: q4 (fastest), q8 or f16 (closest to the original).
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Text style prompt; repeat to blend several.
    #[arg(long)]
    pub prompt: Vec<String>,
    /// Audio style prompt (a WAV file); repeat to blend several.
    #[arg(long)]
    pub style_audio: Vec<PathBuf>,
    /// A WAV track to accompany (any rate, mono or stereo).
    #[arg(long)]
    pub input_audio: Option<PathBuf>,
    /// The part to play: bass, drums, other, bass+drums, bass+other, drums+other or bass+drums+other.
    #[arg(long)]
    pub role: Option<String>,
    /// Seconds of music; defaults to the input track's length, or 10 s.
    #[arg(long)]
    pub duration: Option<f32>,
    #[arg(long, default_value_t = 1.0)]
    pub temperature: f32,
    #[arg(long, default_value_t = 30)]
    pub top_k: usize,
    /// Guidance toward the style prompt.
    #[arg(long, default_value_t = 1.4)]
    pub cfg_musiccoca: f32,
    /// Guidance toward the input audio.
    #[arg(long, default_value_t = 0.6)]
    pub cfg_audio: f32,
    /// Guidance toward the role.
    #[arg(long, default_value_t = 3.6)]
    pub cfg_role: f32,
    /// How many of the 12 style levels to use.
    #[arg(long, default_value_t = 6)]
    pub style_levels: usize,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Mix the input track into the output file.
    #[arg(long)]
    pub mix: bool,
    /// Output WAV (48 kHz stereo, 16 bit).
    #[arg(short, long, default_value = "out.wav")]
    pub out: PathBuf,
}

/// The CPU decoder on its own thread: tokens in, float stereo samples out
/// (interleaved, the model's range of about -2..2; `to_int16` makes WAV samples).
pub struct DecodeThread {
    tx: Option<mpsc::Sender<Option<[i32; OUT_RVQ]>>>,
    pub rx: mpsc::Receiver<Vec<f32>>,
    handle: Option<std::thread::JoinHandle<Result<()>>>,
}

impl DecodeThread {
    pub fn spawn(codec: PathBuf) -> Result<Self> {
        let (tx, rx_tok) = mpsc::channel::<Option<[i32; OUT_RVQ]>>();
        let (tx_pcm, rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
        let handle =
            std::thread::Builder::new()
                .name("decoder".into())
                .spawn(move || -> Result<()> {
                    let mut s = Store::new();
                    let opened = s.add_file(&codec, "").and_then(|_| Decoder::load(&s, ""));
                    let mut dec = match opened {
                        Ok(d) => {
                            ready_tx.send(Ok(())).ok();
                            d
                        }
                        Err(e) => {
                            ready_tx.send(Err(anyhow::anyhow!("{e:#}"))).ok();
                            return Err(e);
                        }
                    };
                    for msg in rx_tok {
                        let Some(tokens) = msg else {
                            dec.reset();
                            // An empty frame marks where the new stream starts.
                            if tx_pcm.send(Vec::new()).is_err() {
                                break;
                            }
                            continue;
                        };
                        let codes: Vec<i32> = tokens.iter().map(|&t| output_code(t)).collect();
                        if tx_pcm.send(dec.step(&codes)).is_err() {
                            break;
                        }
                    }
                    Ok(())
                })?;
        ready_rx.recv().context("decoder thread")??;
        Ok(Self {
            tx: Some(tx),
            rx,
            handle: Some(handle),
        })
    }

    pub fn push(&self, tokens: [i32; OUT_RVQ]) {
        self.tx.as_ref().unwrap().send(Some(tokens)).ok();
    }

    /// Starts a new stream: clears the decoder, then sends an empty frame;
    /// everything received before that empty frame belongs to the old stream.
    pub fn reset(&self) {
        self.tx.as_ref().unwrap().send(None).ok();
    }

    /// Stops the thread after it has decoded everything pushed.
    pub fn finish(mut self) -> Result<Vec<Vec<f32>>> {
        drop(self.tx.take());
        let out: Vec<Vec<f32>> = self.rx.iter().filter(|f| !f.is_empty()).collect();
        if let Some(h) = self.handle.take() {
            h.join()
                .map_err(|_| anyhow::anyhow!("decoder thread panicked"))??;
        }
        Ok(out)
    }
}

pub fn read_wav(path: &Path) -> Result<(Vec<f32>, usize, usize)> {
    crate::read_wav(path)
}

/// Style tokens from text and audio prompts (equal-weight blend of embeddings).
pub fn style_tokens(
    model: &Path,
    prompts: &[String],
    audio: &[PathBuf],
) -> Result<[i32; STYLE_RVQ]> {
    let mut style = [MASKED; STYLE_RVQ];
    if prompts.is_empty() && audio.is_empty() {
        return Ok(style);
    }
    let coca = MusicCoca::open(&model.join("musiccoca"))?;
    let mut sum = vec![0.0f32; 768];
    for p in prompts {
        for (a, b) in sum.iter_mut().zip(coca.embed_text(p, Some(0))?) {
            *a += b;
        }
    }
    for f in audio {
        let (s, ch, rate) = read_wav(f)?;
        for (a, b) in sum.iter_mut().zip(coca.embed_audio(&s, ch, rate)?) {
            *a += b;
        }
    }
    let toks = coca.tokenize(&l2_normalize(&sum))?;
    style.copy_from_slice(&toks[..STYLE_RVQ]);
    Ok(style)
}

/// 8-level SpectroStream codes of a WAV file, one per 40 ms frame.
pub fn input_codes(model: &Path, wav: &Path) -> Result<(Vec<Vec<i32>>, Vec<f32>)> {
    let audio = crate::wav_48k_stereo(wav)?;
    let mut s = Store::new();
    s.add_file(&model.join("spectrostream/codec.safetensors"), "")?;
    let mut enc = Encoder::load(&s, "", config::IN_RVQ)?;
    let mut codes = enc.push(&audio);
    codes.extend(enc.flush());
    Ok((codes, audio))
}

pub fn run(a: GenerateArgs) -> Result<()> {
    let t0 = Instant::now();
    let style = style_tokens(&a.model, &a.prompt, &a.style_audio)?;
    let role = match &a.role {
        Some(r) => Some(config::role_index(r).with_context(|| {
            format!("unknown role {r}; known: {}", config::ROLE_NAMES.join(", "))
        })?),
        None => None,
    };
    let (codes, input) = match &a.input_audio {
        Some(p) => {
            let (c, x) = input_codes(&a.model, p)?;
            (Some(c), Some(x))
        }
        None => (None, None),
    };
    let frames = match (a.duration, &codes) {
        (Some(d), _) => (d * 25.0).round() as usize,
        (None, Some(c)) => c.len(),
        (None, None) => 250,
    };
    if frames == 0 {
        bail!("nothing to generate");
    }
    println!("prompts ready in {:.1?}", t0.elapsed());

    let t = Instant::now();
    let mut eng = pollster::block_on(Engine::open(&a.model.join(&a.quant), a.seed))?;
    println!(
        "{} weights ({}) on {} in {:.1?}",
        a.quant,
        eng.format,
        eng.llm_adapter(),
        t.elapsed()
    );
    eng.style = style;
    eng.role = role;
    eng.set_settings(Settings {
        temperature: a.temperature,
        top_k: a.top_k,
        cfg_style: a.cfg_musiccoca,
        cfg_audio: a.cfg_audio,
        cfg_role: a.cfg_role,
        style_levels: a.style_levels.min(STYLE_RVQ),
    });
    let dec = DecodeThread::spawn(a.model.join("spectrostream/codec.safetensors"))?;

    let t = Instant::now();
    for f in 0..frames {
        let inp = codes
            .as_ref()
            .and_then(|c| c.get(f))
            .map(|c| &c[..config::IN_RVQ]);
        let tokens = pollster::block_on(eng.step(inp))?;
        dec.push(tokens);
        if f % 25 == 24 {
            eprint!("\r{:.0} s", (f + 1) as f32 / 25.0);
        }
    }
    let pcm: Vec<i16> = dec.finish()?.concat().into_iter().map(to_int16).collect();
    let el = t.elapsed().as_secs_f64();
    eprintln!();
    println!(
        "{frames} frames in {el:.1} s: {:.1} ms/frame, RTF {:.2}",
        el * 1000.0 / frames as f64,
        el / (frames as f64 * 0.04)
    );

    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 48000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(&a.out, spec)?;
    for (i, &s) in pcm.iter().enumerate() {
        let v = match (&input, a.mix) {
            (Some(x), true) => {
                let mixed = s as f32 / 32768.0 + 0.5 * x.get(i).copied().unwrap_or(0.0);
                (mixed.clamp(-1.0, 1.0) * 32767.0) as i16
            }
            _ => s,
        };
        w.write_sample(v)?;
    }
    w.finalize()?;
    println!(
        "wrote {} ({:.1} s)",
        a.out.display(),
        pcm.len() as f32 / 96000.0
    );
    Ok(())
}

pub fn bench(model: &Path, quant: &str, frames: usize) -> Result<()> {
    let mut eng = pollster::block_on(Engine::open(&model.join(quant), 42))?;
    eng.style = style_tokens(model, &["funk bass and drums".into()], &[])?;
    println!("{quant} ({}) on {}", eng.format, eng.llm_adapter());
    let codec = model.join("spectrostream/codec.safetensors");
    let input: Vec<i32> = (0..config::IN_RVQ as i32)
        .map(|i| (i * 131 + 7) % 1024)
        .collect();
    // Warm up.
    for _ in 0..10 {
        pollster::block_on(eng.step(Some(&input)))?;
    }

    // 1. Transformer alone.
    let t = Instant::now();
    for _ in 0..frames {
        pollster::block_on(eng.step(Some(&input)))?;
    }
    let alone = t.elapsed().as_secs_f64() * 1000.0 / frames as f64;

    // 2. CPU codec alone (decoder + live encoder per frame).
    let mut s = Store::new();
    s.add_file(&codec, "")?;
    // The bench ends with the process; the worker thread below borrows the weights.
    let s: &'static Store = Box::leak(Box::new(s));
    let mut dec = Decoder::load(s, "")?;
    let mut enc = Encoder::load(s, "", config::IN_RVQ)?;
    let codes: Vec<i32> = (0..12).map(|i| (i * 77 + 5) % 1024).collect();
    let mut audio = Vec::new();
    for _ in 0..5 {
        audio = dec.step(&codes);
        enc.push(&audio);
    }
    let t = Instant::now();
    for _ in 0..frames {
        audio = dec.step(&codes);
        enc.push(&audio);
    }
    let codec_ms = t.elapsed().as_secs_f64() * 1000.0 / frames as f64;

    // 3. Both at once, as live mode runs them: GPU frame t beside CPU decode + encode of frame t-1.
    let (tx, rx) = mpsc::channel::<[i32; OUT_RVQ]>();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    drop(audio);
    let worker = std::thread::spawn(move || {
        for tokens in rx {
            let c: Vec<i32> = tokens.iter().map(|&t| output_code(t)).collect();
            enc.push(&dec.step(&c));
            done_tx.send(()).ok();
        }
    });
    let t = Instant::now();
    let mut gpu_total = 0.0;
    for _ in 0..frames {
        let g = Instant::now();
        let tok = pollster::block_on(eng.step(Some(&input)))?;
        gpu_total += g.elapsed().as_secs_f64();
        tx.send(tok).ok();
    }
    drop(tx);
    for _ in 0..frames {
        done_rx.recv().ok();
    }
    let both = t.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    worker.join().ok();
    let gpu_busy = gpu_total * 1000.0 / frames as f64;
    println!(
        "transformer alone:        {alone:.1} ms/frame (RTF {:.2})",
        alone / 40.0
    );
    println!("codec alone (CPU):        {codec_ms:.1} ms/frame (decoder + encoder)");
    println!("transformer, codec beside: {gpu_busy:.1} ms/frame");
    println!(
        "end to end:               {both:.1} ms/frame (RTF {:.2}, live needs < 1)",
        both / 40.0
    );
    Ok(())
}
