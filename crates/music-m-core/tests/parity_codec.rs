//! Parity of the CPU SpectroStream decoder with Google's MLX model (fp32).
//! Needs `.cache/golden` from tools/golden.py + tools/golden_ss.py.

use music_m_core::codec::{Decoder, Frame};
use music_m_core::store::Store;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn npy(p: PathBuf) -> Vec<f32> {
    let f = npyz::NpyFile::new(std::fs::File::open(p).unwrap()).unwrap();
    f.into_vec::<f32>().unwrap()
}

fn npy_i32(p: PathBuf) -> Vec<i32> {
    let open = || npyz::NpyFile::new(std::fs::File::open(&p).unwrap()).unwrap();
    if let Ok(v) = open().into_vec::<i32>() {
        return v;
    }
    if let Ok(v) = open().into_vec::<u32>() {
        return v.into_iter().map(|x| x as i32).collect();
    }
    open()
        .into_vec::<i64>()
        .unwrap()
        .into_iter()
        .map(|x| x as i32)
        .collect()
}

fn flat(frames: &[Frame]) -> Vec<f32> {
    frames.iter().flat_map(|f| f.v.iter().copied()).collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len(), "length");
    let d = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    (d, b.iter().map(|v| v.abs()).fold(0.0, f32::max))
}

#[test]
fn decoder_matches_mlx() {
    let g = root().join(".cache/golden");
    // MUSIC_M_CODEC: a converted codec.safetensors (f16 kernels) instead of Google's f32 file.
    let converted = std::env::var("MUSIC_M_CODEC").ok().map(PathBuf::from);
    let w = converted
        .clone()
        .unwrap_or(root().join(".cache/google-mrt3/resources/spectrostream/decoder.safetensors"));
    if !g.join("ss_dec_wave.npy").exists() || !w.exists() {
        eprintln!("skipped: golden data or weights missing");
        return;
    }
    let mut store = Store::new();
    store.add_file(&w, "").unwrap();
    let prefix = if converted.is_some() { "" } else { "params/" };
    let tol = if converted.is_some() { 3e-2 } else { 1e-3 };
    let mut dec = Decoder::load(&store, prefix).unwrap();
    if std::env::var("MUSIC_M_NOFLIP").is_ok() {
        dec.set_flip(false);
    }
    let codes = npy_i32(g.join("ss_dec_codes.npy"));
    let n = codes.len() / 12;
    let mut wave = Vec::new();
    for f in 0..n {
        let c = &codes[f * 12..(f + 1) * 12];
        if f < 4 {
            let mut seen = Vec::new();
            let spec = dec.spectrogram(c, |name, fr| seen.push((name.to_string(), flat(fr))));
            for (name, got) in &seen {
                let key = if name == "embed" {
                    format!("ss_f{f}_embed.npy")
                } else {
                    format!("ss_f{f}_{name}.npy")
                };
                let want = npy(g.join(key));
                let (d, s) = max_abs(got, &want);
                eprintln!("frame {f} {name:6} max|diff| {d:.3e} (max |x| {s:.2})");
                assert!(d <= tol * s.max(1.0), "{name} differs at frame {f}");
            }
            // Re-run the frame through `step` from a clone would double state; use the spectrogram path.
            wave.extend(dec.finish_frame(&spec));
        } else {
            wave.extend(dec.step(c));
        }
    }
    // A reset decoder must give the same waveform again.
    dec.reset();
    let again: Vec<f32> = (0..n)
        .flat_map(|f| dec.step(&codes[f * 12..(f + 1) * 12]))
        .collect();
    assert_eq!(again, wave, "reset decoder differs from a fresh one");
    let want = npy(g.join("ss_dec_wave.npy"));
    let (d, s) = max_abs(&wave, &want);
    let noise: f64 = wave
        .iter()
        .zip(&want)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    let signal: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
    let snr = 10.0 * (signal / noise.max(1e-30)).log10();
    eprintln!("waveform max|diff| {d:.3e} (max {s:.3}), SNR {snr:.1} dB");
    assert!(snr >= 40.0, "SNR {snr:.1} dB below 40");
}

#[test]
fn encoder_matches_mlx() {
    let g = root().join(".cache/golden");
    let dir = root().join(".cache/google-mrt3/resources/spectrostream");
    let converted = std::env::var("MUSIC_M_CODEC").ok().map(PathBuf::from);
    if !g.join("ss_enc_embed.npy").exists() || !dir.join("encoder.safetensors").exists() {
        eprintln!("skipped: golden data or weights missing");
        return;
    }
    let mut store = Store::new();
    let prefix = match &converted {
        Some(c) => {
            store.add_file(c, "").unwrap();
            ""
        }
        None => {
            store
                .add_file(&dir.join("encoder.safetensors"), "")
                .unwrap();
            store
                .add_file(&dir.join("decoder.safetensors"), "")
                .unwrap(); // holds params/quantizer/embedding too
            "params/"
        }
    };
    let mut enc = music_m_core::encoder::Encoder::load(&store, prefix, 12).unwrap();
    let wav = npy(g.join("ss_input_wav.npy"));
    // STFT of frame 5 against MLX.
    let stft = npy(g.join("ss_enc_stft.npy"));
    let fr = enc.stft_frame(&wav[5 * 480 * 2..5 * 480 * 2 + 960 * 2]);
    let (d, s) = max_abs(&fr.v, &stft[5 * 1920..6 * 1920]);
    eprintln!("stft max|diff| {d:.3e} (max {s:.2})");
    assert!(d <= 1e-3 * s.max(1.0));
    // Embeddings of the whole clip against MLX's layer() run.
    {
        let mut e2 = music_m_core::encoder::Encoder::load(&store, prefix, 12).unwrap();
        let spec: Vec<_> = (0..stft.len() / 1920)
            .map(|i| Frame {
                f: 480,
                c: 4,
                v: stft[i * 1920..(i + 1) * 1920].to_vec(),
            })
            .collect();
        let emb: Vec<f32> = e2.embed_frames(&spec).concat();
        let (d, s) = max_abs(&emb, &npy(g.join("ss_enc_embed.npy")));
        eprintln!("embed max|diff| {d:.3e} (max {s:.2})");
    }
    // Stream in uneven chunks.
    let mut codes = Vec::new();
    for chunk in wav.chunks(2 * 1000) {
        codes.extend(enc.push(chunk));
    }
    codes.extend(enc.flush());
    let want = npy_i32(g.join("ss_codes.npy"));
    assert_eq!(codes.len() * 12, want.len(), "frame count");
    let got: Vec<i32> = codes.concat();
    let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
    eprintln!("codes match {same}/{}", want.len());
    if converted.is_some() {
        assert!(same * 100 >= want.len() * 95, "f16 encoder codes below 95%");
    } else {
        assert_eq!(same, want.len());
    }
}
