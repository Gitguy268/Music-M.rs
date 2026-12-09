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
    let f = npyz::NpyFile::new(std::fs::File::open(p).unwrap()).unwrap();
    f.into_vec::<i32>().unwrap()
}

fn flat(frames: &[Frame]) -> Vec<f32> {
    frames.iter().flat_map(|f| f.v.iter().copied()).collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len(), "length");
    let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    (d, b.iter().map(|v| v.abs()).fold(0.0, f32::max))
}

#[test]
fn decoder_matches_mlx() {
    let g = root().join(".cache/golden");
    let w = root().join(".cache/google-mrt3/resources/spectrostream/decoder.safetensors");
    if !g.join("ss_dec_wave.npy").exists() || !w.exists() {
        eprintln!("skipped: golden data or weights missing");
        return;
    }
    let mut store = Store::new();
    store.add_file(&w, "").unwrap();
    let mut dec = Decoder::load(&store, "params/").unwrap();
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
                let key = if name == "embed" { format!("ss_f{f}_embed.npy") } else { format!("ss_f{f}_{name}.npy") };
                let want = npy(g.join(key));
                let (d, s) = max_abs(got, &want);
                eprintln!("frame {f} {name:6} max|diff| {d:.3e} (max |x| {s:.2})");
                assert!(d <= 1e-3 * s.max(1.0), "{name} differs at frame {f}");
            }
            // Re-run the frame through `step` from a clone would double state; use the spectrogram path.
            wave.extend(dec.finish_frame(&spec));
        } else {
            wave.extend(dec.step(c));
        }
    }
    let want = npy(g.join("ss_dec_wave.npy"));
    let (d, s) = max_abs(&wave, &want);
    let noise: f64 = wave.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let signal: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
    let snr = 10.0 * (signal / noise.max(1e-30)).log10();
    eprintln!("waveform max|diff| {d:.3e} (max {s:.3}), SNR {snr:.1} dB");
    assert!(snr >= 40.0, "SNR {snr:.1} dB below 40");
}
