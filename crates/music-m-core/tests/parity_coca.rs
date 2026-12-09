//! MusicCoCa in Rust (tokenizer, TFLite interpreter, numpy noise) against
//! upstream Python. Needs `.cache/golden` from tools/golden.py and golden_spm.py.

use music_m_core::musiccoca::{MusicCoca, NumpyRandom};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn npy_f32(p: PathBuf) -> Vec<f32> {
    npyz::NpyFile::new(std::fs::File::open(p).unwrap())
        .unwrap()
        .into_vec::<f32>()
        .unwrap()
}

fn npy_int(p: PathBuf) -> Vec<i64> {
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

fn coca() -> Option<MusicCoca> {
    let dir = root().join(".cache/google-mrt3/resources/musiccoca");
    if !dir.join("text_encoder.tflite").exists()
        || !root().join(".cache/golden/coca_text0_embed.npy").exists()
    {
        eprintln!("skipped: resources or golden data missing");
        return None;
    }
    Some(MusicCoca::open(&dir).unwrap())
}

#[test]
fn numpy_randn_matches() {
    let mut r = NumpyRandom::new(0);
    let want = [
        1.764_052_345_967_664_f64,
        0.400_157_208_367_223_3,
        0.978_737_984_105_739_2,
        2.240_893_199_201_458,
    ];
    for w in want {
        assert!((r.gauss() - w).abs() < 1e-12);
    }
}

#[test]
fn tokenizer_matches_sentencepiece() {
    let Some(c) = coca() else { return };
    let cases: Vec<(String, Vec<usize>)> = serde_json::from_str(
        &std::fs::read_to_string(root().join(".cache/golden/spm_cases.json")).unwrap(),
    )
    .unwrap();
    let mut bad = 0;
    for (text, want) in &cases {
        let got: Vec<usize> = c.text_ids(text).into_iter().map(|i| i as usize).collect();
        if &got != want {
            bad += 1;
            let p = |ids: &[usize]| {
                ids.iter()
                    .map(|&i| c.spm.piece(i).to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            eprintln!("MISMATCH {text:?}\n  got  {}\n  want {}", p(&got), p(want));
        }
    }
    eprintln!(
        "tokenizer: {}/{} cases match",
        cases.len() - bad,
        cases.len()
    );
    assert_eq!(bad, 0);
}

#[test]
fn text_style_matches_upstream() {
    let Some(c) = coca() else { return };
    let g = root().join(".cache/golden");
    for (i, prompt) in ["flute", "disco funk", "warm analog synth bass"]
        .iter()
        .enumerate()
    {
        let t = std::time::Instant::now();
        let raw = c.embed_text(prompt, None).unwrap();
        let el = t.elapsed();
        let want = npy_f32(g.join(format!("coca_text{i}_embed.npy")));
        let d = raw
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let mapped = c.embed_text(prompt, Some(0)).unwrap();
        let want_m = npy_f32(g.join(format!("coca_text{i}_mapped.npy")));
        let dm = mapped
            .iter()
            .zip(&want_m)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let tokens = c.tokenize(&mapped).unwrap();
        let want_t: Vec<i32> = npy_int(g.join(format!("coca_text{i}_tokens.npy")))
            .into_iter()
            .map(|x| x as i32)
            .collect();
        eprintln!(
            "{prompt:24} text {el:.2?} max|d| embed {d:.2e} mapped {dm:.2e} tokens {tokens:?}"
        );
        assert!(d < 1e-4 && dm < 1e-4, "embedding differs");
        assert_eq!(tokens, want_t);
    }
}

#[test]
fn audio_style_matches_upstream() {
    let Some(c) = coca() else { return };
    let g = root().join(".cache/golden");
    if !g.join("coca_audio_in48.npy").exists() {
        eprintln!("skipped: run tools/golden_coca_audio.py");
        return;
    }
    let max_d = |a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let in48 = npy_f32(g.join("coca_audio_in48.npy"));
    let mono: Vec<f32> = in48.chunks(2).map(|c| (c[0] + c[1]) / 2.0).collect();
    let t = std::time::Instant::now();
    let r16 = music_m_core::resample::resample(&mono, 48000, 16000);
    eprintln!(
        "resample {:.2?}: max|d| {:.2e}",
        t.elapsed(),
        max_d(&r16, &npy_f32(g.join("coca_audio_in16.npy")))
    );
    let t = std::time::Instant::now();
    let emb = c.embed_audio(&in48, 2, 48000).unwrap();
    eprintln!(
        "audio embed {:.2?}: max|d| {:.2e}",
        t.elapsed(),
        max_d(&emb, &npy_f32(g.join("coca_audio_embed.npy")))
    );
    let tokens = c.tokenize(&emb).unwrap();
    let want: Vec<i32> = npy_int(g.join("coca_audio_tokens.npy"))
        .into_iter()
        .map(|x| x as i32)
        .collect();
    eprintln!("tokens {tokens:?}");
    assert_eq!(tokens, want);
}
