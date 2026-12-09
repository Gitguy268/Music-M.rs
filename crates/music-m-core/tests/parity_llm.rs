//! Parity of the CPU transformer with Google's MLX model in float32.
//!
//! Needs the golden arrays from `tools/golden.py` and Google's checkpoint:
//! set MUSIC_M_GOLDEN and MUSIC_M_CKPT, or keep them in `.cache/`. Skips
//! (passes) when they are missing.

use music_m_core::config::{CODEBOOK_SIZE, COND_CHANNELS, NUM_RESERVED_TOKENS, OUT_RVQ};
use music_m_core::llm::{CKPT_PREFIX, Llm, Pick};
use music_m_core::store::Store;
use std::collections::HashMap;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden() -> Option<PathBuf> {
    let p = std::env::var("MUSIC_M_GOLDEN").map(PathBuf::from).unwrap_or(root().join(".cache/golden"));
    p.join("llm_tokens.npy").exists().then_some(p)
}

fn ckpt() -> Option<PathBuf> {
    let p = std::env::var("MUSIC_M_CKPT")
        .map(PathBuf::from)
        .unwrap_or(root().join(".cache/google-mrt3/checkpoints/mrt3_base.safetensors"));
    p.exists().then_some(p)
}

fn npy_f32(p: &PathBuf) -> (Vec<u64>, Vec<f32>) {
    let f = npyz::NpyFile::new(std::fs::File::open(p).unwrap()).unwrap();
    let shape = f.shape().to_vec();
    (shape, f.into_vec::<f32>().unwrap())
}

fn npy_i64(p: &PathBuf) -> Vec<i64> {
    let f = npyz::NpyFile::new(std::fs::File::open(p).unwrap()).unwrap();
    match f.dtype() {
        npyz::DType::Plain(t) if t.size_field() == 4 => f.into_vec::<i32>().unwrap().into_iter().map(i64::from).collect(),
        _ => f.into_vec::<i64>().unwrap(),
    }
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

struct Forced {
    tokens: [i32; OUT_RVQ],
}

impl Pick for Forced {
    fn pick(&mut self, rvq: usize, _logits: &[f32]) -> usize {
        self.tokens[rvq] as usize - NUM_RESERVED_TOKENS - rvq * CODEBOOK_SIZE
    }
}

#[test]
fn transformer_matches_mlx_fp32() {
    let (Some(g), Some(c)) = (golden(), ckpt()) else {
        eprintln!("skipped: golden data or checkpoint missing");
        return;
    };
    let mut store = Store::new();
    store.add_file(&c, "").unwrap();
    let llm = Llm::load(&store, CKPT_PREFIX).unwrap();
    let frames = npy_i64(&g.join("llm_frames.npy"));
    let tokens = npy_i64(&g.join("llm_tokens.npy"));
    let (_, logits) = npy_f32(&g.join("llm_logits.npy"));
    let n = tokens.len() / OUT_RVQ;
    let frames_to_check = std::env::var("MUSIC_M_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(n);
    let mut st = llm.initial_state();
    let mut worst = 0.0f32;
    for f in 0..frames_to_check {
        let mut cond = [0i32; COND_CHANNELS];
        for (i, c) in cond.iter_mut().enumerate() {
            *c = frames[f * COND_CHANNELS + i] as i32;
        }
        let mut forced = Forced { tokens: [0; OUT_RVQ] };
        for r in 0..OUT_RVQ {
            forced.tokens[r] = tokens[f * OUT_RVQ + r] as i32;
        }
        let mut seen: HashMap<String, Vec<f32>> = HashMap::new();
        llm.step(&cond, &mut st, &mut forced, |name, v| {
            seen.insert(name.to_string(), v.to_vec());
        });
        if f < 3 {
            let pairs = [
                ("enc_embed", "enc_body0".to_string()),
                ("enc_block0", "enc_block0".to_string()),
                ("enc_block9", "enc_block9".to_string()),
                ("enc_out", "enc_body3".to_string()),
                ("tmp_block0_sub0", "tmp_block0_sub0".to_string()),
                ("tmp_block0_sub1", "tmp_block0_sub1".to_string()),
                ("tmp_block0", "tmp_block0".to_string()),
                ("temporal_out", "temporal_out".to_string()),
            ];
            for (mine, theirs) in pairs {
                let p = g.join(format!("f{f}_{theirs}.npy"));
                let (_, want) = npy_f32(&p);
                let got = &seen[mine];
                let d = max_abs(got, &want);
                let scale = want.iter().map(|v| v.abs()).fold(0.0, f32::max);
                eprintln!("frame {f} {mine:16} max|diff| {d:.3e} (max |x| {scale:.2})");
                assert!(d <= 1e-3 * scale.max(1.0), "{mine} differs at frame {f}");
            }
        }
        for r in 0..OUT_RVQ {
            let want = &logits[(f * OUT_RVQ + r) * CODEBOOK_SIZE..(f * OUT_RVQ + r + 1) * CODEBOOK_SIZE];
            let got = &seen[&format!("logits{r}")];
            worst = worst.max(max_abs(got, want));
        }
        eprintln!("frame {f}: worst logit diff so far {worst:.3e}");
    }
    assert!(worst <= 1e-3, "logits differ by {worst}");
}

#[test]
fn sampled_tokens_match_mlx() {
    use music_m_core::sample::Sampler;
    let (Some(g), Some(c)) = (golden(), ckpt()) else {
        eprintln!("skipped: golden data or checkpoint missing");
        return;
    };
    let mut store = Store::new();
    store.add_file(&c, "").unwrap();
    let llm = Llm::load(&store, CKPT_PREFIX).unwrap();
    let frames = npy_i64(&g.join("llm_frames.npy"));
    let tokens = npy_i64(&g.join("llm_tokens.npy"));
    let n = tokens.len() / OUT_RVQ;
    let mut st = llm.initial_state();
    let mut sampler = Sampler::new(42, 30, 1.0);
    let mut same = 0;
    for f in 0..n {
        let mut cond = [0i32; COND_CHANNELS];
        for (i, c) in cond.iter_mut().enumerate() {
            *c = frames[f * COND_CHANNELS + i] as i32;
        }
        let got = llm.step(&cond, &mut st, &mut sampler, |_, _| {});
        let want: Vec<i32> = (0..OUT_RVQ).map(|r| tokens[f * OUT_RVQ + r] as i32).collect();
        same += got.iter().zip(&want).filter(|(a, b)| a == b).count();
        eprintln!("frame {f}: {got:?}{}", if got[..] == want[..] { "" } else { "  <- differs" });
    }
    let total = n * OUT_RVQ;
    eprintln!("{same}/{total} sampled tokens equal");
    assert_eq!(same, total, "sampled tokens differ from MLX");
}
