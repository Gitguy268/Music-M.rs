//! Top-k sampling with Gumbel noise, using the same random stream as MLX.
//!
//! MLX keys are `[hi, lo]` u32 pairs and random bits come from Threefry-2x32
//! (ported from `mlx/backend/cpu/threefry.cpp` and `RandomBits::eval_cpu`,
//! MIT, Copyright © 2023 Apple Inc.). Matching it lets a run here reproduce
//! the tokens of the upstream MLX model for the same seed.

use crate::config::{CODEBOOK_SIZE, NUM_RESERVED_TOKENS, VOCAB};
use crate::llm::Pick;

pub type Key = [u32; 2];

/// `mx.random.key(seed)`.
pub fn key(seed: u64) -> Key {
    [(seed >> 32) as u32, seed as u32]
}

fn threefry2x32(key: Key, mut c: (u32, u32)) -> (u32, u32) {
    const ROT: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
    let ks = [key[0], key[1], key[0] ^ key[1] ^ 0x1BD1_1BDA];
    c.0 = c.0.wrapping_add(ks[0]);
    c.1 = c.1.wrapping_add(ks[1]);
    for i in 0..5 {
        for r in ROT[i % 2] {
            c.0 = c.0.wrapping_add(c.1);
            c.1 = c.1.rotate_left(r);
            c.1 ^= c.0;
        }
        c.0 = c.0.wrapping_add(ks[(i + 1) % 3]);
        c.1 = c.1.wrapping_add(ks[(i + 2) % 3]).wrapping_add(i as u32 + 1);
    }
    c
}

/// `mx.random.bits(shape, 4, key)` for `n` u32 values.
pub fn bits(key: Key, n: usize) -> Vec<u32> {
    let mut out = vec![0u32; n];
    let half = n / 2;
    let even = n % 2 == 0;
    let second0 = half + usize::from(!even);
    for i in 0..half {
        let (a, b) = threefry2x32(key, (i as u32, (second0 + i) as u32));
        out[i] = a;
        out[second0 + i] = b;
    }
    if !even {
        out[half] = threefry2x32(key, (half as u32, 0)).0;
    }
    out
}

/// `mx.random.split(key)`: two new keys.
pub fn split(key: Key) -> (Key, Key) {
    let b = bits(key, 4);
    ([b[0], b[1]], [b[2], b[3]])
}

/// `mx.random.gumbel(shape, key)` (float32) for `n` values.
pub fn gumbel(key: Key, n: usize) -> Vec<f32> {
    let upper = f32::from_bits(1.0f32.to_bits() - 1);
    bits(key, n)
        .into_iter()
        .map(|b| {
            let u = (b as f32 / u32::MAX as f32).min(upper);
            -(-u.ln()).ln()
        })
        .collect()
}

/// Top-k + temperature sampling over one codebook window.
pub fn sample_window(logits: &[f32], noise: &[f32], top_k: usize, temperature: f32) -> usize {
    let k = top_k.clamp(1, logits.len());
    let mut sorted = logits.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let kth = sorted[sorted.len() - k];
    let mut best = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, (&l, &g)) in logits.iter().zip(noise).enumerate() {
        let l = if l >= kth { l } else { -0.7 * f32::MAX };
        let v = l + g * temperature;
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

/// Picks tokens as the upstream decoder does: one key per stream, split
/// after every codebook.
pub struct Sampler {
    pub key: Key,
    pub top_k: usize,
    pub temperature: f32,
}

impl Sampler {
    /// Upstream seeds stream `i` of a batch with `key(42 + i)`.
    pub fn new(seed: u64, top_k: usize, temperature: f32) -> Self {
        Self {
            key: key(seed),
            top_k,
            temperature,
        }
    }

    /// The noise for codebook `rvq`'s window, then advances the key.
    pub fn next_noise(&mut self, rvq: usize) -> Vec<f32> {
        let lo = NUM_RESERVED_TOKENS + rvq * CODEBOOK_SIZE;
        let full = gumbel(self.key, VOCAB);
        self.key = split(self.key).1;
        full[lo..lo + CODEBOOK_SIZE].to_vec()
    }
}

impl Pick for Sampler {
    fn pick(&mut self, rvq: usize, logits: &[f32]) -> usize {
        let noise = self.next_noise(rvq);
        sample_window(logits, &noise, self.top_k, self.temperature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_matches_mlx() {
        // mx.random.split(mx.random.key(42))
        let (a, b) = split(key(42));
        assert_eq!(a, [2465931498, 3679230171]);
        assert_eq!(b, [255383827, 267815257]);
    }
}

#[cfg(test)]
mod gumbel_tests {
    use super::*;

    #[test]
    fn gumbel_matches_mlx() {
        // mx.random.gumbel(shape, key=mx.random.key(42)), even and odd sizes.
        let g = gumbel(key(42), 12294);
        let want = [
            (0, -0.783_513_8),
            (1, 0.546_102),
            (6147, -0.940_044_4),
            (6148, 1.202_366_4),
            (12293, -0.777_513_6),
        ];
        for (i, w) in want {
            assert!((g[i] - w).abs() < 1e-5, "{i}: {} vs {w}", g[i]);
        }
        let g = gumbel(key(42), 7);
        let want = [
            0.982_813_5,
            0.670_353_8,
            -0.283_119_9,
            0.064_006_45,
            1.307_116_3,
            -0.227_772_25,
            -1.166_016_7,
        ];
        for (a, b) in g.iter().zip(want) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
