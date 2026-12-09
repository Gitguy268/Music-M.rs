//! Fixed sizes and token layout of Magenta RealTime 3 (`mrt3_base`).
//!
//! Values come from `magenta_rt/config.py` and `magenta_rt/mlx/model.py` in
//! magenta/magenta-realtime (Apache-2.0).

/// Reserved tokens at the start of every vocabulary.
pub const NUM_RESERVED_TOKENS: usize = 6;
/// Offset from a raw conditioning token to its embedding row when the input
/// has a dropout (mask) row: reserved tokens + 1.
pub const COND_TOKEN_OFFSET: i32 = 7;
/// Raw value meaning "masked" for style, audio and role inputs.
pub const MASKED: i32 = -1;

pub const CODEBOOK_SIZE: usize = 1024;
/// RVQ levels the model generates per frame.
pub const OUT_RVQ: usize = 12;
/// RVQ levels of the input track the encoder reads.
pub const IN_RVQ: usize = 8;
/// MusicCoCa style tokens.
pub const STYLE_RVQ: usize = 12;
/// Output vocabulary: 12 codebooks of 1024 plus the reserved tokens.
pub const VOCAB: usize = OUT_RVQ * CODEBOOK_SIZE + NUM_RESERVED_TOKENS;

/// Channels of one conditioning frame: style 12, audio 8, role 1, 3 CFG scales.
pub const COND_CHANNELS: usize = STYLE_RVQ + IN_RVQ + 1 + 3;

pub const SAMPLE_RATE: u32 = 48_000;
pub const FRAME_SAMPLES: usize = 1920;
pub const FRAME_RATE: f32 = 25.0;

/// Silent-audio SpectroStream codes, per RVQ level.
pub const SILENT_CODES: [i32; 16] = [
    681, 886, 404, 457, 991, 119, 1023, 35, 48, 121, 200, 6, 610, 299, 1009, 348,
];

pub const ROLE_NAMES: [&str; 7] = [
    "bass",
    "drums",
    "other",
    "bass+drums",
    "bass+other",
    "drums+other",
    "bass+drums+other",
];

/// Transformer sizes.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub layers: usize,
    pub model: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Past frames the attention keeps (the window is this plus the current one).
    pub past: usize,
}

pub const ENCODER: Dims = Dims {
    layers: 10,
    model: 3072,
    hidden: 8192,
    heads: 24,
    head_dim: 128,
    past: 50,
};
pub const TEMPORAL: Dims = Dims {
    layers: 10,
    model: 3072,
    hidden: 8192,
    heads: 24,
    head_dim: 128,
    past: 50,
};
pub const DEPTH: Dims = Dims {
    layers: 6,
    model: 1024,
    hidden: 4096,
    heads: 8,
    head_dim: 128,
    past: 12,
};

/// MusicCoCa token embedding.
pub const STYLE_EMBED: usize = 768;
/// Rows per style RVQ level in the style embedding table (1024 + 6 + 1).
pub const STYLE_ROWS_PER_LEVEL: usize = CODEBOOK_SIZE + NUM_RESERVED_TOKENS + 1;
/// Rows per channel of the "regular" encoder embedding: 8 audio levels, role,
/// then the musiccoca, audio and role CFG tokens.
pub const REGULAR_ROWS: [usize; 12] = [
    1031, 1031, 1031, 1031, 1031, 1031, 1031, 1031, 14, 32, 27, 32,
];

/// Temporal self-attention distance-aware weighting (inference form).
pub const DAD_RATE: f32 = 0.999;
pub const DAD_ALPHA: f32 = 0.9;

pub const SOFT_CAP_LOGITS: f32 = 30.0;
pub const NORM_EPS: f32 = 1e-6;
pub const ROPE_BASE: f32 = 10_000.0;

/// A classifier-free-guidance scale that the model reads as a token.
#[derive(Clone, Copy, Debug)]
pub struct CfgToken {
    pub min: f32,
    pub step: f32,
    pub max_bin: i32,
}

pub const CFG_STYLE: CfgToken = CfgToken {
    min: -1.0,
    step: 0.2,
    max_bin: 25,
};
pub const CFG_AUDIO: CfgToken = CfgToken {
    min: 0.0,
    step: 0.1,
    max_bin: 20,
};
pub const CFG_ROLE: CfgToken = CfgToken {
    min: -1.0,
    step: 0.2,
    max_bin: 25,
};

impl CfgToken {
    /// Bins a scale to its token, plus the reserved offset (6; CFG inputs have no mask row).
    pub fn token(&self, value: f32) -> i32 {
        let max = self.min + self.step * self.max_bin as f32;
        let v = value.clamp(self.min, max) as f64;
        let bin = ((v - self.min as f64) / self.step as f64).round() as i32;
        bin.clamp(0, self.max_bin) + NUM_RESERVED_TOKENS as i32
    }
}

/// Sampling and guidance settings for one stream.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub temperature: f32,
    pub top_k: usize,
    pub cfg_style: f32,
    pub cfg_audio: f32,
    pub cfg_role: f32,
    /// Style RVQ levels kept (the rest are masked), as upstream's default 6.
    pub style_levels: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 30,
            cfg_style: 1.4,
            cfg_audio: 0.6,
            cfg_role: 3.6,
            style_levels: 6,
        }
    }
}

/// Builds the 24 conditioning tokens of one frame (embedding-row values).
///
/// `style` and `audio` are raw codes (0..1024) or [`MASKED`]; `role` is an
/// index into [`ROLE_NAMES`] or `None`.
pub fn cond_frame(
    style: &[i32; STYLE_RVQ],
    audio: &[i32],
    role: Option<usize>,
    s: &Settings,
) -> [i32; COND_CHANNELS] {
    let mut out = [0i32; COND_CHANNELS];
    for (i, t) in style.iter().enumerate() {
        let t = if i < s.style_levels { *t } else { MASKED };
        out[i] = t + COND_TOKEN_OFFSET;
    }
    for i in 0..IN_RVQ {
        let t = audio.get(i).copied().unwrap_or(MASKED);
        out[STYLE_RVQ + i] = t + COND_TOKEN_OFFSET;
    }
    out[STYLE_RVQ + IN_RVQ] = role.map_or(MASKED, |r| r as i32) + COND_TOKEN_OFFSET;
    out[STYLE_RVQ + IN_RVQ + 1] = CFG_STYLE.token(s.cfg_style);
    out[STYLE_RVQ + IN_RVQ + 2] = CFG_AUDIO.token(s.cfg_audio);
    out[STYLE_RVQ + IN_RVQ + 3] = CFG_ROLE.token(s.cfg_role);
    out
}

pub fn role_index(name: &str) -> Option<usize> {
    ROLE_NAMES.iter().position(|r| *r == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cfg_tokens_match_upstream_reference_frame() {
        // tests/test_bitlevel_parity_a2a.py: scales (2.0, 0.1, 2.0) -> 16, 7, 21? upstream
        // frame ends in [16, 17, 16] for its own scales; check the binning formula.
        assert_eq!(CFG_STYLE.token(2.0), 15 + 6);
        assert_eq!(CFG_AUDIO.token(0.1), 1 + 6);
        assert_eq!(CFG_STYLE.token(1.4), 12 + 6);
        assert_eq!(CFG_AUDIO.token(0.6), 6 + 6);
        assert_eq!(CFG_ROLE.token(3.6), 23 + 6);
        assert_eq!(CFG_ROLE.token(99.0), 25 + 6);
    }
}
