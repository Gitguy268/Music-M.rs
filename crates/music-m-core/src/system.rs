//! The full streaming system on the CPU: conditioning in, 48 kHz stereo
//! int16 out, one 40 ms frame per step, as upstream's A2A system.

use crate::codec::Decoder;
use crate::config::{self, MASKED, OUT_RVQ, STYLE_RVQ, Settings};
use crate::llm::{Llm, Pick, State};
use crate::sample::Sampler;
use crate::store::Store;
use anyhow::Result;

/// Upstream's float → int16 step (gain 0.5, round half to even).
pub fn to_int16(x: f32) -> i16 {
    let s = (0.5 * x).clamp(-1.0, 1.0);
    (32767.5f32 * s - 0.5).round_ties_even() as i16
}

/// Full-vocabulary output id → SpectroStream code.
pub fn output_code(token: i32) -> i32 {
    (token - config::NUM_RESERVED_TOKENS as i32).rem_euclid(config::CODEBOOK_SIZE as i32)
}

pub struct Generator<'a> {
    pub llm: Llm<'a>,
    pub decoder: Decoder<'a>,
    pub state: State,
    pub sampler: Sampler,
    pub settings: Settings,
    /// Style codes (0..1024) or MASKED; levels past `settings.style_levels` are masked.
    pub style: [i32; STYLE_RVQ],
    pub role: Option<usize>,
}

impl<'a> Generator<'a> {
    /// `llm_store` holds the depthformer, `codec_store` the SpectroStream decoder.
    pub fn new(
        llm_store: &'a Store,
        llm_prefix: &str,
        codec_store: &'a Store,
        codec_prefix: &str,
        seed: u64,
    ) -> Result<Self> {
        let llm = Llm::load(llm_store, llm_prefix)?;
        let state = llm.initial_state();
        let settings = Settings::default();
        Ok(Self {
            llm,
            decoder: Decoder::load(codec_store, codec_prefix)?,
            state,
            sampler: Sampler::new(seed, settings.top_k, settings.temperature),
            settings,
            style: [MASKED; STYLE_RVQ],
            role: None,
        })
    }

    pub fn set_settings(&mut self, s: Settings) {
        self.settings = s;
        self.sampler.top_k = s.top_k;
        self.sampler.temperature = s.temperature;
    }

    /// One frame: input audio codes (8 levels, or `None` for no input) in,
    /// 12 output tokens and 1920 interleaved stereo int16 samples out.
    pub fn step(&mut self, input: Option<&[i32]>) -> ([i32; OUT_RVQ], Vec<i16>) {
        let cond = config::cond_frame(&self.style, input.unwrap_or(&[]), self.role, &self.settings);
        let tokens = self.llm.step(
            &cond,
            &mut self.state,
            &mut self.sampler as &mut dyn Pick,
            |_, _| {},
        );
        let codes: Vec<i32> = tokens.iter().map(|&t| output_code(t)).collect();
        let pcm = self
            .decoder
            .step(&codes)
            .into_iter()
            .map(to_int16)
            .collect();
        (tokens, pcm)
    }
}
