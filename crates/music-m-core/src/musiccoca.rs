//! MusicCoCa style model: text or audio → 768-d embedding → 12 style tokens.
//! Runs Google's `.tflite` files unchanged on the built-in interpreter.

use crate::spm::Spm;
use crate::store::Blob;
use crate::tflite::{Model, Tensor};
use anyhow::{Context, Result, ensure};

pub const EMBED_DIM: usize = 768;
pub const SAMPLE_RATE: usize = 16000;
pub const CLIP_SAMPLES: usize = 160_000;
const MAX_TEXT: usize = 128;
const SOS: i32 = 1;

/// Google's MusicCoCa resource files.
pub struct MusicCoca {
    pub spm: Spm,
    pub text: Blob,
    pub quantizer: Blob,
    pub mapper: Option<Blob>,
    pub preprocessor: Option<Blob>,
    pub music: Option<Blob>,
}

pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n == 0.0 {
        v.to_vec()
    } else {
        v.iter().map(|x| x / n).collect()
    }
}

impl MusicCoca {
    /// From files held in memory (the browser). The mapper and the audio
    /// path's two graphs are optional.
    pub fn from_blobs(
        spm: &[u8],
        text: Blob,
        quantizer: Blob,
        mapper: Option<Blob>,
        preprocessor: Option<Blob>,
        music: Option<Blob>,
    ) -> Result<Self> {
        Ok(Self {
            spm: Spm::from_bytes(spm)?,
            text,
            quantizer,
            mapper,
            preprocessor,
            music,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(dir: &std::path::Path) -> Result<Self> {
        let map = |name: &str| -> Result<Blob> {
            let f = std::fs::File::open(dir.join(name)).with_context(|| format!("open {name}"))?;
            Ok(Blob::Mapped(unsafe { memmap2::Mmap::map(&f)? }))
        };
        let opt = |name: &str| {
            if dir.join(name).exists() {
                map(name).ok()
            } else {
                None
            }
        };
        Ok(Self {
            spm: Spm::from_bytes(&map("spm.model")?)?,
            text: map("text_encoder.tflite")?,
            quantizer: map("pretrained_vector_quantizer.tflite")?,
            mapper: opt("mapper.tflite"),
            preprocessor: opt("audio_preprocessor.tflite"),
            music: opt("music_encoder.tflite"),
        })
    }

    /// Token ids given to the text encoder (lowercased, no SOS).
    pub fn text_ids(&self, text: &str) -> Vec<i32> {
        self.spm
            .encode(&text.to_lowercase())
            .into_iter()
            .map(|i| i as i32)
            .collect()
    }

    /// Raw (unnormalized) text-encoder output.
    pub fn text_raw(&self, text: &str) -> Result<Vec<f32>> {
        let mut ids = vec![SOS];
        ids.extend(self.text_ids(text).into_iter().take(MAX_TEXT - 1));
        let n = ids.len();
        ids.resize(MAX_TEXT, 0);
        let pads: Vec<f32> = (0..MAX_TEXT)
            .map(|i| if i < n { 0.0 } else { 1.0 })
            .collect();
        let model = Model::parse(&self.text)?;
        let out = model.run(vec![
            Tensor::i32(vec![1, MAX_TEXT], ids),
            Tensor::f32(vec![1, MAX_TEXT], pads),
        ])?;
        Ok(out[0].as_f32()?.to_vec())
    }

    /// L2-normalized text embedding; with `mapper_seed`, mapped to audio space
    /// using numpy `RandomState(seed).randn` noise as upstream does.
    pub fn embed_text(&self, text: &str, mapper_seed: Option<u32>) -> Result<Vec<f32>> {
        let mut emb = self.text_raw(text)?;
        if let Some(seed) = mapper_seed {
            let mapper = self.mapper.as_ref().context("mapper.tflite is missing")?;
            let mut rng = NumpyRandom::new(seed);
            let noise: Vec<f32> = (0..EMBED_DIM).map(|_| rng.gauss() as f32).collect();
            let model = Model::parse(mapper)?;
            let out = model.run(vec![
                Tensor::f32(vec![1, EMBED_DIM], emb),
                Tensor::f32(vec![1, EMBED_DIM], noise),
            ])?;
            emb = out[0].as_f32()?.to_vec();
        }
        Ok(l2_normalize(&emb))
    }

    /// Unnormalized embedding of one 10 s clip of 16 kHz mono audio.
    pub fn embed_clip(&self, clip: &[f32]) -> Result<Vec<f32>> {
        let prep = Model::parse(
            self.preprocessor
                .as_ref()
                .context("audio_preprocessor.tflite is missing")?,
        )?;
        let music = Model::parse(
            self.music
                .as_ref()
                .context("music_encoder.tflite is missing")?,
        )?;
        let mut x = clip[..clip.len().min(CLIP_SAMPLES)].to_vec();
        x.resize(CLIP_SAMPLES, 0.0);
        let feats = prep.run(vec![Tensor::f32(vec![1, CLIP_SAMPLES], x)])?;
        let out = music.run(feats)?;
        Ok(out[0].as_f32()?.to_vec())
    }

    /// L2-normalized embedding of 16 kHz mono audio: 10 s clips, zero-padded
    /// at the end, averaged.
    pub fn embed_audio_16k(&self, audio: &[f32]) -> Result<Vec<f32>> {
        ensure!(!audio.is_empty(), "empty audio");
        let mut sum = vec![0.0f32; EMBED_DIM];
        let mut n = 0;
        for clip in audio.chunks(CLIP_SAMPLES) {
            for (s, e) in sum.iter_mut().zip(self.embed_clip(clip)?) {
                *s += e;
            }
            n += 1;
        }
        sum.iter_mut().for_each(|s| *s /= n as f32);
        Ok(l2_normalize(&sum))
    }

    /// L2-normalized embedding of interleaved multichannel audio at any rate:
    /// channels averaged, resampled to 16 kHz, then as `embed_audio_16k`.
    pub fn embed_audio(&self, samples: &[f32], channels: usize, rate: usize) -> Result<Vec<f32>> {
        let mono: Vec<f32> = samples
            .chunks(channels)
            .map(|c| {
                if channels == 2 {
                    (c[0] + c[1]) / 2.0
                } else {
                    c.iter().sum::<f32>() / channels as f32
                }
            })
            .collect();
        self.embed_audio_16k(&crate::resample::resample(&mono, rate, SAMPLE_RATE))
    }

    /// The 12 style tokens of an embedding.
    pub fn tokenize(&self, emb: &[f32]) -> Result<Vec<i32>> {
        let model = Model::parse(&self.quantizer)?;
        let out = model.run(vec![Tensor::f32(vec![1, EMBED_DIM], l2_normalize(emb))])?;
        Ok(out[0].as_i32()?.iter().take(12).copied().collect())
    }
}

/// numpy's legacy `RandomState`: MT19937 with `randn` by the polar method.
pub struct NumpyRandom {
    mt: [u32; 624],
    pos: usize,
    spare: Option<f64>,
}

impl NumpyRandom {
    pub fn new(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1_812_433_253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            mt,
            pos: 624,
            spare: None,
        }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.pos >= 624 {
            for i in 0..624 {
                let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
                let mut v = self.mt[(i + 397) % 624] ^ (y >> 1);
                if y & 1 == 1 {
                    v ^= 0x9908_b0df;
                }
                self.mt[i] = v;
            }
            self.pos = 0;
        }
        let mut y = self.mt[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    pub fn next_f64(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67_108_864.0 + b) / 9_007_199_254_740_992.0
    }

    pub fn gauss(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        loop {
            let x1 = 2.0 * self.next_f64() - 1.0;
            let x2 = 2.0 * self.next_f64() - 1.0;
            let r2 = x1 * x1 + x2 * x2;
            if r2 < 1.0 && r2 != 0.0 {
                let f = (-2.0 * r2.ln() / r2).sqrt();
                self.spare = Some(f * x1);
                return f * x2;
            }
        }
    }
}
