//! Music-M.rs in the browser. Run it in a Web Worker:
//!
//! ```js
//! const m = await MusicM.create();          // asks for a WebGPU adapter
//! for (const shard of shards) m.add_weights(new Uint8Array(await (await fetch(shard)).arrayBuffer()));
//! m.finish_weights("q4", 42);               // builds the GPU program
//! m.set_codec(codecBytes);                  // spectrostream/codec.safetensors
//! m.set_musiccoca(spm, text, quantizer, mapper);  // musiccoca/*, for text prompts
//! m.set_style_text(["funky bass and drums"]);
//! const pcm = await m.step();               // Float32Array, 1920 stereo frames (interleaved), 40 ms
//! ```

use music_m_core::codec::Decoder;
use music_m_core::config::{self, IN_RVQ, MASKED, STYLE_RVQ, Settings};
use music_m_core::encoder::Encoder;
use music_m_core::musiccoca::{MusicCoca, l2_normalize};
use music_m_core::store::{Blob, Store};
use music_m_core::system::output_code;
use music_m_gpu::{Engine, Gpu, GpuLlm, Loader};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

fn js(e: anyhow::Error) -> JsError {
    JsError::new(&format!("{e:#}"))
}

struct Inner {
    gpu: Option<Arc<Gpu>>,
    loader: Option<Loader>,
    engine: Option<Engine>,
    decoder: Option<Decoder<'static>>,
    codec: Option<&'static Store>,
    coca: Option<MusicCoca>,
    /// Input-track codes (8 levels per frame), consumed one per step.
    input: Vec<Vec<i32>>,
    frame: usize,
}

#[wasm_bindgen]
pub struct MusicM {
    inner: Rc<RefCell<Inner>>,
}

#[wasm_bindgen]
impl MusicM {
    /// Opens the GPU. Fails without WebGPU.
    pub async fn create() -> Result<MusicM, JsError> {
        let gpu = Arc::new(Gpu::new().await.map_err(js)?);
        let loader = Some(Loader::new(gpu.clone()));
        Ok(MusicM {
            inner: Rc::new(RefCell::new(Inner {
                gpu: Some(gpu),
                loader,
                engine: None,
                decoder: None,
                codec: None,
                coca: None,
                input: Vec::new(),
                frame: 0,
            })),
        })
    }

    /// Without a GPU, for a worker that only decodes (`set_codec`, `decode`).
    pub fn codec_only() -> MusicM {
        MusicM {
            inner: Rc::new(RefCell::new(Inner {
                gpu: None,
                loader: None,
                engine: None,
                decoder: None,
                codec: None,
                coca: None,
                input: Vec::new(),
                frame: 0,
            })),
        }
    }

    /// The GPU in use.
    pub fn adapter(&self) -> String {
        let i = self.inner.borrow();
        i.gpu.as_ref().map_or("none".into(), |g| {
            format!("{} ({})", g.adapter_name, g.backend)
        })
    }

    /// Uploads one weights shard (a whole `.safetensors` file) to the GPU; the bytes are freed after.
    pub fn add_weights(&self, bytes: Vec<u8>) -> Result<(), JsError> {
        let mut i = self.inner.borrow_mut();
        let ld = i
            .loader
            .as_mut()
            .ok_or_else(|| JsError::new("weights already finished"))?;
        let mut s = Store::new();
        s.add_blob(Blob::Owned(bytes), "").map_err(js)?;
        ld.add(&s).map_err(js)
    }

    /// Builds the GPU program once every shard is in. `format` is the label from config.json.
    pub fn finish_weights(&self, format: String, seed: u32) -> Result<(), JsError> {
        let mut i = self.inner.borrow_mut();
        let ld = i
            .loader
            .take()
            .ok_or_else(|| JsError::new("weights already finished"))?;
        let llm = GpuLlm::new(ld).map_err(js)?;
        i.engine = Some(Engine::from_llm(llm, seed as u64, format));
        Ok(())
    }

    /// `spectrostream/codec.safetensors`.
    pub fn set_codec(&self, bytes: Vec<u8>) -> Result<(), JsError> {
        let mut s = Store::new();
        s.add_blob(Blob::Owned(bytes), "").map_err(js)?;
        // One codec per page; it lives as long as the worker.
        let s: &'static Store = Box::leak(Box::new(s));
        let mut i = self.inner.borrow_mut();
        i.decoder = Some(Decoder::load(s, "").map_err(js)?);
        i.codec = Some(s);
        Ok(())
    }

    /// `musiccoca/` files for text prompts. Pass the audio graphs later with `set_musiccoca_audio`.
    pub fn set_musiccoca(
        &self,
        spm: Vec<u8>,
        text: Vec<u8>,
        quantizer: Vec<u8>,
        mapper: Option<Vec<u8>>,
    ) -> Result<(), JsError> {
        let coca = MusicCoca::from_blobs(
            &spm,
            Blob::Owned(text),
            Blob::Owned(quantizer),
            mapper.map(Blob::Owned),
            None,
            None,
        )
        .map_err(js)?;
        self.inner.borrow_mut().coca = Some(coca);
        Ok(())
    }

    /// Style from text prompts (blended equally). Returns the 12 style tokens.
    pub fn set_style_text(&self, prompts: Vec<String>) -> Result<Vec<i32>, JsError> {
        let mut i = self.inner.borrow_mut();
        let coca = i
            .coca
            .as_ref()
            .ok_or_else(|| JsError::new("call set_musiccoca first"))?;
        let mut sum = vec![0.0f32; 768];
        for p in &prompts {
            for (a, b) in sum.iter_mut().zip(coca.embed_text(p, Some(0)).map_err(js)?) {
                *a += b;
            }
        }
        let toks = if prompts.is_empty() {
            vec![MASKED; STYLE_RVQ]
        } else {
            coca.tokenize(&l2_normalize(&sum)).map_err(js)?
        };
        let mut style = [MASKED; STYLE_RVQ];
        style.copy_from_slice(&toks[..STYLE_RVQ]);
        i.engine
            .as_mut()
            .ok_or_else(|| JsError::new("weights not loaded"))?
            .style = style;
        Ok(style.to_vec())
    }

    /// Style tokens computed elsewhere (12 values, -1 = masked).
    pub fn set_style_tokens(&self, tokens: Vec<i32>) -> Result<(), JsError> {
        let mut i = self.inner.borrow_mut();
        let e = i
            .engine
            .as_mut()
            .ok_or_else(|| JsError::new("weights not loaded"))?;
        for (k, t) in e.style.iter_mut().enumerate() {
            *t = tokens.get(k).copied().filter(|t| *t >= 0).unwrap_or(MASKED);
        }
        Ok(())
    }

    /// Role name (drums, bass, ...) or "" for none.
    pub fn set_role(&self, role: String) -> Result<(), JsError> {
        let mut i = self.inner.borrow_mut();
        let e = i
            .engine
            .as_mut()
            .ok_or_else(|| JsError::new("weights not loaded"))?;
        e.role = if role.is_empty() {
            None
        } else {
            Some(
                config::role_index(&role)
                    .ok_or_else(|| JsError::new(&format!("unknown role {role}")))?,
            )
        };
        Ok(())
    }

    pub fn roles() -> Vec<String> {
        config::ROLE_NAMES.iter().map(|s| s.to_string()).collect()
    }

    /// Sampling and guidance; any field may be left out.
    /// `{"temperature":1,"top_k":30,"cfg_musiccoca":1.4,"cfg_audio":0.6,"cfg_role":3.6,"style_levels":6}`
    pub fn set_settings(&self, json: String) -> Result<(), JsError> {
        let v: serde_json::Value =
            serde_json::from_str(&json).map_err(|e| JsError::new(&e.to_string()))?;
        let mut i = self.inner.borrow_mut();
        let e = i
            .engine
            .as_mut()
            .ok_or_else(|| JsError::new("weights not loaded"))?;
        let mut s: Settings = e.settings;
        let f = |k: &str, d: f32| v.get(k).and_then(|x| x.as_f64()).map_or(d, |x| x as f32);
        s.temperature = f("temperature", s.temperature);
        s.top_k = f("top_k", s.top_k as f32) as usize;
        s.cfg_style = f("cfg_musiccoca", s.cfg_style);
        s.cfg_audio = f("cfg_audio", s.cfg_audio);
        s.cfg_role = f("cfg_role", s.cfg_role);
        s.style_levels = (f("style_levels", s.style_levels as f32) as usize).min(STYLE_RVQ);
        e.set_settings(s);
        Ok(())
    }

    /// A track to accompany: 48 kHz interleaved stereo. Returns its length in frames.
    pub fn set_input(&self, pcm: Vec<f32>) -> Result<usize, JsError> {
        let mut i = self.inner.borrow_mut();
        let codec = i
            .codec
            .ok_or_else(|| JsError::new("call set_codec first"))?;
        let mut enc = Encoder::load(codec, "", IN_RVQ).map_err(js)?;
        let mut codes = enc.push(&pcm);
        codes.extend(enc.flush());
        let n = codes.len();
        i.input = codes;
        Ok(n)
    }

    pub fn clear_input(&self) {
        self.inner.borrow_mut().input.clear();
    }

    /// Starts a new piece.
    pub fn reset(&self, seed: u32) -> Result<(), JsError> {
        let mut i = self.inner.borrow_mut();
        i.engine
            .as_mut()
            .ok_or_else(|| JsError::new("weights not loaded"))?
            .reset(seed as u64);
        if let Some(codec) = i.codec {
            i.decoder = Some(Decoder::load(codec, "").map_err(js)?);
        }
        i.frame = 0;
        Ok(())
    }

    /// The next frame's 12 tokens (GPU), using the input track if one is set.
    pub async fn next_tokens(&self) -> Result<Vec<i32>, JsError> {
        let inner = self.inner.clone();
        let (input, mut e) = {
            let mut i = inner.borrow_mut();
            let f = i.frame;
            let input = i.input.get(f).map(|c| c[..IN_RVQ].to_vec());
            i.frame += 1;
            (
                input,
                i.engine
                    .take()
                    .ok_or_else(|| JsError::new("weights not loaded"))?,
            )
        };
        let r = e.step(input.as_deref()).await;
        inner.borrow_mut().engine = Some(e);
        Ok(r.map_err(js)?.to_vec())
    }

    /// Tokens to one 40 ms frame of audio (CPU): 3840 floats, interleaved
    /// stereo at 48 kHz (range about -2..2; halve for the original loudness).
    /// Can run in a second worker that only has the codec.
    pub fn decode(&self, tokens: Vec<i32>) -> Result<Vec<f32>, JsError> {
        let mut i = self.inner.borrow_mut();
        let dec = i
            .decoder
            .as_mut()
            .ok_or_else(|| JsError::new("call set_codec first"))?;
        let codes: Vec<i32> = tokens.iter().map(|&t| output_code(t)).collect();
        Ok(dec.step(&codes))
    }

    /// Clears the decoder (for a codec-only worker starting a new piece).
    /// `half`: 0 decodes only the left channel, 1 only the right, -1 both.
    pub fn reset_decoder(&self, half: i32) -> Result<(), JsError> {
        let mut i = self.inner.borrow_mut();
        if let Some(codec) = i.codec {
            let mut d = Decoder::load(codec, "").map_err(js)?;
            d.set_half(if half < 0 { None } else { Some(half as usize) });
            i.decoder = Some(d);
        }
        Ok(())
    }

    /// `next_tokens` then `decode`.
    pub async fn step(&self) -> Result<Vec<f32>, JsError> {
        let t = self.next_tokens().await?;
        self.decode(t)
    }

    /// The 12 tokens of the next frame only (no audio), for timing the GPU.
    pub async fn step_tokens(&self) -> Result<Vec<i32>, JsError> {
        let inner = self.inner.clone();
        let mut e = inner
            .borrow_mut()
            .engine
            .take()
            .ok_or_else(|| JsError::new("weights not loaded"))?;
        let r = e.step(None).await;
        inner.borrow_mut().engine = Some(e);
        Ok(r.map_err(js)?.to_vec())
    }
}
