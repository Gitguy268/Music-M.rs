//! The streaming system with the transformer on the GPU: conditioning in,
//! 12 tokens per 40 ms frame out. Decoding the tokens to audio is up to the
//! caller (the CPU SpectroStream decoder), so it can run beside the GPU.

use crate::llm::GpuLlm;
#[cfg(not(target_arch = "wasm32"))]
use crate::{gpu::Gpu, llm::Loader};
#[cfg(not(target_arch = "wasm32"))]
use anyhow::Context;
use anyhow::Result;
use music_m_core::config::{self, MASKED, OUT_RVQ, STYLE_RVQ, Settings};
use music_m_core::sample::Sampler;
#[cfg(not(target_arch = "wasm32"))]
use music_m_core::store::Store;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

pub struct Engine {
    pub llm: GpuLlm,
    pub sampler: Sampler,
    pub settings: Settings,
    /// Style codes (0..1024) or MASKED; levels past `settings.style_levels` are masked.
    pub style: [i32; STYLE_RVQ],
    pub role: Option<usize>,
    /// The format label from the weights' config.json (for example `q4,dep=q8,embed=q8`).
    pub format: String,
}

#[cfg(not(target_arch = "wasm32"))]
/// The safetensors files of one weights folder, shards in order, without macOS `._` files.
pub fn weight_files(dir: &Path) -> Result<Vec<PathBuf>> {
    // config.json lists the shards; fall back to every .safetensors file.
    if let Some(files) = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v["files"].as_array().cloned())
    {
        return Ok(files
            .iter()
            .filter_map(|f| f.as_str())
            .map(|f| dir.join(f))
            .collect());
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension().is_some_and(|x| x == "safetensors")
                && !p.file_name().unwrap().to_string_lossy().starts_with("._")
        })
        .collect();
    files.sort();
    anyhow::ensure!(
        !files.is_empty(),
        "no .safetensors files in {}",
        dir.display()
    );
    Ok(files)
}

impl Engine {
    /// Loads one weights folder (`f16/`, `q8/` or `q4/`), shard by shard.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn open(dir: &Path, seed: u64) -> Result<Self> {
        let gpu = Arc::new(Gpu::new().await?);
        let mut ld = Loader::new(gpu);
        for f in weight_files(dir)? {
            let mut s = Store::new();
            s.add_file(&f, "")?;
            ld.add(&s)?;
        }
        let format = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .and_then(|v| v["format"].as_str().map(String::from))
            .unwrap_or_else(|| "unknown".into());
        Ok(Self::from_llm(GpuLlm::new(ld)?, seed, format))
    }

    pub fn from_llm(llm: GpuLlm, seed: u64, format: String) -> Self {
        let settings = Settings::default();
        Self {
            llm,
            sampler: Sampler::new(seed, settings.top_k, settings.temperature),
            settings,
            style: [MASKED; STYLE_RVQ],
            role: None,
            format,
        }
    }

    pub fn llm_adapter(&self) -> String {
        self.llm.adapter()
    }

    pub fn set_settings(&mut self, s: Settings) {
        self.settings = s;
        self.sampler.top_k = s.top_k;
        self.sampler.temperature = s.temperature;
    }

    /// One frame: input audio codes (8 levels, or `None` for no input) in, 12
    /// output tokens (full-vocabulary ids) out.
    pub async fn step(&mut self, input: Option<&[i32]>) -> Result<[i32; OUT_RVQ]> {
        let cond = config::cond_frame(&self.style, input.unwrap_or(&[]), self.role, &self.settings);
        let noise: Vec<f32> = (0..OUT_RVQ)
            .flat_map(|r| self.sampler.next_noise(r))
            .collect();
        let (tokens, _) = self
            .llm
            .step(
                &cond,
                &noise,
                &[-1; OUT_RVQ],
                self.settings.top_k,
                self.settings.temperature,
                false,
            )
            .await?;
        Ok(tokens)
    }

    /// Starts a new piece: clears the caches and reseeds the sampler.
    pub fn reset(&mut self, seed: u64) {
        self.llm.reset();
        self.sampler = Sampler::new(seed, self.settings.top_k, self.settings.temperature);
    }
}
