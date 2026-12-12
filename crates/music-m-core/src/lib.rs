//! Magenta RealTime 3 in Rust: model math shared by every build.

pub mod codec;
pub mod config;
#[cfg(not(target_arch = "wasm32"))]
pub mod convert;
pub mod encoder;
pub mod llm;
pub mod musiccoca;
pub mod ops;
pub mod pools;
pub mod resample;
pub mod sample;
pub mod spm;
pub mod store;
pub mod system;
pub mod tflite;
