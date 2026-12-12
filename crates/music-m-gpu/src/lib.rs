//! Magenta RealTime 3 on the GPU through wgpu: Metal, Vulkan and DX12
//! natively, WebGPU in the browser.

pub mod engine;
pub mod gemm;
pub mod gpu;
pub mod kernels;
pub mod llm;
pub mod stft;

pub use engine::Engine;
pub use gemm::Gemm;
pub use gpu::Gpu;
pub use llm::{GpuLlm, Loader};
pub use stft::GpuStft;
