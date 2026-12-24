//! Magenta RealTime 3 on the GPU through wgpu: Metal, Vulkan and DX12
//! natively, WebGPU in the browser.

pub mod engine;
// Native only: these read results back with a blocking wait, which a browser tab cannot do.
#[cfg(not(target_arch = "wasm32"))]
pub mod gemm;
pub mod gpu;
pub mod kernels;
pub mod llm;
#[cfg(not(target_arch = "wasm32"))]
pub mod stft;

pub use engine::Engine;
#[cfg(not(target_arch = "wasm32"))]
pub use gemm::Gemm;
pub use gpu::Gpu;
pub use llm::{GpuLlm, Loader};
#[cfg(not(target_arch = "wasm32"))]
pub use stft::GpuStft;
