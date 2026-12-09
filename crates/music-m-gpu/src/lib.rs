//! Magenta RealTime 3 on the GPU through wgpu: Metal, Vulkan and DX12
//! natively, WebGPU in the browser.

pub mod gpu;
pub mod kernels;
pub mod llm;

pub use gpu::Gpu;
pub use llm::{GpuLlm, Loader};
