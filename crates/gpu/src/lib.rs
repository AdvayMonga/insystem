//! The GPU runtime the executor runs on: one device and stream, device memory, kernels loaded
//! from a kernel package, and cuBLAS for dense matmuls.

pub mod gemm;
pub mod package;

pub use cudarc;
pub use gemm::Gemm;
pub use package::KernelPackage;
