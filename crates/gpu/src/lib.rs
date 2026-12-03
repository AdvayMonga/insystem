//! The GPU runtime the executor runs on: one device and stream, device memory, kernels loaded
//! from a kernel package, and cuBLASLt for dense matmuls.

pub mod package;

pub use cudarc;
pub use package::KernelPackage;
