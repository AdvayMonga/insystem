//! The GPU runtime the executor runs on: one device and stream, device memory, kernels loaded
//! from a kernel package, and cuBLAS for dense matmuls.

pub mod gemm;
pub mod host;
pub mod ipc;
pub mod launch;
pub mod package;

pub use cudarc;
pub use gemm::Gemm;
pub use host::HostBuf;
pub use ipc::{Mapped, SharedAlloc};
pub use launch::{kernel, Launch, Shape};
pub use package::KernelPackage;

/// A CUDA graph that moves to the thread that runs it. Its owner launches it from one thread
/// at a time.
pub struct Graph(pub cudarc::driver::CudaGraph);

// The graph is only touched through `&mut` or `&` of its single owner, never concurrently.
unsafe impl Send for Graph {}
