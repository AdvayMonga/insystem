//! The executor a command runs on: the CPU or one CUDA GPU.

use insystem_kvkey::BlockHash;
use insystem_core::{CacheSpec, Executor, StepDelta, StepResult};
use insystem_cuda::CudaExecutor;
use insystem_kernels::KernelSet;
use insystem_model::ModelSpec;
use insystem_runtime::profile::Profile;
use insystem_runtime::{CpuExecutor, TpExecutor};
use serde_json::{json, Value};

// One per engine, so the size of its variants does not matter.
#[allow(clippy::large_enum_variant)]
pub enum Device {
    Cpu(CpuExecutor),
    /// The CPU executor split over ranks (tensor and expert parallel).
    CpuTp(TpExecutor),
    Cuda(CudaExecutor),
}

impl Device {
    pub fn spec(&self) -> &ModelSpec {
        match self {
            Device::Cpu(e) => &e.spec,
            Device::CpuTp(e) => &e.spec,
            Device::Cuda(e) => &e.spec,
        }
    }

    /// The kernels in use, for reports.
    pub fn kernels(&self) -> Value {
        match self {
            Device::Cpu(e) => json!({"matmul": e.kernels.matmul.name, "attention": e.kernels.attention.name}),
            Device::CpuTp(_) => json!("cpu, split over ranks: the default kernels"),
            Device::Cuda(_) => json!("cuda: cuBLAS and the kernel package"),
        }
    }

    /// Per-op timings, kept by the CPU executor when asked.
    pub fn profile(&mut self) -> Option<&mut Profile> {
        match self {
            Device::Cpu(e) => e.profile.as_mut(),
            Device::CpuTp(_) | Device::Cuda(_) => None,
        }
    }

    /// Switches kernels on the live engine, checked on a probe batch (CPU executor).
    pub fn swap_kernels(&mut self, ks: KernelSet, tol: f32) -> anyhow::Result<f32> {
        match self {
            Device::Cpu(e) => e.swap_kernels(ks, tol),
            Device::CpuTp(_) | Device::Cuda(_) => anyhow::bail!("live kernel swaps are implemented on the single-rank CPU executor only"),
        }
    }
}

impl Executor for Device {
    fn cache_spec(&self) -> CacheSpec {
        match self {
            Device::Cpu(e) => e.cache_spec(),
            Device::CpuTp(e) => e.cache_spec(),
            Device::Cuda(e) => e.cache_spec(),
        }
    }

    fn submit(&mut self, delta: StepDelta) -> anyhow::Result<()> {
        match self {
            Device::Cpu(e) => e.submit(delta),
            Device::CpuTp(e) => e.submit(delta),
            Device::Cuda(e) => e.submit(delta),
        }
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        match self {
            Device::Cpu(e) => e.wait(),
            Device::CpuTp(e) => e.wait(),
            Device::Cuda(e) => e.wait(),
        }
    }

    fn store_read(&self, hash: &BlockHash, group: u32) -> Option<Vec<u16>> {
        match self {
            Device::Cpu(e) => e.store_read(hash, group),
            Device::CpuTp(e) => e.store_read(hash, group),
            Device::Cuda(e) => e.store_read(hash, group),
        }
    }

    fn store_write(&mut self, hash: BlockHash, group: u32, data: Vec<u16>) {
        match self {
            Device::Cpu(e) => e.store_write(hash, group, data),
            Device::CpuTp(e) => e.store_write(hash, group, data),
            Device::Cuda(e) => e.store_write(hash, group, data),
        }
    }

    fn shared_store(&self) -> Option<insystem_core::SharedStore> {
        match self {
            Device::Cpu(e) => e.shared_store(),
            Device::CpuTp(e) => e.shared_store(),
            Device::Cuda(e) => e.shared_store(),
        }
    }

    fn store_copy_from(&mut self, src: u64, slot_bytes: usize, entries: &[insystem_core::Located]) -> anyhow::Result<bool> {
        match self {
            Device::Cuda(e) => e.store_copy_from(src, slot_bytes, entries),
            _ => Ok(false),
        }
    }

    fn store_forget(&mut self, hash: &BlockHash) {
        match self {
            Device::Cpu(e) => e.store_forget(hash),
            Device::CpuTp(e) => e.store_forget(hash),
            Device::Cuda(e) => e.store_forget(hash),
        }
    }

    fn store_locate(&self, hash: &BlockHash, group: u32) -> Option<insystem_core::Located> {
        match self {
            Device::Cpu(e) => e.store_locate(hash, group),
            Device::CpuTp(e) => e.store_locate(hash, group),
            Device::Cuda(e) => e.store_locate(hash, group),
        }
    }
}
