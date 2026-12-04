//! Kernel packages: compiled kernels for one GPU architecture and a manifest naming them.
//!
//! A package is a directory holding `manifest.json` and the cubin files it lists:
//!
//! ```json
//! {"arch": "sm_90", "kernels": [{"name": "rmsnorm_bf16", "file": "norm.cubin"}]}
//! ```
//!
//! `name` is the kernel's symbol in its cubin. Kernels are compiled offline (`tools/build-kernels.sh`
//! for the ones in `kernels/cuda`), so nothing is compiled when the engine starts.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context};
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{CudaContext, CudaFunction};
use cudarc::nvrtc::Ptx;
use serde::Deserialize;

#[derive(Deserialize)]
struct Manifest {
    arch: String,
    kernels: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    name: String,
    file: String,
}

pub struct KernelPackage {
    pub arch: String,
    funcs: HashMap<String, CudaFunction>,
}

impl KernelPackage {
    /// Loads every kernel of the package at `dir`, which must be built for this device's
    /// architecture. `dir` may instead hold one package per architecture in subdirectories named
    /// for it (`sm_90a`, `sm_100a`); the one for this device is loaded.
    pub fn load(ctx: &Arc<CudaContext>, dir: &Path) -> anyhow::Result<Self> {
        let major = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let device_arch = format!("sm_{major}{minor}");
        let dir = &match [format!("{device_arch}a"), device_arch.clone()].iter().map(|a| dir.join(a)).find(|d| d.join("manifest.json").exists()) {
            Some(sub) if !dir.join("manifest.json").exists() => sub,
            _ => dir.to_path_buf(),
        };
        let m: Manifest = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).with_context(|| format!("kernel package {}", dir.display()))?)?;
        if m.arch.trim_end_matches('a') != device_arch {
            bail!("kernel package {} is for {}, this GPU is {device_arch}", dir.display(), m.arch);
        }
        let mut modules = HashMap::new();
        let mut funcs = HashMap::new();
        for e in &m.kernels {
            let module = match modules.get(&e.file) {
                Some(m) => Arc::clone(m),
                None => {
                    let path = dir.join(&e.file);
                    let m = ctx.load_module(Ptx::from_file(&path)).with_context(|| format!("loading {}", path.display()))?;
                    modules.insert(e.file.clone(), Arc::clone(&m));
                    m
                }
            };
            funcs.insert(e.name.clone(), module.load_function(&e.name).with_context(|| format!("kernel {} in {}", e.name, e.file))?);
        }
        Ok(Self { arch: m.arch, funcs })
    }

    pub fn get(&self, name: &str) -> anyhow::Result<&CudaFunction> {
        self.funcs.get(name).with_context(|| format!("kernel package {} has no kernel {name}", self.arch))
    }

    pub fn len(&self) -> usize {
        self.funcs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.funcs.is_empty()
    }
}
