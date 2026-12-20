//! The executor a command runs on: the CPU, the CPU split over ranks, or one CUDA GPU.

use insystem_core::Executor;
use insystem_cuda::CudaExecutor;
use insystem_kernels::KernelSet;
use insystem_model::ModelSpec;
use insystem_core::attnstats::AttnStats;
use insystem_core::OpTimes;
use insystem_runtime::{CpuExecutor, TpExecutor};
use serde_json::{json, Value};

/// An executor plus what the server reports and changes on it.
pub trait Device: Executor + Send {
    fn spec(&self) -> &ModelSpec;

    /// The kernels in use, for reports.
    fn kernels(&self) -> Value;

    /// Per-op timings, when the executor keeps them.
    fn profile(&mut self) -> Option<&mut OpTimes>;

    /// Where attention went, when the executor probes it.
    fn attention(&self) -> Option<&AttnStats> {
        None
    }

    /// Switches kernels on the live engine, checked on a probe batch; returns the probe's
    /// relative error.
    fn swap_kernels(&mut self, ks: KernelSet, tol: f32) -> anyhow::Result<f32>;
}

impl Device for CpuExecutor {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn kernels(&self) -> Value {
        json!({"matmul": self.kernels.matmul.name, "attention": self.kernels.attention.name})
    }

    fn profile(&mut self) -> Option<&mut OpTimes> {
        self.profile.as_mut()
    }

    fn attention(&self) -> Option<&AttnStats> {
        Some(&self.attention)
    }

    fn swap_kernels(&mut self, ks: KernelSet, tol: f32) -> anyhow::Result<f32> {
        CpuExecutor::swap_kernels(self, ks, tol)
    }
}

impl Device for TpExecutor {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn kernels(&self) -> Value {
        json!("cpu, split over ranks: the default kernels")
    }

    fn profile(&mut self) -> Option<&mut OpTimes> {
        None
    }

    fn swap_kernels(&mut self, _ks: KernelSet, _tol: f32) -> anyhow::Result<f32> {
        anyhow::bail!("live kernel swaps are implemented on the single-rank CPU executor only")
    }
}

impl Device for CudaExecutor {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn kernels(&self) -> Value {
        let (current, base) = self.plan_ids();
        let plan = |(model, kernels): (&str, &str)| json!({"model": model, "kernels": kernels});
        json!({"engine": insystem_cuda::GIT_SHA, "current": plan(current), "base": base.map(plan)})
    }

    fn profile(&mut self) -> Option<&mut OpTimes> {
        self.times.as_mut()
    }

    fn attention(&self) -> Option<&AttnStats> {
        Some(&self.attention)
    }

    fn swap_kernels(&mut self, _ks: KernelSet, _tol: f32) -> anyhow::Result<f32> {
        anyhow::bail!("live kernel swaps are implemented on the single-rank CPU executor only")
    }
}
