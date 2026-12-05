//! The CPU executor.
//!
//! It runs the [`insystem_model::Program`] compiled from a model spec with CPU kernels.
//! [`weights::ModelWeights`] holds the weights packed for the selected kernels. [`executor::CpuExecutor`] keeps sequence
//! state in [`insystem_core::Rows`], runs the program on each step's
//! [`insystem_core::BatchPlan`], samples, and can swap kernels on the live engine after checking
//! the new ones against the current ones on a probe batch.

pub mod blockstore;
pub mod comm;
pub mod executor;
pub mod profile;
pub mod sampler;
pub mod tp;
pub mod weights;

pub use executor::{CpuExecutor, ExecutorConfig};
pub use tp::TpExecutor;
