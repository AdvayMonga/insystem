//! The CPU executor.
//!
//! [`graph::build`] writes a [`insystem_model::ModelSpec`] as a graph of unfused operations;
//! [`graph::compile`] runs the fusion passes and lowers it to a [`program::Program`]: the flat
//! list of ops one forward pass runs, over named scratch buffers. [`weights::ModelWeights`]
//! holds the weights packed for the selected kernels. [`executor::CpuExecutor`] keeps sequence
//! state in [`insystem_core::Rows`], runs the program on each step's
//! [`insystem_core::BatchPlan`], samples, and can swap kernels on the live engine after checking
//! the new ones against the current ones on a probe batch.

pub mod executor;
pub mod graph;
pub mod profile;
pub mod program;
pub mod sampler;
pub mod weights;

pub use executor::{CpuExecutor, ExecutorConfig};
pub use graph::compile;
pub use program::{Instr, Program};
