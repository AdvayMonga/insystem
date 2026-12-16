//! What a model is, as data.
//!
//! A [`spec::ModelSpec`] lists the layers and their shapes. Adapters in [`hf`] build one from a
//! Hugging Face `config.json`; a spec can also be written by hand as JSON, which is how a model is
//! customized (different layer counts, MoE layers, sliding windows) without code. [`graph`] writes
//! a spec as unfused operations, fuses them with passes and lowers them to a [`program::Program`],
//! which every executor interprets with its own kernels. [`weights`] reads safetensors shards.

pub mod graph;
pub mod hf;
pub mod program;
pub mod spec;
pub mod startup;
pub mod weights;

pub use graph::compile;
pub use program::{Buf, Instr, Lin, Program};
pub use spec::{Activation, AttnSpec, FfnSpec, LayerSpec, ModelSpec, RopeSpec, Routing, Shard, Yarn};
pub use weights::{mxfp4_pack, DType, TensorView, WeightStore};
