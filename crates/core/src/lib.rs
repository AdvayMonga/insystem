//! Model-independent engine core.
//!
//! The core owns every request, the scheduler and the KV block allocator. Each step it sends the
//! executor a [`step::StepDelta`] and later gets back a [`step::StepResult`] with the tokens each
//! sequence produced. It never touches weights, tensors or kernels. [`rows::Rows`] is the
//! executor-side half: the sequence state every executor keeps, and the flat
//! [`plan::BatchPlan`] it builds for kernels.

pub mod attnstats;
pub mod blockstore;
pub mod disk;
pub mod engine;
pub mod kv;
pub mod kvcache;
pub mod kvstats;
pub mod optimes;
pub mod oracle;
pub mod plan;
pub mod profile;
pub mod proof;
pub mod request;
pub mod rows;
pub mod scheduler;
pub mod setup;
pub mod step;
pub mod store;

pub use engine::{Engine, EngineConfig, EngineStats, ExportedBlock};
pub use kvcache::{GroupSpec, KvCache, KvKind, Tables, NULL_BLOCK};
pub use optimes::{ab_summary, AbStep, OpTimes};
pub use profile::WorkloadProfile;
pub use setup::{BlockFacts, Keep, Layout, PartFacts, Plan, PlanRow, Policy, RequestFacts, RowFacts, Setup, StepChoice, StepFacts, Values, BLOCK_FACTS, PART_FACTS, REQUEST_FACTS, ROW_FACTS, STEP_FACTS};
pub use plan::{BatchPlan, Fill, Sampled, SamplerSpec, SeqSlice};
pub use request::{Constraint, FinishReason, Grammar, Request, RequestId, RequestOutput, SamplingParams};
pub use blockstore::{BlockStore, Located, SharedStore, SlotPool, StoreKind};
pub use disk::DiskTier;
pub use rows::{Rows, PLACEHOLDER};
pub use step::{padded, CacheSpec, Executor, Load, NewSeq, Sampling, SeqResult, SeqStep, StepDelta, StepResult};
pub use store::{BlockCopy, KvEvent, Medium, Moves, StoreHandle, StoreIndex};
