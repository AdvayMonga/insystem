//! The contract between the core and an executor.
//!
//! The core sends one [`StepDelta`] per step: only what changed since the last one. The executor
//! keeps each sequence's state (its tokens, block table, progress and sampler) from the
//! `new_seqs` that introduced it until a later delta lists it in `finished`, and builds the step's
//! inputs itself. Decode steps carry no token ids: the executor feeds each sequence the token it
//! sampled last, so the core can schedule step N+1 before step N's tokens are known.
//!
//! The executor applies a delta in this order: `evicts`, `spills`, `saves` and `loads` (block
//! store traffic), `finished`, `new_seqs`, then computes `seqs`. Every submitted delta yields exactly
//! one [`StepResult`], in submission order.

use serde::{Deserialize, Serialize};

use crate::blockstore::BlockStore;
use crate::kvcache::{GroupSpec, Tables};
use crate::request::RequestId;
use crate::store::BlockCopy;
use insystem_kvkey::BlockHash;

/// Sampling settings of one sequence, resolved by the core.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    /// 0 means greedy.
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    /// The draw for output position `i` depends only on `(seed, i)`.
    pub seed: u64,
    /// Most likely tokens to report with each sample.
    pub top_logprobs: u32,
}

/// A sequence the executor has not seen, or sees again after it was finished (preempted).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewSeq {
    pub id: RequestId,
    /// Every known token: the prompt, then any tokens generated before a preemption.
    pub tokens: Vec<u32>,
    pub num_prompt: u32,
    /// Leading tokens whose KV is already in the cache (prefix hits).
    pub num_computed: u32,
    /// One block table per KV group; entries before a window group's window may be
    /// `NULL_BLOCK`.
    pub blocks: Tables,
    pub sampling: Sampling,
}

/// One sequence's work this step.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeqStep {
    pub id: RequestId,
    /// Tokens of known input to compute: a prefill chunk, or 1 for a decode step.
    pub num_tokens: u32,
    /// Most draft tokens the executor may add after a decode step's input.
    pub max_drafts: u32,
    /// Blocks appended to each of the sequence's block tables before this step runs.
    pub new_blocks: Tables,
    /// For a step that samples under a grammar: the tokens it may sample (see
    /// [`crate::Grammar::allowed`]).
    pub mask: Option<Vec<u32>>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StepDelta {
    pub step: u64,
    /// Store entries to drop, from memory or disk.
    pub evicts: Vec<BlockHash>,
    /// Store entries to move from memory to the disk tier; a save of one goes to disk directly.
    pub spills: Vec<BlockHash>,
    /// Cache blocks to copy into the store.
    pub saves: Vec<BlockCopy>,
    /// Store entries, in memory or on disk, to copy into cache blocks, for the sequence that
    /// will use them.
    pub loads: Vec<Load>,
    /// Sequences whose state the executor drops, before anything else in this delta.
    pub finished: Vec<RequestId>,
    pub new_seqs: Vec<NewSeq>,
    pub seqs: Vec<SeqStep>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Load {
    pub seq: RequestId,
    pub copy: BlockCopy,
}

/// Tokens a sequence produced this step: none for a prefill chunk that does not reach the end of
/// its input, else the sampled token plus every accepted draft.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SeqResult {
    pub id: RequestId,
    pub tokens: Vec<u32>,
    pub logprobs: Vec<f32>,
    /// Per token, the most likely tokens there (see [`Sampling::top_logprobs`]).
    pub top_logprobs: Vec<Vec<(u32, f32)>>,
    pub num_drafts: u32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StepResult {
    pub step: u64,
    /// One entry per `StepDelta::seqs` entry, in the same order.
    pub seqs: Vec<SeqResult>,
    /// Sequences with a load that failed; their loaded blocks hold nothing usable.
    pub failed_loads: Vec<RequestId>,
}

/// What the executor's cache can hold, published once before the engine starts.
#[derive(Clone, Debug)]
pub struct CacheSpec {
    pub block_size: usize,
    /// One entry per group of layers that keep the same kind of KV state.
    pub groups: Vec<GroupSpec>,
    /// Entries the block store holds (0: no store). An entry is one block hash in every group.
    pub store_blocks: usize,
    /// Entries the store's disk tier holds beyond `store_blocks` (0: none).
    pub disk_blocks: usize,
    /// Names the model and everything that determines the KV bytes (dtype, layout, sharding).
    /// Block hashes are rooted at it, so caches with different fingerprints never share blocks.
    pub fingerprint: String,
}

/// The forward pass, as seen by the core. `submit` may return before the step has run; `wait`
/// returns the result of the oldest submitted step that has not been returned yet.
pub trait Executor {
    fn cache_spec(&self) -> CacheSpec;
    fn submit(&mut self, delta: StepDelta) -> anyhow::Result<()>;
    fn wait(&mut self) -> anyhow::Result<StepResult>;

    /// The block store behind the cache; `None` when there is none or the executor keeps no
    /// KV bytes (a simulator).
    fn store(&self) -> Option<&dyn BlockStore>;
    fn store_mut(&mut self) -> Option<&mut dyn BlockStore>;

    /// The time of the step whose result `wait` last returned, when the executor models time
    /// instead of spending it (a simulator).
    fn step_seconds(&self) -> Option<f64> {
        None
    }

    /// Seconds on the executor's clock, when it models time instead of spending it.
    fn now(&self) -> Option<f64> {
        None
    }

    /// Batch sizes a decode step is padded up to, ascending; empty when none is padded.
    fn decode_sizes(&self) -> Vec<usize> {
        Vec::new()
    }
}

/// The size a decode step of `n` rows runs at: the first of `sizes` that holds it, else `n`.
pub fn padded(sizes: &[usize], n: usize) -> usize {
    sizes.iter().copied().find(|&b| b >= n).unwrap_or(n)
}

impl<E: Executor + ?Sized> Executor for Box<E> {
    fn cache_spec(&self) -> CacheSpec {
        (**self).cache_spec()
    }

    fn submit(&mut self, delta: StepDelta) -> anyhow::Result<()> {
        (**self).submit(delta)
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        (**self).wait()
    }

    fn now(&self) -> Option<f64> {
        (**self).now()
    }
    fn decode_sizes(&self) -> Vec<usize> {
        (**self).decode_sizes()
    }
    fn step_seconds(&self) -> Option<f64> {
        (**self).step_seconds()
    }

    fn store(&self) -> Option<&dyn BlockStore> {
        (**self).store()
    }

    fn store_mut(&mut self) -> Option<&mut dyn BlockStore> {
        (**self).store_mut()
    }
}
