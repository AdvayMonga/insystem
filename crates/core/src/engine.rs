use std::time::{Duration, Instant};

use crate::kvcache::{KvCache, KvKind};
use crate::request::{Request, RequestId, RequestOutput};
use crate::scheduler::{Scheduler, SchedulerConfig};
use crate::step::Executor;
use crate::store::{StoreHandle, StoreIndex};
use insystem_kvkey::BlockHash;

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub max_model_len: usize,
    pub enable_prefix_caching: bool,
    pub eos_token_ids: Vec<u32>,
    /// Most draft tokens per greedy decode step (n-gram lookup); 0 turns it off.
    pub num_speculative_tokens: usize,
    /// Steps submitted to the executor before waiting for the oldest: 1 runs each step to
    /// completion before scheduling the next, 2 schedules step N+1 while step N runs.
    pub pipeline_depth: usize,
    /// Record changes to the held prefixes for `take_events` (a router reads them).
    pub publish_kv_events: bool,
    /// Tokens of output each sequence is promised KV room for at admission.
    pub decode_reserve_tokens: usize,
    /// Save finished sequences' blocks to the store for decode engines to fetch.
    pub save_finished: bool,
}

/// A block store entry in one group, moved between engines.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportedBlock {
    pub hash: BlockHash,
    pub group: u32,
    pub data: Vec<u16>,
}

#[derive(Clone, Debug, Default)]
pub struct EngineStats {
    pub steps: u64,
    pub scheduled_tokens: u64,
    pub prefill_tokens: u64,
    pub sampled_tokens: u64,
    pub cached_prompt_tokens: u64,
    pub prompt_tokens: u64,
    /// Time spent waiting for the executor.
    pub exec_time: Duration,
    pub sched_time: Duration,
}

pub struct Engine<E: Executor> {
    pub sched: Scheduler,
    pub exec: E,
    pub stats: EngineStats,
    depth: usize,
    /// Tokens of each step in flight, oldest first, and when the last result came back.
    inflight_rows: std::collections::VecDeque<usize>,
    last_result: Option<Instant>,
}

impl<E: Executor> Engine<E> {
    /// An engine with its own block store index, sized by the executor.
    pub fn new(cfg: EngineConfig, exec: E) -> anyhow::Result<Self> {
        let store = StoreIndex::handle(exec.cache_spec().store_blocks);
        Self::with_store(cfg, exec, store)
    }

    /// An engine using `store` as its block store index, which other engines may share.
    pub fn with_store(cfg: EngineConfig, exec: E, store: StoreHandle) -> anyhow::Result<Self> {
        anyhow::ensure!(cfg.pipeline_depth >= 1, "pipeline_depth must be at least 1");
        let spec = exec.cache_spec();
        let mut kv = KvCache::new(spec.block_size, &spec.groups, cfg.enable_prefix_caching);
        kv.publish_events = cfg.publish_kv_events;
        anyhow::ensure!(kv.max_tokens() >= cfg.max_model_len, "KV cache holds {} tokens, below max_model_len {}", kv.max_tokens(), cfg.max_model_len);
        for g in &spec.groups {
            // A window group must hold one sequence's window plus a full step of new tokens.
            if let KvKind::Window(w) = g.kind {
                let need = (w + cfg.max_num_batched_tokens).div_ceil(spec.block_size) + 1;
                anyhow::ensure!(g.num_blocks >= need, "window group has {} blocks, one sequence needs {need}", g.num_blocks);
            }
        }
        let sched = Scheduler::new(
            SchedulerConfig {
                max_num_seqs: cfg.max_num_seqs,
                max_num_batched_tokens: cfg.max_num_batched_tokens,
                max_model_len: cfg.max_model_len,
                eos_token_ids: cfg.eos_token_ids.clone(),
                num_speculative_tokens: cfg.num_speculative_tokens,
                kv_root: insystem_kvkey::root(&spec.fingerprint),
                decode_reserve_tokens: cfg.decode_reserve_tokens,
                save_finished: cfg.save_finished,
            },
            kv,
            store,
        );
        Ok(Self { sched, exec, stats: EngineStats::default(), depth: cfg.pipeline_depth, inflight_rows: Default::default(), last_result: None })
    }

    /// The store's entries for `hashes`, in every group each holds; a hash the store lacks ends
    /// the list, since a prefix is only usable up to its first gap.
    pub fn export(&self, hashes: &[BlockHash]) -> Vec<ExportedBlock> {
        let groups: Vec<u64> = {
            let store = self.sched.store.lock().expect("store index lock");
            hashes.iter().map(|h| store.groups(h)).collect()
        };
        let mut out = Vec::new();
        for (h, mask) in hashes.iter().zip(groups) {
            let blocks: Option<Vec<ExportedBlock>> =
                (0..64u32).filter(|g| mask & (1 << g) != 0).map(|g| self.exec.store_read(h, g).map(|data| ExportedBlock { hash: *h, group: g, data })).collect();
            match blocks {
                Some(b) if !b.is_empty() => out.extend(b),
                _ => break,
            }
        }
        out
    }

    /// Where the shared store holds each block of the prefix `hashes`, up to the first block it
    /// lacks in any group.
    pub fn locate(&self, hashes: &[BlockHash]) -> Vec<crate::Located> {
        let groups: Vec<u64> = {
            let store = self.sched.store.lock().expect("store index lock");
            hashes.iter().map(|h| store.groups(h)).collect()
        };
        let mut out = Vec::new();
        for (h, mask) in hashes.iter().zip(groups) {
            let found: Option<Vec<crate::Located>> = (0..64u32).filter(|g| mask & (1 << g) != 0).map(|g| self.exec.store_locate(h, g)).collect();
            match found {
                Some(f) if !f.is_empty() => out.extend(f),
                _ => break,
            }
        }
        out
    }

    /// Indexes the store entries a peer's `entries` were copied into (`Executor::store_copy_from`),
    /// the first `keep` of them, in prefix order, and drops the rest.
    pub fn commit_copied(&mut self, entries: &[crate::Located], keep: usize) {
        let mut parent = None;
        let mut i = 0;
        while i < keep {
            let h = entries[i].hash;
            let mut mask = 0u64;
            while i < keep && entries[i].hash == h {
                mask |= 1 << entries[i].group;
                i += 1;
            }
            self.sched.import(h, mask, parent);
            parent = Some(h);
        }
        for l in &entries[keep..] {
            self.exec.store_forget(&l.hash);
        }
    }

    /// Puts blocks another engine exported into this engine's store, in prefix order; later
    /// requests over that prefix load them as a store hit.
    pub fn import(&mut self, blocks: Vec<ExportedBlock>) {
        let mut parent = None;
        let mut i = 0;
        while i < blocks.len() {
            let h = blocks[i].hash;
            let mut mask = 0u64;
            while i < blocks.len() && blocks[i].hash == h {
                let b = &blocks[i];
                mask |= 1 << b.group;
                self.exec.store_write(b.hash, b.group, b.data.clone());
                i += 1;
            }
            self.sched.import(h, mask, parent);
            parent = Some(h);
        }
    }

    pub fn add_request(&mut self, req: Request) -> anyhow::Result<()> {
        self.stats.prompt_tokens += req.prompt.len() as u64;
        self.sched.add(req)
    }

    pub fn abort(&mut self, id: RequestId) {
        self.sched.abort(id);
    }

    /// Changes to the prefixes this engine holds since the last call, for routers.
    pub fn take_events(&mut self) -> Vec<crate::store::KvEvent> {
        self.sched.take_events()
    }

    pub fn has_work(&self) -> bool {
        self.sched.has_work() || !self.sched.aborted.is_empty()
    }

    /// Fills the pipeline with newly scheduled steps, then waits for the oldest one and returns
    /// what it produced.
    pub fn step(&mut self) -> anyhow::Result<Vec<RequestOutput>> {
        let t0 = Instant::now();
        while self.sched.num_inflight() < self.depth {
            let delta = self.sched.schedule();
            if delta.seqs.is_empty() && delta.loads.is_empty() && delta.saves.is_empty() && delta.evicts.is_empty() {
                break;
            }
            self.stats.steps += 1;
            self.stats.scheduled_tokens += delta.seqs.iter().map(|s| s.num_tokens as u64).sum::<u64>();
            self.stats.prefill_tokens += delta.seqs.iter().filter(|s| s.num_tokens > 1).map(|s| s.num_tokens as u64).sum::<u64>();
            self.inflight_rows.push_back(delta.seqs.iter().map(|s| s.num_tokens as usize).sum());
            self.exec.submit(delta)?;
        }
        let t1 = Instant::now();
        if self.sched.num_inflight() == 0 {
            self.last_result = None;
            self.stats.sched_time += t1 - t0;
            return Ok(std::mem::take(&mut self.sched.aborted));
        }
        let res = self.exec.wait()?;
        let t2 = Instant::now();
        // A step's time is the gap between results while the executor stays busy, or the time
        // from its scheduling for the first; its rows are its tokens and the drafts it ran.
        let rows = self.inflight_rows.pop_front().unwrap_or(0) + res.seqs.iter().map(|s| s.num_drafts as usize).sum::<usize>();
        self.sched.profile.record_step(rows, (t2 - self.last_result.unwrap_or(t0)).as_secs_f64());
        self.last_result = Some(t2);
        let results = self.sched.update(&res)?;
        self.stats.sampled_tokens += results.iter().map(|r| r.new_tokens.len() as u64).sum::<u64>();
        self.stats.cached_prompt_tokens += results.iter().map(|r| r.num_cached_tokens as u64).sum::<u64>();
        self.stats.exec_time += t2 - t1;
        self.stats.sched_time += (t1 - t0) + t2.elapsed();
        Ok(results)
    }
}
