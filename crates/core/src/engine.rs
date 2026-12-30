use std::collections::HashMap;
use std::io::Write;
use std::time::{Duration, Instant};

use crate::kvcache::{KvCache, KvKind};
use crate::request::{Request, RequestId, RequestOutput};
use crate::scheduler::{Scheduler, SchedulerConfig};
use crate::blockstore::{Located, SharedStore};
use crate::step::{Executor, StepDelta};
use crate::store::{StoreHandle, StoreIndex};
use insystem_kvkey::BlockHash;
use serde::Serialize;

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

/// Upper bounds in seconds of `EngineStats::queue_wait`.
pub const WAIT_BOUNDS: &[f64] = &[0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0];
/// Upper bounds in tokens of `EngineStats::step_tokens`.
pub const STEP_BOUNDS: &[f64] = &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0];

/// Observations counted under fixed upper bounds; the last count is past every bound.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Hist {
    pub counts: Vec<u64>,
    pub sum: f64,
}

impl Hist {
    pub fn observe(&mut self, bounds: &[f64], v: f64) {
        if self.counts.is_empty() {
            self.counts = vec![0; bounds.len() + 1];
        }
        self.counts[bounds.iter().position(|&b| v <= b).unwrap_or(bounds.len())] += 1;
        self.sum += v;
    }

    pub fn add(&mut self, o: &Hist) {
        if self.counts.len() < o.counts.len() {
            self.counts.resize(o.counts.len(), 0);
        }
        for (a, b) in self.counts.iter_mut().zip(&o.counts) {
            *a += b;
        }
        self.sum += o.sum;
    }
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
    /// Seconds from a request's arrival to its first admission.
    pub queue_wait: Hist,
    /// Tokens computed per step, for steps of decodes alone and steps with prompt tokens.
    pub step_tokens_decode: Hist,
    pub step_tokens_mixed: Hist,
}

/// What one step computes: sequences decoding one token, and sequences prefilling with their tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepShape {
    pub decode: u32,
    pub prefill_seqs: u32,
    pub prefill_tokens: u32,
}

impl StepShape {
    pub fn of(delta: &StepDelta) -> Self {
        let mut s = Self::default();
        for q in &delta.seqs {
            if q.num_tokens > 1 {
                s.prefill_seqs += 1;
                s.prefill_tokens += q.num_tokens;
            } else {
                s.decode += 1;
            }
        }
        s
    }
}

pub struct Engine<E: Executor> {
    started: Instant,
    pub sched: Scheduler,
    pub exec: E,
    pub stats: EngineStats,
    depth: usize,
    /// Batch sizes the executor pads a decode step up to.
    decode_sizes: Vec<usize>,
    /// Steps submitted and not yet waited for: what each computes and when it was submitted.
    inflight: std::collections::VecDeque<(StepShape, Instant)>,
    /// One line per finished step: `decode,prefill_seqs,prefill_tokens,drafts,seconds`.
    pub step_log: Option<Box<dyn std::io::Write + Send>>,
    last_result: Option<Instant>,
    /// When each request not yet admitted arrived.
    queued: HashMap<RequestId, Instant>,
}

impl<E: Executor> Engine<E> {
    /// An engine with its own block store index, sized by the executor.
    pub fn new(cfg: EngineConfig, exec: E) -> anyhow::Result<Self> {
        let spec = exec.cache_spec();
        let store = StoreIndex::handle(spec.store_blocks, spec.disk_blocks);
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
        let decode_sizes = exec.decode_sizes();
        Ok(Self { started: Instant::now(), sched, exec, stats: EngineStats::default(), depth: cfg.pipeline_depth, decode_sizes, inflight: Default::default(), step_log: None, last_result: None, queued: HashMap::new() })
    }

    /// The store's entries for the prefix `hashes`, up to its first hash the store lacks.
    pub fn export(&mut self, hashes: &[BlockHash]) -> anyhow::Result<Vec<ExportedBlock>> {
        self.flush_store()?;
        let entries = self.prefix_entries(hashes);
        let Some(store) = self.exec.store() else { return Ok(Vec::new()) };
        Ok(take_prefix(&entries, |h, g| store.read(h, g).map(|data| ExportedBlock { hash: *h, group: g, data })))
    }

    /// Where the store holds each entry of the prefix `hashes`, up to its first hash the store
    /// lacks.
    pub fn locate(&mut self, hashes: &[BlockHash]) -> anyhow::Result<Vec<Located>> {
        self.flush_store()?;
        let entries = self.prefix_entries(hashes);
        let Some(store) = self.exec.store() else { return Ok(Vec::new()) };
        Ok(take_prefix(&entries, |h, g| store.locate(h, g)))
    }

    /// Saves the cache's blocks, and from now on finished requests', to the store (a drain).
    pub fn save_cached(&mut self) -> anyhow::Result<()> {
        self.sched.save_cached();
        self.flush_store()
    }

    /// The store, described for a process on this machine to map.
    pub fn shared_store(&self) -> Option<SharedStore> {
        self.exec.store().and_then(|s| s.describe())
    }

    /// Writes and indexes entries another engine exported, a prefix after `parent`.
    pub fn import(&mut self, blocks: &[ExportedBlock], mut parent: Option<BlockHash>) -> anyhow::Result<()> {
        anyhow::ensure!(self.exec.store().is_some(), "this engine has no block store");
        let room = self.sched.store.lock().expect("store index lock").capacity();
        let mut rest = blocks;
        while !rest.is_empty() {
            // Indexed first, so its spills free the slots the chunk is written to.
            let end = chunk_end(rest, room);
            let (chunk, tail) = rest.split_at(end);
            let entries: Vec<(BlockHash, u32)> = chunk.iter().map(|b| (b.hash, b.group)).collect();
            parent = self.index(&entries, parent);
            self.flush_store()?;
            let store = self.exec.store_mut().expect("checked");
            for b in chunk {
                store.write(b.hash, b.group, &b.data)?;
            }
            rest = tail;
        }
        Ok(())
    }

    /// Copies the leading `entries` of `peer`, a store on this machine, that fit memory, unindexed
    /// until [`Engine::commit`]; returns how many.
    /// A copy that fails leaves none of them.
    pub fn copy_from(&mut self, peer: &SharedStore, entries: &[Located]) -> anyhow::Result<usize> {
        let room = self.sched.store.lock().expect("store index lock").capacity();
        let entries = &entries[..chunk_end(entries, room)];
        anyhow::ensure!(self.exec.store().is_some(), "this engine has no block store");
        // Slots the index does not free first would drop the copies.
        self.sched.reserve_store(entries.iter().map(|l| l.hash).collect::<std::collections::HashSet<_>>().len());
        self.flush_store()?;
        let store = self.exec.store_mut().ok_or_else(|| anyhow::anyhow!("this engine has no block store"))?;
        let copied = store.copy_from(peer, entries);
        if copied.is_err() {
            for l in entries {
                store.forget(&l.hash);
            }
        }
        copied.map(|()| entries.len())
    }

    /// Indexes the first `keep` of `entries` (a prefix after `parent`) and drops the rest.
    pub fn commit(&mut self, entries: &[(BlockHash, u32)], keep: usize, parent: Option<BlockHash>) {
        self.index(&entries[..keep], parent);
        if let Some(store) = self.exec.store_mut() {
            for (h, _) in &entries[keep..] {
                store.forget(h);
            }
        }
    }

    /// Indexes `entries` as a prefix after `parent`; returns its last hash.
    fn index(&mut self, entries: &[(BlockHash, u32)], mut parent: Option<BlockHash>) -> Option<BlockHash> {
        let mut i = 0;
        while i < entries.len() {
            let h = entries[i].0;
            let mut mask = 0u64;
            while i < entries.len() && entries[i].0 == h {
                mask |= 1 << entries[i].1;
                i += 1;
            }
            self.sched.import(h, mask, parent);
            parent = Some(h);
        }
        parent
    }

    /// Each hash of `hashes` with the groups the store index lists for it.
    fn prefix_entries(&self, hashes: &[BlockHash]) -> Vec<(BlockHash, Vec<u32>)> {
        let index = self.sched.store.lock().expect("store index lock");
        hashes.iter().map(|h| (*h, (0..64u32).filter(|g| index.groups(h) & (1 << g) != 0).collect())).collect()
    }

    /// Submits the saves and evictions the scheduler holds, so the store holds every entry its
    /// index lists.
    fn flush_store(&mut self) -> anyhow::Result<()> {
        match self.sched.schedule_store() {
            Some(delta) => self.submit(delta),
            None => Ok(()),
        }
    }

    fn submit(&mut self, delta: StepDelta) -> anyhow::Result<()> {
        self.stats.steps += 1;
        self.stats.scheduled_tokens += delta.seqs.iter().map(|s| s.num_tokens as u64).sum::<u64>();
        self.stats.prefill_tokens += delta.seqs.iter().filter(|s| s.num_tokens > 1).map(|s| s.num_tokens as u64).sum::<u64>();
        let shape = StepShape::of(&delta);
        if !delta.seqs.is_empty() {
            // A newly admitted sequence computes prompt tokens, even one alone after a long hit.
            let prompt = shape.prefill_seqs > 0 || !delta.new_seqs.is_empty();
            let hist = if prompt { &mut self.stats.step_tokens_mixed } else { &mut self.stats.step_tokens_decode };
            hist.observe(STEP_BOUNDS, (shape.decode + shape.prefill_tokens) as f64);
        }
        self.inflight.push_back((shape, Instant::now()));
        self.exec.submit(delta)
    }

    fn tell_time(&mut self) {
        self.sched.now_s = self.exec.now().unwrap_or_else(|| self.started.elapsed().as_secs_f64());
    }

    pub fn add_request(&mut self, req: Request) -> anyhow::Result<()> {
        self.tell_time();
        self.stats.prompt_tokens += req.prompt.len() as u64;
        let id = req.id;
        self.sched.add(req)?;
        self.queued.insert(id, Instant::now());
        Ok(())
    }

    pub fn abort(&mut self, id: RequestId) {
        self.queued.remove(&id);
        self.sched.abort(id);
    }

    /// Changes to the prefixes this engine holds since the last call, for routers.
    pub fn take_events(&mut self) -> Vec<crate::store::KvEvent> {
        self.sched.take_events()
    }

    /// Takes the step sizes of `l`: most sequences, a step's tokens and steps in flight.
    pub fn resize(&mut self, l: &crate::Layout) {
        self.sched.cfg.max_num_seqs = l.max_num_seqs.unwrap_or(self.sched.cfg.max_num_seqs);
        self.sched.cfg.max_num_batched_tokens = l.max_num_batched_tokens.unwrap_or(self.sched.cfg.max_num_batched_tokens);
        self.depth = l.pipeline_depth.unwrap_or(self.depth);
    }

    /// Steps kept in flight.
    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn has_work(&self) -> bool {
        self.sched.has_work() || !self.sched.aborted.is_empty()
    }

    /// Fills the pipeline with newly scheduled steps, then waits for the oldest one and returns
    /// what it produced.
    pub fn step(&mut self) -> anyhow::Result<Vec<RequestOutput>> {
        let t0 = Instant::now();
        self.tell_time();
        while self.sched.num_inflight() < self.depth {
            let delta = self.sched.schedule();
            let now = Instant::now();
            for id in self.sched.admitted.drain(..) {
                if let Some(t) = self.queued.remove(&id) {
                    self.stats.queue_wait.observe(WAIT_BOUNDS, (now - t).as_secs_f64());
                }
            }
            if delta.seqs.is_empty() && delta.loads.is_empty() && delta.saves.is_empty() && delta.evicts.is_empty() {
                break;
            }
            self.submit(delta)?;
        }
        let t1 = Instant::now();
        if self.sched.num_inflight() == 0 {
            self.last_result = None;
            self.stats.sched_time += t1 - t0;
            return Ok(std::mem::take(&mut self.sched.aborted));
        }
        let res = self.exec.wait()?;
        let t2 = Instant::now();
        // A step's time runs from the result before it, or from its own submission if that came
        // later; its rows are its tokens and the drafts it ran.
        let (shape, submitted) = self.inflight.pop_front().unwrap_or((StepShape::default(), t0));
        let drafts = res.seqs.iter().map(|s| s.num_drafts as usize).sum::<usize>();
        let seconds = self.exec.step_seconds().unwrap_or((t2 - self.last_result.map_or(submitted, |r| r.max(submitted))).as_secs_f64());
        self.sched.profile.record_step((shape.decode + shape.prefill_tokens) as usize + drafts, seconds);
        // A decode step is recorded at the size it ran at.
        let decode = if shape.prefill_tokens == 0 && drafts == 0 { crate::padded(&self.decode_sizes, shape.decode as usize) } else { shape.decode as usize + drafts };
        self.sched.profile.record_shape(decode, shape.prefill_tokens as usize, seconds);
        if let Some(log) = &mut self.step_log {
            writeln!(log, "{},{},{},{drafts},{seconds:.6}", shape.decode, shape.prefill_seqs, shape.prefill_tokens)?;
        }
        self.last_result = Some(t2);
        self.sched.step_took(seconds);
        let results = self.sched.update(&res)?;
        self.stats.sampled_tokens += results.iter().map(|r| r.new_tokens.len() as u64).sum::<u64>();
        self.stats.cached_prompt_tokens += results.iter().map(|r| r.num_cached_tokens as u64).sum::<u64>();
        self.stats.exec_time += t2 - t1;
        self.stats.sched_time += (t1 - t0) + t2.elapsed();
        Ok(results)
    }
}

/// How many leading `items` span at most `room` hashes (at least one).
fn chunk_end<T: HasHash>(items: &[T], room: usize) -> usize {
    let mut hashes = 0;
    for (i, it) in items.iter().enumerate() {
        if i == 0 || it.hash() != items[i - 1].hash() {
            hashes += 1;
            if hashes > room.max(1) {
                return i;
            }
        }
    }
    items.len()
}

trait HasHash {
    fn hash(&self) -> BlockHash;
}

impl HasHash for ExportedBlock {
    fn hash(&self) -> BlockHash {
        self.hash
    }
}

impl HasHash for Located {
    fn hash(&self) -> BlockHash {
        self.hash
    }
}

/// One item per entry of `entries`' groups, in order, up to the first hash with an entry
/// `get` lacks or with no entries.
fn take_prefix<T>(entries: &[(BlockHash, Vec<u32>)], get: impl Fn(&BlockHash, u32) -> Option<T>) -> Vec<T> {
    let mut out = Vec::new();
    for (h, groups) in entries {
        match groups.iter().map(|&g| get(h, g)).collect::<Option<Vec<T>>>() {
            Some(found) if !found.is_empty() => out.extend(found),
            _ => break,
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step::SeqStep;

    #[test]
    fn shape_counts_decodes_and_prefill_chunks() {
        let seq = |n| SeqStep { id: 0, num_tokens: n, max_drafts: 0, new_blocks: Default::default(), mask: None };
        let delta = StepDelta { seqs: vec![seq(1), seq(1), seq(300), seq(7)], ..Default::default() };
        assert_eq!(StepShape::of(&delta), StepShape { decode: 2, prefill_seqs: 2, prefill_tokens: 307 });
    }
}
