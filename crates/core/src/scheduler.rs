//! Continuous-batching scheduler with one token budget for prefill and decode.
//!
//! Each step every running sequence wants its next input computed: the rest of its known tokens
//! (a prefill, chunked to the budget), else one decode step on the token its last in-flight step
//! will sample. Running sequences are served first, in admission order, then waiting sequences
//! are admitted while the budget and the sequence cap allow. When the cache cannot grow a running
//! sequence, the most recently admitted one is preempted: the executor drops it and it is
//! recomputed later from its tokens.
//!
//! Steps are pipelined: a step can be scheduled while earlier ones are still running, so a
//! sequence's tokens are known only up to its last returned step. The scheduler therefore counts
//! each sequence's in-flight work (steps that will sample, the drafts they may still accept) and
//! reserves blocks and length for the most it can produce. A sequence that finishes may already
//! be part of a later step; that step's output for it is dropped. Blocks are given back only once
//! no submitted step can still write them. Each sequence carries an epoch that changes when it
//! is preempted, so results of steps scheduled before the preemption are dropped too.
//!
//! With a block store, every cached block the cache reuses is first saved to the store (whose
//! least recently used entries move to its disk tier, if any), and an admitted sequence whose
//! prefix the store extends first loads those blocks, from memory or disk: it waits out one
//! step in `loading`, then runs from the end of the loaded prefix. If a load fails it is admitted
//! again without the store.
//!
//! A request with a session remembers its full blocks when it finishes. When a later request of
//! the session extends its whole prompt, the remembered blocks that prompt does not reach (output
//! its chat template drops, such as reasoning) are dead: chained hashes make them unreachable,
//! so they are evicted first, from the cache and the store, and never saved.

use std::collections::{HashSet, VecDeque};

use insystem_kvkey::BlockHash;

use crate::kvcache::{KvCache, Tables, NULL_BLOCK};
use crate::kvstats::{Ghost, KvStats};
use crate::request::{Constraint, FinishReason, Request, RequestId, RequestOutput, SamplingParams};
use crate::step::{Load, NewSeq, Sampling, SeqStep, StepDelta, StepResult};
use crate::store::{BlockCopy, KvEvent, Medium, Moves, StoreHandle};

#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub max_model_len: usize,
    pub eos_token_ids: Vec<u32>,
    /// Most draft tokens per greedy decode step; 0 turns speculation off.
    pub num_speculative_tokens: usize,
    /// Start of every request's block hash chain (see `insystem_kvkey`).
    pub kv_root: BlockHash,
    /// Tokens of output each sequence is promised room for when admitted.
    pub decode_reserve_tokens: usize,
    /// Save every finished sequence's full blocks to the store, for decode engines to fetch
    /// (a prefill engine).
    pub save_finished: bool,
}

struct Seq {
    id: RequestId,
    epoch: u32,
    /// Tokens known to the core: the prompt, then every returned output token.
    tokens: Vec<u32>,
    num_prompt: usize,
    /// Positions scheduled so far, not counting drafts.
    num_scheduled: usize,
    /// In-flight steps that will sample, and the drafts they may still accept.
    inflight_samples: usize,
    inflight_drafts: usize,
    blocks: Tables,
    hash_start: BlockHash,
    hashes: Vec<BlockHash>,
    /// Block hashes of the full blocks of `tokens[..len - 1]`, for admission; kept while the
    /// sequence waits so a blocked admission does not hash its prompt again every step.
    prefix_hashes: Vec<BlockHash>,
    params: SamplingParams,
    sampling: Sampling,
    /// The executor holds this sequence's state.
    known_to_executor: bool,
    num_cached_tokens: usize,
    reported_cached: bool,
    /// Prefix hits may load from the block store (cleared after a failed load).
    use_store: bool,
    /// Entries its pending store load reads from memory and from disk.
    loads_by_tier: (u64, u64),
    /// Its pending store load's lookup tally, counted when the load succeeds.
    lookup: Option<(KvStats, Vec<BlockHash>)>,
    constraint: Option<Constraint>,
    session: Option<String>,
}

/// What stopped admission with requests still waiting, counted per scheduling pass.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Stalls {
    /// Their uncached prompt and reserve did not fit the KV cache.
    pub kv: u64,
    /// The step's token budget was spent.
    pub budget: u64,
    /// `max_num_seqs` were running.
    pub seqs: u64,
    /// A running sequence was preempted this pass.
    pub preempted: u64,
}

impl Seq {
    /// Fewest output tokens once in-flight steps return.
    fn min_generated(&self) -> usize {
        self.tokens.len() - self.num_prompt + self.inflight_samples
    }
    /// Most tokens once in-flight steps return.
    fn max_len(&self) -> usize {
        self.tokens.len() + self.inflight_samples + self.inflight_drafts
    }
    /// Positions that may hold KV once in-flight steps return.
    fn max_positions(&self) -> usize {
        self.num_scheduled + self.inflight_drafts
    }
}

/// What one sequence was given in a submitted step.
struct Scheduled {
    id: RequestId,
    epoch: u32,
    max_drafts: usize,
    samples: bool,
}

struct Submitted {
    step: u64,
    seqs: Vec<Scheduled>,
    /// Sequences whose blocks this step loads from the store.
    loading: Vec<(RequestId, u32)>,
}

pub struct Scheduler {
    pub cfg: SchedulerConfig,
    pub kv: KvCache,
    waiting: VecDeque<Seq>,
    running: Vec<Seq>,
    /// Admitted sequences waiting for their blocks to load from the store.
    loading: Vec<Seq>,
    /// Submitted steps whose results have not returned, oldest first.
    inflight: VecDeque<Submitted>,
    pub store: StoreHandle,
    /// Store traffic for the next step.
    evicts: Vec<BlockHash>,
    spills: Vec<BlockHash>,
    saves: Vec<BlockCopy>,
    loads: Vec<Load>,
    events: Vec<KvEvent>,
    /// The waiting sequence that last failed admission for lack of blocks, and the free blocks
    /// then; it is not tried again until more are free.
    blocked: Option<(RequestId, usize)>,
    /// Blocks to release once the result of the given step has returned.
    deferred_free: Vec<(u64, Tables)>,
    /// Sequences the executor must drop, sent with the next step.
    to_drop: Vec<RequestId>,
    next_step: u64,
    pub num_preemptions: u64,
    pub aborted: Vec<RequestOutput>,
    pub spec_proposed: u64,
    pub spec_accepted: u64,
    /// Store entries loaded into the cache from memory and from disk, by loads that succeeded.
    pub store_loads: u64,
    pub disk_loads: u64,
    pub kv_stats: KvStats,
    /// Requests admitted (or readmitted) since the engine last took them.
    pub admitted: Vec<RequestId>,
    /// Scheduling passes that left requests waiting, by what stopped admission.
    pub stalls: Stalls,
    /// Blocks any group gave up, about twice as many as every tier holds.
    ghost: Ghost,
    /// The workload seen since the profile was last taken.
    pub profile: crate::profile::WorkloadProfile,
    /// Finished requests with a session, not yet followed: session, prompt blocks, block hashes;
    /// oldest first.
    sessions: VecDeque<(String, usize, Vec<BlockHash>)>,
    /// Hashes in `sessions`, at most the primary group's block count.
    remembered: usize,
}

impl Scheduler {
    /// `store` is the block store's index, this engine's own or shared with others.
    pub fn new(cfg: SchedulerConfig, kv: KvCache, store: StoreHandle) -> Self {
        let held = kv.primary_blocks() * kv.num_groups() + store.lock().map(|s| s.capacity() + s.disk_capacity()).unwrap_or(0);
        Self {
            cfg,
            kv,
            waiting: VecDeque::new(),
            running: Vec::new(),
            loading: Vec::new(),
            inflight: VecDeque::new(),
            store,
            evicts: Vec::new(),
            spills: Vec::new(),
            saves: Vec::new(),
            loads: Vec::new(),
            events: Vec::new(),
            blocked: None,
            deferred_free: Vec::new(),
            to_drop: Vec::new(),
            next_step: 0,
            num_preemptions: 0,
            aborted: Vec::new(),
            spec_proposed: 0,
            spec_accepted: 0,
            store_loads: 0,
            disk_loads: 0,
            kv_stats: KvStats::default(),
            admitted: Vec::new(),
            stalls: Stalls::default(),
            ghost: Ghost::new(2 * held),
            profile: crate::profile::WorkloadProfile::new(),
            sessions: VecDeque::new(),
            remembered: 0,
        }
    }

    pub fn add(&mut self, req: Request) -> anyhow::Result<()> {
        anyhow::ensure!(!req.prompt.is_empty(), "empty prompt");
        anyhow::ensure!(
            req.prompt.len() < self.cfg.max_model_len,
            "prompt of {} tokens does not fit max_model_len {}",
            req.prompt.len(),
            self.cfg.max_model_len
        );
        anyhow::ensure!(req.prompt.len() < self.kv.max_tokens(), "prompt does not fit the KV cache");
        let p = &req.params;
        let sampling = Sampling { temperature: p.temperature, top_k: p.top_k, top_p: p.top_p, seed: p.seed.unwrap_or(req.id), top_logprobs: p.top_logprobs };
        let hash_start = match &req.cache_salt {
            Some(salt) => insystem_kvkey::salted(self.cfg.kv_root, salt),
            None => self.cfg.kv_root,
        };
        // Hashed now only for a session, to find what its previous request left dead.
        let prefix_hashes = match &req.session {
            Some(key) => {
                let hashes = insystem_kvkey::block_hashes(hash_start, &req.prompt[..req.prompt.len() - 1], self.kv.block_size);
                self.demote_dead(key, &hashes);
                hashes
            }
            None => Vec::new(),
        };
        self.waiting.push_back(Seq {
            id: req.id,
            epoch: 0,
            num_prompt: req.prompt.len(),
            tokens: req.prompt,
            num_scheduled: 0,
            inflight_samples: 0,
            inflight_drafts: 0,
            blocks: self.kv.empty_tables(),
            hash_start,
            hashes: Vec::new(),
            prefix_hashes,
            params: req.params,
            constraint: req.constraint,
            session: req.session,
            sampling,
            known_to_executor: false,
            num_cached_tokens: 0,
            reported_cached: false,
            use_store: true,
            loads_by_tier: (0, 0),
            lookup: None,
        });
        Ok(())
    }

    /// Finds the latest finished request of `session` whose whole prompt `prompt` (the next
    /// prompt's hashes) extends, demotes its blocks `prompt` does not reach, in the cache and
    /// the store, and forgets it. Requests of other branches (sub-agents) are left alone.
    fn demote_dead(&mut self, session: &str, prompt: &[BlockHash]) {
        let live: HashSet<&BlockHash> = prompt.iter().collect();
        let Some(i) = self.sessions.iter().rposition(|(k, p, hs)| k == session && hs[..*p].iter().all(|h| live.contains(h))) else { return };
        let (_, _, old) = self.sessions.remove(i).expect("found");
        self.remembered -= old.len();
        let dead: Vec<BlockHash> = old.into_iter().filter(|h| !live.contains(h)).collect();
        self.kv.demote(&dead);
        let mut store = self.store.lock().expect("store index lock");
        dead.iter().for_each(|h| store.demote(*h));
    }

    /// Remembers a finished request's block hashes, the first `prompt` of them its prompt's,
    /// forgetting the oldest past the primary group's block count.
    fn remember(&mut self, session: String, prompt: usize, hashes: Vec<BlockHash>) {
        self.remembered += hashes.len();
        self.sessions.push_back((session, prompt, hashes));
        while self.remembered > self.kv.primary_blocks() {
            self.remembered -= self.sessions.pop_front().expect("over the cap").2.len();
        }
    }

    pub fn abort(&mut self, id: RequestId) {
        let s = if let Some(i) = self.waiting.iter().position(|s| s.id == id) {
            self.waiting.remove(i)
        } else if let Some(i) = self.running.iter().position(|s| s.id == id) {
            Some(self.running.remove(i))
        } else if let Some(i) = self.loading.iter().position(|s| s.id == id) {
            Some(self.loading.remove(i))
        } else {
            None
        };
        if let Some(mut s) = s {
            self.retire(&mut s);
            self.aborted.push(Self::finish_output(&s, FinishReason::Abort));
        }
    }

    fn finish_output(s: &Seq, r: FinishReason) -> RequestOutput {
        RequestOutput { id: s.id, new_tokens: vec![], logprobs: vec![], top_logprobs: vec![], finished: Some(r), num_prompt_tokens: s.num_prompt, num_cached_tokens: s.num_cached_tokens }
    }

    pub fn num_waiting(&self) -> usize {
        self.waiting.len()
    }
    pub fn num_running(&self) -> usize {
        self.running.len()
    }
    /// Blocks held by running sequences: the work an engine is carrying.
    pub fn active_blocks(&self) -> usize {
        self.running.iter().map(|s| s.blocks[0].len()).sum()
    }
    pub fn num_inflight(&self) -> usize {
        self.inflight.len()
    }
    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty() || !self.loading.is_empty() || !self.inflight.is_empty() || !self.saves.is_empty() || !self.evicts.is_empty() || !self.spills.is_empty()
    }

    /// Changes to the prefixes this engine holds, in the cache and the store, since the last call.
    pub fn take_events(&mut self) -> Vec<KvEvent> {
        let mut ev = self.kv.take_events();
        ev.append(&mut self.events);
        ev
    }

    /// Saves the cached blocks the cache just gave up to the store, evicting what the store must
    /// drop to hold them. The executor copies them before the step that reuses them runs.
    fn save_evicted(&mut self) {
        let evicted = self.kv.take_evicted();
        let primary = self.kv.primary() as u32;
        for (c, _) in &evicted {
            self.ghost.evicted(c.hash, c.group == primary);
        }
        self.save(evicted);
    }

    /// Saves every block the cache holds to the store, and from now on each finished
    /// request's blocks, so a peer can fetch them before this engine exits.
    pub fn save_cached(&mut self) {
        self.cfg.save_finished = true;
        let cached = self.kv.cached();
        self.save(cached);
    }

    /// Saves cached blocks to the store, unless it holds them already.
    fn save(&mut self, copies: Vec<(BlockCopy, Option<BlockHash>)>) {
        let store = self.store.clone();
        let mut store = store.lock().expect("store index lock");
        if !store.is_enabled() {
            return;
        }
        for (c, parent) in copies {
            if store.contains(&c.hash, c.group as usize) {
                store.touch(c.hash);
                continue;
            }
            let was = store.medium(&c.hash);
            let moves = store.insert(c.hash, 1 << c.group, parent);
            // Spilled earlier in this step: its bytes are still in memory, so it stays there.
            if was == Some(Medium::Disk) {
                self.spills.retain(|h| *h != c.hash);
            }
            self.apply_moves(moves);
            self.saves.push(c);
            self.stored(c.hash, parent, was);
        }
    }

    /// Events for an entry now in the store's memory that was in `was`.
    fn stored(&mut self, hash: BlockHash, parent: Option<BlockHash>, was: Option<Medium>) {
        if !self.kv.publish_events || was == Some(Medium::Store) {
            return;
        }
        if was == Some(Medium::Disk) {
            self.events.push(KvEvent::BlockRemoved { block_hashes: vec![hash], medium: Medium::Disk });
        }
        self.events.push(KvEvent::BlockStored { block_hashes: vec![hash], parent_block_hash: parent, medium: Medium::Store });
    }

    /// Sends what the store index moved to the executor: spills to disk and evictions.
    fn apply_moves(&mut self, m: Moves) {
        for (h, parent) in m.spilled {
            self.spills.push(h);
            if self.kv.publish_events {
                self.events.push(KvEvent::BlockRemoved { block_hashes: vec![h], medium: Medium::Store });
                self.events.push(KvEvent::BlockStored { block_hashes: vec![h], parent_block_hash: parent, medium: Medium::Disk });
            }
        }
        for (h, medium) in m.evicted {
            match medium {
                Medium::Disk => self.kv_stats.disk_evicted += 1,
                _ => self.kv_stats.store_evicted += 1,
            }
            self.saves.retain(|s| s.hash != h);
            self.spills.retain(|s| *s != h);
            self.evicts.push(h);
            self.removed(h, medium);
        }
    }

    fn removed(&mut self, hash: BlockHash, medium: Medium) {
        if self.kv.publish_events {
            self.events.push(KvEvent::BlockRemoved { block_hashes: vec![hash], medium });
        }
    }

    /// The hashes of a prompt's full blocks, under `salt`, as the cache keys them. The last
    /// token is left out: it is always computed.
    pub fn prompt_hashes(&self, prompt: &[u32], salt: Option<&str>) -> Vec<BlockHash> {
        let start = salt.map_or(self.cfg.kv_root, |s| insystem_kvkey::salted(self.cfg.kv_root, s));
        insystem_kvkey::block_hashes(start, &prompt[..prompt.len().saturating_sub(1)], self.kv.block_size)
    }

    /// Leading entries of `hashes` this engine holds, in its cache or its store.
    pub fn held_prefix_len(&self, hashes: &[BlockHash]) -> usize {
        let store = self.store.lock().expect("store index lock");
        let cached = self.kv.cached_prefix_len(hashes);
        cached + hashes[cached..].iter().take_while(|h| store.has_hash(h)).count()
    }

    /// Records an entry another engine exported, holding `groups` (bits), as in the store; the
    /// caller writes its bytes to the executor's store.
    pub fn import(&mut self, hash: BlockHash, groups: u64, parent: Option<BlockHash>) {
        let store = self.store.clone();
        let mut store = store.lock().expect("store index lock");
        if !store.is_enabled() {
            return;
        }
        let was = store.medium(&hash);
        let moves = store.insert(hash, groups, parent);
        // An eviction or spill of this hash still to be sent would drop or move the bytes just
        // written.
        self.evicts.retain(|h| *h != hash);
        self.spills.retain(|h| *h != hash);
        self.apply_moves(moves);
        self.stored(hash, parent, was);
    }

    /// Frees store memory for `n` entries the caller is about to write, unindexed.
    pub fn reserve_store(&mut self, n: usize) {
        let store = self.store.clone();
        let moves = store.lock().expect("store index lock").reserve(n);
        self.apply_moves(moves);
    }

    /// Saves a finished sequence's full blocks to the store.
    fn save_sequence(&mut self, s: &Seq) {
        let copies = (0..s.hashes.len())
            .flat_map(|k| {
                let parent = k.checked_sub(1).map(|p| s.hashes[p]);
                s.blocks.iter().enumerate().filter(move |(_, t)| t.get(k).is_some_and(|&b| b != NULL_BLOCK)).map(move |(g, t)| (BlockCopy { hash: s.hashes[k], group: g as u32, block: t[k] }, parent))
            })
            .collect();
        self.save(copies);
    }

    /// Where an admitted prompt's blocks were found (`hit` of them, `loads` from the store), how
    /// far back it reached for those the cache had given up, and their hashes.
    fn tally_lookup(&self, prompt: &[BlockHash], hit: usize, loads: &[BlockCopy]) -> (KvStats, Vec<BlockHash>) {
        let loaded: HashSet<BlockHash> = loads.iter().map(|c| c.hash).collect();
        let store = self.store.lock().expect("store index lock");
        let (mut st, mut reused) = (KvStats::default(), Vec::new());
        for (k, h) in prompt.iter().enumerate() {
            if k < hit && !loaded.contains(h) {
                st.lookup_device += 1;
                continue;
            }
            if let Some(d) = self.ghost.distance(h) {
                st.observe_distance(d);
                reused.push(*h);
                if k >= hit {
                    st.recomputed_tokens += self.kv.block_size as u64;
                }
            }
            match (k < hit, store.medium(h)) {
                (false, _) => st.lookup_miss += 1,
                (true, Some(Medium::Disk)) => st.lookup_disk += 1,
                (true, _) => st.lookup_store += 1,
            }
        }
        (st, reused)
    }

    /// Adds an admission's lookup tally, forgetting the ghost entries it reused.
    fn count_lookup(&mut self, (st, reused): (KvStats, Vec<BlockHash>)) {
        self.kv_stats.add(&st);
        for h in &reused {
            self.ghost.forget(h);
        }
    }

    fn new_seq(s: &Seq) -> NewSeq {
        NewSeq { id: s.id, tokens: s.tokens.clone(), num_prompt: s.num_prompt as u32, num_computed: s.num_scheduled as u32, blocks: s.blocks.clone(), sampling: s.sampling }
    }

    /// Gives back a sequence's blocks (once no submitted step can write them), tells the
    /// executor to drop it, and resets its progress so it can be recomputed.
    fn retire(&mut self, s: &mut Seq) {
        let blocks = std::mem::replace(&mut s.blocks, self.kv.empty_tables());
        self.release_after_inflight(blocks);
        if s.known_to_executor {
            self.to_drop.push(s.id);
            s.known_to_executor = false;
        }
        s.epoch += 1;
        s.hashes.clear();
        s.num_scheduled = 0;
        s.inflight_samples = 0;
        s.inflight_drafts = 0;
    }

    /// Releases blocks once every submitted step, which may still write them, has returned.
    fn release_after_inflight(&mut self, blocks: Tables) {
        match self.inflight.back() {
            Some(sub) => self.deferred_free.push((sub.step, blocks)),
            None => self.kv.release(&blocks),
        }
    }

    fn preempt_last(&mut self) {
        // Work already scheduled will be computed before any later step reads it: keep it.
        let last = self.running.len() - 1;
        let upto = self.running[last].num_scheduled;
        self.register_full_blocks(last, upto);
        let mut s = self.running.pop().expect("preempt with nothing running");
        self.retire(&mut s);
        self.num_preemptions += 1;
        self.waiting.push_front(s);
    }

    /// Registers the full blocks of running sequence `i` below position `upto` in the prefix
    /// cache. Steps run in order, so a block whose positions were scheduled in a submitted step
    /// is computed before any later step can read it through a prefix hit.
    fn register_full_blocks(&mut self, i: usize, upto: usize) {
        let bs = self.kv.block_size;
        let s = &mut self.running[i];
        while s.hashes.len() < upto.min(s.tokens.len()) / bs {
            let k = s.hashes.len();
            let parent = if k == 0 { s.hash_start } else { s.hashes[k - 1] };
            let h = insystem_kvkey::chain(parent, &s.tokens[k * bs..(k + 1) * bs], &[]);
            s.hashes.push(h);
            self.kv.register(&s.blocks, k, h, (k > 0).then_some(parent));
        }
    }

    /// Blocks a running sequence may still need: the rest of its known tokens, what in-flight
    /// steps may add, and its decode reserve.
    fn promised(&self, s: &Seq) -> usize {
        let reach = s.tokens.len().max(s.max_positions()) + s.inflight_samples + self.cfg.decode_reserve_tokens;
        self.blocks_for(reach).saturating_sub(s.blocks[0].len())
    }

    fn blocks_for(&self, positions: usize) -> usize {
        positions.div_ceil(self.kv.block_size)
    }

    /// Picks the next step's work. A delta without `seqs` means nothing can run now.
    pub fn schedule(&mut self) -> StepDelta {
        let mut budget = self.cfg.max_num_batched_tokens;
        let mut steps: Vec<SeqStep> = Vec::new();
        let mut new_seqs: Vec<NewSeq> = Vec::new();
        let mut record: Vec<Scheduled> = Vec::new();
        let mut preempted = false;
        let mut greedy_decodes = 0;

        let mut i = 0;
        while i < self.running.len() && budget > 0 {
            let s = &self.running[i];
            // With several decode steps in flight, scheduled positions run ahead of known tokens.
            let known_left = s.tokens.len().saturating_sub(s.num_scheduled);
            // A decode step feeds one token: the last known one, or the one an in-flight step
            // will sample.
            let (n, max_drafts) = if known_left > 1 {
                (known_left.min(budget), 0)
            } else if (known_left == 1 || (s.num_scheduled < s.tokens.len() + s.inflight_samples && s.constraint.is_none()))
                && s.min_generated() < s.params.max_tokens as usize
                && s.max_len() < self.cfg.max_model_len
            {
                let room = (s.params.max_tokens as usize - s.min_generated() - 1).min(self.cfg.max_model_len - s.max_len() - 1);
                // A grammar's next mask needs the sampled token, so constrained sequences take no drafts.
                let greedy = s.params.temperature <= 0.0 && s.constraint.is_none();
                greedy_decodes += greedy as usize;
                let k = if greedy { self.cfg.num_speculative_tokens.min(room).min(budget - 1) } else { 0 };
                (1, k)
            } else {
                // Waiting for an in-flight step, or it finishes when its results return.
                i += 1;
                continue;
            };
            // Window groups give back what no query from here on sees, once it is cached.
            let num_scheduled = s.num_scheduled;
            self.register_full_blocks(i, num_scheduled);
            let trimmed = self.kv.trim(&mut self.running[i].blocks, num_scheduled);
            self.release_after_inflight(trimmed);
            let s = &self.running[i];
            let need = self.blocks_for(s.max_positions() + n + max_drafts).saturating_sub(s.blocks[0].len());
            if !self.kv.can_allocate(need) {
                // Free room by preempting the newest sequence. Its blocks may stay in use until
                // in-flight steps return; then nothing more is scheduled this step.
                preempted = true;
                let victim_is_self = self.running.len() - 1 == i;
                self.preempt_last();
                if victim_is_self || !self.kv.can_allocate(need) {
                    break;
                }
            }
            let new_blocks = self.kv.allocate(need).expect("checked");
            let s = &mut self.running[i];
            if !s.known_to_executor {
                new_seqs.push(Self::new_seq(s));
                s.known_to_executor = true;
            }
            for (t, new) in s.blocks.iter_mut().zip(&new_blocks) {
                t.extend_from_slice(new);
            }
            let samples = s.num_scheduled + n >= s.tokens.len();
            s.num_scheduled += n;
            s.inflight_samples += samples as usize;
            s.inflight_drafts += max_drafts;
            let mask = s.constraint.as_ref().filter(|_| samples).map(Constraint::allowed);
            steps.push(SeqStep { id: s.id, num_tokens: n as u32, max_drafts: max_drafts as u32, new_blocks, mask });
            record.push(Scheduled { id: s.id, epoch: s.epoch, max_drafts, samples });
            budget -= n + max_drafts;
            i += 1;
        }

        // Admission keeps the room running sequences were promised, and admits a request only if
        // its whole uncached prompt and its own reserve fit beside that.
        let mut promised: usize = self.running.iter().chain(&self.loading).map(|s| self.promised(s)).sum();
        let mut loading = Vec::new();
        let mut no_room = false;
        while !preempted && budget > 0 && self.running.len() + self.loading.len() < self.cfg.max_num_seqs && !self.waiting.is_empty() {
            let free: usize = self.kv.num_free().iter().sum();
            if self.blocked.is_some_and(|(id, f)| id == self.waiting[0].id && free <= f) {
                no_room = true;
                break;
            }
            let s = self.waiting.front_mut().unwrap();
            // A prefix hit never covers the last token: at least one is computed to sample from.
            let full = (s.tokens.len() - 1) / self.kv.block_size;
            if s.prefix_hashes.len() != full {
                s.prefix_hashes = insystem_kvkey::block_hashes(s.hash_start, &s.tokens[..s.tokens.len() - 1], self.kv.block_size);
            }
            let mut hashes = s.prefix_hashes.clone();
            let store = self.store.lock().expect("store index lock");
            let use_store = s.use_store && store.is_enabled();
            let hit = self.kv.acquire_prefix(&hashes, |g, k| use_store && store.contains(&hashes[k], g));
            drop(store);
            hashes.truncate(hit.num_blocks());
            let cached = hit.num_blocks() * self.kv.block_size;
            let footprint = (s.tokens.len() + self.cfg.decode_reserve_tokens).div_ceil(self.kv.block_size) - hit.num_blocks();
            // Alone in the engine a request is admitted as long as its next chunk fits.
            let alone = self.running.is_empty() && self.loading.is_empty();
            if !alone && !self.kv.can_allocate(promised + footprint) {
                self.kv.release(&hit.tables);
                self.blocked = Some((s.id, free));
                no_room = true;
                break;
            }
            promised += footprint;
            if !hit.loads.is_empty() {
                // The store extends the prefix: load it this step, compute from the next.
                let mut s = self.waiting.pop_front().unwrap();
                // Counted once the load succeeds; a failed one is admitted, and counted, again.
                s.lookup = Some(self.tally_lookup(&s.prefix_hashes, hashes.len(), &hit.loads));
                self.admitted.push(s.id);
                let mut store = self.store.lock().expect("store index lock");
                s.loads_by_tier = (0, 0);
                for c in &hit.loads {
                    match store.medium(&c.hash) {
                        Some(Medium::Disk) => s.loads_by_tier.1 += 1,
                        _ => s.loads_by_tier.0 += 1,
                    }
                    store.touch(c.hash);
                    self.loads.push(Load { seq: s.id, copy: *c });
                }
                if !s.reported_cached {
                    s.num_cached_tokens = cached;
                }
                s.blocks = hit.tables;
                s.hashes = hashes;
                s.num_scheduled = cached;
                loading.push((s.id, s.epoch));
                self.loading.push(s);
                continue;
            }
            let hit = hit.tables;
            let n = (s.tokens.len() - cached).min(budget);
            let need = (cached + n).div_ceil(self.kv.block_size) - hit[0].len();
            if !self.kv.can_allocate(need) {
                self.kv.release(&hit);
                self.blocked = Some((s.id, free));
                no_room = true;
                break;
            }
            let mut s = self.waiting.pop_front().unwrap();
            let t = self.tally_lookup(&s.prefix_hashes, hashes.len(), &[]);
            self.count_lookup(t);
            self.admitted.push(s.id);
            if !s.reported_cached {
                s.num_cached_tokens = cached;
            }
            s.blocks = hit;
            // Blocks allocated now come out of the promise just made.
            promised -= need.min(promised);
            for (t, new) in s.blocks.iter_mut().zip(self.kv.allocate(need).expect("checked")) {
                t.extend(new);
            }
            s.hashes = hashes;
            s.num_scheduled = cached;
            new_seqs.push(Self::new_seq(&s));
            s.num_scheduled = cached + n;
            let samples = s.num_scheduled == s.tokens.len();
            s.inflight_samples = samples as usize;
            s.known_to_executor = true;
            let mask = s.constraint.as_ref().filter(|_| samples).map(Constraint::allowed);
            steps.push(SeqStep { id: s.id, num_tokens: n as u32, max_drafts: 0, new_blocks: self.kv.empty_tables(), mask });
            record.push(Scheduled { id: s.id, epoch: s.epoch, max_drafts: 0, samples });
            self.running.push(s);
            budget -= n;
        }

        // Counted for passes that submit compute, so passes that find nothing to run do not.
        if !self.waiting.is_empty() && (!steps.is_empty() || !self.loads.is_empty()) {
            let st = &mut self.stalls;
            match () {
                _ if no_room => st.kv += 1,
                _ if preempted => st.preempted += 1,
                _ if budget == 0 => st.budget += 1,
                _ => st.seqs += 1,
            }
        }
        self.save_evicted();
        let step = self.next_step;
        // Store traffic alone is a step too: a finished sequence's saves must reach the store
        // while the engine is otherwise idle.
        if steps.is_empty() && self.loads.is_empty() && self.saves.is_empty() && self.evicts.is_empty() && self.spills.is_empty() {
            return StepDelta { step, ..Default::default() };
        }
        if greedy_decodes > 0 {
            self.profile.record_decode(greedy_decodes);
        }
        self.next_step += 1;
        self.inflight.push_back(Submitted { step, seqs: record, loading });
        StepDelta {
            step,
            evicts: std::mem::take(&mut self.evicts),
            spills: std::mem::take(&mut self.spills),
            saves: std::mem::take(&mut self.saves),
            loads: std::mem::take(&mut self.loads),
            finished: std::mem::take(&mut self.to_drop),
            new_seqs,
            seqs: steps,
        }
    }

    /// A step of only the store traffic held for the next step (saves, spills and evictions),
    /// or `None` when there is none.
    pub fn schedule_store(&mut self) -> Option<StepDelta> {
        if self.saves.is_empty() && self.evicts.is_empty() && self.spills.is_empty() {
            return None;
        }
        let step = self.next_step;
        self.next_step += 1;
        self.inflight.push_back(Submitted { step, seqs: Vec::new(), loading: Vec::new() });
        Some(StepDelta { step, evicts: std::mem::take(&mut self.evicts), spills: std::mem::take(&mut self.spills), saves: std::mem::take(&mut self.saves), ..Default::default() })
    }

    /// Applies the result of the oldest in-flight step.
    pub fn update(&mut self, res: &StepResult) -> anyhow::Result<Vec<RequestOutput>> {
        let Submitted { step, seqs: record, loading } = self.inflight.pop_front().ok_or_else(|| anyhow::anyhow!("result for step {} with none in flight", res.step))?;
        anyhow::ensure!(res.step == step && res.seqs.len() == record.len(), "result for step {} ({} seqs), expected step {step} ({} seqs)", res.step, res.seqs.len(), record.len());
        for (id, epoch) in loading {
            let Some(i) = self.loading.iter().position(|s| s.id == id && s.epoch == epoch) else { continue };
            let mut s = self.loading.remove(i);
            if res.failed_loads.contains(&id) {
                // Forget what the store claimed to hold for this prefix and start over without it.
                let store = self.store.clone();
                let mut store = store.lock().expect("store index lock");
                for h in &s.hashes {
                    if let Some(medium) = store.remove(h) {
                        self.spills.retain(|x| x != h);
                        self.evicts.push(*h);
                        self.removed(*h, medium);
                    }
                }
                let blocks = std::mem::replace(&mut s.blocks, self.kv.empty_tables());
                self.release_after_inflight(blocks);
                s.hashes.clear();
                s.num_scheduled = 0;
                s.num_cached_tokens = 0;
                s.use_store = false;
                self.waiting.push_front(s);
                continue;
            }
            if let Some(t) = s.lookup.take() {
                self.count_lookup(t);
            }
            self.store_loads += s.loads_by_tier.0;
            self.disk_loads += s.loads_by_tier.1;
            // The loaded blocks now serve prefix hits from the cache too.
            for k in 0..s.hashes.len() {
                self.kv.register(&s.blocks, k, s.hashes[k], k.checked_sub(1).map(|p| s.hashes[p]));
            }
            self.running.push(s);
        }
        let mut results = std::mem::take(&mut self.aborted);
        let mut finished_idx = Vec::new();
        for (sc, r) in record.iter().zip(&res.seqs) {
            anyhow::ensure!(r.id == sc.id, "step {step}: result for seq {} where {} was scheduled", r.id, sc.id);
            let Some(idx) = self.running.iter().position(|s| s.id == sc.id && s.epoch == sc.epoch) else { continue };
            let s = &mut self.running[idx];
            s.inflight_drafts -= sc.max_drafts;
            if !sc.samples {
                continue;
            }
            s.inflight_samples -= 1;
            anyhow::ensure!(!r.tokens.is_empty() && r.tokens.len() <= 1 + sc.max_drafts, "step {step}: seq {} returned {} tokens", sc.id, r.tokens.len());
            let accepted = r.tokens.len() - 1;
            self.spec_proposed += r.num_drafts as u64;
            self.spec_accepted += accepted as u64;
            // Accepted drafts were computed in place of later decode inputs.
            s.num_scheduled += accepted;
            let mut new_tokens = Vec::new();
            let mut new_logprobs = Vec::new();
            let mut finished = None;
            let mut new_top = Vec::new();
            for (i, (&tok, &lp)) in r.tokens.iter().zip(&r.logprobs).enumerate() {
                if let Some(t) = r.top_logprobs.get(i) {
                    new_top.push(t.clone());
                }
                s.tokens.push(tok);
                if s.params.temperature <= 0.0 && s.constraint.is_none() && s.tokens.len().is_multiple_of(4) {
                    self.profile.record_draft(&s.tokens);
                }
                new_tokens.push(tok);
                new_logprobs.push(lp);
                let is_eos = self.cfg.eos_token_ids.contains(&tok);
                let complete = s.constraint.as_ref().is_some_and(|c| c.accept(tok));
                if (is_eos && !s.params.ignore_eos) || s.params.stop_token_ids.contains(&tok) || complete {
                    finished = Some(FinishReason::Stop);
                } else if s.tokens.len() - s.num_prompt >= s.params.max_tokens as usize || s.tokens.len() >= self.cfg.max_model_len {
                    finished = Some(FinishReason::Length);
                }
                if finished.is_some() {
                    break;
                }
            }
            let cached = if s.reported_cached { 0 } else { s.num_cached_tokens };
            s.reported_cached = true;
            results.push(RequestOutput { id: s.id, new_tokens, logprobs: new_logprobs, top_logprobs: new_top, finished, num_prompt_tokens: s.num_prompt, num_cached_tokens: cached });
            // Every known token but the last has its KV computed.
            let computed = self.running[idx].tokens.len() - 1;
            self.register_full_blocks(idx, computed);
            if finished.is_some() {
                finished_idx.push(idx);
            }
        }
        finished_idx.sort_unstable();
        for &idx in finished_idx.iter().rev() {
            let mut s = self.running.remove(idx);
            if self.cfg.save_finished {
                self.save_sequence(&s);
            }
            if let Some(key) = s.session.take() {
                // Blocks wholly inside the prompt; a prompt extending it reaches them all.
                let prompt = (s.num_prompt / self.kv.block_size).min(s.hashes.len());
                self.remember(key, prompt, s.hashes.clone());
            }
            self.retire(&mut s);
        }
        let (ready, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.deferred_free).into_iter().partition(|&(after, _)| after <= step);
        self.deferred_free = later;
        for (_, blocks) in ready {
            self.kv.release(&blocks);
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use crate::kvcache::{GroupSpec, KvKind};
    use crate::plan::{BatchPlan, Sampled};
    use crate::rows::Rows;
    use crate::store::StoreIndex;

    fn sched(blocks: usize, budget: usize, k: usize) -> Scheduler {
        Scheduler::new(
            SchedulerConfig { max_num_seqs: 8, max_num_batched_tokens: budget, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: k, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
            KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: blocks }], true),
            StoreIndex::handle(0, 0),
        )
    }

    fn req(id: u64, n: usize, max_tokens: u32) -> Request {
        Request { id, prompt: (1..=n as u32).collect(), cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens, ignore_eos: true, ..Default::default() } }
    }

    /// An executor whose model's next token is a fixed function of the current one. It keeps
    /// the token each KV slot holds and, every step, checks that every position a sequence
    /// reads holds that sequence's token there.
    struct FakeExec {
        bs: usize,
        kinds: Vec<KvKind>,
        rows: Rows,
        /// Per group, the tokens in each block's slots.
        cache: Vec<HashMap<u32, Vec<u32>>>,
        store: HashMap<(BlockHash, u32), Vec<u32>>,
        disk: HashMap<(BlockHash, u32), Vec<u32>>,
        /// Every token of each live sequence that a finished step returned.
        hist: HashMap<RequestId, Vec<u32>>,
        /// Tokens run steps sampled that have not been returned yet.
        ahead: HashMap<RequestId, Vec<u32>>,
        fail_loads: bool,
        num_loads: usize,
        /// Steps run but not finished: plan, samples, failed loads.
        queue: VecDeque<(BatchPlan, Vec<Sampled>, Vec<RequestId>)>,
        done: VecDeque<StepResult>,
        /// The last run step and what it sampled.
        last: Option<(u64, Vec<u32>)>,
        num_fills: usize,
    }

    impl FakeExec {
        fn new(s: &Scheduler, kinds: &[KvKind]) -> Self {
            assert_eq!(kinds.len(), s.kv.num_groups());
            let bs = s.kv.block_size;
            Self {
                bs,
                kinds: kinds.to_vec(),
                rows: Rows::new(bs, kinds.len()),
                cache: vec![HashMap::new(); kinds.len()],
                store: HashMap::new(),
                disk: HashMap::new(),
                hist: HashMap::new(),
                ahead: HashMap::new(),
                fail_loads: false,
                num_loads: 0,
                queue: VecDeque::new(),
                done: VecDeque::new(),
                last: None,
                num_fills: 0,
            }
        }

        /// Runs `d` now, as a device runs steps in order, and returns its result at `wait`.
        fn submit(&mut self, d: &StepDelta) {
            if !self.rows.ready(d) {
                while let Some(x) = self.queue.pop_front() {
                    let r = self.finish(x);
                    self.done.push_back(r);
                }
            }
            let bs = self.bs;
            for h in &d.evicts {
                self.store.retain(|(k, _), _| k != h);
                self.disk.retain(|(k, _), _| k != h);
            }
            for h in &d.spills {
                let moved: Vec<_> = self.store.keys().filter(|(k, _)| k == h).copied().collect();
                assert!(!moved.is_empty() || d.saves.iter().any(|c| c.hash == *h), "spill of an entry not in memory");
                for k in moved {
                    let v = self.store.remove(&k).unwrap();
                    self.disk.insert(k, v);
                }
            }
            for c in &d.saves {
                let v = self.cache[c.group as usize][&c.block].clone();
                if d.spills.contains(&c.hash) {
                    self.disk.insert((c.hash, c.group), v);
                    continue;
                }
                let back: Vec<_> = self.disk.keys().filter(|(k, _)| *k == c.hash).copied().collect();
                for k in back {
                    let v = self.disk.remove(&k).unwrap();
                    self.store.insert(k, v);
                }
                self.store.insert((c.hash, c.group), v);
            }
            let mut failed = Vec::new();
            for l in &d.loads {
                self.num_loads += 1;
                let k = (l.copy.hash, l.copy.group);
                match self.store.get(&k).or_else(|| self.disk.get(&k)) {
                    Some(v) if !self.fail_loads => {
                        self.cache[l.copy.group as usize].insert(l.copy.block, v.clone());
                    }
                    _ => failed.push(l.seq),
                }
            }
            for id in &d.finished {
                self.hist.remove(id);
                self.ahead.remove(id);
            }
            for n in &d.new_seqs {
                self.hist.insert(n.id, n.tokens.clone());
            }
            let mut plan = self.rows.apply(d).unwrap();
            self.num_fills += plan.fills.len();
            for f in &plan.fills {
                let (step, toks) = self.last.as_ref().expect("fill with no step run");
                assert_eq!(*step, f.step, "fill from a step other than the last run");
                plan.token_ids[f.token as usize] = toks[f.row as usize];
            }
            assert!(!plan.token_ids.contains(&crate::rows::PLACEHOLDER));
            for (g, slots) in plan.slot_mapping.iter().enumerate() {
                for (r, &slot) in slots.iter().enumerate() {
                    self.cache[g].entry(slot / bs as u32).or_insert_with(|| vec![u32::MAX; bs])[slot as usize % bs] = plan.token_ids[r];
                }
            }
            for q in &plan.seqs {
                let known: Vec<u32> = self.hist[&q.seq_id].iter().chain(self.ahead.get(&q.seq_id).into_iter().flatten()).copied().collect();
                let first = (q.ctx_len - q.q_len) as usize;
                let want = |p: usize| if p < known.len() { known[p] } else { plan.token_ids[q.q_start as usize + p - first] };
                for (g, &kind) in self.kinds.iter().enumerate() {
                    let lo = match kind {
                        KvKind::Full => 0,
                        KvKind::Window(w) => (first + 1).saturating_sub(w),
                    };
                    let table = plan.block_table(g, q);
                    for p in lo..q.ctx_len as usize {
                        let got = self.cache[g].get(&table[p / bs]).map(|b| b[p % bs]);
                        assert_eq!(got, Some(want(p)), "seq {} group {g} position {p}", q.seq_id);
                    }
                }
            }
            let next = |t: u32| (t + 1) % 5 + 10;
            let mut sampled = vec![];
            for q in &plan.seqs {
                for r in 0..q.n_sample {
                    let row = (q.q_start + q.q_len - q.n_sample + r) as usize;
                    sampled.push(Sampled { token: next(plan.token_ids[row]), logprob: 0.0, top: vec![] });
                }
                if q.n_sample == 1 {
                    let t = sampled.last().unwrap().token;
                    self.ahead.entry(q.seq_id).or_default().push(t);
                }
            }
            self.last = Some((plan.step, sampled.iter().map(|x| x.token).collect()));
            failed.dedup();
            self.queue.push_back((plan, sampled, failed));
        }

        fn finish(&mut self, (plan, sampled, failed): (BatchPlan, Vec<Sampled>, Vec<RequestId>)) -> StepResult {
            let mut res = self.rows.finish(&plan, &sampled).unwrap();
            for (r, q) in res.seqs.iter().zip(&plan.seqs) {
                if let Some(h) = self.hist.get_mut(&r.id) {
                    h.extend(&r.tokens);
                    if q.n_sample == 1 {
                        self.ahead.get_mut(&r.id).unwrap().remove(0);
                    }
                }
            }
            res.failed_loads = failed;
            res
        }

        fn wait(&mut self) -> StepResult {
            if let Some(r) = self.done.pop_front() {
                return r;
            }
            let x = self.queue.pop_front().expect("wait with no step submitted");
            self.finish(x)
        }
    }

    /// Runs until no work is left, with up to `depth` steps in flight.
    fn run(s: &mut Scheduler, x: &mut FakeExec, depth: usize) -> Vec<RequestOutput> {
        let mut all = vec![];
        for _ in 0..10_000 {
            while s.num_inflight() < depth {
                let d = s.schedule();
                if d.seqs.is_empty() && d.loads.is_empty() && d.saves.is_empty() && d.evicts.is_empty() && d.spills.is_empty() {
                    break;
                }
                x.submit(&d);
            }
            if s.num_inflight() == 0 {
                break;
            }
            all.extend(s.update(&x.wait()).unwrap());
        }
        assert!(!s.has_work());
        all
    }

    fn tokens_of(outs: &[RequestOutput], id: u64) -> Vec<u32> {
        outs.iter().filter(|o| o.id == id).flat_map(|o| o.new_tokens.clone()).collect()
    }

    #[test]
    fn first_step_is_a_budget_sized_chunk() {
        let mut s = sched(64, 8, 0);
        s.add(req(1, 20, 3)).unwrap();
        let d = s.schedule();
        assert_eq!(d.seqs[0].num_tokens, 8);
        assert_eq!(d.new_seqs[0].tokens.len(), 20);
    }

    #[test]
    fn chunked_prefill_then_decode() {
        let mut s = sched(64, 8, 0);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        s.add(req(1, 20, 3)).unwrap();
        let outs = run(&mut s, &mut x, 1);
        assert_eq!(tokens_of(&outs, 1).len(), 3);
        assert_eq!(outs.last().unwrap().finished, Some(FinishReason::Length));
        assert!(s.kv.all_free());
    }

    #[test]
    fn prefix_cache_hit_on_second_request() {
        let mut s = sched(64, 64, 0);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        s.add(req(1, 17, 1)).unwrap();
        run(&mut s, &mut x, 1);
        s.add(req(2, 17, 1)).unwrap();
        let outs = run(&mut s, &mut x, 1);
        assert_eq!(outs[0].num_cached_tokens, 16);
    }

    /// A prompt sent again after another evicted most of it: one block still cached, three
    /// recomputed without a store or loaded with one, each three or fewer evictions back.
    #[test]
    fn lookups_count_where_blocks_were_and_how_far_back() {
        for store in [0, 64] {
            let mut s = Scheduler::new(
                SchedulerConfig { max_num_seqs: 8, max_num_batched_tokens: 64, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
                KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: 10 }], true),
                StoreIndex::handle(store, 0),
            );
            let mut x = FakeExec::new(&s, &[KvKind::Full]);
            s.add(req(1, 17, 1)).unwrap();
            run(&mut s, &mut x, 1);
            // Nine blocks: the six uncached free ones, then three of the first prompt's four.
            s.add(Request { id: 2, prompt: (100..133).collect(), cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
            run(&mut s, &mut x, 1);
            assert_eq!(s.kv.evicted_blocks, vec![3]);
            s.add(req(3, 17, 1)).unwrap();
            run(&mut s, &mut x, 1);
            let k = &s.kv_stats;
            let (stored, missed) = if store > 0 { (3, 12) } else { (0, 15) };
            assert_eq!((k.lookup_device, k.lookup_store, k.lookup_miss, k.lookup_disk), (1, stored, missed, 0), "store {store}");
            assert_eq!(k.recomputed_tokens, if store > 0 { 0 } else { 12 }, "store {store}");
            assert_eq!((&k.reuse_distance.counts[..2], k.reuse_distance.sum), (&[2, 1][..], 3.0), "store {store}");
        }
    }

    /// Each pass that leaves a request waiting counts what stopped it: the sequence cap, the
    /// KV cache, or the token budget.
    #[test]
    fn stalls_count_what_stopped_admission() {
        let two = |mut s: Scheduler| {
            s.add(req(1, 20, 1)).unwrap();
            s.add(req(2, 20, 1)).unwrap();
            s.schedule();
            assert_eq!(s.admitted, vec![1]);
            s.stalls
        };
        let mut capped = sched(64, 64, 0);
        capped.cfg.max_num_seqs = 1;
        let st = two(capped);
        assert_eq!((st.seqs, st.kv, st.budget, st.preempted), (1, 0, 0, 0));
        let st = two(sched(8, 64, 0));
        assert_eq!((st.seqs, st.kv, st.budget, st.preempted), (0, 1, 0, 0));
        let st = two(sched(64, 8, 0));
        assert_eq!((st.seqs, st.kv, st.budget, st.preempted), (0, 0, 1, 0));
        // Two running sequences outgrow 6 blocks: the newer is preempted while a third waits.
        let mut s = sched(6, 64, 0);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        for id in 1..=2 {
            s.add(req(id, 8, 12)).unwrap();
        }
        let d = s.schedule();
        x.submit(&d);
        s.update(&x.wait()).unwrap();
        s.add(req(3, 8, 1)).unwrap();
        let before = s.stalls.preempted;
        while s.num_preemptions == 0 {
            let d = s.schedule();
            x.submit(&d);
            s.update(&x.wait()).unwrap();
        }
        assert!(s.stalls.preempted > before);
    }

    /// Pipelining and speculation change how work is batched, never the tokens.
    #[test]
    fn pipelined_and_speculative_match_plain() {
        let mut want = None;
        for depth in [1, 2, 3] {
            for k in [0, 4] {
                let mut s = sched(64, 64, k);
                let mut x = FakeExec::new(&s, &[KvKind::Full]);
                for id in 1..=3 {
                    s.add(req(id, 5 + id as usize * 3, 30)).unwrap();
                }
                let outs = run(&mut s, &mut x, depth);
                let got: Vec<Vec<u32>> = (1..=3).map(|id| tokens_of(&outs, id)).collect();
                assert!(got.iter().all(|t| t.len() == 30), "depth {depth} k {k}");
                if k > 0 {
                    assert!(s.spec_accepted > 30, "depth {depth}: accepted {}", s.spec_accepted);
                } else {
                    assert_eq!(x.num_fills > 0, depth > 1, "depth {depth}: {} fills", x.num_fills);
                }
                assert!(s.kv.all_free(), "depth {depth} k {k}");
                assert_eq!(*want.get_or_insert(got.clone()), got, "depth {depth} k {k}");
            }
        }
    }

    #[test]
    fn preemption_recovers() {
        for depth in [1, 2] {
            // 6 blocks of 4 tokens; two requests that each grow to 19 tokens cannot both fit.
            let mut s = sched(6, 64, 0);
            let mut x = FakeExec::new(&s, &[KvKind::Full]);
            s.add(req(1, 9, 10)).unwrap();
            s.add(req(2, 9, 10)).unwrap();
            let outs = run(&mut s, &mut x, depth);
            for id in [1, 2] {
                assert_eq!(tokens_of(&outs, id).len(), 10, "depth {depth}");
            }
            assert!(s.num_preemptions > 0);
            assert!(s.kv.all_free());
        }
    }

    #[test]
    fn stop_token_mid_pipeline() {
        // The fake model goes 1 → 12 → 13 → 14; stop at 14 while a later step is in flight.
        let mut s = sched(64, 64, 0);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        let mut r = req(1, 1, 50);
        r.params.stop_token_ids = vec![14];
        s.add(r).unwrap();
        let outs = run(&mut s, &mut x, 2);
        assert_eq!(tokens_of(&outs, 1), vec![12, 13, 14]);
        assert_eq!(outs.last().unwrap().finished, Some(FinishReason::Stop));
        assert!(s.kv.all_free());
    }

    /// A grammar's sequence takes no drafts and never runs ahead of its last sample: each
    /// sample gets a mask computed after the previous token was accepted, and the grammar ends it.
    #[test]
    fn constrained_sequence_samples_one_token_at_a_time() {
        use std::sync::{Arc, Mutex};
        struct Fake(Arc<Mutex<(usize, Vec<u32>)>>);
        impl crate::Grammar for Fake {
            fn allowed(&mut self) -> Vec<u32> {
                let mut g = self.0.lock().unwrap();
                assert_eq!(g.0, g.1.len(), "a mask was asked for before the last token was accepted");
                g.0 += 1;
                vec![u32::MAX; 1]
            }
            fn accept(&mut self, token: u32) -> bool {
                let mut g = self.0.lock().unwrap();
                g.1.push(token);
                g.1.len() == 3
            }
        }
        let seen = Arc::new(Mutex::new((0, vec![])));
        let mut s = sched(64, 64, 4);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        let mut r = req(1, 1, 50);
        r.constraint = Some(crate::Constraint::new(Fake(seen.clone())));
        s.add(r).unwrap();
        let outs = run(&mut s, &mut x, 2);
        assert_eq!(tokens_of(&outs, 1), vec![12, 13, 14]);
        assert_eq!(seen.lock().unwrap().1, vec![12, 13, 14]);
        assert_eq!(outs.last().unwrap().finished, Some(FinishReason::Stop));
        assert_eq!(s.spec_proposed, 0);
        assert!(s.kv.all_free());
    }

    /// A window group sized for its window alone serves long sequences, because blocks behind
    /// the window are given back as decoding moves on, and prefix hits still resume.
    #[test]
    fn window_group_runs_long_sequences_in_little_memory() {
        let groups = |window_blocks| [GroupSpec { kind: KvKind::Full, num_blocks: 128 }, GroupSpec { kind: KvKind::Window(8), num_blocks: window_blocks }];
        let mut want = None;
        for (depth, window_blocks) in [(1, 128), (1, 24), (2, 24)] {
            let mut s = Scheduler::new(
                SchedulerConfig { max_num_seqs: 3, max_num_batched_tokens: 16, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 2, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
                KvCache::new(4, &groups(window_blocks), true),
                StoreIndex::handle(0, 0),
            );
            let mut x = FakeExec::new(&s, &[KvKind::Full, KvKind::Window(8)]);
            for id in 1..=3 {
                s.add(req(id, 60, 40)).unwrap();
            }
            let outs = run(&mut s, &mut x, depth);
            assert_eq!(s.num_preemptions, 0, "window blocks {window_blocks} depth {depth}");
            assert!(s.kv.all_free());
            let got: Vec<Vec<u32>> = (1..=3).map(|id| tokens_of(&outs, id)).collect();
            assert_eq!(*want.get_or_insert(got.clone()), got);
            // The same prompt again resumes from the cache in both groups.
            s.add(req(9, 60, 1)).unwrap();
            let outs = run(&mut s, &mut x, depth);
            assert_eq!(outs[0].num_cached_tokens, 56);
        }
    }

    /// An agent's next turn re-sends its whole context. After other work has pushed that
    /// context out of the cache, the store brings it back: the turn loads it and computes only
    /// the new tokens. A failed load falls back to computing everything. A store too small for
    /// the context keeps it through its disk tier.
    #[test]
    fn next_turn_resumes_from_the_store() {
        for (depth, fail, host, disk) in [(1, false, 64, 0), (2, false, 64, 0), (1, true, 64, 0), (2, true, 64, 0), (1, false, 16, 64), (2, false, 16, 64), (2, true, 16, 64)] {
            let kinds = [KvKind::Full, KvKind::Window(8)];
            let groups: Vec<GroupSpec> = kinds.iter().map(|&kind| GroupSpec { kind, num_blocks: 40 }).collect();
            let mut s = Scheduler::new(
                SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 32, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 2, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
                KvCache::new(4, &groups, true),
                StoreIndex::handle(host, disk),
            );
            let mut x = FakeExec::new(&s, &kinds);
            x.fail_loads = fail;
            s.add(req(1, 40, 8)).unwrap();
            let turn1 = tokens_of(&run(&mut s, &mut x, depth), 1);
            // Unrelated requests take over the cache.
            for id in 2..6 {
                s.add(Request { id, prompt: (100..140).map(|t| t + id as u32 * 50).collect(), cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens: 8, ignore_eos: true, ..Default::default() } }).unwrap();
            }
            run(&mut s, &mut x, depth);
            let mut prompt: Vec<u32> = (1..=40).collect();
            prompt.extend(&turn1);
            prompt.extend(200..210);
            s.add(Request { id: 9, prompt, cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens: 4, ignore_eos: true, ..Default::default() } }).unwrap();
            let before = s.kv_stats.clone();
            let outs = run(&mut s, &mut x, depth);
            assert_eq!(tokens_of(&outs, 9).len(), 4);
            // Its 14 prompt blocks are counted once, a failed load's admission not at all; after
            // one, turn 1's 11 blocks are computed again.
            let k = &s.kv_stats;
            let looked = k.lookup_device + k.lookup_store + k.lookup_disk + k.lookup_miss - (before.lookup_device + before.lookup_store + before.lookup_disk + before.lookup_miss);
            assert_eq!(looked, 14, "depth {depth} fail {fail} host {host}");
            assert_eq!(k.recomputed_tokens - before.recomputed_tokens, if fail { 44 } else { 0 }, "depth {depth} fail {fail} host {host}");
            // Turn 1 left 47 tokens with computed KV: 11 full blocks.
            let cached = outs.iter().map(|o| o.num_cached_tokens).sum::<usize>();
            assert_eq!(cached, if fail { 0 } else { 44 }, "depth {depth} fail {fail} host {host}");
            // 11 full-attention blocks, and the 2 window blocks under the window at token 44.
            assert_eq!(x.num_loads, 13, "depth {depth} fail {fail} host {host}");
            assert_eq!(s.disk_loads > 0, disk > 0 && !fail, "depth {depth} fail {fail} host {host}");
            assert_eq!(s.store.lock().unwrap().disk_len(), x.disk.keys().map(|k| k.0).collect::<std::collections::HashSet<_>>().len());
            assert!(s.kv.all_free());
        }
    }

    /// When a request finishes, its saves wait for the next step; `schedule_store` sends them
    /// at once, so the store holds every entry the index lists before a peer reads it.
    #[test]
    fn saves_of_a_finished_request_go_out_with_schedule_store() {
        let kinds = [KvKind::Full];
        let groups = vec![GroupSpec { kind: KvKind::Full, num_blocks: 40 }];
        let mut s = Scheduler::new(
            SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 64, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: true },
            KvCache::new(4, &groups, true),
            StoreIndex::handle(64, 0),
        );
        let mut x = FakeExec::new(&s, &kinds);
        let prompt: Vec<u32> = (1..=40).collect();
        s.add(Request { id: 1, prompt: prompt.clone(), cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
        let d = s.schedule();
        x.submit(&d);
        let outs = s.update(&x.wait()).unwrap();
        assert!(outs.iter().any(|o| o.id == 1 && o.finished.is_some()));
        let hashes = s.prompt_hashes(&prompt, None);
        assert!(hashes.iter().all(|h| s.store.lock().unwrap().has_hash(h)), "indexed at finish");
        assert!(hashes.iter().all(|h| !x.store.contains_key(&(*h, 0))), "not yet written");
        let d = s.schedule_store().expect("saves held");
        assert!(d.seqs.is_empty() && d.new_seqs.is_empty() && d.loads.is_empty());
        x.submit(&d);
        s.update(&x.wait()).unwrap();
        assert!(hashes.iter().all(|h| x.store.contains_key(&(*h, 0))), "written");
        assert!(s.schedule_store().is_none() && !s.has_work());
    }

    /// A draining engine saves what its cache holds, then each request that finishes after.
    #[test]
    fn save_cached_stores_the_cache_and_later_finishes() {
        let kinds = [KvKind::Full, KvKind::Window(8)];
        let groups: Vec<GroupSpec> = kinds.iter().map(|&kind| GroupSpec { kind, num_blocks: 40 }).collect();
        let mut s = Scheduler::new(
            SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 64, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
            KvCache::new(4, &groups, true),
            StoreIndex::handle(64, 0),
        );
        let mut x = FakeExec::new(&s, &kinds);
        let req = |id, prompt: &[u32]| Request { id, prompt: prompt.to_vec(), cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } };
        let first: Vec<u32> = (1..=40).collect();
        s.add(req(1, &first)).unwrap();
        run(&mut s, &mut x, 1);
        let hashes = s.prompt_hashes(&first, None);
        assert!(hashes.iter().all(|h| !s.store.lock().unwrap().has_hash(h)), "nothing saved before the drain");
        s.save_cached();
        let d = s.schedule_store().expect("saves held");
        x.submit(&d);
        s.update(&x.wait()).unwrap();
        assert!(hashes.iter().all(|h| x.store.contains_key(&(*h, 0))), "the cache's blocks written");
        assert!(x.store.keys().any(|(_, g)| *g == 1), "window blocks too");
        let second: Vec<u32> = (100..=140).collect();
        s.add(req(2, &second)).unwrap();
        run(&mut s, &mut x, 1);
        assert!(s.prompt_hashes(&second, None).iter().all(|h| x.store.contains_key(&(*h, 0))), "a later finish saved");
    }

    /// A drain whose cache (10 blocks) is larger than the store's memory (2) spills the rest to disk.
    #[test]
    fn save_cached_larger_than_memory_goes_to_disk() {
        let groups = vec![GroupSpec { kind: KvKind::Full, num_blocks: 40 }];
        let mut s = Scheduler::new(
            SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 64, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
            KvCache::new(4, &groups, true),
            StoreIndex::handle(2, 64),
        );
        s.kv.publish_events = true;
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        let prompt: Vec<u32> = (1..=40).collect();
        s.add(Request { id: 1, prompt: prompt.clone(), cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
        run(&mut s, &mut x, 1);
        s.take_events();
        s.save_cached();
        let d = s.schedule_store().expect("saves held");
        x.submit(&d);
        s.update(&x.wait()).unwrap();
        let hashes = s.prompt_hashes(&prompt, None);
        assert_eq!(s.held_prefix_len(&hashes), 9);
        assert!(hashes.iter().all(|h| x.store.contains_key(&(*h, 0)) != x.disk.contains_key(&(*h, 0))), "each block in one tier");
        assert_eq!((x.store.len(), x.disk.len(), s.store.lock().unwrap().disk_len()), (2, 8, 8));
        let on_disk = s.take_events().iter().filter(|e| matches!(e, KvEvent::BlockStored { medium: Medium::Disk, .. })).count();
        assert_eq!(on_disk, 8);
    }

    /// A finished sequence larger than the store's memory (10 blocks, 2 in memory): the rest go
    /// from the cache straight to disk, so the store keeps all of it.
    #[test]
    fn saves_larger_than_memory_go_to_disk() {
        let groups = vec![GroupSpec { kind: KvKind::Full, num_blocks: 40 }];
        let mut s = Scheduler::new(
            SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 64, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: true },
            KvCache::new(4, &groups, true),
            StoreIndex::handle(2, 64),
        );
        s.kv.publish_events = true;
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        let prompt: Vec<u32> = (1..=40).collect();
        s.add(Request { id: 1, prompt: prompt.clone(), cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
        run(&mut s, &mut x, 1);
        assert!(s.schedule_store().is_none(), "saves sent");
        let hashes = s.prompt_hashes(&prompt, None);
        assert_eq!(s.held_prefix_len(&hashes), 9);
        assert!(hashes.iter().all(|h| x.store.contains_key(&(*h, 0)) != x.disk.contains_key(&(*h, 0))), "each block in one tier");
        assert_eq!((x.store.len(), x.disk.len(), s.store.lock().unwrap().disk_len()), (2, 8, 8));
        let on_disk = s.take_events().iter().filter(|e| matches!(e, KvEvent::BlockStored { medium: Medium::Disk, .. })).count();
        assert_eq!(on_disk, 8);
    }

    /// A prefill engine keeps a finished prompt's blocks in its store; a decode engine that
    /// imports them serves the prompt from the import, with the same tokens as computing it.
    #[test]
    fn decode_engine_resumes_from_imported_blocks() {
        let kinds = [KvKind::Full, KvKind::Window(8)];
        let groups: Vec<GroupSpec> = kinds.iter().map(|&kind| GroupSpec { kind, num_blocks: 40 }).collect();
        let engine = |save_finished: bool| {
            let s = Scheduler::new(
                SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 32, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished },
                KvCache::new(4, &groups, true),
                StoreIndex::handle(64, 0),
            );
            let x = FakeExec::new(&s, &kinds);
            (s, x)
        };
        let prompt: Vec<u32> = (1..=40).collect();
        let (mut p, mut px) = engine(true);
        p.add(Request { id: 1, prompt: prompt.clone(), cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
        run(&mut p, &mut px, 1);
        let (mut d, mut dx) = engine(false);
        let hashes = d.prompt_hashes(&prompt, None);
        assert_eq!((hashes.len(), d.held_prefix_len(&hashes)), (9, 0));
        let mut parent = None;
        for h in &hashes {
            let mask = p.store.lock().unwrap().groups(h);
            assert!(mask & 1 != 0, "full-attention block saved");
            for g in 0..2u32 {
                if mask & (1 << g) != 0 {
                    dx.store.insert((*h, g), px.store[&(*h, g)].clone());
                }
            }
            d.import(*h, mask, parent);
            parent = Some(*h);
        }
        assert_eq!(d.held_prefix_len(&hashes), 9);
        let decode = |s: &mut Scheduler, x: &mut FakeExec| {
            s.add(Request { id: 2, prompt: prompt.clone(), cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens: 8, ignore_eos: true, ..Default::default() } }).unwrap();
            let outs = run(s, x, 1);
            (tokens_of(&outs, 2), outs.iter().map(|o| o.num_cached_tokens).sum::<usize>())
        };
        let (got, cached) = decode(&mut d, &mut dx);
        let (want, _) = { let (mut c, mut cx) = engine(false); decode(&mut c, &mut cx) };
        assert_eq!(got, want);
        assert_eq!(cached, 36);
    }

    /// Two sequences that cannot fit together: the newer one is preempted again and again while
    /// the older one decodes, and must still keep the prefill it computed so both finish.
    #[test]
    fn preempted_prefill_keeps_its_progress() {
        for depth in [1, 2] {
            let mut s = Scheduler::new(
                SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 16, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
                KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: 40 }], true),
                StoreIndex::handle(0, 0),
            );
            let mut x = FakeExec::new(&s, &[KvKind::Full]);
            s.add(req(1, 60, 60)).unwrap();
            s.add(Request { id: 2, prompt: (500..600).collect(), cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens: 10, ignore_eos: true, ..Default::default() } }).unwrap();
            let outs = run(&mut s, &mut x, depth);
            assert_eq!((tokens_of(&outs, 1).len(), tokens_of(&outs, 2).len()), (60, 10), "depth {depth}");
            assert!(s.kv.all_free());
        }
    }

    /// Long prompts arriving together are admitted only as their whole footprint fits, so
    /// nothing computed is thrown away; with no reserve they overcommit and preempt.
    #[test]
    fn footprint_admission_avoids_preemption() {
        for (reserve, preempts) in [(0, true), (24, false)] {
            let mut s = Scheduler::new(
                SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 16, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: reserve, save_finished: false },
                KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: 34 }], true),
                StoreIndex::handle(0, 0),
            );
            let mut x = FakeExec::new(&s, &[KvKind::Full]);
            for id in 1..=3 {
                s.add(Request { id, prompt: (id as u32 * 100..id as u32 * 100 + 60).collect(), cache_salt: None, session: None, constraint: None, params: SamplingParams { max_tokens: 20, ignore_eos: true, ..Default::default() } }).unwrap();
            }
            let outs = run(&mut s, &mut x, 1);
            assert!((1..=3).all(|id| tokens_of(&outs, id).len() == 20));
            assert_eq!(s.num_preemptions > 0, preempts, "reserve {reserve}: {} preemptions", s.num_preemptions);
        }
    }

    /// A session's next prompt that drops its last turn's output leaves those blocks dead: they
    /// are evicted before an older request's live blocks, and not saved to the store. The
    /// blocks the prompt shares stay; without a session the oldest blocks go, as before.
    #[test]
    fn dead_session_blocks_are_evicted_first_and_not_saved() {
        for session in [Some("a".to_string()), None] {
            let mut s = Scheduler::new(
                SchedulerConfig { max_num_seqs: 8, max_num_batched_tokens: 64, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
                KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: 16 }], true),
                StoreIndex::handle(64, 0),
            );
            let mut x = FakeExec::new(&s, &[KvKind::Full]);
            let req = |id, prompt: Vec<u32>, max_tokens, session: Option<String>| Request { id, prompt, cache_salt: None, session, constraint: None, params: SamplingParams { max_tokens, ignore_eos: true, ..Default::default() } };
            // An older request's 3 blocks, then the session's turn: 3 prompt and 2 output blocks.
            s.add(req(1, (200..213).collect(), 1, None)).unwrap();
            run(&mut s, &mut x, 1);
            let turn: Vec<u32> = (1..=12).collect();
            s.add(req(2, turn.clone(), 9, session.clone())).unwrap();
            let outs = run(&mut s, &mut x, 1);
            let first = s.prompt_hashes(&[turn.clone(), tokens_of(&outs, 2)].concat(), None);
            let older = s.prompt_hashes(&(200..214).collect::<Vec<_>>(), None);
            assert_eq!((first.len(), s.kv.cached_prefix_len(&older)), (5, 3));
            // The next turn keeps the prompt and drops the output.
            s.add(req(3, [turn, (50..58).collect()].concat(), 1, session.clone())).unwrap();
            // Take every uncached free block and two more.
            let uncached = s.kv.num_free()[0] - s.kv.num_cached()[0];
            s.kv.allocate(uncached + 2).unwrap();
            s.save_evicted();
            let (kept, older_kept, saved) = (s.kv.cached_prefix_len(&first), s.kv.cached_prefix_len(&older), s.saves.len());
            if session.is_some() {
                assert_eq!((kept, older_kept, saved), (3, 3, 0));
            } else {
                // Released least recently: the older request's last two blocks go and are saved.
                assert_eq!((kept, older_kept, saved), (5, 1, 2));
            }
        }
    }

    /// A sub-agent request of the same session, sharing only the system prompt, leaves the
    /// parent's blocks alone; the parent's next turn still demotes the parent's dropped output.
    #[test]
    fn sub_agent_requests_do_not_demote_the_parent() {
        let mut s = sched(32, 64, 0);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        let req = |id, prompt: Vec<u32>, max_tokens| Request { id, prompt, cache_salt: None, session: Some("a".into()), constraint: None, params: SamplingParams { max_tokens, ignore_eos: true, ..Default::default() } };
        // Parent: 2 system blocks, 1 task block, 2 output blocks.
        let parent: Vec<u32> = (1..=12).collect();
        s.add(req(1, parent.clone(), 9)).unwrap();
        let outs = run(&mut s, &mut x, 1);
        let first = s.prompt_hashes(&[parent.clone(), tokens_of(&outs, 1)].concat(), None);
        // Sub-agent: the system blocks and its own task.
        let sub = [(1..=8).collect::<Vec<u32>>(), (300..309).collect()].concat();
        s.add(req(2, sub.clone(), 1)).unwrap();
        run(&mut s, &mut x, 1);
        let sub_hashes = s.prompt_hashes(&sub, None);
        // The parent's next turn drops its output.
        s.add(req(3, [parent, (50..58).collect()].concat(), 1)).unwrap();
        let uncached = s.kv.num_free()[0] - s.kv.num_cached()[0];
        s.kv.allocate(uncached + 2).unwrap();
        assert_eq!((s.kv.cached_prefix_len(&first), s.kv.cached_prefix_len(&sub_hashes)), (3, sub_hashes.len()));
    }
}
