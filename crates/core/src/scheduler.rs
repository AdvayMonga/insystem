//! Continuous-batching scheduler with one token budget for prefill and decode.
//!
//! Each step every running sequence wants its next input computed: the rest of its known tokens
//! (a prefill, chunked to the budget), else one decode step on the token its last in-flight step
//! will sample. Running sequences are served first, in admission order, then waiting sequences
//! are admitted while the budget and the sequence cap allow. When the cache cannot grow a running
//! sequence, one is preempted: the executor drops it and it is recomputed later from its tokens.
//!
//! The policy (see `setup`) is asked how much each step holds and admits, where an arriving
//! request stands among the waiting, which running sequence is preempted (the most recently
//! admitted, unless it says), and what becomes of a finished sequence's cached blocks.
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

use std::collections::{HashSet, VecDeque};

use insystem_kvkey::BlockHash;

use crate::kv::Fate;
use crate::kvcache::{KvCache, Tables, NULL_BLOCK};
use crate::setup::{BlockFacts, PartFacts, Plan, PlanRow, Policy, RequestFacts, RowFacts, StepFacts, Values, MAX_CACHE_BLOCKS, MAX_LEFT_OUT, MAX_PARTS, MAX_PLAN_PREEMPTIONS, MAX_PLAN_WAITING, MAX_WAITED_STEPS, MIN_PROMPT_SHARE};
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
    /// Draft tokens per greedy decode row in the setup the scheduler starts with.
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
    /// The last step scheduled to sample it.
    sampled_in: Option<u64>,
    /// The pass that last admitted it or gave it work.
    ran: u64,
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
    /// Its place in arrival order, and the step count and time when it arrived.
    arrival: u64,
    arrived_step: u64,
    arrived_s: f64,
    /// Prompt tokens the cache or the store held when it arrived.
    arrival_cached: usize,
    /// Where the policy placed it among the waiting; `FRONT` once it must run next.
    rank: i64,
    /// Requests that arrived after it and were admitted before it.
    passed: usize,
    preemptions: usize,
}

/// The rank of a waiting sequence no other is admitted ahead of.
const FRONT: i64 = i64::MIN;

/// A share of recent events: each new event counts in full, older ones a little less each time.
#[derive(Clone, Copy, Default)]
struct Recent {
    part: f64,
    whole: f64,
}

impl Recent {
    fn add(&mut self, part: usize, whole: usize) {
        self.part = self.part * 0.95 + part as f64;
        self.whole = self.whole * 0.95 + whole as f64;
    }
    fn permille(&self) -> usize {
        if self.whole > 0.0 { (self.part * 1000.0 / self.whole) as usize } else { 0 }
    }
}

/// What stopped admission with requests still waiting, counted per scheduling pass.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Stalls {
    /// Their uncached prompt and reserve did not fit the KV cache.
    pub kv: u64,
    /// The step's tokens, or its prompt tokens, were spent.
    pub budget: u64,
    /// `max_num_seqs` were running.
    pub seqs: u64,
    /// A running sequence was preempted this pass, or had to wait for room.
    pub preempted: u64,
    /// The setup admitted no more this pass.
    pub setup: u64,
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

/// What one scheduling pass has gathered.
#[derive(Default)]
struct Pass {
    steps: Vec<SeqStep>,
    new_seqs: Vec<NewSeq>,
    record: Vec<Scheduled>,
    loading: Vec<(RequestId, u32)>,
    preempted: bool,
    no_room: bool,
    greedy_decodes: usize,
    /// Tokens the step may still hold, and prompt tokens among them.
    budget: usize,
    prefill: usize,
    decoding: usize,
    continuing: bool,
    /// Blocks promised to the running and the admitted.
    promised: usize,
    /// Requests admitted with prompt tokens in this step, and those tokens.
    admitted: usize,
    admitted_tokens: usize,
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
    /// Blocks to release once the result of the given step has returned, and what becomes of
    /// each.
    deferred_free: Vec<(u64, Tables, Vec<Fate>)>,
    /// Sequences the executor must drop, sent with the next step.
    to_drop: Vec<RequestId>,
    /// What the scheduler asks at each of its decision points.
    policy: Policy,
    /// The facts of the last step planned.
    last_facts: StepFacts,
    /// Output tokens an admitted request is promised cache room for.
    reserve: usize,
    /// Seconds since the engine started, set by its owner before requests are added and steps
    /// planned.
    pub now_s: f64,
    arrivals: u64,
    /// Requests arrived and finished since the last step was planned, and the time it was.
    arrived: usize,
    finished: usize,
    planned_s: f64,
    arrivals_per_min: f64,
    last_step_s: f64,
    tokens_per_s: f64,
    cache_hits: Recent,
    draft_hits: Recent,
    /// Steps scheduled since one admitted a request, and since the first waiting request came
    /// to the front.
    since_admit: usize,
    front_waited: (RequestId, usize),
    next_step: u64,
    /// Scheduling passes made.
    passes: u64,
    /// Cached blocks reused when the policy last ranked the free ones.
    ranked_at: u64,
    pub num_preemptions: u64,
    pub aborted: Vec<RequestOutput>,
    pub spec_proposed: u64,
    pub spec_accepted: u64,
    /// Recent rows scheduled with drafts and the drafts they fed, halved as they grow.
    drafted: (u64, u64),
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
}

impl Scheduler {
    /// `store` is the block store's index, this engine's own or shared with others.
    pub fn new(cfg: SchedulerConfig, kv: KvCache, store: StoreHandle) -> Self {
        let (cfg_drafts, cfg_reserve) = (cfg.num_speculative_tokens, cfg.decode_reserve_tokens);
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
            policy: Policy::values(Values { drafts: cfg_drafts, ..Default::default() }),
            last_facts: StepFacts::default(),
            reserve: cfg_reserve,
            now_s: 0.0,
            arrivals: 0,
            arrived: 0,
            finished: 0,
            planned_s: 0.0,
            arrivals_per_min: 0.0,
            last_step_s: 0.0,
            tokens_per_s: 0.0,
            cache_hits: Recent::default(),
            draft_hits: Recent::default(),
            since_admit: 0,
            front_waited: (0, 0),
            next_step: 0,
            passes: 0,
            ranked_at: 0,
            num_preemptions: 0,
            aborted: Vec::new(),
            spec_proposed: 0,
            spec_accepted: 0,
            drafted: (0, 0),
            store_loads: 0,
            disk_loads: 0,
            kv_stats: KvStats::default(),
            admitted: Vec::new(),
            stalls: Stalls::default(),
            ghost: Ghost::new(2 * held),
            profile: crate::profile::WorkloadProfile::new(),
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
        let prefix_hashes = insystem_kvkey::block_hashes(hash_start, &req.prompt[..req.prompt.len() - 1], self.kv.block_size);
        let arrival_cached = self.held_prefix_len(&prefix_hashes) * self.kv.block_size;
        self.arrivals += 1;
        self.arrived += 1;
        let mut s = Seq {
            arrival: self.arrivals,
            arrived_step: self.next_step,
            arrived_s: self.now_s,
            arrival_cached,
            rank: 0,
            passed: 0,
            preemptions: 0,
            id: req.id,
            epoch: 0,
            num_prompt: req.prompt.len(),
            tokens: req.prompt,
            num_scheduled: 0,
            inflight_samples: 0,
            sampled_in: None,
            ran: 0,
            inflight_drafts: 0,
            blocks: self.kv.empty_tables(),
            hash_start,
            hashes: Vec::new(),
            prefix_hashes,
            params: req.params,
            constraint: req.constraint,
            sampling,
            known_to_executor: false,
            num_cached_tokens: 0,
            reported_cached: false,
            use_store: true,
            loads_by_tier: (0, 0),
            lookup: None,
        };
        if self.policy.ranks() {
            s.rank = self.policy.rank(&self.last_facts, &self.request_facts(&s));
        }
        self.enqueue(s);
        Ok(())
    }

    /// Puts a sequence among the waiting: after those of lower rank, and of its own rank that
    /// arrived before it.
    fn enqueue(&mut self, s: Seq) {
        let at = self.waiting.partition_point(|w| (w.rank, w.arrival) <= (s.rank, s.arrival));
        self.waiting.insert(at, s);
    }

    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    pub fn policy_mut(&mut self) -> &mut Policy {
        &mut self.policy
    }

    /// Replaces the policy and orders the waiting requests by it.
    pub fn set_policy(&mut self, policy: Policy) {
        self.policy = policy;
        let waiting: Vec<Seq> = self.waiting.drain(..).collect();
        for mut s in waiting {
            if s.rank != FRONT {
                s.rank = self.policy.rank(&self.last_facts, &self.request_facts(&s));
            }
            self.enqueue(s);
        }
        self.blocked = None;
    }

    fn request_facts(&self, s: &Seq) -> RequestFacts {
        RequestFacts {
            prompt_tokens: s.num_prompt,
            cached_tokens: if s.blocks[0].is_empty() && s.num_scheduled == 0 { s.arrival_cached } else { s.num_cached_tokens },
            max_tokens: s.params.max_tokens as usize,
            output_tokens: s.tokens.len() - s.num_prompt,
            kv_tokens: s.blocks[0].len() * self.kv.block_size,
            age_steps: (self.next_step - s.arrived_step) as usize,
            age_ms: ((self.now_s - s.arrived_s).max(0.0) * 1e3) as usize,
            preemptions: s.preemptions,
            greedy: (s.params.temperature <= 0.0 && s.constraint.is_none()) as usize,
            constrained: s.constraint.is_some() as usize,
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
        for (c, _, _) in &evicted {
            self.ghost.evicted(c.hash, c.group == primary);
        }
        self.save(evicted.into_iter().filter(|e| !e.2).map(|(c, parent, _)| (c, parent)).collect());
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

    /// Saves the full blocks of a finished sequence's `entries` to the store.
    fn save_sequence(&mut self, s: &Seq, entries: std::ops::Range<usize>) {
        let copies = (entries.start..entries.end.min(s.hashes.len()))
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
        self.retire_to(s, Vec::new());
    }

    /// As `retire`, with the cached blocks of entry `k` freed to `fates[k]`.
    fn retire_to(&mut self, s: &mut Seq, fates: Vec<Fate>) {
        let blocks = std::mem::replace(&mut s.blocks, self.kv.empty_tables());
        self.release_after_inflight(blocks, fates);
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
    fn release_after_inflight(&mut self, blocks: Tables, fates: Vec<Fate>) {
        match self.inflight.back() {
            Some(sub) => self.deferred_free.push((sub.step, blocks, fates)),
            None => self.kv.release_to(&blocks, &fates),
        }
    }

    /// Asks the policy what becomes of each part of what finished sequence `s` leaves in the
    /// cache: what each entry is freed to, and the entries to save. A part is a run of
    /// entries alike in hits, holders and whether the store holds them; past `MAX_PARTS` the
    /// rest is one part.
    fn kept(&mut self, s: &Seq) -> (Vec<Fate>, Vec<std::ops::Range<usize>>) {
        if !self.policy.keeps() {
            return (Vec::new(), Vec::new());
        }
        let entries = self.kv.cached_entries(&s.blocks);
        let stored: Vec<bool> = {
            let store = self.store.lock().expect("store index lock");
            entries.iter().map(|e| e.is_some_and(|c| store.has_hash(&c.hash))).collect()
        };
        let (f, r) = (self.last_facts, self.request_facts(s));
        let (now_ms, block) = ((self.now_s * 1e3) as u64, self.kv.block_size);
        let mut fates = vec![Fate::default(); entries.len()];
        let mut saves = Vec::new();
        let (mut k, mut parts) = (0, 0);
        while k < entries.len() {
            let Some(c) = entries[k] else {
                k += 1;
                continue;
            };
            parts += 1;
            let alike = |j: usize| entries[j].is_some_and(|d| parts >= MAX_PARTS || (d.hits == c.hits && d.holders == c.holders && stored[j] == stored[k]));
            let end = (k + 1..entries.len()).find(|&j| !alike(j)).unwrap_or(entries.len());
            let part = PartFacts {
                start_tokens: k * block,
                tokens: (end - k) * block,
                hits: c.hits as usize,
                holders: c.holders.saturating_sub(1) as usize,
                age_ms: now_ms.saturating_sub(c.born_ms) as usize,
                in_store: stored[k] as usize,
            };
            let keep = self.policy.keep(&f, &r, &part);
            fates[k..end].fill(Fate { rank: keep.rank, discard: keep.discard });
            if keep.save {
                saves.push(k..end);
            }
            k = end;
        }
        (fates, saves)
    }

    /// The running sequence to preempt so that sequence `needy` can grow: among those not in
    /// `scheduled`, the one the policy scores highest, or with no score the last admitted; the
    /// needy one itself when no other is left. The running sequence that arrived first is never
    /// the one: when it is the needy one and no other is left, none is preempted.
    fn victim(&mut self, needy: usize, scheduled: &[Scheduled]) -> Option<usize> {
        let first = (0..self.running.len()).min_by_key(|&i| self.running[i].arrival);
        let mut best: Option<(i64, usize)> = None;
        for i in 0..self.running.len() {
            if i == needy || Some(i) == first || scheduled.iter().any(|sc| sc.id == self.running[i].id) {
                continue;
            }
            let r = self.request_facts(&self.running[i]);
            let score = self.policy.victim(&self.last_facts, &r).unwrap_or(0);
            if best.is_none_or(|(b, _)| score >= b) {
                best = Some((score, i));
            }
        }
        best.map(|(_, i)| i).or((Some(needy) != first).then_some(needy))
    }

    /// Sends running sequence `i` back to wait, ahead of every other.
    fn preempt(&mut self, i: usize) {
        // Work already scheduled will be computed before any later step reads it: keep it.
        let upto = self.running[i].num_scheduled;
        self.register_full_blocks(i, upto);
        let mut s = self.running.remove(i);
        self.retire(&mut s);
        self.num_preemptions += 1;
        s.preemptions += 1;
        s.rank = FRONT;
        self.enqueue(s);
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

    /// What the policy is told about the step being planned.
    fn facts(&mut self) -> StepFacts {
        let front = self.waiting.front().map_or(0, |s| s.id);
        self.front_waited = if self.waiting.is_empty() || self.front_waited.0 != front { (front, 0) } else { (front, self.front_waited.1 + 1) };
        let mut f = StepFacts::default();
        for s in &self.running {
            match s.tokens.len().saturating_sub(s.num_scheduled) {
                0 | 1 => f.decode_rows += 1,
                left => {
                    f.prompts_under_way += 1;
                    f.prompt_tokens_left += left;
                }
            }
            f.running_tokens += s.tokens.len();
            f.output_tokens_left += (s.params.max_tokens as usize).saturating_sub(s.tokens.len() - s.num_prompt).min(self.cfg.max_model_len - s.tokens.len().min(self.cfg.max_model_len));
        }
        f.waiting = self.waiting.len();
        f.waiting_shortest = self.waiting.iter().map(|s| s.tokens.len()).min().unwrap_or(0);
        for s in &self.waiting {
            f.waiting_tokens += s.tokens.len();
            f.waiting_cached_tokens += s.arrival_cached;
            f.waiting_longest = f.waiting_longest.max(s.tokens.len());
            f.oldest_wait_ms = f.oldest_wait_ms.max(((self.now_s - s.arrived_s).max(0.0) * 1e3) as usize);
        }
        f.waited_steps = self.front_waited.1;
        f.steps_since_admission = self.since_admit;
        f.running = self.running.len() + self.loading.len();
        f.max_seqs = self.cfg.max_num_seqs;
        f.max_step_tokens = self.cfg.max_num_batched_tokens;
        f.max_model_len = self.cfg.max_model_len;
        f.inflight_steps = self.inflight.len();
        f.step = self.next_step as usize;
        f.time_ms = (self.now_s * 1e3) as usize;
        f.last_step_us = (self.last_step_s * 1e6) as usize;
        f.tokens_per_s = self.tokens_per_s as usize;
        let elapsed = self.now_s - self.planned_s;
        if elapsed > 0.0 {
            // Arrivals count less the longer ago they came: by half every seven seconds or so.
            let fresh = 1.0 - (-elapsed / 10.0).exp();
            self.arrivals_per_min += fresh * (self.arrived as f64 * 60.0 / elapsed - self.arrivals_per_min);
            (f.arrived, f.finished) = (self.arrived, self.finished);
            (self.arrived, self.finished, self.planned_s) = (0, 0, self.now_s);
        }
        f.arrivals_per_min = self.arrivals_per_min as usize;
        f.block_size = self.kv.block_size;
        let total = self.kv.num_blocks().iter().sum::<usize>().max(1);
        f.kv_blocks = total;
        f.free_kv_permille = self.kv.num_free().iter().sum::<usize>() * 1000 / total;
        f.cached_kv_permille = self.kv.num_cached().iter().sum::<usize>() * 1000 / total;
        f.cache_hit_permille = self.cache_hits.permille();
        let store = self.store.lock().expect("store index lock");
        f.store_used_permille = (store.len() - store.disk_len()) * 1000 / store.capacity().max(1);
        drop(store);
        f.draft_accept_permille = self.draft_hits.permille();
        f.preemptions = self.num_preemptions as usize;
        f.reserve_tokens = self.reserve;
        f.cache_evictions = self.kv.evictions() as usize;
        self.kv.set_time(f.time_ms as u64);
        f
    }

    /// Tells the scheduler how long the step whose result comes next took.
    pub fn step_took(&mut self, seconds: f64) {
        self.last_step_s = seconds;
    }

    fn promised(&self, s: &Seq) -> usize {
        let reach = s.tokens.len().max(s.max_positions()) + s.inflight_samples + self.reserve;
        self.blocks_for(reach).saturating_sub(s.blocks[0].len())
    }

    /// Budget a row with up to `k` drafts is charged for them: the mean recent rows fed, rounded
    /// up, once enough are seen. The executor cuts drafts that overrun its buffers.
    fn draft_charge(&self, k: usize) -> usize {
        let (rows, drafts) = self.drafted;
        if rows < 64 { k } else { (drafts.div_ceil(rows) as usize).min(k) }
    }

    fn blocks_for(&self, positions: usize) -> usize {
        positions.div_ceil(self.kv.block_size)
    }

    /// The tokens and drafts running sequence `i` is given in this step, of at most `most` and
    /// `drafts`, and whether it decodes greedily; none when it cannot run.
    fn row(&self, i: usize, p: &Pass, most: usize, drafts: usize) -> Option<(usize, usize, bool)> {
        let s = &self.running[i];
        if p.budget == 0 {
            return None;
        }
        // With several decode steps in flight, scheduled positions run ahead of known tokens.
        let known_left = s.tokens.len().saturating_sub(s.num_scheduled);
        if known_left > 1 {
            let n = known_left.min(p.budget).min(p.prefill).min(most);
            return (n > 0).then_some((n, 0, false));
        }
        // A decode step feeds one token: the last known one, or the one the step before this
        // one will sample, which is the only step whose samples the executor holds.
        let ahead = s.num_scheduled < s.tokens.len() + s.inflight_samples && s.constraint.is_none() && s.sampled_in.is_some_and(|at| at + 1 == self.next_step);
        if !(known_left == 1 || ahead) || s.min_generated() >= s.params.max_tokens as usize || s.max_len() >= self.cfg.max_model_len {
            // Waiting for an in-flight step, or it finishes when its results return.
            return None;
        }
        let room = (s.params.max_tokens as usize - s.min_generated() - 1).min(self.cfg.max_model_len - s.max_len() - 1);
        // A grammar's next mask needs the sampled token, so constrained sequences take no drafts.
        let greedy = s.params.temperature <= 0.0 && s.constraint.is_none();
        Some((1, if greedy { drafts.min(room).min(p.budget - 1) } else { 0 }, greedy))
    }

    /// Gives running sequence `i` `n` tokens and `max_drafts` drafts in this step, preempting
    /// another when the cache has no room. Its index after, or none when no room could be made.
    fn run(&mut self, mut i: usize, n: usize, max_drafts: usize, p: &mut Pass) -> Option<usize> {
        let s = &self.running[i];
        let prefilling = s.tokens.len().saturating_sub(s.num_scheduled) > 1;
        // Window groups give back what no query from here on sees, once it is cached.
        let num_scheduled = s.num_scheduled;
        self.register_full_blocks(i, num_scheduled);
        let trimmed = self.kv.trim(&mut self.running[i].blocks, num_scheduled);
        self.release_after_inflight(trimmed, Vec::new());
        let s = &self.running[i];
        let need = self.blocks_for(s.max_positions() + n + max_drafts).saturating_sub(s.blocks[0].len());
        if !self.kv.can_allocate(need) {
            // Free room by preempting a sequence. Its blocks may stay in use until in-flight
            // steps return; then nothing more is scheduled this step.
            p.preempted = true;
            let victim = self.victim(i, &p.record)?;
            self.preempt(victim);
            if victim == i || !self.kv.can_allocate(need) {
                return None;
            }
            i -= (victim < i) as usize;
        }
        let new_blocks = self.kv.allocate(need).expect("checked");
        let s = &mut self.running[i];
        if !s.known_to_executor {
            p.new_seqs.push(Self::new_seq(s));
            s.known_to_executor = true;
        }
        for (t, new) in s.blocks.iter_mut().zip(&new_blocks) {
            t.extend_from_slice(new);
        }
        let samples = s.num_scheduled + n >= s.tokens.len();
        s.num_scheduled += n;
        s.inflight_samples += samples as usize;
        if samples {
            s.sampled_in = Some(self.next_step);
        }
        s.inflight_drafts += max_drafts;
        let mask = s.constraint.as_ref().filter(|_| samples).map(Constraint::allowed);
        p.steps.push(SeqStep { id: s.id, num_tokens: n as u32, max_drafts: max_drafts as u32, new_blocks, mask });
        p.record.push(Scheduled { id: s.id, epoch: s.epoch, max_drafts, samples });
        p.budget -= (n + self.draft_charge(max_drafts)).min(p.budget);
        if prefilling {
            p.prefill -= n.min(p.prefill);
            p.continuing = true;
        } else {
            p.decoding += 1;
        }
        self.running[i].ran = self.passes;
        Some(i)
    }

    /// Whether this pass may admit another request.
    fn may_admit(&self, p: &Pass) -> bool {
        !p.preempted && p.budget > 0 && p.prefill > 0 && self.running.len() + self.loading.len() < self.cfg.max_num_seqs && !self.waiting.is_empty()
    }

    /// Admits the first waiting request with at most `most` prompt tokens in this step, if its
    /// whole uncached prompt and its own reserve fit beside what running ones were promised.
    fn admit_front(&mut self, p: &mut Pass, most: usize) -> bool {
        let free: usize = self.kv.num_free().iter().sum();
        if self.blocked.is_some_and(|(id, f)| id == self.waiting[0].id && free <= f) {
            p.no_room = true;
            return false;
        }
        let s = self.waiting.front_mut().unwrap();
        // A prefix hit never covers the last token: at least one is computed to sample from.
        let full = (s.tokens.len() - 1) / self.kv.block_size;
        if s.prefix_hashes.len() != full {
            s.prefix_hashes = insystem_kvkey::block_hashes(s.hash_start, &s.tokens[..s.tokens.len() - 1], self.kv.block_size);
        }
        let (arrival, uncached_before) = (s.arrival, s.reported_cached);
        let mut hashes = s.prefix_hashes.clone();
        let store = self.store.lock().expect("store index lock");
        let use_store = s.use_store && store.is_enabled();
        let hit = self.kv.acquire_prefix(&hashes, |g, k| use_store && store.contains(&hashes[k], g));
        drop(store);
        hashes.truncate(hit.num_blocks());
        let cached = hit.num_blocks() * self.kv.block_size;
        let footprint = (s.tokens.len() + self.reserve).div_ceil(self.kv.block_size) - hit.num_blocks();
        // Alone in the engine a request is admitted as long as its next chunk fits.
        let alone = self.running.is_empty() && self.loading.is_empty();
        if !alone && !self.kv.can_allocate(p.promised + footprint) {
            self.kv.release(&hit.tables);
            self.blocked = Some((s.id, free));
            p.no_room = true;
            return false;
        }
        p.promised += footprint;
        if !hit.loads.is_empty() {
            // The store extends the prefix: load it this step, compute from the next.
            let mut s = self.waiting.pop_front().unwrap();
            s.ran = self.passes;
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
            p.loading.push((s.id, s.epoch));
            self.cache_hits.add(if uncached_before { 0 } else { cached }, s.num_prompt);
            self.loading.push(s);
            drop(store);
            self.passed_by(arrival);
            self.since_admit = 0;
            return true;
        }
        let hit = hit.tables;
        let n = (s.tokens.len() - cached).min(p.budget).min(p.prefill).min(most);
        let need = (cached + n).div_ceil(self.kv.block_size) - hit[0].len();
        if !self.kv.can_allocate(need) {
            self.kv.release(&hit);
            self.blocked = Some((s.id, free));
            p.no_room = true;
            return false;
        }
        let mut s = self.waiting.pop_front().unwrap();
        s.ran = self.passes;
        let t = self.tally_lookup(&s.prefix_hashes, hashes.len(), &[]);
        self.count_lookup(t);
        self.admitted.push(s.id);
        if !s.reported_cached {
            s.num_cached_tokens = cached;
        }
        s.blocks = hit;
        // Blocks allocated now come out of the promise just made.
        p.promised -= need.min(p.promised);
        for (t, new) in s.blocks.iter_mut().zip(self.kv.allocate(need).expect("checked")) {
            t.extend(new);
        }
        s.hashes = hashes;
        s.num_scheduled = cached;
        p.new_seqs.push(Self::new_seq(&s));
        s.num_scheduled = cached + n;
        let samples = s.num_scheduled == s.tokens.len();
        s.inflight_samples = samples as usize;
        s.sampled_in = samples.then_some(self.next_step);
        s.known_to_executor = true;
        let mask = s.constraint.as_ref().filter(|_| samples).map(Constraint::allowed);
        p.steps.push(SeqStep { id: s.id, num_tokens: n as u32, max_drafts: 0, new_blocks: self.kv.empty_tables(), mask });
        p.record.push(Scheduled { id: s.id, epoch: s.epoch, max_drafts: 0, samples });
        self.cache_hits.add(if uncached_before { 0 } else { cached }, s.num_prompt);
        self.running.push(s);
        self.passed_by(arrival);
        p.budget -= n;
        p.prefill -= n.min(p.prefill);
        p.admitted += 1;
        p.admitted_tokens += n;
        self.since_admit = 0;
        true
    }

    /// The engine's own pass: decoding sequences first, then the ones still prefilling, then
    /// admission, each within what the policy chooses for the step.
    fn pass(&mut self, facts: &StepFacts, p: &mut Pass) {
        let choice = self.policy.choose(facts);
        self.reserve = choice.reserve_tokens.unwrap_or(self.cfg.decode_reserve_tokens).min(self.cfg.max_model_len);
        (p.budget, p.prefill) = (choice.step_tokens, choice.prompt_tokens);
        'run: for prefilling in [false, true] {
            if prefilling && p.preempted {
                break;
            }
            let mut i = 0;
            while i < self.running.len() && p.budget > 0 {
                let s = &self.running[i];
                let row = if (s.tokens.len().saturating_sub(s.num_scheduled) > 1) == prefilling { self.row(i, p, usize::MAX, choice.drafts) } else { None };
                let Some((n, max_drafts, greedy)) = row else {
                    i += 1;
                    continue;
                };
                p.greedy_decodes += greedy as usize;
                match self.run(i, n, max_drafts, p) {
                    Some(at) => i = at + 1,
                    None => break 'run,
                }
            }
        }
        p.promised = self.running.iter().chain(&self.loading).map(|s| self.promised(s)).sum();
        let mut admit = choice.admit;
        while admit > 0 && self.may_admit(p) && self.admit_front(p, usize::MAX) {
            admit -= 1;
        }
    }

    /// What a plan is told of every running request and of the first waiting ones.
    fn rows(&self) -> [Vec<(RequestFacts, RowFacts)>; 2] {
        let open = Pass { budget: usize::MAX, prefill: usize::MAX, ..Default::default() };
        let running = (0..self.running.len()).map(|i| {
            let s = &self.running[i];
            let row = RowFacts { id: s.id as usize, tokens_left: s.tokens.len().saturating_sub(s.num_scheduled), ready: self.row(i, &open, usize::MAX, 0).is_some() as usize, front: 0 };
            (self.request_facts(s), row)
        });
        let waiting = self.waiting.iter().take(MAX_PLAN_WAITING).map(|s| (self.request_facts(s), RowFacts { id: s.id as usize, tokens_left: s.tokens.len() - s.num_scheduled.min(s.tokens.len()), ready: 0, front: (s.rank == FRONT) as usize }));
        [running.collect(), waiting.collect()]
    }

    /// A pass that follows a script's plan as far as the engine's own bounds allow: a request
    /// is sent back to wait at most `MAX_PLAN_PREEMPTIONS` times, one left out of
    /// `MAX_LEFT_OUT` passes runs first, an overdue waiting request is admitted first, and no
    /// request is admitted ahead of one at the front.
    fn pass_planned(&mut self, facts: &StepFacts, plan: Plan, p: &mut Pass) {
        self.reserve = plan.reserve_tokens.unwrap_or(self.cfg.decode_reserve_tokens).min(self.cfg.max_model_len);
        (p.budget, p.prefill) = (facts.max_step_tokens, facts.max_step_tokens);
        for id in plan.preempt {
            if let Some(i) = self.running.iter().position(|s| s.id == id && s.preemptions < MAX_PLAN_PREEMPTIONS) {
                self.preempt(i);
            }
        }
        // An overdue waiting request is admitted before the plan's rows take the step's tokens.
        if facts.waited_steps >= MAX_WAITED_STEPS || facts.steps_since_admission >= MAX_WAITED_STEPS {
            p.promised = self.running.iter().chain(&self.loading).map(|s| self.promised(s)).sum();
            if self.may_admit(p) {
                self.admit_front(p, (facts.max_step_tokens / MIN_PROMPT_SHARE).max(1));
            }
        }
        let left_out: Vec<PlanRow> = self.running.iter().filter(|s| self.passes - s.ran > MAX_LEFT_OUT).map(|s| PlanRow { id: s.id, tokens: usize::MAX, drafts: 0 }).collect();
        for want in left_out.into_iter().chain(plan.run) {
            let Some(i) = self.running.iter().position(|s| s.id == want.id) else { continue };
            if p.record.iter().any(|sc| sc.id == want.id) {
                continue;
            }
            let Some((n, max_drafts, greedy)) = self.row(i, p, want.tokens.max(1), want.drafts) else { continue };
            p.greedy_decodes += greedy as usize;
            if self.run(i, n, max_drafts, p).is_none() {
                break;
            }
        }
        p.promised = self.running.iter().chain(&self.loading).map(|s| self.promised(s)).sum();
        for want in plan.admit {
            if !self.may_admit(p) {
                break;
            }
            let Some(at) = self.waiting.iter().position(|s| s.id == want.id) else { continue };
            if at > 0 && self.waiting[0].rank == FRONT {
                continue;
            }
            let s = self.waiting.remove(at).expect("found");
            self.waiting.push_front(s);
            if !self.admit_front(p, want.tokens.max(1)) {
                // Not admitted: back to its place among the waiting.
                let s = self.waiting.pop_front().expect("still waiting");
                self.waiting.insert(at, s);
                break;
            }
        }
        // An engine with nothing running admits a request whatever the plan says.
        if self.running.is_empty() && self.loading.is_empty() && self.may_admit(p) {
            self.admit_front(p, usize::MAX);
        }
    }

    /// Asks the policy to rank again the free cached blocks whose room is taken first.
    fn rank_cached(&mut self, facts: &StepFacts) {
        let next = self.kv.next_reused(MAX_CACHE_BLOCKS);
        let (now_ms, block, primary) = ((self.now_s * 1e3) as u64, self.kv.block_size, self.kv.primary());
        let blocks: Vec<(BlockFacts, i64)> = {
            let store = self.store.lock().expect("store index lock");
            let facts = |(id, (c, fate)): (usize, &(crate::kv::Cached, Fate))| BlockFacts {
                id,
                start_tokens: c.depth as usize * block,
                tokens: block,
                hits: c.hits as usize,
                age_ms: now_ms.saturating_sub(c.born_ms) as usize,
                in_store: store.contains(&c.hash, primary) as usize,
                discard: fate.discard as usize,
            };
            next.iter().enumerate().map(|at| (facts(at), at.1 .1.rank)).collect()
        };
        for (id, rank, discard) in self.policy.cache(facts, &blocks) {
            self.kv.refate(&next[id].0.hash, Fate { rank, discard });
        }
    }

    /// Picks the next step's work. A delta without `seqs` means nothing can run now.
    pub fn schedule(&mut self) -> StepDelta {
        let facts = self.facts();
        self.last_facts = facts;
        // The policy ranks the free cached blocks again after some lost their room.
        if self.policy.caches() && self.kv.evictions() != self.ranked_at {
            self.rank_cached(&facts);
            self.ranked_at = self.kv.evictions();
        }
        self.since_admit += 1;
        self.passes += 1;
        let mut p = Pass::default();
        let plan = if self.policy.plans() {
            let [running, waiting] = self.rows();
            self.policy.plan(&facts, running, waiting)
        } else {
            None
        };
        let planned = plan.is_some();
        if let Some(plan) = plan {
            self.pass_planned(&facts, plan, &mut p);
        }
        // A plan that leaves the engine with nothing to do gives the step to the engine's own pass.
        if !planned || (p.steps.is_empty() && self.loads.is_empty() && self.inflight.is_empty()) {
            p = Pass::default();
            self.pass(&facts, &mut p);
        }
        let Pass { steps, new_seqs, record, loading, preempted, no_room, greedy_decodes, budget, prefill, decoding, continuing, admitted, admitted_tokens, .. } = p;
        if decoding > 0 {
            self.profile.record_schedule(decoding, admitted, admitted_tokens, continuing);
        }

        // Counted for passes that submit compute, so passes that find nothing to run do not.
        if !self.waiting.is_empty() && (!steps.is_empty() || !self.loads.is_empty()) {
            let st = &mut self.stalls;
            match () {
                _ if no_room => st.kv += 1,
                _ if preempted => st.preempted += 1,
                _ if budget == 0 || prefill == 0 => st.budget += 1,
                _ if self.running.len() + self.loading.len() >= self.cfg.max_num_seqs => st.seqs += 1,
                _ => st.setup += 1,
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

    /// Counts, for each waiting request that arrived before `arrival`, one more admitted ahead
    /// of it; one passed `MAX_WAITED_STEPS` times goes to the front.
    fn passed_by(&mut self, arrival: u64) {
        let mut overdue = Vec::new();
        for w in self.waiting.iter_mut() {
            if w.arrival < arrival && w.rank != FRONT {
                w.passed += 1;
                if w.passed >= MAX_WAITED_STEPS {
                    overdue.push(w.id);
                }
            }
        }
        for id in overdue {
            let i = self.waiting.iter().position(|w| w.id == id).expect("a waiting sequence");
            let mut w = self.waiting.remove(i).expect("index of a waiting sequence");
            w.rank = FRONT;
            self.enqueue(w);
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
                self.release_after_inflight(blocks, Vec::new());
                s.hashes.clear();
                s.num_scheduled = 0;
                s.num_cached_tokens = 0;
                s.use_store = false;
                s.rank = FRONT;
                self.enqueue(s);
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
        let mut sampled = 0;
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
            if sc.max_drafts > 0 {
                self.drafted = (self.drafted.0 + 1, self.drafted.1 + r.num_drafts as u64);
                if self.drafted.0 >= 4096 {
                    self.drafted = (self.drafted.0 / 2, self.drafted.1 / 2);
                }
            }
            self.spec_accepted += accepted as u64;
            sampled += r.tokens.len();
            if r.num_drafts > 0 {
                self.draft_hits.add(accepted, r.num_drafts as usize);
            }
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
            let (fates, saves) = self.kept(&s);
            let saves = if self.cfg.save_finished { std::iter::once(0..s.hashes.len()).collect() } else { saves };
            for entries in saves {
                self.save_sequence(&s, entries);
            }
            self.retire_to(&mut s, fates);
            self.finished += 1;
        }
        if self.last_step_s > 0.0 && !record.is_empty() {
            self.tokens_per_s += 0.1 * (sampled as f64 / self.last_step_s - self.tokens_per_s);
        }
        let (ready, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.deferred_free).into_iter().partition(|(after, _, _)| *after <= step);
        self.deferred_free = later;
        for (_, blocks, fates) in ready {
            self.kv.release_to(&blocks, &fates);
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::kvcache::{GroupSpec, KvKind};
    use crate::plan::Sampled;
    use crate::rows::Rows;
    use crate::step::CacheSpec;
    use crate::store::StoreIndex;

    fn sched(blocks: usize, budget: usize, k: usize) -> Scheduler {
        Scheduler::new(
            SchedulerConfig { max_num_seqs: 8, max_num_batched_tokens: budget, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: k, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
            KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: blocks }], true),
            StoreIndex::handle(0, 0),
        )
    }

    fn req(id: u64, n: usize, max_tokens: u32) -> Request {
        Request { id, prompt: (1..=n as u32).collect(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens, ignore_eos: true, ..Default::default() } }
    }

    /// The oracle over `s`'s cache, with KV groups of `kinds`.
    struct FakeExec(crate::oracle::Oracle);

    impl FakeExec {
        fn new(s: &Scheduler, kinds: &[KvKind]) -> Self {
            assert_eq!(kinds.len(), s.kv.num_groups());
            let (host, disk) = s.store.lock().map(|i| (i.capacity(), i.disk_capacity())).unwrap();
            let groups = kinds.iter().zip(s.kv.num_blocks()).map(|(&kind, num_blocks)| GroupSpec { kind, num_blocks }).collect();
            Self(crate::oracle::Oracle::new(CacheSpec { block_size: s.kv.block_size, groups, store_blocks: host, disk_blocks: disk, fingerprint: "test".into() }))
        }

        fn submit(&mut self, d: &StepDelta) {
            self.0.run(d).unwrap();
        }

        fn wait(&mut self) -> StepResult {
            self.0.finish_next().unwrap()
        }
    }

    impl std::ops::Deref for FakeExec {
        type Target = crate::oracle::Oracle;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    impl std::ops::DerefMut for FakeExec {
        fn deref_mut(&mut self) -> &mut Self::Target {
            &mut self.0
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
    fn decode_rows_run_first_and_prompts_share_their_own_allowance() {
        let mut s = sched(64, 16, 0);
        s.set_policy(Policy::values(Values { prompt_tokens: Some(6), ..Default::default() }));
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        s.add(req(2, 3, 12)).unwrap();
        s.add(req(1, 30, 2)).unwrap();
        let mut decoded_beside_prefill = 0;
        for _ in 0..40 {
            let d = s.schedule();
            if d.seqs.is_empty() {
                break;
            }
            let prompt: u32 = d.seqs.iter().filter(|q| q.num_tokens > 1 || q.id == 1).map(|q| q.num_tokens).sum();
            assert!(prompt <= 6, "{prompt} prompt tokens in a step");
            if d.seqs.iter().any(|q| q.id == 1 && q.num_tokens > 1) && d.seqs.iter().any(|q| q.id == 2 && q.num_tokens == 1) {
                decoded_beside_prefill += 1;
                assert_eq!(d.seqs[0].id, 2);
            }
            x.submit(&d);
            s.update(&x.wait()).unwrap();
        }
        assert!(decoded_beside_prefill >= 3);
        assert!(!s.has_work());
    }

    #[test]
    fn waiting_requests_join_on_every_nth_step() {
        let mut s = sched(64, 16, 0);
        s.set_policy(Policy::values(Values { admit_every: 4, ..Default::default() }));
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        s.add(req(1, 3, 30)).unwrap();
        let mut joined = vec![];
        for step in 0..12 {
            if step == 1 {
                s.add(req(2, 3, 30)).unwrap();
                s.add(req(3, 3, 30)).unwrap();
            }
            let d = s.schedule();
            joined.push(d.new_seqs.len());
            x.submit(&d);
            s.update(&x.wait()).unwrap();
        }
        // The first is admitted at once, engine idle; the two that arrive later join together.
        assert_eq!(joined[0], 1);
        assert_eq!(joined.iter().sum::<usize>(), 3);
        assert_eq!(joined.iter().filter(|&&n| n > 0).count(), 2);
        assert!(joined[1..4].iter().all(|&n| n == 0));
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
            s.add(Request { id: 2, prompt: (100..133).collect(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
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
                s.add(Request { id, prompt: (100..140).map(|t| t + id as u32 * 50).collect(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 8, ignore_eos: true, ..Default::default() } }).unwrap();
            }
            run(&mut s, &mut x, depth);
            let mut prompt: Vec<u32> = (1..=40).collect();
            prompt.extend(&turn1);
            prompt.extend(200..210);
            s.add(Request { id: 9, prompt, cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 4, ignore_eos: true, ..Default::default() } }).unwrap();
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
        s.add(Request { id: 1, prompt: prompt.clone(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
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
        let req = |id, prompt: &[u32]| Request { id, prompt: prompt.to_vec(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } };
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
        s.add(Request { id: 1, prompt: prompt.clone(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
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
        s.add(Request { id: 1, prompt: prompt.clone(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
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
        p.add(Request { id: 1, prompt: prompt.clone(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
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
            s.add(Request { id: 2, prompt: prompt.clone(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 8, ignore_eos: true, ..Default::default() } }).unwrap();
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
            s.add(Request { id: 2, prompt: (500..600).collect(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 10, ignore_eos: true, ..Default::default() } }).unwrap();
            let outs = run(&mut s, &mut x, depth);
            assert_eq!((tokens_of(&outs, 1).len(), tokens_of(&outs, 2).len()), (60, 10), "depth {depth}");
            assert!(s.kv.all_free());
        }
    }

    fn scripted(s: &mut Scheduler, script: &str) {
        s.set_policy(Policy::new(crate::setup::Setup { script: Some(script.into()), ..Default::default() }).unwrap());
    }

    /// The policy's rank orders the waiting, also those that arrived before it was loaded, and
    /// every request is still answered in full.
    #[test]
    fn waiting_requests_are_admitted_in_the_order_the_policy_ranks_them() {
        let mut s = sched(64, 16, 0);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        scripted(&mut s, "fn rank(f, r) { r.prompt_tokens }");
        for (id, n) in [(1, 12), (2, 3), (3, 7)] {
            s.add(req(id, n, 4)).unwrap();
        }
        assert_eq!(s.waiting.iter().map(|w| w.id).collect::<Vec<_>>(), [2, 3, 1]);
        scripted(&mut s, "fn rank(f, r) { -r.prompt_tokens }");
        assert_eq!(s.waiting.iter().map(|w| w.id).collect::<Vec<_>>(), [1, 3, 2]);
        let d = s.schedule();
        assert_eq!(d.new_seqs[0].id, 1);
        x.submit(&d);
        let mut outs = s.update(&x.wait()).unwrap();
        outs.extend(run(&mut s, &mut x, 2));
        for id in [1, 2, 3] {
            assert_eq!(tokens_of(&outs, id).len(), 4);
        }
    }

    /// A script's plan decides who is admitted, who runs with how many tokens and who goes back
    /// to wait; what it may not decide, the engine does.
    #[test]
    fn a_plan_decides_the_whole_step_within_the_engines_bounds() {
        let mut s = sched(64, 16, 0);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        // Admits the shortest prompt alone, three tokens of it a step; sends request 2 back once it has output.
        scripted(
            &mut s,
            "fn plan(f, running, waiting) { let run = []; let pre = []; for r in running { if r.id == 2 && r.output_tokens == 2 && r.preemptions == 0 { pre.push(r.id); } else { run.push(#{id: r.id, tokens: 3}); } } let best = -1; let len = 1000; for w in waiting { if w.prompt_tokens < len { len = w.prompt_tokens; best = w.id; } } #{run: run, preempt: pre, admit: [#{id: best, tokens: 3}, #{id: 99}]} }",
        );
        for (id, n) in [(1, 12), (2, 5), (3, 7)] {
            s.add(req(id, n, 4)).unwrap();
        }
        let d = s.schedule();
        assert_eq!((d.new_seqs.len(), d.new_seqs[0].id, d.seqs[0].num_tokens), (1, 2, 3));
        x.submit(&d);
        let mut outs = s.update(&x.wait()).unwrap();
        outs.extend(run(&mut s, &mut x, 3));
        assert_eq!(s.num_preemptions, 1);
        for id in [1, 2, 3] {
            assert_eq!(tokens_of(&outs, id).len(), 4);
        }
        assert_eq!(s.policy().errors, 0);

        // A plan that gives no one work does not stop the engine, and one that leaves a
        // running request out runs it in the end.
        for script in ["fn plan(f, running, waiting) { #{} }", "fn plan(f, running, waiting) { let run = []; for r in running { if r.id != 1 { run.push(#{id: r.id}); } } let admit = []; for w in waiting { admit.push(#{id: w.id}); } #{run: run, admit: admit} }"] {
            let mut s = sched(64, 16, 0);
            let mut x = FakeExec::new(&s, &[KvKind::Full]);
            scripted(&mut s, script);
            for (id, n) in [(1, 12), (2, 5), (3, 7)] {
                s.add(req(id, n, 40)).unwrap();
            }
            let outs = run(&mut s, &mut x, 3);
            assert_eq!(tokens_of(&outs, 1).len(), 40);
        }
    }

    /// After cached blocks lose their room, a script's `cache` ranks the free ones again.
    #[test]
    fn a_script_ranks_the_free_cached_blocks_again() {
        // 8 blocks of 4 tokens; each request leaves 2 cached blocks.
        let mut s = sched(8, 64, 0);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        // The deepest blocks keep their room longest, and none is saved.
        scripted(&mut s, "fn cache(f, blocks) { let out = [#{id: 4000}]; for b in blocks { out.push(#{id: b.id, rank: b.start_tokens, discard: 1}); } out }");
        for id in 1..=6 {
            s.add(Request { id, prompt: (0..9).map(|t| id as u32 * 20 + t).collect(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
            run(&mut s, &mut x, 1);
        }
        assert!(s.kv.evictions() > 0 && s.policy().errors == 0);
        let next = s.kv.next_reused(8);
        assert!(next.windows(2).all(|w| w[0].1.rank <= w[1].1.rank));
        assert!(next.iter().any(|(c, f)| f.rank == 4 && c.depth == 1 && f.discard), "{next:?}");
    }

    #[test]
    fn a_request_a_plan_admits_is_given_what_the_plan_says() {
        let mut s = sched(64, 16, 0);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        scripted(&mut s, "fn plan(f, running, waiting) { let run = []; for r in running { run.push(#{id: r.id, tokens: 3}); } let admit = []; for w in waiting { admit.push(#{id: w.id, tokens: 3}); } #{run: run, admit: admit} }");
        s.passes = 2 * MAX_LEFT_OUT;
        s.add(req(1, 12, 1)).unwrap();
        for _ in 0..3 {
            let d = s.schedule();
            assert_eq!(d.seqs[0].num_tokens, 3);
            x.submit(&d);
            s.update(&x.wait()).unwrap();
        }
    }

    #[test]
    fn a_plan_that_spends_every_step_cannot_keep_a_request_waiting() {
        let mut s = sched(4096, 4, 0);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        // Runs everyone, and admits only while fewer than four run.
        scripted(&mut s, "fn plan(f, running, waiting) { let run = []; for r in running { run.push(#{id: r.id}); } let admit = []; if running.len() < 4 { for w in waiting { admit.push(#{id: w.id}); } } #{run: run, admit: admit} }");
        for id in 1..=4 {
            s.add(req(id, 2, 600)).unwrap();
        }
        let mut step = |s: &mut Scheduler| {
            let d = s.schedule();
            x.submit(&d);
            s.update(&x.wait()).unwrap();
        };
        while s.num_running() < 4 {
            step(&mut s);
        }
        s.add(req(5, 2, 4)).unwrap();
        for _ in 0..MAX_WAITED_STEPS + 4 {
            step(&mut s);
        }
        assert_eq!((s.num_running(), s.num_waiting()), (5, 0));
    }

    /// A request others keep being admitted ahead of goes to the front in the end.
    #[test]
    fn a_request_passed_over_often_enough_runs_next() {
        let mut s = sched(4096, 16, 0);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        scripted(&mut s, "fn rank(f, r) { r.prompt_tokens }");
        s.cfg.max_num_seqs = 1;
        s.add(req(1, 9, 1)).unwrap();
        let mut done = Vec::new();
        for id in 2..2 + 2 * MAX_WAITED_STEPS as u64 {
            s.add(req(id, 2, 1)).unwrap();
            let d = s.schedule();
            x.submit(&d);
            done.extend(s.update(&x.wait()).unwrap().into_iter().filter(|o| o.finished.is_some()).map(|o| o.id));
        }
        let at = done.iter().position(|&id| id == 1).expect("the long request ran");
        assert!((MAX_WAITED_STEPS - 1..=MAX_WAITED_STEPS + 1).contains(&at), "ran after {at} others");
    }

    /// Requests that become overdue together all go to the front, in arrival order.
    #[test]
    fn requests_overdue_together_all_go_to_the_front() {
        let mut s = sched(4096, 16, 0);
        scripted(&mut s, "fn rank(f, r) { r.prompt_tokens }");
        for (id, n) in [(1, 9), (2, 8), (3, 2)] {
            s.add(req(id, n, 1)).unwrap();
        }
        assert_eq!(s.waiting.iter().map(|w| w.id).collect::<Vec<_>>(), [3, 2, 1]);
        for w in s.waiting.iter_mut().filter(|w| w.id != 3) {
            w.passed = MAX_WAITED_STEPS - 1;
        }
        s.passed_by(u64::MAX);
        assert_eq!(s.waiting.iter().map(|w| (w.id, w.rank == FRONT)).collect::<Vec<_>>(), [(1, true), (2, true), (3, false)]);
    }

    /// The policy picks the sequence that gives up its room, and all still finish.
    #[test]
    fn the_policy_picks_which_sequence_waits_again() {
        for (script, victim) in [("fn victim(f, r) { r.prompt_tokens }", 2), ("fn step(f) { #{} }", 3)] {
            // 9 blocks of 4 tokens hold the three prompts and no more.
            let mut s = sched(9, 64, 0);
            let mut x = FakeExec::new(&s, &[KvKind::Full]);
            scripted(&mut s, script);
            for (id, n) in [(1, 7), (2, 13), (3, 9)] {
                s.add(req(id, n, 6)).unwrap();
            }
            let mut outs = Vec::new();
            while s.num_preemptions == 0 {
                let d = s.schedule();
                x.submit(&d);
                outs.extend(s.update(&x.wait()).unwrap());
            }
            assert_eq!(s.waiting[0].id, victim, "{script}");
            outs.extend(run(&mut s, &mut x, 1));
            for id in [1, 2, 3] {
                assert_eq!(tokens_of(&outs, id).len(), 6, "{script}");
            }
            assert!(s.kv.all_free());
        }
    }

    /// A finished request's cached blocks are reused lowest rank first, so what the policy ranks
    /// above a later request's outlives it. Asked to, it saves a part to the store at once, or
    /// keeps it out of the store when its room is taken.
    #[test]
    fn the_policy_says_what_outlives_a_finished_request() {
        let cases = [
            ("fn keep(f, r, p) { #{rank: r.prompt_tokens, save: 1} }", [0, 3], true, true),
            ("fn keep(f, r, p) { #{rank: -r.prompt_tokens} }", [2, 1], false, true),
            ("fn keep(f, r, p) { #{discard: 1} }", [0, 3], false, false),
            ("fn step(f) { #{} }", [0, 3], false, true),
        ];
        for (script, kept, stored, stored_once_evicted) in cases {
            let mut s = Scheduler::new(
                SchedulerConfig { max_num_seqs: 8, max_num_batched_tokens: 64, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
                KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: 8 }], true),
                StoreIndex::handle(64, 0),
            );
            let mut x = FakeExec::new(&s, &[KvKind::Full]);
            scripted(&mut s, script);
            let mut requests = [req(1, 9, 3), req(2, 13, 3)];
            requests[1].prompt.iter_mut().for_each(|t| *t += 100);
            let hashes: Vec<_> = requests.iter().map(|r| s.prompt_hashes(&r.prompt, None)).collect();
            for r in requests {
                s.add(r).unwrap();
                run(&mut s, &mut x, 1);
            }
            assert_eq!(s.store.lock().unwrap().is_empty(), !stored, "{script}");
            // A third request needs five of the eight blocks: three are free of any prefix.
            s.add(Request { id: 3, prompt: (500..518).collect(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 1, ignore_eos: true, ..Default::default() } }).unwrap();
            run(&mut s, &mut x, 1);
            assert_eq!([s.kv.cached_prefix_len(&hashes[0]), s.kv.cached_prefix_len(&hashes[1])], kept, "{script}");
            assert_eq!(s.store.lock().unwrap().is_empty(), !stored_once_evicted, "{script}");
        }
    }

    /// The room promised to each admitted request is the policy's to set.
    #[test]
    fn the_policy_sets_the_room_a_request_is_promised() {
        for (script, together) in [("fn step(f) { #{reserve_tokens: 200} }", false), ("fn step(f) { #{reserve_tokens: 8} }", true)] {
            let mut s = sched(64, 64, 0);
            let mut x = FakeExec::new(&s, &[KvKind::Full]);
            scripted(&mut s, script);
            s.add(req(1, 9, 10)).unwrap();
            s.add(req(2, 9, 10)).unwrap();
            let d = s.schedule();
            assert_eq!(d.new_seqs.len() == 2, together, "{script}");
            x.submit(&d);
            let mut outs = s.update(&x.wait()).unwrap();
            outs.extend(run(&mut s, &mut x, 1));
            assert_eq!((tokens_of(&outs, 1).len(), tokens_of(&outs, 2).len()), (10, 10));
            assert_eq!(s.num_preemptions, 0);
        }
    }

    /// The facts a policy is told follow what the engine sees.
    #[test]
    fn facts_follow_the_engine() {
        let mut s = sched(64, 64, 2);
        let mut x = FakeExec::new(&s, &[KvKind::Full]);
        s.now_s = 1.0;
        s.add(req(1, 9, 20)).unwrap();
        s.add(req(2, 30, 20)).unwrap();
        let f = s.facts();
        assert_eq!((f.waiting, f.waiting_tokens, f.waiting_shortest, f.waiting_longest, f.arrived, f.kv_blocks, f.block_size, f.free_kv_permille), (2, 39, 9, 30, 2, 64, 4, 1000));
        for _ in 0..8 {
            s.now_s += 0.5;
            let d = s.schedule();
            x.submit(&d);
            s.step_took(0.5);
            s.update(&x.wait()).unwrap();
        }
        s.now_s += 0.5;
        s.add(req(3, 9, 20)).unwrap();
        let f = s.facts();
        assert_eq!((f.running, f.decode_rows, f.waiting, f.waiting_cached_tokens, f.oldest_wait_ms, f.last_step_us, f.time_ms), (2, 2, 1, 8, 0, 500_000, 5500));
        assert!(f.tokens_per_s > 0 && f.arrivals_per_min > 0 && f.draft_accept_permille > 0 && f.cached_kv_permille > 0 && f.free_kv_permille < 1000);
        assert!(f.running_tokens > 39 && f.output_tokens_left < 40 && f.step == 8);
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
                s.add(Request { id, prompt: (id as u32 * 100..id as u32 * 100 + 60).collect(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 20, ignore_eos: true, ..Default::default() } }).unwrap();
            }
            let outs = run(&mut s, &mut x, 1);
            assert!((1..=3).all(|id| tokens_of(&outs, id).len() == 20));
            assert_eq!(s.num_preemptions > 0, preempts, "reserve {reserve}: {} preemptions", s.num_preemptions);
        }
    }

    /// Prints what a step costs the scheduler with 512 sequences decoding, under no script,
    /// under scripts, and under a script that plans every row itself.
    #[test]
    #[ignore]
    fn overhead_at_512() {
        use std::time::{Duration, Instant};
        let run = |script: Option<&str>| {
            let mut s = Scheduler::new(
                SchedulerConfig { max_num_seqs: 512, max_num_batched_tokens: 2048, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
                KvCache::new(16, &[GroupSpec { kind: KvKind::Full, num_blocks: 512 * 64 }], true),
                StoreIndex::handle(0, 0),
            );
            if let Some(script) = script {
                scripted(&mut s, script);
            }
            let mut x = FakeExec::new(&s, &[KvKind::Full]);
            for id in 1..=512u64 {
                s.add(Request { id, prompt: (0..32).map(|t| (t * id as u32) % 97 + 1).collect(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 400, ignore_eos: true, ..Default::default() } }).unwrap();
            }
            let (mut plan, mut update, mut steps) = (Duration::ZERO, Duration::ZERO, 0u32);
            for step in 0..140 {
                let t = Instant::now();
                let d = s.schedule();
                let planned = t.elapsed();
                x.submit(&d);
                let r = x.wait();
                let t = Instant::now();
                s.update(&r).unwrap();
                if step >= 40 {
                    assert_eq!(d.seqs.len(), 512);
                    plan += planned;
                    update += t.elapsed();
                    steps += 1;
                }
            }
            if let Some(e) = &s.policy().last_error {
                println!("{e}");
            }
            (plan / steps, update / steps, s.policy().errors)
        };
        let step = "fn step(f) { let a = if f.waiting > 8 { f.waiting / 2 } else { f.waiting }; #{admit: a, drafts: if f.draft_accept_permille > 300 { 4 } else { 0 }, step_tokens: f.max_step_tokens, reserve_tokens: f.reserve_tokens} }";
        let all = format!("{step} fn rank(f, r) {{ r.prompt_tokens - r.cached_tokens }} fn victim(f, r) {{ r.kv_tokens }} fn keep(f, r, p) {{ #{{rank: p.hits}} }}");
        for (name, script) in [("no script", None), ("step", Some(step)), ("step, rank, victim, keep", Some(all.as_str()))] {
            let (plan, update, errors) = run(script);
            println!("{name}: schedule {plan:?}, update {update:?} per step, {errors} script errors");
        }

        let whole = "fn plan(f, running, waiting) { let run = []; for r in running { if r.ready > 0 { run.push(#{id: r.id}); } } let admit = []; for w in waiting { admit.push(#{id: w.id}); } #{run: run, admit: admit} }";
        let (plan, update, errors) = run(Some(whole));
        println!("plan: schedule {plan:?}, update {update:?} per step, {errors} script errors");
    }

    /// With three steps in flight and a cache that forces preemption, a sequence left out of a
    /// step is not given a token to decode until its sample returns: a step's inputs come only
    /// from the step before it.
    #[test]
    fn a_step_reads_samples_only_of_the_step_before() {
        let mut seed = 1u64;
        let mut draw = move |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for _ in 0..100 {
            let mut s = Scheduler::new(
                SchedulerConfig { max_num_seqs: 2 + draw(4) as usize, max_num_batched_tokens: [8, 16][draw(2) as usize], max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
                KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: 8 + draw(16) as usize }], true),
                StoreIndex::handle(0, 0),
            );
            let mut rows = Rows::new(4, 1);
            let n = 2 + draw(5);
            let reqs: Vec<(u64, u32, u32, u64)> = (1..=n).map(|id| (id, 1 + draw(20) as u32, 1 + draw(30) as u32, draw(12))).collect();
            let mut inflight = std::collections::VecDeque::new();
            for t in 0..200 {
                for &(id, prompt, max_tokens, _) in reqs.iter().filter(|r| r.3 == t) {
                    s.add(Request { id, prompt: (1..=prompt).collect(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens, ignore_eos: true, temperature: 1.0, ..Default::default() } }).unwrap();
                }
                while s.num_inflight() < 3 {
                    let d = s.schedule();
                    if d.seqs.is_empty() {
                        break;
                    }
                    let plan = rows.apply(&d).unwrap();
                    assert!(plan.fills.iter().all(|f| f.step + 1 == d.step), "step {} reads {:?}", d.step, plan.fills);
                    inflight.push_back(plan);
                }
                if let Some(plan) = inflight.pop_front() {
                    let sampled: Vec<Sampled> = plan.seqs.iter().flat_map(|q| (0..q.n_sample).map(|i| Sampled { token: 5 + i % 3, logprob: 0.0, top: vec![] })).collect();
                    s.update(&rows.finish(&plan, &sampled).unwrap()).unwrap();
                }
            }
        }
    }

    /// Two requests that cannot fit a small cache together, with no prefix cache to keep what
    /// a preempted one computed: one of them is left to finish.
    #[test]
    fn two_requests_that_cannot_fit_together_both_finish() {
        for depth in [1, 2, 3] {
            let mut s = Scheduler::new(
                SchedulerConfig { max_num_seqs: 4, max_num_batched_tokens: 16, max_model_len: 24, eos_token_ids: vec![0], num_speculative_tokens: 0, kv_root: insystem_kvkey::root("test"), decode_reserve_tokens: 0, save_finished: false },
                KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: 10 }], false),
                StoreIndex::handle(0, 0),
            );
            let mut x = FakeExec::new(&s, &[KvKind::Full]);
            s.add(req(1, 22, 14)).unwrap();
            s.add(req(2, 15, 5)).unwrap();
            let outs = run(&mut s, &mut x, depth);
            assert_eq!((tokens_of(&outs, 1).len(), tokens_of(&outs, 2).len()), (2, 5), "depth {depth}");
        }
    }
}
