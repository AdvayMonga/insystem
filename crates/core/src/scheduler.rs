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

use std::collections::VecDeque;

use insystem_kvkey::BlockHash;

use crate::kvcache::{KvCache, Tables};
use crate::request::{FinishReason, Request, RequestId, RequestOutput, SamplingParams};
use crate::step::{NewSeq, Sampling, SeqStep, StepDelta, StepResult};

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
    params: SamplingParams,
    sampling: Sampling,
    /// The executor holds this sequence's state.
    known_to_executor: bool,
    num_cached_tokens: usize,
    reported_cached: bool,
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

pub struct Scheduler {
    pub cfg: SchedulerConfig,
    pub kv: KvCache,
    waiting: VecDeque<Seq>,
    running: Vec<Seq>,
    /// Submitted steps whose results have not returned, oldest first.
    inflight: VecDeque<(u64, Vec<Scheduled>)>,
    /// Blocks to release once the result of the given step has returned.
    deferred_free: Vec<(u64, Tables)>,
    /// Sequences the executor must drop, sent with the next step.
    to_drop: Vec<RequestId>,
    next_step: u64,
    pub num_preemptions: u64,
    pub aborted: Vec<RequestOutput>,
    pub spec_proposed: u64,
    pub spec_accepted: u64,
}

impl Scheduler {
    pub fn new(cfg: SchedulerConfig, kv: KvCache) -> Self {
        Self {
            cfg,
            kv,
            waiting: VecDeque::new(),
            running: Vec::new(),
            inflight: VecDeque::new(),
            deferred_free: Vec::new(),
            to_drop: Vec::new(),
            next_step: 0,
            num_preemptions: 0,
            aborted: Vec::new(),
            spec_proposed: 0,
            spec_accepted: 0,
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
        let sampling = Sampling { temperature: p.temperature, top_k: p.top_k, top_p: p.top_p, seed: p.seed.unwrap_or(req.id) };
        self.waiting.push_back(Seq {
            id: req.id,
            epoch: 0,
            num_prompt: req.prompt.len(),
            tokens: req.prompt,
            num_scheduled: 0,
            inflight_samples: 0,
            inflight_drafts: 0,
            blocks: self.kv.empty_tables(),
            hash_start: match &req.cache_salt {
                Some(salt) => insystem_kvkey::salted(self.cfg.kv_root, salt),
                None => self.cfg.kv_root,
            },
            hashes: Vec::new(),
            params: req.params,
            sampling,
            known_to_executor: false,
            num_cached_tokens: 0,
            reported_cached: false,
        });
        Ok(())
    }

    pub fn abort(&mut self, id: RequestId) {
        let s = if let Some(i) = self.waiting.iter().position(|s| s.id == id) {
            self.waiting.remove(i)
        } else if let Some(i) = self.running.iter().position(|s| s.id == id) {
            Some(self.running.remove(i))
        } else {
            None
        };
        if let Some(mut s) = s {
            self.retire(&mut s);
            self.aborted.push(Self::finish_output(&s, FinishReason::Abort));
        }
    }

    fn finish_output(s: &Seq, r: FinishReason) -> RequestOutput {
        RequestOutput { id: s.id, new_tokens: vec![], logprobs: vec![], finished: Some(r), num_prompt_tokens: s.num_prompt, num_cached_tokens: s.num_cached_tokens }
    }

    pub fn num_waiting(&self) -> usize {
        self.waiting.len()
    }
    pub fn num_running(&self) -> usize {
        self.running.len()
    }
    pub fn num_inflight(&self) -> usize {
        self.inflight.len()
    }
    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty() || !self.inflight.is_empty()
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
            Some(&(step, _)) => self.deferred_free.push((step, blocks)),
            None => self.kv.release(&blocks),
        }
    }

    fn preempt_last(&mut self) {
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
            self.kv.register(&s.blocks, k, h);
        }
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

        let mut i = 0;
        while i < self.running.len() && budget > 0 {
            let s = &self.running[i];
            // With several decode steps in flight, scheduled positions run ahead of known tokens.
            let known_left = s.tokens.len().saturating_sub(s.num_scheduled);
            // A decode step feeds one token: the last known one, or the one an in-flight step
            // will sample.
            let (n, max_drafts) = if known_left > 1 {
                (known_left.min(budget), 0)
            } else if (known_left == 1 || s.num_scheduled < s.tokens.len() + s.inflight_samples)
                && s.min_generated() < s.params.max_tokens as usize
                && s.max_len() < self.cfg.max_model_len
            {
                let room = (s.params.max_tokens as usize - s.min_generated() - 1).min(self.cfg.max_model_len - s.max_len() - 1);
                let k = if s.params.temperature <= 0.0 { self.cfg.num_speculative_tokens.min(room).min(budget - 1) } else { 0 };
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
            for (t, new) in s.blocks.iter_mut().zip(&new_blocks) {
                t.extend_from_slice(new);
            }
            let samples = s.num_scheduled + n >= s.tokens.len();
            s.num_scheduled += n;
            s.inflight_samples += samples as usize;
            s.inflight_drafts += max_drafts;
            steps.push(SeqStep { id: s.id, num_tokens: n as u32, max_drafts: max_drafts as u32, new_blocks });
            record.push(Scheduled { id: s.id, epoch: s.epoch, max_drafts, samples });
            budget -= n + max_drafts;
            i += 1;
        }

        while !preempted && budget > 0 && self.running.len() < self.cfg.max_num_seqs && !self.waiting.is_empty() {
            let s = self.waiting.front_mut().unwrap();
            // A prefix hit never covers the last token: at least one is computed to sample from.
            let mut hashes = insystem_kvkey::block_hashes(s.hash_start, &s.tokens[..s.tokens.len() - 1], self.kv.block_size);
            let hit = self.kv.acquire_prefix(&hashes);
            hashes.truncate(hit[0].len());
            let cached = hit[0].len() * self.kv.block_size;
            let n = (s.tokens.len() - cached).min(budget);
            let need = (cached + n).div_ceil(self.kv.block_size) - hit[0].len();
            if !self.kv.can_allocate(need) {
                self.kv.release(&hit);
                break;
            }
            let mut s = self.waiting.pop_front().unwrap();
            if !s.reported_cached {
                s.num_cached_tokens = cached;
            }
            s.blocks = hit;
            for (t, new) in s.blocks.iter_mut().zip(self.kv.allocate(need).expect("checked")) {
                t.extend(new);
            }
            s.hashes = hashes;
            s.num_scheduled = cached + n;
            let samples = s.num_scheduled == s.tokens.len();
            s.inflight_samples = samples as usize;
            s.known_to_executor = true;
            new_seqs.push(NewSeq {
                id: s.id,
                tokens: s.tokens.clone(),
                num_prompt: s.num_prompt as u32,
                num_computed: cached as u32,
                blocks: s.blocks.clone(),
                sampling: s.sampling,
            });
            steps.push(SeqStep { id: s.id, num_tokens: n as u32, max_drafts: 0, new_blocks: self.kv.empty_tables() });
            record.push(Scheduled { id: s.id, epoch: s.epoch, max_drafts: 0, samples });
            self.running.push(s);
            budget -= n;
        }

        let step = self.next_step;
        if steps.is_empty() {
            return StepDelta { step, ..Default::default() };
        }
        self.next_step += 1;
        self.inflight.push_back((step, record));
        StepDelta { step, finished: std::mem::take(&mut self.to_drop), new_seqs, seqs: steps }
    }

    /// Applies the result of the oldest in-flight step.
    pub fn update(&mut self, res: &StepResult) -> anyhow::Result<Vec<RequestOutput>> {
        let (step, record) = self.inflight.pop_front().ok_or_else(|| anyhow::anyhow!("result for step {} with none in flight", res.step))?;
        anyhow::ensure!(res.step == step && res.seqs.len() == record.len(), "result for step {} ({} seqs), expected step {step} ({} seqs)", res.step, res.seqs.len(), record.len());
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
            for (&tok, &lp) in r.tokens.iter().zip(&r.logprobs) {
                s.tokens.push(tok);
                new_tokens.push(tok);
                new_logprobs.push(lp);
                let is_eos = self.cfg.eos_token_ids.contains(&tok);
                if (is_eos && !s.params.ignore_eos) || s.params.stop_token_ids.contains(&tok) {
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
            results.push(RequestOutput { id: s.id, new_tokens, logprobs: new_logprobs, finished, num_prompt_tokens: s.num_prompt, num_cached_tokens: cached });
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
    use crate::kvcache::{GroupSpec, KvKind};
    use crate::plan::Sampled;
    use crate::rows::Rows;

    fn sched(blocks: usize, budget: usize, k: usize) -> Scheduler {
        Scheduler::new(
            SchedulerConfig { max_num_seqs: 8, max_num_batched_tokens: budget, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: k, kv_root: insystem_kvkey::root("test") },
            KvCache::new(4, &[GroupSpec { kind: KvKind::Full, num_blocks: blocks }], true),
        )
    }

    fn req(id: u64, n: usize, max_tokens: u32) -> Request {
        Request { id, prompt: (1..=n as u32).collect(), cache_salt: None, params: SamplingParams { max_tokens, ignore_eos: true, ..Default::default() } }
    }

    /// A fake model whose next token is a fixed function of the current one, run through the
    /// same executor-side state as a real executor, with up to `depth` steps in flight.
    fn run(s: &mut Scheduler, depth: usize) -> Vec<RequestOutput> {
        let next = |t: u32| (t + 1) % 5 + 10;
        let mut rows = Rows::new(s.kv.block_size, s.kv.num_groups());
        let mut queue = VecDeque::new();
        let mut all = vec![];
        for _ in 0..10_000 {
            while queue.len() < depth {
                let d = s.schedule();
                if d.seqs.is_empty() {
                    break;
                }
                let plan = rows.apply(&d).unwrap();
                let mut sampled = vec![];
                for q in &plan.seqs {
                    for r in 0..q.n_sample {
                        let row = (q.q_start + q.q_len - q.n_sample + r) as usize;
                        sampled.push(Sampled { token: next(plan.token_ids[row]), logprob: 0.0 });
                    }
                }
                queue.push_back(rows.finish(&plan, &sampled).unwrap());
            }
            let Some(res) = queue.pop_front() else { break };
            all.extend(s.update(&res).unwrap());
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
        s.add(req(1, 20, 3)).unwrap();
        let outs = run(&mut s, 1);
        assert_eq!(tokens_of(&outs, 1).len(), 3);
        assert_eq!(outs.last().unwrap().finished, Some(FinishReason::Length));
        assert!(s.kv.all_free());
    }

    #[test]
    fn prefix_cache_hit_on_second_request() {
        let mut s = sched(64, 64, 0);
        s.add(req(1, 17, 1)).unwrap();
        run(&mut s, 1);
        s.add(req(2, 17, 1)).unwrap();
        let outs = run(&mut s, 1);
        assert_eq!(outs[0].num_cached_tokens, 16);
    }

    /// Pipelining and speculation change how work is batched, never the tokens.
    #[test]
    fn pipelined_and_speculative_match_plain() {
        let mut want = None;
        for depth in [1, 2, 3] {
            for k in [0, 4] {
                let mut s = sched(64, 64, k);
                for id in 1..=3 {
                    s.add(req(id, 5 + id as usize * 3, 30)).unwrap();
                }
                let outs = run(&mut s, depth);
                let got: Vec<Vec<u32>> = (1..=3).map(|id| tokens_of(&outs, id)).collect();
                assert!(got.iter().all(|t| t.len() == 30), "depth {depth} k {k}");
                if k > 0 {
                    assert!(s.spec_accepted > 30, "depth {depth}: accepted {}", s.spec_accepted);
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
            s.add(req(1, 9, 10)).unwrap();
            s.add(req(2, 9, 10)).unwrap();
            let outs = run(&mut s, depth);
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
        let mut r = req(1, 1, 50);
        r.params.stop_token_ids = vec![14];
        s.add(r).unwrap();
        let outs = run(&mut s, 2);
        assert_eq!(tokens_of(&outs, 1), vec![12, 13, 14]);
        assert_eq!(outs.last().unwrap().finished, Some(FinishReason::Stop));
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
                SchedulerConfig { max_num_seqs: 3, max_num_batched_tokens: 16, max_model_len: 1024, eos_token_ids: vec![0], num_speculative_tokens: 2, kv_root: insystem_kvkey::root("test") },
                KvCache::new(4, &groups(window_blocks), true),
            );
            for id in 1..=3 {
                s.add(req(id, 60, 40)).unwrap();
            }
            let outs = run(&mut s, depth);
            assert_eq!(s.num_preemptions, 0, "window blocks {window_blocks} depth {depth}");
            assert!(s.kv.all_free());
            let got: Vec<Vec<u32>> = (1..=3).map(|id| tokens_of(&outs, id)).collect();
            assert_eq!(*want.get_or_insert(got.clone()), got);
            // The same prompt again resumes from the cache in both groups.
            s.add(req(9, 60, 1)).unwrap();
            let outs = run(&mut s, depth);
            assert_eq!(outs[0].num_cached_tokens, 56);
        }
    }
}
