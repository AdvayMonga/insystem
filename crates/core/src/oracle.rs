//! An executor that proves a stream of steps is one a real executor would answer rightly.
//!
//! It computes nothing: its model's next token is a fixed function of the current one. What it
//! keeps is what each KV slot holds, as a digest of every token up to that position, and each
//! step it checks that every position a sequence reads holds that sequence's own digest there.
//! A step that reads a block another prefix wrote, a block written twice, a block outside the
//! cache, or a store over its capacity is an error that names the sequence and position.

use std::collections::{HashMap, HashSet, VecDeque};

use anyhow::{ensure, Context};
use insystem_kvkey::BlockHash;

use crate::blockstore::BlockStore;
use crate::kvcache::KvKind;
use crate::plan::{BatchPlan, Sampled, SamplerSpec};
use crate::request::RequestId;
use crate::rows::{Rows, PLACEHOLDER};
use crate::step::{CacheSpec, Executor, StepDelta, StepResult};

/// What a slot holds before anything is written to it.
const EMPTY: u64 = u64::MAX;

/// The digest of a position: the digest before it and its token.
fn chain(before: u64, token: u32) -> u64 {
    let mut x = before ^ (token as u64).wrapping_mul(0x9e3779b97f4a7c15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    (x ^ (x >> 31)) & (u64::MAX >> 1)
}

/// The oracle's model: the token after `token`, among those `mask` allows.
pub fn next_token(token: u32, sampler: &SamplerSpec, mask: Option<&[u32]>) -> u32 {
    let drawn = if sampler.temperature > 0.0 { (sampler.rng_seed % 3) as u32 } else { 0 };
    let t = (token.wrapping_add(1 + drawn)) % 5 + 10;
    let Some(mask) = mask else { return t };
    let allowed = |t: u32| mask.get(t as usize / 32).is_some_and(|w| w >> (t % 32) & 1 == 1);
    if allowed(t) {
        return t;
    }
    let all: Vec<u32> = (0..mask.len() as u32 * 32).filter(|&t| allowed(t)).collect();
    if all.is_empty() { t } else { all[t as usize % all.len()] }
}

pub struct Oracle {
    spec: CacheSpec,
    rows: Rows,
    /// Per group, the digests in each block's slots.
    pub cache: Vec<HashMap<u32, Vec<u64>>>,
    pub store: HashMap<(BlockHash, u32), Vec<u64>>,
    pub disk: HashMap<(BlockHash, u32), Vec<u64>>,
    /// Every token of each live sequence that a finished step returned.
    hist: HashMap<RequestId, Vec<u32>>,
    /// Tokens run steps sampled that have not been returned yet.
    ahead: HashMap<RequestId, Vec<u32>>,
    /// Times each sequence was introduced.
    epoch: HashMap<RequestId, u64>,
    /// Most sequences the executor may hold.
    pub max_rows: Option<usize>,
    /// Every load fails.
    pub fail_loads: bool,
    /// One load in four fails, drawn from this seed.
    pub faults: Option<u64>,
    pub num_loads: usize,
    /// Steps run but not finished: plan, samples, failed loads, each sequence's epoch.
    queue: VecDeque<(BatchPlan, Vec<Sampled>, Vec<RequestId>, Vec<u64>)>,
    done: VecDeque<StepResult>,
    /// The last run step and what it sampled.
    last: Option<(u64, Vec<u32>)>,
    pub num_fills: usize,
}

impl Oracle {
    pub fn new(spec: CacheSpec) -> Self {
        let groups = spec.groups.len();
        Self {
            rows: Rows::new(spec.block_size, groups),
            cache: vec![HashMap::new(); groups],
            store: HashMap::new(),
            disk: HashMap::new(),
            hist: HashMap::new(),
            ahead: HashMap::new(),
            epoch: HashMap::new(),
            max_rows: None,
            fail_loads: false,
            faults: None,
            num_loads: 0,
            queue: VecDeque::new(),
            done: VecDeque::new(),
            last: None,
            num_fills: 0,
            spec,
        }
    }

    /// Sequences the executor holds.
    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    fn load_fails(&mut self) -> bool {
        if self.fail_loads {
            return true;
        }
        let Some(seed) = &mut self.faults else { return false };
        *seed = chain(*seed, 1);
        seed.is_multiple_of(4)
    }

    fn entries(tier: &HashMap<(BlockHash, u32), Vec<u64>>) -> usize {
        tier.keys().map(|k| k.0).collect::<HashSet<_>>().len()
    }

    /// Runs `d` now, as a device runs steps in order; its result comes from `finish_next`.
    pub fn run(&mut self, d: &StepDelta) -> anyhow::Result<()> {
        if !self.rows.ready(d) {
            while let Some(x) = self.queue.pop_front() {
                let r = self.finish(x)?;
                self.done.push_back(r);
            }
        }
        let step = d.step;
        let bs = self.spec.block_size;
        for h in &d.evicts {
            self.store.retain(|(k, _), _| k != h);
            self.disk.retain(|(k, _), _| k != h);
        }
        for h in &d.spills {
            let moved: Vec<_> = self.store.keys().filter(|(k, _)| k == h).copied().collect();
            ensure!(!moved.is_empty() || d.saves.iter().any(|c| c.hash == *h), "step {step}: spill of an entry not in memory");
            for k in moved {
                let v = self.store.remove(&k).expect("listed");
                self.disk.insert(k, v);
            }
        }
        for c in &d.saves {
            let v = self.cache.get(c.group as usize).and_then(|g| g.get(&c.block)).with_context(|| format!("step {step}: save of group {} block {}, which was never written", c.group, c.block))?.clone();
            if d.spills.contains(&c.hash) {
                self.disk.insert((c.hash, c.group), v);
                continue;
            }
            let back: Vec<_> = self.disk.keys().filter(|(k, _)| *k == c.hash).copied().collect();
            for k in back {
                let v = self.disk.remove(&k).expect("listed");
                self.store.insert(k, v);
            }
            self.store.insert((c.hash, c.group), v);
        }
        ensure!(Self::entries(&self.store) <= self.spec.store_blocks, "step {step}: {} entries in a store of {}", Self::entries(&self.store), self.spec.store_blocks);
        ensure!(Self::entries(&self.disk) <= self.spec.disk_blocks, "step {step}: {} entries on a disk of {}", Self::entries(&self.disk), self.spec.disk_blocks);
        let mut failed = Vec::new();
        for l in &d.loads {
            self.num_loads += 1;
            let k = (l.copy.hash, l.copy.group);
            ensure!((l.copy.block as usize) < self.spec.groups[l.copy.group as usize].num_blocks, "step {step}: load into block {} outside group {}", l.copy.block, l.copy.group);
            let fails = self.load_fails();
            match self.store.get(&k).or_else(|| self.disk.get(&k)) {
                Some(v) if !fails => {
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
            *self.epoch.entry(n.id).or_default() += 1;
        }
        let mut plan = self.rows.apply(d)?;
        ensure!(self.max_rows.is_none_or(|m| self.rows.len() <= m), "step {step}: the executor holds {} sequences", self.rows.len());
        self.num_fills += plan.fills.len();
        for f in &plan.fills {
            let (last, toks) = self.last.as_ref().context("fill with no step run")?;
            ensure!(*last == f.step, "step {step}: fill from step {}, not the last run", f.step);
            plan.token_ids[f.token as usize] = toks[f.row as usize];
        }
        ensure!(!plan.token_ids.contains(&PLACEHOLDER), "step {step}: a token no step has sampled");

        // Each sequence's digests up to the end of what this step computes for it.
        let mut digests = Vec::with_capacity(plan.seqs.len());
        for q in &plan.seqs {
            let known: Vec<u32> = self.hist[&q.seq_id].iter().chain(self.ahead.get(&q.seq_id).into_iter().flatten()).copied().collect();
            let first = (q.ctx_len - q.q_len) as usize;
            let mut at = 0;
            digests.push(
                (0..q.ctx_len as usize)
                    .map(|p| {
                        at = chain(at, if p < known.len() { known[p] } else { plan.token_ids[q.q_start as usize + p - first] });
                        at
                    })
                    .collect::<Vec<u64>>(),
            );
        }
        for (g, slots) in plan.slot_mapping.iter().enumerate() {
            let blocks = self.spec.groups[g].num_blocks;
            let mut written = HashSet::new();
            for (q, want) in plan.seqs.iter().zip(&digests) {
                for r in q.q_start..q.q_start + q.q_len {
                    let slot = slots[r as usize] as usize;
                    ensure!(slot / bs < blocks, "step {step}: seq {} writes block {} outside group {g}", q.seq_id, slot / bs);
                    ensure!(written.insert(slot), "step {step}: seq {} writes group {g} slot {slot}, written already this step", q.seq_id);
                    self.cache[g].entry((slot / bs) as u32).or_insert_with(|| vec![EMPTY; bs])[slot % bs] = want[(q.ctx_len - q.q_len + r - q.q_start) as usize];
                }
            }
        }
        for (q, want) in plan.seqs.iter().zip(&digests) {
            let first = (q.ctx_len - q.q_len) as usize;
            for (g, group) in self.spec.groups.iter().enumerate() {
                let lo = match group.kind {
                    KvKind::Full => 0,
                    KvKind::Window(w) => (first + 1).saturating_sub(w),
                };
                let table = plan.block_table(g, q);
                for p in lo..q.ctx_len as usize {
                    let got = self.cache[g].get(&table[p / bs]).map(|b| b[p % bs]);
                    ensure!(got == Some(want[p]), "step {step}: seq {} group {g} position {p} (block {}) holds another context", q.seq_id, table[p / bs]);
                }
            }
        }
        let mut sampled = vec![];
        for q in &plan.seqs {
            let Some(sampler) = &q.sample else { continue };
            for r in 0..q.n_sample {
                let row = (q.q_start + q.q_len - q.n_sample + r) as usize;
                sampled.push(Sampled { token: next_token(plan.token_ids[row], sampler, q.mask.as_deref()), logprob: 0.0, top: vec![] });
            }
            if q.n_sample == 1 {
                self.ahead.entry(q.seq_id).or_default().push(sampled.last().expect("pushed").token);
            }
        }
        self.last = Some((plan.step, sampled.iter().map(|x| x.token).collect()));
        failed.dedup();
        let epochs = plan.seqs.iter().map(|q| self.epoch[&q.seq_id]).collect();
        self.queue.push_back((plan, sampled, failed, epochs));
        Ok(())
    }

    fn finish(&mut self, (plan, sampled, failed, epochs): (BatchPlan, Vec<Sampled>, Vec<RequestId>, Vec<u64>)) -> anyhow::Result<StepResult> {
        let mut res = self.rows.finish(&plan, &sampled)?;
        for ((r, q), epoch) in res.seqs.iter().zip(&plan.seqs).zip(epochs) {
            // A sequence dropped and introduced again since keeps nothing of this step.
            if self.epoch.get(&r.id) != Some(&epoch) {
                continue;
            }
            if let Some(h) = self.hist.get_mut(&r.id) {
                h.extend(&r.tokens);
                if q.n_sample == 1 {
                    self.ahead.get_mut(&r.id).context("a sampled token of no sequence")?.remove(0);
                }
            }
        }
        res.failed_loads = failed;
        Ok(res)
    }

    /// The result of the oldest run step not returned yet.
    pub fn finish_next(&mut self) -> anyhow::Result<StepResult> {
        if let Some(r) = self.done.pop_front() {
            return Ok(r);
        }
        let x = self.queue.pop_front().context("wait with no step submitted")?;
        self.finish(x)
    }
}

impl Executor for Oracle {
    fn cache_spec(&self) -> CacheSpec {
        self.spec.clone()
    }

    fn submit(&mut self, delta: StepDelta) -> anyhow::Result<()> {
        self.run(&delta)
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        self.finish_next()
    }

    /// The oracle keeps digests, not KV bytes.
    fn store(&self) -> Option<&dyn BlockStore> {
        None
    }

    fn store_mut(&mut self) -> Option<&mut dyn BlockStore> {
        None
    }
}
