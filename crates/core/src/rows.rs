//! An executor's sequence state, shared by every executor.
//!
//! [`Rows::apply`] takes a [`StepDelta`] and returns the step's [`BatchPlan`]; the executor runs
//! it and hands the sampled rows to [`Rows::finish`], which accepts drafts, advances each
//! sequence and returns the [`StepResult`]. Drafts are proposed here by n-gram lookup: what
//! followed the most recent earlier occurrence of the sequence's last 3 (else 2) tokens.
//!
//! A step may be applied before the previous one finishes. A sampled row without drafts then
//! holds a placeholder for the token it will sample, and the next step that feeds it lists it in
//! [`BatchPlan::fills`] for the executor to copy from the previous step's samples. A row sampled
//! with drafts is unsettled until its step finishes: [`Rows::ready`] is false for a step that
//! feeds it.

use std::collections::HashMap;

use anyhow::{bail, ensure, Context};

use crate::kvcache::Tables;
use crate::plan::{BatchPlan, Fill, Sampled, SamplerSpec, SeqSlice};
use crate::request::RequestId;
use crate::step::{Sampling, SeqResult, StepDelta, StepResult};

struct Row {
    tokens: Vec<u32>,
    num_prompt: usize,
    /// Leading tokens whose KV is in the cache.
    num_computed: usize,
    blocks: Tables,
    sampling: Sampling,
    /// Drafts fed this step.
    drafts: Vec<u32>,
    /// Placeholder tokens: the step and sampled row that will produce each, and its position.
    pending: Vec<(u64, u32, usize)>,
    /// The step that sampled this row with drafts, until it finishes.
    unsettled: Option<u64>,
}

/// The token id a placeholder holds until its step finishes.
pub const PLACEHOLDER: u32 = u32::MAX;

pub struct Rows {
    block_size: usize,
    num_groups: usize,
    /// Tokens the executor's buffers hold for one step; drafts are cut to fit.
    pub max_step_tokens: usize,
    rows: HashMap<RequestId, Row>,
    /// Drafts for a row asked for up to this many, in place of the n-gram drafter's.
    pub drafter: Option<Box<dyn FnMut(usize) -> Vec<u32> + Send>>,
}

/// Seed of one draw: depends only on the sequence's seed and the output position.
fn draw_seed(seed: u64, position: usize) -> u64 {
    mix64(seed ^ mix64(position as u64 + 1))
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Up to `k` tokens that followed the most recent earlier occurrence of the last 3 (else 2)
/// tokens, looking back at most 4096 tokens.
pub fn propose(tokens: &[u32], k: usize) -> Vec<u32> {
    let len = tokens.len();
    let lo = len.saturating_sub(4096);
    for n in [3usize, 2] {
        if len <= n {
            continue;
        }
        let suffix = &tokens[len - n..];
        let mut i = len - n;
        while i > lo {
            i -= 1;
            if &tokens[i..i + n] == suffix {
                let end = (i + n + k).min(len);
                if end > i + n {
                    return tokens[i + n..end].to_vec();
                }
            }
        }
    }
    Vec::new()
}

impl Rows {
    pub fn new(block_size: usize, num_groups: usize) -> Self {
        Self { block_size, num_groups, max_step_tokens: usize::MAX, rows: HashMap::new(), drafter: None }
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Whether `d` can be applied now: false while a sequence it feeds waits for a step with
    /// drafts, or asks for drafts while its last token is a placeholder.
    pub fn ready(&self, d: &StepDelta) -> bool {
        d.seqs.iter().all(|s| self.rows.get(&s.id).is_none_or(|r| r.unsettled.is_none() && (s.max_drafts == 0 || r.pending.is_empty())))
    }

    pub fn apply(&mut self, d: &StepDelta) -> anyhow::Result<BatchPlan> {
        for id in &d.finished {
            self.rows.remove(id);
        }
        for n in &d.new_seqs {
            ensure!(n.num_computed as usize <= n.tokens.len(), "seq {}: computed {} of {} tokens", n.id, n.num_computed, n.tokens.len());
            ensure!(n.blocks.len() == self.num_groups, "seq {}: {} block tables for {} KV groups", n.id, n.blocks.len(), self.num_groups);
            let row = Row { tokens: n.tokens.clone(), num_prompt: n.num_prompt as usize, num_computed: n.num_computed as usize, blocks: n.blocks.clone(), sampling: n.sampling, drafts: Vec::new(), pending: Vec::new(), unsettled: None };
            if self.rows.insert(n.id, row).is_some() {
                bail!("seq {} added twice", n.id);
            }
        }
        let bs = self.block_size;
        let g = self.num_groups;
        let mut plan = BatchPlan { step: d.step, slot_mapping: vec![Vec::new(); g], block_tables: vec![Vec::new(); g], ..Default::default() };
        let mut sampled_rows = 0u32;
        // The scheduler charges a drafting row less than its most drafts; the buffers bound them.
        let mut spare = self.max_step_tokens.saturating_sub(d.seqs.iter().map(|s| s.num_tokens as usize).sum());
        for s in &d.seqs {
            let row = self.rows.get_mut(&s.id).with_context(|| format!("seq {} is not known to the executor", s.id))?;
            ensure!(row.unsettled.is_none(), "seq {}: step {:?} with drafts has not finished", s.id, row.unsettled);
            ensure!(s.new_blocks.len() == g, "seq {}: new blocks for {} of {g} KV groups", s.id, s.new_blocks.len());
            for (t, new) in row.blocks.iter_mut().zip(&s.new_blocks) {
                t.extend_from_slice(new);
            }
            let start = row.num_computed;
            let n = s.num_tokens as usize;
            ensure!(n > 0 && start + n <= row.tokens.len(), "seq {}: {n} tokens from {start} of {}", s.id, row.tokens.len());
            let reaches_end = start + n == row.tokens.len();
            row.drafts = if reaches_end && s.max_drafts > 0 && row.sampling.temperature <= 0.0 && row.pending.is_empty() {
                let most = (s.max_drafts as usize).min(spare);
                match &mut self.drafter {
                    Some(draft) => draft(most),
                    None => propose(&row.tokens, most),
                }
            } else {
                Vec::new()
            };
            spare -= row.drafts.len();
            let q = n + row.drafts.len();
            ensure!(row.blocks.iter().all(|t| (start + q).div_ceil(bs) <= t.len()), "seq {}: {} positions need more blocks", s.id, start + q);
            let q_start = plan.token_ids.len() as u32;
            for &(step, srow, pos) in &row.pending {
                if (start..start + n).contains(&pos) {
                    plan.fills.push(Fill { token: q_start + (pos - start) as u32, step, row: srow });
                }
            }
            plan.token_ids.extend_from_slice(&row.tokens[start..start + n]);
            plan.token_ids.extend_from_slice(&row.drafts);
            plan.positions.extend((start..start + q).map(|p| p as u32));
            let n_blocks = (start + q).div_ceil(bs);
            let bt_start = plan.block_tables[0].len() as u32;
            for (grp, t) in row.blocks.iter().enumerate() {
                plan.slot_mapping[grp].extend((start..start + q).map(|p| t[p / bs] * bs as u32 + (p % bs) as u32));
                plan.block_tables[grp].extend_from_slice(&t[..n_blocks]);
            }
            let sample = reaches_end.then(|| {
                let sp = row.sampling;
                SamplerSpec { temperature: sp.temperature, top_k: sp.top_k, top_p: sp.top_p, rng_seed: draw_seed(sp.seed, row.tokens.len() - row.num_prompt), top_logprobs: sp.top_logprobs }
            });
            if n > 1 {
                plan.num_prefill_tokens += n as u32;
            }
            let n_sample = if reaches_end { 1 + row.drafts.len() as u32 } else { 0 };
            if !reaches_end {
                row.num_computed += n;
            } else if row.drafts.is_empty() {
                row.tokens.push(PLACEHOLDER);
                row.pending.push((d.step, sampled_rows, row.tokens.len() - 1));
                row.num_computed = row.tokens.len() - 1;
            } else {
                row.unsettled = Some(d.step);
            }
            sampled_rows += n_sample;
            plan.seqs.push(SeqSlice {
                seq_id: s.id,
                q_start,
                q_len: q as u32,
                ctx_len: (start + q) as u32,
                bt_start,
                bt_len: n_blocks as u32,
                sample,
                n_sample,
                mask: if reaches_end { s.mask.clone() } else { None },
            });
        }
        Ok(plan)
    }

    /// `sampled` has `n_sample` entries per sampling sequence of `plan`, in plan order. Steps
    /// finish in the order they were applied.
    pub fn finish(&mut self, plan: &BatchPlan, sampled: &[Sampled]) -> anyhow::Result<StepResult> {
        ensure!(sampled.len() == plan.num_sampled(), "{} samples for {} sampling rows", sampled.len(), plan.num_sampled());
        let mut next = sampled.iter();
        let mut out = StepResult { step: plan.step, seqs: Vec::with_capacity(plan.seqs.len()), ..Default::default() };
        for s in &plan.seqs {
            let mut r = SeqResult { id: s.seq_id, ..Default::default() };
            if s.sample.is_none() {
                out.seqs.push(r);
                continue;
            }
            let samples: Vec<&Sampled> = next.by_ref().take(s.n_sample as usize).collect();
            // A sequence dropped by a later step still reports what this one sampled.
            let row = self.rows.get_mut(&s.seq_id);
            let drafts = match &row {
                Some(row) if row.unsettled == Some(plan.step) => row.drafts.clone(),
                _ => Vec::new(),
            };
            r.num_drafts = drafts.len() as u32;
            // The first sample follows the input; each further one counts only while the draft
            // before it was the token actually sampled there.
            for (i, smp) in samples.into_iter().enumerate() {
                if r.tokens.len() == i && (i == 0 || drafts.get(i - 1) == Some(&r.tokens[i - 1])) {
                    r.tokens.push(smp.token);
                    r.logprobs.push(smp.logprob);
                    if !smp.top.is_empty() {
                        r.top_logprobs.push(smp.top.clone());
                    }
                }
            }
            if let Some(row) = row {
                if row.unsettled == Some(plan.step) {
                    row.unsettled = None;
                    row.drafts.clear();
                    row.tokens.extend_from_slice(&r.tokens);
                    row.num_computed = row.tokens.len() - 1;
                } else if let Some(k) = row.pending.iter().position(|p| p.0 == plan.step) {
                    // Absent when the sequence was dropped and added again since.
                    let (_, _, pos) = row.pending.remove(k);
                    row.tokens[pos] = r.tokens[0];
                }
            }
            out.seqs.push(r);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step::{NewSeq, SeqStep};

    fn greedy() -> Sampling {
        Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, seed: 1, top_logprobs: 0 }
    }

    #[test]
    fn prefill_chunks_then_decode_with_drafts() {
        let mut rows = Rows::new(4, 1);
        let tokens = vec![5, 6, 7, 5, 6, 7, 5, 6];
        let d = StepDelta {
            step: 0,
            new_seqs: vec![NewSeq { id: 1, tokens: tokens.clone(), num_prompt: 8, num_computed: 0, blocks: vec![vec![3]], sampling: greedy() }],
            seqs: vec![SeqStep { id: 1, num_tokens: 4, max_drafts: 0, new_blocks: vec![vec![]], mask: None }],
            ..Default::default()
        };
        let p = rows.apply(&d).unwrap();
        assert_eq!(p.slot_mapping, vec![vec![12, 13, 14, 15]]);
        assert_eq!(rows.finish(&p, &[]).unwrap().seqs[0].tokens, Vec::<u32>::new());

        // The last chunk reaches the end of the input and is sampled; the last 3 tokens "7 5 6"
        // occurred before, followed by "7 5", which become the drafts.
        let d = StepDelta { step: 1, seqs: vec![SeqStep { id: 1, num_tokens: 4, max_drafts: 2, new_blocks: vec![vec![9, 2]], mask: None }], ..Default::default() };
        let p = rows.apply(&d).unwrap();
        assert_eq!(p.token_ids, vec![6, 7, 5, 6, 7, 5]);
        assert_eq!(p.seqs[0].n_sample, 3);
        let smp = |t| Sampled { token: t, logprob: -0.5, top: vec![] };
        let r = rows.finish(&p, &[smp(7), smp(9), smp(4)]).unwrap();
        assert_eq!(r.seqs[0].tokens, vec![7, 9]);
        assert_eq!(r.seqs[0].num_drafts, 2);
        // One draft accepted: 9 positions computed, 10 tokens known.
        let d = StepDelta { step: 2, seqs: vec![SeqStep { id: 1, num_tokens: 1, max_drafts: 0, new_blocks: vec![vec![]], mask: None }], ..Default::default() };
        let p = rows.apply(&d).unwrap();
        assert_eq!((p.token_ids.clone(), p.positions.clone()), (vec![9], vec![9]));
    }

    #[test]
    fn a_sequence_dropped_with_drafts_in_flight_reports_its_first_sample() {
        let mut rows = Rows::new(4, 1);
        let d = StepDelta {
            step: 0,
            new_seqs: vec![NewSeq { id: 1, tokens: vec![5, 6, 7, 5, 6, 7, 5, 6], num_prompt: 8, num_computed: 4, blocks: vec![vec![3, 9, 2]], sampling: greedy() }],
            seqs: vec![SeqStep { id: 1, num_tokens: 4, max_drafts: 2, new_blocks: vec![vec![]], mask: None }],
            ..Default::default()
        };
        let p = rows.apply(&d).unwrap();
        assert_eq!(p.seqs[0].n_sample, 3);
        rows.apply(&StepDelta { step: 1, finished: vec![1], ..Default::default() }).unwrap();
        let smp = |t| Sampled { token: t, logprob: -0.5, top: vec![] };
        assert_eq!(rows.finish(&p, &[smp(7), smp(5), smp(6)]).unwrap().seqs[0].tokens, vec![7]);
    }

    #[test]
    fn drafts_are_cut_to_the_step_buffers() {
        let mut rows = Rows::new(4, 1);
        rows.max_step_tokens = 5;
        let d = StepDelta {
            step: 0,
            new_seqs: vec![NewSeq { id: 1, tokens: vec![5, 6, 7, 5, 6, 7, 5, 6], num_prompt: 8, num_computed: 4, blocks: vec![vec![3, 9, 2]], sampling: greedy() }],
            seqs: vec![SeqStep { id: 1, num_tokens: 4, max_drafts: 2, new_blocks: vec![vec![]], mask: None }],
            ..Default::default()
        };
        // Two drafts are on offer ("7 5"); four tokens leave room for one.
        assert_eq!(rows.apply(&d).unwrap().token_ids, vec![6, 7, 5, 6, 7]);
    }

    #[test]
    fn rejects_unknown_and_overrun() {
        let mut rows = Rows::new(4, 1);
        let d = StepDelta { step: 0, seqs: vec![SeqStep { id: 7, num_tokens: 1, max_drafts: 0, new_blocks: vec![vec![]], mask: None }], ..Default::default() };
        assert!(rows.apply(&d).is_err());
        let d = StepDelta {
            step: 0,
            new_seqs: vec![NewSeq { id: 1, tokens: vec![1, 2], num_prompt: 2, num_computed: 0, blocks: vec![vec![0]], sampling: greedy() }],
            seqs: vec![SeqStep { id: 1, num_tokens: 3, max_drafts: 0, new_blocks: vec![vec![]], mask: None }],
            ..Default::default()
        };
        assert!(rows.apply(&d).is_err());
    }
}
