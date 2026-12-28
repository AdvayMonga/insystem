//! The workload an engine is serving, measured as it runs.
//!
//! The profile counts what happened over a window of steps: how long steps of each size took,
//! alone and beside prompt tokens, how requests arrived, and how often the n-gram drafter would
//! have been right. Draft hits are measured in the shadow, whether drafts are on or not. Nothing
//! here decides anything: the numbers are read by whoever chooses the engine's setup.

use serde::{Deserialize, Serialize};

use crate::rows::propose;

/// Longest draft the shadow measurement and the planner consider.
pub const MAX_DRAFTS: usize = 8;

/// Steps of up to `2^b` rows fall in bucket `b`.
const BUCKETS: usize = 16;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkloadProfile {
    /// Per bucket of rows computed: steps timed and their total time in seconds.
    pub step_count: Vec<u64>,
    pub step_seconds: Vec<f64>,
    /// Decode steps and the greedy sequences decoding in them, summed.
    pub decode_steps: u64,
    pub decode_seqs: u64,
    /// `draft_runs[r]`: shadow drafts whose first `r` tokens were right and no more.
    pub draft_runs: Vec<u64>,
    /// `draft_shapes[l * (MAX_DRAFTS + 1) + r]`: shadow drafts of `l` tokens whose first `r`
    /// were right and no more.
    #[serde(default)]
    pub draft_shapes: Vec<u64>,
    /// Per bucket of decode tokens: steps that only decoded, their total time and decode tokens.
    #[serde(default)]
    pub pure_count: Vec<u64>,
    #[serde(default)]
    pub pure_seconds: Vec<f64>,
    #[serde(default)]
    pub pure_rows: Vec<u64>,
    /// Steps that computed prompt tokens, at `prompt_cell(decode, tokens)`: their count, total
    /// time and prompt tokens.
    #[serde(default)]
    pub prompt_count: Vec<u64>,
    #[serde(default)]
    pub prompt_seconds: Vec<f64>,
    #[serde(default)]
    pub prompt_tokens: Vec<u64>,
    /// Steps scheduled with sequences decoding: their decode rows, the requests they admitted,
    /// the prompt tokens of those, and how many also carried a prompt already under way.
    #[serde(default)]
    pub schedules: u64,
    #[serde(default)]
    pub decode_rows: u64,
    #[serde(default)]
    pub admitted: u64,
    #[serde(default)]
    pub admitted_tokens: u64,
    #[serde(default)]
    pub continuing: u64,
}

/// Rows the largest step of bucket `b` has.
pub fn bucket_rows(b: usize) -> usize {
    1 << b
}

/// Decode sizes the prompt steps are kept apart by: none, then each bucket of decode tokens.
pub const PROMPT_DECODES: usize = BUCKETS + 1;
/// Buckets of prompt tokens the prompt steps are kept apart by.
pub const PROMPT_BUCKETS: usize = BUCKETS;

/// Where a step of `decode` decode tokens and `tokens` prompt tokens is counted.
pub fn prompt_cell(decode: usize, tokens: usize) -> usize {
    let d = if decode == 0 { 0 } else { bucket(decode).min(BUCKETS - 1) + 1 };
    d * PROMPT_BUCKETS + bucket(tokens).min(PROMPT_BUCKETS - 1)
}

fn bucket(rows: usize) -> usize {
    (usize::BITS - rows.max(1).saturating_sub(1).leading_zeros()) as usize
}

impl WorkloadProfile {
    pub fn new() -> Self {
        Self {
            step_count: vec![0; BUCKETS],
            step_seconds: vec![0.0; BUCKETS],
            decode_steps: 0,
            decode_seqs: 0,
            draft_runs: vec![0; MAX_DRAFTS + 1],
            draft_shapes: vec![0; (MAX_DRAFTS + 1) * (MAX_DRAFTS + 1)],
            pure_count: vec![0; BUCKETS],
            pure_seconds: vec![0.0; BUCKETS],
            pure_rows: vec![0; BUCKETS],
            prompt_count: vec![0; PROMPT_DECODES * PROMPT_BUCKETS],
            prompt_seconds: vec![0.0; PROMPT_DECODES * PROMPT_BUCKETS],
            prompt_tokens: vec![0; PROMPT_DECODES * PROMPT_BUCKETS],
            schedules: 0,
            decode_rows: 0,
            admitted: 0,
            admitted_tokens: 0,
            continuing: 0,
        }
    }

    /// A step of `rows` rows that took `seconds`.
    pub fn record_step(&mut self, rows: usize, seconds: f64) {
        let b = bucket(rows).min(BUCKETS - 1);
        self.step_count[b] += 1;
        self.step_seconds[b] += seconds;
    }

    /// A step of `decode` decode tokens (one per row, and its drafts) and `prefill_tokens` prompt
    /// tokens that took `seconds`.
    pub fn record_shape(&mut self, decode: usize, prefill_tokens: usize, seconds: f64) {
        if prefill_tokens > 0 {
            let cells = PROMPT_DECODES * PROMPT_BUCKETS;
            if self.prompt_count.len() < cells {
                self.prompt_count.resize(cells, 0);
                self.prompt_seconds.resize(cells, 0.0);
                self.prompt_tokens.resize(cells, 0);
            }
            let c = prompt_cell(decode, prefill_tokens);
            self.prompt_count[c] += 1;
            self.prompt_seconds[c] += seconds;
            self.prompt_tokens[c] += prefill_tokens as u64;
            return;
        }
        if decode == 0 {
            return;
        }
        let b = bucket(decode).min(BUCKETS - 1);
        self.pure_count[b] += 1;
        self.pure_seconds[b] += seconds;
        if self.pure_rows.len() < BUCKETS {
            self.pure_rows.resize(BUCKETS, 0);
        }
        self.pure_rows[b] += decode as u64;
    }

    /// A step scheduled with `decode` rows that admitted `admitted` requests computing `tokens`
    /// prompt tokens; `continuing` when it also carried a prompt already under way.
    pub fn record_schedule(&mut self, decode: usize, admitted: usize, tokens: usize, continuing: bool) {
        self.schedules += 1;
        self.decode_rows += decode as u64;
        self.admitted += admitted as u64;
        self.admitted_tokens += tokens as u64;
        self.continuing += continuing as u64;
    }

    /// A decode step with `seqs` greedy sequences that may take drafts.
    pub fn record_decode(&mut self, seqs: usize) {
        self.decode_steps += 1;
        self.decode_seqs += seqs as u64;
    }

    /// Measures the drafter in the shadow at the end of `tokens`: what it would have drafted
    /// `MAX_DRAFTS` tokens ago, against the tokens that came.
    pub fn record_draft(&mut self, tokens: &[u32]) {
        let n = tokens.len();
        if n < MAX_DRAFTS + 4 {
            return;
        }
        let (before, after) = tokens.split_at(n - MAX_DRAFTS);
        let draft = propose(before, MAX_DRAFTS);
        let run = draft.iter().zip(after).take_while(|(a, b)| a == b).count();
        self.draft_runs[run] += 1;
        if self.draft_shapes.len() < (MAX_DRAFTS + 1) * (MAX_DRAFTS + 1) {
            self.draft_shapes.resize((MAX_DRAFTS + 1) * (MAX_DRAFTS + 1), 0);
        }
        self.draft_shapes[draft.len() * (MAX_DRAFTS + 1) + run] += 1;
    }

    /// Adds what `other` counted.
    pub fn add(&mut self, other: &WorkloadProfile) {
        fn each<T: Copy + std::ops::AddAssign>(a: &mut [T], b: &[T]) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += *y;
            }
        }
        each(&mut self.step_count, &other.step_count);
        each(&mut self.step_seconds, &other.step_seconds);
        each(&mut self.draft_runs, &other.draft_runs);
        if self.draft_shapes.len() < other.draft_shapes.len() {
            self.draft_shapes.resize(other.draft_shapes.len(), 0);
        }
        each(&mut self.draft_shapes, &other.draft_shapes);
        each(&mut self.pure_count, &other.pure_count);
        each(&mut self.pure_seconds, &other.pure_seconds);
        for (mine, theirs) in [(&mut self.pure_rows, &other.pure_rows), (&mut self.prompt_count, &other.prompt_count), (&mut self.prompt_tokens, &other.prompt_tokens)] {
            if mine.len() < theirs.len() {
                mine.resize(theirs.len(), 0);
            }
            each(mine, theirs);
        }
        if self.prompt_seconds.len() < other.prompt_seconds.len() {
            self.prompt_seconds.resize(other.prompt_seconds.len(), 0.0);
        }
        each(&mut self.prompt_seconds, &other.prompt_seconds);
        self.decode_steps += other.decode_steps;
        self.decode_seqs += other.decode_seqs;
        self.schedules += other.schedules;
        self.decode_rows += other.decode_rows;
        self.admitted += other.admitted;
        self.admitted_tokens += other.admitted_tokens;
        self.continuing += other.continuing;
    }

    pub fn draft_samples(&self) -> u64 {
        self.draft_runs.iter().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets() {
        assert_eq!([1, 2, 3, 4, 5, 8, 9].map(bucket), [0, 1, 2, 2, 3, 3, 4]);
    }

    #[test]
    fn steps_are_counted_by_decode_rows_alone_and_beside_prompt_tokens() {
        let mut p = WorkloadProfile::new();
        p.record_shape(64, 0, 0.010);
        p.record_shape(60, 0, 0.012);
        p.record_shape(64, 100, 0.030);
        p.record_shape(0, 512, 0.040);
        assert_eq!(p.pure_count[6], 2);
        assert!((p.pure_seconds[6] - 0.022).abs() < 1e-12);
        let (beside, alone) = (prompt_cell(64, 100), prompt_cell(0, 512));
        assert_eq!((p.prompt_count[beside], p.prompt_tokens[beside], p.prompt_seconds[beside]), (1, 100, 0.030));
        assert_eq!((p.prompt_count[alone], p.prompt_tokens[alone], p.prompt_seconds[alone]), (1, 512, 0.040));
        let mut sum = WorkloadProfile::default();
        sum.add(&p);
        sum.add(&p);
        assert_eq!((sum.prompt_count[alone], sum.prompt_tokens[alone], sum.prompt_seconds[alone]), (2, 1024, 0.080));
        p.record_schedule(64, 2, 30, true);
        assert_eq!((p.schedules, p.decode_rows, p.admitted, p.admitted_tokens, p.continuing), (1, 64, 2, 30, 1));
        // A repeating text is drafted right.
        let toks: Vec<u32> = (0..400).map(|i| i % 37).collect();
        for n in 20..toks.len() {
            p.record_draft(&toks[..n]);
        }
        assert!(p.draft_runs[MAX_DRAFTS] > 300);
    }
}
