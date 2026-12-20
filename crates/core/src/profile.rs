//! The workload an engine is serving, measured as it runs, and the plan chosen for it.
//!
//! The profile keeps what the plan's choices depend on: how long a step of a given size takes
//! on this engine, and how often the n-gram drafter would be right on this traffic. Draft hits
//! are measured in the shadow, whether speculation is on or not, so a plan can turn it on.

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
}

fn bucket(rows: usize) -> usize {
    (usize::BITS - rows.max(1).saturating_sub(1).leading_zeros()) as usize
}

impl WorkloadProfile {
    pub fn new() -> Self {
        Self { step_count: vec![0; BUCKETS], step_seconds: vec![0.0; BUCKETS], decode_steps: 0, decode_seqs: 0, draft_runs: vec![0; MAX_DRAFTS + 1] }
    }

    /// A step of `rows` rows that took `seconds`.
    pub fn record_step(&mut self, rows: usize, seconds: f64) {
        let b = bucket(rows).min(BUCKETS - 1);
        self.step_count[b] += 1;
        self.step_seconds[b] += seconds;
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
        let run = propose(before, MAX_DRAFTS).iter().zip(after).take_while(|(a, b)| a == b).count();
        self.draft_runs[run] += 1;
    }

    pub fn draft_samples(&self) -> u64 {
        self.draft_runs.iter().sum()
    }

    /// Expected tokens a greedy sequence gains per decode step with up to `k` drafts.
    pub fn tokens_per_step(&self, k: usize) -> f64 {
        let n = self.draft_samples() as f64;
        if n == 0.0 {
            return 1.0;
        }
        // P(run >= i) for i in 1..=k.
        1.0 + (1..=k).map(|i| self.draft_runs[i..].iter().sum::<u64>() as f64 / n).sum::<f64>()
    }

    /// Step time as `a + b * rows`, fitted by least squares over the buckets of up to
    /// `max_rows` rows with at least `min_steps` steps, at their geometric midpoints; none when
    /// fewer than two such buckets.
    pub fn step_time(&self, min_steps: u64, max_rows: usize) -> Option<(f64, f64)> {
        let pts: Vec<(f64, f64, f64)> = (0..=bucket(max_rows).min(BUCKETS - 1))
            .filter(|&b| self.step_count[b] >= min_steps)
            .map(|b| {
                let lo = if b == 0 { 1.0 } else { (1u64 << (b - 1)) as f64 + 1.0 };
                let hi = (1u64 << b) as f64;
                ((lo * hi).sqrt(), self.step_seconds[b] / self.step_count[b] as f64, self.step_count[b] as f64)
            })
            .collect();
        if pts.len() < 2 {
            return None;
        }
        let w: f64 = pts.iter().map(|p| p.2).sum();
        let mx = pts.iter().map(|p| p.0 * p.2).sum::<f64>() / w;
        let my = pts.iter().map(|p| p.1 * p.2).sum::<f64>() / w;
        let sxx: f64 = pts.iter().map(|p| p.2 * (p.0 - mx).powi(2)).sum();
        let sxy: f64 = pts.iter().map(|p| p.2 * (p.0 - mx) * (p.1 - my)).sum();
        let b = (sxy / sxx).max(0.0);
        Some((my - b * mx, b))
    }
}

/// The settings an engine runs with that depend on its workload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// Counts the plans an engine has applied; set by the engine.
    #[serde(default)]
    pub version: u64,
    pub num_speculative_tokens: usize,
    /// Tokens one step may compute, prefill and decode together; capped at the launch value.
    #[serde(default)]
    pub max_num_batched_tokens: Option<usize>,
    /// Kernels to switch to, checked on a probe batch before they are used.
    #[serde(default)]
    pub matmul: Option<String>,
    #[serde(default)]
    pub attention: Option<String>,
    /// Why: decode tokens per second expected under this plan and under the current one.
    #[serde(default)]
    pub expected: Option<(f64, f64)>,
}

/// Steps a bucket needs before its time is trusted.
const MIN_STEPS: u64 = 20;
/// Shadow drafts needed before draft hits are trusted.
const MIN_DRAFTS: u64 = 200;
/// Gain a new speculation depth must promise over the current one.
const MIN_GAIN: f64 = 1.05;

/// Depth tried when the profile has no step costs beyond one size.
const TRIAL_DRAFTS: usize = 4;
/// Gain over no drafts that drafting would give if extra rows were free, for a trial.
const TRIAL_GAIN: f64 = 1.25;

/// The speculation depth that maximizes expected decode throughput on `p`, or `current` when
/// the profile cannot tell or the gain is under 5%. Decode steps of one size give no cost for
/// larger ones: then a depth is tried if right drafts would pay well, so the next profile has
/// its cost.
pub fn plan(p: &WorkloadProfile, current: usize) -> Plan {
    let keep = Plan { version: 0, num_speculative_tokens: current, max_num_batched_tokens: None, matmul: None, attention: None, expected: None };
    if p.draft_samples() < MIN_DRAFTS || p.decode_steps == 0 {
        return keep;
    }
    let seqs = p.decode_seqs as f64 / p.decode_steps as f64;
    let Some((a, b)) = p.step_time(MIN_STEPS, (seqs * (1 + MAX_DRAFTS) as f64).ceil() as usize) else {
        if current == 0 && p.tokens_per_step(TRIAL_DRAFTS) >= TRIAL_GAIN {
            return Plan { num_speculative_tokens: TRIAL_DRAFTS, ..keep };
        }
        return keep;
    };
    let rate = |k: usize| seqs * p.tokens_per_step(k) / (a + b * seqs * (1 + k) as f64);
    let best = (0..=MAX_DRAFTS).max_by(|&x, &y| rate(x).total_cmp(&rate(y))).unwrap_or(current);
    let (new, old) = (rate(best), rate(current));
    if best == current || new < old * MIN_GAIN {
        return Plan { expected: Some((old, old)), ..keep };
    }
    Plan { num_speculative_tokens: best, expected: Some((new, old)), ..keep }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(step: impl Fn(usize) -> f64, repeat: bool) -> WorkloadProfile {
        let mut p = WorkloadProfile::new();
        for rows in [8, 16, 32, 64] {
            for _ in 0..50 {
                p.record_step(rows, step(rows));
            }
        }
        for _ in 0..100 {
            p.record_decode(8);
        }
        // Repeating text is drafted right; a counter never repeats.
        let toks: Vec<u32> = (0..400).map(|i| if repeat { i % 37 } else { i }).collect();
        for n in 20..toks.len() {
            p.record_draft(&toks[..n]);
        }
        p
    }

    #[test]
    fn buckets() {
        assert_eq!([1, 2, 3, 4, 5, 8, 9].map(bucket), [0, 1, 2, 2, 3, 3, 4]);
    }

    #[test]
    fn speculation_follows_the_traffic() {
        // Memory-bound decode: extra rows cost little, so drafts pay when they are right.
        let flat = |rows: usize| 0.010 + 1e-4 * rows as f64;
        assert!(plan(&profile(flat, true), 0).num_speculative_tokens >= 4);
        assert_eq!(plan(&profile(flat, false), 4).num_speculative_tokens, 0);
        // Compute-bound: rows cost as much as tokens, so even right drafts gain nothing.
        let steep = |rows: usize| 1e-3 * rows as f64;
        assert_eq!(plan(&profile(steep, true), 0).num_speculative_tokens, 0);
        // Too little data: keep what runs.
        assert_eq!(plan(&WorkloadProfile::new(), 3).num_speculative_tokens, 3);
        // Steps of one size: try drafts when they would be right, else keep.
        let one_size = |repeat| {
            let mut p = profile(flat, repeat);
            p.step_count = vec![0; BUCKETS];
            p.record_step(8, 0.01);
            p.step_count[3] = 100;
            p
        };
        assert_eq!(plan(&one_size(true), 0).num_speculative_tokens, TRIAL_DRAFTS);
        assert_eq!(plan(&one_size(false), 0).num_speculative_tokens, 0);
    }
}
