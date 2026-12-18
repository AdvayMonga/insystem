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
    /// Per bucket of rows computed: steps timed, their total time in seconds and total rows.
    pub step_count: Vec<u64>,
    pub step_seconds: Vec<f64>,
    pub step_rows: Vec<f64>,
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
        Self { step_count: vec![0; BUCKETS], step_seconds: vec![0.0; BUCKETS], step_rows: vec![0.0; BUCKETS], decode_steps: 0, decode_seqs: 0, draft_runs: vec![0; MAX_DRAFTS + 1] }
    }

    /// A step of `rows` rows that took `seconds`.
    pub fn record_step(&mut self, rows: usize, seconds: f64) {
        let b = bucket(rows).min(BUCKETS - 1);
        self.step_count[b] += 1;
        self.step_seconds[b] += seconds;
        self.step_rows[b] += rows as f64;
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

    /// Step time fitted by least squares over the buckets of up to `max_rows` rows with at
    /// least `min_steps` steps, at their mean rows: `a + b * rows`, plus `c * touched(rows)`
    /// for a mixture of `experts` with three such buckets, slopes `b, c >= 0`; none when fewer
    /// than two such buckets.
    pub fn step_time(&self, min_steps: u64, max_rows: usize, experts: Option<(usize, usize)>) -> Option<StepCost> {
        // Per bucket: rows, touched fraction, seconds, steps.
        let pts: Vec<[f64; 4]> = (0..=bucket(max_rows).min(BUCKETS - 1))
            .filter(|&b| self.step_count[b] >= min_steps)
            .map(|b| {
                let n = self.step_count[b] as f64;
                let x = self.step_rows[b] / n;
                [x, experts.map_or(0.0, |e| touched(x, e)), self.step_seconds[b] / n, n]
            })
            .collect();
        if pts.len() < 2 {
            return None;
        }
        let w: f64 = pts.iter().map(|p| p[3]).sum();
        let m: Vec<f64> = (0..3).map(|i| pts.iter().map(|p| p[3] * p[i]).sum::<f64>() / w).collect();
        let s = |i: usize, j: usize| pts.iter().map(|p| p[3] * (p[i] - m[i]) * (p[j] - m[j])).sum::<f64>();
        // One slope on column `i`, clamped at zero, and the squared error it removes.
        let one = |i: usize| {
            let k = if s(i, i) > 0.0 { (s(i, 2) / s(i, i)).max(0.0) } else { 0.0 };
            (k, 2.0 * k * s(i, 2) - k * k * s(i, i))
        };
        let (b, gain) = one(0);
        let (b, c) = if experts.is_some() && pts.len() >= 3 {
            let det = s(0, 0) * s(1, 1) - s(0, 1).powi(2);
            let b2 = (s(1, 1) * s(0, 2) - s(0, 1) * s(1, 2)) / det;
            let c2 = (s(0, 0) * s(1, 2) - s(0, 1) * s(0, 2)) / det;
            let (c1, gain1) = one(1);
            // Both slopes if both are nonnegative, else the better fit with one at zero.
            if det > 1e-12 * s(0, 0) * s(1, 1) && b2 >= 0.0 && c2 >= 0.0 {
                (b2, c2)
            } else if gain1 > gain {
                (0.0, c1)
            } else {
                (b, 0.0)
            }
        } else {
            (b, 0.0)
        };
        Some(StepCost { a: m[2] - b * m[0] - c * m[1], b, c, experts })
    }
}

/// Expected fraction of `(e, k)` experts (`k` per token) a step of `rows` rows reads: a row
/// misses each expert with probability `1 - k / e`.
pub fn touched(rows: f64, (e, k): (usize, usize)) -> f64 {
    1.0 - (1.0 - k as f64 / e as f64).powf(rows)
}

/// Step time in seconds: `a + b * rows + c * touched(rows)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepCost {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub experts: Option<(usize, usize)>,
}

impl StepCost {
    pub fn at(&self, rows: f64) -> f64 {
        self.a + self.b * rows + self.experts.map_or(0.0, |e| self.c * touched(rows, e))
    }
}

/// The settings an engine runs with that depend on its workload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// Counts the plans an engine has applied; set by the engine.
    #[serde(default)]
    pub version: u64,
    pub num_speculative_tokens: usize,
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

/// The speculation depth that maximizes expected decode throughput on `p` (for a mixture of
/// `experts`, if any), or `current` when the profile cannot tell or the gain is under 5%.
/// Decode steps of one size give no cost for larger ones: then a depth is tried if right
/// drafts would pay well, so the next profile has its cost.
pub fn plan(p: &WorkloadProfile, current: usize, experts: Option<(usize, usize)>) -> Plan {
    let keep = Plan { version: 0, num_speculative_tokens: current, matmul: None, attention: None, expected: None };
    if p.draft_samples() < MIN_DRAFTS || p.decode_steps == 0 {
        return keep;
    }
    let seqs = p.decode_seqs as f64 / p.decode_steps as f64;
    let Some(cost) = p.step_time(MIN_STEPS, (seqs * (1 + MAX_DRAFTS) as f64).ceil() as usize, experts) else {
        if current == 0 && p.tokens_per_step(TRIAL_DRAFTS) >= TRIAL_GAIN {
            return Plan { num_speculative_tokens: TRIAL_DRAFTS, ..keep };
        }
        return keep;
    };
    let rate = |k: usize| seqs * p.tokens_per_step(k) / cost.at(seqs * (1 + k) as f64);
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
        assert!(plan(&profile(flat, true), 0, None).num_speculative_tokens >= 4);
        assert_eq!(plan(&profile(flat, false), 4, None).num_speculative_tokens, 0);
        // Compute-bound: rows cost as much as tokens, so even right drafts gain nothing.
        let steep = |rows: usize| 1e-3 * rows as f64;
        assert_eq!(plan(&profile(steep, true), 0, None).num_speculative_tokens, 0);
        // Too little data: keep what runs.
        assert_eq!(plan(&WorkloadProfile::new(), 3, None).num_speculative_tokens, 3);
        // Steps of one size: try drafts when they would be right, else keep.
        let one_size = |repeat| {
            let mut p = profile(flat, repeat);
            p.step_count = vec![0; BUCKETS];
            p.record_step(8, 0.01);
            p.step_count[3] = 100;
            p
        };
        assert_eq!(plan(&one_size(true), 0, None).num_speculative_tokens, TRIAL_DRAFTS);
        assert_eq!(plan(&one_size(false), 0, None).num_speculative_tokens, 0);
    }

    /// Steps of `seqs` to `8 * seqs` rows costing `t`, and drafts right with probability `q`.
    fn moe_profile(t: StepCost, seqs: usize, q: f64) -> WorkloadProfile {
        let mut p = WorkloadProfile::new();
        for rows in [seqs, 2 * seqs, 4 * seqs, 8 * seqs] {
            for _ in 0..50 {
                p.record_step(rows, t.at(rows as f64));
            }
        }
        for _ in 0..100 {
            p.record_decode(seqs);
        }
        for r in 0..=MAX_DRAFTS {
            let pr = if r < MAX_DRAFTS { q.powi(r as i32) * (1.0 - q) } else { q.powi(r as i32) };
            p.draft_runs[r] = (pr * 10000.0).round() as u64;
        }
        p
    }

    const GPT_OSS_20B: StepCost = StepCost { a: 1e-3, b: 1e-5, c: 5e-3, experts: Some((32, 4)) };
    const GPT_OSS_120B: StepCost = StepCost { a: 1.5e-3, b: 2e-5, c: 18e-3, experts: Some((128, 4)) };

    #[test]
    fn moe_fit_recovers_its_coefficients() {
        for t in [GPT_OSS_20B, GPT_OSS_120B] {
            let f = moe_profile(t, 8, 0.5).step_time(MIN_STEPS, 64, t.experts).unwrap();
            for (got, want) in [(f.a, t.a), (f.b, t.b), (f.c, t.c)] {
                assert!((got - want).abs() < 1e-9, "{f:?} vs {t:?}");
            }
        }
        // Two buckets, or a dense model: the line.
        let mut p = moe_profile(GPT_OSS_20B, 8, 0.5);
        p.step_count[5..].fill(0);
        assert_eq!(p.step_time(MIN_STEPS, 64, GPT_OSS_20B.experts).unwrap().c, 0.0);
        let dense = StepCost { a: 2e-3, b: 3e-4, c: 0.0, experts: None };
        let f = moe_profile(dense, 8, 0.5).step_time(MIN_STEPS, 64, None).unwrap();
        assert!((f.a - dense.a).abs() < 1e-12 && (f.b - dense.b).abs() < 1e-12 && f.c == 0.0);
    }

    #[test]
    fn moe_fit_picks_the_better_depth() {
        let rate = |t: StepCost, p: &WorkloadProfile, seqs: usize, k: usize| seqs as f64 * p.tokens_per_step(k) / t.at((seqs * (1 + k)) as f64);
        // 20b, 4 sequences, drafts right 70% each: the line overcharges the extra rows, picks 4
        // drafts (0.936 of the best rate); the MoE fit picks 8, the best.
        let p = moe_profile(GPT_OSS_20B, 4, 0.7);
        let (line, moe) = (plan(&p, 0, None).num_speculative_tokens, plan(&p, 0, GPT_OSS_20B.experts).num_speculative_tokens);
        assert_eq!((line, moe), (4, 8));
        assert!(rate(GPT_OSS_20B, &p, 4, line) < 0.94 * rate(GPT_OSS_20B, &p, 4, moe));
        // 120b, 16 sequences, 30%: the line undercharges the first extra rows, picks 1 draft
        // (0.858 of the best); the MoE fit keeps none, the best.
        let p = moe_profile(GPT_OSS_120B, 16, 0.3);
        let (line, moe) = (plan(&p, 0, None).num_speculative_tokens, plan(&p, 0, GPT_OSS_120B.experts).num_speculative_tokens);
        assert_eq!((line, moe), (1, 0));
        assert!(rate(GPT_OSS_120B, &p, 16, line) < 0.86 * rate(GPT_OSS_120B, &p, 16, moe));
    }
}

