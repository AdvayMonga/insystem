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
    /// Per bucket of decode rows: steps that only decoded, and steps that also computed prompt
    /// tokens, with their total times.
    #[serde(default)]
    pub pure_count: Vec<u64>,
    #[serde(default)]
    pub pure_seconds: Vec<f64>,
    #[serde(default)]
    pub mixed_count: Vec<u64>,
    #[serde(default)]
    pub mixed_seconds: Vec<f64>,
    /// Per bucket, over the steps that also computed prompt tokens: those tokens, their squares
    /// and their products with the step's time, summed.
    #[serde(default)]
    pub mixed_tokens: Vec<f64>,
    #[serde(default)]
    pub mixed_tokens_sq: Vec<f64>,
    #[serde(default)]
    pub mixed_tokens_seconds: Vec<f64>,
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
            pure_count: vec![0; BUCKETS],
            pure_seconds: vec![0.0; BUCKETS],
            mixed_count: vec![0; BUCKETS],
            mixed_seconds: vec![0.0; BUCKETS],
            mixed_tokens: vec![0.0; BUCKETS],
            mixed_tokens_sq: vec![0.0; BUCKETS],
            mixed_tokens_seconds: vec![0.0; BUCKETS],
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

    /// A step of `decode` one-token rows and `prefill_tokens` prompt tokens that took `seconds`.
    pub fn record_shape(&mut self, decode: usize, prefill_tokens: usize, seconds: f64) {
        if decode == 0 {
            return;
        }
        let b = bucket(decode).min(BUCKETS - 1);
        let (count, time) = if prefill_tokens == 0 { (&mut self.pure_count, &mut self.pure_seconds) } else { (&mut self.mixed_count, &mut self.mixed_seconds) };
        count[b] += 1;
        time[b] += seconds;
        if prefill_tokens > 0 {
            let t = prefill_tokens as f64;
            self.mixed_tokens[b] += t;
            self.mixed_tokens_sq[b] += t * t;
            self.mixed_tokens_seconds[b] += t * seconds;
        }
    }

    /// In bucket `b`, the time of a step that also computes prompt tokens as `a + c * tokens`,
    /// fitted by least squares; none when its steps' token counts do not vary.
    fn mixed_time(&self, b: usize) -> Option<(f64, f64)> {
        let n = self.mixed_count[b] as f64;
        let (mx, my) = (self.mixed_tokens[b] / n, self.mixed_seconds[b] / n);
        let sxx = self.mixed_tokens_sq[b] - n * mx * mx;
        if sxx <= 1e-9 * self.mixed_tokens_sq[b].max(1.0) {
            return None;
        }
        let c = ((self.mixed_tokens_seconds[b] - n * mx * my) / sxx).max(0.0);
        Some((my - c * mx, c))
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
    /// Kernels to switch to, checked on a probe batch before they are used.
    #[serde(default)]
    pub matmul: Option<String>,
    #[serde(default)]
    pub attention: Option<String>,
    /// Why: decode tokens per second expected under this plan and under the current one.
    #[serde(default)]
    pub expected: Option<(f64, f64)>,
    /// While sequences run, waiting requests are admitted on every this-many-th step.
    #[serde(default)]
    pub admit_every: Option<usize>,
    /// Most prompt tokens one step computes.
    #[serde(default)]
    pub prefill_tokens: Option<usize>,
}

/// Longest admission interval the planner considers.
pub const MAX_ADMIT_EVERY: usize = 16;

/// The shortest admission interval within 5% of the best expected decode throughput on `p`,
/// with the decode tokens per second expected under it and under `current`; none when the
/// profile cannot tell or it is `current`. An interval is considered only while the mean wait
/// it adds before admission stays within `max_wait_s`.
///
/// Requests arrive at `rate` per step. Admitting on every `n`-th step, a step carries prompt
/// tokens when a prompt is under way or, one step in `n`, when a request arrived in those `n`;
/// an arrival waits `(n - 1) / 2` steps on average, its row empty meanwhile. A step that
/// carries prompt tokens costs a fixed time over a decode step and a time per token: gathering
/// saves the fixed part only.
pub fn admission(p: &WorkloadProfile, current: usize, max_wait_s: f64) -> Option<(usize, f64, f64)> {
    if p.schedules < MIN_STEPS || p.pure_count.is_empty() {
        return None;
    }
    let rows = p.decode_rows as f64 / p.schedules as f64;
    let b = bucket(rows.round() as usize).min(BUCKETS - 1);
    if p.pure_count[b] < MIN_STEPS || p.mixed_count[b] < MIN_STEPS {
        return None;
    }
    let pure = p.pure_seconds[b] / p.pure_count[b] as f64;
    let fixed = (p.mixed_time(b)?.0 - pure).max(0.0);
    let rate = p.admitted as f64 / p.schedules as f64;
    let under_way = p.continuing as f64 / p.schedules as f64;
    let full = rows + rate * (current as f64 - 1.0) / 2.0;
    let tok_s = |n: usize| {
        let n = n as f64;
        let carries = under_way + (1.0 - under_way) * (1.0 - (-rate * n).exp()) / n;
        (full - rate * (n - 1.0) / 2.0).max(0.0) / (pure + fixed * carries)
    };
    // The shortest interval within 5% of the best one's throughput.
    let allowed = |n: &usize| *n == 1 || (*n as f64 - 1.0) / 2.0 * pure <= max_wait_s;
    let top = (1..=MAX_ADMIT_EVERY).filter(allowed).map(tok_s).fold(0.0, f64::max);
    let best = (1..=MAX_ADMIT_EVERY).filter(allowed).find(|&n| tok_s(n) * MIN_GAIN >= top)?;
    (best != current).then(|| (best, tok_s(best), tok_s(current)))
}

/// Steps a profile needs before an admission interval is planned from it.
pub const ADMISSION_WINDOW: u64 = 200;
/// Gain in measured decode throughput a longer admission interval must show to be kept.
const KEPT_GAIN: f64 = 1.02;

/// Plans the admission interval one profile window at a time, and checks each longer interval
/// it chose against what the next window measured.
#[derive(Clone, Debug, Default)]
pub struct AdmissionPlanner {
    /// The interval left for a longer one last window, and the decode tokens per second then.
    trial: Option<(usize, f64)>,
    /// The bucket of decode rows and the interval a longer one failed to beat there.
    refused: Option<(usize, usize)>,
}

impl AdmissionPlanner {
    /// The interval to run next, given the window `p` measured under `current`; none to keep
    /// `current`. A longer interval that did not raise measured decode throughput by 2% is
    /// given up, and none longer is tried until the decode batch changes size bucket.
    pub fn plan(&mut self, p: &WorkloadProfile, current: usize, max_wait_s: f64) -> Option<usize> {
        let b = bucket((p.decode_rows as f64 / p.schedules.max(1) as f64).round() as usize);
        let busy: f64 = p.pure_seconds.iter().chain(&p.mixed_seconds).sum();
        let measured = p.decode_rows as f64 / busy.max(1e-9);
        if let Some((from, before)) = self.trial.take() {
            if measured < before * KEPT_GAIN {
                self.refused = Some((b, from));
                return Some(from);
            }
        }
        if self.refused.is_some_and(|(rb, _)| rb != b) {
            self.refused = None;
        }
        let (next, _, _) = admission(p, current, max_wait_s)?;
        if next > current {
            if self.refused.is_some() {
                return None;
            }
            self.trial = Some((current, measured));
        }
        Some(next)
    }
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
    let keep = Plan { version: 0, num_speculative_tokens: current, matmul: None, attention: None, expected: None, admit_every: None, prefill_tokens: None };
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

    /// A profile of steps of `rows` decode rows, `rate` requests arriving per step, where a step
    /// that carries prompt tokens costs `fixed` seconds over a decode step.
    fn arrivals(rows: usize, rate: f64, fixed: f64) -> WorkloadProfile {
        let mut p = WorkloadProfile::new();
        for i in 0..400 {
            let admitted = ((i + 1) as f64 * rate) as usize - (i as f64 * rate) as usize;
            let tokens = admitted * (8 + i % 5);
            p.record_schedule(rows, admitted, tokens, false);
            p.record_shape(rows, tokens, 0.020 + if tokens > 0 { fixed + 1e-5 * tokens as f64 } else { 0.0 });
        }
        p
    }

    #[test]
    fn admission_gathers_when_a_prompt_slows_the_whole_step() {
        // Half the steps admit and each pays most of a decode step again: gather.
        let (n, new, old) = admission(&arrivals(512, 0.5, 0.016), 1, 0.05).unwrap();
        assert!((2..=5).contains(&n) && new > old * 1.05, "{n} {new} {old}");
        // No time to wait: stay.
        assert_eq!(admission(&arrivals(512, 0.5, 0.016), 1, 0.0), None);
        // Prompt tokens cost only their own time: gathering saves nothing, so go back to every step.
        assert_eq!(admission(&arrivals(64, 0.5, 0.0), 1, 0.05), None);
        assert_eq!(admission(&arrivals(64, 0.5, 0.0), 8, 0.05).map(|x| x.0), Some(1));
        // Too little data.
        assert_eq!(admission(&WorkloadProfile::new(), 1, 0.05), None);
    }

    #[test]
    fn a_longer_interval_is_kept_only_when_throughput_rose() {
        let p = arrivals(512, 0.5, 0.016);
        let mut planner = AdmissionPlanner::default();
        let n = planner.plan(&p, 1, 0.05).unwrap();
        assert!(n > 1);
        // The next window is no faster: back to every step, and no second try at this size.
        assert_eq!(planner.plan(&p, n, 0.05), Some(1));
        assert_eq!(planner.plan(&p, 1, 0.05), None);
        // The decode batch changes size: tried again, and kept when the window is faster.
        assert_eq!(planner.plan(&arrivals(64, 0.5, 0.0), 1, 0.05), None);
        let n = planner.plan(&p, 1, 0.05).unwrap();
        let mut faster = p.clone();
        faster.pure_seconds.iter_mut().chain(&mut faster.mixed_seconds).chain(&mut faster.mixed_tokens_seconds).for_each(|t| *t *= 0.8);
        assert_ne!(planner.plan(&faster, n, 0.05), Some(1));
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
