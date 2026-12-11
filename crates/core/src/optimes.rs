//! Time per op, and GPU time per whole step, summed over a run and kept apart by phase
//! (`decode`: one token per sequence; `mixed`: any prompt tokens).

use std::collections::BTreeMap;
use std::time::Duration;

#[derive(Clone, Debug, Default)]
pub struct OpTimes {
    /// (op label, phase) -> total time and calls.
    pub ops: BTreeMap<(String, String), (Duration, u64)>,
    /// Phase -> steps and tokens whose ops were timed.
    pub op_steps: BTreeMap<String, (u64, u64)>,
    /// Phase -> total time and count of whole steps (filled by GPU executors).
    pub step_time: BTreeMap<String, (Duration, u64)>,
    /// Decode steps replayed under a base plan and the current one.
    pub ab: Vec<AbStep>,
}

/// One decode step replayed base, current, current, base: the milliseconds of each replay.
#[derive(Clone, Debug)]
pub struct AbStep {
    /// The batch size of the graph replayed; a step with no graph is its token count.
    pub bucket: usize,
    pub rows: usize,
    /// Whether every sequence of the step decoded one token.
    pub decode: bool,
    pub a: [f64; 2],
    pub b: [f64; 2],
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return 0.0;
    }
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
}

/// The base plan's time over the current plan's across `steps`: the ratio of sums and its 95%
/// interval from 2000 bootstrap resamples of steps. A speedup above 1 means the current plan is
/// faster.
fn ratio_of(steps: &[&AbStep]) -> serde_json::Value {
    let ratio = |idx: &mut dyn Iterator<Item = usize>| {
        let (a, b) = idx.fold((0.0, 0.0), |(a, b), i| (a + steps[i].a[0] + steps[i].a[1], b + steps[i].b[0] + steps[i].b[1]));
        a / b
    };
    let n = steps.len();
    if n == 0 {
        return serde_json::json!({"steps": 0});
    }
    let mut rng = 0x9e3779b97f4a7c15u64;
    let mut draws: Vec<f64> = (0..2000)
        .map(|_| {
            ratio(&mut (0..n).map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((rng >> 33) as usize) % n
            }))
        })
        .collect();
    draws.sort_by(f64::total_cmp);
    serde_json::json!({"speedup": ratio(&mut (0..n)), "ci95": [draws[49], draws[1949]], "steps": n})
}

/// The A/B over the decode steps of `steps` after their first `warmup`, with each bucket's
/// median replay under either plan, and under `prefill` the A/B over the other steps.
pub fn ab_summary(steps: &[AbStep], warmup: usize) -> serde_json::Value {
    let decode: Vec<&AbStep> = steps.iter().filter(|s| s.decode).skip(warmup).collect();
    let other: Vec<&AbStep> = steps.iter().filter(|s| !s.decode).collect();
    let mut out = ratio_of(&decode);
    if !decode.is_empty() {
        let mut buckets = serde_json::Map::new();
        let mut sizes: Vec<usize> = decode.iter().map(|s| s.bucket).collect();
        sizes.sort_unstable();
        sizes.dedup();
        for size in sizes {
            let of = |f: fn(&AbStep) -> [f64; 2]| median(&mut decode.iter().filter(|s| s.bucket == size).flat_map(|s| f(s)).collect::<Vec<_>>());
            let count = decode.iter().filter(|s| s.bucket == size).count();
            buckets.insert(size.to_string(), serde_json::json!({"a_median_ms": of(|s| s.a), "b_median_ms": of(|s| s.b), "steps": count}));
        }
        out["warmup"] = warmup.into();
        out["buckets"] = buckets.into();
    }
    let mut prefill = ratio_of(&other);
    prefill["tokens"] = other.iter().map(|s| s.rows).sum::<usize>().into();
    out["prefill"] = prefill;
    out
}

impl OpTimes {
    pub fn add(&mut self, label: &str, phase: &str, d: Duration) {
        let e = self.ops.entry((label.to_string(), phase.to_string())).or_default();
        e.0 += d;
        e.1 += 1;
    }

    /// Counts a step whose ops were timed.
    pub fn add_op_step(&mut self, phase: &str, tokens: usize) {
        let e = self.op_steps.entry(phase.to_string()).or_default();
        e.0 += 1;
        e.1 += tokens as u64;
    }

    pub fn add_step(&mut self, phase: &str, d: Duration) {
        let e = self.step_time.entry(phase.to_string()).or_default();
        e.0 += d;
        e.1 += 1;
    }

    /// Mean milliseconds per timed step of its phase, per op, largest first.
    fn per_step(&self) -> Vec<(&str, &str, f64, u64)> {
        let mut rows: Vec<_> = self
            .ops
            .iter()
            .map(|((op, phase), (d, n))| {
                let steps = self.op_steps.get(phase).map_or(1, |s| s.0.max(1));
                (op.as_str(), phase.as_str(), 1e3 * d.as_secs_f64() / steps as f64, *n)
            })
            .collect();
        rows.sort_by(|a, b| b.2.total_cmp(&a.2));
        rows
    }

    pub fn report(&self) -> String {
        let mut s = String::new();
        for (phase, (d, n)) in &self.step_time {
            s += &format!("{phase}: {n} steps, {:.3} ms each\n", 1e3 * d.as_secs_f64() / (*n).max(1) as f64);
        }
        for (phase, (n, t)) in &self.op_steps {
            let total: f64 = self.per_step().iter().filter(|r| r.1 == phase).map(|r| r.2).sum();
            s += &format!("{phase} ops, over {n} timed steps of {:.1} tokens: {total:.3} ms/step\n", *t as f64 / (*n).max(1) as f64);
            for (op, _, ms, calls) in self.per_step().into_iter().filter(|r| r.1 == phase) {
                s += &format!("  {op:<18} {ms:>9.3} ms/step {:>6.1}%  calls {calls}\n", 100.0 * ms / total.max(1e-12));
            }
        }
        s
    }

    pub fn to_json(&self) -> serde_json::Value {
        let mut phases = serde_json::Map::new();
        for (phase, (n, t)) in &self.op_steps {
            let ops: serde_json::Map<String, serde_json::Value> = self
                .per_step()
                .into_iter()
                .filter(|r| r.1 == phase)
                .map(|(op, _, ms, calls)| (op.to_string(), serde_json::json!({"ms_per_step": ms, "calls": calls})))
                .collect();
            phases.insert(phase.clone(), serde_json::json!({"op_steps": n, "op_tokens": t, "ops": ops}));
        }
        for (phase, (d, n)) in &self.step_time {
            let e = phases.entry(phase.clone()).or_insert_with(|| serde_json::json!({}));
            e["steps"] = (*n).into();
            e["step_ms"] = (1e3 * d.as_secs_f64() / (*n).max(1) as f64).into();
        }
        serde_json::Value::Object(phases)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ab_summary_reads_a_faster_plan_and_an_equal_one() {
        let step = |a: f64, b: f64, i: usize| AbStep { bucket: 16, rows: 12, decode: true, a: [a + 0.01 * (i % 3) as f64, a], b: [b, b + 0.01 * (i % 2) as f64] };
        let faster: Vec<AbStep> = (0..200).map(|i| step(10.0, 8.0, i)).collect();
        let s = ab_summary(&faster, 16);
        assert_eq!(s["steps"], 184);
        let (lo, hi) = (s["ci95"][0].as_f64().unwrap(), s["ci95"][1].as_f64().unwrap());
        assert!(lo > 1.2 && hi < 1.3 && lo <= s["speedup"].as_f64().unwrap(), "{s}");
        assert_eq!(s["buckets"]["16"]["steps"], 184);
        let same: Vec<AbStep> = (0..200).map(|i| step(10.0, 10.0, i)).collect();
        let s = ab_summary(&same, 16);
        assert!(s["ci95"][0].as_f64().unwrap() <= 1.001 && s["ci95"][1].as_f64().unwrap() >= 0.999, "{s}");
        assert_eq!(s["prefill"]["steps"], 0);
    }

    #[test]
    fn ab_summary_keeps_prefill_steps_apart() {
        let mut steps: Vec<AbStep> = (0..40).map(|_| AbStep { bucket: 16, rows: 16, decode: true, a: [4.0, 4.0], b: [4.0, 4.0] }).collect();
        steps.extend((0..10).map(|i| AbStep { bucket: 512, rows: 500 + i, decode: false, a: [90.0, 90.0], b: [30.0, 30.0] }));
        let s = ab_summary(&steps, 8);
        assert_eq!((s["steps"].as_u64(), s["speedup"].as_f64()), (Some(32), Some(1.0)));
        assert_eq!((s["prefill"]["steps"].as_u64(), s["prefill"]["speedup"].as_f64(), s["prefill"]["tokens"].as_u64()), (Some(10), Some(3.0), Some(5045)));
        assert!(s["buckets"].get("512").is_none());
    }

    #[test]
    fn op_times_are_per_step_of_their_phase() {
        let mut t = OpTimes::default();
        for _ in 0..4 {
            t.add("attention", "decode", Duration::from_millis(2));
            t.add_op_step("decode", 8);
        }
        t.add("attention", "mixed", Duration::from_millis(10));
        t.add_op_step("mixed", 100);
        t.add_step("decode", Duration::from_millis(3));
        let j = t.to_json();
        assert_eq!(j["decode"]["ops"]["attention"]["ms_per_step"].as_f64(), Some(2.0));
        assert_eq!(j["mixed"]["ops"]["attention"]["ms_per_step"].as_f64(), Some(10.0));
        assert_eq!(j["decode"]["step_ms"].as_f64(), Some(3.0));
    }
}
