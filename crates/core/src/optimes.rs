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
