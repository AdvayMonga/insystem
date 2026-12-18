//! The target of a deployment: what to maximize and the limits it must stay within.
//!
//! ```toml
//! maximize = "tokens_per_dollar"
//! price_per_gpu_hour = 3.5
//! [limits]
//! first_token_ms_p90 = 500
//! token_gap_ms_p90 = 50
//! ```
//!
//! A stretch of serving, live or replayed, is scored against it: whether it kept the limits,
//! the value of the metric, and by how much it broke the limits it broke. `tokens_per_dollar`
//! counts output tokens per dollar of GPU time spent running steps, so it tells setups apart
//! under traffic that does not fill the GPU; `tokens_per_second` counts them per second of the
//! stretch.

use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    #[default]
    TokensPerDollar,
    TokensPerSecond,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    /// 90th percentile of the time to a request's first token, milliseconds.
    #[serde(default)]
    pub first_token_ms_p90: Option<f64>,
    /// 90th percentile over requests of the mean time between their output tokens, milliseconds.
    #[serde(default)]
    pub token_gap_ms_p90: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    #[serde(default)]
    pub maximize: Metric,
    #[serde(default = "one")]
    pub price_per_gpu_hour: f64,
    /// GPUs one engine runs on.
    #[serde(default = "one_gpu")]
    pub gpus: usize,
    #[serde(default)]
    pub limits: Limits,
}

fn one() -> f64 {
    1.0
}

fn one_gpu() -> usize {
    1
}

impl Default for Target {
    fn default() -> Self {
        Self { maximize: Metric::default(), price_per_gpu_hour: 1.0, gpus: 1, limits: Limits::default() }
    }
}

/// What a stretch of serving measured.
#[derive(Clone, Debug, Default)]
pub struct Measured {
    pub seconds: f64,
    /// Time spent running steps.
    pub busy_seconds: f64,
    pub output_tokens: u64,
    pub requests: u64,
    /// Per request: seconds to its first token, and seconds per output token after the first.
    pub ttft: Vec<f64>,
    pub gaps: Vec<f64>,
}

/// A stretch of serving against a target.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Score {
    /// Every limit kept.
    pub within: bool,
    /// The maximized metric.
    pub value: f64,
    /// The share by which each broken limit was exceeded, summed.
    pub excess: f64,
    pub tokens_per_second: f64,
    pub first_token_ms_p90: f64,
    pub token_gap_ms_p90: f64,
    pub requests: u64,
}

fn p90(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * 0.9).round() as usize]
}

impl Target {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        Ok(toml::from_str(&std::fs::read_to_string(path)?)?)
    }

    pub fn score(&self, m: &Measured) -> Score {
        let first = p90(&m.ttft) * 1e3;
        let gap = p90(&m.gaps) * 1e3;
        let over = |got: f64, limit: Option<f64>| limit.map_or(0.0, |l| (got / l - 1.0).max(0.0));
        let excess = over(first, self.limits.first_token_ms_p90) + over(gap, self.limits.token_gap_ms_p90);
        let tokens = m.output_tokens as f64;
        let value = match self.maximize {
            Metric::TokensPerDollar => tokens / (m.busy_seconds.max(1e-9) / 3600.0 * self.price_per_gpu_hour * self.gpus as f64),
            Metric::TokensPerSecond => tokens / m.seconds.max(1e-9),
        };
        Score { within: excess == 0.0, value, excess, tokens_per_second: tokens / m.seconds.max(1e-9), first_token_ms_p90: first, token_gap_ms_p90: gap, requests: m.requests }
    }
}

impl Score {
    /// Whether this is better than `other` by more than the share `margin`: keeping the limits
    /// beats breaking them, then the higher value, or the smaller excess.
    pub fn beats(&self, other: &Score, margin: f64) -> bool {
        match (self.within, other.within) {
            (true, false) => true,
            (false, true) => false,
            (true, true) => self.value > other.value * (1.0 + margin),
            (false, false) => self.excess < other.excess * (1.0 - margin),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_come_before_the_metric() {
        let t: Target = toml::from_str("maximize = \"tokens_per_dollar\"\nprice_per_gpu_hour = 3.6\n[limits]\nfirst_token_ms_p90 = 500\n").unwrap();
        let m = |busy: f64, ttft: f64| Measured { seconds: 10.0, busy_seconds: busy, output_tokens: 1000, requests: 10, ttft: vec![ttft; 10], gaps: vec![0.01; 10] };
        let (fast, cheap, late) = (t.score(&m(10.0, 0.1)), t.score(&m(5.0, 0.4)), t.score(&m(2.0, 0.75)));
        assert!((fast.value - 1e5).abs() < 1e-6 && fast.within);
        assert!(cheap.beats(&fast, 0.05) && !fast.beats(&cheap, 0.0));
        assert!(!late.within && (late.excess - 0.5).abs() < 1e-9);
        assert!(fast.beats(&late, 0.05) && !late.beats(&fast, 0.0));
        assert!(!fast.beats(&fast, 0.0));
        let per_second = Target { maximize: Metric::TokensPerSecond, ..t };
        assert_eq!(per_second.score(&m(5.0, 0.1)).value, 100.0);
    }
}
