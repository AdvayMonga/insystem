//! A step's device inputs and outputs, RoPE frequencies, and the entry to a plan's forward pass.

use std::sync::Arc;

use anyhow::{ensure, Context};
use insystem_gpu::cudarc::driver::CudaSlice;
use insystem_model::ModelSpec;

use crate::CudaExecutor;

/// A step's inputs and outputs on the device, sized once for the largest step. The executor
/// stages the inputs; the forward pass writes the logits and samples.
pub(crate) struct StepIo {
    pub(crate) token_ids: CudaSlice<i32>,
    /// Per token, the previous step's sampled row its id comes from, or -1.
    pub(crate) fill_src: CudaSlice<i32>,
    pub(crate) positions: CudaSlice<i32>,
    pub(crate) slots: Vec<CudaSlice<i32>>,
    pub(crate) tables: Vec<CudaSlice<i32>>,
    pub(crate) tok_bt: CudaSlice<i32>,
    /// The step's token indices: those of sequences with under 8 tokens (and padding), then the rest.
    pub(crate) sel: CudaSlice<i32>,
    /// How many of `sel` come before the rest.
    pub(crate) n_short: usize,
    pub(crate) sample_rows: CudaSlice<i32>,
    pub(crate) temperature: CudaSlice<f32>,
    pub(crate) seeds: CudaSlice<u64>,
    /// Per sampled row: the top-k (0: none) and top-p (1: none) cuts.
    pub(crate) top_k: CudaSlice<i32>,
    pub(crate) top_p: CudaSlice<f32>,
    /// Per sampled row: whether `allow` limits it, and its bitmask of allowed tokens.
    pub(crate) masked: CudaSlice<i32>,
    pub(crate) allow: CudaSlice<u32>,
    pub(crate) logits: CudaSlice<f32>,
    pub(crate) tokens_out: CudaSlice<i32>,
    pub(crate) logprobs_out: CudaSlice<f32>,
}

/// RoPE inverse frequencies (with YaRN applied when the spec asks for it) and the factor cos and
/// sin are scaled by.
pub(crate) fn rope_frequencies(spec: &ModelSpec, d: usize) -> (Vec<f32>, f32) {
    let base = spec.rope.theta as f64;
    let half = d / 2;
    let plain: Vec<f64> = (0..half).map(|i| 1.0 / base.powf(2.0 * i as f64 / d as f64)).collect();
    let Some(y) = spec.rope.yarn else { return (plain.iter().map(|&f| f as f32).collect(), 1.0) };
    let factor = y.factor as f64;
    let correction = |rot: f64| (d as f64 * (y.original_max_position as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln());
    let (mut lo, mut hi) = (correction(y.beta_fast as f64), correction(y.beta_slow as f64));
    if y.truncate {
        lo = lo.floor();
        hi = hi.ceil();
    }
    let (lo, mut hi) = (lo.max(0.0), hi.min(d as f64 - 1.0));
    if lo == hi {
        hi += 0.001;
    }
    let inv = (0..half)
        .map(|i| {
            let ramp = ((i as f64 - lo) / (hi - lo)).clamp(0.0, 1.0);
            let extrapolation = 1.0 - ramp;
            (plain[i] / factor * (1.0 - extrapolation) + plain[i] * extrapolation) as f32
        })
        .collect();
    let scale = if factor <= 1.0 { 1.0 } else { 0.1 * factor.ln() + 1.0 };
    (inv, scale as f32)
}

impl CudaExecutor {
    /// Queues the forward pass of the base plan or the current one over `t` staged tokens with
    /// `ns` sampled rows.
    pub(crate) fn forward(&mut self, base: bool, t: usize, ns: usize) -> anyhow::Result<()> {
        ensure!(t <= self.max_tokens, "step of {t} tokens exceeds {}", self.max_tokens);
        let p = if base { self.base.as_mut().context("no base plan")? } else { &mut self.plan };
        let (run, pkg, w) = (p.run, Arc::clone(&p.pkg), Arc::clone(&p.weights));
        let mut s = p.scratch.take().context("a forward pass inside a forward pass")?;
        let ran = run(self, &pkg, &*w, &mut *s, t, ns);
        let p = if base { self.base.as_mut().context("no base plan")? } else { &mut self.plan };
        p.scratch = Some(s);
        ran
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use insystem_model::{AttnSpec, FfnSpec, LayerSpec, RopeSpec, Yarn};

    /// gpt-oss's YaRN frequencies and attention factor, as transformers computes them.
    #[test]
    fn yarn_matches_transformers() {
        let attn = AttnSpec { n_heads: 64, n_kv_heads: 8, head_dim: 64, qkv_bias: true, o_bias: true, qk_norm: false, sliding_window: None, sinks: true };
        let spec = ModelSpec {
            name: "gpt-oss".into(),
            vocab_size: 1,
            hidden: 2880,
            norm_eps: 1e-5,
            tie_embeddings: false,
            rope: RopeSpec { theta: 150000.0, llama3_scaling: None, yarn: Some(Yarn { factor: 32.0, beta_fast: 32.0, beta_slow: 1.0, original_max_position: 4096.0, truncate: false }), rotary_dim: None },
            max_position: 131072,
            layers: vec![LayerSpec { attn, ffn: FfnSpec::Dense { intermediate: 1 } }],
            eos_token_ids: vec![],
            weight_prefix: "model.".into(),
        };
        let (inv, scale) = rope_frequencies(&spec, 64);
        assert!((scale - 1.346_573_6).abs() < 1e-6, "{scale}");
        let want = [(0, 1.0), (1, 0.689_044_3), (2, 0.474_782_05), (3, 0.327_145_87), (14, 0.002_093_792_7), (15, 0.001_052_602_2), (16, 0.000_456_483_92), (17, 0.000_129_318_69), (29, 6.368_209e-7), (30, 4.387_978_5e-7), (31, 3.023_511_4e-7)];
        for (i, w) in want {
            assert!((inv[i] - w as f32).abs() <= 1e-5 * w as f32, "inv_freq[{i}] = {} vs {w}", inv[i]);
        }
    }
}
