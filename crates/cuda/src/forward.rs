//! The forward pass: the program's instructions as kernel launches and cuBLAS matmuls on the
//! executor's stream.

use std::sync::Arc;

use anyhow::{bail, ensure};
use insystem_gpu::cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

use crate::staging::TIMED;
use insystem_model::{Buf, Instr, Lin, ModelSpec};

use crate::weights::Ffn;
use crate::CudaExecutor;

/// Step scratch, sized once for the largest step.
pub(crate) struct Scratch {
    pub(crate) resid: CudaSlice<f32>,
    pub(crate) normed: CudaSlice<u16>,
    pub(crate) qkv: CudaSlice<f32>,
    pub(crate) attn: CudaSlice<u16>,
    pub(crate) delta: CudaSlice<f32>,
    pub(crate) last: CudaSlice<f32>,
    pub(crate) last_bf16: CudaSlice<u16>,
    pub(crate) logits: CudaSlice<f32>,
    pub(crate) router: CudaSlice<f32>,
    pub(crate) topk_idx: CudaSlice<i32>,
    pub(crate) topk_w: CudaSlice<f32>,
    pub(crate) gate_up: CudaSlice<f32>,
    pub(crate) act: CudaSlice<f32>,
    pub(crate) expert_out: CudaSlice<f32>,
    // The step's inputs.
    pub(crate) token_ids: CudaSlice<i32>,
    /// Per token, the previous step's sampled row its id comes from, or -1.
    pub(crate) fill_src: CudaSlice<i32>,
    pub(crate) positions: CudaSlice<i32>,
    pub(crate) slots: Vec<CudaSlice<i32>>,
    pub(crate) tables: Vec<CudaSlice<i32>>,
    pub(crate) tok_bt: CudaSlice<i32>,
    pub(crate) sample_rows: CudaSlice<i32>,
    pub(crate) temperature: CudaSlice<f32>,
    pub(crate) seeds: CudaSlice<u64>,
    /// Per sampled row: whether `allow` limits it, and its bitmask of allowed tokens.
    pub(crate) masked: CudaSlice<i32>,
    pub(crate) allow: CudaSlice<u32>,
    pub(crate) tokens_out: CudaSlice<i32>,
    pub(crate) logprobs_out: CudaSlice<f32>,
}

pub(crate) fn launch(n: u32, block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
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
    /// Queues the program over `t` staged tokens with `ns` sampled rows.
    pub(crate) fn forward(&mut self, t: usize, ns: usize) -> anyhow::Result<()> {
        ensure!(t <= self.max_tokens, "step of {t} tokens exceeds {}", self.max_tokens);
        let n = t as i32;
        self.mark("fill")?;
        let mut b = self.stream.launch_builder(self.pkg.get("fill_tokens")?);
        b.arg(&mut self.s.token_ids).arg(&self.s.fill_src).arg(&self.s.tokens_out).arg(&n);
        unsafe { b.launch(launch((t as u32).div_ceil(256), 256)) }?;
        let instrs = std::mem::take(&mut self.program.instrs);
        let mut out = Ok(());
        for ins in &instrs {
            out = self.mark(&ins.label()).and_then(|_| self.run(ins, t, ns));
            if out.is_err() {
                break;
            }
        }
        self.program.instrs = instrs;
        out
    }

    /// Records a timing event labelled `label` when the step is op-timed.
    fn mark(&mut self, label: &str) -> anyhow::Result<()> {
        if let Some(m) = self.marks.as_mut() {
            m.push((label.to_string(), self.stream.record_event(Some(TIMED))?));
        }
        Ok(())
    }

    pub(crate) fn run(&mut self, ins: &Instr, t: usize, ns: usize) -> anyhow::Result<()> {
        let st = Arc::clone(&self.stream);
        let h = self.spec.hidden as i32;
        let eps = self.spec.norm_eps;
        let a = &self.spec.layers[0].attn;
        let (nh, nkv, d) = (a.n_heads as i32, a.n_kv_heads as i32, a.head_dim as i32);
        let tn = t as u32;
        match *ins {
            Instr::Embed => {
                let mut b = st.launch_builder(self.pkg.get("embed_bf16")?);
                b.arg(&self.s.token_ids).arg(&self.w.embed).arg(&mut self.s.resid).arg(&h);
                unsafe { b.launch(launch(tn, 256)) }?;
            }
            Instr::RmsNorm { layer } => {
                let mut b = st.launch_builder(self.pkg.get("rmsnorm_bf16")?);
                b.arg(&self.s.resid).arg(&self.w.layers[layer].attn_norm).arg(&mut self.s.normed).arg(&h).arg(&eps);
                unsafe { b.launch(launch(tn, 256)) }?;
            }
            Instr::AddRmsNorm { layer, ffn } => {
                let lw = &self.w.layers[layer];
                let w = if ffn { &lw.ffn_norm } else { &lw.attn_norm };
                let mut b = st.launch_builder(self.pkg.get("add_rmsnorm_bf16")?);
                b.arg(&mut self.s.resid).arg(&self.s.delta).arg(w).arg(&mut self.s.normed).arg(&h).arg(&eps);
                unsafe { b.launch(launch(tn, 256)) }?;
            }
            Instr::Linear { layer, lin, src, dst } => {
                let lw = &self.w.layers[layer];
                let (w, bias, n, k) = match lin {
                    Lin::Qkv => (&lw.qkv, lw.qkv_bias.as_ref(), lw.qkv_n, self.spec.hidden),
                    Lin::O => (&lw.o, lw.o_bias.as_ref(), self.spec.hidden, (nh * d) as usize),
                    Lin::LmHead => (&self.w.lm_head, None, self.spec.vocab_size, self.spec.hidden),
                    Lin::GateUp | Lin::Down => bail!("dense FFN is not implemented on the CUDA executor"),
                };
                let m = if lin == Lin::LmHead { ns } else { t };
                if m == 0 {
                    return Ok(());
                }
                let x = match src {
                    Buf::Normed => &self.s.normed,
                    Buf::Attn => &self.s.attn,
                    Buf::Last => &self.s.last_bf16,
                    other => bail!("no bf16 input buffer for {other:?}"),
                };
                let y = match dst {
                    Buf::Qkv => &mut self.s.qkv,
                    Buf::Delta => &mut self.s.delta,
                    Buf::Logits => &mut self.s.logits,
                    other => bail!("no output buffer for {other:?}"),
                };
                self.gemm.bf16_f32(x, w, y, m, n, k)?;
                if let Some(bias) = bias {
                    let ni = n as i32;
                    let mut b = st.launch_builder(self.pkg.get("bias_add_f32")?);
                    b.arg(y).arg(bias).arg(&ni);
                    unsafe { b.launch(launch(m as u32, 256)) }?;
                }
            }
            Instr::QkNormRope { layer } => {
                ensure!(!self.spec.layers[layer].attn.qk_norm, "q/k norm is not implemented on the CUDA executor");
                let mut b = st.launch_builder(self.pkg.get("rope_f32")?);
                b.arg(&mut self.s.qkv).arg(&self.s.positions).arg(&self.inv_freq).arg(&self.rope_scale).arg(&nh).arg(&nkv).arg(&d);
                unsafe { b.launch(launch(tn, 256)) }?;
            }
            Instr::KvWrite { layer } => {
                let g = self.layer_group[layer];
                let bs = self.cfg.block_size as i32;
                let mut b = st.launch_builder(self.pkg.get("kv_write_bf16")?);
                b.arg(&self.s.qkv).arg(&self.s.slots[g]).arg(&mut self.k_cache[layer]).arg(&mut self.v_cache[layer]).arg(&nh).arg(&nkv).arg(&d).arg(&bs);
                unsafe { b.launch(launch(tn, 256)) }?;
            }
            Instr::Attention { layer } => {
                let g = self.layer_group[layer];
                let bs = self.cfg.block_size as i32;
                let window = self.spec.layers[layer].attn.sliding_window.unwrap_or(0) as i32;
                let scale = 1.0 / (d as f32).sqrt();
                let null = 0u64;
                let mut b = st.launch_builder(self.pkg.get("attention_bf16")?);
                b.arg(&self.s.qkv).arg(&self.s.positions).arg(&self.s.tok_bt).arg(&self.s.tables[g]).arg(&self.k_cache[layer]).arg(&self.v_cache[layer]);
                match &self.w.layers[layer].sinks {
                    Some(s) => b.arg(s),
                    None => b.arg(&null),
                };
                b.arg(&mut self.s.attn).arg(&nh).arg(&nkv).arg(&d).arg(&bs).arg(&window).arg(&scale);
                let cfg = LaunchConfig { grid_dim: (tn, nh as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                unsafe { b.launch(cfg) }?;
            }
            Instr::Moe { layer } => self.moe(layer, t)?,
            Instr::AllReduce { .. } => anyhow::bail!("the CUDA executor runs unsharded models only"),
            Instr::SiluMul { .. } => bail!("dense FFN is not implemented on the CUDA executor"),
            Instr::GatherLast => {
                if ns == 0 {
                    return Ok(());
                }
                let mut b = st.launch_builder(self.pkg.get("gather_add_f32")?);
                b.arg(&self.s.resid).arg(&self.s.delta).arg(&self.s.sample_rows).arg(&mut self.s.last).arg(&h);
                unsafe { b.launch(launch(ns as u32, 256)) }?;
            }
            Instr::FinalNorm => {
                if ns == 0 {
                    return Ok(());
                }
                let mut b = st.launch_builder(self.pkg.get("rmsnorm_bf16")?);
                b.arg(&self.s.last).arg(&self.w.final_norm).arg(&mut self.s.last_bf16).arg(&h).arg(&eps);
                unsafe { b.launch(launch(ns as u32, 256)) }?;
            }
            Instr::Sample => {
                if ns == 0 {
                    return Ok(());
                }
                let v = self.spec.vocab_size as i32;
                let words = self.spec.vocab_size.div_ceil(32) as i32;
                let mut b = st.launch_builder(self.pkg.get("sample_rows")?);
                b.arg(&self.s.logits).arg(&self.s.temperature).arg(&self.s.seeds).arg(&self.s.masked).arg(&self.s.allow).arg(&words).arg(&mut self.s.tokens_out).arg(&mut self.s.logprobs_out).arg(&v);
                unsafe { b.launch(launch(ns as u32, 1024)) }?;
            }
        }
        Ok(())
    }

    pub(crate) fn moe(&mut self, layer: usize, t: usize) -> anyhow::Result<()> {
        let st = Arc::clone(&self.stream);
        let Ffn::Moe { router, router_bias, gu_blocks, gu_scales, gu_bias, down_blocks, down_scales, down_bias, n_experts, top_k, inter, alpha, limit } = &self.w.layers[layer].ffn;
        let (e, k, i, h) = (*n_experts as i32, *top_k as i32, *inter as i32, self.spec.hidden as i32);
        self.gemm.bf16_f32(&self.s.normed, router, &mut self.s.router, t, *n_experts, self.spec.hidden)?;
        if let Some(bias) = router_bias {
            let mut b = st.launch_builder(self.pkg.get("bias_add_f32")?);
            b.arg(&mut self.s.router).arg(bias).arg(&e);
            unsafe { b.launch(launch(t as u32, 128)) }?;
        }
        let mut b = st.launch_builder(self.pkg.get("topk_softmax")?);
        b.arg(&self.s.router).arg(&mut self.s.topk_idx).arg(&mut self.s.topk_w).arg(&e).arg(&k);
        unsafe { b.launch(launch(t as u32, 32)) }?;
        let pairs = (t * *top_k) as u32;
        let mut b = st.launch_builder(self.pkg.get("moe_gate_up_mxfp4")?);
        b.arg(&self.s.normed).arg(&self.s.topk_idx).arg(gu_blocks).arg(gu_scales).arg(gu_bias).arg(&mut self.s.gate_up).arg(&h).arg(&i).arg(&k);
        unsafe { b.launch(LaunchConfig { grid_dim: (pairs, (2 * *inter as u32).div_ceil(256), 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        let mut b = st.launch_builder(self.pkg.get("clamped_swiglu")?);
        b.arg(&self.s.gate_up).arg(&mut self.s.act).arg(&i).arg(alpha).arg(limit);
        unsafe { b.launch(launch(pairs, 256)) }?;
        let mut b = st.launch_builder(self.pkg.get("moe_down_mxfp4")?);
        b.arg(&self.s.act).arg(&self.s.topk_idx).arg(down_blocks).arg(down_scales).arg(down_bias).arg(&mut self.s.expert_out).arg(&h).arg(&i);
        unsafe { b.launch(LaunchConfig { grid_dim: (pairs, (h as u32).div_ceil(256), 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        let mut b = st.launch_builder(self.pkg.get("moe_combine")?);
        b.arg(&self.s.expert_out).arg(&self.s.topk_w).arg(&mut self.s.delta).arg(&h).arg(&k);
        unsafe { b.launch(launch(t as u32, 256)) }?;
        Ok(())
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
