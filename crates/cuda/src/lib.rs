//! The CUDA executor: runs a model's [`Program`] on one GPU.
//!
//! Dense matmuls go through cuBLAS; every other op is a kernel from the kernel package. The
//! residual stream, projection outputs and routing are f32; weights, the KV cache and matmul
//! inputs are bf16. Supported today: decoder layers with GQA attention (optional q/k/v/o biases,
//! sinks, sliding windows, YaRN or plain RoPE) and MXFP4 experts with top-k-then-softmax routing
//! and the clamped SwiGLU (gpt-oss). Other specs are refused at load.
//!
//! The block store is host memory: blocks the scheduler saves are copied out of the GPU's KV
//! cache and loaded back into it on later prefix hits.

mod weights;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context};
use insystem_core::kvcache::{plan_groups, KvBudget};
use insystem_core::{BatchPlan, BlockCopy, CacheSpec, Executor, GroupSpec, KvKind, Rows, Sampled, StepDelta, StepResult};
use insystem_kvkey::BlockHash;
use insystem_gpu::cudarc::driver::{CudaContext, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use insystem_gpu::{Gemm, KernelPackage};
use insystem_model::{compile, Buf, Instr, Lin, ModelSpec, Program, WeightStore};

use weights::{Ffn, GpuWeights};

#[derive(Clone, Debug)]
pub struct CudaConfig {
    pub kernels: PathBuf,
    pub kv_cache_bytes: usize,
    /// Host memory for the block store (0: no store).
    pub kv_store_bytes: usize,
    pub block_size: usize,
    pub max_num_batched_tokens: usize,
    pub max_num_seqs: usize,
    pub max_model_len: usize,
}

/// Step scratch, sized once for the largest step.
struct Scratch {
    resid: CudaSlice<f32>,
    normed: CudaSlice<u16>,
    qkv: CudaSlice<f32>,
    attn: CudaSlice<u16>,
    delta: CudaSlice<f32>,
    last: CudaSlice<f32>,
    last_bf16: CudaSlice<u16>,
    logits: CudaSlice<f32>,
    router: CudaSlice<f32>,
    topk_idx: CudaSlice<i32>,
    topk_w: CudaSlice<f32>,
    gate_up: CudaSlice<f32>,
    act: CudaSlice<f32>,
    expert_out: CudaSlice<f32>,
    // The step's inputs.
    token_ids: CudaSlice<i32>,
    positions: CudaSlice<i32>,
    slots: Vec<CudaSlice<i32>>,
    tables: Vec<CudaSlice<i32>>,
    tok_bt: CudaSlice<i32>,
    sample_rows: CudaSlice<i32>,
    temperature: CudaSlice<f32>,
    seeds: CudaSlice<u64>,
    /// Per sampled row: whether `allow` limits it, and its bitmask of allowed tokens.
    masked: CudaSlice<i32>,
    allow: CudaSlice<u32>,
    tokens_out: CudaSlice<i32>,
    logprobs_out: CudaSlice<f32>,
}

pub struct CudaExecutor {
    pub spec: ModelSpec,
    program: Program,
    stream: Arc<CudaStream>,
    gemm: Gemm,
    pkg: KernelPackage,
    w: GpuWeights,
    k_cache: Vec<CudaSlice<u16>>,
    v_cache: Vec<CudaSlice<u16>>,
    groups: Vec<GroupSpec>,
    layer_group: Vec<usize>,
    inv_freq: CudaSlice<f32>,
    rope_scale: f32,
    s: Scratch,
    max_tokens: usize,
    max_sampled: usize,
    fingerprint: String,
    cfg: CudaConfig,
    rows: Rows,
    /// The block store: a block's K and V for every layer of its group.
    block_store: HashMap<(BlockHash, u32), Vec<u16>>,
    store_blocks: usize,
    results: VecDeque<StepResult>,
}

fn launch(n: u32, block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

/// RoPE inverse frequencies (with YaRN applied when the spec asks for it) and the factor cos and
/// sin are scaled by.
fn rope_frequencies(spec: &ModelSpec, d: usize) -> (Vec<f32>, f32) {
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
    pub fn load(dir: &Path, cfg: CudaConfig) -> anyhow::Result<Self> {
        let spec = insystem_model::hf::load_spec(dir)?;
        let store = WeightStore::open(dir)?;
        let ctx = CudaContext::new(0).context("CUDA device 0")?;
        let stream = ctx.default_stream();
        let pkg = KernelPackage::load(&ctx, &cfg.kernels)?;
        let gemm = Gemm::new(Arc::clone(&stream))?;
        let w = GpuWeights::load(&stream, &store, &spec).context("loading weights onto the GPU")?;
        let a0 = &spec.layers[0].attn;
        ensure!(spec.layers.iter().all(|l| l.attn.head_dim == a0.head_dim && l.attn.head_dim <= 128 && l.attn.n_heads == a0.n_heads && l.attn.n_kv_heads == a0.n_kv_heads), "the CUDA executor needs one attention shape with head_dim <= 128");
        let layers: Vec<(KvKind, usize)> = spec.layers.iter().map(|l| (l.attn.sliding_window.map_or(KvKind::Full, KvKind::Window), 2 * 2 * l.attn.n_kv_heads * l.attn.head_dim)).collect();
        let (groups, layer_group) = plan_groups(&layers, &KvBudget { bytes: cfg.kv_cache_bytes, block_size: cfg.block_size, max_num_seqs: cfg.max_num_seqs, max_num_batched_tokens: cfg.max_num_batched_tokens, probe_blocks: 0 })?;
        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        for (l, &g) in spec.layers.iter().zip(&layer_group) {
            let n = groups[g].num_blocks * cfg.block_size * l.attn.n_kv_heads * l.attn.head_dim;
            k_cache.push(stream.alloc_zeros::<u16>(n)?);
            v_cache.push(stream.alloc_zeros::<u16>(n)?);
        }
        let (inv, rope_scale) = rope_frequencies(&spec, a0.head_dim);
        let inv_freq = stream.clone_htod(&inv)?;
        let t = cfg.max_num_batched_tokens;
        let max_sampled = cfg.max_num_seqs.min(t);
        let h = spec.hidden;
        let qkv_n = (a0.n_heads + 2 * a0.n_kv_heads) * a0.head_dim;
        let Some(Ffn::Moe { n_experts, top_k, inter, .. }) = w.layers.first().map(|l| &l.ffn) else { bail!("no MoE layer") };
        let (n_experts, top_k, inter) = (*n_experts, *top_k, *inter);
        let max_blocks_per_seq = cfg.max_model_len.div_ceil(cfg.block_size) + 1;
        let s = Scratch {
            resid: stream.alloc_zeros(t * h)?,
            normed: stream.alloc_zeros(t * h)?,
            qkv: stream.alloc_zeros(t * qkv_n)?,
            attn: stream.alloc_zeros(t * a0.n_heads * a0.head_dim)?,
            delta: stream.alloc_zeros(t * h)?,
            last: stream.alloc_zeros(max_sampled * h)?,
            last_bf16: stream.alloc_zeros(max_sampled * h)?,
            logits: stream.alloc_zeros(max_sampled * spec.vocab_size)?,
            router: stream.alloc_zeros(t * n_experts)?,
            topk_idx: stream.alloc_zeros(t * top_k)?,
            topk_w: stream.alloc_zeros(t * top_k)?,
            gate_up: stream.alloc_zeros(t * top_k * 2 * inter)?,
            act: stream.alloc_zeros(t * top_k * inter)?,
            expert_out: stream.alloc_zeros(t * top_k * h)?,
            token_ids: stream.alloc_zeros(t)?,
            positions: stream.alloc_zeros(t)?,
            slots: (0..groups.len()).map(|_| stream.alloc_zeros(t)).collect::<Result<_, _>>()?,
            tables: (0..groups.len()).map(|_| stream.alloc_zeros(cfg.max_num_seqs * max_blocks_per_seq)).collect::<Result<_, _>>()?,
            tok_bt: stream.alloc_zeros(t)?,
            sample_rows: stream.alloc_zeros(max_sampled)?,
            temperature: stream.alloc_zeros(max_sampled)?,
            seeds: stream.alloc_zeros(max_sampled)?,
            masked: stream.alloc_zeros(max_sampled)?,
            allow: stream.alloc_zeros(max_sampled * spec.vocab_size.div_ceil(32))?,
            tokens_out: stream.alloc_zeros(max_sampled)?,
            logprobs_out: stream.alloc_zeros(max_sampled)?,
        };
        let program = compile(&spec, 1)?;
        let fingerprint = format!("{}|{}|kv=bf16|layout=block,kv_head,slot,dim|block={}|shard=1", spec.name, store.content_id(), cfg.block_size);
        let rows = Rows::new(cfg.block_size, groups.len());
        let entry_bytes: usize = layers.iter().map(|l| l.1 * cfg.block_size).sum();
        let store_blocks = cfg.kv_store_bytes / entry_bytes;
        Ok(Self { spec, program, stream, gemm, pkg, w, k_cache, v_cache, groups, layer_group, inv_freq, rope_scale, s, max_tokens: t, max_sampled, fingerprint, cfg, rows, block_store: HashMap::new(), store_blocks, results: VecDeque::new() })
    }

    /// Each layer of `c`'s group and the span of `c`'s block in that layer's cache.
    fn block_spans(&self, c: &BlockCopy) -> Vec<(usize, std::ops::Range<usize>)> {
        let bs = self.cfg.block_size;
        (0..self.spec.layers.len())
            .filter(|&l| self.layer_group[l] == c.group as usize)
            .map(|l| {
                let n = bs * self.spec.layers[l].attn.n_kv_heads * self.spec.layers[l].attn.head_dim;
                (l, c.block as usize * n..(c.block as usize + 1) * n)
            })
            .collect()
    }

    fn read_block(&self, c: &BlockCopy) -> anyhow::Result<Vec<u16>> {
        let mut out = Vec::new();
        for (l, r) in self.block_spans(c) {
            out.extend(self.stream.clone_dtoh(&self.k_cache[l].slice(r.clone()))?);
            out.extend(self.stream.clone_dtoh(&self.v_cache[l].slice(r))?);
        }
        Ok(out)
    }

    fn write_block(&mut self, c: &BlockCopy, data: &[u16]) -> anyhow::Result<()> {
        let mut at = 0;
        for (l, r) in self.block_spans(c) {
            let n = r.len();
            self.stream.memcpy_htod(&data[at..at + n], &mut self.k_cache[l].slice_mut(r.clone()))?;
            self.stream.memcpy_htod(&data[at + n..at + 2 * n], &mut self.v_cache[l].slice_mut(r))?;
            at += 2 * n;
        }
        Ok(())
    }

    /// Copies the step's inputs to the GPU.
    fn upload(&mut self, plan: &BatchPlan) -> anyhow::Result<Vec<(usize, f32, u64, u32)>> {
        let st = &self.stream;
        let n = plan.num_tokens();
        st.memcpy_htod(&plan.token_ids.iter().map(|&x| x as i32).collect::<Vec<_>>(), &mut self.s.token_ids.slice_mut(0..n))?;
        st.memcpy_htod(&plan.positions.iter().map(|&x| x as i32).collect::<Vec<_>>(), &mut self.s.positions.slice_mut(0..n))?;
        for g in 0..self.groups.len() {
            st.memcpy_htod(&plan.slot_mapping[g].iter().map(|&x| x as i32).collect::<Vec<_>>(), &mut self.s.slots[g].slice_mut(0..n))?;
            let t = &plan.block_tables[g];
            ensure!(t.len() <= self.s.tables[g].len(), "block tables exceed their buffer");
            st.memcpy_htod(&t.iter().map(|&x| x as i32).collect::<Vec<_>>(), &mut self.s.tables[g].slice_mut(0..t.len().max(1)))?;
        }
        let mut tok_bt = vec![0i32; n];
        let mut sampled = Vec::new();
        for q in &plan.seqs {
            for i in 0..q.q_len {
                tok_bt[(q.q_start + i) as usize] = q.bt_start as i32;
            }
            if let Some(sp) = q.sample {
                ensure!(sp.top_k == 0 && sp.top_p >= 1.0, "top-k and top-p sampling are not implemented on the CUDA executor");
                for r in 0..q.n_sample {
                    sampled.push(((q.q_start + q.q_len - q.n_sample + r) as usize, sp.temperature, sp.rng_seed, q.mask.as_deref(), sp.top_logprobs));
                }
            }
        }
        ensure!(sampled.len() <= self.max_sampled, "{} sampled rows exceed {}", sampled.len(), self.max_sampled);
        st.memcpy_htod(&tok_bt, &mut self.s.tok_bt.slice_mut(0..n))?;
        if !sampled.is_empty() {
            let m = sampled.len();
            st.memcpy_htod(&sampled.iter().map(|s| s.0 as i32).collect::<Vec<_>>(), &mut self.s.sample_rows.slice_mut(0..m))?;
            st.memcpy_htod(&sampled.iter().map(|s| s.1).collect::<Vec<_>>(), &mut self.s.temperature.slice_mut(0..m))?;
            st.memcpy_htod(&sampled.iter().map(|s| s.2).collect::<Vec<_>>(), &mut self.s.seeds.slice_mut(0..m))?;
            st.memcpy_htod(&sampled.iter().map(|s| s.3.is_some() as i32).collect::<Vec<_>>(), &mut self.s.masked.slice_mut(0..m))?;
            if sampled.iter().any(|s| s.3.is_some()) {
                let words = self.spec.vocab_size.div_ceil(32);
                let mut bits = vec![0u32; m * words];
                for (r, s) in sampled.iter().enumerate() {
                    let a = s.3.unwrap_or_default();
                    let n = a.len().min(words);
                    bits[r * words..r * words + n].copy_from_slice(&a[..n]);
                }
                st.memcpy_htod(&bits, &mut self.s.allow.slice_mut(0..m * words))?;
            }
        }
        Ok(sampled.into_iter().map(|s| (s.0, s.1, s.2, s.4)).collect())
    }

    fn forward(&mut self, plan: &BatchPlan) -> anyhow::Result<Vec<Sampled>> {
        let t = plan.num_tokens();
        ensure!(t <= self.max_tokens, "step of {t} tokens exceeds {}", self.max_tokens);
        let sampled = self.upload(plan)?;
        let ns = sampled.len();
        let instrs = std::mem::take(&mut self.program.instrs);
        let mut out = Ok(());
        for ins in &instrs {
            out = self.run(ins, t, ns);
            if out.is_err() {
                break;
            }
        }
        self.program.instrs = instrs;
        out?;
        if ns == 0 {
            return Ok(Vec::new());
        }
        let mut toks = vec![0i32; ns];
        let mut lps = vec![0f32; ns];
        self.stream.memcpy_dtoh(&self.s.tokens_out.slice(0..ns), &mut toks)?;
        self.stream.memcpy_dtoh(&self.s.logprobs_out.slice(0..ns), &mut lps)?;
        let v = self.spec.vocab_size;
        let mut row = vec![0f32; v];
        let mut out = Vec::with_capacity(ns);
        for (i, (t, l)) in toks.into_iter().zip(lps).enumerate() {
            // Reported alternatives come from the row's logits, copied back only when asked for.
            let k = sampled[i].3 as usize;
            let top = if k > 0 {
                self.stream.memcpy_dtoh(&self.s.logits.slice(i * v..(i + 1) * v), &mut row)?;
                insystem_core::plan::top_logprobs(&row, k)
            } else {
                Vec::new()
            };
            out.push(Sampled { token: t as u32, logprob: l, top });
        }
        Ok(out)
    }

    fn run(&mut self, ins: &Instr, t: usize, ns: usize) -> anyhow::Result<()> {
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

    fn moe(&mut self, layer: usize, t: usize) -> anyhow::Result<()> {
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

impl Executor for CudaExecutor {
    fn store_read(&self, hash: &BlockHash, group: u32) -> Option<Vec<u16>> {
        self.block_store.get(&(*hash, group)).cloned()
    }

    fn store_write(&mut self, hash: BlockHash, group: u32, data: Vec<u16>) {
        self.block_store.insert((hash, group), data);
    }

    fn cache_spec(&self) -> CacheSpec {
        CacheSpec { block_size: self.cfg.block_size, groups: self.groups.clone(), store_blocks: self.store_blocks, fingerprint: self.fingerprint.clone() }
    }

    /// Runs the step and waits for it; `wait` then returns its result.
    fn submit(&mut self, delta: StepDelta) -> anyhow::Result<()> {
        for h in &delta.evicts {
            self.block_store.retain(|(k, _), _| k != h);
        }
        for c in &delta.saves {
            let data = self.read_block(c)?;
            self.block_store.insert((c.hash, c.group), data);
        }
        let mut failed_loads = Vec::new();
        for l in &delta.loads {
            match self.block_store.get(&(l.copy.hash, l.copy.group)).cloned() {
                Some(data) => self.write_block(&l.copy, &data)?,
                None => failed_loads.push(l.seq),
            }
        }
        failed_loads.dedup();
        let plan = self.rows.apply(&delta)?;
        let sampled = if plan.num_tokens() > 0 { self.forward(&plan)? } else { Vec::new() };
        let mut res = self.rows.finish(&plan, &sampled)?;
        res.failed_loads = failed_loads;
        self.results.push_back(res);
        Ok(())
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        self.results.pop_front().ok_or_else(|| anyhow::anyhow!("wait with no step submitted"))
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
