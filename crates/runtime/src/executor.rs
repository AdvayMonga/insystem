use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Context;
use std::collections::VecDeque;

use insystem_core::attnstats::AttnStats;
use insystem_core::kvcache::KvBudget;
use insystem_core::{BatchPlan, BlockCopy, BlockStore, CacheSpec, Executor, GroupSpec, KvKind, Rows, Sampled, SamplerSpec, SeqSlice, StepDelta, StepResult};
use insystem_kernels::attention::{AttnArgs, AttnSeq};
use insystem_kernels::ops::{self, RopeTable};
use insystem_kernels::par::{par_for, SendPtr};
use insystem_kernels::{KernelSet, PackedWeight};

use crate::blockstore::ShmStore;
use insystem_core::OpTimes;
use insystem_model::{compile, startup, Activation, Buf, FfnSpec, Instr, Lin, ModelSpec, Program, Routing, Shard, WeightStore};
use crate::comm::Comm;
use crate::sampler::sample;
use crate::weights::{FfnW, ModelWeights};

#[derive(Clone, Debug)]
pub struct ExecutorConfig {
    pub kv_cache_bytes: usize,
    /// Memory for the block store, the tier behind the KV cache (0: no store).
    pub kv_store_bytes: usize,
    /// Disk for the block store's disk tier, behind its memory, and the directory it uses.
    pub kv_disk_bytes: usize,
    pub kv_disk_dir: Option<std::path::PathBuf>,
    pub block_size: usize,
    pub max_num_batched_tokens: usize,
    pub max_num_seqs: usize,
    pub max_model_len: usize,
    pub matmul: String,
    pub attention: String,
    pub profile: bool,
    /// A PEFT LoRA adapter directory merged into the weights at load.
    pub lora: Option<std::path::PathBuf>,
}

impl Default for ExecutorConfig {
    fn default() -> Self {
        Self {
            kv_cache_bytes: 2 << 30,
            kv_store_bytes: 0,
            kv_disk_bytes: 0,
            kv_disk_dir: None,
            block_size: 16,
            max_num_batched_tokens: 512,
            max_num_seqs: 64,
            max_model_len: 4096,
            matmul: insystem_kernels::registry::DEFAULT_MATMUL.into(),
            attention: insystem_kernels::registry::DEFAULT_ATTENTION.into(),
            profile: false,
            lora: None,
        }
    }
}

#[derive(Default)]
struct Bufs {
    resid: Vec<f32>,
    normed: Vec<f32>,
    qkv: Vec<f32>,
    attn: Vec<f32>,
    delta: Vec<f32>,
    gate_up: Vec<f32>,
    act: Vec<f32>,
    last: Vec<f32>,
    logits: Vec<f32>,
}

impl Bufs {
    fn get(&mut self, b: Buf) -> &mut Vec<f32> {
        match b {
            Buf::Resid => &mut self.resid,
            Buf::Normed => &mut self.normed,
            Buf::Qkv => &mut self.qkv,
            Buf::Attn => &mut self.attn,
            Buf::Delta => &mut self.delta,
            Buf::GateUp => &mut self.gate_up,
            Buf::Act => &mut self.act,
            Buf::Last => &mut self.last,
            Buf::Logits => &mut self.logits,
        }
    }

    /// Fills every buffer with NaN, so a pass's result holds nothing from an earlier pass.
    fn poison(&mut self) {
        for b in [&mut self.resid, &mut self.normed, &mut self.qkv, &mut self.attn, &mut self.delta, &mut self.gate_up, &mut self.act, &mut self.last, &mut self.logits] {
            b.fill(f32::NAN);
        }
    }
}

pub struct CpuExecutor {
    pub spec: ModelSpec,
    pub program: Program,
    pub weights: ModelWeights,
    pub kernels: KernelSet,
    store: WeightStore,
    cfg: ExecutorConfig,
    /// Per layer, K and V of every block of the layer's KV group (probe blocks last).
    k_cache: Vec<Vec<u16>>,
    v_cache: Vec<Vec<u16>>,
    groups: Vec<GroupSpec>,
    layer_group: Vec<usize>,
    probe_blocks: usize,
    rope: RopeTable,
    bufs: Bufs,
    rows: Rows,
    /// The block store: a block's K and V for every layer of its group.
    block_store: Option<ShmStore>,
    store_blocks: usize,
    disk_blocks: usize,
    results: VecDeque<StepResult>,
    pub profile: Option<OpTimes>,
    /// Where attention went, from a probe every `ATTN_PROBE_EVERY` forward passes.
    pub attention: AttnStats,
    forwards: u64,
    /// The sequence this pass probes, in every layer, at its last token.
    probing: Option<usize>,
    /// Time spent probing in the current instruction, kept out of op timings.
    probe_time: Duration,
    /// This executor's part of the model, and the other ranks' link when it is split.
    shard: Shard,
    comm: Option<Box<dyn Comm>>,
}

/// Lengths of the kernel check's probe sequences, longest first.
const PROBE_LENS: [usize; 3] = [48, 29, 11];
/// Forward passes per attention probe.
const ATTN_PROBE_EVERY: u64 = 64;

/// A zeroed buffer whose pages are all touched now, so no step pays first-touch page faults.
fn prefaulted(n: usize) -> Vec<u16> {
    use rayon::prelude::*;
    // The allocation's pages are mapped lazily; writing them from every thread maps them now.
    let mut v = vec![0u16; n];
    v.par_chunks_mut(1 << 16).for_each(|c| c.fill(0));
    v
}

fn ensure_len(v: &mut Vec<f32>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

impl CpuExecutor {
    pub fn load(dir: &Path, cfg: ExecutorConfig) -> anyhow::Result<Self> {
        let spec = insystem_model::hf::load_spec(dir)?;
        let store = startup::time("open", || WeightStore::open_with(dir, cfg.lora.as_deref()))?;
        Self::from_parts(spec, store, cfg)
    }

    pub fn from_parts(spec: ModelSpec, store: WeightStore, cfg: ExecutorConfig) -> anyhow::Result<Self> {
        Self::build(spec, store, cfg, None)
    }

    /// Rank `comm.rank()` of `spec` split over `comm.size()` ranks; its KV cache holds its own
    /// KV heads, under `cfg.kv_cache_bytes`.
    pub fn rank(spec: ModelSpec, store: WeightStore, cfg: ExecutorConfig, comm: Box<dyn Comm>) -> anyhow::Result<Self> {
        Self::build(spec, store, cfg, Some(comm))
    }

    fn build(spec: ModelSpec, store: WeightStore, cfg: ExecutorConfig, comm: Option<Box<dyn Comm>>) -> anyhow::Result<Self> {
        supported_on_cpu(&spec)?;
        let shard = comm.as_ref().map_or(Shard::WHOLE, |c| Shard { rank: c.rank(), size: c.size() });
        let spec = spec.sharded(shard.size)?;
        let kernels = KernelSet::by_names(&cfg.matmul, &cfg.attention).map_err(anyhow::Error::msg)?;
        let probe_blocks = PROBE_LENS.iter().map(|n| n.div_ceil(cfg.block_size)).sum();
        // The KV cache's pages are mapped while the weights load: neither needs the other.
        let (weights, kv) = rayon::join(
            || startup::time("weights", || ModelWeights::load(&store, &spec, kernels.matmul, shard)),
            || {
                startup::time("kv_cache", || -> anyhow::Result<_> {
                    let (groups, layer_group) = kv_groups(&spec, &cfg, probe_blocks)?;
                    let mut k_cache = Vec::new();
                    let mut v_cache = Vec::new();
                    for (l, &g) in spec.layers.iter().zip(&layer_group) {
                        let n = (groups[g].num_blocks + probe_blocks) * cfg.block_size * l.attn.n_kv_heads * l.attn.head_dim;
                        k_cache.push(prefaulted(n));
                        v_cache.push(prefaulted(n));
                    }
                    Ok((groups, layer_group, k_cache, v_cache))
                })
            },
        );
        let weights = weights.context("loading weights")?;
        let (groups, layer_group, k_cache, v_cache) = kv?;
        let d = spec.layers[0].attn.head_dim;
        let rope = RopeTable::new(spec.rope.rotary_dim.unwrap_or(d), spec.rope.theta, cfg.max_model_len.min(spec.max_position).max(PROBE_LENS[0]), spec.rope.llama3_scaling);
        let program = compile(&spec, shard.size)?;
        let profile = cfg.profile.then(OpTimes::default);
        let mut rows = Rows::new(cfg.block_size, groups.len());
        rows.max_step_tokens = cfg.max_num_batched_tokens;
        let entry_bytes: usize = spec.layers.iter().map(|l| 2 * 2 * l.attn.n_kv_heads * l.attn.head_dim * cfg.block_size).sum();
        let store_blocks = cfg.kv_store_bytes / entry_bytes;
        let disk_blocks = if store_blocks > 0 && cfg.kv_disk_dir.is_some() { cfg.kv_disk_bytes / entry_bytes } else { 0 };
        let block_store = if store_blocks > 0 {
            let entry_len = (0..groups.len()).map(|g| spec.layers.iter().zip(&layer_group).filter(|(_, &lg)| lg == g).map(|(l, _)| 2 * l.attn.n_kv_heads * l.attn.head_dim * cfg.block_size).sum()).collect();
            // Ranks of a split model each keep their share of an entry in their own directory.
            let dir = cfg.kv_disk_dir.as_ref().map(|d| if shard.size > 1 { d.join(format!("rank{}", shard.rank)) } else { d.clone() });
            let disk = match dir {
                Some(d) if disk_blocks > 0 => Some(insystem_core::DiskTier::new(&d)?),
                _ => None,
            };
            Some(ShmStore::new(store_blocks, entry_len, disk)?)
        } else {
            None
        };
        Ok(Self { spec, program, weights, kernels, store, cfg, k_cache, v_cache, groups, layer_group, probe_blocks, rope, bufs: Bufs::default(), rows, block_store, store_blocks, disk_blocks, results: VecDeque::new(), profile, attention: AttnStats::default(), forwards: 0, probing: None, probe_time: Duration::ZERO, shard, comm })
    }

    pub fn config(&self) -> &ExecutorConfig {
        &self.cfg
    }

    fn lin(&self, layer: usize, lin: Lin) -> &PackedWeight {
        match lin {
            Lin::Qkv => &self.weights.layers[layer].qkv,
            Lin::O => &self.weights.layers[layer].o,
            Lin::LmHead => &self.weights.lm_head,
            Lin::GateUp => match &self.weights.layers[layer].ffn {
                FfnW::Dense { gate_up, .. } => gate_up,
                FfnW::Moe { .. } => unreachable!("dense op on MoE layer"),
            },
            Lin::Down => match &self.weights.layers[layer].ffn {
                FfnW::Dense { down, .. } => down,
                FfnW::Moe { .. } => unreachable!("dense op on MoE layer"),
            },
        }
    }

    fn run_instr(&mut self, ins: &Instr, plan: &BatchPlan, attn_seqs: &[Vec<AttnSeq>], sampled: &[(usize, SamplerSpec, Option<&[u32]>)], out: &mut Vec<Sampled>) {
        let t = plan.num_tokens();
        let s = sampled.len();
        let h = self.spec.hidden;
        let eps = self.spec.norm_eps;
        match *ins {
            Instr::Embed => {
                ensure_len(&mut self.bufs.resid, t * h);
                ops::embedding(&plan.token_ids, &self.weights.embed, h, &mut self.bufs.resid[..t * h]);
            }
            Instr::RmsNorm { layer } => {
                ensure_len(&mut self.bufs.normed, t * h);
                ops::rmsnorm(&self.bufs.resid[..t * h], &self.weights.layers[layer].attn_norm, eps, &mut self.bufs.normed[..t * h]);
            }
            Instr::AddRmsNorm { layer, ffn } => {
                ensure_len(&mut self.bufs.normed, t * h);
                let lw = &self.weights.layers[layer];
                let w = if ffn { &lw.ffn_norm } else { &lw.attn_norm };
                ops::add_rmsnorm(&mut self.bufs.resid[..t * h], &self.bufs.delta[..t * h], w, eps, &mut self.bufs.normed[..t * h]);
            }
            Instr::Linear { layer, lin, src, dst } => {
                let m = if lin == Lin::LmHead { s } else { t };
                if m == 0 {
                    return;
                }
                let mut d = std::mem::take(self.bufs.get(dst));
                let x = std::mem::take(self.bufs.get(src));
                let w = self.lin(layer, lin);
                ensure_len(&mut d, m * w.n);
                (self.kernels.matmul.run)(&x[..m * w.k], m, w, &mut d[..m * w.n]);
                if lin == Lin::Qkv {
                    if let Some(b) = &self.weights.layers[layer].qkv_bias {
                        for row in d[..m * w.n].chunks_exact_mut(w.n) {
                            ops::add_inplace(row, b);
                        }
                    }
                }
                *self.bufs.get(src) = x;
                *self.bufs.get(dst) = d;
            }
            Instr::QkNormRope { layer } => {
                let a = &self.spec.layers[layer].attn;
                let (nh, nkv, d) = (a.n_heads, a.n_kv_heads, a.head_dim);
                let stride = (nh + 2 * nkv) * d;
                let lw = &self.weights.layers[layer];
                let qkv = &mut self.bufs.qkv[..t * stride];
                let norms = lw.q_norm.as_deref().zip(lw.k_norm.as_deref());
                ops::qk_norm_rope(qkv, stride, nh, nkv, d, norms, eps, &plan.positions, &self.rope);
            }
            Instr::KvWrite { layer } => {
                let a = &self.spec.layers[layer].attn;
                let (nh, nkv, d) = (a.n_heads, a.n_kv_heads, a.head_dim);
                let stride = (nh + 2 * nkv) * d;
                let w = nkv * d;
                let (kc, vc) = (&mut self.k_cache[layer], &mut self.v_cache[layer]);
                for (r, &slot) in plan.slot_mapping[self.layer_group[layer]].iter().enumerate() {
                    let row = &self.bufs.qkv[r * stride..(r + 1) * stride];
                    let slot = slot as usize;
                    for g in 0..nkv {
                        let o = insystem_kernels::attention::kv_offset(slot, g, nkv, d, self.cfg.block_size);
                        for (dst, &x) in kc[o..o + d].iter_mut().zip(&row[nh * d + g * d..nh * d + (g + 1) * d]) {
                            *dst = insystem_kernels::f32_to_bf16(x);
                        }
                        for (dst, &x) in vc[o..o + d].iter_mut().zip(&row[nh * d + w + g * d..nh * d + w + (g + 1) * d]) {
                            *dst = insystem_kernels::f32_to_bf16(x);
                        }
                    }
                }
            }
            Instr::Attention { layer } => {
                let a = &self.spec.layers[layer].attn;
                let (nh, nkv, d) = (a.n_heads, a.n_kv_heads, a.head_dim);
                let stride = (nh + 2 * nkv) * d;
                ensure_len(&mut self.bufs.attn, t * nh * d);
                let args = AttnArgs {
                    q: &self.bufs.qkv[..t * stride],
                    q_stride: stride,
                    k_cache: &self.k_cache[layer],
                    v_cache: &self.v_cache[layer],
                    out: SendPtr(self.bufs.attn.as_mut_ptr()),
                    seqs: &attn_seqs[self.layer_group[layer]],
                    n_heads: nh,
                    n_kv_heads: nkv,
                    head_dim: d,
                    block_size: self.cfg.block_size,
                    scale: 1.0 / (d as f32).sqrt(),
                    window: a.sliding_window,
                };
                (self.kernels.attention.run)(&args);
                if let Some(si) = self.probing {
                    let t0 = Instant::now();
                    let (first, mass) = insystem_kernels::attention::block_mass(&args, si);
                    let pos = args.seqs[si].ctx_len - 1;
                    self.attention.record(a.sliding_window.is_some(), first, &mass, 0.0, pos, self.cfg.block_size);
                    self.probe_time += t0.elapsed();
                }
            }
            Instr::SiluMul { inter } => {
                ensure_len(&mut self.bufs.act, t * inter);
                ops::silu_mul(&self.bufs.gate_up[..t * 2 * inter], inter, &mut self.bufs.act[..t * inter]);
            }
            Instr::Moe { layer } => self.moe(layer, t),
            Instr::AllReduce { buf } => {
                // Partial sums are `[T, hidden]` rows.
                let comm = self.comm.as_ref().expect("a sharded program runs with a comm");
                comm.all_reduce_sum(&mut self.bufs.get(buf)[..t * h]);
            }
            Instr::GatherLast => {
                ensure_len(&mut self.bufs.last, s * h);
                for (i, &(row, ..)) in sampled.iter().enumerate() {
                    let dst = &mut self.bufs.last[i * h..(i + 1) * h];
                    for ((o, &a), &b) in dst.iter_mut().zip(&self.bufs.resid[row * h..(row + 1) * h]).zip(&self.bufs.delta[row * h..(row + 1) * h]) {
                        *o = a + b;
                    }
                }
            }
            Instr::FinalNorm => {
                if s == 0 {
                    return;
                }
                let src = self.bufs.last[..s * h].to_vec();
                ops::rmsnorm(&src, &self.weights.final_norm, eps, &mut self.bufs.last[..s * h]);
            }
            Instr::Sample => {
                let v = self.spec.vocab_size;
                let mut res = vec![Sampled { token: 0, logprob: 0.0, top: vec![] }; s];
                let rp = SendPtr(res.as_mut_ptr());
                let logits = &self.bufs.logits;
                par_for(s, |i| {
                    let r = sample(&logits[i * v..(i + 1) * v], &sampled[i].1, sampled[i].2);
                    // SAFETY: each index is written by one task.
                    unsafe { *rp.add(i) = r };
                });
                *out = res;
            }
        }
    }

    fn moe(&mut self, layer: usize, t: usize) {
        let h = self.spec.hidden;
        let FfnSpec::Moe { n_experts, top_k, intermediate, routing: Routing::SoftmaxTopK { normalize: norm_topk_prob }, .. } = self.spec.layers[layer].ffn else { unreachable!() };
        let FfnW::Moe { router, experts } = &self.weights.layers[layer].ffn else { unreachable!() };
        // This rank's experts; the others' contributions arrive with the all-reduce.
        let mine = self.shard.part(n_experts);
        let mm = self.kernels.matmul.run;
        let normed = &self.bufs.normed[..t * h];
        let mut logits = vec![0f32; t * n_experts];
        mm(normed, t, router, &mut logits);
        let mut assign: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_experts];
        for r in 0..t {
            let row = &logits[r * n_experts..(r + 1) * n_experts];
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = row.iter().map(|v| (v - mx).exp()).collect();
            let z: f32 = p.iter().sum();
            let mut idx: Vec<usize> = (0..n_experts).collect();
            idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            let top = &idx[..top_k];
            let norm = if norm_topk_prob { top.iter().map(|&e| p[e]).sum::<f32>() } else { z };
            for &e in top {
                assign[e].push((r, p[e] / norm));
            }
        }
        ensure_len(&mut self.bufs.delta, t * h);
        let delta = &mut self.bufs.delta[..t * h];
        delta.fill(0.0);
        for (e, toks) in assign.iter().enumerate() {
            if toks.is_empty() || !mine.contains(&e) {
                continue;
            }
            let e = e - mine.start;
            let m = toks.len();
            let mut xs = vec![0f32; m * h];
            for (j, &(r, _)) in toks.iter().enumerate() {
                xs[j * h..(j + 1) * h].copy_from_slice(&normed[r * h..(r + 1) * h]);
            }
            let mut gu = vec![0f32; m * 2 * intermediate];
            mm(&xs, m, &experts[e].gate_up, &mut gu);
            let mut act = vec![0f32; m * intermediate];
            ops::silu_mul(&gu, intermediate, &mut act);
            let mut y = vec![0f32; m * h];
            mm(&act, m, &experts[e].down, &mut y);
            for (j, &(r, wt)) in toks.iter().enumerate() {
                for (d, &v) in delta[r * h..(r + 1) * h].iter_mut().zip(&y[j * h..(j + 1) * h]) {
                    *d += wt * v;
                }
            }
        }
    }

    fn forward(&mut self, plan: &BatchPlan) -> Vec<Sampled> {
        let attn_seqs: Vec<Vec<AttnSeq>> = (0..self.groups.len())
            .map(|g| {
                plan.seqs
                    .iter()
                    .map(|s: &SeqSlice| AttnSeq { q_start: s.q_start as usize, q_len: s.q_len as usize, ctx_len: s.ctx_len as usize, block_table: plan.block_table(g, s) })
                    .collect()
            })
            .collect();
        let sampled: Vec<(usize, SamplerSpec, Option<&[u32]>)> = plan
            .seqs
            .iter()
            .filter_map(|s| s.sample.map(|sp| (s, sp)))
            .flat_map(|(s, sp)| (0..s.n_sample).map(move |r| ((s.q_start + s.q_len - s.n_sample + r) as usize, sp, s.mask.as_deref())))
            .collect();
        let mut out = Vec::new();
        // Live passes only: not the kernel-check batch, nor a rank of a split model, whose heads
        // are partial.
        self.probing = None;
        if self.comm.is_none() && !plan.seqs.is_empty() && plan.seqs[0].seq_id != u64::MAX {
            if self.forwards.is_multiple_of(ATTN_PROBE_EVERY) {
                self.probing = Some((self.forwards / ATTN_PROBE_EVERY) as usize % plan.seqs.len());
            }
            self.forwards += 1;
        }
        let instrs = std::mem::take(&mut self.program.instrs);
        let mut prof = self.profile.take();
        let phase = if plan.num_prefill_tokens > 0 { "mixed" } else { "decode" };
        for ins in &instrs {
            if let Some(p) = prof.as_mut() {
                let t0 = Instant::now();
                self.run_instr(ins, plan, &attn_seqs, &sampled, &mut out);
                p.add(&ins.label(), phase, t0.elapsed().saturating_sub(std::mem::take(&mut self.probe_time)));
            } else {
                self.run_instr(ins, plan, &attn_seqs, &sampled, &mut out);
            }
        }
        if let Some(p) = prof.as_mut() {
            p.add_op_step(phase, plan.num_tokens());
        }
        self.profile = prof;
        self.program.instrs = instrs;
        out
    }

    /// The layers of `c`'s group and the span of one block in each layer's cache.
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

    fn read_block(&self, c: &BlockCopy) -> Vec<u16> {
        let mut out = Vec::new();
        for (l, r) in self.block_spans(c) {
            out.extend_from_slice(&self.k_cache[l][r.clone()]);
            out.extend_from_slice(&self.v_cache[l][r]);
        }
        out
    }

    fn write_block(&mut self, c: &BlockCopy, data: &[u16]) {
        let mut at = 0;
        for (l, r) in self.block_spans(c) {
            let n = r.len();
            self.k_cache[l][r.clone()].copy_from_slice(&data[at..at + n]);
            self.v_cache[l][r].copy_from_slice(&data[at + n..at + 2 * n]);
            at += 2 * n;
        }
    }

    /// A plan of `PROBE_LENS` sequences, each with its own token ids, over the reserved probe blocks.
    fn probe_plan(&self) -> BatchPlan {
        let bs = self.cfg.block_size as u32;
        let v = self.spec.vocab_size as u32;
        let tables: Vec<Vec<u32>> = self.groups.iter().map(|g| (0..self.probe_blocks as u32).map(|b| g.num_blocks as u32 + b).collect()).collect();
        let mut plan = BatchPlan { step: u64::MAX, token_ids: vec![], positions: vec![], slot_mapping: vec![vec![]; tables.len()], seqs: vec![], block_tables: vec![], num_prefill_tokens: 0, fills: Vec::new() };
        let mut bt_start = 0;
        for (k, &n) in PROBE_LENS.iter().enumerate() {
            let (n, nb) = (n as u32, n.div_ceil(bs as usize) as u32);
            plan.seqs.push(SeqSlice {
                seq_id: u64::MAX,
                q_start: plan.token_ids.len() as u32,
                q_len: n,
                ctx_len: n,
                bt_start,
                bt_len: nb,
                sample: Some(SamplerSpec { temperature: 0.0, top_k: 0, top_p: 1.0, rng_seed: 0, top_logprobs: 0 }),
                n_sample: 1,
                mask: None,
            });
            plan.token_ids.extend((0..n).map(|i| (i * 7919 + 13 + k as u32 * 104_729) % v));
            plan.positions.extend(0..n);
            for (sm, t) in plan.slot_mapping.iter_mut().zip(&tables) {
                sm.extend((0..n).map(|p| t[(bt_start + p / bs) as usize] * bs + p % bs));
            }
            bt_start += nb;
        }
        plan.num_prefill_tokens = plan.token_ids.len() as u32;
        plan.block_tables = tables;
        plan
    }

    /// Logits of every probe sequence's last token under the current kernels, from NaN-filled buffers.
    pub fn probe_logits(&mut self) -> Vec<f32> {
        let plan = self.probe_plan();
        let prof = self.profile.take();
        self.bufs.poison();
        self.forward(&plan);
        self.profile = prof;
        self.bufs.logits[..PROBE_LENS.len() * self.spec.vocab_size].to_vec()
    }

    /// Switches kernels on the live executor. Weights are repacked for the new matmul; the probe
    /// batch's logits under the new kernels, run twice, must both match the current ones within
    /// `tol` (max abs difference relative to the largest logit), or the switch is undone.
    pub fn swap_kernels(&mut self, new: KernelSet, tol: f32) -> anyhow::Result<f32> {
        let before = self.probe_logits();
        let old = self.kernels;
        let repack = new.matmul.name != self.weights.lm_head.layout;
        let old_weights = if repack {
            let w = ModelWeights::load(&self.store, &self.spec, new.matmul, self.shard)?;
            Some(std::mem::replace(&mut self.weights, w))
        } else {
            None
        };
        self.kernels = new;
        let scale = before.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let mut err = 0f32;
        for _ in 0..2 {
            let after = self.probe_logits();
            // Unlike `f32::max`, a NaN difference sticks, so any NaN logit fails.
            err = before.iter().zip(&after).map(|(a, b)| (a - b).abs() / scale).fold(err, |m, d| if d > m || d.is_nan() { d } else { m });
        }
        if err.is_nan() || err > tol {
            self.kernels = old;
            if let Some(w) = old_weights {
                self.weights = w;
            }
            anyhow::bail!("kernels {}/{} differ from {}/{} by {err:.2e} on the probe batch (tolerance {tol:.1e}); kept the old ones", new.matmul.name, new.attention.name, old.matmul.name, old.attention.name);
        }
        self.cfg.matmul = new.matmul.name.into();
        self.cfg.attention = new.attention.name.into();
        Ok(err)
    }
}

impl Executor for CpuExecutor {
    fn store(&self) -> Option<&dyn BlockStore> {
        self.block_store.as_ref().map(|s| s as &dyn BlockStore)
    }

    fn store_mut(&mut self) -> Option<&mut dyn BlockStore> {
        self.block_store.as_mut().map(|s| s as &mut dyn BlockStore)
    }

    fn cache_spec(&self) -> CacheSpec {
        CacheSpec {
            block_size: self.cfg.block_size,
            groups: self.groups.clone(),
            store_blocks: self.store_blocks,
            disk_blocks: self.disk_blocks,
            fingerprint: format!("{}|{}|kv=bf16|layout=block,kv_head,slot,dim|block={}|shard={}", self.spec.name, self.store.content_id(), self.cfg.block_size, self.shard.size),
        }
    }

    /// Runs the step to completion; `wait` then returns its result.
    fn submit(&mut self, delta: StepDelta) -> anyhow::Result<()> {
        let mut failed_loads = Vec::new();
        for h in &delta.evicts {
            self.block_store.as_mut().context("evict with no block store")?.forget(h);
        }
        for h in &delta.spills {
            self.block_store.as_mut().context("spill with no block store")?.spill(h);
        }
        let spilled: std::collections::HashSet<_> = delta.spills.iter().collect();
        for c in &delta.saves {
            let data = self.read_block(c);
            let store = self.block_store.as_mut().context("save with no block store")?;
            if spilled.contains(&c.hash) {
                store.write_disk(c.hash, c.group, data);
            } else {
                store.write(c.hash, c.group, &data)?;
            }
        }
        for l in &delta.loads {
            match self.block_store.as_ref().and_then(|s| s.read(&l.copy.hash, l.copy.group)) {
                Some(data) => self.write_block(&l.copy, &data),
                None => failed_loads.push(l.seq),
            }
        }
        failed_loads.dedup();
        let plan = self.rows.apply(&delta)?;
        let sampled = if plan.num_tokens() > 0 { self.forward(&plan) } else { Vec::new() };
        let mut res = self.rows.finish(&plan, &sampled)?;
        res.failed_loads = failed_loads;
        self.results.push_back(res);
        Ok(())
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        self.results.pop_front().ok_or_else(|| anyhow::anyhow!("wait with no step submitted"))
    }
}

/// The KV groups of `spec`'s layers and each layer's group, with `cfg.kv_cache_bytes` split
/// between the groups (see [`insystem_core::kvcache::plan_groups`]).
pub fn kv_groups(spec: &ModelSpec, cfg: &ExecutorConfig, probe_blocks: usize) -> anyhow::Result<(Vec<GroupSpec>, Vec<usize>)> {
    let layers: Vec<(KvKind, usize)> = spec
        .layers
        .iter()
        .map(|l| (l.attn.sliding_window.map_or(KvKind::Full, KvKind::Window), 2 * 2 * l.attn.n_kv_heads * l.attn.head_dim))
        .collect();
    insystem_core::kvcache::plan_groups(&layers, &KvBudget { bytes: cfg.kv_cache_bytes, block_size: cfg.block_size, probe_blocks, max_num_seqs: cfg.max_num_seqs, max_num_batched_tokens: cfg.max_num_batched_tokens })
}

/// The CPU executor implements Llama-family attention and SwiGLU experts with softmax-then-top-k
/// routing; it refuses specs that need more.
fn supported_on_cpu(spec: &ModelSpec) -> anyhow::Result<()> {
    anyhow::ensure!(spec.rope.yarn.is_none(), "{}: YaRN RoPE is not implemented on the CPU executor", spec.name);
    for (i, l) in spec.layers.iter().enumerate() {
        anyhow::ensure!(!l.attn.sinks && !l.attn.o_bias, "{} layer {i}: attention sinks and output bias are not implemented on the CPU executor", spec.name);
        if let FfnSpec::Moe { routing, activation, router_bias, expert_bias, .. } = l.ffn {
            anyhow::ensure!(
                matches!(routing, Routing::SoftmaxTopK { .. }) && activation == Activation::SiluMul && !router_bias && !expert_bias,
                "{} layer {i}: this MoE variant is not implemented on the CPU executor",
                spec.name
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use insystem_kernels::registry::{attention_kernel, AttentionKernel, MatmulKernel};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const LAYERS: usize = 2;

    /// A Llama of `LAYERS` layers with random weights, loaded with the naive matmul and flash attention.
    fn tiny(name: &str) -> CpuExecutor {
        let dir = std::env::temp_dir().join(format!("insystem-swap-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (v, h, kv, f) = (256, 64, 32, 128);
        let cfg = serde_json::json!({"architectures": ["LlamaForCausalLM"], "vocab_size": v, "hidden_size": h, "intermediate_size": f,
            "num_hidden_layers": LAYERS, "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 128});
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rand = |shape: Vec<usize>, scale: f32| {
            let n = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
                })
                .collect();
            (shape, v)
        };
        let mut t = vec![("model.embed_tokens.weight".to_string(), rand(vec![v, h], 2.0)), ("lm_head.weight".into(), rand(vec![v, h], 0.5)), ("model.norm.weight".into(), (vec![h], vec![1.0; h]))];
        for l in 0..LAYERS {
            let p = format!("model.layers.{l}.");
            for (n, s) in [("self_attn.q_proj", vec![h, h]), ("self_attn.k_proj", vec![kv, h]), ("self_attn.v_proj", vec![kv, h]), ("self_attn.o_proj", vec![h, h]), ("mlp.gate_proj", vec![f, h]), ("mlp.up_proj", vec![f, h]), ("mlp.down_proj", vec![h, f])] {
                t.push((format!("{p}{n}.weight"), rand(s, 0.5)));
            }
            for n in ["input_layernorm", "post_attention_layernorm"] {
                t.push((format!("{p}{n}.weight"), (vec![h], vec![1.0; h])));
            }
        }
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        for (name, (shape, v)) in &t {
            let start = data.len();
            data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            header.insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}));
        }
        let hb = serde_json::to_vec(&header).unwrap();
        std::fs::write(dir.join("model.safetensors"), [&(hb.len() as u64).to_le_bytes()[..], &hb, &data].concat()).unwrap();
        let spec = insystem_model::hf::spec_from_config(&cfg).unwrap();
        let store = WeightStore::open(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        CpuExecutor::from_parts(spec, store, ExecutorConfig { kv_cache_bytes: 1 << 20, matmul: "naive".into(), attention: "flash".into(), ..Default::default() }).unwrap()
    }

    fn flash(a: &AttnArgs) {
        (attention_kernel("flash").unwrap().run)(a)
    }

    /// Zeroes output rows `from..` of the batch.
    fn zero_rows(a: &AttnArgs, from: usize) {
        let w = a.n_heads * a.head_dim;
        let rows = a.seqs.iter().map(|s| s.q_start + s.q_len).max().unwrap_or(0);
        // SAFETY: the output holds `rows` rows of `w` floats.
        unsafe { std::slice::from_raw_parts_mut(a.out.add(from * w), rows.saturating_sub(from) * w).fill(0.0) };
    }

    /// Swaps in test kernels running `attn` and `mm`.
    fn swap_both(name: &str, attn: fn(&AttnArgs), mm: fn(&[f32], usize, &PackedWeight, &mut [f32])) -> anyhow::Result<f32> {
        let mut e = tiny(name);
        let attention: &'static AttentionKernel = Box::leak(Box::new(AttentionKernel { name: "test", about: "", run: attn, supported: || true }));
        let matmul: &'static MatmulKernel = Box::leak(Box::new(MatmulKernel { name: "test", run: mm, ..*e.kernels.matmul }));
        let r = e.swap_kernels(KernelSet { matmul, attention }, 1e-2);
        if r.is_err() {
            assert_eq!((e.kernels.matmul.name, e.kernels.attention.name), ("naive", "flash"), "a rejected swap keeps the old kernels");
        }
        r
    }

    fn swap(name: &str, attn: fn(&AttnArgs)) -> anyhow::Result<f32> {
        swap_both(name, attn, insystem_kernels::matmul::naive)
    }

    #[test]
    fn a_correct_variant_is_accepted() {
        let err = swap("naive", attention_kernel("naive").unwrap().run).unwrap();
        assert!(err < 1e-4, "{err}");
    }

    #[test]
    fn a_matmul_that_writes_nothing_is_rejected() {
        assert!(swap_both("nothing", flash, |_, _, _, _| {}).is_err());
    }

    #[test]
    fn a_kernel_that_reads_only_the_first_sequence_is_rejected() {
        assert!(swap("first-seq", |a| {
            flash(&AttnArgs { seqs: &a.seqs[..1], ..*a });
            zero_rows(a, a.seqs[0].q_len);
        })
        .is_err());
    }

    #[test]
    fn a_kernel_right_only_on_its_first_pass_is_rejected() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        assert!(swap("first-pass", |a| {
            if CALLS.fetch_add(1, Ordering::Relaxed) < LAYERS {
                flash(a)
            } else {
                zero_rows(a, 0)
            }
        })
        .is_err());
    }
}
