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
//!
//! `submit` queues a step on the stream and returns: its inputs go through a page-locked staging
//! slot, input tokens the previous step samples are copied on the device ([`insystem_core::Fill`]),
//! and its samples come back to the slot. `wait` blocks on the oldest step's event. Decode steps
//! (one token per sequence) replay a CUDA graph captured at load for the next larger batch size,
//! with padding rows that write no KV.

mod weights;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context};
use insystem_core::kvcache::{plan_groups, KvBudget};
use insystem_core::{BatchPlan, BlockCopy, CacheSpec, Executor, GroupSpec, KvKind, Rows, Sampled, StepDelta, StepResult};
use insystem_kvkey::BlockHash;
use insystem_gpu::cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use insystem_gpu::cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use insystem_gpu::cudarc::driver::{result as cu, DevicePtr, DevicePtrMut};
use insystem_gpu::{Gemm, Graph, HostBuf, KernelPackage, Mapped, SharedAlloc};
use insystem_core::{Located, MappedStore, SharedStore, SlotPool};
use insystem_model::{compile, Buf, Instr, Lin, ModelSpec, Program, WeightStore};

use weights::{Ffn, GpuWeights};

#[derive(Clone, Debug)]
pub struct CudaConfig {
    pub kernels: PathBuf,
    /// KV cache size; `None` takes `gpu_memory_utilization` of the GPU's memory, less what the
    /// weights, scratch and graphs use.
    pub kv_cache_bytes: Option<usize>,
    pub gpu_memory_utilization: f64,
    /// Replay decode steps from CUDA graphs.
    pub cuda_graphs: bool,
    /// Device memory for the block store, which other processes on this machine can map (0: no
    /// store).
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
    /// Per token, the previous step's sampled row its id comes from, or -1.
    fill_src: CudaSlice<i32>,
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

/// Page-locked host memory for one step's inputs and samples.
struct Slot {
    i32s: HostBuf<i32>,
    f32s: HostBuf<f32>,
    u64s: HostBuf<u64>,
    allow: HostBuf<u32>,
    tokens: HostBuf<i32>,
    logprobs: HostBuf<f32>,
    /// Set when the slot's last step was queued; the slot is free once it completes.
    done: Option<CudaEvent>,
}

/// A step queued on the stream.
struct Queued {
    plan: BatchPlan,
    slot: usize,
    /// Rows sampled, and the top-logprob alternatives of each (read before `submit` returns).
    top: Vec<Vec<(u32, f32)>>,
    failed_loads: Vec<u64>,
}

/// The block store.
enum Store {
    /// No store: every lookup misses.
    Host(HashMap<(BlockHash, u32), Vec<u16>>),
    /// Fixed slots of IPC-shared device memory; `saved` marks the end of the last queued save,
    /// which a locate waits for so readers only see written slots.
    Device { mem: SharedAlloc, pool: SlotPool, slot_bytes: usize, entry_len: Vec<usize>, saved: Option<CudaEvent> },
}

/// A peer's device store mapped into this process.
struct PeerStore(Mapped);

impl MappedStore for PeerStore {
    fn read(&self, spans: &[(usize, usize)]) -> anyhow::Result<Vec<Vec<u16>>> {
        self.0.read(spans)
    }

    fn device_ptr(&self) -> Option<u64> {
        Some(self.0.ptr())
    }
}

/// Steps in flight at once; one more waits for the oldest.
const SLOTS: usize = 2;

/// Batch sizes decode graphs are captured for, up to `max`.
fn graph_sizes(max: usize) -> Vec<usize> {
    let mut v: Vec<usize> = [1, 2, 4, 8].into_iter().chain((16..=max).step_by(16)).filter(|&b| b <= max).collect();
    if v.last() != Some(&max) && max > 0 {
        v.push(max);
    }
    v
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
    block_store: Store,
    store_blocks: usize,
    slots: Vec<Slot>,
    next_slot: usize,
    queued: VecDeque<Queued>,
    /// Results of steps finished early, oldest first; older than every queued step.
    done: VecDeque<StepResult>,
    /// The last step that sampled on the device: what `tokens_out` holds.
    last_sampled_step: Option<u64>,
    /// Decode graphs by batch size, ascending.
    graphs: Vec<(usize, Graph)>,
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
        // One stream orders every copy and launch, so slices need no events of their own.
        unsafe { ctx.disable_event_tracking() };
        // Its own stream: the legacy default stream cannot be captured into a graph.
        let stream = ctx.new_stream()?;
        let (free_at_start, _) = ctx.mem_get_info()?;
        let pkg = KernelPackage::load(&ctx, &cfg.kernels)?;
        let gemm = Gemm::new(Arc::clone(&stream))?;
        let w = GpuWeights::load(&stream, &store, &spec).context("loading weights onto the GPU")?;
        let a0 = &spec.layers[0].attn;
        ensure!(spec.layers.iter().all(|l| l.attn.head_dim == a0.head_dim && l.attn.head_dim <= 128 && l.attn.n_heads == a0.n_heads && l.attn.n_kv_heads == a0.n_kv_heads), "the CUDA executor needs one attention shape with head_dim <= 128");
        let t = cfg.max_num_batched_tokens;
        // Every row of a step can be sampled: drafts are verified by sampling each of them.
        let max_sampled = t;
        let h = spec.hidden;
        let qkv_n = (a0.n_heads + 2 * a0.n_kv_heads) * a0.head_dim;
        let Some(Ffn::Moe { n_experts, top_k, inter, .. }) = w.layers.first().map(|l| &l.ffn) else { bail!("no MoE layer") };
        let (n_experts, top_k, inter) = (*n_experts, *top_k, *inter);
        let max_blocks_per_seq = cfg.max_model_len.div_ceil(cfg.block_size) + 1;
        let layers: Vec<(KvKind, usize)> = spec.layers.iter().map(|l| (l.attn.sliding_window.map_or(KvKind::Full, KvKind::Window), 2 * 2 * l.attn.n_kv_heads * l.attn.head_dim)).collect();
        let num_groups = layers.iter().enumerate().filter(|(i, l)| !layers[..*i].iter().any(|p| p.0 == l.0)).count();
        let words = spec.vocab_size.div_ceil(32);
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
            fill_src: stream.alloc_zeros(t)?,
            positions: stream.alloc_zeros(t)?,
            slots: (0..num_groups).map(|_| stream.alloc_zeros(t)).collect::<Result<_, _>>()?,
            tables: (0..num_groups).map(|_| stream.alloc_zeros(cfg.max_num_seqs * max_blocks_per_seq)).collect::<Result<_, _>>()?,
            tok_bt: stream.alloc_zeros(t)?,
            sample_rows: stream.alloc_zeros(max_sampled)?,
            temperature: stream.alloc_zeros(max_sampled)?,
            seeds: stream.alloc_zeros(max_sampled)?,
            masked: stream.alloc_zeros(max_sampled)?,
            allow: stream.alloc_zeros(max_sampled * words)?,
            tokens_out: stream.alloc_zeros(max_sampled)?,
            logprobs_out: stream.alloc_zeros(max_sampled)?,
        };
        let i32_len = 5 * t + num_groups * (t + cfg.max_num_seqs * max_blocks_per_seq) + 2 * max_sampled;
        let slots = (0..SLOTS)
            .map(|_| -> anyhow::Result<Slot> {
                Ok(Slot {
                    i32s: HostBuf::new(&ctx, i32_len)?,
                    f32s: HostBuf::new(&ctx, max_sampled)?,
                    u64s: HostBuf::new(&ctx, max_sampled)?,
                    allow: HostBuf::new(&ctx, max_sampled * words)?,
                    tokens: HostBuf::new(&ctx, max_sampled)?,
                    logprobs: HostBuf::new(&ctx, max_sampled)?,
                    done: None,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        // Each group's entry: K and V of a block in every layer of the group.
        let kinds: Vec<KvKind> = layers.iter().map(|l| l.0).fold(Vec::new(), |mut v, k| {
            if !v.contains(&k) {
                v.push(k);
            }
            v
        });
        let entry_len: Vec<usize> = kinds.iter().map(|k| layers.iter().filter(|l| l.0 == *k).map(|l| l.1 / 2 * cfg.block_size).sum()).collect();
        let store_blocks = cfg.kv_store_bytes / (2 * entry_len.iter().sum::<usize>());
        let block_store = if store_blocks > 0 {
            let slot_bytes = 2 * entry_len.iter().copied().max().unwrap_or(0);
            let slots = store_blocks * entry_len.len();
            Store::Device { mem: SharedAlloc::new(&ctx, slots * slot_bytes).context("allocating the shared block store")?, pool: SlotPool::new(slots), slot_bytes, entry_len, saved: None }
        } else {
            Store::Host(HashMap::new())
        };
        let kv_cache_bytes = match cfg.kv_cache_bytes {
            Some(b) => b,
            None => {
                // Room kept for cuBLAS workspaces and the decode graphs. The share counts this
                // process's memory only, so engines can split a GPU.
                const RESERVE: usize = 1 << 30;
                let (free, total) = ctx.mem_get_info()?;
                let budget = (total as f64 * cfg.gpu_memory_utilization) as usize;
                let used = free_at_start.saturating_sub(free);
                let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
                ensure!(budget > used + RESERVE && free > 2 * RESERVE, "--gpu-memory-utilization {} leaves no room for the KV cache: this engine uses {:.1} GiB, {:.1} GiB of {:.1} GiB free", cfg.gpu_memory_utilization, gib(used), gib(free), gib(total));
                (budget - used - RESERVE).min(free - 2 * RESERVE)
            }
        };
        let (groups, layer_group) = plan_groups(&layers, &KvBudget { bytes: kv_cache_bytes, block_size: cfg.block_size, max_num_seqs: cfg.max_num_seqs, max_num_batched_tokens: cfg.max_num_batched_tokens, probe_blocks: 0 })?;
        ensure!(groups.len() == num_groups, "{} KV groups planned for {num_groups} attention kinds", groups.len());
        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        for (l, &g) in spec.layers.iter().zip(&layer_group) {
            let n = groups[g].num_blocks * cfg.block_size * l.attn.n_kv_heads * l.attn.head_dim;
            k_cache.push(stream.alloc_zeros::<u16>(n)?);
            v_cache.push(stream.alloc_zeros::<u16>(n)?);
        }
        let (inv, rope_scale) = rope_frequencies(&spec, a0.head_dim);
        let inv_freq = stream.clone_htod(&inv)?;
        let program = compile(&spec, 1)?;
        let fingerprint = format!("{}|{}|kv=bf16|layout=block,kv_head,slot,dim|block={}|shard=1", spec.name, store.content_id(), cfg.block_size);
        let rows = Rows::new(cfg.block_size, groups.len());
        let cuda_graphs = cfg.cuda_graphs;
        let mut x = Self {
            spec,
            program,
            stream,
            gemm,
            pkg,
            w,
            k_cache,
            v_cache,
            groups,
            layer_group,
            inv_freq,
            rope_scale,
            s,
            max_tokens: t,
            max_sampled,
            fingerprint,
            cfg,
            rows,
            block_store,
            store_blocks,
            slots,
            next_slot: 0,
            queued: VecDeque::new(),
            done: VecDeque::new(),
            last_sampled_step: None,
            graphs: Vec::new(),
        };
        if cuda_graphs {
            x.capture_graphs().context("capturing decode graphs")?;
        }
        Ok(x)
    }

    /// Captures one decode graph per batch size, each after an eager run of the same size, with
    /// inputs that write no KV.
    fn capture_graphs(&mut self) -> anyhow::Result<()> {
        let max = self.cfg.max_num_seqs.min(self.max_tokens);
        let sizes = graph_sizes(max);
        self.stream.memcpy_htod(&vec![-1i32; self.max_tokens], &mut self.s.fill_src)?;
        for g in 0..self.groups.len() {
            self.stream.memcpy_htod(&vec![-1i32; self.max_tokens], &mut self.s.slots[g])?;
        }
        self.stream.memcpy_htod(&(0..max as i32).collect::<Vec<_>>(), &mut self.s.sample_rows.slice_mut(0..max))?;
        for &b in &sizes {
            self.forward(b, b)?;
            self.stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let captured = self.forward(b, b);
            let graph = self.stream.end_capture(CUgraphInstantiate_flags(0));
            captured?;
            let graph = graph?.with_context(|| format!("empty graph for batch {b}"))?;
            graph.upload()?;
            self.graphs.push((b, Graph(graph)));
        }
        self.stream.synchronize()?;
        Ok(())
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

    /// Copies block `c` from the KV cache into the store (queued on the stream when the store is
    /// device memory).
    fn save(&mut self, c: &BlockCopy) -> anyhow::Result<()> {
        if let Store::Host(_) = self.block_store {
            let data = self.read_block(c)?;
            if let Store::Host(m) = &mut self.block_store {
                m.insert((c.hash, c.group), data);
            }
            return Ok(());
        }
        let spans = self.block_spans(c);
        let Store::Device { mem, pool, slot_bytes, saved, .. } = &mut self.block_store else { unreachable!() };
        let Some(slot) = pool.insert(c.hash, c.group) else { return Ok(()) };
        let mut at = mem.ptr() + (slot as usize * *slot_bytes) as u64;
        let st = &self.stream;
        for (l, r) in spans {
            let n = 2 * r.len();
            for cache in [&self.k_cache[l], &self.v_cache[l]] {
                let view = cache.slice(r.clone());
                let (src, _g) = view.device_ptr(st);
                unsafe { cu::memcpy_dtod_async(at, src, n, st.cu_stream()) }?;
                at += n as u64;
            }
        }
        *saved = Some(st.record_event(None)?);
        Ok(())
    }

    /// Copies the store's entry for `c` into the KV cache; false if the store lacks it.
    fn load_block(&mut self, c: &BlockCopy) -> anyhow::Result<bool> {
        let spans = self.block_spans(c);
        match &self.block_store {
            Store::Host(m) => match m.get(&(c.hash, c.group)).cloned() {
                Some(data) => self.write_block(c, &data).map(|_| true),
                None => Ok(false),
            },
            Store::Device { mem, pool, slot_bytes, .. } => {
                let Some(slot) = pool.get(&c.hash, c.group) else { return Ok(false) };
                let mut at = mem.ptr() + (slot as usize * *slot_bytes) as u64;
                let st = &self.stream;
                for (l, r) in spans {
                    let n = 2 * r.len();
                    for cache in [&mut self.k_cache[l], &mut self.v_cache[l]] {
                        let mut view = cache.slice_mut(r.clone());
                        let (dst, _g) = view.device_ptr_mut(st);
                        unsafe { cu::memcpy_dtod_async(dst, at, n, st.cu_stream()) }?;
                        at += n as u64;
                    }
                }
                Ok(true)
            }
        }
    }

    /// A store entry, copied to the host.
    fn entry(&self, hash: &BlockHash, group: u32) -> anyhow::Result<Option<Vec<u16>>> {
        match &self.block_store {
            Store::Host(m) => Ok(m.get(&(*hash, group)).cloned()),
            Store::Device { mem, pool, slot_bytes, entry_len, .. } => {
                let Some(slot) = pool.get(hash, group) else { return Ok(None) };
                let mut out = vec![0u16; entry_len[group as usize]];
                self.stream.synchronize()?;
                unsafe { cu::memcpy_dtoh_sync(&mut out, mem.ptr() + (slot as usize * *slot_bytes) as u64) }?;
                Ok(Some(out))
            }
        }
    }

    /// Writes a store entry from the host.
    fn put_entry(&mut self, hash: BlockHash, group: u32, data: &[u16]) -> anyhow::Result<()> {
        match &mut self.block_store {
            Store::Host(m) => {
                m.insert((hash, group), data.to_vec());
            }
            Store::Device { mem, pool, slot_bytes, entry_len, .. } => {
                ensure!(data.len() == entry_len[group as usize], "entry of {} values for group {group}, expected {}", data.len(), entry_len[group as usize]);
                let Some(slot) = pool.insert(hash, group) else { return Ok(()) };
                self.stream.synchronize()?;
                unsafe { cu::memcpy_htod_sync(mem.ptr() + (slot as usize * *slot_bytes) as u64, data) }?;
            }
        }
        Ok(())
    }

    /// Opens peers' device stores in this process's context.
    pub fn store_opener(&self) -> std::sync::Arc<dyn Fn(&SharedStore) -> anyhow::Result<std::sync::Arc<dyn MappedStore>> + Send + Sync> {
        let ctx = self.stream.context().clone();
        std::sync::Arc::new(move |d: &SharedStore| {
            ensure!(d.kind == "cuda", "a {} store is not CUDA memory", d.kind);
            Ok(std::sync::Arc::new(PeerStore(Mapped::open(&ctx, &d.handle, d.bytes)?)) as std::sync::Arc<dyn MappedStore>)
        })
    }

    /// Writes the step's inputs to staging slot `k`, padded to `t_run` tokens and `ns_run`
    /// sampled rows, and queues their copies to the GPU. Returns the top-logprob count of each
    /// sampled row.
    fn stage(&mut self, plan: &BatchPlan, k: usize, t_run: usize, ns_run: usize) -> anyhow::Result<Vec<u32>> {
        fn put<T: Copy>(buf: &mut [T], at: &mut usize, vals: impl IntoIterator<Item = T>) -> std::ops::Range<usize> {
            let start = *at;
            for v in vals {
                buf[*at] = v;
                *at += 1;
            }
            start..*at
        }
        let n = plan.num_tokens();
        let pad = t_run - n;
        let mut tok_bt = vec![0i32; n];
        let mut sampled = Vec::new();
        for q in &plan.seqs {
            for i in 0..q.q_len {
                tok_bt[(q.q_start + i) as usize] = q.bt_start as i32;
            }
            if let Some(sp) = q.sample {
                ensure!(sp.top_k == 0 && sp.top_p >= 1.0, "top-k and top-p sampling are not implemented on the CUDA executor");
                for r in 0..q.n_sample {
                    sampled.push(((q.q_start + q.q_len - q.n_sample + r) as i32, sp.temperature, sp.rng_seed, q.mask.as_deref(), sp.top_logprobs));
                }
            }
        }
        ensure!(sampled.len() <= ns_run && ns_run <= self.max_sampled, "{} sampled rows exceed {}", sampled.len(), self.max_sampled);
        let mut fill_src = vec![-1i32; n];
        for f in &plan.fills {
            ensure!(Some(f.step) == self.last_sampled_step, "step {} fills from step {}, the device holds step {:?}", plan.step, f.step, self.last_sampled_step);
            fill_src[f.token as usize] = f.row as i32;
        }
        if let Some(prev) = self.slots[k].done.take() {
            prev.synchronize()?;
        }
        let st = &self.stream;
        let sl = &mut self.slots[k];
        let b = sl.i32s.host();
        let mut at = 0;
        let r_ids = put(b, &mut at, plan.token_ids.iter().map(|&x| x as i32).chain(std::iter::repeat_n(0, pad)));
        let r_fill = put(b, &mut at, fill_src.into_iter().chain(std::iter::repeat_n(-1, pad)));
        let r_pos = put(b, &mut at, plan.positions.iter().map(|&x| x as i32).chain(std::iter::repeat_n(0, pad)));
        let r_bt = put(b, &mut at, tok_bt.into_iter().chain(std::iter::repeat_n(0, pad)));
        let mut r_slots = Vec::new();
        let mut r_tables = Vec::new();
        for g in 0..self.groups.len() {
            r_slots.push(put(b, &mut at, plan.slot_mapping[g].iter().map(|&x| x as i32).chain(std::iter::repeat_n(-1, pad))));
            let t = &plan.block_tables[g];
            ensure!(t.len() <= self.s.tables[g].len(), "block tables exceed their buffer");
            r_tables.push(put(b, &mut at, t.iter().map(|&x| x as i32)));
        }
        let extra = ns_run - sampled.len();
        let r_rows = put(b, &mut at, sampled.iter().map(|s| s.0).chain((sampled.len()..ns_run).map(|r| r as i32)));
        let r_masked = put(b, &mut at, sampled.iter().map(|s| s.3.is_some() as i32).chain(std::iter::repeat_n(0, extra)));
        let r_temp = put(sl.f32s.host(), &mut 0, sampled.iter().map(|s| s.1).chain(std::iter::repeat_n(0.0, extra)));
        let r_seed = put(sl.u64s.host(), &mut 0, sampled.iter().map(|s| s.2).chain(std::iter::repeat_n(0, extra)));
        sl.i32s.to_device(st, r_ids, &mut self.s.token_ids)?;
        sl.i32s.to_device(st, r_fill, &mut self.s.fill_src)?;
        sl.i32s.to_device(st, r_pos, &mut self.s.positions)?;
        sl.i32s.to_device(st, r_bt, &mut self.s.tok_bt)?;
        for g in 0..self.groups.len() {
            sl.i32s.to_device(st, r_slots[g].clone(), &mut self.s.slots[g])?;
            sl.i32s.to_device(st, r_tables[g].clone(), &mut self.s.tables[g])?;
        }
        sl.i32s.to_device(st, r_rows, &mut self.s.sample_rows)?;
        sl.i32s.to_device(st, r_masked, &mut self.s.masked)?;
        sl.f32s.to_device(st, r_temp, &mut self.s.temperature)?;
        sl.u64s.to_device(st, r_seed, &mut self.s.seeds)?;
        if sampled.iter().any(|s| s.3.is_some()) {
            let words = self.spec.vocab_size.div_ceil(32);
            let bits = sl.allow.host();
            for (r, s) in sampled.iter().enumerate() {
                let row = &mut bits[r * words..(r + 1) * words];
                row.fill(0);
                if let Some(a) = s.3 {
                    let n = a.len().min(words);
                    row[..n].copy_from_slice(&a[..n]);
                }
            }
            sl.allow.to_device(st, 0..sampled.len() * words, &mut self.s.allow)?;
        }
        Ok(sampled.into_iter().map(|s| s.4).collect())
    }

    /// Queues the program over `t` staged tokens with `ns` sampled rows.
    fn forward(&mut self, t: usize, ns: usize) -> anyhow::Result<()> {
        ensure!(t <= self.max_tokens, "step of {t} tokens exceeds {}", self.max_tokens);
        let n = t as i32;
        let mut b = self.stream.launch_builder(self.pkg.get("fill_tokens")?);
        b.arg(&mut self.s.token_ids).arg(&self.s.fill_src).arg(&self.s.tokens_out).arg(&n);
        unsafe { b.launch(launch((t as u32).div_ceil(256), 256)) }?;
        let instrs = std::mem::take(&mut self.program.instrs);
        let mut out = Ok(());
        for ins in &instrs {
            out = self.run(ins, t, ns);
            if out.is_err() {
                break;
            }
        }
        self.program.instrs = instrs;
        out
    }

    /// Queues `plan`: inputs, the forward pass (a graph replay for decode steps) and the copy of
    /// its samples back to the host.
    fn queue_step(&mut self, plan: BatchPlan, failed_loads: Vec<u64>) -> anyhow::Result<()> {
        let k = self.next_slot;
        self.next_slot = (k + 1) % SLOTS;
        let n = plan.num_tokens();
        let decode = n > 0 && plan.seqs.iter().all(|q| q.q_len == 1 && q.n_sample == 1);
        let graph = if decode { self.graphs.iter().position(|(b, _)| *b >= n) } else { None };
        let (t_run, ns_run) = match graph {
            Some(i) => (self.graphs[i].0, self.graphs[i].0),
            None => (n, plan.num_sampled()),
        };
        let mut top = Vec::new();
        if n > 0 {
            let tops = self.stage(&plan, k, t_run, ns_run)?;
            match graph {
                Some(i) => self.graphs[i].1 .0.launch()?,
                None => self.forward(t_run, ns_run)?,
            }
            let ns = tops.len();
            if ns > 0 {
                let sl = &mut self.slots[k];
                sl.tokens.from_device(&self.stream, &self.s.tokens_out.slice(0..ns), 0)?;
                sl.logprobs.from_device(&self.stream, &self.s.logprobs_out.slice(0..ns), 0)?;
                self.last_sampled_step = Some(plan.step);
            }
            // Alternatives come from the row's logits, read now, before a later step reuses them.
            if tops.iter().any(|&k| k > 0) {
                let v = self.spec.vocab_size;
                let mut row = vec![0f32; v];
                for (i, &kk) in tops.iter().enumerate() {
                    top.push(if kk > 0 {
                        self.stream.memcpy_dtoh(&self.s.logits.slice(i * v..(i + 1) * v), &mut row)?;
                        insystem_core::plan::top_logprobs(&row, kk as usize)
                    } else {
                        Vec::new()
                    });
                }
            }
            self.slots[k].done = Some(self.stream.record_event(None)?);
        }
        self.queued.push_back(Queued { plan, slot: k, top, failed_loads });
        Ok(())
    }

    /// Waits for the oldest queued step and returns its result.
    fn finish_oldest(&mut self) -> anyhow::Result<StepResult> {
        let q = self.queued.pop_front().context("no step queued")?;
        let ns = q.plan.num_sampled();
        let mut sampled = Vec::with_capacity(ns);
        if ns > 0 {
            let sl = &mut self.slots[q.slot];
            if let Some(e) = &sl.done {
                e.synchronize()?;
            }
            for i in 0..ns {
                sampled.push(Sampled { token: sl.tokens.view()[i] as u32, logprob: sl.logprobs.view()[i], top: q.top.get(i).cloned().unwrap_or_default() });
            }
        }
        let mut res = self.rows.finish(&q.plan, &sampled)?;
        res.failed_loads = q.failed_loads;
        Ok(res)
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
        self.entry(hash, group).ok().flatten()
    }

    fn store_write(&mut self, hash: BlockHash, group: u32, data: Vec<u16>) {
        let _ = self.put_entry(hash, group, &data);
    }

    fn shared_store(&self) -> Option<SharedStore> {
        let Store::Device { mem, slot_bytes, entry_len, .. } = &self.block_store else { return None };
        Some(SharedStore { kind: "cuda".into(), machine: insystem_core::pool::machine_id(), handle: mem.handle().ok()?, bytes: mem.bytes(), slot_bytes: *slot_bytes, entry_len: entry_len.clone() })
    }

    fn store_copy_from(&mut self, src: u64, slot_bytes: usize, entries: &[Located]) -> anyhow::Result<bool> {
        let Store::Device { mem, pool, slot_bytes: mine, entry_len, saved } = &mut self.block_store else { return Ok(false) };
        let st = &self.stream;
        for l in entries {
            let n = 2 * *entry_len.get(l.group as usize).context("entry of an unknown group")?;
            ensure!(n <= slot_bytes, "peer slots of {slot_bytes} bytes hold no {n}-byte entry");
            let Some(slot) = pool.insert(l.hash, l.group) else { bail!("the block store is full") };
            unsafe { cu::memcpy_dtod_async(mem.ptr() + (slot as usize * *mine) as u64, src + (l.slot as usize * slot_bytes) as u64, n, st.cu_stream()) }?;
        }
        let e = st.record_event(None)?;
        e.synchronize()?;
        *saved = Some(e);
        Ok(true)
    }

    fn store_forget(&mut self, hash: &BlockHash) {
        if let Store::Device { pool, .. } = &mut self.block_store {
            pool.remove(hash);
        }
    }

    fn store_locate(&self, hash: &BlockHash, group: u32) -> Option<Located> {
        let Store::Device { pool, saved, .. } = &self.block_store else { return None };
        if let Some(e) = saved {
            e.synchronize().ok()?;
        }
        pool.locate(hash, group)
    }

    fn cache_spec(&self) -> CacheSpec {
        CacheSpec { block_size: self.cfg.block_size, groups: self.groups.clone(), store_blocks: self.store_blocks, fingerprint: self.fingerprint.clone() }
    }

    /// Queues the step and returns; `wait` returns results in order.
    fn submit(&mut self, delta: StepDelta) -> anyhow::Result<()> {
        // A full pipeline, or a step that needs a queued step's tokens on the host, waits.
        while !self.queued.is_empty() && (self.queued.len() >= SLOTS || !self.rows.ready(&delta)) {
            let r = self.finish_oldest()?;
            self.done.push_back(r);
        }
        for h in &delta.evicts {
            match &mut self.block_store {
                Store::Host(m) => m.retain(|(k, _), _| k != h),
                Store::Device { pool, .. } => pool.remove(h),
            }
        }
        for c in &delta.saves {
            self.save(c)?;
        }
        let mut failed_loads = Vec::new();
        for l in &delta.loads {
            if !self.load_block(&l.copy)? {
                failed_loads.push(l.seq);
            }
        }
        failed_loads.dedup();
        let plan = self.rows.apply(&delta)?;
        self.queue_step(plan, failed_loads)
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        match self.done.pop_front() {
            Some(r) => Ok(r),
            None => self.finish_oldest(),
        }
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
