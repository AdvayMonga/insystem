//! The CUDA executor: runs a model directory (`models/<model>`: weights, forward pass and
//! kernels) on one GPU.
//!
//! Dense matmuls go through cuBLAS; every other op is a kernel from the kernel package. The
//! residual stream, projection outputs and routing are f32; weights, the KV cache and matmul
//! inputs are bf16. Supported today: decoder layers with GQA attention (optional q/k/v/o biases,
//! sinks, sliding windows, YaRN or plain RoPE) and MXFP4 experts with top-k-then-softmax routing
//! and the clamped SwiGLU (gpt-oss). Other specs are refused at load.
//!
//! The block store is device memory other engines on this machine map ([`store`]): blocks the
//! scheduler saves are copied into it from the KV cache, and back on later prefix hits.
//!
//! `submit` queues a step on the stream and returns: its inputs go through a page-locked staging
//! slot, input tokens the previous step samples are copied on the device ([`insystem_core::Fill`]),
//! and its samples come back to the slot. `wait` blocks on the oldest step's event. Decode steps
//! (one token per sequence) replay a CUDA graph captured at load for the next larger batch size,
//! with padding rows that write no KV.

mod forward;
mod plan;
mod probe;
mod staging;
mod store;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{ensure, Context};
use insystem_core::attnstats::AttnStats;
use insystem_core::kvcache::{plan_groups, KvBudget};
use insystem_core::{BlockCopy, BlockStore, CacheSpec, Executor, GroupSpec, KvKind, OpTimes, Rows, StepDelta, StepResult};
use insystem_gpu::cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use insystem_gpu::cudarc::driver::{result as cu, DevicePtr, DevicePtrMut};
use insystem_gpu::{Gemm, HostBuf, KernelPackage};
use insystem_model::{startup, ModelSpec, WeightStore};

use forward::StepIo;
use plan::{Marks, Plan};
use plan::Source;
use probe::Probe;
pub use plan::{BASE_MODEL_ID, GIT_SHA, MODEL_ID};
use staging::{Queued, Slot, SLOTS};
use store::DeviceStore;

#[derive(Clone, Debug)]
pub struct CudaConfig {
    pub kernels: PathBuf,
    /// KV cache size; `None` takes `gpu_memory_utilization` of the GPU's memory, less what the
    /// weights, scratch and graphs use.
    pub kv_cache_bytes: Option<usize>,
    pub gpu_memory_utilization: f64,
    /// Replay decode steps from CUDA graphs.
    pub cuda_graphs: bool,
    /// Batch sizes graphs are captured for; `None` takes 1, 2, 4, 8 and every 16th.
    pub decode_sizes: Option<Vec<usize>>,
    /// Device memory for the block store, which other processes on this machine can map (0: no
    /// store).
    pub kv_store_bytes: usize,
    /// Disk for the block store's disk tier, behind its memory, and the directory it uses.
    pub kv_disk_bytes: usize,
    pub kv_disk_dir: Option<PathBuf>,
    pub block_size: usize,
    pub max_num_batched_tokens: usize,
    pub max_num_seqs: usize,
    pub max_model_len: usize,
    /// Time whole steps on the GPU, and every op of one step in eight.
    pub profile: bool,
    /// A PEFT LoRA adapter directory merged into the weights at load.
    pub lora: Option<PathBuf>,
    /// The base plan's kernel package: every decode step is replayed under the base plan and
    /// the current one, each replay timed, and the base plan answers requests.
    pub base_kernels: Option<PathBuf>,
}

pub struct CudaExecutor {
    pub spec: ModelSpec,
    stream: Arc<CudaStream>,
    gemm: Gemm,
    plan: Plan,
    /// The plan decode steps are also replayed under, and which answers requests, when comparing.
    base: Option<Plan>,
    k_cache: Vec<CudaSlice<u16>>,
    v_cache: Vec<CudaSlice<u16>>,
    groups: Vec<GroupSpec>,
    layer_group: Vec<usize>,
    io: StepIo,
    max_tokens: usize,
    max_sampled: usize,
    fingerprint: String,
    cfg: CudaConfig,
    rows: Rows,
    /// The block store: a block's K and V for every layer of its group.
    block_store: Option<DeviceStore>,
    store_blocks: usize,
    disk_blocks: usize,
    slots: Vec<Slot>,
    next_slot: usize,
    queued: VecDeque<Queued>,
    /// Results of steps finished early, oldest first; older than every queued step.
    done: VecDeque<StepResult>,
    /// The last step that sampled on the device: what `tokens_out` holds.
    last_sampled_step: Option<u64>,
    /// Step and op times, when profiling.
    pub times: Option<OpTimes>,
    /// Steps timed so far.
    steps_timed: u64,
    marks: Marks,
    /// Where attention went, from periodic probes.
    pub attention: AttnStats,
    probe: Probe,
}

impl CudaExecutor {
    /// The model source and kernel package of the current plan, and of the base plan when there
    /// is one: `(model id, kernel package id)`.
    pub fn plan_ids(&self) -> ((&'static str, &str), Option<(&'static str, &str)>) {
        ((MODEL_ID, &self.plan.pkg.id), self.base.as_ref().map(|b| (BASE_MODEL_ID, b.pkg.id.as_str())))
    }

    pub fn load(dir: &Path, cfg: CudaConfig) -> anyhow::Result<Self> {
        let spec = insystem_model::hf::load_spec(dir)?;
        let store = startup::time("open", || WeightStore::open_with(dir, cfg.lora.as_deref()))?;
        let ctx = CudaContext::new(0).context("CUDA device 0")?;
        // One stream orders every copy and launch, so slices need no events of their own.
        unsafe { ctx.disable_event_tracking() };
        // Its own stream: the legacy default stream cannot be captured into a graph.
        let stream = ctx.new_stream()?;
        let (free_at_start, _) = ctx.mem_get_info()?;
        let gemm = Gemm::new(Arc::clone(&stream))?;
        let a0 = &spec.layers[0].attn;
        ensure!(spec.layers.iter().all(|l| l.attn.head_dim == a0.head_dim && l.attn.head_dim <= 128 && l.attn.n_heads == a0.n_heads && l.attn.n_kv_heads == a0.n_kv_heads), "the CUDA executor needs one attention shape with head_dim <= 128");
        let t = cfg.max_num_batched_tokens;
        // Every row of a step can be sampled: drafts are verified by sampling each of them.
        let max_sampled = t;
        let src = Source { stream: &stream, store: &store, spec: &spec, max_tokens: t, max_sampled };
        let pkg = KernelPackage::load(&ctx, &cfg.kernels)?;
        let plan = startup::time("weights", || Plan::current(&src, pkg))?;
        let base = match &cfg.base_kernels {
            Some(dir) => {
                let pkg = KernelPackage::load(&ctx, dir)?;
                Some(startup::time("weights", || Plan::base(&src, pkg, &plan))?)
            }
            None => None,
        };
        let max_blocks_per_seq = cfg.max_model_len.div_ceil(cfg.block_size) + 1;
        let layers: Vec<(KvKind, usize)> = spec.layers.iter().map(|l| (l.attn.sliding_window.map_or(KvKind::Full, KvKind::Window), 2 * 2 * l.attn.n_kv_heads * l.attn.head_dim)).collect();
        let num_groups = layers.iter().enumerate().filter(|(i, l)| !layers[..*i].iter().any(|p| p.0 == l.0)).count();
        let words = spec.vocab_size.div_ceil(32);
        let io = StepIo {
            token_ids: stream.alloc_zeros(t)?,
            fill_src: stream.alloc_zeros(t)?,
            positions: stream.alloc_zeros(t)?,
            slots: (0..num_groups).map(|_| stream.alloc_zeros(t)).collect::<Result<_, _>>()?,
            tables: (0..num_groups).map(|_| stream.alloc_zeros(cfg.max_num_seqs * max_blocks_per_seq)).collect::<Result<_, _>>()?,
            tok_bt: stream.alloc_zeros(t)?,
            sel: stream.alloc_zeros(t)?,
            n_short: 0,
            sample_rows: stream.alloc_zeros(max_sampled)?,
            temperature: stream.alloc_zeros(max_sampled)?,
            seeds: stream.alloc_zeros(max_sampled)?,
            top_k: stream.alloc_zeros(max_sampled)?,
            top_p: stream.alloc_zeros(max_sampled)?,
            masked: stream.alloc_zeros(max_sampled)?,
            allow: stream.alloc_zeros(max_sampled * words)?,
            logits: stream.alloc_zeros(max_sampled * spec.vocab_size)?,
            tokens_out: stream.alloc_zeros(max_sampled)?,
            logprobs_out: stream.alloc_zeros(max_sampled)?,
        };
        let i32_len = 6 * t + num_groups * (t + cfg.max_num_seqs * max_blocks_per_seq) + 3 * max_sampled;
        let slots = (0..SLOTS)
            .map(|_| -> anyhow::Result<Slot> {
                Ok(Slot {
                    i32s: HostBuf::new(&ctx, i32_len)?,
                    f32s: HostBuf::new(&ctx, 2 * max_sampled)?,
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
        let entry_bytes = 2 * entry_len.iter().sum::<usize>();
        let store_blocks = cfg.kv_store_bytes / entry_bytes;
        let disk_blocks = if store_blocks > 0 && cfg.kv_disk_dir.is_some() { cfg.kv_disk_bytes / entry_bytes } else { 0 };
        let disk = match &cfg.kv_disk_dir {
            Some(d) if disk_blocks > 0 => Some(insystem_core::DiskTier::new(d)?),
            _ => None,
        };
        let block_store = if store_blocks > 0 { Some(DeviceStore::new(&stream, store_blocks, entry_len, disk)?) } else { None };
        let kv_start = std::time::Instant::now();
        let kv_cache_bytes = match cfg.kv_cache_bytes {
            Some(b) => b,
            None => {
                // Room kept for cuBLAS workspaces and the decode graphs. The share counts the drop
                // in free memory since load began, so engines splitting a GPU must start in turn.
                const RESERVE: usize = 1 << 30;
                let (free, total) = ctx.mem_get_info()?;
                let budget = (total as f64 * cfg.gpu_memory_utilization) as usize;
                let used = free_at_start.saturating_sub(free);
                let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
                ensure!(budget > used + RESERVE && free > 2 * RESERVE, "--gpu-memory-utilization {} leaves no room for the KV cache: this engine uses {:.1} GiB, {:.1} GiB of {:.1} GiB free (engines sharing a GPU must start one at a time)", cfg.gpu_memory_utilization, gib(used), gib(free), gib(total));
                (budget - used - RESERVE).min(free - 2 * RESERVE)
            }
        };
        let (groups, layer_group) = plan_groups(&layers, &KvBudget { bytes: kv_cache_bytes, block_size: cfg.block_size, probe_blocks: 0 })?;
        ensure!(groups.len() == num_groups, "{} KV groups planned for {num_groups} attention kinds", groups.len());
        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        for (l, &g) in spec.layers.iter().zip(&layer_group) {
            let n = groups[g].num_blocks * cfg.block_size * l.attn.n_kv_heads * l.attn.head_dim;
            k_cache.push(stream.alloc_zeros::<u16>(n)?);
            v_cache.push(stream.alloc_zeros::<u16>(n)?);
        }
        startup::add("kv_cache", kv_start.elapsed());
        let fingerprint = format!("{}|{}|kv=bf16|layout=block,kv_head,slot,dim|block={}|shard=1", spec.name, store.content_id(), cfg.block_size);
        let mut rows = Rows::new(cfg.block_size, groups.len());
        rows.max_step_tokens = cfg.max_num_batched_tokens;
        let cuda_graphs = cfg.cuda_graphs;
        let times = (cfg.profile || cfg.base_kernels.is_some()).then(OpTimes::default);
        let probe = Probe::new(&ctx, &stream, spec.layers.len(), max_blocks_per_seq)?;
        let mut x = Self {
            spec,
            stream,
            gemm,
            plan,
            base,
            k_cache,
            v_cache,
            groups,
            layer_group,
            io,
            max_tokens: t,
            max_sampled,
            fingerprint,
            cfg,
            rows,
            block_store,
            store_blocks,
            disk_blocks,
            slots,
            next_slot: 0,
            queued: VecDeque::new(),
            done: VecDeque::new(),
            last_sampled_step: None,
            times,
            steps_timed: 0,
            marks: Marks::default(),
            attention: AttnStats::default(),
            probe,
        };
        if cuda_graphs {
            startup::time("cuda_graphs", || x.capture_graphs()).context("capturing decode graphs")?;
        }
        Ok(x)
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

    /// Queues a copy of block `c` from the KV cache into the store.
    fn save(&mut self, c: &BlockCopy) -> anyhow::Result<()> {
        let spans = self.block_spans(c);
        let store = self.block_store.as_mut().context("save with no block store")?;
        let Some(mut at) = store.slot_for_write(c.hash, c.group)? else { return Ok(()) };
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
        store.queued_write()
    }

    /// Copies block `c` from the KV cache to the store's disk tier, waiting for the stream.
    fn save_to_disk(&mut self, c: &BlockCopy) -> anyhow::Result<()> {
        let spans = self.block_spans(c);
        let mut data = vec![0u16; 2 * spans.iter().map(|(_, r)| r.len()).sum::<usize>()];
        self.stream.synchronize()?;
        let mut off = 0;
        for (l, r) in spans {
            for cache in [&self.k_cache[l], &self.v_cache[l]] {
                let view = cache.slice(r.clone());
                let (src, _g) = view.device_ptr(&self.stream);
                unsafe { cu::memcpy_dtoh_sync(&mut data[off..off + r.len()], src) }?;
                off += r.len();
            }
        }
        self.block_store.as_mut().context("save with no block store")?.write_disk(c.hash, c.group, data);
        Ok(())
    }

    /// Queues a copy of the store's entry for `c` into the KV cache; false if the store lacks
    /// it.
    fn load_block(&mut self, c: &BlockCopy) -> anyhow::Result<bool> {
        let spans = self.block_spans(c);
        let Some(store) = self.block_store.as_ref() else { return Ok(false) };
        let Some(mut at) = store.slot_ptr(&c.hash, c.group) else {
            let Some(data) = store.read_disk(&c.hash, c.group) else { return Ok(false) };
            return self.load_from_host(spans, &data);
        };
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

    /// Queues copies of an entry read from disk into the KV cache spans it fills.
    fn load_from_host(&mut self, spans: Vec<(usize, std::ops::Range<usize>)>, data: &[u16]) -> anyhow::Result<bool> {
        let st = &self.stream;
        let mut off = 0;
        for (l, r) in spans {
            let n = r.len();
            for cache in [&mut self.k_cache[l], &mut self.v_cache[l]] {
                let Some(src) = data.get(off..off + n) else { return Ok(false) };
                let mut view = cache.slice_mut(r.clone());
                let (dst, _g) = view.device_ptr_mut(st);
                // Pageable memory: the copy is staged before this returns, so `data` may go.
                unsafe { cu::memcpy_htod_async(dst, src, st.cu_stream()) }?;
                off += n;
            }
        }
        Ok(true)
    }
}

impl Executor for CudaExecutor {
    fn store(&self) -> Option<&dyn BlockStore> {
        self.block_store.as_ref().map(|s| s as &dyn BlockStore)
    }

    fn store_mut(&mut self) -> Option<&mut dyn BlockStore> {
        self.block_store.as_mut().map(|s| s as &mut dyn BlockStore)
    }

    fn decode_sizes(&self) -> Vec<usize> {
        self.plan.graphs.iter().map(|(b, _)| *b).collect()
    }

    fn cache_spec(&self) -> CacheSpec {
        CacheSpec { block_size: self.cfg.block_size, groups: self.groups.clone(), store_blocks: self.store_blocks, disk_blocks: self.disk_blocks, fingerprint: self.fingerprint.clone() }
    }

    /// Queues the step and returns; `wait` returns results in order.
    fn submit(&mut self, delta: StepDelta) -> anyhow::Result<()> {
        // A full pipeline, or a step that needs a queued step's tokens on the host, waits.
        while !self.queued.is_empty() && (self.queued.len() >= SLOTS || !self.rows.ready(&delta)) {
            let r = self.finish_oldest()?;
            self.done.push_back(r);
        }
        for h in &delta.evicts {
            self.block_store.as_mut().context("evict with no block store")?.forget(h);
        }
        for h in &delta.spills {
            self.block_store.as_mut().context("spill with no block store")?.spill(h);
        }
        let spilled: std::collections::HashSet<_> = delta.spills.iter().collect();
        for c in &delta.saves {
            if spilled.contains(&c.hash) {
                self.save_to_disk(c)?;
                continue;
            }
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

