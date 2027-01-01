//! `--device bytes`: an executor that computes nothing and moves real KV bytes.
//!
//! The KV cache and the block store are real memory of the model's real sizes, so everything
//! around the forward pass runs as it does on a GPU engine: saves, loads, spills to disk, a
//! peer mapping the store, blocks sent over HTTP. The forward pass itself is a wait of the
//! modelled step time ([`CostModel`], with the store's traffic left out of it since that is
//! really spent). It needs the model's `config.json` only: no weights, no GPU.
//!
//! Every block a step completes is filled with a pattern drawn from the tokens before its end,
//! so a block's bytes say which prefix they belong to. When a sequence starts with part of its
//! prompt already in the cache (a prefix hit, a load from the store, a fetch from a peer), each
//! of those blocks is checked against the sequence's own tokens; a block holding another
//! prefix's bytes, or bytes cut short on the way, is logged as `kv mismatch` and counted.
//!
//! The KV fingerprint names this executor, so an engine with real KV never takes these blocks.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use anyhow::Context;
use insystem_core::kvcache::{plan_groups, KvBudget};
use insystem_core::{BlockStore, CacheSpec, DiskTier, Executor, GroupSpec, KvKind, RequestId, Rows, Sampled, StepDelta, StepResult, NULL_BLOCK};
use insystem_kernels::KernelSet;
use insystem_model::ModelSpec;
use insystem_runtime::blockstore::ShmStore;
use serde_json::{json, Value};

use crate::device::Device;
use crate::replay::CostModel;

/// Values of a block checked beyond its first and last: one in this many.
const CHECK_EVERY: usize = 1024;

#[derive(clap::Args, Clone, Debug)]
pub struct BytesArgs {
    /// `--device bytes`: FLOP/s the modelled GPU achieves.
    #[arg(long, default_value_t = 400e12)]
    pub bytes_flops_per_s: f64,
    /// `--device bytes`: bytes of KV per second the modelled GPU reads.
    #[arg(long, default_value_t = 3e12)]
    pub bytes_hbm_bytes_per_s: f64,
    /// `--device bytes`: fixed seconds per modelled step.
    #[arg(long, default_value_t = 0.008)]
    pub bytes_step_s: f64,
    /// `--device bytes`: measured decode step times, `tokens:seconds` each, in place of the
    /// modelled time (as `replay --decode-step`).
    #[arg(long, value_delimiter = ',', value_parser = crate::replay::parse_step)]
    pub bytes_decode_step: Vec<(usize, f64)>,
    /// `--device bytes`: measured times prompt tokens add to a step, `tokens:seconds` each, in
    /// place of the modelled time (as `replay --prompt-step`).
    #[arg(long, value_delimiter = ',', value_parser = crate::replay::parse_step)]
    pub bytes_prompt_step: Vec<(usize, f64)>,
}

impl Default for BytesArgs {
    fn default() -> Self {
        Self { bytes_flops_per_s: 400e12, bytes_hbm_bytes_per_s: 3e12, bytes_step_s: 0.008, bytes_decode_step: Vec::new(), bytes_prompt_step: Vec::new() }
    }
}

impl BytesArgs {
    /// The step times of `spec` on the hardware these arguments describe; store traffic is free,
    /// since the executor really spends it.
    pub fn cost(&self, spec: &ModelSpec) -> CostModel {
        CostModel {
            step_s: self.bytes_step_s,
            flops_per_token: 2.0 * active_params(spec) as f64,
            attn_flops_per_ctx: spec.layers.iter().filter(|l| l.attn.sliding_window.is_none()).map(|l| 4.0 * (l.attn.n_heads * l.attn.head_dim) as f64).sum(),
            flops_per_s: self.bytes_flops_per_s,
            kv_bytes_per_token: crate::kv_bytes_per_token(spec) as f64,
            hbm_bytes_per_s: self.bytes_hbm_bytes_per_s,
            link_bytes_per_s: f64::INFINITY,
            decode_step: self.bytes_decode_step.clone(),
            prompt_step: self.bytes_prompt_step.clone(),
            draft_shapes: Vec::new(),
        }
    }
}

/// Parameters one token is multiplied with: the attention projections, the dense layers or the
/// routed experts of each layer, and the output head. The input embedding is a lookup.
fn active_params(spec: &ModelSpec) -> usize {
    let h = spec.hidden;
    let layers: usize = spec
        .layers
        .iter()
        .map(|l| {
            let a = &l.attn;
            h * (a.n_heads + 2 * a.n_kv_heads) * a.head_dim + a.n_heads * a.head_dim * h + match l.ffn {
                insystem_model::FfnSpec::Dense { intermediate } => 3 * h * intermediate,
                insystem_model::FfnSpec::Moe { n_experts, top_k, intermediate, .. } => top_k * 3 * h * intermediate + n_experts * h,
            }
        })
        .sum();
    layers + spec.vocab_size * h
}

pub struct BytesConfig {
    pub kv_cache_bytes: usize,
    pub kv_store_bytes: usize,
    pub kv_disk_bytes: usize,
    pub kv_disk_dir: Option<std::path::PathBuf>,
    pub block_size: usize,
    pub max_num_batched_tokens: usize,
    pub max_num_seqs: usize,
    pub cost: CostModel,
}

/// What the executor found when it checked blocks against the tokens of the sequences using them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Checks {
    /// Blocks checked, each once per group and sequence that started with it.
    pub blocks: u64,
    /// Of them, blocks holding other bytes than their sequence's prefix gives.
    pub mismatches: u64,
}

struct Seq {
    tokens: Vec<u32>,
    /// `tags[b]`: the tag of the tokens before the end of block `b`.
    tags: Vec<u64>,
    tables: Vec<Vec<u32>>,
}

impl Seq {
    /// Extends `tags` to every block `tokens` fills.
    fn tag_full_blocks(&mut self, block_size: usize) {
        while (self.tags.len() + 1) * block_size <= self.tokens.len() {
            let b = self.tags.len();
            let prev = if b == 0 { 0 } else { self.tags[b - 1] };
            self.tags.push(self.tokens[b * block_size..(b + 1) * block_size].iter().fold(mix64(prev ^ 0x9e3779b97f4a7c15), |h, &t| mix64(h ^ t as u64)));
        }
    }
}

pub struct ByteExecutor {
    pub spec: ModelSpec,
    block_size: usize,
    groups: Vec<GroupSpec>,
    /// Per group, bf16 values one block holds: K and V of every layer in the group.
    entry_len: Vec<usize>,
    /// Per group, every block's values back to back.
    cache: Vec<Vec<u16>>,
    block_store: Option<ShmStore>,
    store_blocks: usize,
    disk_blocks: usize,
    cost: CostModel,
    rows: Rows,
    seqs: HashMap<RequestId, Seq>,
    /// The token every sampling row gets, unless a grammar rules it out.
    token: u32,
    /// Finished steps not yet waited for, each with the time its modelled forward pass ends.
    results: VecDeque<(StepResult, Instant)>,
    /// When the modelled GPU is free of the steps submitted so far.
    free_at: Instant,
    pub checks: Checks,
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Value `i` of a block of `group` whose prefix has `tag`.
fn value(seed: u64, i: usize) -> u16 {
    if i < 4 {
        (seed >> (16 * i)) as u16
    } else {
        (seed as u16).wrapping_add((i as u16).wrapping_mul(0x9e37))
    }
}

fn seed(tag: u64, group: usize) -> u64 {
    mix64(tag ^ mix64(group as u64 + 1))
}

fn fill(block: &mut [u16], tag: u64, group: usize) {
    let s = seed(tag, group);
    for (i, v) in block.iter_mut().enumerate() {
        *v = value(s, i);
    }
}

/// Whether `block` holds what `fill` writes: its first four values, its last, and one in
/// `CHECK_EVERY` between.
fn holds(block: &[u16], tag: u64, group: usize) -> bool {
    let s = seed(tag, group);
    let n = block.len();
    (0..n.min(4)).chain((4..n).step_by(CHECK_EVERY)).chain(n.checked_sub(1)).all(|i| block[i] == value(s, i))
}

impl ByteExecutor {
    pub fn new(spec: ModelSpec, cfg: BytesConfig) -> anyhow::Result<Self> {
        let bs = cfg.block_size;
        let layers: Vec<(KvKind, usize)> = spec.layers.iter().map(|l| (l.attn.sliding_window.map_or(KvKind::Full, KvKind::Window), 2 * 2 * l.attn.n_kv_heads * l.attn.head_dim)).collect();
        let (groups, layer_group) = plan_groups(&layers, &KvBudget { bytes: cfg.kv_cache_bytes, block_size: bs, probe_blocks: 0, max_num_seqs: cfg.max_num_seqs, max_num_batched_tokens: cfg.max_num_batched_tokens })?;
        let entry_len: Vec<usize> = (0..groups.len()).map(|g| spec.layers.iter().zip(&layer_group).filter(|(_, &lg)| lg == g).map(|(l, _)| 2 * l.attn.n_kv_heads * l.attn.head_dim * bs).sum()).collect();
        // Zeroed pages are mapped when first written, so an unused cache costs no memory.
        let cache = groups.iter().zip(&entry_len).map(|(g, &n)| vec![0u16; g.num_blocks * n]).collect();
        let entry_bytes: usize = entry_len.iter().map(|n| 2 * n).sum();
        let store_blocks = cfg.kv_store_bytes / entry_bytes;
        let disk_blocks = if store_blocks > 0 && cfg.kv_disk_dir.is_some() { cfg.kv_disk_bytes / entry_bytes } else { 0 };
        let block_store = if store_blocks > 0 {
            let disk = match &cfg.kv_disk_dir {
                Some(d) if disk_blocks > 0 => Some(DiskTier::new(d)?),
                _ => None,
            };
            Some(ShmStore::new(store_blocks, entry_len.clone(), disk)?)
        } else {
            None
        };
        let mut rows = Rows::new(bs, groups.len());
        rows.max_step_tokens = cfg.max_num_batched_tokens;
        // Drafts would be judged against tokens this executor makes up.
        rows.drafter = Some(Box::new(|_| Vec::new()));
        let token = (0..spec.vocab_size as u32).find(|t| !spec.eos_token_ids.contains(t)).context("every token of the model ends a sequence")?;
        Ok(Self { spec, block_size: bs, groups, entry_len, cache, block_store, store_blocks, disk_blocks, cost: cfg.cost, rows, seqs: HashMap::new(), token, results: VecDeque::new(), free_at: Instant::now(), checks: Checks::default() })
    }

    fn block(&self, group: usize, block: u32) -> anyhow::Result<&[u16]> {
        let n = self.entry_len[group];
        self.cache[group].get(block as usize * n..(block as usize + 1) * n).with_context(|| format!("block {block} is past group {group}'s cache"))
    }

    fn block_mut(&mut self, group: usize, block: u32) -> anyhow::Result<&mut [u16]> {
        let n = self.entry_len[group];
        self.cache[group].get_mut(block as usize * n..(block as usize + 1) * n).with_context(|| format!("block {block} is past group {group}'s cache"))
    }

    /// Checks the blocks of `id`'s first `computed` tokens against its tokens.
    fn check_prefix(&mut self, id: RequestId, computed: usize) -> anyhow::Result<()> {
        let seq = &self.seqs[&id];
        let mut bad = Vec::new();
        let mut checked = 0;
        for (g, table) in seq.tables.iter().enumerate() {
            for (b, &block) in table.iter().enumerate().take(computed / self.block_size) {
                if block == NULL_BLOCK {
                    continue;
                }
                checked += 1;
                if !holds(self.block(g, block)?, seq.tags[b], g) {
                    bad.push((g, b, block));
                }
            }
        }
        self.checks.blocks += checked;
        self.checks.mismatches += bad.len() as u64;
        if let Some(&(group, index, block)) = bad.first() {
            crate::log::error("kv mismatch", json!({"seq": id, "blocks": bad.len(), "first_group": group, "first_index": index, "first_block": block, "computed_tokens": computed}));
        }
        Ok(())
    }
}

impl Executor for ByteExecutor {
    fn cache_spec(&self) -> CacheSpec {
        CacheSpec {
            block_size: self.block_size,
            groups: self.groups.clone(),
            store_blocks: self.store_blocks,
            disk_blocks: self.disk_blocks,
            fingerprint: format!("{}|bytes|kv=bf16|block={}|values={:?}", self.spec.name, self.block_size, self.entry_len),
        }
    }

    /// Moves the step's store traffic and fills the blocks it completes; `wait` returns once its
    /// modelled forward pass has ended.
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
            let data = self.block(c.group as usize, c.block)?.to_vec();
            let store = self.block_store.as_mut().context("save with no block store")?;
            if spilled.contains(&c.hash) {
                store.write_disk(c.hash, c.group, data);
            } else {
                store.write(c.hash, c.group, &data)?;
            }
        }
        for l in &delta.loads {
            let data = self.block_store.as_ref().and_then(|s| s.read(&l.copy.hash, l.copy.group));
            let block = self.block_mut(l.copy.group as usize, l.copy.block)?;
            match data {
                // An entry of another size is not this block's KV, wherever it came from.
                Some(data) if data.len() == block.len() => block.copy_from_slice(&data),
                _ => failed_loads.push(l.seq),
            }
        }
        failed_loads.dedup();
        let plan = self.rows.apply(&delta)?;
        for id in &delta.finished {
            self.seqs.remove(id);
        }
        for n in &delta.new_seqs {
            let mut seq = Seq { tokens: n.tokens.clone(), tags: Vec::new(), tables: n.blocks.clone() };
            seq.tag_full_blocks(self.block_size);
            self.seqs.insert(n.id, seq);
            self.check_prefix(n.id, n.num_computed as usize)?;
        }
        let mut sampled = Vec::with_capacity(plan.num_sampled());
        for (step, s) in delta.seqs.iter().zip(&plan.seqs) {
            let seq = self.seqs.get_mut(&s.seq_id).with_context(|| format!("seq {} is not known to the executor", s.seq_id))?;
            for (t, new) in seq.tables.iter_mut().zip(&step.new_blocks) {
                t.extend_from_slice(new);
            }
            if s.sample.is_some() {
                let token = match &s.mask {
                    Some(m) if !m.contains(&self.token) => *m.first().with_context(|| format!("seq {}: the grammar allows no token", s.seq_id))?,
                    _ => self.token,
                };
                seq.tokens.push(token);
                sampled.push(Sampled { token, logprob: 0.0, top: Vec::new() });
            }
            seq.tag_full_blocks(self.block_size);
            // Blocks whose last token this step computes.
            let (start, end) = ((s.ctx_len - s.q_len) as usize, s.ctx_len as usize);
            let filled: Vec<(usize, u32, u64)> = (start / self.block_size..end / self.block_size).flat_map(|b| seq.tables.iter().enumerate().map(move |(g, t)| (g, t[b], b))).filter(|&(_, block, _)| block != NULL_BLOCK).map(|(g, block, b)| (g, block, seq.tags[b])).collect();
            for (g, block, tag) in filled {
                fill(self.block_mut(g, block)?, tag, g);
            }
        }
        let seconds = if plan.num_tokens() == 0 { 0.0 } else { self.cost.step_time(&delta, &plan, self.block_size) };
        let mut res = self.rows.finish(&plan, &sampled)?;
        res.failed_loads = failed_loads;
        // The store traffic above took its real time; the forward pass follows it and the
        // steps before it.
        self.free_at = self.free_at.max(Instant::now()) + Duration::from_secs_f64(seconds);
        self.results.push_back((res, self.free_at));
        Ok(())
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        let (res, at) = self.results.pop_front().ok_or_else(|| anyhow::anyhow!("wait with no step submitted"))?;
        std::thread::sleep(at.saturating_duration_since(Instant::now()));
        Ok(res)
    }

    fn store(&self) -> Option<&dyn BlockStore> {
        self.block_store.as_ref().map(|s| s as &dyn BlockStore)
    }

    fn store_mut(&mut self) -> Option<&mut dyn BlockStore> {
        self.block_store.as_mut().map(|s| s as &mut dyn BlockStore)
    }
}

impl Device for ByteExecutor {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn kernels(&self) -> Value {
        json!({"device": "bytes", "kv_blocks_checked": self.checks.blocks, "kv_mismatches": self.checks.mismatches})
    }

    fn profile(&mut self) -> Option<&mut insystem_core::OpTimes> {
        None
    }

    fn swap_kernels(&mut self, _ks: KernelSet, _tol: f32) -> anyhow::Result<f32> {
        anyhow::bail!("--device bytes runs no kernels")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use insystem_core::{Engine, EngineConfig, Request, SamplingParams};

    fn spec(sliding: bool) -> ModelSpec {
        let mut cfg = json!({"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "eos_token_id": 0});
        if sliding {
            cfg["use_sliding_window"] = json!(true);
            cfg["sliding_window"] = json!(32);
            cfg["max_window_layers"] = json!(1);
        }
        insystem_model::hf::spec_from_config(&cfg).unwrap()
    }

    fn engine(spec: ModelSpec, store_bytes: usize, prefill: bool, depth: usize) -> Engine<ByteExecutor> {
        let cost = BytesArgs { bytes_step_s: 0.0, bytes_flops_per_s: 1e30, bytes_hbm_bytes_per_s: 1e30, ..Default::default() }.cost(&spec);
        let exec = ByteExecutor::new(spec, BytesConfig { kv_cache_bytes: 1 << 20, kv_store_bytes: store_bytes, kv_disk_bytes: 0, kv_disk_dir: None, block_size: 16, max_num_batched_tokens: 64, max_num_seqs: 4, cost }).unwrap();
        let cfg = EngineConfig { max_num_seqs: 8, max_num_batched_tokens: 64, max_model_len: 1024, enable_prefix_caching: true, eos_token_ids: vec![0], num_speculative_tokens: 0, pipeline_depth: depth, publish_kv_events: false, decode_reserve_tokens: 16, save_finished: prefill };
        Engine::new(cfg, exec).unwrap()
    }

    /// Runs `prompt` to `out` tokens; returns the tokens and how many of the prompt were cached.
    fn run(e: &mut Engine<ByteExecutor>, id: u64, prompt: Vec<u32>, out: u32) -> (Vec<u32>, usize) {
        e.add_request(Request { id, prompt, cache_salt: None, constraint: None, params: SamplingParams { max_tokens: out, ignore_eos: true, ..Default::default() } }).unwrap();
        let (mut tokens, mut cached) = (Vec::new(), 0);
        for _ in 0..10_000 {
            for o in e.step().unwrap() {
                cached = cached.max(o.num_cached_tokens);
                tokens.extend(o.new_tokens);
                if o.finished.is_some() {
                    return (tokens, cached);
                }
            }
        }
        panic!("request {id} did not finish");
    }

    fn prompt(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| 1 + (seed * 31 + i * 7) % 60).collect()
    }

    /// A routed model computes with its top-k experts only, and no model with its input embedding.
    #[test]
    fn step_cost_counts_what_a_token_is_multiplied_with() {
        let dense = spec(false);
        // Per layer: q, k, v, o projections and three dense matrices; then the head.
        assert_eq!(active_params(&dense), 3 * (32 * (4 + 2 * 2) * 8 + 4 * 8 * 32 + 3 * 32 * 64) + 64 * 32);
        let mut moe = dense.clone();
        for l in &mut moe.layers {
            l.ffn = insystem_model::FfnSpec::Moe { n_experts: 8, top_k: 2, intermediate: 64, routing: insystem_model::Routing::TopKSoftmax, activation: insystem_model::Activation::SiluMul, router_bias: false, expert_bias: false };
        }
        // Per layer: one more set of matrices than the dense layer's, and the router.
        assert_eq!(active_params(&moe) - active_params(&dense), 3 * (3 * 32 * 64 + 8 * 32));
        assert!(active_params(&moe) < moe.num_params());
    }

    #[test]
    fn a_block_holds_only_its_own_pattern() {
        let mut b = vec![0u16; 5000];
        fill(&mut b, 7, 1);
        assert!(holds(&b, 7, 1));
        assert!(!holds(&b, 8, 1) && !holds(&b, 7, 0));
        // A block cut short on the way keeps its head and loses its tail.
        let mut cut = b.clone();
        cut[3000..].fill(0);
        assert!(!holds(&cut, 7, 1));
        let last = b.len() - 1;
        b[last] ^= 1;
        assert!(!holds(&b, 7, 1));
    }

    /// The made-up token is never one that ends the sequence, and a request gets what it asked.
    #[test]
    fn generates_without_a_forward_pass() {
        for depth in [1, 2] {
            let mut e = engine(spec(false), 0, false, depth);
            let (tokens, cached) = run(&mut e, 1, prompt(1, 100), 40);
            assert_eq!((tokens, cached), (vec![1; 40], 0), "depth {depth}");
        }
    }

    /// A second request with the same prompt reuses the first's blocks, and each is checked.
    #[test]
    fn prefix_hits_are_checked_against_the_tokens() {
        for sliding in [false, true] {
            let mut e = engine(spec(sliding), 0, false, 2);
            run(&mut e, 1, prompt(1, 200), 4);
            assert_eq!(e.exec.checks, Checks::default());
            let (_, cached) = run(&mut e, 2, prompt(1, 200), 4);
            assert!(cached >= 176, "sliding {sliding}: {cached} cached");
            assert!(e.exec.checks.blocks >= 11 && e.exec.checks.mismatches == 0, "sliding {sliding}: {:?}", e.exec.checks);
        }
    }

    /// Bytes of another prefix under a sequence's blocks are found.
    #[test]
    fn a_wrong_block_is_a_mismatch() {
        let mut e = engine(spec(false), 0, false, 1);
        run(&mut e, 1, prompt(1, 200), 4);
        // Every cached block now holds the bytes of some other prefix.
        for g in e.exec.cache.iter_mut() {
            g.rotate_left(e.exec.entry_len[0]);
        }
        run(&mut e, 2, prompt(1, 200), 4);
        assert!(e.exec.checks.mismatches > 0, "{:?}", e.exec.checks);
    }

    /// A prefill engine's blocks, exported as bytes and imported by another engine, load into
    /// its cache as the prefix they were computed for.
    #[test]
    fn blocks_moved_between_engines_check_out() {
        let mut a = engine(spec(false), 1 << 20, true, 2);
        run(&mut a, 1, prompt(3, 200), 1);
        let hashes = insystem_kvkey::block_hashes(a.sched.cfg.kv_root, &prompt(3, 200), 16);
        let blocks = a.export(&hashes).unwrap();
        assert_eq!(blocks.len(), hashes.len());
        let mut b = engine(spec(false), 1 << 20, false, 2);
        b.import(&blocks, None).unwrap();
        let (_, cached) = run(&mut b, 1, prompt(3, 200), 4);
        assert_eq!(cached, 192);
        assert_eq!(b.exec.checks, Checks { blocks: 12, mismatches: 0 });
        // The same bytes under another prompt's hashes: the transfer delivered the wrong prefix.
        let other = insystem_kvkey::block_hashes(a.sched.cfg.kv_root, &prompt(4, 200), 16);
        let wrong: Vec<_> = blocks.iter().zip(&other).map(|(blk, &hash)| insystem_core::ExportedBlock { hash, ..blk.clone() }).collect();
        let mut c = engine(spec(false), 1 << 20, false, 2);
        c.import(&wrong, None).unwrap();
        run(&mut c, 1, prompt(4, 200), 4);
        assert_eq!(c.exec.checks, Checks { blocks: 12, mismatches: 12 });
    }
}
