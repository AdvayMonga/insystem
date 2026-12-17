//! Replays agentic traces (the WekaTrace format of the AgentX corpora) through the real
//! scheduler and KV cache, with a simulated executor that charges each step a modelled GPU time
//! instead of running a model. It answers how many prompt tokens a cache and store
//! configuration serves from memory, how many it recomputes, and what that does to time to
//! first token and throughput.
//!
//! With `--engines N` a router places each request on one of N engines (each its own GPU): by
//! turn (`round-robin`), by load (`least-loaded`), by session (`session`: a session stays where
//! it started) or by cached prefix (`prefix`: the fewest uncached blocks plus the engine's active
//! blocks, as Dynamo's KV router scores). The block store is either one per engine or one index
//! shared by all (`--store-scope`). `--fail-at` fails engine 0 mid-run. The routers other than
//! `session` are the alternatives it was measured against.
//!
//! Each trace is one session: main-agent requests and sub-agent chains, each with its start
//! time, original latency, output length and the 64-token hash blocks of its prompt (equal ids
//! within a session mean equal tokens). A request is issued when the latest request of its
//! session that had finished before it started in the trace finishes in the replay, plus the
//! same gap (capped). `--concurrency` sessions run at once; when one ends the next starts.
//! Prompt tokens are synthesized per hash block, so shared prefixes behave as in the trace;
//! prefixes shared across sessions (system prompts) are not visible, since block ids are
//! per-session.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::io::BufRead;
use std::path::PathBuf;

use clap::{Args, ValueEnum};
use insystem_core::{CacheSpec, Engine, EngineConfig, Executor, GroupSpec, KvKind, Request, Rows, Sampled, SamplingParams, StepDelta, StepResult, StoreIndex};
use serde::Deserialize;
use serde_json::json;

#[derive(Args, Debug)]
pub struct ReplayArgs {
    /// Trace file (JSON lines, one session per line).
    #[arg(long)]
    pub traces: PathBuf,
    /// Sessions replayed (in file order); 0 means all.
    #[arg(long, default_value_t = 0)]
    pub sessions: usize,
    #[arg(long, default_value_t = 16)]
    pub concurrency: usize,
    /// Longest gap between a request and the one it follows, in seconds.
    #[arg(long, default_value_t = 600.0)]
    pub max_gap: f64,
    /// KV cache capacity in tokens.
    #[arg(long, default_value_t = 420_000)]
    pub kv_tokens: usize,
    /// Block store capacity in tokens (0: no store).
    #[arg(long, default_value_t = 0)]
    pub store_tokens: usize,
    #[arg(long, default_value_t = 64)]
    pub max_num_seqs: usize,
    #[arg(long, default_value_t = 8192)]
    pub max_num_batched_tokens: usize,
    #[arg(long, default_value_t = 270_000)]
    pub max_model_len: usize,
    /// Output tokens each request is promised KV room for when admitted.
    #[arg(long, default_value_t = 512)]
    pub decode_reserve_tokens: usize,
    /// Engines (GPUs) behind the router; `--concurrency` counts sessions across all of them.
    #[arg(long, default_value_t = 1)]
    pub engines: usize,
    #[arg(long, value_enum, default_value_t = Router::Session)]
    pub router: Router,
    #[arg(long, value_enum, default_value_t = StoreScope::Engine)]
    pub store_scope: StoreScope,
    /// Simulated time at which engine 0 fails: its cache and its own store are lost and its
    /// requests are sent again through the router.
    #[arg(long)]
    pub fail_at: Option<f64>,
    /// While sequences run, waiting requests are admitted on every this-many-th step.
    #[arg(long, default_value_t = 1)]
    pub admit_every: usize,
    /// Changes of `--concurrency` during the run, `seconds:sessions` each (`20:64,40:512`).
    #[arg(long, value_delimiter = ',', value_parser = parse_shift)]
    pub concurrency_at: Vec<(f64, usize)>,
    /// Simulated seconds between plans: the admission interval follows the workload profile.
    #[arg(long)]
    pub adapt_every_s: Option<f64>,
    /// Longest mean wait before admission a planned admission interval may add, seconds.
    #[arg(long, default_value_t = 0.05)]
    pub admit_wait_s: f64,
    #[command(flatten)]
    pub cost: CostModel,
}

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
pub enum Router {
    RoundRobin,
    LeastLoaded,
    Session,
    Prefix,
}

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
pub enum StoreScope {
    /// Each engine has its own store (host memory beside its GPU), `--store-tokens` each.
    Engine,
    /// One store index for all engines, `--store-tokens` in total.
    Shared,
}

/// Modelled time of one step. Defaults are rough numbers for gpt-oss-120b on one H100:
/// 5.1B active parameters, 18 full-attention layers of 64 heads x 64 dims, 36 KB of KV per
/// token, ~400 TFLOP/s and ~3 TB/s achieved.
#[derive(Args, Debug, Clone)]
pub struct CostModel {
    /// Fixed time per step (weights read, launch), seconds.
    #[arg(long, default_value_t = 0.008)]
    pub step_s: f64,
    /// Matmul FLOPs per token (2 x active parameters).
    #[arg(long, default_value_t = 10.2e9)]
    pub flops_per_token: f64,
    /// Attention FLOPs per token per token of context (4 x heads x head dim x full layers).
    #[arg(long, default_value_t = 295e3)]
    pub attn_flops_per_ctx: f64,
    #[arg(long, default_value_t = 400e12)]
    pub flops_per_s: f64,
    /// KV bytes per token of context, read by every decode step.
    #[arg(long, default_value_t = 36864.0)]
    pub kv_bytes_per_token: f64,
    #[arg(long, default_value_t = 3e12)]
    pub hbm_bytes_per_s: f64,
    /// Host link bandwidth for store loads and saves.
    #[arg(long, default_value_t = 25e9)]
    pub link_bytes_per_s: f64,
    /// Measured decode step times, `rows:seconds` each (`16:0.0055,64:0.0217`): a step's
    /// one-token sequences cost the time of the smallest listed size that holds them, in place
    /// of their modelled time.
    #[arg(long, value_delimiter = ',', value_parser = parse_step)]
    pub decode_step: Vec<(usize, f64)>,
    /// Measured times of steps that decode and prefill together, by one-token sequences, as
    /// `--decode-step`; such a step costs this plus the modelled time of its prefill tokens.
    #[arg(long, value_delimiter = ',', value_parser = parse_step)]
    pub mixed_step: Vec<(usize, f64)>,
}

fn parse_shift(s: &str) -> Result<(f64, usize), String> {
    let (t, n) = s.split_once(':').ok_or("expected seconds:sessions")?;
    Ok((t.parse().map_err(|e| format!("{e}"))?, n.parse().map_err(|e| format!("{e}"))?))
}

fn parse_step(s: &str) -> Result<(usize, f64), String> {
    let (rows, t) = s.split_once(':').ok_or("expected rows:seconds")?;
    Ok((rows.parse().map_err(|e| format!("{e}"))?, t.parse().map_err(|e| format!("{e}"))?))
}

impl CostModel {
    fn step_time(&self, d: &StepDelta, plan: &insystem_core::BatchPlan, block_size: usize) -> f64 {
        let mut flops = 0.0;
        let mut kv_read = 0.0;
        let measured = !self.decode_step.is_empty();
        let decoding = plan.seqs.iter().filter(|s| measured && s.q_len == 1).count();
        for s in plan.seqs.iter().filter(|s| !(measured && s.q_len == 1)) {
            let (q, ctx) = (s.q_len as f64, s.ctx_len as f64);
            let start = ctx - q;
            // Each new token attends to everything before it and to itself.
            flops += q * self.flops_per_token + self.attn_flops_per_ctx * (q * start + q * (q + 1.0) / 2.0);
            kv_read += ctx * self.kv_bytes_per_token;
        }
        let moved = (d.loads.len() + d.saves.len()) as f64 * block_size as f64 * self.kv_bytes_per_token;
        let modelled = if decoding == plan.seqs.len() { 0.0 } else { (if decoding > 0 { 0.0 } else { self.step_s }) + flops / self.flops_per_s + kv_read / self.hbm_bytes_per_s };
        let mixed = decoding > 0 && decoding < plan.seqs.len() && !self.mixed_step.is_empty();
        modelled + Self::lookup(if mixed { &self.mixed_step } else { &self.decode_step }, decoding) + moved / self.link_bytes_per_s
    }

    /// The time `table` gives a step of `rows` one-token sequences: that of the smallest listed
    /// size that holds them, or the largest size's time in proportion past it.
    fn lookup(table: &[(usize, f64)], rows: usize) -> f64 {
        if rows == 0 {
            return 0.0;
        }
        match table.iter().filter(|(n, _)| *n >= rows).min_by_key(|(n, _)| *n) {
            Some(&(_, t)) => t,
            None => table.iter().max_by_key(|(n, _)| *n).map_or(0.0, |&(n, t)| t * rows as f64 / n as f64),
        }
    }
}

/// An executor that keeps sequence state but computes nothing: it samples token 0 and adds the
/// modelled step time to its clock.
struct SimExecutor {
    rows: Rows,
    spec: CacheSpec,
    cost: CostModel,
    clock: f64,
    /// Modelled time spent running steps.
    busy: f64,
    last: f64,
    results: VecDeque<StepResult>,
}

impl Executor for SimExecutor {
    fn cache_spec(&self) -> CacheSpec {
        self.spec.clone()
    }

    fn submit(&mut self, delta: StepDelta) -> anyhow::Result<()> {
        let plan = self.rows.apply(&delta)?;
        let t = self.cost.step_time(&delta, &plan, self.spec.block_size);
        self.clock += t;
        self.busy += t;
        self.last = t;
        let sampled = vec![Sampled { token: 0, logprob: 0.0, top: vec![] }; plan.num_sampled()];
        self.results.push_back(self.rows.finish(&plan, &sampled)?);
        Ok(())
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        self.results.pop_front().ok_or_else(|| anyhow::anyhow!("wait with no step submitted"))
    }

    fn step_seconds(&self) -> Option<f64> {
        Some(self.last)
    }

    /// The simulator keeps no KV bytes.
    fn store(&self) -> Option<&dyn insystem_core::BlockStore> {
        None
    }

    fn store_mut(&mut self) -> Option<&mut dyn insystem_core::BlockStore> {
        None
    }
}

#[derive(Deserialize)]
struct TraceReq {
    t: f64,
    #[serde(default)]
    out: u32,
    #[serde(default)]
    hash_ids: Vec<u64>,
    #[serde(default)]
    api_time: f64,
    #[serde(default)]
    requests: Vec<TraceReq>,
}

#[derive(Deserialize)]
struct Trace {
    block_size: usize,
    requests: Vec<TraceReq>,
}

/// One request of a session, ready to replay.
struct SimReq {
    hash_ids: Vec<u64>,
    out: u32,
    /// Index of the request it follows and the gap after it, or the offset from session start.
    after: Option<usize>,
    gap: f64,
}

fn load_session(line: &str, max_gap: f64) -> anyhow::Result<(usize, Vec<SimReq>)> {
    let tr: Trace = serde_json::from_str(line)?;
    let mut flat: Vec<&TraceReq> = Vec::new();
    for r in &tr.requests {
        if r.requests.is_empty() {
            if !r.hash_ids.is_empty() {
                flat.push(r);
            }
        } else {
            flat.extend(r.requests.iter().filter(|q| !q.hash_ids.is_empty()));
        }
    }
    flat.sort_by(|a, b| a.t.total_cmp(&b.t));
    let t0 = flat.first().map_or(0.0, |r| r.t);
    let reqs = flat
        .iter()
        .enumerate()
        .map(|(i, r)| {
            // The request it follows: the latest one to have finished before it started.
            let dep = (0..i).filter(|&j| flat[j].t + flat[j].api_time <= r.t).max_by(|&a, &b| (flat[a].t + flat[a].api_time).total_cmp(&(flat[b].t + flat[b].api_time)));
            let gap = match dep {
                Some(j) => r.t - (flat[j].t + flat[j].api_time),
                None => r.t - t0,
            };
            SimReq { hash_ids: r.hash_ids.clone(), out: r.out.max(1), after: dep, gap: gap.clamp(0.0, max_gap) }
        })
        .collect();
    Ok((tr.block_size, reqs))
}

/// Deterministic tokens for one hash block of one session.
fn block_tokens(session: usize, id: u64, block: usize, out: &mut Vec<u32>) {
    for j in 0..block as u64 {
        let mut x = (session as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ id.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ j.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        x = x.wrapping_mul(0xd6e8_feb8_6659_fd93);
        x ^= x >> 32;
        out.push(1 + (x % 199_999) as u32);
    }
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

pub fn run(a: ReplayArgs) -> anyhow::Result<()> {
    let file = std::io::BufReader::new(std::fs::File::open(&a.traces)?);
    let mut sessions = Vec::new();
    let mut trace_block = 64;
    for line in file.lines() {
        let (bs, reqs) = load_session(&line?, a.max_gap)?;
        trace_block = bs;
        sessions.push(reqs);
        if a.sessions > 0 && sessions.len() == a.sessions {
            break;
        }
    }
    let block_size = 16;
    let spec = CacheSpec {
        block_size,
        groups: vec![GroupSpec { kind: KvKind::Full, num_blocks: a.kv_tokens / block_size }],
        store_blocks: a.store_tokens / block_size,
        fingerprint: "replay".into(),
    };
    let cfg = EngineConfig {
        max_num_seqs: a.max_num_seqs,
        max_num_batched_tokens: a.max_num_batched_tokens,
        max_model_len: a.max_model_len,
        enable_prefix_caching: true,
        eos_token_ids: vec![],
        num_speculative_tokens: 0,
        pipeline_depth: 1,
        publish_kv_events: false,
        decode_reserve_tokens: a.decode_reserve_tokens,
        save_finished: false,
    };
    let shared = StoreIndex::handle(spec.store_blocks);
    let mut engines = Vec::with_capacity(a.engines);
    for _ in 0..a.engines.max(1) {
        let exec = SimExecutor { rows: Rows::new(block_size, 1), spec: spec.clone(), cost: a.cost.clone(), clock: 0.0, busy: 0.0, last: 0.0, results: VecDeque::new() };
        let store = match a.store_scope {
            StoreScope::Engine => StoreIndex::handle(spec.store_blocks),
            StoreScope::Shared => shared.clone(),
        };
        engines.push(Engine::with_store(cfg.clone(), exec, store)?);
        engines.last_mut().unwrap().sched.admit_every = a.admit_every;
    }
    let root = engines[0].sched.cfg.kv_root;
    let mut planned = vec![0.0f64; engines.len()];
    let mut planners = vec![insystem_core::profile::AdmissionPlanner::default(); engines.len()];
    let mut plans: Vec<(f64, usize)> = Vec::new();

    // Pending issues: (time, session, request). Per session: remaining requests and, per
    // request, the ones that follow it.
    let mut heap: BinaryHeap<Reverse<(u64, usize, usize)>> = BinaryHeap::new();
    let ns = |t: f64| (t * 1e9) as u64;
    let mut followers: Vec<Vec<Vec<usize>>> = Vec::new();
    let mut remaining: Vec<usize> = Vec::new();
    for s in &sessions {
        let mut f = vec![Vec::new(); s.len()];
        for (i, r) in s.iter().enumerate() {
            if let Some(d) = r.after {
                f[d].push(i);
            }
        }
        followers.push(f);
        remaining.push(s.len());
    }
    let start_session = |si: usize, now: f64, heap: &mut BinaryHeap<Reverse<(u64, usize, usize)>>| {
        for (i, r) in sessions[si].iter().enumerate() {
            if r.after.is_none() {
                heap.push(Reverse((ns(now + r.gap), si, i)));
            }
        }
    };
    let mut next_session = 0;
    while next_session < sessions.len().min(a.concurrency) {
        start_session(next_session, 0.0, &mut heap);
        next_session += 1;
    }

    // Request id → (session, request, issue time, first token time, engine).
    let mut inflight: HashMap<u64, (usize, usize, f64, Option<f64>, usize)> = HashMap::new();
    // Per request with two or more output tokens: seconds per output token after the first.
    let mut itl = Vec::new();
    let mut sticky: HashMap<usize, usize> = HashMap::new();
    let mut next_id = 0u64;
    let mut turn = 0usize;
    let (mut prompt_tokens, mut cached_tokens, mut output_tokens, mut skipped) = (0u64, 0u64, 0u64, 0usize);
    let mut ttft = Vec::new();
    let mut e2e = Vec::new();
    let mut done = 0usize;
    let mut stalled = 0usize;
    // Output tokens in each simulated second, and each first token's time and wait.
    let mut per_second: Vec<u64> = Vec::new();
    let mut ttft_at: Vec<(f64, f64)> = Vec::new();
    let mut shifts: VecDeque<(f64, usize)> = a.concurrency_at.iter().copied().collect();
    let (mut cap, mut surplus) = (a.concurrency, 0usize);
    let total: usize = sessions.iter().map(Vec::len).sum();
    let load = |e: &Engine<SimExecutor>| e.sched.num_running() + e.sched.num_waiting();
    let mut alive = vec![true; engines.len()];
    while done + skipped < total {
        let clock_now = engines.iter().zip(&alive).filter(|(_, &a)| a).map(|(e, _)| e.exec.clock).fold(f64::INFINITY, f64::min);
        if let Some(t_fail) = a.fail_at.filter(|&t| alive[0] && engines.len() > 1 && (clock_now >= t || heap.peek().is_some_and(|Reverse((d, _, _))| *d as f64 / 1e9 >= t))) {
            // Engine 0 fails: what it was running is sent again, from the failure time.
            alive[0] = false;
            let lost: Vec<u64> = inflight.iter().filter(|(_, v)| v.4 == 0).map(|(&id, _)| id).collect();
            for id in lost {
                let (si, ri, _, _, _) = inflight.remove(&id).unwrap();
                heap.push(Reverse((ns(t_fail), si, ri)));
            }
            sticky.retain(|_, e| *e != 0);
            continue;
        }
        let now = engines.iter().map(|e| e.exec.clock).fold(f64::INFINITY, f64::min);
        if let Some(&(t, n)) = shifts.front().filter(|(t, _)| *t <= now) {
            shifts.pop_front();
            if n < cap {
                surplus += cap - n;
            } else {
                let grow = (n - cap).saturating_sub(surplus);
                surplus -= surplus.min(n - cap);
                for _ in 0..grow.min(sessions.len() - next_session) {
                    start_session(next_session, t, &mut heap);
                    next_session += 1;
                }
            }
            cap = n;
        }
        // The busy engine furthest behind steps next, unless a request is due before its clock.
        let next_engine = (0..engines.len()).filter(|&e| alive[e] && engines[e].has_work()).min_by(|&x, &y| engines[x].exec.clock.total_cmp(&engines[y].exec.clock));
        let due = heap.peek().map(|Reverse((t, _, _))| *t as f64 / 1e9);
        if let Some(t) = due.filter(|&t| next_engine.is_none_or(|e| t <= engines[e].exec.clock)) {
            let Reverse((_, si, ri)) = heap.pop().unwrap();
            let r = &sessions[si][ri];
            let mut prompt = Vec::with_capacity(r.hash_ids.len() * trace_block);
            for &h in &r.hash_ids {
                block_tokens(si, h, trace_block, &mut prompt);
            }
            let live: Vec<usize> = (0..engines.len()).filter(|&e| alive[e]).collect();
            let lightest = *live.iter().min_by_key(|&&e| load(&engines[e])).unwrap();
            let e = match a.router {
                Router::RoundRobin => {
                    turn += 1;
                    live[turn % live.len()]
                }
                Router::LeastLoaded => lightest,
                Router::Session => *sticky.entry(si).or_insert(lightest),
                Router::Prefix => {
                    let hashes = insystem_kvkey::block_hashes(root, &prompt[..prompt.len() - 1], block_size);
                    *live.iter().min_by_key(|&&e| hashes.len() - engines[e].sched.kv.cached_prefix_len(&hashes) + engines[e].sched.active_blocks()).unwrap()
                }
            };
            let eng = &mut engines[e];
            eng.exec.clock = eng.exec.clock.max(t);
            let id = next_id;
            next_id += 1;
            let n = prompt.len();
            let req = Request { id, prompt, cache_salt: None, constraint: None, params: SamplingParams { max_tokens: r.out, ignore_eos: true, ..Default::default() } };
            match eng.add_request(req) {
                Ok(()) => {
                    prompt_tokens += n as u64;
                    inflight.insert(id, (si, ri, t, None, e));
                }
                Err(_) => {
                    // Too long for this configuration: counted, and its followers go on.
                    skipped += 1;
                    finish(si, ri, t, &sessions, &followers, &mut remaining, &mut heap, &mut next_session, &mut surplus, &start_session);
                }
            }
            continue;
        }
        let Some(e) = next_engine else { break };
        let eng = &mut engines[e];
        let before = eng.stats.steps;
        let outs = eng.step()?;
        if a.adapt_every_s.is_some_and(|d| eng.exec.clock - planned[e] >= d) {
            planned[e] = eng.exec.clock;
            if eng.sched.profile.schedules >= insystem_core::profile::ADMISSION_WINDOW {
                if let Some(n) = planners[e].plan(&eng.sched.profile, eng.sched.admit_every, a.admit_wait_s) {
                    eng.sched.admit_every = n;
                    plans.push((eng.exec.clock, n));
                }
                eng.sched.profile = insystem_core::profile::WorkloadProfile::new();
            }
        }
        if eng.stats.steps == before {
            stalled += 1;
            anyhow::ensure!(stalled < 1000, "engine {e} stalled: {} running, {} waiting, free blocks {:?}, clock {:.1}s", eng.sched.num_running(), eng.sched.num_waiting(), eng.sched.kv.num_free(), eng.exec.clock);
        } else {
            stalled = 0;
        }
        let now = eng.exec.clock;
        for o in outs {
            let Some(entry) = inflight.get_mut(&o.id) else { continue };
            if entry.3.is_none() && !o.new_tokens.is_empty() {
                entry.3 = Some(now);
                ttft.push(now - entry.2);
                ttft_at.push((now, now - entry.2));
                cached_tokens += o.num_cached_tokens as u64;
            }
            output_tokens += o.new_tokens.len() as u64;
            let sec = now as usize;
            if per_second.len() <= sec {
                per_second.resize(sec + 1, 0u64);
            }
            per_second[sec] += o.new_tokens.len() as u64;
            if o.finished.is_some() {
                let (si, ri, t_issue, first, _) = inflight.remove(&o.id).unwrap();
                e2e.push(now - t_issue);
                let out = sessions[si][ri].out as f64;
                if let Some(f) = first.filter(|_| out > 1.0) {
                    itl.push((now - f) / (out - 1.0));
                }
                done += 1;
                finish(si, ri, now, &sessions, &followers, &mut remaining, &mut heap, &mut next_session, &mut surplus, &start_session);
            }
        }
    }
    let busy: Vec<f64> = engines.iter().map(|e| e.exec.busy).collect();
    let busy_total: f64 = busy.iter().sum();
    let busy_max = busy.iter().cloned().fold(0.0, f64::max);
    let elapsed = engines.iter().map(|e| e.exec.clock).fold(0.0, f64::max);
    let tokens = (prompt_tokens + output_tokens) as f64;
    println!(
        "{}",
        json!({
            "sessions": sessions.len(),
            "requests": done,
            "skipped_too_long": skipped,
            "engines": engines.len(),
            "router": format!("{:?}", a.router),
            "store_scope": format!("{:?}", a.store_scope),
            "fail_at": a.fail_at,
            "concurrency": a.concurrency,
            "kv_tokens": a.kv_tokens,
            "store_tokens": a.store_tokens,
            "max_gap_s": a.max_gap,
            "decode_reserve_tokens": a.decode_reserve_tokens,
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "hit_rate": cached_tokens as f64 / prompt_tokens.max(1) as f64,
            "prefill_tokens_computed": engines.iter().map(|e| e.stats.prefill_tokens).sum::<u64>(),
            "output_tokens": output_tokens,
            "preemptions": engines.iter().map(|e| e.sched.num_preemptions).sum::<u64>(),
            "sim_seconds": elapsed,
            "busy_seconds": busy_total,
            // Tokens per second of GPU time spent, and the busiest engine's share against an even
            // split (1.0 is perfectly balanced).
            "busy_tok_s": tokens / busy_total.max(1e-9),
            "imbalance": busy_max * engines.len() as f64 / busy_total.max(1e-9),
            // AgentX's interactivity: output tokens per second a user sees, 1 / inter-token latency.
            "interactivity_p50_tok_s": 1.0 / pct(&mut itl, 0.5).max(1e-9),
            "ttft_p50_s": pct(&mut ttft, 0.5),
            "ttft_p90_s": pct(&mut ttft, 0.9),
            "e2e_p50_s": pct(&mut e2e, 0.5),
            "admit_every_plans": plans,
            "output_tokens_per_second": per_second,
            "ttft_at": if a.concurrency_at.is_empty() { vec![] } else { ttft_at },
            "steps": engines.iter().map(|e| e.stats.steps).sum::<u64>(),
        })
    );
    Ok(())
}

/// Marks a request done: issues its followers, and when its session has nothing left, starts
/// the next session, unless `surplus` sessions are still to end without a successor.
#[allow(clippy::too_many_arguments)]
fn finish(
    si: usize,
    ri: usize,
    now: f64,
    sessions: &[Vec<SimReq>],
    followers: &[Vec<Vec<usize>>],
    remaining: &mut [usize],
    heap: &mut BinaryHeap<Reverse<(u64, usize, usize)>>,
    next_session: &mut usize,
    surplus: &mut usize,
    start_session: &dyn Fn(usize, f64, &mut BinaryHeap<Reverse<(u64, usize, usize)>>),
) {
    for &f in &followers[si][ri] {
        heap.push(Reverse((((now + sessions[si][f].gap) * 1e9) as u64, si, f)));
    }
    remaining[si] -= 1;
    if remaining[si] == 0 && *surplus > 0 {
        *surplus -= 1;
    } else if remaining[si] == 0 && *next_session < sessions.len() {
        start_session(*next_session, now, heap);
        *next_session += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        cost: CostModel,
    }

    #[test]
    fn a_decode_step_costs_the_smallest_measured_size_that_holds_it() {
        let cost = Cli::parse_from(["x", "--decode-step", "16:0.005,64:0.02"]).cost;
        assert_eq!(CostModel::lookup(&cost.decode_step, 0), 0.0);
        assert_eq!(CostModel::lookup(&cost.decode_step, 9), 0.005);
        assert_eq!(CostModel::lookup(&cost.decode_step, 17), 0.02);
        assert_eq!(CostModel::lookup(&cost.decode_step, 128), 0.04);
    }
}
