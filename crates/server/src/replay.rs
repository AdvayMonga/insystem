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
//!
//! A line with `start` is a recorded request (`record.rs`): it is issued at that time whatever
//! the concurrency, and its block ids are the engine's own, equal across requests that share a
//! prefix. `--setup` gives the setup the scheduler runs.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::io::BufRead;
use std::path::PathBuf;

use clap::{Args, Parser, ValueEnum};
use insystem_core::{CacheSpec, Engine, EngineConfig, Executor, GroupSpec, KvKind, Policy, Request, Rows, Sampled, SamplingParams, Setup, StepDelta, StepResult, StoreIndex};
use serde::Deserialize;
use serde_json::json;

#[derive(Args, Debug, Clone)]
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
    /// Capacity in tokens of the store's disk tier, behind its memory (0: none).
    #[arg(long, default_value_t = 0)]
    pub disk_tokens: usize,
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
    /// Turn prefix caching off (vLLM's `--no-enable-prefix-caching`).
    #[arg(long)]
    pub no_prefix_caching: bool,
    /// Simulated time at which engine 0 fails: its cache and its own store are lost and its
    /// requests are sent again through the router.
    #[arg(long)]
    pub fail_at: Option<f64>,
    /// Steps each engine keeps in flight.
    #[arg(long, default_value_t = 1)]
    pub pipeline_depth: usize,
    /// The setup the scheduler runs (JSON: `values`, `script`); none for the default values.
    #[arg(long)]
    pub setup: Option<PathBuf>,
    /// Score the run against this target file.
    #[arg(long)]
    pub target: Option<PathBuf>,
    /// Changes of `--concurrency` during the run, `seconds:sessions` each (`20:64,40:512`).
    #[arg(long, value_delimiter = ',', value_parser = parse_shift)]
    pub concurrency_at: Vec<(f64, usize)>,
    #[command(flatten)]
    pub cost: CostModel,
}

#[derive(Parser)]
struct Defaults {
    #[command(flatten)]
    args: ReplayArgs,
}

impl ReplayArgs {
    /// The arguments with every flag at its default.
    pub fn defaults() -> Self {
        Defaults::parse_from(["replay", "--traces", "-"]).args
    }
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
    /// Measured decode step times, `tokens:seconds` each (`16:0.0055,64:0.0217`): a step's
    /// decode tokens cost the time on the line through the listed sizes around them, in place of
    /// their modelled time.
    #[arg(long, value_delimiter = ',', value_parser = parse_step)]
    pub decode_step: Vec<(usize, f64)>,
    /// Measured times a step's prompt tokens add to it, as `--decode-step`, in place of their
    /// modelled time.
    #[arg(long, value_delimiter = ',', value_parser = parse_step)]
    pub prompt_step: Vec<(usize, f64)>,
    /// Batch sizes a step of decode rows alone is padded up to (`1,2,4,8,16,32`); none pads none.
    #[arg(long, value_delimiter = ',')]
    pub decode_sizes: Vec<usize>,
    /// Measured drafts, as the workload profile counts them: `[l * 9 + r]` drafts of `l` tokens
    /// whose first `r` were right. Empty: rows take no drafts.
    #[arg(skip)]
    pub draft_shapes: Vec<u64>,
}

fn parse_shift(s: &str) -> Result<(f64, usize), String> {
    let (t, n) = s.split_once(':').ok_or("expected seconds:sessions")?;
    Ok((t.parse().map_err(|e| format!("{e}"))?, n.parse().map_err(|e| format!("{e}"))?))
}

pub fn parse_step(s: &str) -> Result<(usize, f64), String> {
    let (rows, t) = s.split_once(':').ok_or("expected rows:seconds")?;
    Ok((rows.parse().map_err(|e| format!("{e}"))?, t.parse().map_err(|e| format!("{e}"))?))
}

impl CostModel {
    pub fn step_time(&self, d: &StepDelta, plan: &insystem_core::BatchPlan, block_size: usize) -> f64 {
        let mut flops = 0.0;
        let mut kv_read = 0.0;
        let measured = !self.decode_step.is_empty();
        // A sequence given one token is a decode row; its drafts are decode tokens beside it.
        let decodes = |i: usize| measured && d.seqs[i].num_tokens == 1;
        let decoding = plan.seqs.iter().enumerate().filter(|(i, _)| decodes(*i)).map(|(_, s)| s.q_len as usize).sum::<usize>();
        let rows = (0..plan.seqs.len()).filter(|&i| decodes(i)).count();
        for (_, s) in plan.seqs.iter().enumerate().filter(|(i, _)| !decodes(*i)) {
            let (q, ctx) = (s.q_len as f64, s.ctx_len as f64);
            let start = ctx - q;
            // Each new token attends to everything before it and to itself.
            flops += q * self.flops_per_token + self.attn_flops_per_ctx * (q * start + q * (q + 1.0) / 2.0);
            kv_read += ctx * self.kv_bytes_per_token;
        }
        let moved = (d.loads.len() + d.saves.len()) as f64 * block_size as f64 * self.kv_bytes_per_token;
        let prompt = plan.seqs.iter().enumerate().filter(|(i, _)| !decodes(*i)).map(|(_, s)| s.q_len as usize).sum::<usize>();
        let modelled = if !self.prompt_step.is_empty() {
            Self::lookup(&self.prompt_step, prompt)
        } else if rows == plan.seqs.len() {
            0.0
        } else {
            (if decoding > 0 { 0.0 } else { self.step_s }) + flops / self.flops_per_s + kv_read / self.hbm_bytes_per_s
        };
        // A step of decode rows alone, none with drafts, runs at a padded size.
        let alone = rows == plan.seqs.len() && decoding == rows;
        let decoding = if alone { insystem_core::padded(&self.decode_sizes, decoding) } else { decoding };
        modelled + Self::lookup(&self.decode_step, decoding) + moved / self.link_bytes_per_s
    }

    /// The time `table` gives `rows` tokens: on the line between the listed
    /// sizes around it; the smallest size's time below it; past the largest, in proportion.
    fn lookup(table: &[(usize, f64)], rows: usize) -> f64 {
        if rows == 0 {
            return 0.0;
        }
        let below = table.iter().filter(|(n, _)| *n <= rows).max_by_key(|(n, _)| *n);
        let above = table.iter().filter(|(n, _)| *n >= rows).min_by_key(|(n, _)| *n);
        match (below, above) {
            (Some(&(a, ta)), Some(&(b, tb))) if b > a => ta + (tb - ta) * (rows - a) as f64 / (b - a) as f64,
            (_, Some(&(_, t))) => t,
            (Some(&(n, t)), None) => t * rows as f64 / n as f64,
            (None, None) => 0.0,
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
    /// Steps submitted and not yet waited for, each with the clock at its end.
    results: VecDeque<(StepResult, f64, f64)>,
    /// The clock at the end of the last step waited for.
    finished_at: f64,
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
        let sampled = vec![Sampled { token: 0, logprob: 0.0, top: vec![] }; plan.num_sampled()];
        self.results.push_back((self.rows.finish(&plan, &sampled)?, self.clock, t));
        Ok(())
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        let (result, at, took) = self.results.pop_front().ok_or_else(|| anyhow::anyhow!("wait with no step submitted"))?;
        self.finished_at = at;
        self.last = took;
        Ok(result)
    }

    fn now(&self) -> Option<f64> {
        Some(self.clock)
    }
    fn decode_sizes(&self) -> Vec<usize> {
        self.cost.decode_sizes.clone()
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
    /// Prompt tokens after the last whole block.
    #[serde(default)]
    tail: usize,
    #[serde(default)]
    api_time: f64,
    /// Sampled greedily with no grammar.
    #[serde(default = "yes")]
    greedy: bool,
    #[serde(default)]
    requests: Vec<TraceReq>,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct Trace {
    block_size: usize,
    /// Seconds from the start of the recording at which a recorded request arrived.
    #[serde(default)]
    start: Option<f64>,
    requests: Vec<TraceReq>,
}

/// One line of a trace file: a session, or with `start` a recorded request.
#[derive(Clone)]
pub struct Session {
    pub(crate) start: Option<f64>,
    pub(crate) reqs: Vec<SimReq>,
}

/// One request of a session, ready to replay.
#[derive(Clone)]
pub(crate) struct SimReq {
    pub(crate) hash_ids: Vec<u64>,
    pub(crate) tail: usize,
    pub(crate) out: u32,
    pub(crate) greedy: bool,
    /// Index of the request it follows and the gap after it, or the offset from session start.
    pub(crate) after: Option<usize>,
    pub(crate) gap: f64,
}

fn load_session(line: &str, max_gap: f64) -> anyhow::Result<(usize, Session)> {
    let tr: Trace = serde_json::from_str(line)?;
    let mut flat: Vec<&TraceReq> = Vec::new();
    for r in &tr.requests {
        let some = |q: &&TraceReq| !q.hash_ids.is_empty() || q.tail > 0;
        if r.requests.is_empty() {
            flat.extend(Some(r).filter(some));
        } else {
            flat.extend(r.requests.iter().filter(some));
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
            SimReq { hash_ids: r.hash_ids.clone(), tail: r.tail, out: r.out.max(1), greedy: r.greedy, after: dep, gap: gap.clamp(0.0, max_gap) }
        })
        .collect();
    Ok((tr.block_size, Session { start: tr.start, reqs }))
}

/// The prompt of request `ri` of session `si`: the tokens of its blocks, equal for equal ids
/// within a session, or across the requests of a recording, then its own tail.
pub(crate) fn prompt_of(sessions: &[Session], si: usize, ri: usize, trace_block: usize) -> Vec<u32> {
    let r = &sessions[si].reqs[ri];
    let mut prompt = Vec::with_capacity(r.hash_ids.len() * trace_block + r.tail);
    let key = if sessions[si].start.is_some() { usize::MAX } else { si };
    for &h in &r.hash_ids {
        block_tokens(key, h, trace_block, &mut prompt);
    }
    block_tokens(si, u64::MAX - ri as u64, r.tail, &mut prompt);
    prompt
}

/// What `sessions` hold, as counts: requests, their arrival rate where recorded, prompt and
/// output lengths, and the share of prompt blocks an earlier request already had.
pub fn traffic(sessions: &[Session], trace_block: usize) -> serde_json::Value {
    let reqs: Vec<&SimReq> = sessions.iter().flat_map(|s| &s.reqs).collect();
    let mut prompts: Vec<f64> = reqs.iter().map(|r| (r.hash_ids.len() * trace_block + r.tail) as f64).collect();
    let mut outs: Vec<f64> = reqs.iter().map(|r| r.out as f64).collect();
    let (mut seen, mut repeated, mut blocks) = (std::collections::HashSet::new(), 0u64, 0u64);
    for (si, s) in sessions.iter().enumerate() {
        let key = if s.start.is_some() { usize::MAX } else { si };
        for r in &s.reqs {
            for &h in &r.hash_ids {
                blocks += 1;
                repeated += !seen.insert((key, h)) as u64;
            }
        }
    }
    let starts: Vec<f64> = sessions.iter().filter_map(|s| s.start).collect();
    let span = starts.iter().cloned().fold(0.0, f64::max);
    let dist = |v: &mut [f64]| json!({"p10": pct(v, 0.1), "p50": pct(v, 0.5), "p90": pct(v, 0.9), "max": pct(v, 1.0)});
    json!({
        "sessions": sessions.len(),
        "requests": reqs.len(),
        "recorded_arrivals": !starts.is_empty(),
        "recorded_seconds": span,
        "recorded_requests_per_second": if span > 0.0 { starts.len() as f64 / span } else { 0.0 },
        "prompt_tokens": dist(&mut prompts),
        "output_tokens": dist(&mut outs),
        "repeated_prompt_block_share": repeated as f64 / blocks.max(1) as f64,
    })
}

/// Recorded requests as sessions, their times counted from the first.
pub fn recorded(reqs: &[crate::record::Recorded]) -> Vec<Session> {
    let t0 = reqs.iter().map(|r| r.t).fold(f64::INFINITY, f64::min);
    reqs.iter().map(|r| Session { start: Some(r.t - t0), reqs: vec![SimReq { hash_ids: r.hash_ids.clone(), tail: r.tail, out: r.out.max(1), greedy: r.greedy, after: None, gap: 0.0 }] }).collect()
}

/// Deterministic tokens for one hash block of one session.
pub(crate) fn block_tokens(session: usize, id: u64, block: usize, out: &mut Vec<u32>) {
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

/// Reads a trace file: its sessions and their block size.
pub fn load(path: &std::path::Path, limit: usize, max_gap: f64) -> anyhow::Result<(Vec<Session>, usize)> {
    let file = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut sessions = Vec::new();
    let mut trace_block = 64;
    for line in file.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let (bs, s) = load_session(&line, max_gap)?;
        trace_block = bs;
        sessions.push(s);
        if limit > 0 && sessions.len() == limit {
            break;
        }
    }
    Ok((sessions, trace_block))
}

/// What a replay measured.
#[derive(Default)]
pub struct SimReport {
    pub requests: usize,
    pub skipped: usize,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub prefill_tokens: u64,
    pub preemptions: u64,
    pub steps: u64,
    /// Simulated time to the last step, and each engine's time spent running steps.
    pub seconds: f64,
    pub busy: Vec<f64>,
    /// Per request: seconds to its first token, seconds per output token after the first, and
    /// seconds to its last.
    pub ttft: Vec<f64>,
    pub gaps: Vec<f64>,
    pub e2e: Vec<f64>,
    /// Output tokens in each simulated second, and each first token's time and wait.
    pub per_second: Vec<u64>,
    pub ttft_at: Vec<(f64, f64)>,
    /// Blocks loaded from the store's memory and from its disk.
    pub store_loads: u64,
    pub disk_loads: u64,
    /// Prompt blocks found in the cache, the store's memory, its disk, and nowhere.
    pub lookups: [u64; 4],
    /// Prompt tokens computed again after their cached copy was evicted.
    pub recomputed_tokens: u64,
    /// Calls the setup's script failed, and the last failure.
    pub script_errors: u64,
    pub last_script_error: Option<String>,
}

impl SimReport {
    pub fn measured(&self) -> crate::target::Measured {
        crate::target::Measured { seconds: self.seconds, busy_seconds: self.busy.iter().sum(), output_tokens: self.output_tokens, requests: self.requests as u64, ttft: self.ttft.clone(), gaps: self.gaps.clone() }
    }
}

pub fn run(a: ReplayArgs) -> anyhow::Result<()> {
    let (sessions, trace_block) = load(&a.traces, a.sessions, a.max_gap)?;
    let setup: Setup = match &a.setup {
        Some(f) => serde_json::from_str(&std::fs::read_to_string(f)?)?,
        None => Setup::default(),
    };
    let r = simulate(&sessions, trace_block, &a, &setup)?;
    let score = match &a.target {
        Some(f) => Some(crate::target::Target::load(f)?.score(&r.measured())),
        None => None,
    };
    let busy_total: f64 = r.busy.iter().sum();
    let busy_max = r.busy.iter().cloned().fold(0.0, f64::max);
    let tokens = (r.prompt_tokens + r.output_tokens) as f64;
    let (mut itl, mut ttft, mut e2e) = (r.gaps.clone(), r.ttft.clone(), r.e2e.clone());
    println!(
        "{}",
        json!({
            "sessions": sessions.len(),
            "requests": r.requests,
            "skipped_too_long": r.skipped,
            "engines": r.busy.len(),
            "router": format!("{:?}", a.router),
            "store_scope": format!("{:?}", a.store_scope),
            "fail_at": a.fail_at,
            "concurrency": a.concurrency,
            "prefix_caching": !a.no_prefix_caching,
            "kv_tokens": a.kv_tokens,
            "store_tokens": a.store_tokens,
            "disk_tokens": a.disk_tokens,
            "max_gap_s": a.max_gap,
            "decode_reserve_tokens": a.decode_reserve_tokens,
            "setup": setup,
            "script_errors": r.script_errors,
            "score": score,
            "prompt_tokens": r.prompt_tokens,
            "cached_prompt_tokens": r.cached_tokens,
            "hit_rate": r.cached_tokens as f64 / r.prompt_tokens.max(1) as f64,
            "store_loaded_blocks": r.store_loads,
            "disk_loaded_blocks": r.disk_loads,
            "lookup_blocks": {"device": r.lookups[0], "store": r.lookups[1], "disk": r.lookups[2], "miss": r.lookups[3]},
            "recomputed_tokens": r.recomputed_tokens,
            "prefill_tokens_computed": r.prefill_tokens,
            "output_tokens": r.output_tokens,
            "preemptions": r.preemptions,
            "sim_seconds": r.seconds,
            "busy_seconds": busy_total,
            // Tokens per second of GPU time spent, and the busiest engine's share against an even
            // split (1.0 is perfectly balanced).
            "busy_tok_s": tokens / busy_total.max(1e-9),
            "imbalance": busy_max * r.busy.len() as f64 / busy_total.max(1e-9),
            // AgentX's interactivity: output tokens per second a user sees, 1 / inter-token latency.
            "interactivity_p50_tok_s": 1.0 / pct(&mut itl, 0.5).max(1e-9),
            "ttft_p50_s": pct(&mut ttft, 0.5),
            "ttft_p90_s": pct(&mut ttft, 0.9),
            "token_gap_p90_s": pct(&mut itl, 0.9),
            "e2e_p50_s": pct(&mut e2e, 0.5),
            "output_tokens_per_second": r.per_second,
            "ttft_at": if a.concurrency_at.is_empty() { vec![] } else { r.ttft_at },
            "steps": r.steps,
        })
    );
    Ok(())
}

/// Drafts drawn from the measured `shapes`: token 0 where the draft is right, as the simulated
/// model samples, and 1 from its first wrong token.
fn drafter(shapes: &[u64]) -> Box<dyn FnMut(usize) -> Vec<u32> + Send> {
    let side = insystem_core::profile::MAX_DRAFTS + 1;
    let shapes = shapes.to_vec();
    let total: u64 = shapes.iter().sum();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    Box::new(move |k| {
        if total == 0 {
            return Vec::new();
        }
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut at = (state >> 33) % total;
        let cell = shapes.iter().position(|&n| if at < n { true } else { at -= n; false }).unwrap_or(0);
        let (len, right) = (cell / side, cell % side);
        (0..len.min(k)).map(|i| (i >= right) as u32).collect()
    })
}

/// Replays `sessions` through the scheduler running `setup`, with `a`'s engines and step times.
pub fn simulate(sessions: &[Session], trace_block: usize, a: &ReplayArgs, setup: &Setup) -> anyhow::Result<SimReport> {
    let block_size = 16;
    let spec = CacheSpec {
        block_size,
        groups: vec![GroupSpec { kind: KvKind::Full, num_blocks: a.kv_tokens / block_size }],
        store_blocks: a.store_tokens / block_size,
        disk_blocks: a.disk_tokens / block_size,
        fingerprint: "replay".into(),
    };
    let cfg = EngineConfig {
        max_num_seqs: a.max_num_seqs,
        max_num_batched_tokens: a.max_num_batched_tokens,
        max_model_len: a.max_model_len,
        enable_prefix_caching: !a.no_prefix_caching,
        eos_token_ids: vec![],
        num_speculative_tokens: 0,
        pipeline_depth: a.pipeline_depth.max(1),
        publish_kv_events: false,
        decode_reserve_tokens: a.decode_reserve_tokens,
        save_finished: false,
    };
    let shared = StoreIndex::handle(spec.store_blocks, spec.disk_blocks);
    let mut engines = Vec::with_capacity(a.engines);
    for _ in 0..a.engines.max(1) {
        let mut rows = Rows::new(block_size, 1);
        rows.drafter = Some(drafter(&a.cost.draft_shapes));
        let exec = SimExecutor { rows, spec: spec.clone(), cost: a.cost.clone(), clock: 0.0, busy: 0.0, last: 0.0, results: VecDeque::new(), finished_at: 0.0 };
        let store = match a.store_scope {
            StoreScope::Engine => StoreIndex::handle(spec.store_blocks, spec.disk_blocks),
            StoreScope::Shared => shared.clone(),
        };
        let mut engine = Engine::with_store(cfg.clone(), exec, store)?;
        engine.sched.set_policy(Policy::new(setup.clone()).map_err(anyhow::Error::msg)?);
        if a.cost.draft_shapes.iter().all(|&n| n == 0) {
            engine.sched.policy_mut().max_drafts = 0;
        }
        engines.push(engine);
    }
    let root = engines[0].sched.cfg.kv_root;

    // Pending issues: (time, session, request). Per session: remaining requests and, per
    // request, the ones that follow it.
    let mut heap: BinaryHeap<Reverse<(u64, usize, usize)>> = BinaryHeap::new();
    let ns = |t: f64| (t * 1e9) as u64;
    let mut followers: Vec<Vec<Vec<usize>>> = Vec::new();
    let mut remaining: Vec<usize> = Vec::new();
    for s in sessions {
        let mut f = vec![Vec::new(); s.reqs.len()];
        for (i, r) in s.reqs.iter().enumerate() {
            if let Some(d) = r.after {
                f[d].push(i);
            }
        }
        followers.push(f);
        remaining.push(s.reqs.len());
    }
    let start_session = |si: usize, now: f64, heap: &mut BinaryHeap<Reverse<(u64, usize, usize)>>| {
        for (i, r) in sessions[si].reqs.iter().enumerate() {
            if r.after.is_none() {
                heap.push(Reverse((ns(now + r.gap), si, i)));
            }
        }
    };
    // Recorded requests are issued at their times; the other sessions run `concurrency` at once.
    let closed: Vec<usize> = (0..sessions.len()).filter(|&i| sessions[i].start.is_none()).collect();
    for (si, s) in sessions.iter().enumerate() {
        if let Some(t) = s.start {
            start_session(si, t, &mut heap);
        }
    }
    let mut next_session = 0;
    while next_session < closed.len().min(a.concurrency) {
        start_session(closed[next_session], 0.0, &mut heap);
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
    let total: usize = sessions.iter().map(|s| s.reqs.len()).sum();
    // Every step computes a token, so a replay that outlasts its tokens several times over is stuck.
    let step_limit = 10_000 + 8 * sessions.iter().flat_map(|s| &s.reqs).map(|r| (r.hash_ids.len() * trace_block + r.tail + r.out as usize) as u64).sum::<u64>();
    let mut steps = 0u64;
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
                for _ in 0..grow.min(closed.len() - next_session) {
                    start_session(closed[next_session], t, &mut heap);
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
            let r = &sessions[si].reqs[ri];
            let prompt = prompt_of(sessions, si, ri, trace_block);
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
            let req = Request { id, prompt, cache_salt: None, constraint: None, params: SamplingParams { max_tokens: r.out, ignore_eos: true, temperature: if r.greedy { 0.0 } else { 1.0 }, ..Default::default() } };
            match eng.add_request(req) {
                Ok(()) => {
                    prompt_tokens += n as u64;
                    inflight.insert(id, (si, ri, t, None, e));
                }
                Err(_) => {
                    // Too long for this configuration: counted, and its followers go on.
                    skipped += 1;
                    finish(si, ri, t, sessions, &closed, &followers, &mut remaining, &mut heap, &mut next_session, &mut surplus, &start_session);
                }
            }
            continue;
        }
        let Some(e) = next_engine else { break };
        let eng = &mut engines[e];
        let before = eng.stats.steps;
        let outs = eng.step()?;
        steps += 1;
        anyhow::ensure!(steps <= step_limit, "the replay did not finish in {step_limit} steps");
        if eng.stats.steps == before {
            stalled += 1;
            anyhow::ensure!(stalled < 1000, "engine {e} stalled: {} running, {} waiting, free blocks {:?}, clock {:.1}s", eng.sched.num_running(), eng.sched.num_waiting(), eng.sched.kv.num_free(), eng.exec.clock);
        } else {
            stalled = 0;
        }
        // Tokens come out when their own step ends, which is before the clock when a later step
        // is already submitted.
        let now = eng.exec.finished_at;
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
                let out = sessions[si].reqs[ri].out as f64;
                if let Some(f) = first.filter(|_| out > 1.0) {
                    itl.push((now - f) / (out - 1.0));
                }
                done += 1;
                finish(si, ri, now, sessions, &closed, &followers, &mut remaining, &mut heap, &mut next_session, &mut surplus, &start_session);
            }
        }
    }
    Ok(SimReport {
        requests: done,
        skipped,
        prompt_tokens,
        cached_tokens,
        output_tokens,
        prefill_tokens: engines.iter().map(|e| e.stats.prefill_tokens).sum(),
        preemptions: engines.iter().map(|e| e.sched.num_preemptions).sum(),
        steps: engines.iter().map(|e| e.stats.steps).sum(),
        seconds: engines.iter().map(|e| e.exec.clock).fold(0.0, f64::max),
        busy: engines.iter().map(|e| e.exec.busy).collect(),
        ttft,
        gaps: itl,
        e2e,
        per_second,
        ttft_at,
        store_loads: engines.iter().map(|e| e.sched.store_loads).sum(),
        disk_loads: engines.iter().map(|e| e.sched.disk_loads).sum(),
        lookups: {
            let n = |f: fn(&insystem_core::kvstats::KvStats) -> u64| engines.iter().map(|e| f(&e.sched.kv_stats)).sum::<u64>();
            [n(|k| k.lookup_device), n(|k| k.lookup_store), n(|k| k.lookup_disk), n(|k| k.lookup_miss)]
        },
        recomputed_tokens: engines.iter().map(|e| e.sched.kv_stats.recomputed_tokens).sum(),
        script_errors: engines.iter().map(|e| e.sched.policy().errors).sum(),
        last_script_error: engines.iter().find_map(|e| e.sched.policy().last_error.clone()),
    })
}

/// Marks a request done: issues its followers, and when its session has nothing left, starts
/// the next session, unless `surplus` sessions are still to end without a successor.
#[allow(clippy::too_many_arguments)]
fn finish(
    si: usize,
    ri: usize,
    now: f64,
    sessions: &[Session],
    closed: &[usize],
    followers: &[Vec<Vec<usize>>],
    remaining: &mut [usize],
    heap: &mut BinaryHeap<Reverse<(u64, usize, usize)>>,
    next_session: &mut usize,
    surplus: &mut usize,
    start_session: &dyn Fn(usize, f64, &mut BinaryHeap<Reverse<(u64, usize, usize)>>),
) {
    for &f in &followers[si][ri] {
        heap.push(Reverse((((now + sessions[si].reqs[f].gap) * 1e9) as u64, si, f)));
    }
    remaining[si] -= 1;
    if remaining[si] > 0 || sessions[si].start.is_some() {
        return;
    }
    if *surplus > 0 {
        *surplus -= 1;
    } else if *next_session < closed.len() {
        start_session(closed[*next_session], now, heap);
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
    fn a_step_of_decode_rows_alone_costs_what_its_padded_size_does() {
        let seq = |n: u32| insystem_core::SeqStep { id: 0, num_tokens: n, max_drafts: 0, new_blocks: Default::default(), mask: None };
        let row = |q: u32| insystem_core::plan::SeqSlice { seq_id: 0, q_start: 0, q_len: q, ctx_len: 64, bt_start: 0, bt_len: 0, sample: None, n_sample: 1, mask: None };
        let mut cost = Cli::parse_from(["x", "--decode-step", "16:0.005,32:0.007", "--prompt-step", "100:0.010", "--decode-sizes", "16,32"]).cost;
        let decode = StepDelta { seqs: vec![seq(1); 17], ..Default::default() };
        let plan = insystem_core::BatchPlan { seqs: vec![row(1); 17], ..Default::default() };
        assert!((cost.step_time(&decode, &plan, 16) - 0.007).abs() < 1e-12);
        cost.decode_sizes = vec![16, 24, 32];
        assert!((cost.step_time(&decode, &plan, 16) - 0.006).abs() < 1e-12);
        // Beside prompt tokens the rows are not padded.
        let mixed = StepDelta { seqs: [vec![seq(1); 17], vec![seq(100)]].concat(), ..Default::default() };
        let plan = insystem_core::BatchPlan { seqs: [vec![row(1); 17], vec![row(100)]].concat(), ..Default::default() };
        assert!((cost.step_time(&mixed, &plan, 16) - (0.010 + 0.005 + 0.002 / 16.0)).abs() < 1e-12);
    }

    #[test]
    fn a_decode_step_costs_the_time_between_the_measured_sizes_around_it() {
        let cost = Cli::parse_from(["x", "--decode-step", "16:0.005,64:0.02"]).cost;
        assert_eq!(CostModel::lookup(&cost.decode_step, 0), 0.0);
        assert_eq!(CostModel::lookup(&cost.decode_step, 9), 0.005);
        assert!((CostModel::lookup(&cost.decode_step, 40) - 0.0125).abs() < 1e-12);
        assert_eq!(CostModel::lookup(&cost.decode_step, 128), 0.04);
    }

    #[test]
    fn prompt_tokens_split_over_two_steps_cost_more_than_in_one() {
        let cost = Cli::parse_from(["x", "--prompt-step", "22:0.007,1000:0.1"]).cost;
        let one = |n| CostModel::lookup(&cost.prompt_step, n);
        assert_eq!(one(11), 0.007);
        assert!(one(64) + one(64) > one(128) + 0.004);
    }

    #[test]
    fn rows_take_drafts_as_often_as_was_measured() {
        let line = r#"{"block_size": 16, "requests": [{"t": 0, "out": 64, "hash_ids": [1, 2], "api_time": 1}]}"#;
        let sessions: Vec<Session> = (0..8).map(|_| load_session(line, 600.0).unwrap().1).collect();
        let mut a = ReplayArgs::defaults();
        a.concurrency = 4;
        a.cost.decode_step = vec![(4, 0.004), (64, 0.004)];
        let setup = Setup { values: insystem_core::Values { drafts: 4, ..Default::default() }, ..Default::default() };
        let none = simulate(&sessions, 16, &a, &setup).unwrap();
        // Every draft is 8 tokens long and wholly right: each step gives a row its token and 4 drafts.
        let side = insystem_core::profile::MAX_DRAFTS + 1;
        a.cost.draft_shapes = vec![0; side * side];
        a.cost.draft_shapes[side * side - 1] = 1;
        let all = simulate(&sessions, 16, &a, &setup).unwrap();
        assert_eq!((none.output_tokens, all.output_tokens), (512, 512));
        assert!(all.steps * 3 < none.steps, "{} steps with drafts, {} without", all.steps, none.steps);
        // No draft is ever right: the steps are as many, and each costs its draft tokens.
        a.cost.draft_shapes = vec![0; side * side];
        a.cost.draft_shapes[side * (side - 1)] = 1;
        let wrong = simulate(&sessions, 16, &a, &setup).unwrap();
        assert_eq!(wrong.steps, none.steps);
    }


    /// An engine resized while it runs keeps to the new sizes from its next step.
    #[test]
    fn a_running_engine_takes_smaller_step_sizes() {
        let cost = Cli::parse_from(["x"]).cost;
        let spec = CacheSpec { block_size: 4, groups: vec![GroupSpec { kind: KvKind::Full, num_blocks: 64 }], store_blocks: 0, disk_blocks: 0, fingerprint: "t".into() };
        let exec = SimExecutor { rows: Rows::new(4, 1), spec: spec.clone(), cost, clock: 0.0, busy: 0.0, last: 0.0, results: VecDeque::new(), finished_at: 0.0 };
        let cfg = EngineConfig { max_num_seqs: 4, max_num_batched_tokens: 64, max_model_len: 128, enable_prefix_caching: true, eos_token_ids: vec![], num_speculative_tokens: 0, pipeline_depth: 1, publish_kv_events: false, decode_reserve_tokens: 0, save_finished: false };
        let mut e = Engine::new(cfg, exec).unwrap();
        let add = |e: &mut Engine<SimExecutor>, id: u64| e.add_request(Request { id, prompt: (1..=9).map(|t| t + id as u32 * 100).collect(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 40, ignore_eos: true, ..Default::default() } }).unwrap();
        (1..=4).for_each(|id| add(&mut e, id));
        e.step().unwrap();
        assert_eq!(e.sched.num_running(), 4);
        e.resize(&insystem_core::Layout { max_num_seqs: Some(2), max_num_batched_tokens: Some(16), ..Default::default() });
        (5..=8).for_each(|id| add(&mut e, id));
        while e.sched.num_running() > 2 {
            e.step().unwrap();
        }
        // The four that waited run two at a time, each step within 16 tokens.
        let before = e.stats.step_tokens_mixed.sum + e.stats.step_tokens_decode.sum;
        let steps = e.stats.step_tokens_mixed.counts.iter().chain(&e.stats.step_tokens_decode.counts).sum::<u64>();
        while e.has_work() {
            e.step().unwrap();
            assert!(e.sched.num_running() <= 2);
        }
        let after = e.stats.step_tokens_mixed.sum + e.stats.step_tokens_decode.sum;
        let more = e.stats.step_tokens_mixed.counts.iter().chain(&e.stats.step_tokens_decode.counts).sum::<u64>() - steps;
        assert!(more > 0 && (after - before) / more as f64 <= 16.0);
    }

    /// With one sequence at a time each request waits for the one before; every wait and
    /// step is recorded, and a prompt sent again computes one token in a mixed step.
    #[test]
    fn engine_records_queue_wait_and_step_tokens() {
        let cost = Cli::parse_from(["x"]).cost;
        let spec = CacheSpec { block_size: 4, groups: vec![GroupSpec { kind: KvKind::Full, num_blocks: 64 }], store_blocks: 0, disk_blocks: 0, fingerprint: "t".into() };
        let exec = SimExecutor { rows: Rows::new(4, 1), spec: spec.clone(), cost, clock: 0.0, busy: 0.0, last: 0.0, results: VecDeque::new(), finished_at: 0.0 };
        let cfg = EngineConfig { max_num_seqs: 1, max_num_batched_tokens: 64, max_model_len: 128, enable_prefix_caching: true, eos_token_ids: vec![], num_speculative_tokens: 0, pipeline_depth: 1, publish_kv_events: false, decode_reserve_tokens: 0, save_finished: false };
        let mut e = Engine::new(cfg, exec).unwrap();
        for id in 1..=3u64 {
            e.add_request(Request { id, prompt: (1..=17).map(|t| t + id.min(2) as u32 * 100).collect(), cache_salt: None, constraint: None, params: SamplingParams { max_tokens: 3, ignore_eos: true, ..Default::default() } }).unwrap();
        }
        while e.has_work() {
            e.step().unwrap();
        }
        let s = &e.stats;
        assert_eq!(s.queue_wait.counts.iter().sum::<u64>(), 3);
        // Per request a prefill (17, 17, then 1 token past request 2's cached 16), then two decodes.
        assert_eq!((s.step_tokens_mixed.counts.iter().sum::<u64>(), s.step_tokens_mixed.sum), (3, 35.0));
        assert_eq!((s.step_tokens_decode.counts.iter().sum::<u64>(), s.step_tokens_decode.sum), (6, 6.0));
        assert!(e.sched.stalls.seqs > 0);
    }
}
