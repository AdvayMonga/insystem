//! Replays agentic traces (the WekaTrace format of the AgentX corpora) through the real
//! scheduler and KV cache, with a simulated executor that charges each step a modelled GPU time
//! instead of running a model. It answers how many prompt tokens a cache and store
//! configuration serves from memory, how many it recomputes, and what that does to time to
//! first token and throughput.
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

use clap::Args;
use insystem_core::{CacheSpec, Engine, EngineConfig, Executor, GroupSpec, KvKind, Request, Rows, Sampled, SamplingParams, StepDelta, StepResult};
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
    #[command(flatten)]
    pub cost: CostModel,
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
}

impl CostModel {
    fn step_time(&self, d: &StepDelta, plan: &insystem_core::BatchPlan, block_size: usize) -> f64 {
        let mut flops = 0.0;
        let mut kv_read = 0.0;
        for s in &plan.seqs {
            let (q, ctx) = (s.q_len as f64, s.ctx_len as f64);
            let start = ctx - q;
            // Each new token attends to everything before it and to itself.
            flops += q * self.flops_per_token + self.attn_flops_per_ctx * (q * start + q * (q + 1.0) / 2.0);
            kv_read += ctx * self.kv_bytes_per_token;
        }
        let moved = (d.loads.len() + d.saves.len()) as f64 * block_size as f64 * self.kv_bytes_per_token;
        self.step_s + flops / self.flops_per_s + kv_read / self.hbm_bytes_per_s + moved / self.link_bytes_per_s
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
        let sampled = vec![Sampled { token: 0, logprob: 0.0 }; plan.num_sampled()];
        self.results.push_back(self.rows.finish(&plan, &sampled)?);
        Ok(())
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        self.results.pop_front().ok_or_else(|| anyhow::anyhow!("wait with no step submitted"))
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
    let exec = SimExecutor { rows: Rows::new(block_size, 1), spec, cost: a.cost.clone(), clock: 0.0, busy: 0.0, results: VecDeque::new() };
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
    };
    let mut eng = Engine::new(cfg, exec)?;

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

    let mut inflight: HashMap<u64, (usize, usize, f64, bool)> = HashMap::new();
    let mut next_id = 0u64;
    let (mut prompt_tokens, mut cached_tokens, mut output_tokens, mut skipped) = (0u64, 0u64, 0u64, 0usize);
    let mut ttft = Vec::new();
    let mut e2e = Vec::new();
    let mut done = 0usize;
    let mut stalled = 0usize;
    let total: usize = sessions.iter().map(Vec::len).sum();
    while done + skipped < total {
        // Issue everything due by now; when idle, jump to the next issue time.
        if !eng.has_work() {
            match heap.peek() {
                Some(Reverse((t, _, _))) => eng.exec.clock = eng.exec.clock.max(*t as f64 / 1e9),
                None => break,
            }
        }
        while let Some(&Reverse((t, si, ri))) = heap.peek() {
            if t as f64 / 1e9 > eng.exec.clock {
                break;
            }
            heap.pop();
            let r = &sessions[si][ri];
            let mut prompt = Vec::with_capacity(r.hash_ids.len() * trace_block);
            for &h in &r.hash_ids {
                block_tokens(si, h, trace_block, &mut prompt);
            }
            let id = next_id;
            next_id += 1;
            let n = prompt.len();
            let req = Request { id, prompt, cache_salt: None, params: SamplingParams { max_tokens: r.out, ignore_eos: true, ..Default::default() } };
            match eng.add_request(req) {
                Ok(()) => {
                    prompt_tokens += n as u64;
                    inflight.insert(id, (si, ri, eng.exec.clock, false));
                }
                Err(_) => {
                    // Too long for this configuration: counted, and its followers go on.
                    skipped += 1;
                    finish(si, ri, eng.exec.clock, &sessions, &followers, &mut remaining, &mut heap, &mut next_session, &start_session);
                }
            }
        }
        if !eng.has_work() {
            continue;
        }
        let before = eng.stats.steps;
        let outs = eng.step()?;
        if eng.stats.steps == before {
            stalled += 1;
            anyhow::ensure!(stalled < 1000, "engine stalled: {} running, {} waiting, free blocks {:?}, clock {:.1}s", eng.sched.num_running(), eng.sched.num_waiting(), eng.sched.kv.num_free(), eng.exec.clock);
        } else {
            stalled = 0;
        }
        for o in outs {
            let now = eng.exec.clock;
            let Some(entry) = inflight.get_mut(&o.id) else { continue };
            if !entry.3 && !o.new_tokens.is_empty() {
                entry.3 = true;
                ttft.push(now - entry.2);
                cached_tokens += o.num_cached_tokens as u64;
            }
            output_tokens += o.new_tokens.len() as u64;
            if o.finished.is_some() {
                let (si, ri, t_issue, _) = inflight.remove(&o.id).unwrap();
                e2e.push(now - t_issue);
                done += 1;
                finish(si, ri, now, &sessions, &followers, &mut remaining, &mut heap, &mut next_session, &start_session);
            }
        }
    }
    let st = &eng.stats;
    let elapsed = eng.exec.clock;
    println!(
        "{}",
        json!({
            "sessions": sessions.len(),
            "requests": done,
            "skipped_too_long": skipped,
            "concurrency": a.concurrency,
            "kv_tokens": a.kv_tokens,
            "store_tokens": a.store_tokens,
            "max_gap_s": a.max_gap,
            "decode_reserve_tokens": a.decode_reserve_tokens,
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "hit_rate": cached_tokens as f64 / prompt_tokens.max(1) as f64,
            "prefill_tokens_computed": st.prefill_tokens,
            "store_entries": eng.sched.store.len(),
            "output_tokens": output_tokens,
            "preemptions": eng.sched.num_preemptions,
            "sim_seconds": elapsed,
            "busy_seconds": eng.exec.busy,
            // Tokens per second of GPU time spent: the throughput this load would get if it kept
            // the GPU busy.
            "busy_tok_s": (prompt_tokens + output_tokens) as f64 / eng.exec.busy.max(1e-9),
            "ttft_p50_s": pct(&mut ttft, 0.5),
            "ttft_p90_s": pct(&mut ttft, 0.9),
            "e2e_p50_s": pct(&mut e2e, 0.5),
            "steps": st.steps,
        })
    );
    Ok(())
}

/// Marks a request done: issues its followers, and when its session has nothing left, starts
/// the next session.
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
    start_session: &dyn Fn(usize, f64, &mut BinaryHeap<Reverse<(u64, usize, usize)>>),
) {
    for &f in &followers[si][ri] {
        heap.push(Reverse((((now + sessions[si][f].gap) * 1e9) as u64, si, f)));
    }
    remaining[si] -= 1;
    if remaining[si] == 0 && *next_session < sessions.len() {
        start_session(*next_session, now, heap);
        *next_session += 1;
    }
}
