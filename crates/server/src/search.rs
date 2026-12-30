//! `insystem search`: finds a setup for a stretch of traffic.
//!
//! Agents propose setups, values and scheduling scripts, from the facts of the engine, the
//! traffic and the target, and from what every setup tried so far scored. Each proposal is
//! compiled and replayed in the simulator. The best of them are then served on a real engine
//! (`--gate`), after a tenth of the traffic to warm it and beside the setup that engine runs now.
//! Each setup served there is also replayed in the simulator on the traffic the engine recorded
//! under it (`replayed`), which is kept in the library.
//! The winner there is saved to the library with the traffic as the engine recorded it: a
//! proposal that beat the engine's own setup by `--gate-margin`, else the engine's own. Without `--gate` the
//! search prints what the simulator found and saves nothing.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anthropic::types::beta::messages::{BetaFallbacksParam, BetaMessageParam, BetaStopReason, BetaThinkingConfigAdaptive, MessageCreateParams};
use clap::Args;
use insystem_core::{Layout, Policy, Setup, BLOCK_FACTS, PART_FACTS, REQUEST_FACTS, ROW_FACTS, STEP_FACTS};
use serde_json::{json, Value};

use crate::gate::{Gate, Started};
use crate::library::{sim_args, sim_score, Entry, Library, Meta};
use crate::replay::{self, Session};
use crate::target::{Score, Target};

#[derive(Args, Debug)]
pub struct SearchArgs {
    /// The traffic: a recording, or sessions run `--concurrency` at once.
    #[arg(long, env = "INSYSTEM_RECORDING")]
    pub traces: PathBuf,
    /// Lines of the trace used; 0 means all.
    #[arg(long, default_value_t = 0)]
    pub sessions: usize,
    #[arg(long, default_value_t = 64)]
    pub concurrency: usize,
    /// The engine sizes and step times the traffic was recorded on (JSON); defaults to the file
    /// beside the trace, else to what a first run at the gate measures.
    #[arg(long)]
    pub meta: Option<PathBuf>,
    #[arg(long)]
    pub target: PathBuf,
    #[arg(long, env = "INSYSTEM_LIBRARY")]
    pub library: PathBuf,
    /// Rounds of proposals, and agents proposing in each.
    #[arg(long, default_value_t = 3)]
    pub rounds: usize,
    #[arg(long, default_value_t = 4)]
    pub agents: usize,
    #[arg(long, default_value = "claude-opus-5-5")]
    pub model: String,
    /// A running engine (started with `--record`) to measure the best setups on.
    #[arg(long)]
    pub gate: Option<String>,
    #[arg(long, env = "INSYSTEM_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    /// Setups measured at the gate, besides the one it runs.
    #[arg(long, default_value_t = 2)]
    pub gate_top: usize,
    /// Setup files tried beside the agents' proposals.
    #[arg(long)]
    pub seed: Vec<PathBuf>,
    /// Name the winning setup is saved under; defaults to the name its agent gave it.
    #[arg(long)]
    pub name: Option<String>,
    /// Share by which a setup must beat the gate's own at the gate to take its place.
    #[arg(long, default_value_t = 0.03)]
    pub gate_margin: f64,
    /// Shell command that starts the engine at `--gate`. With it the search starts that engine,
    /// starts it again for each layout it measures (`INSYSTEM_SETUP` names the setup to start
    /// with, which `serve` takes as `--setup`), and stops it when done. Without it setups keep
    /// the layout of the engine found running.
    #[arg(long, requires = "gate")]
    pub gate_command: Option<String>,
    /// Seconds the engine may take to answer after `--gate-command` starts it.
    #[arg(long, default_value_t = 900)]
    pub gate_start_s: u64,
}

/// The engine at the gate, and the process it runs in when the search started it.
struct Bench {
    gate: Gate,
    command: Option<String>,
    wait: Duration,
    process: Option<Started>,
    /// The layout the engine this search started was started with.
    started: Option<Layout>,
    /// The sizes the engine answering now started with.
    layout: Layout,
    setup_file: PathBuf,
}

impl Bench {
    async fn open(gate: Gate, command: Option<String>, wait: Duration) -> anyhow::Result<Self> {
        let setup_file = std::env::temp_dir().join(format!("insystem-gate-setup-{}.json", std::process::id()));
        let mut bench = Self { gate, command, wait, process: None, started: None, layout: Layout::default(), setup_file };
        if let Some(cmd) = bench.command.clone() {
            anyhow::ensure!(bench.gate.current().await.is_err(), "--gate-command: an engine already answers at the gate");
            bench.process = Some(Started::start(&cmd, None, &bench.gate, bench.wait).await?);
            bench.started = Some(Layout::default());
        }
        bench.layout = bench.gate.layout().await?;
        Ok(bench)
    }

    /// Whether the engine answering now can take `setup`, or can be started again to.
    fn can_run(&self, setup: &Setup) -> bool {
        self.command.is_some() || setup.layout.fits(&self.layout)
    }

    /// Whether measuring `setup` starts the engine again: its layout is not the one the engine
    /// was started with, nor one an engine started with its own sizes takes while it runs.
    fn moves(&self, setup: &Setup) -> bool {
        let live = self.started == Some(Layout::default()) && setup.layout.fits(&self.layout);
        self.command.is_some() && self.started.as_ref() != Some(&setup.layout) && !live
    }

    /// Makes the engine one that takes `setup`, starting it again with the setup's layout when
    /// it was started with another. Returns whether it was started.
    async fn ready(&mut self, setup: &Setup) -> anyhow::Result<bool> {
        if !self.moves(setup) && (self.process.is_some() || self.command.is_none()) {
            anyhow::ensure!(setup.layout.fits(&self.layout), "the engine at the gate has another layout and no --gate-command starts it again");
            return Ok(false);
        }
        let cmd = self.command.clone().expect("an engine is started again only by its command");
        self.process = None;
        self.started = None;
        // The engine that was stopped must be gone before the next one is asked whether it is up.
        let until = tokio::time::Instant::now() + Duration::from_secs(120);
        while self.gate.current().await.is_ok() {
            anyhow::ensure!(tokio::time::Instant::now() < until, "the engine at the gate still answers after it was stopped");
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        std::fs::write(&self.setup_file, serde_json::to_string(setup)?)?;
        self.process = Some(Started::start(&cmd, Some(&self.setup_file), &self.gate, self.wait).await?);
        self.started = Some(setup.layout.clone());
        self.layout = self.gate.layout().await?;
        Ok(true)
    }
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.setup_file);
    }
}

/// A setup tried, and what came of it.
struct Attempt {
    setup: Setup,
    by: String,
    sim: Option<Score>,
    detail: Value,
}

/// What an agent is told of setups: their form, the decision points and every fact a script is
/// given; `layouts` says whether a setup may name a layout other than the engine's.
pub fn interface(layouts: bool) -> String {
    let layout = if layouts {
        "A layout whose max_num_seqs, max_num_batched_tokens and pipeline_depth are at most the engine's own and whose kv_tokens, store_tokens and decode_sizes are null is loaded into the running engine. For any other layout the engine is started again to measure it, and the setup goes live by starting an engine in the running one's place. An engine that cannot start with a layout (its memory does not hold it) fails that setup. The measured step times below are those of the engine's own layout; the simulator applies them to any layout as they are."
    } else {
        "The engine in this search cannot be started again: a setup is refused unless its max_num_seqs, max_num_batched_tokens and pipeline_depth are null or at most the engine's own, and its kv_tokens, store_tokens and decode_sizes are null."
    };
    let list = |facts: &[(&str, &str)]| facts.iter().map(|(name, text)| format!("- {name}: {}\n", text.trim())).collect::<String>();
    format!(
        r#"An inference engine asks its setup what to do at four decision points, or for the whole of each step.

A setup is JSON: {{"name": string, "values": {{"admit_every": whole number >= 1, "prompt_tokens": whole number or null, "drafts": whole number, "step_tokens": whole number or null, "reserve_tokens": whole number or null}}, "script": string or null, "layout": {{"max_num_seqs": whole number or null, "max_num_batched_tokens": whole number or null, "pipeline_depth": whole number or null, "kv_tokens": whole number or null, "store_tokens": whole number or null}}}}.
- values.admit_every: while sequences run, waiting requests are admitted on every this-many-th step.
- values.prompt_tokens: most prompt tokens one step computes; null for all the step holds.
- values.drafts: most draft tokens per greedy decode row (n-gram drafts checked by the model in the same step).
- values.step_tokens: most tokens one step holds, decode rows, their drafts and prompt tokens together; null for max_step_tokens.
- values.reserve_tokens: output tokens each admitted request is promised KV cache room for; a waiting request is admitted beside running ones only while its whole uncached prompt and this reserve fit next to what they were promised. null for the engine's own.
- layout: sizes of the engine; null keeps the engine's own, listed under Engine sizes. {layout}
  - layout.max_num_seqs: most sequences the engine runs. layout.max_num_batched_tokens: most tokens it takes in one step. layout.pipeline_depth: steps it keeps in flight (it plans a step while earlier ones run).
  - layout.kv_tokens: tokens the KV cache holds. layout.store_tokens: tokens the block store holds; 0 is no store. The store takes cached blocks whose room is taken and gives them back to a later request with the same prefix, at the cost of copying them. A token takes kv_bytes_per_token bytes in either, and both come out of the same memory: together they may hold at most the engine's own kv_tokens and store_tokens together. max_num_seqs is at most {seqs}, max_num_batched_tokens 16 to {step}, pipeline_depth 1 to {depth}; a layout outside these is refused.
  - layout.decode_sizes: the batch sizes a step of decode rows alone runs at, ascending, at most {sizes} of them; such a step runs at the first size that holds its rows and takes the time of that size, and past the largest at its own size. The engine's own are listed under Engine sizes as decode_sizes; empty means it pads none. It is taken only at start.
- script: Rhai source defining any of these functions. A function it leaves out is answered as described.
  - `fn step(f)`, called once per step: returns a map with any of `admit` (most waiting requests admitted this step), `prompt_tokens` (most prompt tokens the step computes; decode rows do not count against it), `drafts`, `step_tokens`, `reserve_tokens`. A key it leaves out is answered by the values.
  - `fn rank(f, r)`, called when request `r` arrives, and for every waiting request when a setup is loaded: returns a whole number. Waiting requests are admitted lowest first, in arrival order among equals. Left out: arrival order.
  - `fn victim(f, r)`, called for each running request `r` that has no work in the step being planned, when the KV cache has no room for a running request to grow: returns a whole number. The highest is sent back to wait (the later admitted among equals); it loses its place in the cache except for full blocks, which stay cached while free, and is recomputed when admitted again. Left out: the last admitted.
  - `fn keep(f, r, p)`, called when request `r` finishes, once for each part `p` of what it leaves in the KV cache (at most {parts} parts, the last taking the rest): returns a map with any of `rank` (a whole number), `save` and `discard`. A finished request's full blocks stay in the cache as a cached prefix, free for a later request with the same prefix to take back, until their room is taken for something else. Room is taken from free blocks holding no prefix first, then from free cached blocks lowest `rank` first, the earliest freed among equals and a request's last blocks before its first. A block that other requests still hold is freed, at the rank given then, when the last of them finishes. `save` above 0 copies the part to the block store now, when the engine has one; the store also takes every cached block whose room is taken, unless it was freed with `discard` above 0, and drops its least recently used blocks when full. Left out: rank 0, nothing saved now, nothing discarded. Blocks freed any other way (a request sent back to wait) are at rank 0.
  - `fn plan(f, running, waiting)`, called once per step in place of `step` and the engine's own choice of who runs: `running` is an array with a map for every running request and `waiting` one for each of the first {plan_waiting} waiting requests in the order they wait; each map holds the fields of `r` and of a row, below. Returns a map with any of `preempt` (an array of ids of running requests sent back to wait before anything else, each as `victim` describes), `run` (an array of maps `id`, `tokens`, `drafts`: running requests given work in this step, taking the step's tokens and cache room in the array's order; `tokens` is the most prompt tokens it computes, all it has left when left out, and a request with one token left decodes one whatever it says; `drafts` is the most draft tokens, none when left out), `admit` (an array of maps `id`, `tokens`: waiting requests admitted, in order, each computing at most `tokens` prompt tokens in this step) and `reserve_tokens`. A request not in `run` gets no work in the step; one not in `admit` keeps waiting. The values and `step` are not asked. When the cache has no room for a request in `run` to grow, a running request is sent back to wait as `victim` says. An entry the engine cannot follow is skipped: an id that is not there or is named twice, a running request that is not ready, a request the step has no tokens left for, an admission the cache has no room for (which ends admission for the step), or one of a request that is not first while a request at the front waits. Left out: the engine's own pass, which gives every ready decode row a token, then prompts under way their tokens, then admits in order.
  - `fn cache(f, blocks)`, called before a step is planned when free cached blocks have lost their room since it was last called: `blocks` is an array with a map for each of the {cache_blocks} free cached blocks whose room is taken first, in that order, each one block of one cached prefix. Returns an array of maps `id`, `rank`, `discard`: each named block is given that rank and that `discard`, as `keep` describes them; a key left out stays as it is, as does a block not named. Left out: every block keeps what `keep` gave it.

Fields of `f`, all whole numbers, as of the last step planned:
{}
Fields of `r`, all whole numbers:
{}
Fields of `p`, all whole numbers:
{}
Fields of a row in `running` and `waiting`, beside those of `r`, all whole numbers:
{}
Fields of a block in `blocks`, all whole numbers, beside `rank`, its rank now:
{}
The script language: whole numbers only (no floating point), no state between calls, no files or clock, at most 20,000 operations per call and {row_ops} more for each request `plan` and each block `cache` is told of. Arrays and maps have `push`, `len`, `sort`, `reverse`, `filter`, `map`, `keys` and the like. A script that does not compile, defines none of the six functions or one of them with other arguments, or fails on an idle engine's facts is refused. After {} failed calls in a row the values answer alone.
The engine overrides any answer in these cases: with nothing running, or once the first waiting request has been first for {waited} steps, at least one request is admitted and its prompt gets tokens; a waiting request that {waited} later arrivals were admitted ahead of goes to the front; a request sent back to wait goes to the front; prompts under way get at least a sixteenth of max_step_tokens; drafts are at most 8; a step holds at most max_step_tokens and at least its decode rows and a sixteenth of max_step_tokens; a request already given work in the step being planned is not sent back to wait in it; the running request that arrived first is never sent back to wait for room. Under `plan`: `preempt` sends one request back at most {plan_preemptions} times; a running request left out of {left_out} passes in a row runs first; an engine with nothing running admits the first waiting request; a step `plan` gives no work, with none in flight, is planned by the engine's own pass, as is a step whose `plan` call fails. Draft tokens count against a step's tokens. A setup changes when requests are served and what the cache holds, never what a request is answered.
Before it is replayed, a setup is run on engines and traffic drawn from seeds: small caches, a store, steps in flight, aborts and failed loads. It is refused when a request's tokens differ from those it gets served alone, a request does not finish, or a cache block stays held at the end.
The simulator replays the traffic through the engine's real scheduler and KV cache with the measured step times below: a step takes the time decode_step gives its decode tokens plus the time prompt_step gives its prompt tokens, each on the line between the measured sizes around it. A step's decode tokens are its decode rows and their drafts. Drafts are drawn from draft_shapes, measured on the traffic: entry [l * 9 + r] counts drafts of l tokens (of 8 asked for) whose first r were right; when it is empty the simulator gives rows no drafts."#,
        list(STEP_FACTS),
        list(REQUEST_FACTS),
        list(PART_FACTS),
        list(ROW_FACTS),
        list(BLOCK_FACTS),
        8,
        layout = layout,
        seqs = insystem_core::setup::MAX_LAYOUT_SEQS,
        step = insystem_core::setup::MAX_LAYOUT_STEP_TOKENS,
        depth = insystem_core::setup::MAX_LAYOUT_DEPTH,
        sizes = insystem_core::setup::MAX_LAYOUT_DECODE_SIZES,
        parts = insystem_core::setup::MAX_PARTS,
        waited = insystem_core::setup::MAX_WAITED_STEPS,
        plan_waiting = insystem_core::setup::MAX_PLAN_WAITING,
        cache_blocks = insystem_core::setup::MAX_CACHE_BLOCKS,
        plan_preemptions = insystem_core::setup::MAX_PLAN_PREEMPTIONS,
        left_out = insystem_core::setup::MAX_LEFT_OUT,
        row_ops = insystem_core::setup::ROW_OPERATIONS,
    )
}

fn brief(target: &Target, meta: &Meta, traffic: &Value, tried: &[Attempt], agent: usize, agents: usize) -> String {
    let rows: Vec<Value> = tried.iter().map(|a| json!({"setup": a.setup, "simulated": a.detail})).collect();
    format!(
        "Target (a setup that keeps every limit is better than one that does not; then the higher value of the maximized metric; among setups that break limits, the smaller excess):\n{}\n\nEngine sizes:\n{}\n\nMeasured step times (seconds; decode_step and mixed_step are [tokens, seconds] by decode tokens, mixed_step for steps that also compute prompt tokens, before those tokens' own time):\n{}\n\nTraffic:\n{}\n\nSetups tried so far and what the simulator measured for each:\n{}\n\nYou are agent {} of {} proposing at the same time from this same record. Propose one setup that has not been tried. Reply with the setup as one JSON object in a ```json block.",
        serde_json::to_string_pretty(target).unwrap_or_default(),
        serde_json::to_string_pretty(&meta.facts).unwrap_or_default(),
        serde_json::to_string(&meta.cost).unwrap_or_default(),
        serde_json::to_string_pretty(traffic).unwrap_or_default(),
        serde_json::to_string_pretty(&rows).unwrap_or_default(),
        agent + 1,
        agents,
    )
}

/// The first JSON object in a ```json block of `text`, or the whole text.
fn parse(text: &str) -> anyhow::Result<Setup> {
    let body = match text.split("```json").nth(1) {
        Some(rest) => rest.split("```").next().unwrap_or(rest),
        None => text,
    };
    Ok(serde_json::from_str(body.trim())?)
}

/// One agent's answer to `prompt` under the system text `system`.
pub async fn ask(client: &anthropic::Client, model: &str, system: String, prompt: String) -> anyhow::Result<String> {
    let mut params = MessageCreateParams::new(model, [BetaMessageParam::user(prompt)], 16000).system(system).thinking(BetaThinkingConfigAdaptive::new());
    if ["claude-opus-5", "claude-fable-5", "claude-sonnet-5-5"].iter().any(|p| model.starts_with(p)) {
        params = params.add_beta("server-side-fallback-2026-07-01").fallbacks(BetaFallbacksParam::Default);
    }
    let message = client.beta().messages().create(params).await?;
    anyhow::ensure!(message.stop_reason != Some(BetaStopReason::Refusal), "the model declined: {:?}", message.stop_details);
    Ok(message.text())
}

async fn propose(client: &anthropic::Client, model: &str, interface: String, prompt: String) -> anyhow::Result<Setup> {
    parse(&ask(client, model, interface, prompt).await?)
}

/// Replays `setup`; a setup that is refused or fails gets no score and its reason.
fn simulate(sessions: &[Session], block: usize, meta: &Meta, concurrency: usize, setup: &Setup, target: &Target, fixed: Option<Layout>) -> (Option<Score>, Value) {
    if let Err(e) = Policy::new(setup.clone()).and_then(|_| crate::proved(setup.clone())) {
        return (None, json!({"refused": e}));
    }
    if let Err(e) = setup.layout.check(&meta.facts.layout()) {
        return (None, json!({"refused": e}));
    }
    if fixed.is_some_and(|engine| !setup.layout.fits(&engine)) {
        return (None, json!({"refused": "layout: the engine at the gate cannot be started again, and does not take this layout while it runs"}));
    }
    let mut args = sim_args(&meta.facts, &meta.cost, &setup.layout);
    args.concurrency = concurrency;
    match replay::simulate(sessions, block, &args, setup) {
        Ok(r) if r.requests > 0 => {
            let score = target.score(&r.measured());
            let mut ttft = r.ttft.clone();
            ttft.sort_by(f64::total_cmp);
            let mid = |v: &[f64]| {
                let mut v = v.to_vec();
                v.sort_by(f64::total_cmp);
                v.get(v.len() / 2).map(|s| s * 1e3)
            };
            let detail = json!({"score": score, "first_token_ms_p50": ttft[ttft.len() / 2] * 1e3, "token_gap_ms_p50": mid(&r.gaps), "request_ms_p50": mid(&r.e2e), "seconds": r.seconds, "busy_seconds": r.busy.iter().sum::<f64>(), "steps": r.steps, "prompt_tokens": r.prompt_tokens, "prompt_tokens_cached": r.cached_tokens, "prompt_tokens_computed": r.prefill_tokens, "preemptions": r.preemptions, "script_errors": r.script_errors, "last_script_error": r.last_script_error});
            (Some(score), detail)
        }
        Ok(_) => (None, json!({"failed": "no request finished"})),
        Err(e) => (None, json!({"failed": format!("{e:#}")})),
    }
}

pub fn run(a: SearchArgs) -> anyhow::Result<()> {
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?.block_on(search(a))
}

async fn search(a: SearchArgs) -> anyhow::Result<()> {
    let target = Target::load(&a.target)?;
    let library = Library::open(&a.library)?;
    let (sessions, block) = replay::load(&a.traces, a.sessions, 600.0)?;
    anyhow::ensure!(!sessions.is_empty(), "{}: no sessions", a.traces.display());
    let sessions = Arc::new(sessions);
    let bench = match a.gate.as_deref() {
        Some(url) => Some(Bench::open(Gate::new(url, a.api_key.clone()), a.gate_command.clone(), Duration::from_secs(a.gate_start_s)).await?),
        None => None,
    };
    let gate = bench.as_ref().map(|b| b.gate.clone());
    // The layout setups keep, when the engine at the gate cannot be started again.
    let fixed = bench.as_ref().filter(|b| b.command.is_none()).map(|b| b.layout.clone());
    let mut baseline = Setup::default();
    let mut baseline_run = None;
    // Each search keeps its prompts apart from the cache of the ones before it.
    let salt = format!("search-{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis());
    if let Some(g) = &gate {
        // A tenth of the traffic first, unmeasured, so no measured run is the engine's first.
        baseline = g.current().await?.0;
        let warm = Arc::new(sessions[..sessions.len().div_ceil(10)].to_vec());
        g.run(&baseline, warm, block, a.concurrency, &format!("{salt}-warm"), &target).await?;
    }
    let beside = a.traces.with_extension("json");
    let meta: Meta = match a.meta.clone().or_else(|| beside.is_file().then_some(beside)) {
        Some(f) => serde_json::from_str(&std::fs::read_to_string(f)?)?,
        None => {
            // No step times came with the trace: the gate's setup serves it once to measure them.
            let gate = gate.as_ref().ok_or_else(|| anyhow::anyhow!("no --meta, no file beside the trace, and no --gate to measure step times on"))?;
            let run = gate.run(&baseline, sessions.clone(), block, a.concurrency, &format!("{salt}-0"), &target).await?;
            let meta = Meta { facts: run.facts.clone(), cost: run.cost.clone() };
            baseline_run = Some(run);
            meta
        }
    };
    let traffic = replay::traffic(&sessions, block);
    let mut tried: Vec<Attempt> = Vec::new();
    let seeds = std::iter::once((baseline.clone(), "current")).chain(std::iter::once((Setup { name: "default".into(), ..Default::default() }, "default"))).chain(library.entries()?.into_iter().map(|e| (e.setup, "library")));
    let given = a.seed.iter().map(|f| Ok((serde_json::from_str::<Setup>(&std::fs::read_to_string(f)?)?, "seed"))).collect::<anyhow::Result<Vec<_>>>()?;
    for (setup, by) in seeds.chain(given) {
        if tried.iter().any(|t| t.setup.values == setup.values && t.setup.script == setup.script && t.setup.layout == setup.layout) {
            continue;
        }
        let (sim, detail) = simulate(&sessions, block, &meta, a.concurrency, &setup, &target, fixed.clone());
        tried.push(Attempt { setup, by: by.into(), sim, detail });
    }
    if a.rounds * a.agents > 0 {
        let client = anthropic::Client::from_env()?;
        for round in 0..a.rounds {
            let calls = (0..a.agents).map(|i| propose(&client, &a.model, interface(fixed.is_none()), brief(&target, &meta, &traffic, &tried, i, a.agents)));
            for (i, got) in futures_util::future::join_all(calls).await.into_iter().enumerate() {
                let by = format!("round {} agent {}", round + 1, i + 1);
                match got {
                    Ok(mut setup) => {
                        if setup.name.is_empty() || tried.iter().any(|t| t.setup.name == setup.name) {
                            setup.name = format!("r{}a{}", round + 1, i + 1);
                        }
                        let (sessions, meta, s, fixed) = (sessions.clone(), meta.clone(), setup.clone(), fixed.clone());
                        let (sim, detail) = tokio::task::spawn_blocking(move || simulate(&sessions, block, &meta, a.concurrency, &s, &target, fixed)).await?;
                        eprintln!("{}", json!({"by": by, "setup": setup.name, "simulated": detail}));
                        tried.push(Attempt { setup, by, sim, detail });
                    }
                    Err(e) => eprintln!("{}", json!({"by": by, "error": format!("{e:#}")})),
                }
            }
        }
    }
    // Proposals by their simulated score, best first.
    let mut ranked: Vec<&Attempt> = tried.iter().skip(1).filter(|t| t.sim.is_some()).collect();
    ranked.sort_by(|x, y| match (x.sim, y.sim) {
        (Some(x), Some(y)) if x.beats(&y, 0.0) => std::cmp::Ordering::Less,
        (Some(x), Some(y)) if y.beats(&x, 0.0) => std::cmp::Ordering::Greater,
        _ => std::cmp::Ordering::Equal,
    });
    let table: Vec<Value> = tried.iter().map(|t| json!({"setup": t.setup, "by": t.by, "simulated": t.detail})).collect();
    let Some(mut bench) = bench else {
        println!("{}", serde_json::to_string_pretty(&json!({"engine": meta, "tried": table, "simulated_best": ranked.first().map(|t| &t.setup), "saved": Value::Null, "note": "no --gate: nothing was measured on hardware, nothing saved"}))?);
        return Ok(());
    };
    let gate = bench.gate.clone();
    let owned = bench.command.is_some();
    // Setups the engine running now takes are measured first, so that it is started again least.
    let mut candidates: Vec<&Attempt> = ranked.iter().filter(|t| bench.can_run(&t.setup)).take(a.gate_top).copied().collect();
    candidates.sort_by_cached_key(|t| (bench.moves(&t.setup), serde_json::to_string(&t.setup.layout).unwrap_or_default()));
    let warm = Arc::new(sessions[..sessions.len().div_ceil(10)].to_vec());
    let at_gate = async {
        let base = match baseline_run {
            Some(run) => run,
            None => gate.run(&baseline, sessions.clone(), block, a.concurrency, &format!("{salt}-0"), &target).await?,
        };
        let base_score = base.score.ok_or_else(|| anyhow::anyhow!("the gate finished no request"))?;
        // What the simulator gives a setup on the traffic the gate served under it, kept in the library.
        let replayed = |setup: &Setup, run: &crate::gate::Run| {
            library.keep_measured(if setup.name.is_empty() { "default" } else { &setup.name }, &run.requests, run.facts.block_size)?;
            sim_score(&replay::recorded(&run.requests), run.facts.block_size, &run.facts, &run.cost, setup, &target)
        };
        let mut measured = vec![json!({"setup": baseline.name, "by": "current", "score": base_score, "replayed": replayed(&baseline, &base)?, "cost": base.cost})];
        let mut best: Option<(Setup, Score, crate::gate::Run)> = None;
        for (i, t) in candidates.iter().enumerate() {
            let moved = bench.moves(&t.setup);
            let ran = async {
                if bench.ready(&t.setup).await? {
                    gate.run(&t.setup, warm.clone(), block, a.concurrency, &format!("{salt}-warm-{}", i + 1), &target).await?;
                }
                gate.run(&t.setup, sessions.clone(), block, a.concurrency, &format!("{salt}-{}", i + 1), &target).await
            };
            let run = match ran.await {
                Ok(run) => run,
                // An engine that does not start or serve with a layout fails that setup alone.
                Err(e) if moved => {
                    measured.push(json!({"setup": t.setup.name, "by": t.by, "failed": format!("{e:#}"), "simulated": t.sim}));
                    continue;
                }
                Err(e) => return Err(e),
            };
            let Some(score) = run.score else { continue };
            measured.push(json!({"setup": t.setup.name, "by": t.by, "score": score, "simulated": t.sim, "replayed": replayed(&t.setup, &run)?, "cost": run.cost}));
            if best.as_ref().is_none_or(|b| score.beats(&b.1, 0.0)) {
                best = Some((t.setup.clone(), score, run));
            }
        }
        anyhow::Ok((base, base_score, measured, best))
    };
    // An engine found running goes back to the setup it ran unless a measured one beat it; one
    // the search started is stopped.
    let (base, base_score, measured, best) = match at_gate.await {
        Ok(r) => r,
        Err(e) => {
            if !owned {
                gate.run_setup(&baseline).await?;
            }
            return Err(e);
        }
    };
    // The traffic's winner is saved: a measured setup that beat the gate's own, else the gate's own.
    let (mut setup, score, run) = match best {
        Some((setup, score, run)) if score.beats(&base_score, a.gate_margin) => (setup, score, run),
        _ => (baseline.clone(), base_score, base),
    };
    if let Some(name) = &a.name {
        setup.name = name.clone();
    } else if setup.name.is_empty() {
        setup.name = "default".into();
    }
    let entry = Entry { setup: setup.clone(), score: Some(score), facts: run.facts, cost: run.cost };
    let added = library.add(&entry, &run.requests, &target).and_then(|replaced| {
        if library.current().is_none() {
            library.set_current(&setup.name)?;
        }
        Ok(replaced)
    });
    if !owned {
        gate.run_setup(if added.is_ok() { &setup } else { &baseline }).await?;
    }
    let replaced = added?;
    let saved = json!({"setup": setup, "score": score, "replaced": replaced});
    println!("{}", serde_json::to_string_pretty(&json!({"engine": meta, "tried": table, "measured": measured, "saved": saved}))?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reply_is_read_from_its_json_block() {
        let s = parse("Gather.\n```json\n{\"name\": \"g\", \"values\": {\"admit_every\": 4}, \"script\": null}\n```\n").unwrap();
        assert_eq!((s.name.as_str(), s.values.admit_every), ("g", 4));
        assert!(parse("{\"name\": \"x\", \"knob\": 1}").is_err());
    }

    #[test]
    fn the_interface_names_every_fact_and_function() {
        let text = interface(true);
        assert!(text.contains("store_tokens") && interface(false).contains("cannot be started again"));
        for (name, _) in STEP_FACTS.iter().chain(REQUEST_FACTS).chain(PART_FACTS).chain(ROW_FACTS).chain(BLOCK_FACTS) {
            assert!(text.contains(&format!("- {name}: ")), "{name}");
        }
        for f in ["fn step(f)", "fn rank(f, r)", "fn victim(f, r)", "fn keep(f, r, p)", "fn plan(f, running, waiting)", "fn cache(f, blocks)", "reserve_tokens"] {
            assert!(text.contains(f), "{f}");
        }
    }
}
