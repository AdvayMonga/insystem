//! `insystem search`: finds a setup for a stretch of traffic.
//!
//! Agents propose setups, values and scheduling scripts, from the facts of the engine, the
//! traffic and the target, and from what every setup tried so far scored. Each proposal is
//! compiled and replayed in the simulator. The best of them are then served on a real engine
//! (`--gate`), after a tenth of the traffic to warm it and beside the setup that engine runs now.
//! The winner there is saved to the library with the traffic as the engine recorded it: a
//! proposal that beat the engine's own setup by `--gate-margin`, else the engine's own. Without `--gate` the
//! search prints what the simulator found and saves nothing.

use std::path::PathBuf;
use std::sync::Arc;

use anthropic::types::beta::messages::{BetaFallbacksParam, BetaMessageParam, BetaStopReason, BetaThinkingConfigAdaptive, MessageCreateParams};
use clap::Args;
use insystem_core::{Policy, Setup, PART_FACTS, REQUEST_FACTS, STEP_FACTS};
use serde_json::{json, Value};

use crate::gate::Gate;
use crate::library::{sim_args, Entry, Library, Meta};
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
}

/// A setup tried, and what came of it.
struct Attempt {
    setup: Setup,
    by: String,
    sim: Option<Score>,
    detail: Value,
}

/// What an agent is told of setups: their form, the decision points and every fact a script is given.
fn interface() -> String {
    let list = |facts: &[(&str, &str)]| facts.iter().map(|(name, text)| format!("- {name}: {}\n", text.trim())).collect::<String>();
    format!(
        r#"An inference engine asks its setup what to do at four decision points.

A setup is JSON: {{"name": string, "values": {{"admit_every": whole number >= 1, "prompt_tokens": whole number or null, "drafts": whole number, "step_tokens": whole number or null, "reserve_tokens": whole number or null}}, "script": string or null}}.
- values.admit_every: while sequences run, waiting requests are admitted on every this-many-th step.
- values.prompt_tokens: most prompt tokens one step computes; null for all the step holds.
- values.drafts: most draft tokens per greedy decode row (n-gram drafts checked by the model in the same step).
- values.step_tokens: most tokens one step holds, decode rows, their drafts and prompt tokens together; null for max_step_tokens.
- values.reserve_tokens: output tokens each admitted request is promised KV cache room for; a waiting request is admitted beside running ones only while its whole uncached prompt and this reserve fit next to what they were promised. null for the engine's own.
- script: Rhai source defining any of these functions. A function it leaves out is answered as described.
  - `fn step(f)`, called once per step: returns a map with any of `admit` (most waiting requests admitted this step), `prompt_tokens` (most prompt tokens the step computes; decode rows do not count against it), `drafts`, `step_tokens`, `reserve_tokens`. A key it leaves out is answered by the values.
  - `fn rank(f, r)`, called when request `r` arrives, and for every waiting request when a setup is loaded: returns a whole number. Waiting requests are admitted lowest first, in arrival order among equals. Left out: arrival order.
  - `fn victim(f, r)`, called for each running request `r` that has no work in the step being planned, when the KV cache has no room for a running request to grow: returns a whole number. The highest is sent back to wait (the later admitted among equals); it loses its place in the cache except for full blocks, which stay cached while free, and is recomputed when admitted again. Left out: the last admitted.
  - `fn keep(f, r, p)`, called when request `r` finishes, once for each part `p` of what it leaves in the KV cache (at most {parts} parts, the last taking the rest): returns a map with any of `rank` (a whole number), `save` and `discard`. A finished request's full blocks stay in the cache as a cached prefix, free for a later request with the same prefix to take back, until their room is taken for something else. Room is taken from free blocks holding no prefix first, then from free cached blocks lowest `rank` first, the earliest freed among equals and a request's last blocks before its first. A block that other requests still hold is freed, at the rank given then, when the last of them finishes. `save` above 0 copies the part to the block store now, when the engine has one; the store also takes every cached block whose room is taken, unless it was freed with `discard` above 0, and drops its least recently used blocks when full. Left out: rank 0, nothing saved now, nothing discarded. Blocks freed any other way (a request sent back to wait) are at rank 0.

Fields of `f`, all whole numbers, as of the last step planned:
{}
Fields of `r`, all whole numbers:
{}
Fields of `p`, all whole numbers:
{}
The script language: whole numbers only (no floating point), no state between calls, no files or clock, at most 20,000 operations per call. A script that does not compile, defines none of the four functions or one of them with other arguments, or fails on an idle engine's facts is refused. After {} failed calls in a row the values answer alone.
The engine overrides any answer in these cases: with nothing running, or once the first waiting request has been first for {waited} steps, at least one request is admitted and its prompt gets tokens; a waiting request that {waited} later arrivals were admitted ahead of goes to the front; a request sent back to wait goes to the front; prompts under way get at least a sixteenth of max_step_tokens; drafts are at most 8; a step holds at most max_step_tokens and at least its decode rows and a sixteenth of max_step_tokens; a request already given work in the step being planned is not sent back to wait in it. Draft tokens count against a step's tokens. A setup changes when requests are served and what the cache holds, never what a request is answered.
The simulator replays the traffic through the engine's real scheduler and KV cache with the measured step times below. A step's decode tokens are its decode rows and their drafts. Drafts are drawn from draft_shapes, measured on the traffic: entry [l * 9 + r] counts drafts of l tokens (of 8 asked for) whose first r were right; when it is empty the simulator gives rows no drafts."#,
        list(STEP_FACTS),
        list(REQUEST_FACTS),
        list(PART_FACTS),
        8,
        parts = insystem_core::setup::MAX_PARTS,
        waited = insystem_core::setup::MAX_WAITED_STEPS,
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

async fn propose(client: &anthropic::Client, model: &str, prompt: String) -> anyhow::Result<Setup> {
    let mut params = MessageCreateParams::new(model, [BetaMessageParam::user(prompt)], 16000).system(interface()).thinking(BetaThinkingConfigAdaptive::new());
    if ["claude-opus-5", "claude-fable-5", "claude-sonnet-5-5"].iter().any(|p| model.starts_with(p)) {
        params = params.add_beta("server-side-fallback-2026-07-01").fallbacks(BetaFallbacksParam::Default);
    }
    let message = client.beta().messages().create(params).await?;
    anyhow::ensure!(message.stop_reason != Some(BetaStopReason::Refusal), "the model declined: {:?}", message.stop_details);
    parse(&message.text())
}

/// Replays `setup`; a setup that is refused or fails gets no score and its reason.
fn simulate(sessions: &[Session], block: usize, meta: &Meta, concurrency: usize, setup: &Setup, target: &Target) -> (Option<Score>, Value) {
    if let Err(e) = Policy::new(setup.clone()) {
        return (None, json!({"refused": e}));
    }
    let mut args = sim_args(&meta.facts, &meta.cost);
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
    let gate = a.gate.as_deref().map(|url| Gate::new(url, a.api_key.clone()));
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
            let meta = Meta { facts: run.facts, cost: run.cost.clone() };
            baseline_run = Some(run);
            meta
        }
    };
    let traffic = replay::traffic(&sessions, block);
    let mut tried: Vec<Attempt> = Vec::new();
    let seeds = std::iter::once((baseline.clone(), "current")).chain(std::iter::once((Setup { name: "default".into(), ..Default::default() }, "default"))).chain(library.entries()?.into_iter().map(|e| (e.setup, "library")));
    let given = a.seed.iter().map(|f| Ok((serde_json::from_str::<Setup>(&std::fs::read_to_string(f)?)?, "seed"))).collect::<anyhow::Result<Vec<_>>>()?;
    for (setup, by) in seeds.chain(given) {
        if tried.iter().any(|t| t.setup.values == setup.values && t.setup.script == setup.script) {
            continue;
        }
        let (sim, detail) = simulate(&sessions, block, &meta, a.concurrency, &setup, &target);
        tried.push(Attempt { setup, by: by.into(), sim, detail });
    }
    if a.rounds * a.agents > 0 {
        let client = anthropic::Client::from_env()?;
        for round in 0..a.rounds {
            let calls = (0..a.agents).map(|i| propose(&client, &a.model, brief(&target, &meta, &traffic, &tried, i, a.agents)));
            for (i, got) in futures_util::future::join_all(calls).await.into_iter().enumerate() {
                let by = format!("round {} agent {}", round + 1, i + 1);
                match got {
                    Ok(mut setup) => {
                        if setup.name.is_empty() || tried.iter().any(|t| t.setup.name == setup.name) {
                            setup.name = format!("r{}a{}", round + 1, i + 1);
                        }
                        let (sessions, meta, s) = (sessions.clone(), meta.clone(), setup.clone());
                        let (sim, detail) = tokio::task::spawn_blocking(move || simulate(&sessions, block, &meta, a.concurrency, &s, &target)).await?;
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
    let Some(gate) = gate else {
        println!("{}", serde_json::to_string_pretty(&json!({"engine": meta, "tried": table, "simulated_best": ranked.first().map(|t| &t.setup), "saved": Value::Null, "note": "no --gate: nothing was measured on hardware, nothing saved"}))?);
        return Ok(());
    };
    let candidates: Vec<&Attempt> = ranked.iter().take(a.gate_top).copied().collect();
    let at_gate = async {
        let base = match baseline_run {
            Some(run) => run,
            None => gate.run(&baseline, sessions.clone(), block, a.concurrency, &format!("{salt}-0"), &target).await?,
        };
        let base_score = base.score.ok_or_else(|| anyhow::anyhow!("the gate finished no request"))?;
        let mut measured = vec![json!({"setup": baseline.name, "by": "current", "score": base_score})];
        let mut best: Option<(Setup, Score, crate::gate::Run)> = None;
        for (i, t) in candidates.iter().enumerate() {
            let run = gate.run(&t.setup, sessions.clone(), block, a.concurrency, &format!("{salt}-{}", i + 1), &target).await?;
            let Some(score) = run.score else { continue };
            measured.push(json!({"setup": t.setup.name, "by": t.by, "score": score, "simulated": t.sim}));
            if best.as_ref().is_none_or(|b| score.beats(&b.1, 0.0)) {
                best = Some((t.setup.clone(), score, run));
            }
        }
        anyhow::Ok((base, base_score, measured, best))
    };
    // Whatever happens at the gate, it goes back to the setup it ran unless a measured one beat it.
    let (base, base_score, measured, best) = match at_gate.await {
        Ok(r) => r,
        Err(e) => {
            gate.run_setup(&baseline).await?;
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
    let replaced = match added {
        Ok(r) => r,
        Err(e) => {
            gate.run_setup(&baseline).await?;
            return Err(e);
        }
    };
    gate.run_setup(&setup).await?;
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
        let text = interface();
        for (name, _) in STEP_FACTS.iter().chain(REQUEST_FACTS).chain(PART_FACTS) {
            assert!(text.contains(&format!("- {name}: ")), "{name}");
        }
        for f in ["fn step(f)", "fn rank(f, r)", "fn victim(f, r)", "fn keep(f, r, p)", "reserve_tokens"] {
            assert!(text.contains(f), "{f}");
        }
    }
}
