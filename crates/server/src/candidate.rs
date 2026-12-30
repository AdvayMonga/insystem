//! `insystem candidate`: an edited copy of the engine's source against the setups.
//!
//! A source edit is taken further only if it beats what a setup can already do. The edit may
//! touch the files in `ALLOWED` alone: the scheduler, the cache and the policy. It is built,
//! proved (`insystem prove`, whose oracle and cases the edit cannot touch, with answers that
//! must be the unedited engine's), and then scored by
//! `insystem score` on every workload in the library, each replayed in the simulator. The
//! running engine scores the same workloads under its best saved setup. The verdict says where
//! the edit was stopped, or on which workloads it is better.
//!
//! With `--agents`, agents write the edits: each is given the allowed files, the interface a
//! setup already has, the workloads, the scores of the saved setups and every verdict so far,
//! and answers with replacements of exact text. Each agent's edit is judged in its own copy
//! of the source, which a passing edit is left in.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use clap::Args;
use insystem_core::{Setup, Values};
use serde_json::{json, Value};

use crate::library::{sim_score, Library};
use crate::target::{Score, Target};

/// The files a candidate may differ in.
pub const ALLOWED: &[&str] =
    &["crates/core/src/scheduler.rs", "crates/core/src/kv.rs", "crates/core/src/kvcache.rs", "crates/core/src/kvstats.rs", "crates/core/src/setup.rs", "crates/core/src/profile.rs", "crates/core/src/store.rs"];

#[derive(Args, Debug)]
pub struct ScoreArgs {
    #[arg(long, env = "INSYSTEM_LIBRARY")]
    pub library: PathBuf,
    #[arg(long)]
    pub target: PathBuf,
}

#[derive(Args, Debug)]
pub struct CandidateArgs {
    /// A git checkout of the engine: with the edit in its working tree, or, with `--agents`,
    /// the commit agents edit copies of.
    #[arg(long)]
    pub source: PathBuf,
    /// Agents writing edits, and rounds of them; none judges the edit in `--source`.
    #[arg(long, default_value_t = 0)]
    pub agents: usize,
    #[arg(long, default_value_t = 2)]
    pub rounds: usize,
    #[arg(long, default_value = "claude-opus-5-5")]
    pub model: String,
    /// Where each agent's copy of the source is kept.
    #[arg(long)]
    pub work: Option<PathBuf>,
    #[arg(long, env = "INSYSTEM_LIBRARY")]
    pub library: PathBuf,
    #[arg(long)]
    pub target: PathBuf,
    /// Cases the candidate is proved on, under its own setup and each saved one.
    #[arg(long, default_value_t = 2000)]
    pub cases: u64,
    /// The share by which a score must differ to count as better or worse.
    #[arg(long, default_value_t = 0.02)]
    pub margin: f64,
    /// Starts an engine from the binary `INSYSTEM_BIN` names with the setup `INSYSTEM_SETUP`
    /// names, answering at `--trial`. With it an edit that passes the simulator is measured on
    /// that engine against the unedited binary.
    #[arg(long)]
    pub trial_command: Option<String>,
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    pub trial: String,
    /// Seconds a started engine has to answer.
    #[arg(long, default_value_t = 900)]
    pub trial_wait_s: u64,
    /// Run when an edit passes its trial, with `INSYSTEM_BIN` naming its binary and
    /// `INSYSTEM_SOURCE` its source: puts that engine in the running one's place.
    #[arg(long)]
    pub swap_command: Option<String>,
}

/// Each workload of `bests` measured on an engine started from `bin`, under the setup the
/// simulator found best for it there.
async fn measure(bin: &Path, a: &CandidateArgs, target: &Target, bests: &[Best]) -> anyhow::Result<Vec<Best>> {
    let command = a.trial_command.as_ref().expect("a trial has a command");
    let gate = crate::gate::Gate::new(&a.trial, None);
    let library = Library::open(&a.library)?;
    let entries = library.entries()?;
    let file = std::env::temp_dir().join(format!("insystem-trial-setup-{}.json", std::process::id()));
    let mut out = Vec::new();
    for (i, b) in bests.iter().enumerate() {
        let setup = entries.iter().map(|e| &e.setup).find(|s| s.name == b.setup).cloned().unwrap_or_default();
        std::fs::write(&file, serde_json::to_string(&setup)?)?;
        let (sessions, block) = library.recording(&b.workload)?;
        anyhow::ensure!(gate.current().await.is_err(), "--trial-command: an engine already answers at {}", a.trial);
        let mut engine = crate::gate::Started::start(&format!("export INSYSTEM_BIN='{}'; {command}", bin.display()), Some(&file), &gate, std::time::Duration::from_secs(a.trial_wait_s)).await?;
        let run = gate.run(&setup, std::sync::Arc::new(sessions), block, 1, &format!("trial-{}-{i}", std::process::id()), target).await;
        engine.stop();
        if let Some(score) = run?.score {
            out.push(Best { workload: b.workload.clone(), setup: b.setup.clone(), score });
        }
    }
    let _ = std::fs::remove_file(&file);
    Ok(out)
}

/// Setups every candidate is proved under beside the saved ones: drafts, the four decision
/// points, a plan and cache ranking.
fn fixed() -> Vec<Setup> {
    let scripted = |name: &str, script: &str| Setup { name: name.into(), script: Some(script.into()), ..Default::default() };
    vec![
        Setup { name: "drafts".into(), values: Values { drafts: 4, admit_every: 3, prompt_tokens: Some(8), step_tokens: Some(12), reserve_tokens: Some(0) }, ..Default::default() },
        scripted("points", "fn step(f) { #{admit: f.waiting, drafts: 6, reserve_tokens: 0} } fn rank(f, r) { -r.prompt_tokens } fn victim(f, r) { r.kv_tokens } fn keep(f, r, p) { #{rank: p.start_tokens - p.hits, save: 1 - p.in_store, discard: p.tokens % 2} }"),
        scripted("plan", "fn plan(f, running, waiting) { let run = []; for r in running { if r.ready > 0 && r.tokens_left <= 1 { run.push(#{id: r.id, drafts: 2}); } } for r in running { if r.ready > 0 && r.tokens_left > 1 { run.push(#{id: r.id}); } } let admit = []; for w in waiting { admit.push(#{id: w.id}); } #{run: run, admit: admit} }"),
        scripted("cache", "fn cache(f, blocks) { let out = []; for b in blocks { out.push(#{id: b.id, rank: -b.start_tokens - b.hits * 100, discard: b.in_store}); } out }"),
    ]
}

/// One workload's best score among the setups.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Best {
    pub workload: String,
    pub setup: String,
    pub score: Score,
}

/// Each saved workload's best simulated score under the engine's own setup and every saved one
/// that proves and whose layout the workload's engine can take.
pub fn score(library: &Path, target: &Target) -> anyhow::Result<Vec<Best>> {
    let entries = Library::open(library)?.entries()?;
    let setups: Vec<Setup> = std::iter::once(Setup { name: "default".into(), ..Default::default() }).chain(entries.iter().map(|e| e.setup.clone())).filter(|s| crate::proved(s.clone()).is_ok()).collect();
    let mut out = Vec::new();
    for w in &entries {
        let (sessions, block) = Library::open(library)?.recording(&w.setup.name)?;
        let mut best: Option<Best> = None;
        for s in setups.iter().filter(|s| s.layout.check(&w.facts.layout()).is_ok()) {
            let Some(score) = sim_score(&sessions, block, &w.facts, &w.cost, s, target)? else { continue };
            if best.as_ref().is_none_or(|b| score.beats(&b.score, 0.0)) {
                best = Some(Best { workload: w.setup.name.clone(), setup: s.name.clone(), score });
            }
        }
        out.extend(best);
    }
    Ok(out)
}

pub fn run_score(a: ScoreArgs) -> anyhow::Result<()> {
    println!("{}", serde_json::to_string(&score(&a.library, &Target::load(&a.target)?)?)?);
    Ok(())
}

/// The workloads `candidate` is better and worse on than `ours`, by more than `margin`.
fn compare(ours: &[Best], candidate: &[Best], margin: f64) -> (Vec<String>, Vec<String>) {
    let (mut better, mut worse) = (Vec::new(), Vec::new());
    for b in ours {
        match candidate.iter().find(|c| c.workload == b.workload) {
            Some(c) if c.score.beats(&b.score, margin) => better.push(b.workload.clone()),
            Some(c) if !b.score.beats(&c.score, margin) => {}
            _ => worse.push(b.workload.clone()),
        }
    }
    (better, worse)
}

/// Runs `cmd`, returning its standard output, or the end of what it printed when it fails.
fn run(cmd: &mut Command) -> Result<String, String> {
    let out = cmd.output().map_err(|e| format!("{cmd:?}: {e}"))?;
    if out.status.success() {
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let lines: Vec<&str> = text.lines().collect();
    Err(lines[lines.len().saturating_sub(30)..].join("\n"))
}

/// The files the working tree of `source` differs in from its commit.
fn changed(source: &Path) -> Result<Vec<String>, String> {
    let git = |args: &[&str]| run(Command::new("git").arg("-C").arg(source).args(args));
    let text = git(&["diff", "--name-only", "HEAD"])? + git(&["ls-files", "--others", "--exclude-standard"])?.as_str();
    Ok(text.lines().map(str::to_string).collect())
}

/// Judges the edit in the working tree of `source`: where it was stopped, or the workloads it
/// is better on, with what each stage found.
async fn judge(source: &Path, a: &CandidateArgs, target: &Target) -> anyhow::Result<Value> {
    let mut stages = Vec::new();
    let mut stage = |name: &str, started: Instant, detail: Value| stages.push(json!({"stage": name, "seconds": started.elapsed().as_secs_f64(), "detail": detail}));
    let verdict = 'verdict: {
        let t = Instant::now();
        let files = changed(source).map_err(anyhow::Error::msg)?;
        let outside: Vec<&String> = files.iter().filter(|f| !ALLOWED.contains(&f.as_str())).collect();
        stage("scope", t, json!({"changed": files, "outside": outside}));
        if files.is_empty() {
            break 'verdict json!({"stopped_at": "scope", "why": "the source differs in nothing"});
        }
        if !outside.is_empty() {
            break 'verdict json!({"stopped_at": "scope", "why": "it changes files this check cannot judge"});
        }

        let t = Instant::now();
        let built = run(Command::new("cargo").current_dir(source).env("CARGO_TARGET_DIR", "target").env_remove("ANTHROPIC_API_KEY").args(["build", "--release", "--locked", "--bin", "insystem"]));
        stage("build", t, json!(built.as_ref().err()));
        if built.is_err() {
            break 'verdict json!({"stopped_at": "build", "why": "it does not build"});
        }
        let bin = source.join("target/release/insystem");

        let t = Instant::now();
        let dir = std::env::temp_dir().join(format!("insystem-candidate-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let mut failed = None;
        let mut proved = Vec::new();
        // Every setup an engine answers rightly under gives the answers the unedited engine gives.
        let answers = insystem_core::proof::prove(&Setup::default(), 0..a.cases).map_err(anyhow::Error::msg)?.answers;
        for (i, setup) in std::iter::once(Setup::default()).chain(fixed()).chain(Library::open(&a.library)?.entries()?.into_iter().map(|e| e.setup)).enumerate() {
            let file = dir.join(format!("{i}.json"));
            std::fs::write(&file, serde_json::to_string(&setup)?)?;
            let out = run(Command::new(&bin).env_clear().args(["prove", "--cases", &a.cases.to_string(), "--setup"]).arg(&file)).map(|out| serde_json::from_str::<Value>(out.trim()).unwrap_or(Value::Null));
            match out {
                Ok(p) if p["answers"].as_u64() == Some(answers) => proved.push(p),
                Ok(_) => failed = Some(json!({"setup": setup.name, "error": "its answers are not the unedited engine's"})),
                Err(e) => failed = Some(json!({"setup": setup.name, "error": e})),
            }
            if failed.is_some() {
                break;
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        stage("proof", t, json!({"proved": proved, "failed": failed}));
        if failed.is_some() {
            break 'verdict json!({"stopped_at": "proof", "why": "a request was answered wrongly, did not finish, or a block stayed held"});
        }

        let t = Instant::now();
        let ours = score(&a.library, target)?;
        let theirs = run(Command::new(&bin).env_clear().arg("score").arg("--library").arg(&a.library).arg("--target").arg(&a.target)).and_then(|out| serde_json::from_str::<Vec<Best>>(out.trim()).map_err(|e| e.to_string()));
        let theirs = match theirs {
            Ok(t) => t,
            Err(e) => {
                stage("simulator", t, json!({"error": e}));
                break 'verdict json!({"stopped_at": "simulator", "why": "it could not score the workloads"});
            }
        };
        let (better, worse) = compare(&ours, &theirs, a.margin);
        stage("simulator", t, json!({"setups": ours, "candidate": theirs, "better": better, "worse": worse}));
        if ours.is_empty() {
            break 'verdict json!({"stopped_at": "simulator", "why": "the library holds no workload to score on"});
        }
        if !worse.is_empty() {
            break 'verdict json!({"stopped_at": "simulator", "why": "it is worse than a saved setup on a workload", "worse": worse});
        }
        if better.is_empty() {
            break 'verdict json!({"stopped_at": "simulator", "why": "it beats the saved setups on no workload"});
        }
        if a.trial_command.is_none() {
            break 'verdict json!({"passed": "simulator", "better_on": better, "of": ours.len(), "next": "a trial on a real engine"});
        }

        let t = Instant::now();
        let ours = measure(&std::env::current_exe()?, a, target, &ours).await?;
        let theirs = measure(&bin, a, target, &theirs).await?;
        let (better, worse) = compare(&ours, &theirs, a.margin);
        stage("trial", t, json!({"unedited": ours, "candidate": theirs, "better": better, "worse": worse}));
        if !worse.is_empty() {
            break 'verdict json!({"stopped_at": "trial", "why": "on a real engine it is worse on a workload", "worse": worse});
        }
        if better.is_empty() {
            break 'verdict json!({"stopped_at": "trial", "why": "on a real engine it is better on no workload"});
        }
        let Some(swap) = &a.swap_command else {
            break 'verdict json!({"passed": "trial", "better_on": better, "of": ours.len(), "next": "the swap"});
        };
        let t = Instant::now();
        let swapped = run(Command::new("sh").arg("-c").arg(swap).env("INSYSTEM_BIN", &bin).env("INSYSTEM_SOURCE", source));
        stage("swap", t, json!(swapped.as_ref().err()));
        if swapped.is_err() {
            break 'verdict json!({"stopped_at": "swap", "why": "the swap command failed"});
        }
        json!({"passed": "swap", "better_on": better, "of": ours.len()})
    };
    Ok(json!({"verdict": verdict, "stages": stages}))
}

/// One replacement of exact text in a file.
#[derive(Debug, serde::Deserialize)]
struct Edit {
    file: String,
    old: String,
    new: String,
}

/// Makes `edits` in `source`; each `old` must be in its file exactly once.
fn apply(source: &Path, edits: &[Edit]) -> Result<(), String> {
    for e in edits {
        if !ALLOWED.contains(&e.file.as_str()) {
            return Err(format!("{} is not a file an edit may change", e.file));
        }
        let path = source.join(&e.file);
        let text = std::fs::read_to_string(&path).map_err(|err| format!("{}: {err}", e.file))?;
        match text.matches(&e.old).count() {
            1 => std::fs::write(&path, text.replacen(&e.old, &e.new, 1)).map_err(|err| format!("{}: {err}", e.file))?,
            n => return Err(format!("{}: the text to replace is there {n} times, not once: {:?}", e.file, e.old.chars().take(120).collect::<String>())),
        }
    }
    Ok(())
}

/// The edits in the first ```json block of `text`.
fn edits(text: &str) -> Result<Vec<Edit>, String> {
    let body = text.split("```json").nth(1).map_or(text, |rest| rest.split("```").next().unwrap_or(rest));
    #[derive(serde::Deserialize)]
    struct Answer {
        edits: Vec<Edit>,
    }
    serde_json::from_str::<Answer>(body.trim()).map(|a| a.edits).map_err(|e| e.to_string())
}

/// What an agent writing an edit is told: the rules, the interface setups have, and the files.
fn system(source: &Path, margin: f64) -> anyhow::Result<String> {
    let mut files = String::new();
    for f in ALLOWED {
        files += &format!("\n===== {f} =====\n{}", std::fs::read_to_string(source.join(f))?);
    }
    Ok(format!(
        r#"You change the source of an inference engine's scheduler and KV cache so that it serves the workloads below better than any setup can.

Answer with one ```json block: {{"note": string, "edits": [{{"file": string, "old": string, "new": string}}]}}. Each edit replaces `old`, which must be in `file` exactly once, with `new`. Only these files may change: {allowed}.

The edit is judged in this order, and stopped at the first it fails:
1. It builds (`cargo build --release`).
2. Proof: the engine is run under its own setup, four fixed ones (drafts, the decision points, a plan, cache ranking) and every saved one on engines and traffic drawn from seeds (small caches, a store, steps in flight, aborts, failed loads) against an executor that knows what every KV slot holds. It fails when a request's tokens differ from those it gets served alone or from those the unedited engine gives, a request does not finish within a bound of steps, or a cache block stays held at the end. The proof and the executor are not among the files that may change.
3. Simulator: every workload is replayed through the edited scheduler and cache with the step times measured for it, under the engine's own setup and every saved setup, and the best score is kept. The unedited engine is scored the same way. The edit fails when it is worse on any workload by more than {margin} of its score, or better on none.
An edit that passes is measured on a real engine against the unedited one, on the same workloads, and must be better on one and worse on none there too.

What a setup can already do without a source edit, which an edit has to beat:
{interface}

The files:{files}"#,
        allowed = ALLOWED.join(", "),
        interface = crate::search::interface(true),
    ))
}

async fn agents(a: CandidateArgs, target: Target) -> anyhow::Result<()> {
    let client = anthropic::Client::from_env()?;
    let work = a.work.clone().unwrap_or_else(|| std::env::temp_dir().join(format!("insystem-candidates-{}", std::process::id())));
    std::fs::create_dir_all(&work)?;
    let ours = score(&a.library, &target)?;
    let library = Library::open(&a.library)?;
    let mut workloads = Vec::new();
    for e in library.entries()? {
        let (sessions, block) = library.recording(&e.setup.name)?;
        workloads.push(json!({"workload": e.setup.name, "engine": e.facts, "step_times": e.cost, "traffic": crate::replay::traffic(&sessions, block), "saved_setup": e.setup}));
    }
    let system = system(&a.source, a.margin)?;
    let copies: Vec<PathBuf> = (0..a.agents).map(|i| work.join(format!("agent-{}", i + 1))).collect();
    let head = run(Command::new("git").arg("-C").arg(&a.source).args(["rev-parse", "HEAD"])).map_err(anyhow::Error::msg)?;
    for copy in &copies {
        // A copy an earlier run left is brought to the commit this run edits.
        let git = if copy.exists() { Command::new("git").arg("-C").arg(copy).args(["checkout", "--force", "--detach"]).arg(head.trim()).output() } else { Command::new("git").arg("-C").arg(&a.source).args(["worktree", "add", "--detach"]).arg(copy).arg(head.trim()).output() }?;
        anyhow::ensure!(git.status.success(), "{}: {}", copy.display(), String::from_utf8_lossy(&git.stderr));
    }
    let mut tried: Vec<Value> = Vec::new();
    for round in 0..a.rounds {
        let prompt = |i: usize| {
            format!(
                "Target:\n{}\n\nWorkloads:\n{}\n\nBest score of the unedited engine on each workload, and the setup that got it:\n{}\n\nEdits tried so far and how each was judged:\n{}\n\nYou are agent {} of {}; the others see the same and answer at the same time.",
                serde_json::to_string_pretty(&target).unwrap_or_default(),
                serde_json::to_string_pretty(&workloads).unwrap_or_default(),
                serde_json::to_string_pretty(&ours).unwrap_or_default(),
                serde_json::to_string_pretty(&tried).unwrap_or_default(),
                i + 1,
                a.agents
            )
        };
        let calls = (0..a.agents).map(|i| crate::search::ask(&client, &a.model, system.clone(), prompt(i)));
        for (i, got) in futures_util::future::join_all(calls).await.into_iter().enumerate() {
            let by = format!("round {} agent {}", round + 1, i + 1);
            // A copy an earlier edit passed in is kept as it is.
            if tried.iter().any(|t| t["copy"] == json!(copies[i]) && t["judged"]["verdict"]["passed"].is_string()) {
                continue;
            }
            run(Command::new("git").arg("-C").arg(&copies[i]).args(["checkout", "--", "."])).map_err(anyhow::Error::msg)?;
            let text = match got {
                Ok(text) => text,
                Err(e) => {
                    eprintln!("{}", json!({"by": by, "error": format!("{e:#}")}));
                    continue;
                }
            };
            let judged = match edits(&text).and_then(|e| apply(&copies[i], &e)) {
                Ok(()) => judge(&copies[i], &a, &target).await?,
                Err(e) => json!({"verdict": {"stopped_at": "edit", "why": e}}),
            };
            eprintln!("{}", json!({"by": by, "verdict": judged["verdict"]}));
            tried.push(json!({"by": by, "copy": copies[i], "answer": text, "judged": judged}));
        }
    }
    let passed: Vec<&Value> = tried.iter().filter(|t| t["judged"]["verdict"]["passed"].is_string()).collect();
    println!("{}", serde_json::to_string_pretty(&json!({"tried": tried.len(), "passed": passed.iter().map(|t| json!({"by": t["by"], "copy": t["copy"], "verdict": t["judged"]["verdict"]})).collect::<Vec<_>>(), "all": tried}))?);
    Ok(())
}

pub fn run_candidate(a: CandidateArgs) -> anyhow::Result<()> {
    let target = Target::load(&a.target)?;
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    if a.agents > 0 {
        return runtime.block_on(agents(a, target));
    }
    println!("{}", serde_json::to_string_pretty(&runtime.block_on(judge(&a.source, &a, &target))?)?);
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    fn best(workload: &str, value: f64) -> Best {
        Best { workload: workload.into(), setup: "s".into(), score: Score { within: true, value, excess: 0.0, tokens_per_second: value, first_token_ms_p90: 1.0, token_gap_ms_p90: 1.0, requests: 1 } }
    }

    #[test]
    fn the_fixed_setups_prove_with_the_engines_own_answers() {
        let own = insystem_core::proof::prove(&Setup::default(), 0..50).unwrap().answers;
        for s in fixed() {
            assert_eq!(insystem_core::proof::prove(&s, 0..50).unwrap().answers, own, "{}", s.name);
        }
    }

    #[test]
    fn a_candidate_is_better_or_worse_only_past_the_margin() {
        let ours = [best("chat", 100.0), best("batch", 100.0), best("agents", 100.0), best("gone", 100.0)];
        let theirs = [best("chat", 103.0), best("batch", 101.0), best("agents", 97.0)];
        // A workload the candidate has no score for counts against it.
        assert_eq!(compare(&ours, &theirs, 0.02), (vec!["chat".to_string()], vec!["agents".to_string(), "gone".to_string()]));
    }

    #[test]
    fn an_answers_edits_replace_text_that_is_there_once_in_an_allowed_file() {
        let dir = std::env::temp_dir().join(format!("insystem-edits-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("crates/core/src")).unwrap();
        std::fs::write(dir.join("crates/core/src/kv.rs"), "let a = 1;\nlet b = 1;\n").unwrap();
        let answer = "I change a.\n```json\n{\"note\": \"n\", \"edits\": [{\"file\": \"crates/core/src/kv.rs\", \"old\": \"a = 1\", \"new\": \"a = 2\"}]}\n```";
        apply(&dir, &edits(answer).unwrap()).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("crates/core/src/kv.rs")).unwrap(), "let a = 2;\nlet b = 1;\n");
        let edit = |file: &str, old: &str| vec![Edit { file: file.into(), old: old.into(), new: "x".into() }];
        assert!(apply(&dir, &edit("crates/core/src/kv.rs", " = ")).unwrap_err().contains("2 times"));
        assert!(apply(&dir, &edit("crates/core/src/proof.rs", "a")).unwrap_err().contains("may change"));
        assert!(edits("no json here").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
