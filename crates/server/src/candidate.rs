//! `insystem candidate`: an edited copy of the engine's source against the setups.
//!
//! A source edit is taken further only if it beats what a setup can already do. The edit may
//! touch the files in `ALLOWED` alone: the scheduler, the cache and the policy. It is built,
//! proved (`insystem prove`, whose oracle and cases the edit cannot touch), and then scored by
//! `insystem score` on every workload in the library, each replayed in the simulator. The
//! running engine scores the same workloads under its best saved setup. The verdict says where
//! the edit was stopped, or on which workloads it is better.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use clap::Args;
use insystem_core::Setup;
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
    /// A git checkout of the engine with the edit in its working tree.
    #[arg(long)]
    pub source: PathBuf,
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

pub fn run_candidate(a: CandidateArgs) -> anyhow::Result<()> {
    let target = Target::load(&a.target)?;
    let mut stages = Vec::new();
    let mut stage = |name: &str, started: Instant, detail: Value| stages.push(json!({"stage": name, "seconds": started.elapsed().as_secs_f64(), "detail": detail}));
    let verdict = 'verdict: {
        let t = Instant::now();
        let files = changed(&a.source).map_err(anyhow::Error::msg)?;
        let outside: Vec<&String> = files.iter().filter(|f| !ALLOWED.contains(&f.as_str())).collect();
        stage("scope", t, json!({"changed": files, "outside": outside}));
        if files.is_empty() {
            break 'verdict json!({"stopped_at": "scope", "why": "the source differs in nothing"});
        }
        if !outside.is_empty() {
            break 'verdict json!({"stopped_at": "scope", "why": "it changes files this check cannot judge"});
        }

        let t = Instant::now();
        let built = run(Command::new("cargo").current_dir(&a.source).args(["build", "--release", "--locked", "--bin", "insystem"]));
        stage("build", t, json!(built.as_ref().err()));
        if built.is_err() {
            break 'verdict json!({"stopped_at": "build", "why": "it does not build"});
        }
        let bin = a.source.join("target/release/insystem");

        let t = Instant::now();
        let dir = std::env::temp_dir().join(format!("insystem-candidate-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let mut failed = None;
        let mut proved = Vec::new();
        for (i, setup) in std::iter::once(Setup::default()).chain(Library::open(&a.library)?.entries()?.into_iter().map(|e| e.setup)).enumerate() {
            let file = dir.join(format!("{i}.json"));
            std::fs::write(&file, serde_json::to_string(&setup)?)?;
            match run(Command::new(&bin).args(["prove", "--cases", &a.cases.to_string(), "--setup"]).arg(&file)) {
                Ok(out) => proved.push(serde_json::from_str::<Value>(out.trim()).unwrap_or(Value::Null)),
                Err(e) => {
                    failed = Some(json!({"setup": setup.name, "error": e}));
                    break;
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        stage("proof", t, json!({"proved": proved, "failed": failed}));
        if failed.is_some() {
            break 'verdict json!({"stopped_at": "proof", "why": "a request was answered wrongly, did not finish, or a block stayed held"});
        }

        let t = Instant::now();
        let ours = score(&a.library, &target)?;
        let theirs = run(Command::new(&bin).arg("score").arg("--library").arg(&a.library).arg("--target").arg(&a.target)).and_then(|out| serde_json::from_str::<Vec<Best>>(out.trim()).map_err(|e| e.to_string()));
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
        json!({"passed": "simulator", "better_on": better, "of": ours.len(), "next": "a trial on a real engine"})
    };
    println!("{}", serde_json::to_string_pretty(&json!({"verdict": verdict, "stages": stages}))?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn best(workload: &str, value: f64) -> Best {
        Best { workload: workload.into(), setup: "s".into(), score: Score { within: true, value, excess: 0.0, tokens_per_second: value, first_token_ms_p90: 1.0, token_gap_ms_p90: 1.0, requests: 1 } }
    }

    #[test]
    fn a_candidate_is_better_or_worse_only_past_the_margin() {
        let ours = [best("chat", 100.0), best("batch", 100.0), best("agents", 100.0), best("gone", 100.0)];
        let theirs = [best("chat", 103.0), best("batch", 101.0), best("agents", 97.0)];
        // A workload the candidate has no score for counts against it.
        assert_eq!(compare(&ours, &theirs, 0.02), (vec!["chat".to_string()], vec!["agents".to_string(), "gone".to_string()]));
    }
}
