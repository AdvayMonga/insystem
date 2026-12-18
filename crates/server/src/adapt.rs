//! The engine's own loop over its setup, run beside serving on two clocks.
//!
//! Every window it scores what the engine served against the target. Often: it replays the
//! window's requests under each saved setup with the window's own step times, and switches to
//! one that scores better than the current setup does in the same replay. The window after any
//! change of setup, its own or one posted to `/admin/setup`, is compared with the window before
//! it, and the change is undone when the score fell. Rarely: when the score has stayed below
//! the score the setup had when it was accepted, it keeps the recent traffic in the library and
//! writes the flag that asks for a search, at most once per `search_min_gap`. A setup that was
//! undone is not switched to again for that long.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use insystem_core::{Setup, WorkloadProfile};
use serde_json::{json, Value};

use crate::engine_thread::{EngineHandle, Window};
use crate::library::{sim_args, sim_score, Cost, Library};
use crate::record::Recorded;
use crate::replay;
use crate::target::{Score, Target};

#[derive(Clone, Debug)]
pub struct AdaptConfig {
    pub every: Duration,
    pub target: Target,
    pub library: Library,
    /// Share by which a saved setup must beat the current one in replay to be switched to.
    pub switch_margin: f64,
    /// Share by which the score must be below its reference for a window to count as low, the
    /// low windows in a row that ask for a search, and the least time between two searches.
    pub search_drop: f64,
    pub search_after: u32,
    pub search_min_gap: Duration,
    /// Run when a search is asked for, with the recording's path in `INSYSTEM_RECORDING`.
    pub search_command: Option<String>,
    /// Seconds of recent requests kept for a search.
    pub keep: Duration,
}

/// Windows of recent requests a replay runs, so that few of them are cut off at its ends.
const REPLAY_WINDOWS: f64 = 3.0;
/// Most recent requests kept for a search.
const KEEP_REQUESTS: usize = 50_000;
/// Most block hashes those requests hold together.
const KEEP_IDS: usize = 4_000_000;

/// A change of setup waiting for its first whole window.
struct Trial {
    prev: Setup,
    before: Score,
}

#[derive(Default)]
struct State {
    lifetime: Option<WorkloadProfile>,
    recent: VecDeque<Recorded>,
    seen_version: u64,
    /// The setup and score of the last window that had requests.
    last: Option<(Setup, Score)>,
    trial: Option<Trial>,
    /// Setups undone, and when.
    rejected: Vec<(Setup, Instant)>,
    /// The score the current setup had when it was accepted.
    reference: Option<Score>,
    low: u32,
    /// The arrival time the run of low windows starts at.
    low_since: f64,
    searched: Option<Instant>,
    /// Set when the loop itself applied a setup in the last step.
    applied: bool,
    counts: Counts,
}

#[derive(Clone, Copy, Default, serde::Serialize)]
struct Counts {
    windows: u64,
    switches: u64,
    undone: u64,
    searches: u64,
}

/// What the loop last saw and did, for `/admin/adapt`.
pub type Status = Arc<Mutex<Value>>;

/// Runs the loop until the engine stops.
pub async fn run(engine: EngineHandle, cfg: AdaptConfig, status: Status) {
    let mut st = State::default();
    let mut tick = tokio::time::interval(cfg.every);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    tick.tick().await;
    loop {
        tick.tick().await;
        let Ok(w) = engine.window().await else { return };
        let version = st.seen_version;
        match step(&engine, &cfg, &mut st, w).await {
            Ok(report) => *status.lock().expect("status lock") = report,
            Err(e) => crate::log::warn("adapt", json!({"error": format!("{e:#}")})),
        }
        if st.seen_version != version && st.applied {
            // The loop changed the setup: the next window starts now, whole under the new one.
            st.applied = false;
            if engine.window().await.is_err() {
                return;
            }
            tick.reset();
        }
    }
}

async fn apply(engine: &EngineHandle, st: &mut State, setup: Setup) -> anyhow::Result<()> {
    let version = engine.set_setup(setup).await.map_err(|_| anyhow::anyhow!("engine stopped"))?.map_err(anyhow::Error::msg)?;
    st.seen_version = version;
    st.applied = true;
    Ok(())
}

async fn step(engine: &EngineHandle, cfg: &AdaptConfig, st: &mut State, w: Window) -> anyhow::Result<Value> {
    st.counts.windows += 1;
    let lifetime = st.lifetime.get_or_insert_with(WorkloadProfile::new);
    lifetime.add(&w.profile);
    let cost = Cost::learned(&w.profile, lifetime);
    let horizon = w.requests.iter().map(|r| r.t).fold(0.0, f64::max) - cfg.keep.as_secs_f64();
    st.recent.extend(w.requests.iter().cloned());
    let mut ids: usize = st.recent.iter().map(|r| r.hash_ids.len()).sum();
    while st.recent.len() > KEEP_REQUESTS || ids > KEEP_IDS || st.recent.front().is_some_and(|r| r.t < horizon) {
        ids -= st.recent.pop_front().map_or(0, |r| r.hash_ids.len());
    }
    if w.measured.requests == 0 {
        return Ok(json!({"counts": st.counts, "setup": w.setup, "idle": true}));
    }
    let changed = w.version != st.seen_version;
    st.seen_version = w.version;
    st.rejected.retain(|(_, at)| at.elapsed() < cfg.search_min_gap);
    let live = cfg.target.score(&w.measured);
    let mut did = "kept";
    let mut replayed = Vec::new();
    if changed {
        // The setup changed during this window; the next one is the first it has whole.
        if let Some((prev, before)) = st.last.clone() {
            st.trial = Some(Trial { prev, before });
        }
        did = "changed";
    } else if let Some(t) = st.trial.take() {
        if t.before.beats(&live, 0.0) {
            crate::log::info("setup undone", json!({"setup": w.setup.name, "before": t.before, "after": live, "back_to": t.prev.name}));
            apply(engine, st, t.prev.clone()).await?;
            st.rejected.push((w.setup.clone(), Instant::now()));
            st.counts.undone += 1;
            st.last = Some((t.prev, t.before));
            return Ok(json!({"counts": st.counts, "setup": st.last.as_ref().map(|l| &l.0), "live": live, "did": "undone"}));
        }
        if !w.setup.name.is_empty() && cfg.library.entries().unwrap_or_default().iter().any(|e| e.setup.name == w.setup.name) {
            cfg.library.set_current(&w.setup.name)?;
        }
        st.reference = Some(live);
        st.low = 0;
        did = "accepted";
    } else {
        let saved: Vec<Setup> = cfg.library.entries()?.into_iter().map(|e| e.setup).filter(|s| *s != w.setup && !st.rejected.iter().any(|(r, _)| r == s)).collect();
        let newest = st.recent.back().map_or(0.0, |r| r.t);
        let requests: Vec<Recorded> = st.recent.iter().filter(|r| r.t >= newest - REPLAY_WINDOWS * cfg.every.as_secs_f64()).cloned().collect();
        let (facts, current, target) = (w.facts, w.setup.clone(), cfg.target);
        let sim_cost = cost.clone();
        // The replays run off the serving threads.
        let scores = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<(Setup, Option<Score>)>> {
            let sessions = replay::recorded(&requests);
            let args = sim_args(&facts, &sim_cost);
            std::iter::once(current).chain(saved).map(|s| Ok((s.clone(), sim_score(&sessions, facts.block_size, &args, &s, &target)?))).collect()
        })
        .await??;
        replayed = scores.iter().map(|(s, score)| json!({"setup": s.name, "score": score})).collect();
        let current = scores[0].1;
        let best = scores[1..].iter().filter_map(|(s, score)| score.map(|x| (s, x))).reduce(|a, b| if b.1.beats(&a.1, 0.0) { b } else { a });
        match (current, best) {
            (Some(cur), Some((setup, score))) if score.beats(&cur, cfg.switch_margin) => {
                crate::log::info("setup switch", json!({"from": w.setup.name, "to": setup.name, "replayed_current": cur, "replayed_new": score, "live": live}));
                apply(engine, st, setup.clone()).await?;
                st.trial = Some(Trial { prev: w.setup.clone(), before: live });
                st.counts.switches += 1;
                did = "switched";
            }
            _ => {
                let reference = *st.reference.get_or_insert(live);
                let is_low = reference.beats(&live, cfg.search_drop);
                if is_low && st.low == 0 {
                    st.low_since = w.requests.iter().map(|r| r.t).fold(f64::INFINITY, f64::min);
                }
                st.low = if is_low { st.low + 1 } else { 0 };
                if st.low >= cfg.search_after && st.searched.is_none_or(|t| t.elapsed() >= cfg.search_min_gap) {
                    // The traffic of the low windows alone.
                    let recent: Vec<Recorded> = st.recent.iter().filter(|r| r.t >= st.low_since).cloned().collect();
                    let (library, facts, kept, note) = (cfg.library.clone(), w.facts, cost.clone(), json!({"setup": w.setup, "score": live, "reference": reference, "target": cfg.target}));
                    let path = tokio::task::spawn_blocking(move || library.want_search(&recent, &facts, &kept, note)).await??;
                    crate::log::info("search wanted", json!({"recording": path, "score": live, "reference": reference}));
                    launch(cfg, &path);
                    st.searched = Some(Instant::now());
                    st.low = 0;
                    st.counts.searches += 1;
                    did = "search wanted";
                }
            }
        }
    }
    st.last = Some((w.setup.clone(), live));
    Ok(json!({"counts": st.counts, "setup": w.setup, "live": live, "reference": st.reference, "low_windows": st.low, "replayed": replayed, "cost": cost, "did": did}))
}

fn launch(cfg: &AdaptConfig, recording: &PathBuf) {
    let Some(cmd) = &cfg.search_command else { return };
    let spawned = std::process::Command::new("sh").arg("-c").arg(cmd).env("INSYSTEM_RECORDING", recording).env("INSYSTEM_LIBRARY", cfg.library.dir()).stdin(std::process::Stdio::null()).spawn();
    if let Err(e) = spawned {
        crate::log::warn("search command", json!({"error": e.to_string()}));
    }
}
