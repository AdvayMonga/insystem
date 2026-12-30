//! The engine's own loop over its setup, run beside serving on two clocks.
//!
//! Every window it scores what the engine served against the target. Often: it replays the
//! window's requests under each saved setup with the window's own step times, and switches to
//! one that scores better than the current setup does in the same replay. The window after any
//! change of setup, its own or one posted to `/admin/setup`, is compared with the window before
//! it, and the change is undone when the score fell. Rarely: when the score has stayed below
//! the score the setup had when it was accepted, it keeps the recent traffic in the library and
//! writes the flag that asks for a search, at most once per `search_min_gap`.
//!
//! A saved setup whose layout is not the engine's is replayed as on an engine started with that
//! layout. The engine cannot switch to it: when it beats the current setup and every saved
//! setup the engine could switch to, the loop writes it to the library as the setup an engine
//! should be started with and runs the swap command, at most once per `search_min_gap`.
//!
//! A replay is acted on only when it puts the current setup on the same side of the limits as
//! the window just served did. A setup that was undone is not switched to again for
//! `search_min_gap`, or until its replay scores apart from the replay it was switched to on:
//! it failed on that traffic, and other traffic has not judged it.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use insystem_core::{Setup, WorkloadProfile};
use serde_json::{json, Value};

use crate::engine_thread::{EngineHandle, Window};
use crate::library::{sim_score, Cost, Library};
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
    /// Run when a setup of another layout is wanted, with its file's path in `INSYSTEM_SETUP`.
    pub swap_command: Option<String>,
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
    /// What the replay scored the new setup when the loop switched to it.
    claimed: Option<Score>,
}

/// A setup that was undone.
struct Rejected {
    setup: Setup,
    at: Instant,
    /// Its replayed score on the traffic it was switched to on.
    on: Option<Score>,
}

/// Whether one of two scores beats the other by more than the share `margin`.
fn apart(a: &Score, b: &Score, margin: f64) -> bool {
    a.beats(b, margin) || b.beats(a, margin)
}

/// The saved setup to switch to, with its replayed score: the best of `scores` after the
/// first, which is the current setup's, when it beats the current one by `margin`. None when
/// the replay puts the current setup on the other side of the limits from `live`. A rejected
/// setup is left out, and stops being rejected once its replay scores apart from the one it
/// was rejected on.
fn pick<'a>(live: &Score, scores: &'a [(Setup, Option<Score>)], rejected: &mut Vec<Rejected>, margin: f64) -> Option<(&'a Setup, Score)> {
    let now = |setup: &Setup| scores[1..].iter().find(|(s, _)| s == setup).and_then(|(_, score)| *score);
    rejected.retain(|r| match (r.on, now(&r.setup)) {
        (Some(on), Some(now)) => !apart(&on, &now, margin),
        _ => true,
    });
    let current = scores.first()?.1?;
    if current.within != live.within {
        return None;
    }
    let open = scores[1..].iter().filter(|(s, _)| !rejected.iter().any(|r| r.setup == *s));
    let best = open.filter_map(|(s, score)| score.map(|x| (s, x))).reduce(|a, b| if b.1.beats(&a.1, 0.0) { b } else { a })?;
    best.1.beats(&current, margin).then_some(best)
}

#[derive(Default)]
struct State {
    lifetime: Option<WorkloadProfile>,
    recent: VecDeque<Recorded>,
    seen_version: u64,
    /// The setup and score of the last window that had requests.
    last: Option<(Setup, Score)>,
    trial: Option<Trial>,
    rejected: Vec<Rejected>,
    /// The score the current setup had when it was accepted.
    reference: Option<Score>,
    low: u32,
    /// The arrival time the run of low windows starts at.
    low_since: f64,
    searched: Option<Instant>,
    swap_asked: Option<Instant>,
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
    swaps_wanted: u64,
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
    st.rejected.retain(|r| r.at.elapsed() < cfg.search_min_gap);
    let live = cfg.target.score(&w.measured);
    let mut did = "kept";
    let mut replayed = Vec::new();
    if changed {
        // The setup changed during this window; the next one is the first it has whole.
        if let Some((prev, before)) = st.last.clone() {
            st.trial = Some(Trial { prev, before, claimed: None });
        }
        did = "changed";
    } else if let Some(t) = st.trial.take() {
        if t.before.beats(&live, 0.0) {
            crate::log::info("setup undone", json!({"setup": w.setup.name, "before": t.before, "after": live, "back_to": t.prev.name}));
            apply(engine, st, t.prev.clone()).await?;
            st.rejected.push(Rejected { setup: w.setup.clone(), at: Instant::now(), on: t.claimed });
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
        let saved: Vec<Setup> = cfg.library.entries()?.into_iter().map(|e| e.setup).filter(|s| *s != w.setup).collect();
        let newest = st.recent.back().map_or(0.0, |r| r.t);
        let requests: Vec<Recorded> = st.recent.iter().filter(|r| r.t >= newest - REPLAY_WINDOWS * cfg.every.as_secs_f64()).cloned().collect();
        let (facts, current, target) = (w.facts.clone(), w.setup.clone(), cfg.target);
        let sim_cost = cost.clone();
        // The replays run off the serving threads.
        let scores = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<(Setup, Option<Score>)>> {
            let sessions = replay::recorded(&requests);
            std::iter::once(current).chain(saved).map(|s| Ok((s.clone(), sim_score(&sessions, facts.block_size, &facts, &sim_cost, &s, &target)?))).collect()
        })
        .await??;
        replayed = scores.iter().map(|(s, score)| json!({"setup": s.name, "score": score})).collect();
        // The setups this engine can switch to; the current one is the first.
        let open: Vec<(Setup, Option<Score>)> = scores.iter().filter(|(s, _)| s.layout.fits(&w.layout)).cloned().collect();
        match pick(&live, &open, &mut st.rejected, cfg.switch_margin) {
            Some((setup, score)) => match tokio::task::spawn_blocking({
                let setup = setup.clone();
                move || crate::proved(setup)
            })
            .await?
            {
                Ok(proved) => {
                    crate::log::info("setup switch", json!({"from": w.setup.name, "to": proved.name, "replayed_current": scores[0].1, "replayed_new": score, "live": live}));
                    apply(engine, st, proved).await?;
                    st.trial = Some(Trial { prev: w.setup.clone(), before: live, claimed: Some(score) });
                    st.counts.switches += 1;
                    did = "switched";
                }
                Err(why) => {
                    crate::log::info("setup refused", json!({"setup": setup.name, "why": why}));
                    st.rejected.push(Rejected { setup: setup.clone(), at: Instant::now(), on: Some(score) });
                    did = "refused";
                }
            },
            None => {
                let elsewhere = pick(&live, &scores, &mut st.rejected, cfg.switch_margin).filter(|(s, _)| !s.layout.fits(&w.layout));
                if let Some((setup, score)) = elsewhere.filter(|_| st.swap_asked.is_none_or(|t| t.elapsed() >= cfg.search_min_gap)) {
                    let path = cfg.library.want_swap(setup)?;
                    crate::log::info("swap wanted", json!({"setup": setup.name, "layout": setup.layout, "replayed_current": scores[0].1, "replayed_new": score, "live": live}));
                    launch(&cfg.swap_command, "swap command", &[("INSYSTEM_SETUP", &path), ("INSYSTEM_LIBRARY", &cfg.library.dir().to_path_buf())]);
                    st.swap_asked = Some(Instant::now());
                    st.counts.swaps_wanted += 1;
                    did = "swap wanted";
                }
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
                    launch(&cfg.search_command, "search command", &[("INSYSTEM_RECORDING", &path), ("INSYSTEM_LIBRARY", &cfg.library.dir().to_path_buf())]);
                    st.searched = Some(Instant::now());
                    st.low = 0;
                    st.counts.searches += 1;
                    did = "search wanted";
                }
            }
        }
    }
    st.last = Some((w.setup.clone(), live));
    Ok(json!({"counts": st.counts, "setup": w.setup, "live": live, "reference": st.reference, "low_windows": st.low, "replayed": replayed, "rejected": st.rejected.iter().map(|r| r.setup.name.as_str()).collect::<Vec<_>>(), "cost": cost, "did": did}))
}

/// Starts `command`, if there is one, with `env` set, and does not wait for it.
fn launch(command: &Option<String>, what: &str, env: &[(&str, &PathBuf)]) {
    let Some(cmd) = command else { return };
    let spawned = std::process::Command::new("sh").arg("-c").arg(cmd).envs(env.iter().map(|(k, v)| (k, v.as_os_str()))).stdin(std::process::Stdio::null()).spawn();
    match spawned {
        // Reaped when it ends, on a thread of its own.
        Ok(mut child) => drop(std::thread::spawn(move || child.wait())),
        Err(e) => crate::log::warn(what, json!({"error": e.to_string()})),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(within: bool, value: f64, excess: f64) -> Score {
        Score { within, value, excess, tokens_per_second: value, first_token_ms_p90: 0.0, token_gap_ms_p90: 0.0, requests: 1 }
    }

    fn named(name: &str) -> Setup {
        Setup { name: name.into(), ..Default::default() }
    }

    #[test]
    fn a_replay_that_misjudges_the_current_setup_is_not_acted_on() {
        let scores = vec![(named("now"), Some(score(false, 3.0, 4.0))), (named("other"), Some(score(false, 3.0, 2.9)))];
        // Served within the limits, replayed over them: no switch.
        assert!(pick(&score(true, 4.0, 0.0), &scores, &mut Vec::new(), 0.05).is_none());
        // Served over them too: the saved setup with the smaller excess is taken.
        assert_eq!(pick(&score(false, 3.0, 4.0), &scores, &mut Vec::new(), 0.05).unwrap().0.name, "other");
    }

    #[test]
    fn the_best_saved_setup_is_taken_when_it_beats_the_current_by_the_margin() {
        let live = score(true, 100.0, 0.0);
        let scores = vec![(named("now"), Some(score(true, 100.0, 0.0))), (named("a"), Some(score(true, 104.0, 0.0))), (named("b"), Some(score(true, 120.0, 0.0))), (named("c"), Some(score(true, 110.0, 0.0))), (named("d"), None)];
        assert_eq!(pick(&live, &scores, &mut Vec::new(), 0.05).unwrap().0.name, "b");
        assert!(pick(&live, &scores[..2], &mut Vec::new(), 0.05).is_none());
    }

    #[test]
    fn a_rejected_setup_is_tried_again_once_the_traffic_scores_it_apart() {
        let rejected = |on| vec![Rejected { setup: named("chat"), at: Instant::now(), on }];
        let live = score(true, 100.0, 0.0);
        // On the traffic it was rejected on, it stays out, whatever the replay says of it.
        let same = vec![(named("now"), Some(score(true, 100.0, 0.0))), (named("chat"), Some(score(true, 121.0, 0.0))), (named("third"), Some(score(true, 90.0, 0.0)))];
        let mut r = rejected(Some(score(true, 120.0, 0.0)));
        assert!(pick(&live, &same, &mut r, 0.05).is_none());
        assert_eq!(r.len(), 1);
        // Other traffic scores it apart: it is open again, and taken if it is the best there.
        let other = vec![(named("now"), Some(score(true, 100.0, 0.0))), (named("chat"), Some(score(true, 150.0, 0.0))), (named("third"), Some(score(true, 130.0, 0.0)))];
        assert_eq!(pick(&live, &other, &mut r, 0.05).unwrap().0.name, "chat");
        assert!(r.is_empty());
        // Rejected with no replay of its own, it stays out until its time is up.
        let mut r = rejected(None);
        assert_eq!(pick(&live, &other, &mut r, 0.05).unwrap().0.name, "third");
        assert_eq!(r.len(), 1);
    }
}
