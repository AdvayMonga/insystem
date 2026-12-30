//! The setup library: for each kind of traffic an engine has met, the setup that serves it
//! best, with the recording it won on. A directory on a volume, so it outlives the engine:
//!
//! ```text
//! setups/NAME.json     the setup, its score, and the engine sizes and step times of its recording
//! setups/NAME.jsonl    the recording
//! current              the name of the setup in effect
//! recordings/T.jsonl   recent traffic kept for a search, with T.json beside it
//! measured/NAME.jsonl  the traffic a search's gate served under each setup it measured
//! search-wanted.json   written when the score fell and stayed down
//! swap-wanted.json     the saved setup an engine should be started with, written when it
//!                      would serve the traffic better and its layout is not the engine's
//! ```
//!
//! A setup added to the library replaces every saved setup it beats on that setup's own
//! recording, so the library holds one setup per kind of traffic and nothing else.

use std::path::{Path, PathBuf};

use insystem_core::profile::{bucket_rows, PROMPT_BUCKETS, PROMPT_DECODES};
use insystem_core::{Layout, Setup, WorkloadProfile};
use serde::{Deserialize, Serialize};

use crate::engine_thread::EngineFacts;
use crate::record::Recorded;
use crate::replay::{self, ReplayArgs, Session};
use crate::target::{Score, Target};

/// Step times measured on an engine, as `replay` takes them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Cost {
    /// Seconds of a step that only decodes, by its decode tokens: the mean of each size measured.
    pub decode_step: Vec<(usize, f64)>,
    /// Seconds a step's prompt tokens add to it, by how many they are: the mean of each size
    /// measured.
    #[serde(default)]
    pub prompt_step: Vec<(usize, f64)>,
    /// The drafts measured, as the workload profile counts them.
    #[serde(default)]
    pub draft_shapes: Vec<u64>,
}

impl Cost {
    /// The step times `window` measured, and `lifetime`'s for the step sizes it did not see.
    pub fn learned(window: &WorkloadProfile, lifetime: &WorkloadProfile) -> Self {
        let mean = |count: &[u64], seconds: &[f64], b: usize| (count.get(b).copied().unwrap_or(0) > 0).then(|| seconds[b] / count[b] as f64);
        let pure = |b: usize| mean(&window.pure_count, &window.pure_seconds, b).or_else(|| mean(&lifetime.pure_count, &lifetime.pure_seconds, b));
        // What the prompt tokens of bucket `t` added to their steps: the steps' time less that of
        // the decode tokens beside them.
        let prompt = |p: &WorkloadProfile, t: usize| {
            let (mut n, mut added, mut tokens) = (0u64, 0.0, 0u64);
            for d in 0..PROMPT_DECODES {
                let c = d * PROMPT_BUCKETS + t;
                let count = p.prompt_count.get(c).copied().unwrap_or(0);
                let base = if d == 0 { Some(0.0) } else { pure(d - 1) };
                if let (Some(base), true) = (base, count > 0) {
                    n += count;
                    added += p.prompt_seconds[c] - base * count as f64;
                    tokens += p.prompt_tokens[c];
                }
            }
            (n > 0).then(|| ((tokens as f64 / n as f64).round().max(1.0) as usize, (added / n as f64).max(0.0)))
        };
        let prompt_step = (0..PROMPT_BUCKETS).filter_map(|t| prompt(window, t).or_else(|| prompt(lifetime, t))).collect();
        let buckets = window.pure_count.len().max(lifetime.pure_count.len());
        let draft_shapes = [window, lifetime].into_iter().map(|p| &p.draft_shapes).find(|s| s.iter().any(|&n| n > 0)).cloned().unwrap_or_default();
        let mut cost = Cost { prompt_step, draft_shapes, ..Default::default() };
        // The mean decode tokens of the steps counted in a bucket, or the most it holds.
        let rows = |sum: &[u64], count: &[u64], b: usize| match sum.get(b) {
            Some(&s) if s > 0 => (s as f64 / count[b] as f64).round().max(1.0) as usize,
            _ => bucket_rows(b),
        };
        for b in 0..buckets {
            if let Some(t) = pure(b) {
                let p = if window.pure_count.get(b).copied().unwrap_or(0) > 0 { window } else { lifetime };
                cost.decode_step.push((rows(&p.pure_rows, &p.pure_count, b), t));
            }
        }
        cost
    }
}

/// The replay arguments of an engine with sizes `facts` and step times `cost`, started with
/// `layout`.
pub fn sim_args(facts: &EngineFacts, cost: &Cost, layout: &Layout) -> ReplayArgs {
    let facts = &facts.laid_out(layout);
    let mut a = ReplayArgs::defaults();
    a.max_num_seqs = facts.max_num_seqs;
    a.max_num_batched_tokens = facts.max_num_batched_tokens;
    a.max_model_len = facts.max_model_len;
    a.decode_reserve_tokens = facts.decode_reserve_tokens;
    a.kv_tokens = facts.kv_tokens;
    a.store_tokens = facts.store_tokens;
    a.disk_tokens = facts.disk_tokens;
    a.pipeline_depth = facts.pipeline_depth;
    a.cost.decode_sizes = facts.decode_sizes.clone();
    a.cost.decode_step = cost.decode_step.clone();
    a.cost.prompt_step = cost.prompt_step.clone();
    a.cost.draft_shapes = cost.draft_shapes.clone();
    a
}

/// The score `setup` gets on `sessions` replayed on an engine with sizes `facts` and step times
/// `cost` started with the setup's layout; none when nothing finished.
pub fn sim_score(sessions: &[Session], block_size: usize, facts: &EngineFacts, cost: &Cost, setup: &Setup, target: &Target) -> anyhow::Result<Option<Score>> {
    let r = replay::simulate(sessions, block_size, &sim_args(facts, cost, &setup.layout), setup)?;
    Ok((r.requests > 0).then(|| target.score(&r.measured())))
}

/// A saved setup and what its recording was measured on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub setup: Setup,
    /// Its score on its recording, where it was last measured.
    pub score: Option<Score>,
    pub facts: EngineFacts,
    pub cost: Cost,
}

#[derive(Clone, Debug)]
pub struct Library {
    dir: PathBuf,
}

fn file_name(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect()
}

impl Library {
    pub fn open(dir: &Path) -> anyhow::Result<Self> {
        std::fs::create_dir_all(dir.join("setups"))?;
        std::fs::create_dir_all(dir.join("recordings"))?;
        Ok(Self { dir: dir.to_path_buf() })
    }

    /// Keeps the traffic a gate served under the setup `name`.
    pub fn keep_measured(&self, name: &str, recording: &[Recorded], block_size: usize) -> anyhow::Result<()> {
        std::fs::create_dir_all(self.dir.join("measured"))?;
        crate::record::write(&self.dir.join("measured").join(format!("{}.jsonl", file_name(name))), recording, block_size)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The saved setups, by name.
    pub fn entries(&self) -> anyhow::Result<Vec<Entry>> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(self.dir.join("setups"))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
        paths.sort();
        paths.iter().map(|p| Ok(serde_json::from_str(&std::fs::read_to_string(p)?)?)).collect()
    }

    /// The recording `name` won on, and its block size.
    pub fn recording(&self, name: &str) -> anyhow::Result<(Vec<Session>, usize)> {
        replay::load(&self.dir.join("setups").join(format!("{}.jsonl", file_name(name))), 0, f64::INFINITY)
    }

    /// Saves `entry` with its `recording`, removing every saved setup it beats in a replay of
    /// that setup's own recording; when one of those was the current setup, `entry` becomes it.
    /// Returns the names removed.
    pub fn add(&self, entry: &Entry, recording: &[Recorded], target: &Target) -> anyhow::Result<Vec<String>> {
        anyhow::ensure!(!entry.setup.name.is_empty(), "a saved setup needs a name");
        let mut removed = Vec::new();
        for old in self.entries()? {
            if old.setup.name == entry.setup.name {
                continue;
            }
            let (sessions, block) = self.recording(&old.setup.name)?;
            let score = |setup: &Setup| sim_score(&sessions, block, &old.facts, &old.cost, setup, target);
            let (new, kept) = (score(&entry.setup)?, score(&old.setup)?);
            if let (Some(new), Some(kept)) = (new, kept) {
                if new.beats(&kept, 0.0) {
                    self.remove(&old.setup.name)?;
                    removed.push(old.setup.name);
                }
            }
        }
        let stem = self.dir.join("setups").join(file_name(&entry.setup.name));
        crate::record::write(&stem.with_extension("jsonl"), recording, entry.facts.block_size)?;
        // The entry appears whole: written beside its name, then renamed.
        let tmp = stem.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(entry)?)?;
        std::fs::rename(&tmp, stem.with_extension("json"))?;
        if self.current().is_some_and(|c| removed.contains(&c)) {
            self.set_current(&entry.setup.name)?;
        }
        Ok(removed)
    }

    pub fn remove(&self, name: &str) -> anyhow::Result<()> {
        let stem = self.dir.join("setups").join(file_name(name));
        std::fs::remove_file(stem.with_extension("json"))?;
        let _ = std::fs::remove_file(stem.with_extension("jsonl"));
        Ok(())
    }

    /// The name of the setup in effect, if one was noted.
    pub fn current(&self) -> Option<String> {
        std::fs::read_to_string(self.dir.join("current")).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
    }

    pub fn set_current(&self, name: &str) -> anyhow::Result<()> {
        Ok(std::fs::write(self.dir.join("current"), name)?)
    }

    /// Writes `setup` as the one an engine should be started with. Returns the file's path.
    pub fn want_swap(&self, setup: &Setup) -> anyhow::Result<PathBuf> {
        let path = self.dir.join("swap-wanted.json");
        std::fs::write(&path, serde_json::to_string_pretty(setup)?)?;
        Ok(path)
    }

    /// Keeps `recording` for a search, with the engine's sizes, step times and `note` beside
    /// it, and writes the flag that asks for one. Returns the recording's path.
    pub fn want_search(&self, recording: &[Recorded], facts: &EngineFacts, cost: &Cost, note: serde_json::Value) -> anyhow::Result<PathBuf> {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
        // Only the newest recordings are kept.
        let mut old: Vec<PathBuf> = std::fs::read_dir(self.dir.join("recordings"))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "jsonl")).collect();
        old.sort();
        for p in old.iter().rev().skip(KEPT_RECORDINGS - 1) {
            let _ = std::fs::remove_file(p);
            let _ = std::fs::remove_file(p.with_extension("json"));
        }
        let path = self.dir.join("recordings").join(format!("{t}.jsonl"));
        crate::record::write(&path, recording, facts.block_size)?;
        std::fs::write(path.with_extension("json"), serde_json::to_string_pretty(&Meta { facts: facts.clone(), cost: cost.clone() })?)?;
        std::fs::write(self.dir.join("search-wanted.json"), serde_json::to_string_pretty(&serde_json::json!({"recording": path, "unix_time": t, "note": note}))?)?;
        Ok(path)
    }
}

/// Recordings kept for searches.
const KEPT_RECORDINGS: usize = 4;

/// What a recording was measured on: the file beside it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Meta {
    pub facts: EngineFacts,
    pub cost: Cost,
}

#[cfg(test)]
mod tests {
    use super::*;
    use insystem_core::Values;

    fn recording(n: usize, every: f64) -> Vec<Recorded> {
        (0..n).map(|i| Recorded { t: i as f64 * every, out: 64, hash_ids: vec![i as u64; 4], tail: 3, greedy: true }).collect()
    }

    fn entry(name: &str, admit_every: usize) -> Entry {
        let facts = EngineFacts { max_num_seqs: 64, max_num_batched_tokens: 512, max_model_len: 4096, decode_reserve_tokens: 64, kv_tokens: 200_000, store_tokens: 0, disk_tokens: 0, block_size: 16, vocab_size: 1000, pipeline_depth: 1, kv_bytes_per_token: 0, decode_sizes: vec![] };
        let cost = Cost { decode_step: vec![(1, 0.002), (64, 0.008)], prompt_step: vec![(100, 0.012), (1000, 0.1)], draft_shapes: vec![] };
        Entry { setup: Setup { name: name.into(), values: Values { admit_every, ..Default::default() }, ..Default::default() }, score: None, facts, cost }
    }

    #[test]
    fn step_times_come_from_the_window_then_the_lifetime() {
        let (mut w, mut l) = (WorkloadProfile::new(), WorkloadProfile::new());
        w.record_shape(60, 0, 0.010);
        w.record_shape(60, 100, 0.030);
        l.record_shape(60, 0, 0.5);
        l.record_shape(3, 0, 0.004);
        l.record_shape(0, 1000, 0.1);
        l.record_shape(0, 20, 0.006);
        l.record_shape(0, 24, 0.008);
        let c = Cost::learned(&w, &l);
        assert_eq!(c.decode_step, vec![(3, 0.004), (60, 0.010)]);
        // Prompt tokens cost what they added to their steps, each size apart: 22 of them 7 ms,
        // 100 beside 60 decode tokens 20 ms, 1000 of them 100 ms.
        assert_eq!(c.prompt_step.iter().map(|s| s.0).collect::<Vec<_>>(), vec![22, 100, 1000]);
        for (got, want) in c.prompt_step.iter().zip([0.007, 0.020, 0.1]) {
            assert!((got.1 - want).abs() < 1e-12);
        }
    }

    #[test]
    fn the_traffic_a_gate_served_under_a_setup_is_kept_and_read_back() {
        let dir = std::env::temp_dir().join(format!("insystem-library-measured-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lib = Library::open(&dir).unwrap();
        lib.keep_measured("a b", &recording(3, 0.5), 16).unwrap();
        let (sessions, block) = replay::load(&dir.join("measured").join("a-b.jsonl"), 0, f64::INFINITY).unwrap();
        assert_eq!((sessions.len(), block, sessions[2].start), (3, 16, Some(1.0)));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_setup_replaces_the_ones_it_beats() {
        let dir = std::env::temp_dir().join(format!("insystem-library-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lib = Library::open(&dir).unwrap();
        let target = Target::default();
        // On this recording, admitting on every step scores higher than on every eighth.
        let steady = recording(600, 0.004);
        assert!(lib.add(&entry("gather", 8), &steady, &target).unwrap().is_empty());
        lib.set_current("gather").unwrap();
        assert_eq!(lib.add(&entry("plain", 1), &steady, &target).unwrap(), vec!["gather".to_string()]);
        assert_eq!(lib.current().as_deref(), Some("plain"));
        assert_eq!(lib.add(&entry("gather", 8), &steady, &target).unwrap(), Vec::<String>::new());
        let names: Vec<String> = lib.entries().unwrap().into_iter().map(|e| e.setup.name).collect();
        assert_eq!(names, ["gather", "plain"]);
        lib.set_current("gather").unwrap();
        assert_eq!(lib.current().as_deref(), Some("gather"));
        let path = lib.want_search(&steady[..10], &entry("x", 1).facts, &entry("x", 1).cost, serde_json::json!({}));
        assert_eq!(replay::load(&path.unwrap(), 0, 1.0).unwrap().0.len(), 10);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_setup_is_replayed_on_an_engine_of_its_layout() {
        let e = entry("a", 1);
        let layout = Layout { kv_tokens: Some(50_000), store_tokens: Some(8_000), max_num_seqs: Some(16), ..Default::default() };
        let args = sim_args(&e.facts, &e.cost, &layout);
        assert_eq!((args.kv_tokens, args.store_tokens, args.max_num_seqs, args.max_num_batched_tokens), (50_000, 8_000, 16, 512));
        assert_eq!(sim_args(&e.facts, &e.cost, &Layout::default()).kv_tokens, 200_000);
        assert!(Layout::default().fits(&e.facts.layout()) && !layout.fits(&e.facts.layout()));
    }
}
