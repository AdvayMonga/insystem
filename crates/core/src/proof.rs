//! Proof by trial that the engine answers rightly under a setup.
//!
//! [`prove`] draws engines and traffic from seeds: small caches that force preemption and
//! eviction, a store with and without a disk tier, steps kept in flight, shared prefixes,
//! sampling, grammars, aborts and failed loads. Each case runs on the [`Oracle`], which fails a
//! step that reads KV another context wrote. Every request must then finish, within a bound of
//! steps, with the tokens it gets when the engine serves it alone, and the cache must end with
//! every block free.

use std::collections::HashMap;
use std::ops::Range;

use crate::engine::{Engine, EngineConfig};
use crate::kvcache::{GroupSpec, KvKind};
use crate::oracle::Oracle;
use crate::request::{Constraint, FinishReason, Grammar, Request, RequestId, SamplingParams};
use crate::setup::{Policy, Setup};
use crate::step::{CacheSpec, Executor, StepDelta, StepResult};

/// The token the oracle's model samples that ends a request.
const EOS: u32 = 12;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }

    /// A number in `lo..=hi`.
    fn among(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() % (hi - lo + 1) as u64) as usize
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.next().is_multiple_of(n)
    }
}

/// Allows tokens 10 and 11 for `left` samples, then only the end.
struct Few {
    left: usize,
}

impl Grammar for Few {
    fn allowed(&mut self) -> Vec<u32> {
        vec![if self.left > 0 { 1 << 10 | 1 << 11 } else { 1 << EOS }]
    }

    fn accept(&mut self, _token: u32) -> bool {
        self.left = self.left.saturating_sub(1);
        self.left == 0
    }
}

/// One request of a case: when it arrives, when it is aborted, and how to build it.
struct Planned {
    id: RequestId,
    arrives: u64,
    aborts: Option<u64>,
    prompt: Vec<u32>,
    params: SamplingParams,
    salt: Option<String>,
    grammar: Option<usize>,
}

impl Planned {
    fn request(&self) -> Request {
        Request { id: self.id, prompt: self.prompt.clone(), params: self.params.clone(), cache_salt: self.salt.clone(), constraint: self.grammar.map(|left| Constraint::new(Few { left })) }
    }
}

/// An engine and its traffic, drawn from a seed.
struct Case {
    spec: CacheSpec,
    cfg: EngineConfig,
    requests: Vec<Planned>,
    faults: u64,
}

impl Case {
    fn draw(seed: u64) -> Self {
        let mut r = Rng(seed);
        let block_size = [4, 8][r.among(0, 1)];
        let budget = [8, 16, 64][r.among(0, 2)];
        let window = r.one_in(3).then(|| [8, 16][r.among(0, 1)]);
        let least = window.map_or(0, |w: usize| (w + budget).div_ceil(block_size) + 1);
        let num_blocks = if r.one_in(2) { r.among(10, 40) } else { r.among(40, 160) }.max(least);
        let mut groups = vec![GroupSpec { kind: KvKind::Full, num_blocks }];
        groups.extend(window.map(|w| GroupSpec { kind: KvKind::Window(w), num_blocks }));
        let store_blocks = [0, 8, 64][r.among(0, 2)];
        let disk_blocks = if store_blocks > 0 { [0, 32][r.among(0, 1)] } else { 0 };
        let max_model_len = (num_blocks * block_size / 2).clamp(24, 256);
        let cfg = EngineConfig {
            max_num_seqs: r.among(1, 8),
            max_num_batched_tokens: budget,
            max_model_len,
            enable_prefix_caching: !r.one_in(8),
            eos_token_ids: vec![EOS],
            num_speculative_tokens: 0,
            pipeline_depth: r.among(1, 3),
            publish_kv_events: false,
            decode_reserve_tokens: [0, 2 * block_size][r.among(0, 1)],
            save_finished: store_blocks > 0 && r.one_in(2),
        };
        let bases: Vec<Vec<u32>> = (0..r.among(1, 3)).map(|_| (0..r.among(8, max_model_len - 8)).map(|_| r.among(1, 14) as u32).collect()).collect();
        let mut at = 0;
        let requests = (1..=r.among(3, 32) as u64)
            .map(|id| {
                at += r.among(0, 6) as u64 * r.among(0, 1) as u64;
                let base = &bases[r.among(0, bases.len() - 1)];
                let mut prompt = base[..r.among(1, base.len())].to_vec();
                prompt.extend((0..r.among(0, 12)).map(|_| r.among(1, 14) as u32));
                prompt.truncate(max_model_len - 2);
                Planned {
                    id,
                    arrives: at,
                    aborts: r.one_in(8).then(|| at + r.among(0, 40) as u64),
                    prompt,
                    params: SamplingParams {
                        temperature: if r.one_in(4) { 0.8 } else { 0.0 },
                        seed: r.one_in(2).then(|| r.next() % 100),
                        max_tokens: r.among(1, 24) as u32,
                        stop_token_ids: if r.one_in(6) { vec![10] } else { vec![] },
                        ignore_eos: !r.one_in(3),
                        ..Default::default()
                    },
                    salt: r.one_in(8).then(|| "other".to_string()),
                    grammar: r.one_in(6).then(|| r.among(1, 6)),
                }
            })
            .collect();
        Self { spec: CacheSpec { block_size, groups, store_blocks, disk_blocks, fingerprint: "proof".into() }, cfg, requests, faults: r.next() }
    }

    /// The tokens and the end of `p` served alone, by an engine with room for everything.
    fn alone(&self, p: &Planned) -> anyhow::Result<(Vec<u32>, Option<FinishReason>)> {
        let mut spec = self.spec.clone();
        for g in &mut spec.groups {
            g.num_blocks = self.cfg.max_model_len.div_ceil(spec.block_size) + self.cfg.max_model_len;
        }
        (spec.store_blocks, spec.disk_blocks) = (0, 0);
        let cfg = EngineConfig { max_num_seqs: 1, max_num_batched_tokens: self.cfg.max_model_len, pipeline_depth: 1, decode_reserve_tokens: 0, save_finished: false, ..self.cfg.clone() };
        let mut engine = Engine::new(cfg, Oracle::new(spec))?;
        engine.add_request(p.request())?;
        let mut out = (Vec::new(), None);
        while engine.has_work() {
            for o in engine.step()? {
                out.0.extend(o.new_tokens);
                out.1 = o.finished.or(out.1);
            }
        }
        Ok(out)
    }
}

/// An executor that changes each step before the executor behind it sees it.
pub struct Tampered<E, F> {
    pub exec: E,
    pub tamper: F,
}

impl<E: Executor, F: FnMut(&mut StepDelta)> Executor for Tampered<E, F> {
    fn cache_spec(&self) -> CacheSpec {
        self.exec.cache_spec()
    }

    fn submit(&mut self, mut delta: StepDelta) -> anyhow::Result<()> {
        (self.tamper)(&mut delta);
        self.exec.submit(delta)
    }

    fn wait(&mut self) -> anyhow::Result<StepResult> {
        self.exec.wait()
    }

    fn store(&self) -> Option<&dyn crate::BlockStore> {
        self.exec.store()
    }

    fn store_mut(&mut self) -> Option<&mut dyn crate::BlockStore> {
        self.exec.store_mut()
    }
}

/// What a proof covered.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct Proved {
    pub cases: u64,
    pub requests: u64,
    pub steps: u64,
    pub preemptions: u64,
    pub store_loads: u64,
    pub script_errors: u64,
    /// A digest of the tokens and end of every request no case aborts: the same under every
    /// setup an engine answers rightly under.
    pub answers: u64,
}

/// Runs the case of `seed` under `setup`, with each step passed through `tamper` on its way to
/// the oracle. An error says what went wrong and for which request.
pub fn prove_case(setup: &Setup, seed: u64, tamper: impl FnMut(&mut StepDelta)) -> Result<Proved, String> {
    let run = std::panic::AssertUnwindSafe(|| case(setup, seed, tamper).map_err(|e| format!("seed {seed}: {e:#}")));
    std::panic::catch_unwind(run).unwrap_or_else(|p| {
        let what = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
        Err(format!("seed {seed}: the engine panicked: {what}"))
    })
}

fn case(setup: &Setup, seed: u64, tamper: impl FnMut(&mut StepDelta)) -> anyhow::Result<Proved> {
    let c = Case::draw(seed);
    let mut oracle = Oracle::new(c.spec.clone());
    oracle.faults = Some(c.faults);
    oracle.max_rows = Some(c.cfg.max_num_seqs);
    let mut engine = Engine::new(c.cfg.clone(), Tampered { exec: oracle, tamper })?;
    engine.sched.set_policy(Policy::new(setup.clone()).map_err(anyhow::Error::msg)?);

    let tokens: usize = c.requests.iter().map(|p| p.prompt.len() + p.params.max_tokens as usize).sum();
    let limit = 1000 + 600 * c.requests.len() as u64 + 8 * tokens as u64;
    let mut got: HashMap<RequestId, (Vec<u32>, Option<FinishReason>)> = HashMap::new();
    let mut steps = 0u64;
    let mut pending = c.requests.iter().peekable();
    loop {
        while let Some(p) = pending.next_if(|p| p.arrives <= steps) {
            engine.add_request(p.request())?;
        }
        for p in c.requests.iter().filter(|p| p.aborts == Some(steps)) {
            engine.abort(p.id);
        }
        if pending.peek().is_none() && !engine.has_work() {
            break;
        }
        for o in engine.step()? {
            let g = got.entry(o.id).or_default();
            anyhow::ensure!(g.1.is_none(), "request {} answered after it finished", o.id);
            g.0.extend(o.new_tokens);
            g.1 = o.finished;
        }
        steps += 1;
        if steps > limit {
            let left: Vec<RequestId> = c.requests.iter().map(|p| p.id).filter(|id| got.get(id).is_none_or(|g| g.1.is_none())).collect();
            anyhow::bail!("requests {left:?} did not finish within {limit} steps");
        }
    }
    let mut answers = seed;
    for p in &c.requests {
        let (want, end) = c.alone(p)?;
        let (have, ended) = got.remove(&p.id).unwrap_or_default();
        if p.aborts.is_none() {
            answers = have.iter().fold(answers ^ p.id, |a, &t| Rng(a ^ t as u64).next());
            answers = Rng(answers ^ ended.map_or(0, |e| 1 + e as u64)).next();
        }
        if ended == Some(FinishReason::Abort) {
            anyhow::ensure!(p.aborts.is_some(), "request {} was aborted by the engine", p.id);
            anyhow::ensure!(want.starts_with(&have), "request {}: tokens {have:?} before its abort, alone {want:?}", p.id);
            continue;
        }
        anyhow::ensure!(have == want, "request {}: tokens {have:?}, alone {want:?}", p.id);
        anyhow::ensure!(ended == end, "request {}: ended {ended:?}, alone {end:?}", p.id);
    }
    let kv = &engine.sched.kv;
    anyhow::ensure!(kv.num_free() == kv.num_blocks(), "blocks still held after the last request: {:?} free of {:?}", kv.num_free(), kv.num_blocks());
    anyhow::ensure!(engine.sched.active_blocks() == 0 && engine.sched.num_waiting() + engine.sched.num_running() == 0, "sequences left after the last request");
    Ok(Proved {
        cases: 1,
        requests: c.requests.len() as u64,
        steps,
        preemptions: engine.sched.num_preemptions,
        store_loads: engine.sched.store_loads + engine.sched.disk_loads,
        script_errors: engine.sched.policy().errors,
        answers,
    })
}

/// Proves `setup` on the cases of `seeds`; the first failure ends it.
pub fn prove(setup: &Setup, seeds: Range<u64>) -> Result<Proved, String> {
    let mut all = Proved::default();
    for seed in seeds {
        let p = prove_case(setup, seed, |_| {})?;
        all.cases += 1;
        all.requests += p.requests;
        all.steps += p.steps;
        all.preemptions += p.preemptions;
        all.store_loads += p.store_loads;
        all.script_errors += p.script_errors;
        all.answers = all.answers.wrapping_add(p.answers);
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::setup::Values;

    fn scripted(script: &str) -> Setup {
        Setup { script: Some(script.into()), ..Default::default() }
    }

    #[test]
    fn the_engine_answers_rightly_under_its_own_setup() {
        let p = prove(&Setup::default(), 0..300).unwrap();
        // The cases reach what they are drawn for.
        assert!(p.preemptions > 0 && p.store_loads > 0, "{p:?}");
    }

    #[test]
    fn the_answers_are_the_same_under_every_setup() {
        let values = Values { drafts: 4, admit_every: 3, prompt_tokens: Some(8), step_tokens: Some(12), reserve_tokens: Some(0) };
        let own = prove(&Setup::default(), 0..100).unwrap();
        assert_eq!(prove(&Setup { values, ..Default::default() }, 0..100).unwrap().answers, own.answers);
        assert_ne!(prove(&Setup::default(), 0..99).unwrap().answers, own.answers);
    }

    #[test]
    fn it_answers_rightly_under_drafts_gathering_and_scripts() {
        let values = Values { drafts: 4, admit_every: 3, prompt_tokens: Some(8), step_tokens: Some(12), reserve_tokens: Some(0) };
        prove(&Setup { values, ..Default::default() }, 0..150).unwrap();
        let eager = "fn step(f) { #{admit: f.waiting, drafts: 6, reserve_tokens: 0} } fn rank(f, r) { -r.prompt_tokens } fn victim(f, r) { r.kv_tokens } fn keep(f, r, p) { #{rank: p.start_tokens - p.hits, save: 1 - p.in_store, discard: p.tokens % 2} }";
        let p = prove(&scripted(eager), 0..150).unwrap();
        assert_eq!(p.script_errors, 0, "{p:?}");
        // Answers out of range are bounded, a script that fails falls back, and the answers hold.
        prove(&scripted("fn step(f) { #{admit: -5, drafts: 99, step_tokens: 0, prompt_tokens: 0} }"), 0..60).unwrap();
        let p = prove(&scripted("fn step(f) { let i = 0; while i < f.waiting * 1000000 { i += 1; } #{admit: i} }"), 0..60).unwrap();
        assert!(p.script_errors > 0);
    }

    #[test]
    fn it_answers_rightly_under_plans_that_serve_and_plans_that_do_not() {
        let all = "let admit = []; for w in waiting { admit.push(#{id: w.id}); }";
        let plans = [
            // Decodes with drafts, then prompts, and admits everyone.
            format!("fn plan(f, running, waiting) {{ let run = []; for r in running {{ if r.ready > 0 && r.tokens_left <= 1 {{ run.push(#{{id: r.id, drafts: 2}}); }} }} for r in running {{ if r.ready > 0 && r.tokens_left > 1 {{ run.push(#{{id: r.id}}); }} }} {all} #{{run: run, admit: admit}} }}"),
            // Small chunks in reverse order, the shortest prompt admitted alone.
            "fn plan(f, running, waiting) { let run = []; for r in running { run.push(#{id: r.id, tokens: 3, drafts: 8}); } run.reverse(); let best = -1; let len = 1000000; for w in waiting { if w.prompt_tokens < len { len = w.prompt_tokens; best = w.id; } } #{run: run, admit: [#{id: best, tokens: 5}], reserve_tokens: 4} }".into(),
            // Gives no one work.
            "fn plan(f, running, waiting) { #{} }".into(),
            // Sends everyone back to wait every step and admits the last to arrive.
            format!("fn plan(f, running, waiting) {{ let pre = []; let run = []; for r in running {{ pre.push(r.id); run.push(#{{id: r.id}}); }} {all} admit.reverse(); #{{preempt: pre, run: run, admit: admit}} }}"),
            // Names requests that are not there, one twice, and never admits.
            "fn plan(f, running, waiting) { let run = [#{id: 999999, tokens: 5}]; if running.len() > 0 { let r = running[running.len() - 1]; run.push(#{id: r.id, tokens: 1000000, drafts: 1000000}); run.push(#{id: r.id}); } #{run: run, admit: [#{id: 424242}], preempt: [77, 77]} }".into(),
            // Never advances a prompt under way.
            "fn plan(f, running, waiting) { let run = []; for r in running { if r.tokens_left <= 1 { run.push(#{id: r.id}); } } #{run: run} }".into(),
        ];
        for plan in &plans {
            let p = prove(&scripted(plan), 0..100).unwrap();
            assert_eq!(p.script_errors, 0, "{plan}");
        }
        // One that fails under load gives those steps to the engine's own pass.
        let p = prove(&scripted(&format!("fn plan(f, running, waiting) {{ if running.len() > 2 {{ throw \"no\"; }} let run = []; for r in running {{ run.push(#{{id: r.id}}); }} {all} #{{run: run, admit: admit}} }}")), 0..100).unwrap();
        assert!(p.script_errors > 0);
    }

    #[test]
    fn it_answers_rightly_whatever_rank_the_cached_blocks_are_given() {
        for cache in [
            "fn cache(f, blocks) { let out = []; for b in blocks { out.push(#{id: b.id, rank: -b.start_tokens - b.hits * 100, discard: b.in_store}); } out }",
            "fn cache(f, blocks) { let out = [#{id: 100000, rank: 1}, #{id: 0, rank: 5}, #{id: 0, rank: -5}]; for b in blocks { out.push(#{id: b.id, discard: 1 - b.discard, rank: b.age_ms % 3}); } out }",
        ] {
            let p = prove(&scripted(cache), 0..150).unwrap();
            assert_eq!(p.script_errors, 0, "{cache}");
        }
    }

    #[test]
    fn cases_the_engine_once_failed_hold() {
        // Three steps in flight with a sequence left out of one; two requests that cannot fit together.
        for seed in [718, 13182] {
            prove_case(&Setup::default(), seed, |_| {}).unwrap();
        }
    }

    /// The seeds, of the first 80, on which `tamper` is caught.
    fn caught(tamper: fn(&mut StepDelta)) -> usize {
        (0..80).filter(|&seed| prove_case(&Setup::default(), seed, tamper).is_err()).count()
    }

    #[test]
    fn steps_that_would_answer_wrongly_are_caught() {
        // A prefix hit on a block of another context.
        let wrong_prefix = |d: &mut StepDelta| {
            for n in d.new_seqs.iter_mut().filter(|n| n.num_computed > 0) {
                n.blocks[0][0] ^= 1;
            }
        };
        // Two sequences given the same new block.
        let shared_block = |d: &mut StepDelta| {
            let first = d.seqs.iter().find_map(|s| s.new_blocks[0].first().copied());
            if let Some((b, s)) = first.zip(d.seqs.iter_mut().rfind(|s| !s.new_blocks[0].is_empty())) {
                s.new_blocks[0][0] = b;
            }
        };
        // A prefix found in the store and never loaded.
        let no_loads = |d: &mut StepDelta| d.loads.clear();
        // A finished sequence the executor is never told of.
        let never_finished = |d: &mut StepDelta| d.finished.clear();
        // A sequence that is never run again.
        let starved = |d: &mut StepDelta| d.seqs.retain(|s| s.id != 2);
        for (name, tamper) in [("wrong prefix", wrong_prefix as fn(&mut StepDelta)), ("shared block", shared_block), ("no loads", no_loads), ("never finished", never_finished), ("starved", starved)] {
            let n = caught(tamper);
            assert!(n >= 8, "{name}: caught on {n} of 80 seeds");
        }
    }
}
