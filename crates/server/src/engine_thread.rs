//! The engine runs on its own thread; HTTP handlers talk to it over channels.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use insystem_core::{Engine, ExportedBlock, KvEvent, Plan, Request, RequestId, RequestOutput, WorkloadProfile};
use insystem_kvkey::BlockHash;
use insystem_kernels::KernelSet;
use crate::device::Device;
use tokio::sync::{mpsc as amp, oneshot};

pub enum Cmd {
    Add { req: Request, tx: amp::UnboundedSender<RequestOutput> },
    Abort(RequestId),
    SwapKernels { matmul: String, attention: String, tol: f32, reply: oneshot::Sender<Result<f32, String>> },
    Stats(oneshot::Sender<serde_json::Value>),
    /// KV events numbered above `after`.
    KvEvents { after: u64, reply: oneshot::Sender<serde_json::Value> },
    KvInfo(oneshot::Sender<serde_json::Value>),
    GetPlan(oneshot::Sender<serde_json::Value>),
    SetPlan { plan: Plan, reply: oneshot::Sender<Result<Plan, String>> },
    /// A prompt's block hashes, and how many leading ones this engine holds.
    Held { prompt: Vec<u32>, salt: Option<String>, reply: oneshot::Sender<(Vec<BlockHash>, usize)> },
    /// The block store's entries for these hashes, up to the first it lacks.
    Export { hashes: Vec<BlockHash>, reply: oneshot::Sender<Vec<ExportedBlock>> },
    /// Blocks another engine exported, into the block store.
    Import(Vec<ExportedBlock>),
    /// Copies a mapped peer store's entries into the block store unindexed; replies whether
    /// this store can.
    CopyFrom { src: u64, slot_bytes: usize, entries: Vec<insystem_core::Located>, reply: oneshot::Sender<anyhow::Result<bool>> },
    /// Indexes the first `keep` copied entries and drops the rest.
    Commit { entries: Vec<insystem_core::Located>, keep: usize },
    /// Where the shared store holds these hashes' entries, up to the first it lacks.
    Locate { hashes: Vec<BlockHash>, reply: oneshot::Sender<Vec<insystem_core::Located>> },
}

/// Puts `next` into effect: its kernels, if it names any, only once they pass the probe check.
fn apply(engine: &mut Engine<Device>, current: &mut Plan, mut next: Plan) -> Result<Plan, String> {
    if next.matmul.is_some() || next.attention.is_some() {
        let cur = engine.exec.kernels();
        let name = |k: &Option<String>, field: &str| k.clone().or_else(|| cur.get(field).and_then(|v| v.as_str()).map(String::from)).unwrap_or_else(|| "auto".into());
        let ks = KernelSet::by_names(&name(&next.matmul, "matmul"), &name(&next.attention, "attention"))?;
        engine.exec.swap_kernels(ks, 1e-2).map_err(|e| e.to_string())?;
    }
    engine.sched.cfg.num_speculative_tokens = next.num_speculative_tokens;
    next.version = current.version + 1;
    crate::log::info("plan", serde_json::json!({"version": next.version, "num_speculative_tokens": next.num_speculative_tokens, "matmul": next.matmul, "attention": next.attention, "expected_decode_tok_s": next.expected.map(|e| e.0), "current_decode_tok_s": next.expected.map(|e| e.1)}));
    *current = next.clone();
    Ok(next)
}

/// The last `CAP` KV events, numbered from 1, for routers that poll.
struct EventLog {
    events: VecDeque<(u64, KvEvent)>,
    next: u64,
}

impl EventLog {
    const CAP: usize = 65536;

    fn push(&mut self, evs: Vec<KvEvent>) {
        for e in evs {
            self.next += 1;
            self.events.push_back((self.next, e));
            if self.events.len() > Self::CAP {
                self.events.pop_front();
            }
        }
    }

    /// Events after `after`. `reset` says some were already dropped: the reader must forget
    /// what it knows of this engine and rebuild from these.
    fn since(&self, after: u64) -> serde_json::Value {
        let oldest = self.events.front().map_or(self.next + 1, |e| e.0);
        let evs: Vec<_> = self.events.iter().filter(|e| e.0 > after).map(|(n, e)| serde_json::json!({"seq": n, "event": e})).collect();
        serde_json::json!({"events": evs, "last": self.next, "reset": after + 1 < oldest})
    }
}

/// When the engine thread last made progress, and whether it is waiting for work.
pub struct Heartbeat {
    start: Instant,
    /// Milliseconds after `start`.
    at_ms: AtomicU64,
    idle: AtomicBool,
}

impl Heartbeat {
    fn new() -> Self {
        Self { start: Instant::now(), at_ms: AtomicU64::new(0), idle: AtomicBool::new(true) }
    }

    fn beat(&self, idle: bool) {
        self.at_ms.store(self.start.elapsed().as_millis() as u64, Ordering::Relaxed);
        self.idle.store(idle, Ordering::Relaxed);
    }

    /// How long the thread has been busy without progress, if longer than `limit`.
    fn stalled(&self, now: Instant, limit: Duration) -> Option<Duration> {
        if self.idle.load(Ordering::Relaxed) {
            return None;
        }
        let since = now.saturating_duration_since(self.start + Duration::from_millis(self.at_ms.load(Ordering::Relaxed)));
        (since > limit).then_some(since)
    }
}

/// Exits the process when the engine thread has been busy for `limit` without finishing a step
/// or a command: a hung device or a deadlock, which only a restart clears.
fn watch(hb: Arc<Heartbeat>, limit: Duration) {
    let spawned = std::thread::Builder::new().name("watchdog".into()).spawn(move || loop {
        std::thread::sleep(Duration::from_secs(1));
        if let Some(t) = hb.stalled(Instant::now(), limit) {
            crate::log::error("engine stalled; exiting", serde_json::json!({"busy_s": t.as_secs_f64(), "limit_s": limit.as_secs_f64()}));
            std::process::exit(70);
        }
    });
    spawned.expect("spawn watchdog thread");
}

/// Runs `engine` on its own thread, fed by the returned sender. With `adapt`, every that often
/// it makes a plan from the workload measured since the last one, and applies it when it
/// differs. A panic on that thread, a failed step, or (with `stall_limit`) no progress for that
/// long while busy exits the process.
pub fn spawn(engine: Engine<Device>, adapt: Option<Duration>, stall_limit: Option<Duration>) -> mpsc::Sender<Cmd> {
    let (tx, rx) = mpsc::channel::<Cmd>();
    let hb = Arc::new(Heartbeat::new());
    if let Some(limit) = stall_limit {
        watch(hb.clone(), limit);
    }
    std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            let run = std::panic::AssertUnwindSafe(|| serve(engine, adapt, rx, &hb));
            if let Err(p) = std::panic::catch_unwind(run) {
                let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default();
                crate::log::error("engine thread panicked; exiting", serde_json::json!({"panic": msg}));
                std::process::exit(70);
            }
        })
        .expect("spawn engine thread");
    tx
}

fn serve(mut engine: Engine<Device>, adapt: Option<Duration>, rx: mpsc::Receiver<Cmd>, hb: &Heartbeat) {
    let mut streams: HashMap<RequestId, amp::UnboundedSender<RequestOutput>> = HashMap::new();
    let mut log = EventLog { events: VecDeque::new(), next: 0 };
    let mut plan = Plan { version: 0, num_speculative_tokens: engine.sched.cfg.num_speculative_tokens, matmul: None, attention: None, expected: None };
    let mut planned = Instant::now();
    loop {
        if adapt.is_some_and(|d| planned.elapsed() >= d) {
            planned = Instant::now();
            let next = insystem_core::profile::plan(&engine.sched.profile, plan.num_speculative_tokens);
            engine.sched.profile = WorkloadProfile::new();
            if next.num_speculative_tokens != plan.num_speculative_tokens {
                let _ = apply(&mut engine, &mut plan, next);
            }
        }
        let mut cmds = Vec::new();
        if !engine.has_work() {
            hb.beat(true);
            match rx.recv() {
                Ok(c) => cmds.push(c),
                Err(_) => return,
            }
        }
        hb.beat(false);
        while let Ok(c) = rx.try_recv() {
            cmds.push(c);
        }
        for c in cmds {
            match c {
                Cmd::Add { req, tx } => {
                    let id = req.id;
                    match engine.add_request(req) {
                        Ok(()) => {
                            streams.insert(id, tx);
                        }
                        Err(e) => {
                            crate::log::warn("rejected request", serde_json::json!({"id": id, "error": e.to_string()}));
                            let _ = tx.send(RequestOutput { id, new_tokens: vec![], logprobs: vec![], top_logprobs: vec![], finished: Some(insystem_core::FinishReason::Abort), num_prompt_tokens: 0, num_cached_tokens: 0 });
                        }
                    }
                }
                Cmd::Abort(id) => engine.abort(id),
            Cmd::Held { prompt, salt, reply } => {
                let hashes = engine.sched.prompt_hashes(&prompt, salt.as_deref());
                let held = engine.sched.held_prefix_len(&hashes);
                let _ = reply.send((hashes, held));
            }
            Cmd::Export { hashes, reply } => {
                let _ = reply.send(engine.export(&hashes));
            }
            Cmd::Import(blocks) => engine.import(blocks),
            Cmd::CopyFrom { src, slot_bytes, entries, reply } => {
                let _ = reply.send(insystem_core::Executor::store_copy_from(&mut engine.exec, src, slot_bytes, &entries));
            }
            Cmd::Commit { entries, keep } => engine.commit_copied(&entries, keep),
            Cmd::Locate { hashes, reply } => {
                let _ = reply.send(engine.locate(&hashes));
            }
                Cmd::SwapKernels { matmul, attention, tol, reply } => {
                    let r = KernelSet::by_names(&matmul, &attention).and_then(|ks| engine.exec.swap_kernels(ks, tol).map_err(|e| e.to_string()));
                    let _ = reply.send(r);
                }
                Cmd::GetPlan(reply) => {
                    let _ = reply.send(serde_json::json!({"plan": plan, "profile": engine.sched.profile, "adapt_every_s": adapt.map(|d| d.as_secs())}));
                }
                Cmd::SetPlan { plan: next, reply } => {
                    let _ = reply.send(apply(&mut engine, &mut plan, next));
                }
                Cmd::KvEvents { after, reply } => {
                    log.push(engine.take_events());
                    let _ = reply.send(log.since(after));
                }
                Cmd::KvInfo(reply) => {
                    let spec = insystem_core::Executor::cache_spec(&engine.exec);
                    let _ = reply.send(serde_json::json!({
                        "hash": "xxh3-128 chained, see insystem-kvkey",
                        "root": engine.sched.cfg.kv_root,
                        "block_size": spec.block_size,
                        "groups": spec.groups,
                        "store_blocks": spec.store_blocks,
                        "role": if engine.sched.cfg.save_finished { "prefill" } else { "prefill_and_decode" },
                        "fingerprint": spec.fingerprint,
                        "shared_store": insystem_core::Executor::shared_store(&engine.exec),
                    }));
                }
                Cmd::Stats(reply) => {
                    let s = &engine.stats;
                    let _ = reply.send(serde_json::json!({
                        "steps": s.steps,
                        "scheduled_tokens": s.scheduled_tokens,
                        "prefill_tokens": s.prefill_tokens,
                        "sampled_tokens": s.sampled_tokens,
                        "prompt_tokens": s.prompt_tokens,
                        "cached_prompt_tokens": s.cached_prompt_tokens,
                        "exec_seconds": s.exec_time.as_secs_f64(),
                        "sched_seconds": s.sched_time.as_secs_f64(),
                        "running": engine.sched.num_running(),
                        "waiting": engine.sched.num_waiting(),
                        "preemptions": engine.sched.num_preemptions,
                        "kv_free_blocks": engine.sched.kv.num_free(),
                        "kv_total_blocks": insystem_core::Executor::cache_spec(&engine.exec).groups.iter().map(|g| g.num_blocks).collect::<Vec<_>>(),
                        "spec_proposed": engine.sched.spec_proposed,
                        "spec_accepted": engine.sched.spec_accepted,
                        "plan": plan,
                        "kv_cached_blocks": engine.sched.kv.num_cached(),
                        "kv_store_entries": engine.sched.store.lock().map(|s| s.len()).unwrap_or(0),
                        "inflight_steps": engine.sched.num_inflight(),
                        "kernels": engine.exec.kernels(),
                        "profile": engine.exec.profile().map(|p| p.to_json()),
                    }));
                }
            }
        }
        if !engine.has_work() {
            continue;
        }
        let stepped = engine.step();
        hb.beat(false);
        log.push(engine.take_events());
        match stepped {
            Ok(outs) => {
                for o in outs {
                    let done = o.finished.is_some();
                    let id = o.id;
                    let gone = streams.get(&id).map(|s| s.send(o).is_err()).unwrap_or(true);
                    if done {
                        streams.remove(&id);
                    } else if gone {
                        streams.remove(&id);
                        engine.abort(id);
                    }
                }
            }
            Err(e) => {
                crate::log::error("engine step failed", serde_json::json!({"error": format!("{e:#}")}));
                std::process::exit(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stalled_only_when_busy_past_the_limit() {
        let hb = Heartbeat::new();
        let limit = Duration::from_secs(5);
        let later = hb.start + Duration::from_secs(10);
        assert_eq!(hb.stalled(later, limit), None, "idle");
        hb.beat(false);
        assert!(hb.stalled(Instant::now(), limit).is_none());
        assert!(hb.stalled(Instant::now() + Duration::from_secs(6), limit).is_some());
        hb.beat(true);
        assert!(hb.stalled(Instant::now() + Duration::from_secs(6), limit).is_none());
    }
}
