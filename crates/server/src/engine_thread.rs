//! The engine runs on its own thread; HTTP handlers talk to it over channels.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc;

use insystem_core::{Engine, KvEvent, Request, RequestId, RequestOutput};
use insystem_kernels::KernelSet;
use insystem_runtime::CpuExecutor;
use tokio::sync::{mpsc as amp, oneshot};

pub enum Cmd {
    Add { req: Request, tx: amp::UnboundedSender<RequestOutput> },
    Abort(RequestId),
    SwapKernels { matmul: String, attention: String, tol: f32, reply: oneshot::Sender<Result<f32, String>> },
    Stats(oneshot::Sender<serde_json::Value>),
    /// KV events numbered above `after`.
    KvEvents { after: u64, reply: oneshot::Sender<serde_json::Value> },
    KvInfo(oneshot::Sender<serde_json::Value>),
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

pub fn spawn(mut engine: Engine<CpuExecutor>) -> mpsc::Sender<Cmd> {
    let (tx, rx) = mpsc::channel::<Cmd>();
    std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            let mut streams: HashMap<RequestId, amp::UnboundedSender<RequestOutput>> = HashMap::new();
            let mut log = EventLog { events: VecDeque::new(), next: 0 };
            loop {
                let mut cmds = Vec::new();
                if !engine.has_work() {
                    match rx.recv() {
                        Ok(c) => cmds.push(c),
                        Err(_) => return,
                    }
                }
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
                                    eprintln!("rejected request {id}: {e}");
                                    let _ = tx.send(RequestOutput { id, new_tokens: vec![], logprobs: vec![], finished: Some(insystem_core::FinishReason::Abort), num_prompt_tokens: 0, num_cached_tokens: 0 });
                                }
                            }
                        }
                        Cmd::Abort(id) => engine.abort(id),
                        Cmd::SwapKernels { matmul, attention, tol, reply } => {
                            let r = KernelSet::by_names(&matmul, &attention).and_then(|ks| engine.exec.swap_kernels(ks, tol).map_err(|e| e.to_string()));
                            let _ = reply.send(r);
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
                                "role": "prefill_and_decode",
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
                                "kv_cached_blocks": engine.sched.kv.num_cached(),
                                "kv_store_entries": engine.sched.store.lock().map(|s| s.len()).unwrap_or(0),
                                "inflight_steps": engine.sched.num_inflight(),
                                "kernels": {"matmul": engine.exec.kernels.matmul.name, "attention": engine.exec.kernels.attention.name},
                                "profile": engine.exec.profile.as_ref().map(|p| p.to_json()),
                            }));
                        }
                    }
                }
                if !engine.has_work() {
                    continue;
                }
                let stepped = engine.step();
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
                        eprintln!("engine step failed: {e:#}");
                        std::process::exit(1);
                    }
                }
            }
        })
        .expect("spawn engine thread");
    tx
}
