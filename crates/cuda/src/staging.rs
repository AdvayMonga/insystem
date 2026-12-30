//! Step staging: page-locked host slots for a step's inputs and samples, the queue of steps on
//! the stream, and the decode graphs.

use std::time::Duration;

use anyhow::{ensure, Context};
use insystem_core::optimes::AbStep;
use insystem_core::{BatchPlan, Sampled, StepResult};
use insystem_gpu::cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use insystem_gpu::cudarc::driver::CudaEvent;
use insystem_gpu::{Graph, HostBuf};

use crate::plan::TIMED;
use crate::CudaExecutor;

/// Page-locked host memory for one step's inputs and samples.
pub(crate) struct Slot {
    pub(crate) i32s: HostBuf<i32>,
    pub(crate) f32s: HostBuf<f32>,
    pub(crate) u64s: HostBuf<u64>,
    pub(crate) allow: HostBuf<u32>,
    pub(crate) tokens: HostBuf<i32>,
    pub(crate) logprobs: HostBuf<f32>,
    /// Set when the slot's last step was queued; the slot is free once it completes.
    pub(crate) done: Option<CudaEvent>,
}

/// A step queued on the stream.
pub(crate) struct Queued {
    pub(crate) plan: BatchPlan,
    pub(crate) slot: usize,
    /// Rows sampled, and the top-logprob alternatives of each (read before `submit` returns).
    pub(crate) top: Vec<Vec<(u32, f32)>>,
    pub(crate) failed_loads: Vec<u64>,
    pub(crate) timing: Option<Timing>,
    /// The probed token's position, when the step was probed.
    pub(crate) probe: Option<usize>,
}

/// GPU events of a timed step.
pub(crate) enum Timing {
    /// The whole step.
    Step { phase: &'static str, start: CudaEvent, end: CudaEvent },
    /// Every op: an event before each and one at the end, held here or by the op graph `graph`.
    Ops { phase: &'static str, graph: Option<usize>, events: Vec<(String, CudaEvent)> },
    /// Four replays of the step, base, current, current, base, between five events.
    Ab { bucket: usize, decode: bool, events: [CudaEvent; 5] },
}

/// Steps in flight at once; one more waits for the oldest.
pub(crate) const SLOTS: usize = 2;

/// One profiled step in this many has every op timed, and is left out of the whole-step times.
pub(crate) const OP_EVERY: u64 = 8;

fn ms(d: f32) -> Duration {
    Duration::from_secs_f64(f64::from(d.max(0.0)) / 1e3)
}

/// Batch sizes decode graphs are captured for, up to `max`.
fn graph_sizes(max: usize) -> Vec<usize> {
    let mut v: Vec<usize> = [1, 2, 4, 8].into_iter().chain((16..=max).step_by(16)).filter(|&b| b <= max).collect();
    if v.last() != Some(&max) && max > 0 {
        v.push(max);
    }
    v
}

impl CudaExecutor {
    /// Captures one decode graph per batch size, each after an eager run of the same size, with
    /// inputs that write no KV.
    pub(crate) fn capture_graphs(&mut self) -> anyhow::Result<()> {
        let max = self.cfg.max_num_seqs.min(self.max_tokens);
        let sizes = match &self.cfg.decode_sizes {
            Some(v) => v.iter().copied().filter(|&b| (1..=max).contains(&b)).collect(),
            None => graph_sizes(max),
        };
        self.stream.memcpy_htod(&vec![-1i32; self.max_tokens], &mut self.io.fill_src)?;
        for g in 0..self.groups.len() {
            self.stream.memcpy_htod(&vec![-1i32; self.max_tokens], &mut self.io.slots[g])?;
        }
        self.stream.memcpy_htod(&(0..max as i32).collect::<Vec<_>>(), &mut self.io.sample_rows.slice_mut(0..max))?;
        let op_timed = self.times.is_some() && self.base.is_none();
        for &b in &sizes {
            let (graph, _) = self.capture(false, false, b)?;
            self.plan.graphs.push((b, graph));
            if op_timed {
                let timed = self.capture(false, true, b)?;
                self.plan.op_graphs.push(timed);
            }
            if self.base.is_some() {
                let (graph, _) = self.capture(true, false, b)?;
                self.base.as_mut().context("no base plan")?.graphs.push((b, graph));
            }
        }
        self.stream.synchronize()?;
        Ok(())
    }

    /// A decode graph of the base or current plan for batch size `b`, captured after an eager
    /// run of the same size; with `timed`, the graph also records the events returned.
    fn capture(&mut self, base: bool, timed: bool, b: usize) -> anyhow::Result<(Graph, Vec<(String, CudaEvent)>)> {
        self.forward(base, b, b)?;
        self.stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        if timed {
            self.marks.start(true);
        }
        let captured = self.forward(base, b, b);
        let st = std::sync::Arc::clone(&self.stream);
        let events = self.marks.finish(&st);
        let graph = self.stream.end_capture(CUgraphInstantiate_flags(0));
        captured?;
        let graph = graph?.with_context(|| format!("empty graph for batch {b}"))?;
        graph.upload()?;
        Ok((Graph(graph), events?))
    }

    /// Writes the step's inputs to staging slot `k`, padded to `t_run` tokens and `ns_run`
    /// sampled rows, and queues their copies to the GPU. Returns the top-logprob count of each
    /// sampled row, and the slot's ranges of the step's fill sources and of sources that fill nothing.
    pub(crate) fn stage(&mut self, plan: &BatchPlan, k: usize, t_run: usize, ns_run: usize) -> anyhow::Result<(Vec<u32>, [std::ops::Range<usize>; 2])> {
        fn put<T: Copy>(buf: &mut [T], at: &mut usize, vals: impl IntoIterator<Item = T>) -> std::ops::Range<usize> {
            let start = *at;
            for v in vals {
                buf[*at] = v;
                *at += 1;
            }
            start..*at
        }
        let n = plan.num_tokens();
        let pad = t_run - n;
        let mut tok_bt = vec![0i32; n];
        let mut sampled = Vec::new();
        let (mut short, mut long) = (Vec::new(), Vec::new());
        for q in &plan.seqs {
            if q.q_len < 8 { &mut short } else { &mut long }.extend(q.q_start as i32..(q.q_start + q.q_len) as i32);
            for i in 0..q.q_len {
                tok_bt[(q.q_start + i) as usize] = q.bt_start as i32;
            }
            if let Some(sp) = q.sample {
                for r in 0..q.n_sample {
                    sampled.push(((q.q_start + q.q_len - q.n_sample + r) as i32, sp.temperature, sp.rng_seed, q.mask.as_deref(), sp.top_logprobs, sp.top_k as i32, sp.top_p));
                }
            }
        }
        ensure!(sampled.len() <= ns_run && ns_run <= self.max_sampled, "{} sampled rows exceed {}", sampled.len(), self.max_sampled);
        let mut fill_src = vec![-1i32; n];
        for f in &plan.fills {
            ensure!(Some(f.step) == self.last_sampled_step, "step {} fills from step {}, the device holds step {:?}", plan.step, f.step, self.last_sampled_step);
            fill_src[f.token as usize] = f.row as i32;
        }
        if let Some(prev) = self.slots[k].done.take() {
            prev.synchronize()?;
        }
        let st = &self.stream;
        let sl = &mut self.slots[k];
        let b = sl.i32s.host();
        let mut at = 0;
        let r_ids = put(b, &mut at, plan.token_ids.iter().map(|&x| x as i32).chain(std::iter::repeat_n(0, pad)));
        let r_fill = put(b, &mut at, fill_src.into_iter().chain(std::iter::repeat_n(-1, pad)));
        let r_pos = put(b, &mut at, plan.positions.iter().map(|&x| x as i32).chain(std::iter::repeat_n(0, pad)));
        let r_bt = put(b, &mut at, tok_bt.into_iter().chain(std::iter::repeat_n(0, pad)));
        let r_nofill = put(b, &mut at, std::iter::repeat_n(-1, t_run));
        self.io.n_short = short.len() + pad;
        let r_sel = put(b, &mut at, short.into_iter().chain(n as i32..t_run as i32).chain(long));
        let mut r_slots = Vec::new();
        let mut r_tables = Vec::new();
        for g in 0..self.groups.len() {
            r_slots.push(put(b, &mut at, plan.slot_mapping[g].iter().map(|&x| x as i32).chain(std::iter::repeat_n(-1, pad))));
            let t = &plan.block_tables[g];
            ensure!(t.len() <= self.io.tables[g].len(), "block tables exceed their buffer");
            r_tables.push(put(b, &mut at, t.iter().map(|&x| x as i32)));
        }
        let extra = ns_run - sampled.len();
        let r_rows = put(b, &mut at, sampled.iter().map(|s| s.0).chain((sampled.len()..ns_run).map(|r| r as i32)));
        let r_masked = put(b, &mut at, sampled.iter().map(|s| s.3.is_some() as i32).chain(std::iter::repeat_n(0, extra)));
        let r_top_k = put(b, &mut at, sampled.iter().map(|s| s.5).chain(std::iter::repeat_n(0, extra)));
        let (f, mut f_at) = (sl.f32s.host(), 0);
        let r_temp = put(f, &mut f_at, sampled.iter().map(|s| s.1).chain(std::iter::repeat_n(0.0, extra)));
        let r_top_p = put(f, &mut f_at, sampled.iter().map(|s| s.6).chain(std::iter::repeat_n(1.0, extra)));
        let r_seed = put(sl.u64s.host(), &mut 0, sampled.iter().map(|s| s.2).chain(std::iter::repeat_n(0, extra)));
        sl.i32s.to_device(st, r_ids, &mut self.io.token_ids)?;
        sl.i32s.to_device(st, r_fill.clone(), &mut self.io.fill_src)?;
        sl.i32s.to_device(st, r_pos, &mut self.io.positions)?;
        sl.i32s.to_device(st, r_bt, &mut self.io.tok_bt)?;
        sl.i32s.to_device(st, r_sel, &mut self.io.sel)?;
        for g in 0..self.groups.len() {
            sl.i32s.to_device(st, r_slots[g].clone(), &mut self.io.slots[g])?;
            sl.i32s.to_device(st, r_tables[g].clone(), &mut self.io.tables[g])?;
        }
        sl.i32s.to_device(st, r_rows, &mut self.io.sample_rows)?;
        sl.i32s.to_device(st, r_masked, &mut self.io.masked)?;
        sl.i32s.to_device(st, r_top_k, &mut self.io.top_k)?;
        sl.f32s.to_device(st, r_temp, &mut self.io.temperature)?;
        sl.f32s.to_device(st, r_top_p, &mut self.io.top_p)?;
        sl.u64s.to_device(st, r_seed, &mut self.io.seeds)?;
        if sampled.iter().any(|s| s.3.is_some()) {
            let words = self.spec.vocab_size.div_ceil(32);
            let bits = sl.allow.host();
            for (r, s) in sampled.iter().enumerate() {
                let row = &mut bits[r * words..(r + 1) * words];
                row.fill(0);
                if let Some(a) = s.3 {
                    let n = a.len().min(words);
                    row[..n].copy_from_slice(&a[..n]);
                }
            }
            sl.allow.to_device(st, 0..sampled.len() * words, &mut self.io.allow)?;
        }
        Ok((sampled.into_iter().map(|s| s.4).collect(), [r_fill, r_nofill]))
    }

    /// Queues `plan`: inputs, the forward pass (a graph replay for decode steps) and the copy of
    /// its samples back to the host.
    pub(crate) fn queue_step(&mut self, plan: BatchPlan, failed_loads: Vec<u64>) -> anyhow::Result<()> {
        let k = self.next_slot;
        self.next_slot = (k + 1) % SLOTS;
        let n = plan.num_tokens();
        let decode = n > 0 && plan.seqs.iter().all(|q| q.q_len == 1 && q.n_sample == 1);
        let graph = if decode { self.plan.graphs.iter().position(|(b, _)| *b >= n) } else { None };
        // Probed steps run eagerly (at the graph's padded size, so the same kernels run) and
        // untimed, and never under a base plan.
        let has_kernel = self.base.is_none() && self.plan.pkg.get("attention_block_mass").is_ok();
        let probe = if n > 0 { self.probe.due(&plan, has_kernel) } else { None };
        let (t_run, ns_run) = match graph {
            Some(i) => (self.plan.graphs[i].0, self.plan.graphs[i].0),
            None => (n, plan.num_sampled()),
        };
        let mut top = Vec::new();
        let mut timing = None;
        if n > 0 {
            let (tops, fills) = self.stage(&plan, k, t_run, ns_run)?;
            let phase = if decode { "decode" } else { "mixed" };
            let event = |x: &Self| x.stream.record_event(Some(TIMED));
            // A/B replays: the first fills the input ids in place from the last step's samples,
            // which its own sampling then overwrites, so the others fill nothing. Each replay
            // copies its sources, so each is timed with the same copy.
            let fill = |x: &mut Self, i: usize| x.slots[k].i32s.to_device(&x.stream, fills[(i > 0) as usize].clone(), &mut x.io.fill_src);
            timing = match (&self.base, graph) {
                _ if probe.is_some() => {
                    let st = std::sync::Arc::clone(&self.stream);
                    self.probe.start(&st, probe.map_or(0, |p| p.0))?;
                    let ran = self.forward(false, t_run, ns_run);
                    self.probe.row = None;
                    ran?;
                    self.probe.queued(&st)?;
                    None
                }
                (Some(_), Some(i)) => {
                    let mut e = Vec::with_capacity(5);
                    for (r, base) in [true, false, false, true].into_iter().enumerate() {
                        e.push(event(self)?);
                        fill(self, r)?;
                        let plan = if base { self.base.as_ref().context("no base plan")? } else { &self.plan };
                        plan.graphs[i].1 .0.launch()?;
                    }
                    e.push(event(self)?);
                    Some(Timing::Ab { bucket: t_run, decode: true, events: e.try_into().ok().context("five events")? })
                }
                (Some(_), None) => {
                    let mut e = Vec::with_capacity(5);
                    for (r, base) in [true, false, false, true].into_iter().enumerate() {
                        e.push(event(self)?);
                        fill(self, r)?;
                        self.forward(base, t_run, ns_run)?;
                    }
                    e.push(event(self)?);
                    Some(Timing::Ab { bucket: t_run, decode: false, events: e.try_into().ok().context("five events")? })
                }
                (None, _) if self.times.is_none() => {
                    match graph {
                        Some(i) => self.plan.graphs[i].1 .0.launch()?,
                        None => self.forward(false, t_run, ns_run)?,
                    }
                    None
                }
                (None, _) => {
                    self.steps_timed += 1;
                    match (self.steps_timed % OP_EVERY == 1, graph) {
                        (true, Some(i)) => {
                            self.plan.op_graphs[i].0 .0.launch()?;
                            Some(Timing::Ops { phase, graph: Some(i), events: Vec::new() })
                        }
                        (true, None) => {
                            self.marks.start(false);
                            let ran = self.forward(false, t_run, ns_run);
                            let st = std::sync::Arc::clone(&self.stream);
                            let events = self.marks.finish(&st);
                            ran?;
                            Some(Timing::Ops { phase, graph: None, events: events? })
                        }
                        (false, _) => {
                            let start = event(self)?;
                            match graph {
                                Some(i) => self.plan.graphs[i].1 .0.launch()?,
                                None => self.forward(false, t_run, ns_run)?,
                            }
                            Some(Timing::Step { phase, start, end: event(self)? })
                        }
                    }
                }
            };
            let ns = tops.len();
            if ns > 0 {
                let sl = &mut self.slots[k];
                sl.tokens.from_device(&self.stream, &self.io.tokens_out.slice(0..ns), 0)?;
                sl.logprobs.from_device(&self.stream, &self.io.logprobs_out.slice(0..ns), 0)?;
                self.last_sampled_step = Some(plan.step);
            }
            // Alternatives come from the row's logits, read now, before a later step reuses them.
            if tops.iter().any(|&k| k > 0) {
                let v = self.spec.vocab_size;
                let mut row = vec![0f32; v];
                for (i, &kk) in tops.iter().enumerate() {
                    top.push(if kk > 0 {
                        self.stream.memcpy_dtoh(&self.io.logits.slice(i * v..(i + 1) * v), &mut row)?;
                        insystem_core::plan::top_logprobs(&row, kk as usize)
                    } else {
                        Vec::new()
                    });
                }
            }
            self.slots[k].done = Some(self.stream.record_event(None)?);
        }
        self.queued.push_back(Queued { plan, slot: k, top, failed_loads, timing, probe: probe.map(|p| p.1) });
        Ok(())
    }

    /// Waits for the oldest queued step and returns its result.
    pub(crate) fn finish_oldest(&mut self) -> anyhow::Result<StepResult> {
        let q = self.queued.pop_front().context("no step queued")?;
        let ns = q.plan.num_sampled();
        let mut sampled = Vec::with_capacity(ns);
        if ns > 0 {
            let sl = &mut self.slots[q.slot];
            if let Some(e) = &sl.done {
                e.synchronize()?;
            }
            for i in 0..ns {
                sampled.push(Sampled { token: sl.tokens.view()[i] as u32, logprob: sl.logprobs.view()[i], top: q.top.get(i).cloned().unwrap_or_default() });
            }
        }
        if let Some(pos) = q.probe {
            if let Some(e) = &self.slots[q.slot].done {
                e.synchronize()?;
            }
            self.probe.finish(&mut self.attention, &self.spec, pos, self.cfg.block_size);
        }
        if let (Some(t), Some(times)) = (&q.timing, self.times.as_mut()) {
            match t {
                Timing::Step { phase, start, end } => times.add_step(phase, ms(start.elapsed_ms(end)?)),
                Timing::Ops { phase, graph, events } => {
                    let events = match graph {
                        Some(i) => &self.plan.op_graphs[*i].1,
                        None => events,
                    };
                    for w in events.windows(2) {
                        times.add(&w[0].0, phase, ms(w[0].1.elapsed_ms(&w[1].1)?));
                    }
                    times.add_op_step(phase, q.plan.num_tokens());
                }
                Timing::Ab { bucket, decode, events: e } => {
                    let d = |i: usize| -> anyhow::Result<f64> { Ok(f64::from(e[i].elapsed_ms(&e[i + 1])?)) };
                    times.ab.push(AbStep { bucket: *bucket, rows: q.plan.num_tokens(), decode: *decode, a: [d(0)?, d(3)?], b: [d(1)?, d(2)?] });
                }
            }
        }
        let mut res = self.rows.finish(&q.plan, &sampled)?;
        res.failed_loads = q.failed_loads;
        Ok(res)
    }
}
