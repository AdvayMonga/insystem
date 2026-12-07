//! Step staging: page-locked host slots for a step's inputs and samples, the queue of steps on
//! the stream, and the decode graphs.

use std::time::Duration;

use anyhow::{ensure, Context};
use insystem_core::{BatchPlan, Sampled, StepResult};
use insystem_gpu::cudarc::driver::sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode};
use insystem_gpu::cudarc::driver::CudaEvent;
use insystem_gpu::{Graph, HostBuf};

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
}

/// GPU events around a profiled step.
pub(crate) struct Timing {
    phase: &'static str,
    start: CudaEvent,
    end: CudaEvent,
    /// One event before each op, when the step was op-timed; empty otherwise.
    marks: Vec<(String, CudaEvent)>,
}

/// Steps in flight at once; one more waits for the oldest.
pub(crate) const SLOTS: usize = 2;

/// One profiled step in this many has every op timed. It runs its ops as separate launches at
/// the size its graph was captured for, so it is left out of the whole-step times.
pub(crate) const OP_EVERY: u64 = 8;

/// Events that keep timestamps.
pub(crate) const TIMED: CUevent_flags = CUevent_flags::CU_EVENT_DEFAULT;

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
        let sizes = graph_sizes(max);
        self.stream.memcpy_htod(&vec![-1i32; self.max_tokens], &mut self.s.fill_src)?;
        for g in 0..self.groups.len() {
            self.stream.memcpy_htod(&vec![-1i32; self.max_tokens], &mut self.s.slots[g])?;
        }
        self.stream.memcpy_htod(&(0..max as i32).collect::<Vec<_>>(), &mut self.s.sample_rows.slice_mut(0..max))?;
        for &b in &sizes {
            self.forward(b, b)?;
            self.stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let captured = self.forward(b, b);
            let graph = self.stream.end_capture(CUgraphInstantiate_flags(0));
            captured?;
            let graph = graph?.with_context(|| format!("empty graph for batch {b}"))?;
            graph.upload()?;
            self.graphs.push((b, Graph(graph)));
        }
        self.stream.synchronize()?;
        Ok(())
    }

    /// Writes the step's inputs to staging slot `k`, padded to `t_run` tokens and `ns_run`
    /// sampled rows, and queues their copies to the GPU. Returns the top-logprob count of each
    /// sampled row.
    pub(crate) fn stage(&mut self, plan: &BatchPlan, k: usize, t_run: usize, ns_run: usize) -> anyhow::Result<Vec<u32>> {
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
        for q in &plan.seqs {
            for i in 0..q.q_len {
                tok_bt[(q.q_start + i) as usize] = q.bt_start as i32;
            }
            if let Some(sp) = q.sample {
                ensure!(sp.top_k == 0 && sp.top_p >= 1.0, "top-k and top-p sampling are not implemented on the CUDA executor");
                for r in 0..q.n_sample {
                    sampled.push(((q.q_start + q.q_len - q.n_sample + r) as i32, sp.temperature, sp.rng_seed, q.mask.as_deref(), sp.top_logprobs));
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
        let mut r_slots = Vec::new();
        let mut r_tables = Vec::new();
        for g in 0..self.groups.len() {
            r_slots.push(put(b, &mut at, plan.slot_mapping[g].iter().map(|&x| x as i32).chain(std::iter::repeat_n(-1, pad))));
            let t = &plan.block_tables[g];
            ensure!(t.len() <= self.s.tables[g].len(), "block tables exceed their buffer");
            r_tables.push(put(b, &mut at, t.iter().map(|&x| x as i32)));
        }
        let extra = ns_run - sampled.len();
        let r_rows = put(b, &mut at, sampled.iter().map(|s| s.0).chain((sampled.len()..ns_run).map(|r| r as i32)));
        let r_masked = put(b, &mut at, sampled.iter().map(|s| s.3.is_some() as i32).chain(std::iter::repeat_n(0, extra)));
        let r_temp = put(sl.f32s.host(), &mut 0, sampled.iter().map(|s| s.1).chain(std::iter::repeat_n(0.0, extra)));
        let r_seed = put(sl.u64s.host(), &mut 0, sampled.iter().map(|s| s.2).chain(std::iter::repeat_n(0, extra)));
        sl.i32s.to_device(st, r_ids, &mut self.s.token_ids)?;
        sl.i32s.to_device(st, r_fill, &mut self.s.fill_src)?;
        sl.i32s.to_device(st, r_pos, &mut self.s.positions)?;
        sl.i32s.to_device(st, r_bt, &mut self.s.tok_bt)?;
        for g in 0..self.groups.len() {
            sl.i32s.to_device(st, r_slots[g].clone(), &mut self.s.slots[g])?;
            sl.i32s.to_device(st, r_tables[g].clone(), &mut self.s.tables[g])?;
        }
        sl.i32s.to_device(st, r_rows, &mut self.s.sample_rows)?;
        sl.i32s.to_device(st, r_masked, &mut self.s.masked)?;
        sl.f32s.to_device(st, r_temp, &mut self.s.temperature)?;
        sl.u64s.to_device(st, r_seed, &mut self.s.seeds)?;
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
            sl.allow.to_device(st, 0..sampled.len() * words, &mut self.s.allow)?;
        }
        Ok(sampled.into_iter().map(|s| s.4).collect())
    }

    /// Queues `plan`: inputs, the forward pass (a graph replay for decode steps) and the copy of
    /// its samples back to the host.
    pub(crate) fn queue_step(&mut self, plan: BatchPlan, failed_loads: Vec<u64>) -> anyhow::Result<()> {
        let k = self.next_slot;
        self.next_slot = (k + 1) % SLOTS;
        let n = plan.num_tokens();
        let decode = n > 0 && plan.seqs.iter().all(|q| q.q_len == 1 && q.n_sample == 1);
        let graph = if decode { self.graphs.iter().position(|(b, _)| *b >= n) } else { None };
        let (t_run, ns_run) = match graph {
            Some(i) => (self.graphs[i].0, self.graphs[i].0),
            None => (n, plan.num_sampled()),
        };
        let mut top = Vec::new();
        let mut timing = None;
        if n > 0 {
            let timed = self.times.is_some();
            let op_timed = timed && self.steps_timed.is_multiple_of(OP_EVERY);
            self.steps_timed += u64::from(timed);
            let start = if timed { Some(self.stream.record_event(Some(TIMED))?) } else { None };
            let tops = self.stage(&plan, k, t_run, ns_run)?;
            if op_timed {
                self.marks = Some(Vec::new());
                let ran = self.forward(t_run, ns_run);
                let marks = self.marks.take().unwrap_or_default();
                ran?;
                let end = self.stream.record_event(Some(TIMED))?;
                timing = start.map(|start| Timing { phase: if decode { "decode" } else { "mixed" }, start, end, marks });
            } else {
                match graph {
                    Some(i) => self.graphs[i].1 .0.launch()?,
                    None => self.forward(t_run, ns_run)?,
                }
                if let Some(start) = start {
                    let end = self.stream.record_event(Some(TIMED))?;
                    timing = Some(Timing { phase: if decode { "decode" } else { "mixed" }, start, end, marks: Vec::new() });
                }
            }
            let ns = tops.len();
            if ns > 0 {
                let sl = &mut self.slots[k];
                sl.tokens.from_device(&self.stream, &self.s.tokens_out.slice(0..ns), 0)?;
                sl.logprobs.from_device(&self.stream, &self.s.logprobs_out.slice(0..ns), 0)?;
                self.last_sampled_step = Some(plan.step);
            }
            // Alternatives come from the row's logits, read now, before a later step reuses them.
            if tops.iter().any(|&k| k > 0) {
                let v = self.spec.vocab_size;
                let mut row = vec![0f32; v];
                for (i, &kk) in tops.iter().enumerate() {
                    top.push(if kk > 0 {
                        self.stream.memcpy_dtoh(&self.s.logits.slice(i * v..(i + 1) * v), &mut row)?;
                        insystem_core::plan::top_logprobs(&row, kk as usize)
                    } else {
                        Vec::new()
                    });
                }
            }
            self.slots[k].done = Some(self.stream.record_event(None)?);
        }
        self.queued.push_back(Queued { plan, slot: k, top, failed_loads, timing });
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
        if let (Some(t), Some(times)) = (&q.timing, self.times.as_mut()) {
            if t.marks.is_empty() {
                times.add_step(t.phase, ms(t.start.elapsed_ms(&t.end)?));
            } else {
                let ends = t.marks.iter().skip(1).map(|m| &m.1).chain([&t.end]);
                for ((label, a), b) in t.marks.iter().zip(ends) {
                    times.add(label, t.phase, ms(a.elapsed_ms(b)?));
                }
                times.add_op_step(t.phase, q.plan.num_tokens());
            }
        }
        let mut res = self.rows.finish(&q.plan, &sampled)?;
        res.failed_loads = q.failed_loads;
        Ok(res)
    }
}
