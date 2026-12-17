//! Attention probes: every `EVERY` steps one sequence's last token runs `attention_block_mass`
//! in every layer of an eager forward pass; its per-block mass is read back when the step finishes.

use std::sync::Arc;

use insystem_core::attnstats::AttnStats;
use insystem_core::BatchPlan;
use insystem_gpu::cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use insystem_gpu::HostBuf;
use insystem_model::ModelSpec;

/// Steps per attention probe.
const EVERY: u64 = 64;

pub(crate) struct Probe {
    /// Per layer, `max_blocks` slots of mass by KV block of the sequence.
    pub(crate) mass: CudaSlice<f32>,
    /// Per layer, the mass on learned sinks.
    pub(crate) sink: CudaSlice<f32>,
    pub(crate) max_blocks: usize,
    /// The token row the forward pass being queued probes.
    pub(crate) row: Option<i32>,
    host: HostBuf<f32>,
    steps: u64,
    /// A probed step is in flight; one at a time.
    pending: bool,
}

impl Probe {
    pub(crate) fn new(ctx: &Arc<CudaContext>, st: &Arc<CudaStream>, layers: usize, max_blocks: usize) -> anyhow::Result<Self> {
        Ok(Self { mass: st.alloc_zeros(layers * max_blocks)?, sink: st.alloc_zeros(layers)?, max_blocks, row: None, host: HostBuf::new(ctx, layers * (max_blocks + 1))?, steps: 0, pending: false })
    }

    /// The row and position this step probes, if it is due one: a sequence's last token, the
    /// sequence taken in turn.
    pub(crate) fn due(&mut self, plan: &BatchPlan, has_kernel: bool) -> Option<(i32, usize)> {
        let seqs: Vec<_> = plan.seqs.iter().filter(|q| q.q_len > 0).collect();
        if seqs.is_empty() || !has_kernel {
            return None;
        }
        let n = self.steps;
        self.steps += 1;
        if self.pending || !n.is_multiple_of(EVERY) {
            return None;
        }
        let q = seqs[(n / EVERY) as usize % seqs.len()];
        let row = q.q_start + q.q_len - 1;
        Some((row as i32, plan.positions[row as usize] as usize))
    }

    /// Before the probed pass: clears the sums and names the row.
    pub(crate) fn start(&mut self, st: &Arc<CudaStream>, row: i32) -> anyhow::Result<()> {
        st.memset_zeros(&mut self.mass)?;
        st.memset_zeros(&mut self.sink)?;
        self.row = Some(row);
        Ok(())
    }

    /// After the probed pass: queues the sums' copy to the host.
    pub(crate) fn queued(&mut self, st: &CudaStream) -> anyhow::Result<()> {
        self.row = None;
        let at = self.mass.len();
        self.host.from_device(st, &self.mass, 0)?;
        self.host.from_device(st, &self.sink, at)?;
        self.pending = true;
        Ok(())
    }

    /// Once the probed step is done: records each layer's mass, from the block its window starts in.
    pub(crate) fn finish(&mut self, stats: &mut AttnStats, spec: &ModelSpec, pos: usize, bs: usize) {
        self.pending = false;
        let v = self.host.view();
        let layers = spec.layers.len();
        for (l, layer) in spec.layers.iter().enumerate() {
            let w = layer.attn.sliding_window;
            let first = w.map_or(0, |w| (pos + 1).saturating_sub(w)) / bs;
            let mass = &v[l * self.max_blocks + first..=l * self.max_blocks + pos / bs];
            stats.record(w.is_some(), first, mass, v[layers * self.max_blocks + l], pos, bs);
        }
    }
}
