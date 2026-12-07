//! A plan: a model's forward pass, its kernel package and the decode graphs captured from them.
//! The executor runs one plan. Given a base plan as well, it replays every decode step under
//! both and times each replay.

use std::sync::Arc;

use insystem_gpu::cudarc::driver::sys::{cuEventRecordWithFlags, CUevent_flags};
use insystem_gpu::cudarc::driver::{CudaEvent, CudaStream};
use insystem_gpu::{Graph, KernelPackage};

use crate::CudaExecutor;

/// Queues a forward pass over `t` staged tokens with `ns` sampled rows.
pub(crate) type ForwardFn = fn(&mut CudaExecutor, &KernelPackage, usize, usize) -> anyhow::Result<()>;

mod current {
    include!(env!("INSYSTEM_FORWARD"));
}

mod base {
    include!(env!("INSYSTEM_BASE_FORWARD"));
}

/// Content ids of the forward-pass sources compiled in, and the commit they were built at.
pub const FORWARD_ID: &str = env!("INSYSTEM_FORWARD_ID");
pub const BASE_FORWARD_ID: &str = env!("INSYSTEM_BASE_FORWARD_ID");
pub const GIT_SHA: &str = env!("INSYSTEM_GIT_SHA");

/// Events that keep timestamps.
pub(crate) const TIMED: CUevent_flags = CUevent_flags::CU_EVENT_DEFAULT;

/// The flag that records an event as a node of the graph being captured.
const RECORD_IN_GRAPH: u32 = 1;

pub(crate) struct Plan {
    pub(crate) run: ForwardFn,
    pub(crate) pkg: Arc<KernelPackage>,
    /// Decode graphs by batch size, ascending.
    pub(crate) graphs: Vec<(usize, Graph)>,
    /// The same graphs with an event before each op and one at the end, when ops are timed.
    pub(crate) op_graphs: Vec<(Graph, Vec<(String, CudaEvent)>)>,
}

impl Plan {
    /// This checkout's forward pass with `pkg`.
    pub(crate) fn current(pkg: KernelPackage) -> Self {
        Self { run: current::forward, pkg: Arc::new(pkg), graphs: Vec::new(), op_graphs: Vec::new() }
    }

    /// The base forward pass with `pkg`.
    pub(crate) fn base(pkg: KernelPackage) -> Self {
        Self { run: base::forward, pkg: Arc::new(pkg), graphs: Vec::new(), op_graphs: Vec::new() }
    }
}

/// The events a forward pass records before each op while its ops are timed.
#[derive(Default)]
pub(crate) struct Marks {
    on: bool,
    in_graph: bool,
    events: Vec<(String, CudaEvent)>,
}

impl Marks {
    /// Starts recording; `in_graph` while the stream is being captured into a graph.
    pub(crate) fn start(&mut self, in_graph: bool) {
        (self.on, self.in_graph) = (true, in_graph);
        self.events.clear();
    }

    /// Records an event named for the op that follows.
    pub(crate) fn op(&mut self, st: &Arc<CudaStream>, label: &str) -> anyhow::Result<()> {
        if !self.on {
            return Ok(());
        }
        let e = st.context().new_event(Some(TIMED))?;
        if self.in_graph {
            unsafe { cuEventRecordWithFlags(e.cu_event(), st.cu_stream(), RECORD_IN_GRAPH) }.result()?;
        } else {
            e.record(st)?;
        }
        self.events.push((label.to_string(), e));
        Ok(())
    }

    /// Records the closing event, stops recording and returns the events.
    pub(crate) fn finish(&mut self, st: &Arc<CudaStream>) -> anyhow::Result<Vec<(String, CudaEvent)>> {
        let closed = self.op(st, "end");
        self.on = false;
        let events = std::mem::take(&mut self.events);
        closed.map(|_| events)
    }
}
