//! A plan: a model's weights, working buffers and forward pass, its kernel package, and the
//! decode graphs captured from them. The executor runs one plan. Given a base plan as well, it
//! replays every decode step under both and times each replay.

use std::any::Any;
use std::sync::Arc;

use anyhow::Context;
use insystem_gpu::cudarc::driver::sys::{cuEventRecordWithFlags, CUevent_flags};
use insystem_gpu::cudarc::driver::{CudaEvent, CudaStream};
use insystem_gpu::{Graph, KernelPackage};
use insystem_model::{ModelSpec, WeightStore};

use crate::CudaExecutor;

type AnyWeights = dyn Any + Send + Sync;
type AnyScratch = dyn Any + Send;

/// Queues a forward pass over `t` staged tokens with `ns` sampled rows.
type ForwardFn = fn(&mut CudaExecutor, &KernelPackage, &AnyWeights, &mut AnyScratch, usize, usize) -> anyhow::Result<()>;

/// The model directory of this checkout.
mod current {
    pub(crate) mod weights {
        include!(env!("INSYSTEM_WEIGHTS"));
    }
    pub(crate) mod forward {
        include!(env!("INSYSTEM_FORWARD"));
    }
}

/// The model directory compared against; its weights are the current ones unless their source
/// differs.
mod base {
    #[cfg(insystem_base_weights)]
    pub(crate) mod weights {
        include!(env!("INSYSTEM_BASE_WEIGHTS"));
    }
    #[cfg(not(insystem_base_weights))]
    pub(crate) use super::current::weights;
    pub(crate) mod forward {
        include!(env!("INSYSTEM_BASE_FORWARD"));
    }
}

/// Content ids of the model sources compiled in, and the commit they were built at.
pub const MODEL_ID: &str = env!("INSYSTEM_MODEL_ID");
pub const BASE_MODEL_ID: &str = env!("INSYSTEM_BASE_MODEL_ID");
pub const GIT_SHA: &str = env!("INSYSTEM_GIT_SHA");

/// What a plan is loaded from.
pub(crate) struct Source<'a> {
    pub(crate) stream: &'a Arc<CudaStream>,
    pub(crate) store: &'a WeightStore,
    pub(crate) spec: &'a ModelSpec,
    pub(crate) max_tokens: usize,
    pub(crate) max_sampled: usize,
}

/// The loader and forward pass of one model module, behind untyped weights and buffers.
macro_rules! model {
    ($m:ident) => {
        (
            |src: &Source| -> anyhow::Result<Arc<AnyWeights>> { Ok(Arc::new($m::weights::Weights::load(src.stream, src.store, src.spec)?)) },
            |src: &Source, w: &AnyWeights| -> anyhow::Result<Box<AnyScratch>> {
                let w = w.downcast_ref().context("a plan's weights are another model's")?;
                Ok(Box::new($m::forward::scratch(src.stream, src.spec, w, src.max_tokens, src.max_sampled)?))
            },
            |x: &mut CudaExecutor, pkg: &KernelPackage, w: &AnyWeights, s: &mut AnyScratch, t: usize, ns: usize| -> anyhow::Result<()> {
                let w = w.downcast_ref().context("a plan's weights are another model's")?;
                let s = s.downcast_mut().context("a plan's buffers are another model's")?;
                $m::forward::forward(x, pkg, w, s, t, ns)
            },
        )
    };
}

/// Events that keep timestamps.
pub(crate) const TIMED: CUevent_flags = CUevent_flags::CU_EVENT_DEFAULT;

/// The flag that records an event as a node of the graph being captured.
const RECORD_IN_GRAPH: u32 = 1;

pub(crate) struct Plan {
    pub(crate) run: ForwardFn,
    pub(crate) pkg: Arc<KernelPackage>,
    pub(crate) weights: Arc<AnyWeights>,
    /// Taken while a forward pass runs.
    pub(crate) scratch: Option<Box<AnyScratch>>,
    /// Decode graphs by batch size, ascending.
    pub(crate) graphs: Vec<(usize, Graph)>,
    /// The same graphs with an event before each op and one at the end, when ops are timed.
    pub(crate) op_graphs: Vec<(Graph, Vec<(String, CudaEvent)>)>,
}

impl Plan {
    /// This checkout's model with `pkg`.
    pub(crate) fn current(src: &Source, pkg: KernelPackage) -> anyhow::Result<Self> {
        let (load, scratch, run) = model!(current);
        let weights = load(src).context("loading weights onto the GPU")?;
        let scratch = Some(scratch(src, &*weights)?);
        Ok(Self { run, pkg: Arc::new(pkg), weights, scratch, graphs: Vec::new(), op_graphs: Vec::new() })
    }

    /// The base model with `pkg`, sharing `current`'s weights when the two load them alike.
    pub(crate) fn base(src: &Source, pkg: KernelPackage, current: &Plan) -> anyhow::Result<Self> {
        let (load, scratch, run) = model!(base);
        let weights = if cfg!(insystem_base_weights) { load(src).context("loading the base weights onto the GPU")? } else { Arc::clone(&current.weights) };
        let scratch = Some(scratch(src, &*weights)?);
        Ok(Self { run, pkg: Arc::new(pkg), weights, scratch, graphs: Vec::new(), op_graphs: Vec::new() })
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
