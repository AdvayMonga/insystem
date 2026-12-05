//! The forward pass as a graph of unfused operations, rewritten by passes and lowered to a
//! [`Program`].
//!
//! [`build`] writes a model's layers as plain operations (norm, residual add, projections,
//! attention, activation). Each pass in [`PASSES`] finds one pattern and replaces it with a
//! cheaper equivalent; [`lower`] turns the result into the flat list of instructions the
//! executor runs, choosing each value's scratch buffer. A new architecture is a new builder;
//! fusions it shares with others come from the passes.

use std::fmt;

use anyhow::{bail, ensure};
use crate::spec::{FfnSpec, ModelSpec};

use crate::program::{Buf, Instr, Lin, Program};

/// A value: a tensor with one row per computed token (or per sampled row after `Gather`).
pub type Value = usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    Attn,
    Ffn,
    Final,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Embed,
    RmsNorm { layer: usize, norm: Norm },
    Add,
    Linear { layer: usize, lin: Lin },
    /// Per-head q/k norm (where the model has one) and rotary embedding, in place on q and k.
    QkNormRope { layer: usize },
    /// Writes the step's K and V into the cache.
    KvWrite { layer: usize },
    Attention { layer: usize },
    /// `silu(gate) * up` of a fused gate/up projection.
    SwiGlu { inter: usize },
    Moe { layer: usize },
    /// Sums a value over the ranks of a sharded model.
    AllReduce,
    /// Keeps only the rows that are sampled.
    Gather,
    Sample,
    /// `sum = a + b; out = norm(sum)`.
    AddRmsNorm { layer: usize, norm: Norm },
    /// `Gather(a + b)`, computing the sum only on gathered rows.
    GatherAdd,
}

impl Op {
    /// Whether the op changes state outside its outputs.
    fn has_effect(&self) -> bool {
        matches!(self, Op::KvWrite { .. } | Op::Sample)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub op: Op,
    pub inputs: Vec<Value>,
    pub outputs: Vec<Value>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Graph {
    pub nodes: Vec<Node>,
    num_values: usize,
}

impl Graph {
    fn add(&mut self, op: Op, inputs: &[Value], num_outputs: usize) -> Vec<Value> {
        let outputs: Vec<Value> = (self.num_values..self.num_values + num_outputs).collect();
        self.num_values += num_outputs;
        self.nodes.push(Node { op, inputs: inputs.to_vec(), outputs: outputs.clone() });
        outputs
    }

    fn one(&mut self, op: Op, inputs: &[Value]) -> Value {
        self.add(op, inputs, 1)[0]
    }

    /// Index of the node producing `v`.
    fn producer(&self, v: Value) -> Option<usize> {
        self.nodes.iter().position(|n| n.outputs.contains(&v))
    }

    /// Indices of the nodes reading `v`.
    fn readers(&self, v: Value) -> Vec<usize> {
        (0..self.nodes.len()).filter(|&i| self.nodes[i].inputs.contains(&v)).collect()
    }
}

/// A decoder-only language model: pre-norm attention and feed-forward blocks with residual adds.
pub fn build(spec: &ModelSpec) -> Graph {
    let mut g = Graph::default();
    let mut x = g.one(Op::Embed, &[]);
    for (layer, l) in spec.layers.iter().enumerate() {
        let h = g.one(Op::RmsNorm { layer, norm: Norm::Attn }, &[x]);
        let qkv = g.one(Op::Linear { layer, lin: Lin::Qkv }, &[h]);
        let qkv = g.one(Op::QkNormRope { layer }, &[qkv]);
        g.add(Op::KvWrite { layer }, &[qkv], 0);
        let a = g.one(Op::Attention { layer }, &[qkv]);
        let o = g.one(Op::Linear { layer, lin: Lin::O }, &[a]);
        x = g.one(Op::Add, &[x, o]);
        let h = g.one(Op::RmsNorm { layer, norm: Norm::Ffn }, &[x]);
        let d = match l.ffn {
            FfnSpec::Dense { intermediate } => {
                let gu = g.one(Op::Linear { layer, lin: Lin::GateUp }, &[h]);
                let act = g.one(Op::SwiGlu { inter: intermediate }, &[gu]);
                g.one(Op::Linear { layer, lin: Lin::Down }, &[act])
            }
            FfnSpec::Moe { .. } => g.one(Op::Moe { layer }, &[h]),
        };
        x = g.one(Op::Add, &[x, d]);
    }
    let h = g.one(Op::RmsNorm { layer: 0, norm: Norm::Final }, &[x]);
    let last = g.one(Op::Gather, &[h]);
    let logits = g.one(Op::Linear { layer: 0, lin: Lin::LmHead }, &[last]);
    g.add(Op::Sample, &[logits], 0);
    g
}

/// Inserts an `AllReduce` after each op whose output is a partial sum on a sharded model: the
/// output projection and down projection (each rank holds some of their input columns) and the
/// MoE block (each rank holds some experts).
pub fn shard(g: &mut Graph) {
    let mut i = 0;
    while i < g.nodes.len() {
        let partial = matches!(g.nodes[i].op, Op::Linear { lin: Lin::O | Lin::Down, .. } | Op::Moe { .. });
        if partial {
            let out = g.nodes[i].outputs[0];
            let summed = g.num_values;
            g.num_values += 1;
            for n in &mut g.nodes[i + 1..] {
                for v in &mut n.inputs {
                    if *v == out {
                        *v = summed;
                    }
                }
            }
            g.nodes.insert(i + 1, Node { op: Op::AllReduce, inputs: vec![out], outputs: vec![summed] });
            i += 1;
        }
        i += 1;
    }
}

/// The passes, in the order they run. Each returns whether it changed the graph.
pub const PASSES: &[(&str, fn(&mut Graph) -> bool)] = &[("gather_early", gather_early), ("fuse_add_norm", fuse_add_norm), ("fuse_gather_add", fuse_gather_add)];

pub fn optimize(g: &mut Graph) {
    for (_, pass) in PASSES {
        while pass(g) {}
    }
}

/// `Gather(RmsNorm(x))` becomes `RmsNorm(Gather(x))`: rows that are not sampled skip the norm.
fn gather_early(g: &mut Graph) -> bool {
    for i in 0..g.nodes.len() {
        if g.nodes[i].op != Op::Gather {
            continue;
        }
        let Some(p) = g.producer(g.nodes[i].inputs[0]) else { continue };
        if !matches!(g.nodes[p].op, Op::RmsNorm { .. }) || g.readers(g.nodes[p].outputs[0]).len() != 1 {
            continue;
        }
        let (x, normed, gathered) = (g.nodes[p].inputs[0], g.nodes[p].outputs[0], g.nodes[i].outputs[0]);
        // Gather now reads x and writes `normed`'s id; the norm reads that and writes `gathered`.
        g.nodes[i].inputs = vec![x];
        g.nodes[i].outputs = vec![normed];
        g.nodes[p].inputs = vec![normed];
        g.nodes[p].outputs = vec![gathered];
        g.nodes.swap(i, p);
        return true;
    }
    false
}

/// `RmsNorm(Add(a, b))`, where nothing else reads the sum before the norm, becomes one
/// `AddRmsNorm` with the sum as a second output.
fn fuse_add_norm(g: &mut Graph) -> bool {
    for i in 0..g.nodes.len() {
        let Op::RmsNorm { layer, norm } = g.nodes[i].op else { continue };
        let Some(p) = g.producer(g.nodes[i].inputs[0]) else { continue };
        if g.nodes[p].op != Op::Add || p + 1 != i {
            continue;
        }
        let add = g.nodes.remove(p);
        let n = &mut g.nodes[p];
        n.op = Op::AddRmsNorm { layer, norm };
        n.inputs = add.inputs;
        n.outputs = vec![add.outputs[0], n.outputs[0]];
        return true;
    }
    false
}

/// `Gather(Add(a, b))`, where the gather is the sum's only reader, becomes `GatherAdd(a, b)`.
fn fuse_gather_add(g: &mut Graph) -> bool {
    for i in 0..g.nodes.len() {
        if g.nodes[i].op != Op::Gather {
            continue;
        }
        let Some(p) = g.producer(g.nodes[i].inputs[0]) else { continue };
        if g.nodes[p].op != Op::Add || g.readers(g.nodes[p].outputs[0]).len() != 1 {
            continue;
        }
        let add = g.nodes.remove(p);
        let n = &mut g.nodes[i - 1];
        n.op = Op::GatherAdd;
        n.inputs = add.inputs;
        return true;
    }
    false
}

/// The flat program for an optimized graph. Every value gets the scratch buffer its role uses;
/// ops the executor has no instruction for (an unfused `Add`, say) are an error.
pub fn lower(g: &Graph) -> anyhow::Result<Program> {
    let mut buf = vec![None; g.num_values];
    let mut instrs = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let src = |i: usize| -> anyhow::Result<Buf> { buf[n.inputs[i]].ok_or_else(|| anyhow::anyhow!("{:?} reads a value with no buffer", n.op)) };
        let (ins, outs): (Instr, Vec<Buf>) = match n.op {
            Op::Embed => (Instr::Embed, vec![Buf::Resid]),
            Op::RmsNorm { layer, norm: Norm::Attn } => {
                ensure!(src(0)? == Buf::Resid, "attention norm of layer {layer} must read the residual");
                (Instr::RmsNorm { layer }, vec![Buf::Normed])
            }
            Op::RmsNorm { norm: Norm::Final, .. } => {
                ensure!(src(0)? == Buf::Last, "the final norm runs on gathered rows");
                (Instr::FinalNorm, vec![Buf::Last])
            }
            Op::AddRmsNorm { layer, norm } => {
                ensure!(norm != Norm::Final && src(0)? == Buf::Resid && src(1)? == Buf::Delta, "unsupported add+norm {:?}", n.op);
                (Instr::AddRmsNorm { layer, ffn: norm == Norm::Ffn }, vec![Buf::Resid, Buf::Normed])
            }
            Op::Linear { layer, lin } => {
                let dst = match lin {
                    Lin::Qkv => Buf::Qkv,
                    Lin::O | Lin::Down => Buf::Delta,
                    Lin::GateUp => Buf::GateUp,
                    Lin::LmHead => Buf::Logits,
                };
                (Instr::Linear { layer, lin, src: src(0)?, dst }, vec![dst])
            }
            Op::QkNormRope { layer } => (Instr::QkNormRope { layer }, vec![Buf::Qkv]),
            Op::KvWrite { layer } => (Instr::KvWrite { layer }, vec![]),
            Op::Attention { layer } => (Instr::Attention { layer }, vec![Buf::Attn]),
            Op::SwiGlu { inter } => (Instr::SiluMul { inter }, vec![Buf::Act]),
            Op::Moe { layer } => (Instr::Moe { layer }, vec![Buf::Delta]),
            Op::AllReduce => (Instr::AllReduce { buf: src(0)? }, vec![src(0)?]),
            Op::GatherAdd => (Instr::GatherLast, vec![Buf::Last]),
            Op::Sample => (Instr::Sample, vec![]),
            Op::Add | Op::Gather | Op::RmsNorm { norm: Norm::Ffn, .. } => bail!("no instruction for {:?}; a fusion pass must remove it", n.op),
        };
        for (&v, b) in n.outputs.iter().zip(outs) {
            buf[v] = Some(b);
        }
        instrs.push(ins);
    }
    ensure!(g.nodes.iter().all(|n| !n.outputs.is_empty() || n.op.has_effect()), "graph has an op with no output and no effect");
    Ok(Program { instrs })
}

/// The program for a model split over `ranks` (1: not split): build, shard, optimize, lower.
pub fn compile(spec: &ModelSpec, ranks: usize) -> anyhow::Result<Program> {
    let mut g = build(spec);
    if ranks > 1 {
        shard(&mut g);
    }
    optimize(&mut g);
    lower(&g)
}

impl fmt::Display for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for n in &self.nodes {
            let ids = |v: &[Value]| v.iter().map(|x| format!("%{x}")).collect::<Vec<_>>().join(", ");
            writeln!(f, "{:>14} = {:?}({})", ids(&n.outputs), n.op, ids(&n.inputs))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{Activation, AttnSpec, LayerSpec, RopeSpec, Routing};

    fn spec(ffns: &[FfnSpec]) -> ModelSpec {
        let attn = AttnSpec { n_heads: 4, n_kv_heads: 2, head_dim: 8, qkv_bias: false, o_bias: false, qk_norm: true, sliding_window: None, sinks: false };
        ModelSpec {
            name: "t".into(),
            vocab_size: 32,
            hidden: 32,
            norm_eps: 1e-6,
            tie_embeddings: true,
            rope: RopeSpec { theta: 1e4, llama3_scaling: None, yarn: None, rotary_dim: None },
            max_position: 64,
            layers: ffns.iter().map(|f| LayerSpec { attn: attn.clone(), ffn: f.clone() }).collect(),
            eos_token_ids: vec![],
            weight_prefix: "model.".into(),
        }
    }

    #[test]
    fn passes_reach_the_fused_program() {
        let dense = FfnSpec::Dense { intermediate: 64 };
        let moe = FfnSpec::Moe { n_experts: 4, top_k: 2, intermediate: 16, routing: Routing::SoftmaxTopK { normalize: true }, activation: Activation::SiluMul, router_bias: false, expert_bias: false };
        let p = compile(&spec(&[dense.clone(), moe.clone()]), 1).unwrap();
        let lin = |layer, lin, src, dst| Instr::Linear { layer, lin, src, dst };
        let attn = |layer| {
            vec![lin(layer, Lin::Qkv, Buf::Normed, Buf::Qkv), Instr::QkNormRope { layer }, Instr::KvWrite { layer }, Instr::Attention { layer }, lin(layer, Lin::O, Buf::Attn, Buf::Delta), Instr::AddRmsNorm { layer, ffn: true }]
        };
        let mut want = vec![Instr::Embed, Instr::RmsNorm { layer: 0 }];
        want.extend(attn(0));
        want.extend([lin(0, Lin::GateUp, Buf::Normed, Buf::GateUp), Instr::SiluMul { inter: 64 }, lin(0, Lin::Down, Buf::Act, Buf::Delta)]);
        want.push(Instr::AddRmsNorm { layer: 1, ffn: false });
        want.extend(attn(1));
        want.extend([Instr::Moe { layer: 1 }, Instr::GatherLast, Instr::FinalNorm, lin(0, Lin::LmHead, Buf::Last, Buf::Logits), Instr::Sample]);
        assert_eq!(p.instrs, want);
    }

    /// On a sharded model each partial sum is reduced before the residual add reads it, and
    /// the fusions still apply.
    #[test]
    fn sharded_program_reduces_partial_sums() {
        let dense = FfnSpec::Dense { intermediate: 64 };
        let moe = FfnSpec::Moe { n_experts: 4, top_k: 2, intermediate: 16, routing: Routing::SoftmaxTopK { normalize: true }, activation: Activation::SiluMul, router_bias: false, expert_bias: false };
        let one = compile(&spec(&[dense.clone(), moe.clone()]), 1).unwrap();
        let two = compile(&spec(&[dense, moe]), 2).unwrap();
        let reduce = Instr::AllReduce { buf: Buf::Delta };
        let mut want = Vec::new();
        for ins in one.instrs {
            let partial = matches!(ins, Instr::Linear { lin: Lin::O | Lin::Down, .. } | Instr::Moe { .. });
            want.push(ins);
            if partial {
                want.push(reduce.clone());
            }
        }
        assert_eq!(two.instrs, want);
        assert_eq!(two.instrs.iter().filter(|i| **i == reduce).count(), 4);
    }

    #[test]
    fn unfused_graph_does_not_lower() {
        let g = build(&spec(&[FfnSpec::Dense { intermediate: 64 }]));
        assert!(lower(&g).is_err());
    }
}
