//! The forward pass as an executor runs it: a flat list of instructions over named scratch
//! buffers, produced by [`crate::graph::compile`]. Each executor interprets it with its own
//! kernels.

use std::fmt;


/// Scratch buffers, each sized for the step's token count (or sampled-row count).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Buf {
    /// Residual stream `[T, hidden]`.
    Resid,
    /// Normed hidden `[T, hidden]`.
    Normed,
    /// `[T, (n_heads + 2 n_kv_heads) head_dim]`.
    Qkv,
    /// `[T, n_heads head_dim]`.
    Attn,
    /// Projection output added to the residual `[T, hidden]`.
    Delta,
    /// `[T, 2 intermediate]`.
    GateUp,
    /// `[T, intermediate]`.
    Act,
    /// Sampled rows `[S, hidden]`.
    Last,
    /// `[S, vocab]`.
    Logits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lin {
    Qkv,
    O,
    GateUp,
    Down,
    LmHead,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Instr {
    Embed,
    RmsNorm { layer: usize },
    /// `Resid += Delta; Normed = norm(Resid)` with the norm of `(layer, which)`.
    AddRmsNorm { layer: usize, ffn: bool },
    Linear { layer: usize, lin: Lin, src: Buf, dst: Buf },
    QkNormRope { layer: usize },
    KvWrite { layer: usize },
    Attention { layer: usize },
    SiluMul { inter: usize },
    Moe { layer: usize },
    /// Sums `buf` over the ranks, in place.
    AllReduce { buf: Buf },
    /// `Last[s] = Resid[row] + Delta[row]` for each sampled row.
    GatherLast,
    FinalNorm,
    Sample,
}

impl Instr {
    /// Label used to group time in profiles.
    pub fn label(&self) -> String {
        match self {
            Instr::Linear { lin, .. } => format!("linear.{lin:?}").to_lowercase(),
            Instr::AddRmsNorm { .. } | Instr::RmsNorm { .. } | Instr::FinalNorm => "norm".into(),
            other => format!("{other:?}").split([' ', '{']).next().unwrap().to_lowercase(),
        }
    }
}

pub struct Program {
    pub instrs: Vec<Instr>,
}

impl fmt::Display for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, ins) in self.instrs.iter().enumerate() {
            writeln!(f, "{i:4}  {ins:?}")?;
        }
        Ok(())
    }
}
