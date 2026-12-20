// gpt-oss's weights on the GPU, in the layouts the kernels beside this file read.

use std::sync::Arc;

use anyhow::{bail, ensure};
use insystem_gpu::cudarc::driver::{CudaSlice, CudaStream};
use insystem_model::{mxfp4_pack, startup, Activation, DType, FfnSpec, ModelSpec, Routing, WeightStore};
use rayon::prelude::*;

pub enum Ffn {
    /// MXFP4 experts: per expert, `gate_up` is `[2 inter, hidden]` (gate and up alternating) and
    /// `down` is `[hidden, inter]`, as 16-byte blocks of 32 values plus one scale byte per block.
    Moe {
        router: CudaSlice<u16>,
        router_bias: Option<CudaSlice<u16>>,
        gu_blocks: CudaSlice<u8>,
        gu_scales: CudaSlice<u8>,
        gu_bias: CudaSlice<u16>,
        down_blocks: CudaSlice<u8>,
        down_scales: CudaSlice<u8>,
        down_bias: CudaSlice<u16>,
        n_experts: usize,
        top_k: usize,
        inter: usize,
        alpha: f32,
        limit: f32,
    },
}

pub struct LayerWeights {
    pub attn_norm: CudaSlice<u16>,
    pub ffn_norm: CudaSlice<u16>,
    /// q, k and v projections stacked: `[(n_heads + 2 n_kv) head_dim, hidden]`.
    pub qkv: CudaSlice<u16>,
    pub qkv_bias: Option<CudaSlice<u16>>,
    pub qkv_n: usize,
    pub o: CudaSlice<u16>,
    pub o_bias: Option<CudaSlice<u16>>,
    pub sinks: Option<CudaSlice<u16>>,
    pub ffn: Ffn,
}

pub struct Weights {
    pub embed: CudaSlice<u16>,
    pub final_norm: CudaSlice<u16>,
    pub lm_head: CudaSlice<u16>,
    pub layers: Vec<LayerWeights>,
}

fn bf16(st: &Arc<CudaStream>, store: &WeightStore, names: &[String]) -> anyhow::Result<CudaSlice<u16>> {
    let mut all = Vec::new();
    for n in names {
        all.extend(store.bf16(n)?.0);
    }
    Ok(st.clone_htod(&all)?)
}

fn bytes(st: &Arc<CudaStream>, store: &WeightStore, name: &str) -> anyhow::Result<CudaSlice<u8>> {
    let t = store.get(name)?;
    ensure!(t.dtype == DType::U8, "`{name}` should be raw bytes");
    Ok(st.clone_htod(t.bytes)?)
}

/// An expert matrix as MXFP4 blocks and scales: read as stored, or packed here from a dense
/// `[experts, in, out]` checkpoint.
fn mxfp4(st: &Arc<CudaStream>, store: &WeightStore, name: &str) -> anyhow::Result<(CudaSlice<u8>, CudaSlice<u8>)> {
    if store.contains(&format!("{name}_blocks")) {
        return Ok((bytes(st, store, &format!("{name}_blocks"))?, bytes(st, store, &format!("{name}_scales"))?));
    }
    let (w, shape) = store.f32(name)?;
    ensure!(shape.len() == 3 && shape[1] % 32 == 0, "`{name}` has shape {shape:?}, not [experts, in, out] with `in` a multiple of 32");
    let (n_in, n_out) = (shape[1], shape[2]);
    let packed: Vec<_> = startup::time("mxfp4_pack", || {
        w.par_chunks(n_in * n_out)
            .map(|e| {
                let rows: Vec<f32> = (0..n_out).flat_map(|o| (0..n_in).map(move |i| e[i * n_out + o])).collect();
                mxfp4_pack(&rows)
            })
            .collect()
    });
    let (blocks, scales): (Vec<_>, Vec<_>) = packed.into_iter().unzip();
    Ok((st.clone_htod(&blocks.concat())?, st.clone_htod(&scales.concat())?))
}

impl Weights {
    pub fn load(st: &Arc<CudaStream>, store: &WeightStore, spec: &ModelSpec) -> anyhow::Result<Self> {
        let pre = &spec.weight_prefix;
        let mut layers = Vec::with_capacity(spec.layers.len());
        for (i, l) in spec.layers.iter().enumerate() {
            let p = format!("{pre}layers.{i}.");
            let a = &l.attn;
            let proj = |x: &str, s: &str| format!("{p}self_attn.{x}_proj.{s}");
            let qkv_bias = if a.qkv_bias { Some(bf16(st, store, &[proj("q", "bias"), proj("k", "bias"), proj("v", "bias")])?) } else { None };
            let ffn = match l.ffn {
                FfnSpec::Moe { n_experts, top_k, intermediate, routing: Routing::TopKSoftmax, activation: Activation::ClampedSwiGlu { alpha, limit }, router_bias, expert_bias: true } => {
                    let e = format!("{p}mlp.experts.");
                    let (gu_blocks, gu_scales) = mxfp4(st, store, &format!("{e}gate_up_proj"))?;
                    let (down_blocks, down_scales) = mxfp4(st, store, &format!("{e}down_proj"))?;
                    Ffn::Moe {
                        router: bf16(st, store, &[format!("{p}mlp.router.weight")])?,
                        router_bias: if router_bias { Some(bf16(st, store, &[format!("{p}mlp.router.bias")])?) } else { None },
                        gu_blocks,
                        gu_scales,
                        gu_bias: bf16(st, store, &[format!("{e}gate_up_proj_bias")])?,
                        down_blocks,
                        down_scales,
                        down_bias: bf16(st, store, &[format!("{e}down_proj_bias")])?,
                        n_experts,
                        top_k,
                        inter: intermediate,
                        alpha,
                        limit,
                    }
                }
                _ => bail!("layer {i}: only MXFP4 experts with top-k-then-softmax routing and the clamped SwiGLU are implemented on the CUDA executor"),
            };
            layers.push(LayerWeights {
                attn_norm: bf16(st, store, &[format!("{p}input_layernorm.weight")])?,
                ffn_norm: bf16(st, store, &[format!("{p}post_attention_layernorm.weight")])?,
                qkv: bf16(st, store, &[proj("q", "weight"), proj("k", "weight"), proj("v", "weight")])?,
                qkv_bias,
                qkv_n: (a.n_heads + 2 * a.n_kv_heads) * a.head_dim,
                o: bf16(st, store, &[proj("o", "weight")])?,
                o_bias: if a.o_bias { Some(bf16(st, store, &[proj("o", "bias")])?) } else { None },
                sinks: if a.sinks { Some(bf16(st, store, &[format!("{p}self_attn.sinks")])?) } else { None },
                ffn,
            });
        }
        let lm = if spec.tie_embeddings { format!("{pre}embed_tokens.weight") } else { "lm_head.weight".to_string() };
        Ok(Self {
            embed: bf16(st, store, &[format!("{pre}embed_tokens.weight")])?,
            final_norm: bf16(st, store, &[format!("{pre}norm.weight")])?,
            lm_head: bf16(st, store, &[lm])?,
            layers,
        })
    }
}
