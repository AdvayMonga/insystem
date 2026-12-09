// gpt-oss on one GPU: the buffers the forward pass works in, and the forward pass over `t` staged
// tokens with `ns` sampled rows, queued on the executor's stream as kernel launches from `pkg`
// (built from `kernels/` beside this file) and cuBLAS matmuls.
//
// The executor stages a step's inputs in `x.io` and reads its samples and logits from there; it
// owns the KV cache. Weights are `weights.rs` beside this file. Every launch states its own
// grid and block size, and whether it is a programmatic dependent launch: such a kernel starts
// with `pdl_wait()`. `x.marks.op` names the op that follows, for op timing.
//
// The residual stream, projection outputs and routing are f32; weights, the KV cache and matmul
// inputs are bf16.

use std::sync::Arc;

use anyhow::Context;
use insystem_gpu::cudarc::driver::{CudaSlice, CudaStream};
use insystem_gpu::{kernel, KernelPackage, Shape};
use insystem_model::ModelSpec;

use super::weights::{Ffn, Weights};
use crate::CudaExecutor;

pub struct Scratch {
    resid: CudaSlice<f32>,
    normed: CudaSlice<u16>,
    qkv: CudaSlice<f32>,
    attn: CudaSlice<u16>,
    delta: CudaSlice<f32>,
    last: CudaSlice<f32>,
    last_bf16: CudaSlice<u16>,
    router: CudaSlice<f32>,
    topk_idx: CudaSlice<i32>,
    topk_w: CudaSlice<f32>,
    gate_up: CudaSlice<f32>,
    act: CudaSlice<f32>,
    expert_out: CudaSlice<f32>,
    inv_freq: CudaSlice<f32>,
    rope_scale: f32,
}

// Buffers for steps of up to `t` tokens with up to `ns` sampled rows.
pub fn scratch(st: &Arc<CudaStream>, spec: &ModelSpec, w: &Weights, t: usize, ns: usize) -> anyhow::Result<Scratch> {
    let a = &spec.layers[0].attn;
    let h = spec.hidden;
    let Ffn::Moe { n_experts, top_k, inter, .. } = &w.layers.first().context("a model with no layers")?.ffn;
    let (inv, rope_scale) = crate::forward::rope_frequencies(spec, a.head_dim);
    Ok(Scratch {
        resid: st.alloc_zeros(t * h)?,
        normed: st.alloc_zeros(t * h)?,
        qkv: st.alloc_zeros(t * (a.n_heads + 2 * a.n_kv_heads) * a.head_dim)?,
        attn: st.alloc_zeros(t * a.n_heads * a.head_dim)?,
        delta: st.alloc_zeros(t * h)?,
        last: st.alloc_zeros(ns * h)?,
        last_bf16: st.alloc_zeros(ns * h)?,
        router: st.alloc_zeros(t * n_experts)?,
        topk_idx: st.alloc_zeros(t * top_k)?,
        topk_w: st.alloc_zeros(t * top_k)?,
        gate_up: st.alloc_zeros(t * top_k * 2 * inter)?,
        act: st.alloc_zeros(t * top_k * inter)?,
        expert_out: st.alloc_zeros(t * top_k * h)?,
        inv_freq: st.clone_htod(&inv)?,
        rope_scale,
    })
}

pub fn forward(x: &mut CudaExecutor, pkg: &KernelPackage, w: &Weights, s: &mut Scratch, t: usize, ns: usize) -> anyhow::Result<()> {
    let st = Arc::clone(&x.stream);
    let h = x.spec.hidden as i32;
    let eps = x.spec.norm_eps;
    let a = x.spec.layers[0].attn.clone();
    let (nh, nkv, d) = (a.n_heads as i32, a.n_kv_heads as i32, a.head_dim as i32);
    let bs = x.cfg.block_size as i32;
    let tn = t as u32;
    let rows = Shape::blocks(tn, 256).pdl();

    x.marks.op(&st, "fill")?;
    unsafe { kernel(&st, pkg.get("fill_tokens")?).ptr_mut(&mut x.io.token_ids).ptr(&x.io.fill_src).ptr(&x.io.tokens_out).int(t as i32).run(Shape::blocks(tn.div_ceil(256), 256)) }?;

    x.marks.op(&st, "embed")?;
    unsafe { kernel(&st, pkg.get("embed_bf16")?).ptr(&x.io.token_ids).ptr(&w.embed).ptr_mut(&mut s.resid).int(h).run(rows) }?;

    for (layer, lw) in w.layers.iter().enumerate() {
        let g = x.layer_group[layer];

        // Attention: norm (with the previous layer's residual add), q/k/v, RoPE, KV write,
        // attention over the cache, output projection.
        x.marks.op(&st, "norm")?;
        if layer == 0 {
            unsafe { kernel(&st, pkg.get("rmsnorm_bf16")?).ptr(&s.resid).ptr(&lw.attn_norm).ptr_mut(&mut s.normed).int(h).float(eps).run(rows) }?;
        } else {
            unsafe { kernel(&st, pkg.get("add_rmsnorm_bf16")?).ptr_mut(&mut s.resid).ptr(&s.delta).ptr(&lw.attn_norm).ptr_mut(&mut s.normed).int(h).float(eps).run(rows) }?;
        }

        x.marks.op(&st, "qkv")?;
        x.gemm.bf16_f32(&s.normed, &lw.qkv, &mut s.qkv, t, lw.qkv_n, x.spec.hidden)?;
        let bias = lw.qkv_bias.as_ref().context("gpt-oss has q/k/v biases")?;
        unsafe { kernel(&st, pkg.get("bias_add_f32")?).ptr_mut(&mut s.qkv).ptr(bias).int(lw.qkv_n as i32).run(rows) }?;

        x.marks.op(&st, "rope")?;
        unsafe { kernel(&st, pkg.get("rope_f32")?).ptr_mut(&mut s.qkv).ptr(&x.io.positions).ptr(&s.inv_freq).float(s.rope_scale).int(nh).int(nkv).int(d).run(rows) }?;

        x.marks.op(&st, "kv_write")?;
        unsafe { kernel(&st, pkg.get("kv_write_bf16")?).ptr(&s.qkv).ptr(&x.io.slots[g]).ptr_mut(&mut x.k_cache[layer]).ptr_mut(&mut x.v_cache[layer]).int(nh).int(nkv).int(d).int(bs).run(rows) }?;

        x.marks.op(&st, "attention")?;
        let window = x.spec.layers[layer].attn.sliding_window.unwrap_or(0) as i32;
        let scale = 1.0 / (d as f32).sqrt();
        let k = kernel(&st, pkg.get("attention_bf16")?).ptr(&s.qkv).ptr(&x.io.positions).ptr(&x.io.tok_bt).ptr(&x.io.tables[g]).ptr(&x.k_cache[layer]).ptr(&x.v_cache[layer]);
        let k = match &lw.sinks {
            Some(sinks) => k.ptr(sinks),
            None => k.null(),
        };
        unsafe { k.ptr_mut(&mut s.attn).int(nh).int(nkv).int(d).int(bs).int(window).float(scale).run(Shape { grid: (tn, nh as u32, 1), block: 128, pdl: true }) }?;

        x.marks.op(&st, "o")?;
        x.gemm.bf16_f32(&s.attn, &lw.o, &mut s.delta, t, x.spec.hidden, (nh * d) as usize)?;
        let bias = lw.o_bias.as_ref().context("gpt-oss has an output bias")?;
        unsafe { kernel(&st, pkg.get("bias_add_f32")?).ptr_mut(&mut s.delta).ptr(bias).int(h).run(rows) }?;

        // Experts: norm (with the attention residual add), router, top-k, gate/up, SwiGLU, down,
        // weighted sum.
        x.marks.op(&st, "norm")?;
        unsafe { kernel(&st, pkg.get("add_rmsnorm_bf16")?).ptr_mut(&mut s.resid).ptr(&s.delta).ptr(&lw.ffn_norm).ptr_mut(&mut s.normed).int(h).float(eps).run(rows) }?;

        let Ffn::Moe { router, router_bias, gu_blocks, gu_scales, gu_bias, down_blocks, down_scales, down_bias, n_experts, top_k, inter, alpha, limit } = &lw.ffn;
        let (e, k, i) = (*n_experts as i32, *top_k as i32, *inter as i32);
        let pairs = (t * *top_k) as u32;

        x.marks.op(&st, "moe.router")?;
        x.gemm.bf16_f32(&s.normed, router, &mut s.router, t, *n_experts, x.spec.hidden)?;
        let bias = router_bias.as_ref().context("gpt-oss has a router bias")?;
        unsafe { kernel(&st, pkg.get("bias_add_f32")?).ptr_mut(&mut s.router).ptr(bias).int(e).run(Shape::blocks(tn, 128).pdl()) }?;

        x.marks.op(&st, "moe.topk")?;
        unsafe { kernel(&st, pkg.get("topk_softmax")?).ptr(&s.router).ptr_mut(&mut s.topk_idx).ptr_mut(&mut s.topk_w).int(e).int(k).run(Shape::blocks(tn, 32).pdl()) }?;

        x.marks.op(&st, "moe.gate_up")?;
        let shape = Shape { grid: (pairs, (2 * *inter as u32).div_ceil(256), 1), block: 256, pdl: true };
        unsafe { kernel(&st, pkg.get("moe_gate_up_mxfp4")?).ptr(&s.normed).ptr(&s.topk_idx).ptr(gu_blocks).ptr(gu_scales).ptr(gu_bias).ptr_mut(&mut s.gate_up).int(h).int(i).int(k).run(shape) }?;

        x.marks.op(&st, "moe.swiglu")?;
        unsafe { kernel(&st, pkg.get("clamped_swiglu")?).ptr(&s.gate_up).ptr_mut(&mut s.act).int(i).float(*alpha).float(*limit).run(Shape::blocks(pairs, 256).pdl()) }?;

        x.marks.op(&st, "moe.down")?;
        let shape = Shape { grid: (pairs, (h as u32).div_ceil(256), 1), block: 256, pdl: true };
        unsafe { kernel(&st, pkg.get("moe_down_mxfp4")?).ptr(&s.act).ptr(&s.topk_idx).ptr(down_blocks).ptr(down_scales).ptr(down_bias).ptr_mut(&mut s.expert_out).int(h).int(i).run(shape) }?;

        x.marks.op(&st, "moe.combine")?;
        unsafe { kernel(&st, pkg.get("moe_combine")?).ptr(&s.expert_out).ptr(&s.topk_w).ptr_mut(&mut s.delta).int(h).int(k).run(rows) }?;
    }

    if ns == 0 {
        return Ok(());
    }
    let sampled = Shape::blocks(ns as u32, 256).pdl();

    // The sampled rows: last residual add, final norm, logits, sample.
    x.marks.op(&st, "gather")?;
    unsafe { kernel(&st, pkg.get("gather_add_f32")?).ptr(&s.resid).ptr(&s.delta).ptr(&x.io.sample_rows).ptr_mut(&mut s.last).int(h).run(sampled) }?;

    x.marks.op(&st, "norm")?;
    unsafe { kernel(&st, pkg.get("rmsnorm_bf16")?).ptr(&s.last).ptr(&w.final_norm).ptr_mut(&mut s.last_bf16).int(h).float(eps).run(sampled) }?;

    x.marks.op(&st, "lm_head")?;
    x.gemm.bf16_f32(&s.last_bf16, &w.lm_head, &mut x.io.logits, ns, x.spec.vocab_size, x.spec.hidden)?;

    x.marks.op(&st, "sample")?;
    let v = x.spec.vocab_size as i32;
    let words = x.spec.vocab_size.div_ceil(32) as i32;
    unsafe {
        kernel(&st, pkg.get("sample_rows")?)
            .ptr(&x.io.logits)
            .ptr(&x.io.temperature)
            .ptr(&x.io.seeds)
            .ptr(&x.io.masked)
            .ptr(&x.io.allow)
            .int(words)
            .ptr(&x.io.top_k)
            .ptr(&x.io.top_p)
            .ptr_mut(&mut x.io.tokens_out)
            .ptr_mut(&mut x.io.logprobs_out)
            .int(v)
            .run(Shape::blocks(ns as u32, 1024).pdl())
    }?;
    Ok(())
}
