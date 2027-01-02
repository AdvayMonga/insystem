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
    router_parts: CudaSlice<f32>,
    topk_idx: CudaSlice<i32>,
    topk_w: CudaSlice<f32>,
    xq: CudaSlice<u8>,
    xq2: CudaSlice<u8>,
    aq2: CudaSlice<u8>,
    xd: CudaSlice<f32>,
    aq: CudaSlice<u8>,
    ad: CudaSlice<f32>,
    expert_out: CudaSlice<f32>,
    gsorted: CudaSlice<i32>,
    gtiles: CudaSlice<i32>,
    gact: CudaSlice<u16>,
    part_m: CudaSlice<f32>,
    part_l: CudaSlice<f32>,
    part_o: CudaSlice<f32>,
    tick: CudaSlice<u32>,
    inv_freq: CudaSlice<f32>,
    rope_scale: f32,
    samp_m: CudaSlice<f32>,
    samp_z: CudaSlice<f32>,
    samp_v: CudaSlice<f32>,
    samp_i: CudaSlice<i32>,
}

// KV partitions per (token, head) for split-K attention: enough blocks to fill the GPU at small
// batches, one partition when the batch alone fills it.
fn attn_parts(t: usize, nh: usize) -> usize {
    (8192 / (t * nh).max(1)).clamp(1, 16)
}

// Partitions launched for attention_fused4_bf16: as many as the partial buffers hold. The kernel
// uses fewer of them on short contexts.
fn fused_parts(t: usize, nh: usize) -> usize {
    (8192 / (t * nh).max(1)).clamp(1, 128)
}

// Partitions launched for attention_decode_tc, one warp each.
fn decode_parts(t: usize, nh: usize) -> usize {
    (PARTIALS / (t * nh).max(1)).clamp(1, 128)
}

// Key runs per prefill row on a full-attention layer, as many as the `cap` partials of the buffers
// hold, at most 4; the kernel gives a sequence one run per PREFILL_RUN chunks of 64 keys, so long
// contexts split and balance across sequences, and short ones don't. Window layers read few keys.
fn prefill_parts(tp: usize, nh: usize, window: i32, cap: usize) -> usize {
    if window > 0 { 1 } else { (cap / (tp * nh).max(1)).clamp(1, 4) }
}
const PREFILL_RUN: i32 = 32;

// Partitions the partial buffers hold when a step's rows are few.
const PARTIALS: usize = 32768;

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
        router_parts: st.alloc_zeros(16 * n_experts * ROUTER_KS)?,
        topk_idx: st.alloc_zeros(t * top_k)?,
        topk_w: st.alloc_zeros(t * top_k)?,
        xq: st.alloc_zeros(t * h)?,
        xq2: st.alloc_zeros(t * h)?,
        aq2: st.alloc_zeros(t * top_k * inter)?,
        xd: st.alloc_zeros(t * h.div_ceil(32))?,
        aq: st.alloc_zeros(t * top_k * inter)?,
        ad: st.alloc_zeros(t * top_k * inter.div_ceil(32))?,
        expert_out: st.alloc_zeros(t * top_k * h)?,
        gsorted: st.alloc_zeros(t * top_k)?,
        gtiles: st.alloc_zeros(4 + 3 * ((t * top_k).div_ceil(64) + n_experts))?,
        gact: st.alloc_zeros(t * top_k * inter)?,
        part_m: st.alloc_zeros((4 * t * a.n_heads).max(PARTIALS))?,
        part_l: st.alloc_zeros((4 * t * a.n_heads).max(PARTIALS))?,
        part_o: st.alloc_zeros((4 * t * a.n_heads).max(PARTIALS) * a.head_dim)?,
        tick: st.alloc_zeros(t * a.n_heads)?,
        inv_freq: st.clone_htod(&inv)?,
        rope_scale,
        samp_m: st.alloc_zeros(ns.max(1) * SAMPLE_SPLIT)?,
        samp_z: st.alloc_zeros(ns.max(1) * SAMPLE_SPLIT)?,
        samp_v: st.alloc_zeros(ns.max(1) * SAMPLE_SPLIT)?,
        samp_i: st.alloc_zeros(ns.max(1) * SAMPLE_SPLIT)?,
    })
}

// Chunks per row of the split sampler (sample_partial).
const SAMPLE_SPLIT: usize = 64;

// Small-batch projections run on gemv_bf16_mma (gemv.cu) instead of cuBLAS.
// K-split blocks for the router projection on gemv_bf16_mma (its partial planes are summed by top-k).
const ROUTER_KS: usize = 8;

fn gemv_ok(t: usize, n: usize, k: usize) -> bool {
    (1..=16).contains(&t) && n.is_multiple_of(16) && k.is_multiple_of(64)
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
    let rows1k = Shape { grid: (tn, 1, 1), block: 1024, pdl: true };
    let fast = x.spec.hidden <= 8 * 1024 && x.spec.hidden.is_multiple_of(32) && w.layers.iter().all(|l| matches!(&l.ffn, Ffn::Moe { top_k, .. } if *top_k <= 8));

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
            unsafe { kernel(&st, pkg.get(if fast { "rmsnorm_fast" } else { "rmsnorm_bf16" })?).ptr(&s.resid).ptr(&lw.attn_norm).ptr_mut(&mut s.normed).int(h).float(eps).run(if fast { rows1k } else { rows }) }?;
        } else {
            let Ffn::Moe { top_k: tk, .. } = &lw.ffn;
            unsafe { kernel(&st, pkg.get(if fast { "add_combine_rmsnorm_fast" } else { "add_combine_rmsnorm_bf16" })?).ptr_mut(&mut s.resid).ptr(&s.expert_out).ptr(&s.topk_w).ptr(&lw.attn_norm).ptr_mut(&mut s.normed).int(h).float(eps).int(*tk as i32).run(if fast { rows1k } else { rows }) }?;
        }

        let bias = lw.qkv_bias.as_ref().context("gpt-oss has q/k/v biases")?;
        x.marks.op(&st, "qkv")?;
        if gemv_ok(t, lw.qkv_n, x.spec.hidden) && d % 16 == 0 {
            unsafe {
                kernel(&st, pkg.get("gemv_qkv_rope")?)
                    .ptr(&s.normed)
                    .ptr(&lw.qkv)
                    .ptr_mut(&mut s.qkv)
                    .int(t as i32)
                    .int(lw.qkv_n as i32)
                    .int(h)
                    .ptr(bias)
                    .ptr(&x.io.positions)
                    .ptr(&s.inv_freq)
                    .float(s.rope_scale)
                    .ptr(&x.io.slots[g])
                    .ptr_mut(&mut x.k_cache[layer])
                    .ptr_mut(&mut x.v_cache[layer])
                    .int(nh)
                    .int(nkv)
                    .int(d)
                    .int(bs)
                    .run(Shape { grid: ((lw.qkv_n / 16) as u32, 1, 1), block: 256, pdl: true })
            }?;
        } else {
            if gemv_ok(t, lw.qkv_n, x.spec.hidden) {
                unsafe { kernel(&st, pkg.get("gemv_bf16_mma")?).ptr(&s.normed).ptr(&lw.qkv).ptr_mut(&mut s.qkv).int(t as i32).int(lw.qkv_n as i32).int(h).int(1).run(Shape { grid: ((lw.qkv_n / 16) as u32, 1, 1), block: 256, pdl: true }) }?;
            } else {
                x.gemm.bf16_f32(&s.normed, &lw.qkv, &mut s.qkv, t, lw.qkv_n, x.spec.hidden)?;
            }
            x.marks.op(&st, "rope")?;
        if d / 2 > 64 { anyhow::bail!("rope_bias_kv_f32: head_dim > 128"); }
        unsafe { kernel(&st, pkg.get("rope_bias_kv_f32")?).ptr_mut(&mut s.qkv).ptr(bias).ptr(&x.io.positions).ptr(&s.inv_freq).float(s.rope_scale).ptr(&x.io.slots[g]).ptr_mut(&mut x.k_cache[layer]).ptr_mut(&mut x.v_cache[layer]).int(nh).int(nkv).int(d).int(bs).run(Shape { grid: (tn, (((nh + nkv) * d / 2) as u32).div_ceil(1024).max(1), 1), block: 1024, pdl: true }) }?;
        }

        x.marks.op(&st, "attention")?;
        let window = x.spec.layers[layer].attn.sliding_window.unwrap_or(0) as i32;
        let scale = 1.0 / (d as f32).sqrt();
        let parts = attn_parts(t, nh as usize) as u32;
        let use4 = d == 64 && nh % nkv == 0 && (nh / nkv) % 4 == 0;
        // The prefill kernel shares each sequence's keys across a tile of its tokens, so it takes
        // the sequences with 8 tokens or more and the split-K kernel the rest (decode rows).
        let tc = t >= 64 && ns < t && d == 64 && use4 && (nh / nkv) <= 16;
        let short = if tc { x.io.n_short.min(t) } else { t };
        if short < t {
            let tp = t - short;
            let parts = prefill_parts(tp, nh as usize, window, s.part_m.len());
            let k = kernel(&st, pkg.get("attention_prefill_tc")?).ptr(&s.qkv).ptr(&x.io.positions).ptr(&x.io.tok_bt).ptr(&x.io.tables[g]).ptr(&x.k_cache[layer]).ptr(&x.v_cache[layer]);
            let k = match &lw.sinks {
                Some(sinks) => k.ptr(sinks),
                None => k.null(),
            };
            let k = k.ptr_mut(&mut s.attn).ptr_mut(&mut s.part_m).ptr_mut(&mut s.part_l).ptr_mut(&mut s.part_o);
            unsafe { k.int(tp as i32).int(nh).int(nkv).int(bs).int(window).float(scale).ptr(&x.io.sel).int(short as i32).int(parts as i32).int(PREFILL_RUN).run(Shape { grid: (tp.div_ceil(16) as u32, nkv as u32, parts as u32), block: 32 * (nh / nkv) as u32, pdl: true }) }?;
            if parts > 1 {
                let k = kernel(&st, pkg.get("attention_prefill_merge")?);
                let k = match &lw.sinks {
                    Some(sinks) => k.ptr(sinks),
                    None => k.null(),
                };
                unsafe { k.ptr(&s.part_m).ptr(&s.part_l).ptr(&s.part_o).ptr_mut(&mut s.attn).int(nh).int(parts as i32).ptr(&x.io.sel).int(short as i32).run(Shape { grid: (tp as u32, (nh as u32).div_ceil(8), 1), block: 256, pdl: true }) }?;
            }
        }
        if short == 0 {
            // every token went to the prefill kernel
        } else if d == 64 && nh == 8 * nkv && bs % 16 == 0 {
            let parts = decode_parts(short, nh as usize) as u32;
            let k = kernel(&st, pkg.get("attention_decode_tc")?).ptr(&s.qkv).ptr(&x.io.positions).ptr(&x.io.tok_bt).ptr(&x.io.tables[g]).ptr(&x.k_cache[layer]).ptr(&x.v_cache[layer]);
            let k = k.ptr_mut(&mut s.part_m).ptr_mut(&mut s.part_l).ptr_mut(&mut s.part_o).int(nh).int(nkv).int(bs).int(window).float(scale).int(parts as i32);
            let k = if tc { k.ptr(&x.io.sel) } else { k.null() };
            unsafe { k.run(Shape { grid: (short as u32, nkv as u32, parts), block: 32, pdl: true }) }?;
            let k = kernel(&st, pkg.get("attention_decode_merge")?).ptr(&x.io.positions);
            let k = match &lw.sinks {
                Some(sinks) => k.ptr(sinks),
                None => k.null(),
            };
            let k = k.ptr(&s.part_m).ptr(&s.part_l).ptr(&s.part_o).ptr_mut(&mut s.attn).int(nh).int(window).int(parts as i32);
            let k = if tc { k.ptr(&x.io.sel) } else { k.null() };
            unsafe { k.run(Shape { grid: (short as u32, nh as u32, 1), block: 64, pdl: true }) }?;
        } else if use4 {
            let fused = fused_parts(short, nh as usize) as u32;
            let k = kernel(&st, pkg.get("attention_fused4_bf16")?).ptr(&s.qkv).ptr(&x.io.positions).ptr(&x.io.tok_bt).ptr(&x.io.tables[g]).ptr(&x.k_cache[layer]).ptr(&x.v_cache[layer]);
            let k = match &lw.sinks {
                Some(sinks) => k.ptr(sinks),
                None => k.null(),
            };
            let k = k.ptr_mut(&mut s.part_m).ptr_mut(&mut s.part_l).ptr_mut(&mut s.part_o).ptr_mut(&mut s.attn).ptr_mut(&mut s.tick).int(nh).int(nkv).int(bs).int(window).float(scale).int(fused as i32);
            let k = if tc { k.ptr(&x.io.sel) } else { k.null() };
            unsafe { k.run(Shape { grid: (short as u32, (nh / 4) as u32, fused), block: 128, pdl: true }) }?;
        } else {
        unsafe {
            kernel(&st, pkg.get("attention_part_bf16")?)
                .ptr(&s.qkv)
                .ptr(&x.io.positions)
                .ptr(&x.io.tok_bt)
                .ptr(&x.io.tables[g])
                .ptr(&x.k_cache[layer])
                .ptr(&x.v_cache[layer])
                .ptr_mut(&mut s.part_m)
                .ptr_mut(&mut s.part_l)
                .ptr_mut(&mut s.part_o)
                .int(nh)
                .int(nkv)
                .int(d)
                .int(bs)
                .int(window)
                .float(scale)
                .int(parts as i32)
                .run(Shape { grid: (tn, nh as u32, parts), block: 128, pdl: true })
        }?;
        let k = kernel(&st, pkg.get("attention_reduce_bf16")?).ptr(&s.part_m).ptr(&s.part_l).ptr(&s.part_o);
        let k = match &lw.sinks {
            Some(sinks) => k.ptr(sinks),
            None => k.null(),
        };
        unsafe { k.ptr_mut(&mut s.attn).int(nh).int(d).int(parts as i32).run(Shape { grid: (tn, nh as u32, 1), block: 128, pdl: true }) }?;
        }

        if let Some(row) = x.probe.row {
            let at = (layer * x.probe.max_blocks) as i32;
            let k = kernel(&st, pkg.get("attention_block_mass")?).ptr(&s.qkv).ptr(&x.io.positions).ptr(&x.io.tok_bt).ptr(&x.io.tables[g]).ptr(&x.k_cache[layer]);
            let k = match &lw.sinks {
                Some(sinks) => k.ptr(sinks),
                None => k.null(),
            };
            unsafe { k.ptr_mut(&mut x.probe.mass).ptr_mut(&mut x.probe.sink).int(row).int(at).int(layer as i32).int(nh).int(nkv).int(d).int(bs).int(window).float(scale).run(Shape { grid: (nh as u32, 1, 1), block: 256, pdl: false }) }?;
        }

        x.marks.op(&st, "o")?;
        if gemv_ok(t, x.spec.hidden, (nh * d) as usize) {
            unsafe { kernel(&st, pkg.get("gemv_bf16_mma")?).ptr(&s.attn).ptr(&lw.o).ptr_mut(&mut s.delta).int(t as i32).int(h).int(nh * d).int(1).run(Shape { grid: ((x.spec.hidden / 16) as u32, 1, 1), block: 256, pdl: true }) }?;
        } else {
            x.gemm.bf16_f32(&s.attn, &lw.o, &mut s.delta, t, x.spec.hidden, (nh * d) as usize)?;
        }
        let obias = lw.o_bias.as_ref().context("gpt-oss has an output bias")?;

        // Experts: norm (with the attention residual add), router, top-k, gate/up, SwiGLU, down,
        // weighted sum.
        x.marks.op(&st, "norm")?;
        let tc = {
            let Ffn::Moe { top_k, inter, .. } = &lw.ffn;
            let (pairs, i) = ((t * *top_k) as u32, *inter as i32);
            (16..=128).contains(&pairs) && i % 64 == 0 && h % 64 == 0 && i / 32 <= 96 && h / 32 <= 96 && (h / 32) % 10 == 0 && (i / 32) % 10 == 0
        };
        if fast {
            unsafe { kernel(&st, pkg.get("add_bias_rmsnorm_q8_bf16")?).ptr_mut(&mut s.resid).ptr(&s.delta).ptr(obias).ptr(&lw.ffn_norm).ptr_mut(&mut s.normed).ptr_mut(&mut s.xq).ptr_mut(&mut s.xd).int(h).float(eps).int(tc as i32).run(rows1k) }?;
        } else {
            unsafe { kernel(&st, pkg.get("add_bias_rmsnorm_bf16")?).ptr_mut(&mut s.resid).ptr(&s.delta).ptr(obias).ptr(&lw.ffn_norm).ptr_mut(&mut s.normed).int(h).float(eps).run(rows) }?;
        }

        let Ffn::Moe { router, router_bias, gu_blocks, gu_scales, gu_bias, down_blocks, down_scales, down_bias, n_experts, top_k, inter, alpha, limit } = &lw.ffn;
        let (e, k, i) = (*n_experts as i32, *top_k as i32, *inter as i32);
        let pairs = (t * *top_k) as u32;

        x.marks.op(&st, "moe.router")?;
        let bias = router_bias.as_ref().context("gpt-oss has a router bias")?;
        if gemv_ok(t, *n_experts, x.spec.hidden) && *n_experts <= 256 {
            unsafe { kernel(&st, pkg.get("gemv_bf16_mma")?).ptr(&s.normed).ptr(router).ptr_mut(&mut s.router_parts).int(t as i32).int(e).int(h).int(ROUTER_KS as i32).run(Shape { grid: ((*n_experts / 16) as u32, ROUTER_KS as u32, 1), block: 256, pdl: true }) }?;
            x.marks.op(&st, "moe.topk")?;
            unsafe { kernel(&st, pkg.get("topk_softmax_bias_parts")?).ptr(&s.router_parts).int(ROUTER_KS as i32).int(t as i32 * e).ptr(bias).ptr_mut(&mut s.topk_idx).ptr_mut(&mut s.topk_w).int(e).int(k).run(Shape::blocks(tn, 32).pdl()) }?;
        } else {
            x.gemm.bf16_f32(&s.normed, router, &mut s.router, t, *n_experts, x.spec.hidden)?;
            x.marks.op(&st, "moe.topk")?;
            unsafe { kernel(&st, pkg.get("topk_softmax_bias")?).ptr(&s.router).ptr(bias).ptr_mut(&mut s.topk_idx).ptr_mut(&mut s.topk_w).int(e).int(k).run(Shape::blocks(tn, 32).pdl()) }?;
        }

        x.marks.op(&st, "moe.gate_up")?;
        let groups_h = (h as u32) / 32;
        if tc && !fast {
            unsafe { kernel(&st, pkg.get("quantize_q8x2_bf16")?).ptr(&s.normed).ptr_mut(&mut s.xq).ptr_mut(&mut s.xq2).ptr_mut(&mut s.xd).int(h).run(Shape { grid: (tn, groups_h.div_ceil(8), 1), block: 256, pdl: true }) }?;
        } else if !fast {
            unsafe { kernel(&st, pkg.get("quantize_q8_bf16")?).ptr(&s.normed).ptr_mut(&mut s.xq).ptr_mut(&mut s.xd).int(h).run(Shape { grid: (tn, groups_h.div_ceil(8), 1), block: 256, pdl: true }) }?;
        }
        let gg = !tc && pairs > 128 && h % 64 == 0 && i % 64 == 0 && *n_experts <= 256;
        if gg {
            unsafe { kernel(&st, pkg.get("moe_group_pairs")?).ptr(&s.topk_idx).int(pairs as i32).int(e).ptr_mut(&mut s.gsorted).ptr_mut(&mut s.gtiles).run(Shape { grid: (1, 1, 1), block: 1024, pdl: true }) }?;
            let mt = (pairs as usize).div_ceil(64) as u32 + *n_experts as u32;
            unsafe { kernel(&st, pkg.get("moe_gate_up_swiglu_gemm")?).ptr(&s.normed).ptr(&s.gsorted).ptr(&s.gtiles).ptr(gu_blocks).ptr(gu_scales).ptr(gu_bias).ptr_mut(&mut s.gact).int(h).int(i).int(k).float(*alpha).float(*limit).run(Shape { grid: ((2 * *inter as u32).div_ceil(256), mt, 1), block: 256, pdl: true }) }?;
            x.marks.op(&st, "moe.down")?;
            unsafe { kernel(&st, pkg.get("moe_down_gemm")?).ptr(&s.gact).ptr(&s.gsorted).ptr(&s.gtiles).ptr(down_blocks).ptr(down_scales).ptr(down_bias).ptr_mut(&mut s.expert_out).int(h).int(i).run(Shape { grid: ((h as u32).div_ceil(128), mt, 1), block: 256, pdl: true }) }?;
        }
        let em = !tc && (pairs as usize) >= *n_experts && (h / 32) <= 96 && (i / 32) <= 96;
        if gg {
        } else if tc {
            let shape = Shape { grid: ((*inter as u32) / 32, *n_experts as u32, 1), block: 128, pdl: true };
            unsafe {
                kernel(&st, pkg.get("moe_gate_up_swiglu_q8_tc")?)
                    .ptr(&s.xq)
                    .ptr(&s.xq2)
                    .ptr(&s.xd)
                    .ptr(&s.topk_idx)
                    .ptr(gu_blocks)
                    .ptr(gu_scales)
                    .ptr(gu_bias)
                    .ptr_mut(&mut s.aq)
                    .ptr_mut(&mut s.aq2)
                    .ptr_mut(&mut s.ad)
                    .int(h)
                    .int(i)
                    .int(k)
                    .float(*alpha)
                    .float(*limit)
                    .int(pairs as i32)
                    .run(shape)
            }?;
        } else if em {
            let shape = Shape { grid: ((*inter as u32) / 32, *n_experts as u32, 1), block: 256, pdl: true };
            unsafe {
                kernel(&st, pkg.get("moe_gate_up_swiglu_q8_em")?)
                    .ptr(&s.xq)
                    .ptr(&s.xd)
                    .ptr(&s.topk_idx)
                    .ptr(gu_blocks)
                    .ptr(gu_scales)
                    .ptr(gu_bias)
                    .ptr_mut(&mut s.aq)
                    .ptr_mut(&mut s.ad)
                    .int(h)
                    .int(i)
                    .int(k)
                    .float(*alpha)
                    .float(*limit)
                    .int(pairs as i32)
                    .run(shape)
            }?;
        } else {
            let shape = Shape { grid: (pairs, (*inter as u32) / 32, 1), block: 256, pdl: true };
            unsafe {
                kernel(&st, pkg.get("moe_gate_up_swiglu_q8")?)
                    .ptr(&s.xq)
                    .ptr(&s.xd)
                    .ptr(&s.topk_idx)
                    .ptr(gu_blocks)
                    .ptr(gu_scales)
                    .ptr(gu_bias)
                    .ptr_mut(&mut s.aq)
                    .ptr_mut(&mut s.ad)
                    .int(h)
                    .int(i)
                    .int(k)
                    .float(*alpha)
                    .float(*limit)
                    .run(shape)
            }?;
        }

        if !gg { x.marks.op(&st, "moe.down")?; }
        if gg {
        } else if tc {
            let shape = Shape { grid: ((h as u32) / 64, *n_experts as u32, 1), block: 128, pdl: true };
            unsafe { kernel(&st, pkg.get("moe_down_q8_tc")?).ptr(&s.aq).ptr(&s.aq2).ptr(&s.ad).ptr(&s.topk_idx).ptr(down_blocks).ptr(down_scales).ptr(down_bias).ptr_mut(&mut s.expert_out).int(h).int(i).int(pairs as i32).run(shape) }?;
        } else if em {
            let shape = Shape { grid: ((h as u32).div_ceil(16), *n_experts as u32, 1), block: 256, pdl: true };
            unsafe { kernel(&st, pkg.get("moe_down_q8_em")?).ptr(&s.aq).ptr(&s.ad).ptr(&s.topk_idx).ptr(down_blocks).ptr(down_scales).ptr(down_bias).ptr_mut(&mut s.expert_out).int(h).int(i).int(pairs as i32).run(shape) }?;
        } else {
            let shape = Shape { grid: (pairs, (h as u32).div_ceil(16), 1), block: 256, pdl: true };
            unsafe { kernel(&st, pkg.get("moe_down_q8")?).ptr(&s.aq).ptr(&s.ad).ptr(&s.topk_idx).ptr(down_blocks).ptr(down_scales).ptr(down_bias).ptr_mut(&mut s.expert_out).int(h).int(i).run(shape) }?;
        }

        if layer + 1 == w.layers.len() {
            x.marks.op(&st, "moe.combine")?;
            unsafe { kernel(&st, pkg.get("moe_combine")?).ptr(&s.expert_out).ptr(&s.topk_w).ptr_mut(&mut s.delta).int(h).int(k).run(rows) }?;
        }
    }

    if ns == 0 {
        return Ok(());
    }
    let sampled = Shape::blocks(ns as u32, 256).pdl();

    // The sampled rows: last residual add, final norm, logits, sample.
    x.marks.op(&st, "gather")?;
    unsafe { kernel(&st, pkg.get("gather_add_f32")?).ptr(&s.resid).ptr(&s.delta).ptr(&x.io.sample_rows).ptr_mut(&mut s.last).int(h).run(sampled) }?;

    x.marks.op(&st, "norm")?;
    unsafe { kernel(&st, pkg.get(if fast { "rmsnorm_fast" } else { "rmsnorm_bf16" })?).ptr(&s.last).ptr(&w.final_norm).ptr_mut(&mut s.last_bf16).int(h).float(eps).run(if fast { Shape { grid: (ns as u32, 1, 1), block: 1024, pdl: true } } else { sampled }) }?;

    x.marks.op(&st, "lm_head")?;
    x.gemm.bf16_f32(&s.last_bf16, &w.lm_head, &mut x.io.logits, ns, x.spec.vocab_size, x.spec.hidden)?;

    x.marks.op(&st, "sample")?;
    let v = x.spec.vocab_size as i32;
    let words = x.spec.vocab_size.div_ceil(32) as i32;
    unsafe {
        kernel(&st, pkg.get("sample_partial")?)
            .ptr(&x.io.logits)
            .ptr(&x.io.temperature)
            .ptr(&x.io.seeds)
            .ptr(&x.io.masked)
            .ptr(&x.io.allow)
            .int(words)
            .ptr(&x.io.top_k)
            .ptr(&x.io.top_p)
            .ptr_mut(&mut s.samp_m)
            .ptr_mut(&mut s.samp_z)
            .ptr_mut(&mut s.samp_v)
            .ptr_mut(&mut s.samp_i)
            .int(v)
            .run(Shape { grid: (ns as u32, SAMPLE_SPLIT as u32, 1), block: 256, pdl: true })
    }?;
    unsafe {
        kernel(&st, pkg.get("sample_final")?)
            .ptr(&x.io.logits)
            .ptr(&x.io.temperature)
            .ptr(&x.io.seeds)
            .ptr(&x.io.masked)
            .ptr(&x.io.allow)
            .int(words)
            .ptr(&x.io.top_k)
            .ptr(&x.io.top_p)
            .ptr(&s.samp_m)
            .ptr(&s.samp_z)
            .ptr(&s.samp_v)
            .ptr(&s.samp_i)
            .ptr_mut(&mut x.io.tokens_out)
            .ptr_mut(&mut x.io.logprobs_out)
            .int(v)
            .run(Shape::blocks(ns as u32, 1024).pdl())
    }?;
    Ok(())
}
