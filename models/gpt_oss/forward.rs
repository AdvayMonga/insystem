// gpt-oss on one GPU: the forward pass over `t` staged tokens with `ns` sampled rows, queued on
// the executor's stream as kernel launches from `pkg` (built from `kernels/` beside this file)
// and cuBLAS matmuls. Every launch states its own grid and block size. `x.marks.op` names the op
// that follows, for op timing.
//
// The residual stream, projection outputs and routing are f32; weights, the KV cache and matmul
// inputs are bf16.

use std::sync::Arc;

use anyhow::Context;
use insystem_gpu::cudarc::driver::{LaunchConfig, PushKernelArg};
use insystem_gpu::KernelPackage;

use crate::weights::Ffn;
use crate::CudaExecutor;

fn grid(n: u32, block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (n, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

pub(crate) fn forward(x: &mut CudaExecutor, pkg: &KernelPackage, t: usize, ns: usize) -> anyhow::Result<()> {
    let st = Arc::clone(&x.stream);
    let h = x.spec.hidden as i32;
    let eps = x.spec.norm_eps;
    let a = x.spec.layers[0].attn.clone();
    let (nh, nkv, d) = (a.n_heads as i32, a.n_kv_heads as i32, a.head_dim as i32);
    let bs = x.cfg.block_size as i32;
    let (n, tn) = (t as i32, t as u32);
    let null = 0u64;

    x.marks.op(&st, "fill")?;
    let mut b = st.launch_builder(pkg.get("fill_tokens")?);
    b.arg(&mut x.s.token_ids).arg(&x.s.fill_src).arg(&x.s.tokens_out).arg(&n);
    unsafe { b.launch(grid(tn.div_ceil(256), 256)) }?;

    x.marks.op(&st, "embed")?;
    let mut b = st.launch_builder(pkg.get("embed_bf16")?);
    b.arg(&x.s.token_ids).arg(&x.w.embed).arg(&mut x.s.resid).arg(&h);
    unsafe { b.launch(grid(tn, 256)) }?;

    for layer in 0..x.spec.layers.len() {
        let g = x.layer_group[layer];

        // Attention: norm (with the previous layer's residual add), q/k/v, RoPE, KV write,
        // attention over the cache, output projection.
        x.marks.op(&st, "norm")?;
        if layer == 0 {
            let mut b = st.launch_builder(pkg.get("rmsnorm_bf16")?);
            b.arg(&x.s.resid).arg(&x.w.layers[layer].attn_norm).arg(&mut x.s.normed).arg(&h).arg(&eps);
            unsafe { b.launch(grid(tn, 256)) }?;
        } else {
            let mut b = st.launch_builder(pkg.get("add_rmsnorm_bf16")?);
            b.arg(&mut x.s.resid).arg(&x.s.delta).arg(&x.w.layers[layer].attn_norm).arg(&mut x.s.normed).arg(&h).arg(&eps);
            unsafe { b.launch(grid(tn, 256)) }?;
        }

        x.marks.op(&st, "qkv")?;
        let lw = &x.w.layers[layer];
        let qkv_n = lw.qkv_n as i32;
        x.gemm.bf16_f32(&x.s.normed, &lw.qkv, &mut x.s.qkv, t, lw.qkv_n, x.spec.hidden)?;
        let mut b = st.launch_builder(pkg.get("bias_add_f32")?);
        b.arg(&mut x.s.qkv).arg(lw.qkv_bias.as_ref().context("gpt-oss has q/k/v biases")?).arg(&qkv_n);
        unsafe { b.launch(grid(tn, 256)) }?;

        x.marks.op(&st, "rope")?;
        let mut b = st.launch_builder(pkg.get("rope_f32")?);
        b.arg(&mut x.s.qkv).arg(&x.s.positions).arg(&x.inv_freq).arg(&x.rope_scale).arg(&nh).arg(&nkv).arg(&d);
        unsafe { b.launch(grid(tn, 256)) }?;

        x.marks.op(&st, "kv_write")?;
        let mut b = st.launch_builder(pkg.get("kv_write_bf16")?);
        b.arg(&x.s.qkv).arg(&x.s.slots[g]).arg(&mut x.k_cache[layer]).arg(&mut x.v_cache[layer]).arg(&nh).arg(&nkv).arg(&d).arg(&bs);
        unsafe { b.launch(grid(tn, 256)) }?;

        x.marks.op(&st, "attention")?;
        let window = x.spec.layers[layer].attn.sliding_window.unwrap_or(0) as i32;
        let scale = 1.0 / (d as f32).sqrt();
        let mut b = st.launch_builder(pkg.get("attention_bf16")?);
        b.arg(&x.s.qkv).arg(&x.s.positions).arg(&x.s.tok_bt).arg(&x.s.tables[g]).arg(&x.k_cache[layer]).arg(&x.v_cache[layer]);
        match &x.w.layers[layer].sinks {
            Some(s) => b.arg(s),
            None => b.arg(&null),
        };
        b.arg(&mut x.s.attn).arg(&nh).arg(&nkv).arg(&d).arg(&bs).arg(&window).arg(&scale);
        unsafe { b.launch(LaunchConfig { grid_dim: (tn, nh as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }?;

        x.marks.op(&st, "o")?;
        let lw = &x.w.layers[layer];
        x.gemm.bf16_f32(&x.s.attn, &lw.o, &mut x.s.delta, t, x.spec.hidden, (nh * d) as usize)?;
        let mut b = st.launch_builder(pkg.get("bias_add_f32")?);
        b.arg(&mut x.s.delta).arg(lw.o_bias.as_ref().context("gpt-oss has an output bias")?).arg(&h);
        unsafe { b.launch(grid(tn, 256)) }?;

        // Experts: norm (with the attention residual add), router, top-k, gate/up, SwiGLU, down,
        // weighted sum.
        x.marks.op(&st, "norm")?;
        let mut b = st.launch_builder(pkg.get("add_rmsnorm_bf16")?);
        b.arg(&mut x.s.resid).arg(&x.s.delta).arg(&x.w.layers[layer].ffn_norm).arg(&mut x.s.normed).arg(&h).arg(&eps);
        unsafe { b.launch(grid(tn, 256)) }?;

        let Ffn::Moe { router, router_bias, gu_blocks, gu_scales, gu_bias, down_blocks, down_scales, down_bias, n_experts, top_k, inter, alpha, limit } = &x.w.layers[layer].ffn;
        let (e, k, i) = (*n_experts as i32, *top_k as i32, *inter as i32);
        let pairs = (t * *top_k) as u32;

        x.marks.op(&st, "moe.router")?;
        x.gemm.bf16_f32(&x.s.normed, router, &mut x.s.router, t, *n_experts, x.spec.hidden)?;
        let mut b = st.launch_builder(pkg.get("bias_add_f32")?);
        b.arg(&mut x.s.router).arg(router_bias.as_ref().context("gpt-oss has a router bias")?).arg(&e);
        unsafe { b.launch(grid(tn, 128)) }?;

        x.marks.op(&st, "moe.topk")?;
        let mut b = st.launch_builder(pkg.get("topk_softmax")?);
        b.arg(&x.s.router).arg(&mut x.s.topk_idx).arg(&mut x.s.topk_w).arg(&e).arg(&k);
        unsafe { b.launch(grid(tn, 32)) }?;

        x.marks.op(&st, "moe.gate_up")?;
        let mut b = st.launch_builder(pkg.get("moe_gate_up_mxfp4")?);
        b.arg(&x.s.normed).arg(&x.s.topk_idx).arg(gu_blocks).arg(gu_scales).arg(gu_bias).arg(&mut x.s.gate_up).arg(&h).arg(&i).arg(&k);
        unsafe { b.launch(LaunchConfig { grid_dim: (pairs, (2 * *inter as u32).div_ceil(256), 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;

        x.marks.op(&st, "moe.swiglu")?;
        let mut b = st.launch_builder(pkg.get("clamped_swiglu")?);
        b.arg(&x.s.gate_up).arg(&mut x.s.act).arg(&i).arg(alpha).arg(limit);
        unsafe { b.launch(grid(pairs, 256)) }?;

        x.marks.op(&st, "moe.down")?;
        let mut b = st.launch_builder(pkg.get("moe_down_mxfp4")?);
        b.arg(&x.s.act).arg(&x.s.topk_idx).arg(down_blocks).arg(down_scales).arg(down_bias).arg(&mut x.s.expert_out).arg(&h).arg(&i);
        unsafe { b.launch(LaunchConfig { grid_dim: (pairs, (h as u32).div_ceil(256), 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;

        x.marks.op(&st, "moe.combine")?;
        let mut b = st.launch_builder(pkg.get("moe_combine")?);
        b.arg(&x.s.expert_out).arg(&x.s.topk_w).arg(&mut x.s.delta).arg(&h).arg(&k);
        unsafe { b.launch(grid(tn, 256)) }?;
    }

    if ns == 0 {
        return Ok(());
    }
    let nsn = ns as u32;

    // The sampled rows: last residual add, final norm, logits, sample.
    x.marks.op(&st, "gather")?;
    let mut b = st.launch_builder(pkg.get("gather_add_f32")?);
    b.arg(&x.s.resid).arg(&x.s.delta).arg(&x.s.sample_rows).arg(&mut x.s.last).arg(&h);
    unsafe { b.launch(grid(nsn, 256)) }?;

    x.marks.op(&st, "norm")?;
    let mut b = st.launch_builder(pkg.get("rmsnorm_bf16")?);
    b.arg(&x.s.last).arg(&x.w.final_norm).arg(&mut x.s.last_bf16).arg(&h).arg(&eps);
    unsafe { b.launch(grid(nsn, 256)) }?;

    x.marks.op(&st, "lm_head")?;
    x.gemm.bf16_f32(&x.s.last_bf16, &x.w.lm_head, &mut x.s.logits, ns, x.spec.vocab_size, x.spec.hidden)?;

    x.marks.op(&st, "sample")?;
    let v = x.spec.vocab_size as i32;
    let words = x.spec.vocab_size.div_ceil(32) as i32;
    let mut b = st.launch_builder(pkg.get("sample_rows")?);
    b.arg(&x.s.logits).arg(&x.s.temperature).arg(&x.s.seeds).arg(&x.s.masked).arg(&x.s.allow).arg(&words).arg(&mut x.s.tokens_out).arg(&mut x.s.logprobs_out).arg(&v);
    unsafe { b.launch(grid(nsn, 1024)) }?;
    Ok(())
}
