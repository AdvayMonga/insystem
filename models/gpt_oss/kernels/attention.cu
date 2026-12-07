// Paged KV cache writes and causal attention over it. The cache is bf16, laid out
// [block][kv head][slot][d]; a token at position p is in block table entry p / block_size.
#include "common.cuh"

__device__ __forceinline__ size_t kv_offset(int block, int g, int slot, int n_kv, int bs, int d) {
    return (((size_t)block * n_kv + g) * bs + slot) * d;
}

// Writes each token's k and v (from qkv, f32) into its slot. Grid: tokens; block: n_kv * d or fewer.
extern "C" __global__ void kv_write_bf16(const float* qkv, const int* slots, __nv_bfloat16* kc, __nv_bfloat16* vc, int n_heads, int n_kv, int d, int bs) {
    pdl_wait();
    const float* row = qkv + (size_t)blockIdx.x * (n_heads + 2 * n_kv) * d;
    int slot = slots[blockIdx.x], block = slot / bs, s = slot % bs;
    if (slot < 0) return;
    for (int i = threadIdx.x; i < n_kv * d; i += blockDim.x) {
        int g = i / d, j = i % d;
        size_t o = kv_offset(block, g, s, n_kv, bs, d) + j;
        kc[o] = __float2bfloat16(row[n_heads * d + i]);
        vc[o] = __float2bfloat16(row[(n_heads + n_kv) * d + i]);
    }
}

// out[t, h] = softmax over keys [lo, p] of q.k * scale (plus a sink logit in the denominator if
// `sinks`) applied to v, with p = positions[t] and lo = p - window + 1 (0 if window == 0).
// tok_bt[t] is the offset of t's sequence's block table in `tables`. d <= 128.
// Grid: (tokens, n_heads); block: 128.
extern "C" __global__ void attention_bf16(const float* qkv, const int* positions, const int* tok_bt, const int* tables, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                          const __nv_bfloat16* sinks, __nv_bfloat16* out, int n_heads, int n_kv, int d, int bs, int window, float scale) {
    __shared__ float s32[32];
    __shared__ float q[128];
    __shared__ float acc[128][33];
    pdl_wait();
    int t = blockIdx.x, h = blockIdx.y, g = h / (n_heads / n_kv);
    const float* qrow = qkv + (size_t)t * (n_heads + 2 * n_kv) * d + h * d;
    for (int j = threadIdx.x; j < d; j += blockDim.x) q[j] = qrow[j] * scale;
    __syncthreads();
    int p = positions[t], lo = window > 0 ? max(0, p - window + 1) : 0;
    const int* table = tables + tok_bt[t];
    // Pass 1: the largest logit.
    float m = sinks ? bf(sinks[h]) : -INFINITY;
    for (int k = lo + threadIdx.x; k <= p; k += blockDim.x) {
        const __nv_bfloat16* kr = kc + kv_offset(table[k / bs], g, k % bs, n_kv, bs, d);
        float s = 0.f;
        for (int j = 0; j < d; j++) s += q[j] * bf(kr[j]);
        m = fmaxf(m, s);
    }
    m = block_max(m, s32);
    // Pass 2: the denominator and the weighted values, per thread, then summed.
    float l = 0.f, o[128];
    for (int j = 0; j < d; j++) o[j] = 0.f;
    for (int k = lo + threadIdx.x; k <= p; k += blockDim.x) {
        size_t off = kv_offset(table[k / bs], g, k % bs, n_kv, bs, d);
        float s = 0.f;
        for (int j = 0; j < d; j++) s += q[j] * bf(kc[off + j]);
        float e = __expf(s - m);
        l += e;
        for (int j = 0; j < d; j++) o[j] += e * bf(vc[off + j]);
    }
    l = block_sum(l, s32);
    if (sinks) l += __expf(bf(sinks[h]) - m);
    // Sum o over the block's threads: 32 at a time through shared memory.
    __nv_bfloat16* orow = out + ((size_t)t * n_heads + h) * d;
    for (int j0 = 0; j0 < d; j0 += 32) {
        for (int j = 0; j < 32 && j0 + j < d; j++) {
            float v = o[j0 + j];
            for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffff, v, s);
            if ((threadIdx.x & 31) == 0) acc[j][threadIdx.x >> 5] = v;
        }
        __syncthreads();
        if (threadIdx.x < 32 && j0 + threadIdx.x < d) {
            float v = 0.f;
            for (int w = 0; w < (int)(blockDim.x >> 5); w++) v += acc[threadIdx.x][w];
            orow[j0 + threadIdx.x] = __float2bfloat16(v / l);
        }
        __syncthreads();
    }
}
