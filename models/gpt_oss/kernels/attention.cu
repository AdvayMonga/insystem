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

// Split-K attention. Keys [lo, p] are split into `parts` contiguous partitions; each block
// computes one partition's max logit, softmax denominator and unnormalized output. d <= 128,
// d % 4 == 0. Grid: (tokens, n_heads, parts); block: 128 (8 groups of 16 threads, one key per group).
extern "C" __global__ void attention_part_bf16(const float* qkv, const int* positions, const int* tok_bt, const int* tables, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                               float* pm, float* pl, float* po, int n_heads, int n_kv, int d, int bs, int window, float scale, int parts) {
    __shared__ float sm[8], sl[8];
    __shared__ float so[8][128];
    pdl_wait();
    int t = blockIdx.x, h = blockIdx.y, part = blockIdx.z, g = h / (n_heads / n_kv);
    int lane = threadIdx.x & 31, sub = lane & 15, grp = threadIdx.x >> 4;
    unsigned mask = 0xffffu << (lane & 16);
    int p = positions[t], lo = window > 0 ? max(0, p - window + 1) : 0;
    int n = p - lo + 1, chunk = (n + parts - 1) / parts;
    int k0 = lo + part * chunk, k1 = min(p + 1, k0 + chunk);
    const float* qrow = qkv + (size_t)t * (n_heads + 2 * n_kv) * d + h * d;
    float q[8], o[8];
#pragma unroll
    for (int c = 0; c < 2; c++) {
        int j = sub * 4 + c * 64;
        float4 v = j < d ? *reinterpret_cast<const float4*>(qrow + j) : make_float4(0.f, 0.f, 0.f, 0.f);
        q[4 * c] = v.x * scale;
        q[4 * c + 1] = v.y * scale;
        q[4 * c + 2] = v.z * scale;
        q[4 * c + 3] = v.w * scale;
#pragma unroll
        for (int i = 0; i < 4; i++) o[4 * c + i] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    const int* table = tables + tok_bt[t];
    for (int k = k0 + grp; k < k1; k += 8) {
        size_t off = kv_offset(table[k / bs], g, k % bs, n_kv, bs, d);
        float s = 0.f;
        float vv[8];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            int j = sub * 4 + c * 64;
            if (j < d) {
                uint2 rk = *reinterpret_cast<const uint2*>(kc + off + j);
                uint2 rv = *reinterpret_cast<const uint2*>(vc + off + j);
                float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rk.x));
                float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rk.y));
                float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
                float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
                s += q[4 * c] * a.x + q[4 * c + 1] * a.y + q[4 * c + 2] * b.x + q[4 * c + 3] * b.y;
                vv[4 * c] = va.x;
                vv[4 * c + 1] = va.y;
                vv[4 * c + 2] = vb.x;
                vv[4 * c + 3] = vb.y;
            } else {
#pragma unroll
                for (int i = 0; i < 4; i++) vv[4 * c + i] = 0.f;
            }
        }
#pragma unroll
        for (int x = 8; x > 0; x >>= 1) s += __shfl_xor_sync(mask, s, x);
        float mn = fmaxf(m, s), cr = __expf(m - mn), e = __expf(s - mn);
        l = l * cr + e;
#pragma unroll
        for (int i = 0; i < 8; i++) o[i] = o[i] * cr + e * vv[i];
        m = mn;
    }
    if (sub == 0) {
        sm[grp] = m;
        sl[grp] = l;
    }
#pragma unroll
    for (int c = 0; c < 2; c++) {
        int j = sub * 4 + c * 64;
        if (j < d) {
#pragma unroll
            for (int i = 0; i < 4; i++) so[grp][j + i] = o[4 * c + i];
        }
    }
    __syncthreads();
    float M = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; i++) M = fmaxf(M, sm[i]);
    size_t idx = ((size_t)t * n_heads + h) * parts + part;
    float L = 0.f, acc = 0.f;
    int j = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float sc = sm[i] == -INFINITY ? 0.f : __expf(sm[i] - M);
        L += sl[i] * sc;
        if (j < d) acc += so[i][j] * sc;
    }
    if (threadIdx.x == 0) {
        pm[idx] = M;
        pl[idx] = L;
    }
    if (j < d) po[idx * d + j] = acc;
}

// Split-K attention for d == 64 sharing K/V across 4 query heads of one kv group, with a fused
// ticket-based reduce: the last block of each (token, head group) merges the partitions.
// Grid: (tokens, n_heads / 4, parts); block: 128 (8 groups of 16 threads, one key per group).
extern "C" __global__ void attention_fused4_bf16(const float* qkv, const int* positions, const int* tok_bt, const int* tables, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                                 const __nv_bfloat16* sinks, float* pm, float* pl, float* po, __nv_bfloat16* out, unsigned* tick,
                                                 int n_heads, int n_kv, int bs, int window, float scale, int parts) {
    __shared__ float sm[8][4], sl[8][4];
    __shared__ float so[8][4][64];
    __shared__ int is_last;
    pdl_wait();
    const int d = 64;
    int t = blockIdx.x, hb = blockIdx.y, part = blockIdx.z, h0 = hb * 4, g = h0 / (n_heads / n_kv);
    int lane = threadIdx.x & 31, sub = lane & 15, grp = threadIdx.x >> 4;
    unsigned mask = 0xffffu << (lane & 16);
    int p = positions[t], lo = window > 0 ? max(0, p - window + 1) : 0;
    int n = p - lo + 1, chunk = (n + parts - 1) / parts;
    int k0 = lo + part * chunk, k1 = min(p + 1, k0 + chunk);
    const float* qrow = qkv + (size_t)t * (n_heads + 2 * n_kv) * d + h0 * d;
    float q[4][4], o[4][4], m[4], l[4];
#pragma unroll
    for (int hh = 0; hh < 4; hh++) {
        float4 v = *reinterpret_cast<const float4*>(qrow + hh * d + sub * 4);
        q[hh][0] = v.x * scale;
        q[hh][1] = v.y * scale;
        q[hh][2] = v.z * scale;
        q[hh][3] = v.w * scale;
#pragma unroll
        for (int i = 0; i < 4; i++) o[hh][i] = 0.f;
        m[hh] = -INFINITY;
        l[hh] = 0.f;
    }
    const int* table = tables + tok_bt[t];
    for (int k = k0 + grp; k < k1; k += 8) {
        size_t off = kv_offset(table[k / bs], g, k % bs, n_kv, bs, d);
        uint2 rk = *reinterpret_cast<const uint2*>(kc + off + sub * 4);
        uint2 rv = *reinterpret_cast<const uint2*>(vc + off + sub * 4);
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rk.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rk.y));
        float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
        float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
        float kx[4] = {a.x, a.y, b.x, b.y};
        float vx[4] = {va.x, va.y, vb.x, vb.y};
        float s[4];
#pragma unroll
        for (int hh = 0; hh < 4; hh++) s[hh] = q[hh][0] * kx[0] + q[hh][1] * kx[1] + q[hh][2] * kx[2] + q[hh][3] * kx[3];
#pragma unroll
        for (int x = 8; x > 0; x >>= 1) {
#pragma unroll
            for (int hh = 0; hh < 4; hh++) s[hh] += __shfl_xor_sync(mask, s[hh], x);
        }
#pragma unroll
        for (int hh = 0; hh < 4; hh++) {
            float mn = fmaxf(m[hh], s[hh]), cr = __expf(m[hh] - mn), e = __expf(s[hh] - mn);
            l[hh] = l[hh] * cr + e;
#pragma unroll
            for (int i = 0; i < 4; i++) o[hh][i] = o[hh][i] * cr + e * vx[i];
            m[hh] = mn;
        }
    }
    if (sub == 0) {
#pragma unroll
        for (int hh = 0; hh < 4; hh++) {
            sm[grp][hh] = m[hh];
            sl[grp][hh] = l[hh];
        }
    }
#pragma unroll
    for (int hh = 0; hh < 4; hh++)
#pragma unroll
        for (int i = 0; i < 4; i++) so[grp][hh][sub * 4 + i] = o[hh][i];
    __syncthreads();
    for (int e = threadIdx.x; e < 256; e += 128) {
        int hh = e >> 6, j = e & 63;
        float M = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; i++) M = fmaxf(M, sm[i][hh]);
        float L = 0.f, acc = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float sc = sm[i][hh] == -INFINITY ? 0.f : __expf(sm[i][hh] - M);
            L += sl[i][hh] * sc;
            acc += so[i][hh][j] * sc;
        }
        size_t idx = ((size_t)t * n_heads + h0 + hh) * parts + part;
        if (j == 0) {
            pm[idx] = M;
            pl[idx] = L;
        }
        po[idx * d + j] = acc;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned tk = atomicAdd(&tick[t * gridDim.y + hb], 1u);
        is_last = (tk == (unsigned)(parts - 1));
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    for (int e = threadIdx.x; e < 256; e += 128) {
        int hh = e >> 6, j = e & 63;
        int head = h0 + hh;
        size_t base = ((size_t)t * n_heads + head) * parts;
        float sink = sinks ? bf(sinks[head]) : -INFINITY;
        float M = sink;
        for (int i = 0; i < parts; i++) M = fmaxf(M, __ldcg(pm + base + i));
        float L = sinks ? __expf(sink - M) : 0.f, acc = 0.f;
        for (int i = 0; i < parts; i++) {
            float mi = __ldcg(pm + base + i);
            float sc = mi == -INFINITY ? 0.f : __expf(mi - M);
            L += __ldcg(pl + base + i) * sc;
            acc += __ldcg(po + (base + i) * d + j) * sc;
        }
        out[((size_t)t * n_heads + head) * d + j] = __float2bfloat16(acc / L);
    }
    if (threadIdx.x == 0) tick[t * gridDim.y + hb] = 0u;
}

// Combines the partitions. Grid: (tokens, n_heads); block: 128 (>= d).
extern "C" __global__ void attention_reduce_bf16(const float* pm, const float* pl, const float* po, const __nv_bfloat16* sinks, __nv_bfloat16* out, int n_heads, int d, int parts) {
    pdl_wait();
    int t = blockIdx.x, h = blockIdx.y;
    size_t base = ((size_t)t * n_heads + h) * parts;
    float sink = sinks ? bf(sinks[h]) : -INFINITY;
    float M = sink;
    for (int i = 0; i < parts; i++) M = fmaxf(M, pm[base + i]);
    float L = sinks ? __expf(sink - M) : 0.f, acc = 0.f;
    int j = threadIdx.x;
    for (int i = 0; i < parts; i++) {
        float mi = pm[base + i];
        float sc = mi == -INFINITY ? 0.f : __expf(mi - M);
        L += pl[base + i] * sc;
        if (j < d) acc += po[(base + i) * d + j] * sc;
    }
    if (j < d) out[((size_t)t * n_heads + h) * d + j] = __float2bfloat16(acc / L);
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
