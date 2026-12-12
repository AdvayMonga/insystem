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

// ---- Tensor-core attention for prefill batches (d == 64) ----
// Grid: (ceil(tokens / 16), n_kv); block: 32 * (n_heads / n_kv). Warp w is query head g * (nh / nkv) + w
// over the block's 16 consecutive tokens. Keys stream through shared memory in chunks of 64, one
// chunk range per distinct sequence among the tile's tokens; rows of other sequences are masked.
// S = Q K^T and O += P V on mma.m16n8k16 (bf16 in, f32 accumulate), online softmax in base 2.
#define PA_KC 64
#define PA_LD 72  // padded bf16 row stride of the K / V tiles

__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void attention_prefill_tc(const float* qkv, const int* positions, const int* tok_bt, const int* tables, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                                const __nv_bfloat16* sinks, __nv_bfloat16* out, int n_tokens, int n_heads, int n_kv, int bs, int window, float scale) {
    const int d = 64;
    __shared__ __align__(16) __nv_bfloat16 ks2[2][PA_KC * PA_LD];
    __shared__ __align__(16) __nv_bfloat16 vs2[2][PA_KC * PA_LD];
    __shared__ int r_tb[16], r_lo[16], r_p[16];
    __shared__ int done[16];
    __shared__ int cur_tb, cur_lo, cur_hi, cur_maxlo, cur_minp, cur_all;
    pdl_wait();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    int nthreads = blockDim.x;
    int t0 = blockIdx.x * 16, h = blockIdx.y * (blockDim.x >> 5) + warp, g = (blockIdx.y * (blockDim.x >> 5)) / (n_heads / n_kv);
    if (threadIdx.x < 16) {
        int t = t0 + threadIdx.x;
        if (t < n_tokens) {
            int p = positions[t];
            r_tb[threadIdx.x] = tok_bt[t];
            r_p[threadIdx.x] = p;
            r_lo[threadIdx.x] = window > 0 ? max(0, p - window + 1) : 0;
            done[threadIdx.x] = 0;
        } else {
            r_tb[threadIdx.x] = -1;
            r_p[threadIdx.x] = -1;
            r_lo[threadIdx.x] = 0;
            done[threadIdx.x] = 1;
        }
    }
    // Q fragments, scaled by scale * log2(e)
    const float qs = scale * 1.4426950408889634f;
    uint32_t qa[4][4], ql[4][4];
    {
        int ta = t0 + gid, tb2 = t0 + gid + 8;
        size_t stride = (size_t)(n_heads + 2 * n_kv) * d;
        const float* qa_row = qkv + (size_t)ta * stride + h * d;
        const float* qb_row = qkv + (size_t)tb2 * stride + h * d;
        bool va = ta < n_tokens, vb = tb2 < n_tokens;
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            int c = kk * 16 + 2 * tid;
            float2 x0 = va ? *reinterpret_cast<const float2*>(qa_row + c) : make_float2(0.f, 0.f);
            float2 x1 = vb ? *reinterpret_cast<const float2*>(qb_row + c) : make_float2(0.f, 0.f);
            float2 x2 = va ? *reinterpret_cast<const float2*>(qa_row + c + 8) : make_float2(0.f, 0.f);
            float2 x3 = vb ? *reinterpret_cast<const float2*>(qb_row + c + 8) : make_float2(0.f, 0.f);
            float2 xs[4] = {x0, x1, x2, x3};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float a = xs[q].x * qs, b = xs[q].y * qs;
                __nv_bfloat162 hi = __floats2bfloat162_rn(a, b);
                float2 hf = __bfloat1622float2(hi);
                qa[kk][q] = *reinterpret_cast<uint32_t*>(&hi);
                ql[kk][q] = pack_bf2(a - hf.x, b - hf.y);
            }
        }
    }
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    __syncthreads();
    int tbA = r_tb[gid], tbB = r_tb[gid + 8];
    int loA = r_lo[gid], loB = r_lo[gid + 8], pA = r_p[gid], pB = r_p[gid + 8];
    while (true) {
        if (threadIdx.x == 0) {
            int b = -1, lo = 0x7fffffff, hi = -1, maxlo = -1, minp = 0x7fffffff, all = 1;
            for (int r = 0; r < 16; r++)
                if (!done[r]) {
                    if (b < 0) b = r_tb[r];
                    if (r_tb[r] == b) {
                        done[r] = 1;
                        lo = min(lo, r_lo[r]);
                        hi = max(hi, r_p[r]);
                        maxlo = max(maxlo, r_lo[r]);
                        minp = min(minp, r_p[r]);
                    } else all = 0;
                } else all = 0;
            cur_tb = b;
            cur_lo = lo;
            cur_hi = hi;
            cur_maxlo = maxlo;
            cur_minp = minp;
            cur_all = all;
        }
        __syncthreads();
        int b = cur_tb, klo = cur_lo, khi = cur_hi, maxlo = cur_maxlo, minp = cur_minp, allin = cur_all;
        if (b < 0) break;
        const int* table = tables + b;
        bool inA = tbA == b, inB = tbB == b;
        int nch = (khi - klo + PA_KC) / PA_KC;
        auto issue = [&](int ci) {
            int kb = klo + ci * PA_KC;
            __nv_bfloat16* kd = ks2[ci & 1];
            __nv_bfloat16* vd = vs2[ci & 1];
            for (int c = threadIdx.x; c < PA_KC * 8; c += nthreads) {
                int kr = c >> 3, piece = c & 7, k = kb + kr;
                bool ok = k <= khi;
                size_t off = ok ? kv_offset(table[k / bs], g, k % bs, n_kv, bs, d) + piece * 8 : 0;
                uint32_t dk = (uint32_t)__cvta_generic_to_shared(kd + kr * PA_LD + piece * 8);
                uint32_t dv = (uint32_t)__cvta_generic_to_shared(vd + kr * PA_LD + piece * 8);
                int sz = ok ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dk), "l"(kc + off), "r"(sz));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dv), "l"(vc + off), "r"(sz));
            }
            asm volatile("cp.async.commit_group;");
        };
        issue(0);
        for (int ci = 0; ci < nch; ci++) {
            int k0 = klo + ci * PA_KC;
            if (ci + 1 < nch) {
                issue(ci + 1);
                asm volatile("cp.async.wait_group 1;");
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();
            const __nv_bfloat16* ks = ks2[ci & 1];
            const __nv_bfloat16* vs = vs2[ci & 1];
            bool nomask = allin && k0 >= maxlo && k0 + PA_KC - 1 <= minp;
            // S = Q K^T: 16 x 64
            float s[8][4];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
                const __nv_bfloat16* kr = ks + (j * 8 + gid) * PA_LD + 2 * tid;
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + kk * 16);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + kk * 16 + 8);
                    mma_bf16(s[j], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
                    mma_bf16(s[j], ql[kk][0], ql[kk][1], ql[kk][2], ql[kk][3], b0, b1);
                }
            }
            // mask and row max
            float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; j++) {
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    if (!nomask) {
                        int k = k0 + j * 8 + 2 * tid + c;
                        if (!(inA && k >= loA && k <= pA)) s[j][c] = -INFINITY;
                        if (!(inB && k >= loB && k <= pB)) s[j][2 + c] = -INFINITY;
                    }
                    mx0 = fmaxf(mx0, s[j][c]);
                    mx1 = fmaxf(mx1, s[j][2 + c]);
                }
            }
#pragma unroll
            for (int x = 1; x <= 2; x <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, x));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, x));
            }
            float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
            float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
            float c0 = exp2f(m0 - u0), c1 = exp2f(m1 - u1);
            m0 = n0;
            m1 = n1;
            float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                s[j][0] = exp2f(s[j][0] - u0);
                s[j][1] = exp2f(s[j][1] - u0);
                s[j][2] = exp2f(s[j][2] - u1);
                s[j][3] = exp2f(s[j][3] - u1);
                ps0 += s[j][0] + s[j][1];
                ps1 += s[j][2] + s[j][3];
                o[j][0] *= c0;
                o[j][1] *= c0;
                o[j][2] *= c1;
                o[j][3] *= c1;
            }
            l0 = l0 * c0 + ps0;
            l1 = l1 * c1 + ps1;
            // O += P V
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                uint32_t a0 = pack_bf2(s[2 * kk][0], s[2 * kk][1]);
                uint32_t a1 = pack_bf2(s[2 * kk][2], s[2 * kk][3]);
                uint32_t a2 = pack_bf2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
                uint32_t a3 = pack_bf2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
                for (int jn = 0; jn < 8; jn += 2) {
                    // ldmatrix.x4.trans: rows kk*16 + (lane & 15), columns jn*8 + (lane >> 4) * 8
                    const __nv_bfloat16* addr = vs + (kk * 16 + (lane & 15)) * PA_LD + jn * 8 + (lane >> 4) * 8;
                    uint32_t sa = (uint32_t)__cvta_generic_to_shared(addr);
                    uint32_t b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(sa));
                    mma_bf16(o[jn], a0, a1, a2, a3, b0, b1);
                    mma_bf16(o[jn + 1], a0, a1, a2, a3, b2, b3);
                }
            }
            __syncthreads();
        }
    }
    // row sums over the quad
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffff, l0, x);
        l1 += __shfl_xor_sync(0xffffffff, l1, x);
    }
    float sk = sinks ? bf(sinks[h]) * 1.4426950408889634f : -INFINITY;
    float M0 = fmaxf(m0, sk), M1 = fmaxf(m1, sk);
    float f0 = m0 == -INFINITY ? 0.f : exp2f(m0 - M0), f1 = m1 == -INFINITY ? 0.f : exp2f(m1 - M1);
    float L0 = l0 * f0 + (sinks ? exp2f(sk - M0) : 0.f), L1 = l1 * f1 + (sinks ? exp2f(sk - M1) : 0.f);
    float i0 = L0 > 0.f ? f0 / L0 : 0.f, i1 = L1 > 0.f ? f1 / L1 : 0.f;
    int ta = t0 + gid, tb2 = t0 + gid + 8;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int c = j * 8 + 2 * tid;
        if (ta < n_tokens) *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)ta * n_heads + h) * d + c) = __floats2bfloat162_rn(o[j][0] * i0, o[j][1] * i0);
        if (tb2 < n_tokens) *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tb2 * n_heads + h) * d + c) = __floats2bfloat162_rn(o[j][2] * i1, o[j][3] * i1);
    }
}

extern "C" __global__ void attention_decode_tc(const float*, const int*, const int*, const int*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, float*, float*, float*, __nv_bfloat16*, unsigned*, int, int, int, int, float, int);

// ---- Tensor-core decode attention (d == 64, n_heads / n_kv == 8) ----
// Grid: (tokens, n_kv, parts); block: 128. The block's 8 query heads (one GQA group) are rows 0-7 of
// an m16 tile; a 64-key chunk of K / V streams through shared memory (double-buffered), each warp
// taking 16 keys of it. Warps merge in shared memory; parts merge in the last block to finish.
extern "C" __launch_bounds__(128) __global__ void attention_decode_tc(const float* qkv, const int* positions, const int* tok_bt, const int* tables, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                                const __nv_bfloat16* sinks, float* pm, float* pl, float* po, __nv_bfloat16* out, unsigned* tick,
                                                int n_heads, int n_kv, int bs, int window, float scale, int parts) {
    const int d = 64;
    __shared__ __align__(16) __nv_bfloat16 ks2[2][PA_KC * PA_LD];
    __shared__ __align__(16) __nv_bfloat16 vs2[2][PA_KC * PA_LD];
    __shared__ float wm[4][8], wl[4][8];
    __shared__ float wo[4][8][64];
    __shared__ int is_last;
    pdl_wait();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    int t = blockIdx.x, g = blockIdx.y, part = blockIdx.z, h0 = g * 8;
    int p = positions[t], lo = window > 0 ? max(0, p - window + 1) : 0;
    int n = p - lo + 1;
    parts = min(parts, (n + 255) / 256);
    if (part >= parts) return;
    int chunk = (((n + parts - 1) / parts) + 15) & ~15;
    int k0 = lo + part * chunk, k1 = min(p + 1, k0 + chunk);
    const float qs = scale * 1.4426950408889634f;
    uint32_t qa[4][2], ql[4][2];
    {
        const float* qrow = qkv + (size_t)t * (n_heads + 2 * n_kv) * d + (h0 + gid) * d;
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            int c = kk * 16 + 2 * tid;
            float2 xs[2] = {*reinterpret_cast<const float2*>(qrow + c), *reinterpret_cast<const float2*>(qrow + c + 8)};
#pragma unroll
            for (int q = 0; q < 2; q++) {
                float a = xs[q].x * qs, b = xs[q].y * qs;
                __nv_bfloat162 hi = __floats2bfloat162_rn(a, b);
                float2 hf = __bfloat1622float2(hi);
                qa[kk][q] = *reinterpret_cast<uint32_t*>(&hi);
                ql[kk][q] = pack_bf2(a - hf.x, b - hf.y);
            }
        }
    }
    float o[8][2];
#pragma unroll
    for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = 0.f;
    float m0 = -INFINITY, l0 = 0.f;
    const int* table = tables + tok_bt[t];
    int nch = k1 > k0 ? (k1 - k0 + PA_KC - 1) / PA_KC : 0;
    auto issue = [&](int ci) {
        int kb = k0 + ci * PA_KC;
        __nv_bfloat16* kd = ks2[ci & 1];
        __nv_bfloat16* vd = vs2[ci & 1];
#pragma unroll
        for (int c = threadIdx.x; c < PA_KC * 8; c += 128) {
            int kr = c >> 3, piece = c & 7, k = kb + kr;
            bool ok = k < k1;
            size_t off = ok ? kv_offset(table[k / bs], g, k % bs, n_kv, bs, d) + piece * 8 : 0;
            uint32_t dk = (uint32_t)__cvta_generic_to_shared(kd + kr * PA_LD + piece * 8);
            uint32_t dv = (uint32_t)__cvta_generic_to_shared(vd + kr * PA_LD + piece * 8);
            int sz = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dk), "l"(kc + off), "r"(sz));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dv), "l"(vc + off), "r"(sz));
        }
        asm volatile("cp.async.commit_group;");
    };
    if (nch > 0) issue(0);
    for (int ci = 0; ci < nch; ci++) {
        int kb = k0 + ci * PA_KC + warp * 16;
        if (ci + 1 < nch) {
            issue(ci + 1);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
        if (kb < k1) {
            const __nv_bfloat16* ks = ks2[ci & 1] + warp * 16 * PA_LD;
            const __nv_bfloat16* vs = vs2[ci & 1] + warp * 16 * PA_LD;
            float s[2][4];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
                const __nv_bfloat16* kr = ks + (j * 8 + gid) * PA_LD + 2 * tid;
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + kk * 16);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + kk * 16 + 8);
                    mma_bf16(s[j], qa[kk][0], 0u, qa[kk][1], 0u, b0, b1);
                    mma_bf16(s[j], ql[kk][0], 0u, ql[kk][1], 0u, b0, b1);
                }
            }
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    if (kb + 16 > k1 && kb + j * 8 + 2 * tid + c >= k1) s[j][c] = -INFINITY;
                    mx = fmaxf(mx, s[j][c]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            float nm = fmaxf(m0, mx);
            float c0 = exp2f(m0 - nm);
            m0 = nm;
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                s[j][0] = exp2f(s[j][0] - nm);
                s[j][1] = exp2f(s[j][1] - nm);
                ps += s[j][0] + s[j][1];
            }
            l0 = l0 * c0 + ps;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                o[j][0] *= c0;
                o[j][1] *= c0;
            }
            uint32_t a0 = pack_bf2(s[0][0], s[0][1]);
            uint32_t a2 = pack_bf2(s[1][0], s[1][1]);
#pragma unroll
            for (int jn = 0; jn < 8; jn += 2) {
                const __nv_bfloat16* addr = vs + (lane & 15) * PA_LD + jn * 8 + (lane >> 4) * 8;
                uint32_t sa = (uint32_t)__cvta_generic_to_shared(addr);
                uint32_t b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(sa));
                float t0[4] = {o[jn][0], o[jn][1], 0.f, 0.f};
                float t1[4] = {o[jn + 1][0], o[jn + 1][1], 0.f, 0.f};
                mma_bf16(t0, a0, 0u, a2, 0u, b0, b1);
                mma_bf16(t1, a0, 0u, a2, 0u, b2, b3);
                o[jn][0] = t0[0]; o[jn][1] = t0[1];
                o[jn + 1][0] = t1[0]; o[jn + 1][1] = t1[1];
            }
        }
        __syncthreads();
    }
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    if (tid == 0) {
        wm[warp][gid] = m0;
        wl[warp][gid] = l0;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        wo[warp][gid][j * 8 + 2 * tid] = o[j][0];
        wo[warp][gid][j * 8 + 2 * tid + 1] = o[j][1];
    }
    __syncthreads();
    // merge warps: 8 heads x 64 dims = 512 outputs over 128 threads
    float accs[4], Ms[4], Ls[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        int e = threadIdx.x + r * 128, hh = e >> 6, j = e & 63;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][hh]);
        float L = 0.f, acc = 0.f;
#pragma unroll
        for (int w = 0; w < 4; w++) {
            float sc = wm[w][hh] == -INFINITY ? 0.f : exp2f(wm[w][hh] - M);
            L += wl[w][hh] * sc;
            acc += wo[w][hh][j] * sc;
        }
        accs[r] = acc; Ms[r] = M; Ls[r] = L;
    }
    if (parts == 1) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
            int e = threadIdx.x + r * 128, hh = e >> 6, j = e & 63, head = h0 + hh;
            float sk = sinks ? bf(sinks[head]) * 1.4426950408889634f : -INFINITY;
            float M = fmaxf(Ms[r], sk);
            float f = Ms[r] == -INFINITY ? 0.f : exp2f(Ms[r] - M);
            float L = Ls[r] * f + (sinks ? exp2f(sk - M) : 0.f);
            out[((size_t)t * n_heads + head) * d + j] = __float2bfloat16(L > 0.f ? accs[r] * f / L : 0.f);
        }
        return;
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
        int e = threadIdx.x + r * 128, hh = e >> 6, j = e & 63;
        size_t idx = ((size_t)t * n_heads + h0 + hh) * gridDim.z + part;
        if (j == 0) {
            pm[idx] = Ms[r];
            pl[idx] = Ls[r];
        }
        po[idx * d + j] = accs[r];
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned tk = atomicAdd(&tick[t * gridDim.y + g], 1u);
        is_last = (tk == (unsigned)(parts - 1));
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
#pragma unroll
    for (int r = 0; r < 4; r++) {
        int e = threadIdx.x + r * 128, hh = e >> 6, j = e & 63, head = h0 + hh;
        size_t base = ((size_t)t * n_heads + head) * gridDim.z;
        float sk = sinks ? bf(sinks[head]) * 1.4426950408889634f : -INFINITY;
        float M = sk;
        for (int i = 0; i < parts; i++) M = fmaxf(M, __ldcg(pm + base + i));
        float L = sinks ? exp2f(sk - M) : 0.f, acc = 0.f;
        for (int i = 0; i < parts; i++) {
            float mi = __ldcg(pm + base + i);
            float sc = mi == -INFINITY ? 0.f : exp2f(mi - M);
            L += __ldcg(pl + base + i) * sc;
            acc += __ldcg(po + (base + i) * d + j) * sc;
        }
        out[((size_t)t * n_heads + head) * d + j] = __float2bfloat16(L > 0.f ? acc / L : 0.f);
    }
    if (threadIdx.x == 0) tick[t * gridDim.y + g] = 0u;
}

#ifndef ATT_MINCHUNK
#define ATT_MINCHUNK 256
#endif
// Decode attention on tensor cores, d == 64, 8 query heads per kv group (padded to 16 mma rows).
// Grid: (tokens, n_kv, parts); block: 128 (4 warps, each over interleaved 16-key tiles).
// Dims and keys are permuted consistently between Q, K, V so every fragment loads straight from
// global memory with 16-byte loads. Fused ticket reduce across parts as attention_fused4_bf16.
__device__ __forceinline__ uint32_t pk_bf2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
extern "C" __global__ void attention_dec_mma8(const float* qkv, const int* positions, const int* tok_bt, const int* tables, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                              const __nv_bfloat16* sinks, float* pm, float* pl, float* po, __nv_bfloat16* out, unsigned* tick,
                                              int n_heads, int n_kv, int bs, int window, float scale, int parts) {
    const int d = 64;
    __shared__ float sm[4][8], sl[4][8];
    __shared__ float so[4][8][64];
    __shared__ int is_last;
    pdl_wait();
    int t = blockIdx.x, g = blockIdx.y, part = blockIdx.z, h0 = g * 8;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
    int p = positions[t], lo = window > 0 ? max(0, p - window + 1) : 0;
    int n = p - lo + 1, chunk = max((n + parts - 1) / parts, ATT_MINCHUNK);
    parts = (n + chunk - 1) / chunk;
    if (part >= parts) return;
    int k0 = lo + part * chunk, k1 = min(p + 1, k0 + chunk);
    const float qs = scale * 1.4426950408889634f;
    uint32_t qh[4][2], ql[4][2];
    {
        const float* qrow = qkv + (size_t)t * (n_heads + 2 * n_kv) * d + (h0 + r) * d + c * 16;
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            float4 v = *reinterpret_cast<const float4*>(qrow + kk * 4);
            float x[4] = {v.x * qs, v.y * qs, v.z * qs, v.w * qs};
#pragma unroll
            for (int i = 0; i < 2; i++) {
                __nv_bfloat162 hi = __floats2bfloat162_rn(x[2 * i], x[2 * i + 1]);
                float2 hf = __bfloat1622float2(hi);
                qh[kk][i] = *reinterpret_cast<uint32_t*>(&hi);
                ql[kk][i] = pk_bf2(x[2 * i] - hf.x, x[2 * i + 1] - hf.y);
            }
        }
    }
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m = -INFINITY, l = 0.f;
    const int* table = tables + tok_bt[t];
    auto load = [&](int kb, uint4* kr, uint4* vr) {
        // K: keys kb + r, kb + 8 + r, dims c*16 .. c*16+15
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int k = min(kb + i * 8 + r, k1 - 1);
            const __nv_bfloat16* src = kc + kv_offset(table[k / bs], g, k % bs, n_kv, bs, d) + c * 16;
            kr[2 * i] = __ldg(reinterpret_cast<const uint4*>(src));
            kr[2 * i + 1] = __ldg(reinterpret_cast<const uint4*>(src + 8));
        }
        // V: keys kb + 2c + {0, 1, 8, 9}, dims r*8 .. r*8+7
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int k = min(kb + 2 * c + (i & 1) + (i >> 1) * 8, k1 - 1);
            vr[i] = __ldg(reinterpret_cast<const uint4*>(vc + kv_offset(table[k / bs], g, k % bs, n_kv, bs, d) + r * 8));
        }
    };
    uint4 kr[4], vr[4], kn[4], vn[4];
    int kb = k0 + warp * 16;
    if (kb < k1) load(kb, kr, vr);
    for (; kb < k1; kb += 64) {
        if (kb + 64 < k1) load(kb + 64, kn, vn);
        float s[2][4];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
            const uint32_t* kw = reinterpret_cast<const uint32_t*>(&kr[2 * i]);
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                uint32_t b0 = kw[kk * 2], b1 = kw[kk * 2 + 1];
                mma_bf16(s[i], qh[kk][0], ql[kk][0], qh[kk][1], ql[kk][1], b0, b1);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            s[i][0] += s[i][2];
            s[i][1] += s[i][3];
        }
        // s[i][0..1]: head r, keys kb + i*8 + 2c + {0,1}
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                if (kb + i * 8 + 2 * c + j >= k1) s[i][j] = -INFINITY;
                mx = fmaxf(mx, s[i][j]);
            }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        float nm = fmaxf(m, mx);
        float cr = exp2f(m - nm);
        m = nm;
        float p0 = exp2f(s[0][0] - nm), p1 = exp2f(s[0][1] - nm), p2 = exp2f(s[1][0] - nm), p3 = exp2f(s[1][1] - nm);
        l = l * cr + (p0 + p1 + p2 + p3);
        uint32_t a0 = pk_bf2(p0, p1), a2 = pk_bf2(p2, p3);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&a0)), f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&a2));
        uint32_t al0 = pk_bf2(p0 - f0.x, p1 - f0.y), al2 = pk_bf2(p2 - f2.x, p3 - f2.y);
        const uint32_t* vw = reinterpret_cast<const uint32_t*>(vr);
        // vr[i] holds 8 bf16 (dims r*8..r*8+7) of key 2c + (i&1) + (i>>1)*8; word w = dims 2w, 2w+1
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            int w = nt >> 1;
            uint32_t sel = (nt & 1) ? 0x7632u : 0x5410u;
            uint32_t b0 = __byte_perm(vw[0 * 4 + w], vw[1 * 4 + w], sel);
            uint32_t b1 = __byte_perm(vw[2 * 4 + w], vw[3 * 4 + w], sel);
            o[nt][0] *= cr;
            o[nt][1] *= cr;
            o[nt][2] *= cr;
            o[nt][3] *= cr;
            mma_bf16(o[nt], a0, al0, a2, al2, b0, b1);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            kr[i] = kn[i];
            vr[i] = vn[i];
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        o[nt][0] += o[nt][2];
        o[nt][1] += o[nt][3];
    }
    l += __shfl_xor_sync(0xffffffff, l, 1);
    l += __shfl_xor_sync(0xffffffff, l, 2);
    if (c == 0) {
        sm[warp][r] = m;
        sl[warp][r] = l;
    }
    // o[nt][0]: head r, dim (2c)*8 + nt; o[nt][1]: dim (2c+1)*8 + nt
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        so[warp][r][c * 16 + nt] = o[nt][0];
        so[warp][r][c * 16 + 8 + nt] = o[nt][1];
    }
    __syncthreads();
    const float LN2 = 0.6931471805599453f;
    for (int e = threadIdx.x; e < 512; e += 128) {
        int hh = e >> 6, j = e & 63;
        float M = -INFINITY;
#pragma unroll
        for (int i = 0; i < 4; i++) M = fmaxf(M, sm[i][hh]);
        float L = 0.f, acc = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float sc = sm[i][hh] == -INFINITY ? 0.f : exp2f(sm[i][hh] - M);
            L += sl[i][hh] * sc;
            acc += so[i][hh][j] * sc;
        }
        int head = h0 + hh;
        if (parts == 1) {
            float sk = sinks ? bf(sinks[head]) * 1.4426950408889634f : -INFINITY;
            float MM = fmaxf(M, sk);
            float f = M == -INFINITY ? 0.f : exp2f(M - MM);
            float LL = L * f + (sinks ? exp2f(sk - MM) : 0.f);
            out[((size_t)t * n_heads + head) * d + j] = __float2bfloat16(LL > 0.f ? acc * f / LL : 0.f);
        } else {
            size_t idx = ((size_t)t * n_heads + head) * gridDim.z + part;
            if (j == 0) {
                pm[idx] = M == -INFINITY ? -INFINITY : M * LN2;  // natural-log units
                pl[idx] = L;
            }
            po[idx * d + j] = acc;
        }
    }
    if (parts == 1) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned tk = atomicAdd(&tick[t * gridDim.y + g], 1u);
        is_last = (tk == (unsigned)(parts - 1));
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    for (int e = threadIdx.x; e < 512; e += 128) {
        int hh = e >> 6, j = e & 63;
        int head = h0 + hh;
        size_t base = ((size_t)t * n_heads + head) * gridDim.z;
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
        out[((size_t)t * n_heads + head) * d + j] = __float2bfloat16(L > 0.f ? acc / L : 0.f);
    }
    if (threadIdx.x == 0) tick[t * gridDim.y + g] = 0u;
}
