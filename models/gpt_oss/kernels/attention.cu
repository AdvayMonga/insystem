// Paged KV cache writes and causal attention over it. The cache is bf16, laid out
// [block][kv head][slot][d]; a token at position p is in block table entry p / block_size.
#include "common.cuh"

__device__ __forceinline__ size_t kv_offset(int block, int g, int slot, int n_kv, int bs, int d) {
    return (((size_t)block * n_kv + g) * bs + slot) * d;
}

// Offset of key position k of kv head g; `sh` is log2(bs), or -1 if bs is not a power of two
// (a division per key is a sixth of the prefill kernel's time).
__device__ __forceinline__ int bs_shift(int bs) { return (bs & (bs - 1)) == 0 ? 31 - __clz(bs) : -1; }
__device__ __forceinline__ size_t key_offset(const int* table, int k, int g, int n_kv, int bs, int sh, int d) {
    return sh >= 0 ? kv_offset(table[k >> sh], g, k & (bs - 1), n_kv, bs, d) : kv_offset(table[k / bs], g, k % bs, n_kv, bs, d);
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
// A token uses min(parts, max(16, keys / 64)) of its partitions, so the split grows with the
// context; blocks of the others only take a ticket. Grid x is token sel[x] (x itself if null).
extern "C" __global__ void attention_fused4_bf16(const float* qkv, const int* positions, const int* tok_bt, const int* tables, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                                 const __nv_bfloat16* sinks, float* pm, float* pl, float* po, __nv_bfloat16* out, unsigned* tick,
                                                 int n_heads, int n_kv, int bs, int window, float scale, int parts, const int* sel) {
    __shared__ float sm[8][4], sl[8][4];
    __shared__ float so[8][4][64];
    __shared__ int is_last;
    pdl_wait();
    const int d = 64;
    int ti = blockIdx.x, t = sel ? sel[ti] : ti, hb = blockIdx.y, part = blockIdx.z, h0 = hb * 4, g = h0 / (n_heads / n_kv);
    int lane = threadIdx.x & 31, sub = lane & 15, grp = threadIdx.x >> 4;
    unsigned mask = 0xffffu << (lane & 16);
    int p = positions[t], lo = window > 0 ? max(0, p - window + 1) : 0;
    int n = p - lo + 1, used = min(parts, max(16, (n + 63) / 64)), chunk = (n + used - 1) / used;
    int k0 = lo + part * chunk, k1 = min(p + 1, k0 + chunk);
    if (part < used) {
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
        size_t idx = ((size_t)ti * n_heads + h0 + hh) * parts + part;
        if (j == 0) {
            pm[idx] = M;
            pl[idx] = L;
        }
        po[idx * d + j] = acc;
    }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned tk = atomicAdd(&tick[ti * gridDim.y + hb], 1u);
        is_last = (tk == (unsigned)(parts - 1));
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    for (int e = threadIdx.x; e < 256; e += 128) {
        int hh = e >> 6, j = e & 63;
        int head = h0 + hh;
        size_t base = ((size_t)ti * n_heads + head) * parts;
        float sink = sinks ? bf(sinks[head]) : -INFINITY;
        float M = sink;
        for (int i = 0; i < used; i++) M = fmaxf(M, __ldcg(pm + base + i));
        float L = sinks ? __expf(sink - M) : 0.f, acc = 0.f;
        for (int i = 0; i < used; i++) {
            float mi = __ldcg(pm + base + i);
            float sc = mi == -INFINITY ? 0.f : __expf(mi - M);
            L += __ldcg(pl + base + i) * sc;
            acc += __ldcg(po + (base + i) * d + j) * sc;
        }
        out[((size_t)t * n_heads + head) * d + j] = __float2bfloat16(acc / L);
    }
    if (threadIdx.x == 0) tick[ti * gridDim.y + hb] = 0u;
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
// Grid: (ceil(tokens / 16), n_kv, parts); block: 32 * (n_heads / n_kv), at most 512. Warp w is query
// head g * (n_heads / n_kv) + w over the block's 16 consecutive tokens, so all the kv group's heads
// share each key tile. Keys stream through shared memory in chunks of 64, one chunk range per
// distinct sequence among the tile's tokens; rows of other sequences are masked. Each range is split
// into min(parts, chunks / min_run) contiguous runs of chunks (at least one), run blockIdx.z here. S = Q K^T and O += P V on
// mma.m16n8k16 (bf16 in, f32 accumulate), online softmax in base 2. With parts == 1 the block
// writes out; otherwise each row's max logit, denominator and unnormalized output go to
// pm / pl / po at ((tile row) * n_heads + head) * parts + run for attention_prefill_merge, the
// output only where the max logit is finite (the run saw a key of the row).
// The tiles cover tokens sel[first..first + n_tokens] (0..n_tokens if sel is null).
#define PA_KC 64
#define PA_LD 72  // padded bf16 row stride of the K / V tiles

// 2^x in one instruction (2 ulp); 0 at -inf.
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void attention_prefill_tc(const float*, const int*, const int*, const int*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*,
                                                float*, float*, float*, int, int, int, int, int, float, const int*, int, int, int);
extern "C" __launch_bounds__(512) __global__ void attention_prefill_tc(const float* qkv, const int* positions, const int* tok_bt, const int* tables, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                                const __nv_bfloat16* sinks, __nv_bfloat16* out, float* pm, float* pl, float* po,
                                                int n_tokens, int n_heads, int n_kv, int bs, int window, float scale, const int* sel, int first, int parts, int min_run) {
    const int d = 64;
    __shared__ __align__(16) __nv_bfloat16 ks2[2][PA_KC * PA_LD];
    __shared__ __align__(16) __nv_bfloat16 vs2[2][PA_KC * PA_LD];
    __shared__ int r_tb[16], r_lo[16], r_p[16];
    __shared__ int done[16];
    __shared__ int cur_tb, cur_lo, cur_hi, cur_maxlo, cur_minp, cur_all;
    pdl_wait();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    int nthreads = blockDim.x, sh = bs_shift(bs);
    int g = blockIdx.y, h = g * (n_heads / n_kv) + warp, z = blockIdx.z, t0 = blockIdx.x * 16;
    if (threadIdx.x < 16) {
        int i = t0 + threadIdx.x;
        if (i < n_tokens) {
            int t = sel ? sel[first + i] : i;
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
    // Blocks of runs past the first have nothing to do when every range of the tile is one run
    __syncthreads();
    if (z > 0) {
        int lo = 0x7fffffff, hi = -1;
        for (int r = 0; r < 16; r++)
            if (r_p[r] >= 0) lo = min(lo, r_lo[r]), hi = max(hi, r_p[r]);
        if ((hi - lo + PA_KC) / PA_KC < 2 * min_run) return;
    }
    // Q fragments, scaled by scale * log2(e), and their bf16 rounding remainders
    const float qs = scale * 1.4426950408889634f;
    uint32_t qa[4][4], ql[4][4];
    {
        bool va = t0 + gid < n_tokens, vb = t0 + gid + 8 < n_tokens;
        int ta = !va ? 0 : sel ? sel[first + t0 + gid] : t0 + gid, tb2 = !vb ? 0 : sel ? sel[first + t0 + gid + 8] : t0 + gid + 8;
        size_t stride = (size_t)(n_heads + 2 * n_kv) * d;
        const float* qa_row = qkv + (size_t)ta * stride + h * d;
        const float* qb_row = qkv + (size_t)tb2 * stride + h * d;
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
    bool oneA = true, oneB = true;  // the row's range is a single run
    while (true) {
        if (threadIdx.x == 0) {
            int b = -1, lo = 0x7fffffff, hi = -1, maxlo = -1, minp = 0x7fffffff, all = 1;
#pragma unroll 1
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
        int nch = (khi - klo + PA_KC) / PA_KC, runs = max(1, min(parts, nch / min_run)), per = (nch + runs - 1) / runs;
        int c0 = min(nch, z * per), c1 = z < runs ? min(nch, c0 + per) : c0;
        if (inA) oneA = runs == 1;
        if (inB) oneB = runs == 1;
        auto issue = [&](int ci) {
            int kb = klo + ci * PA_KC;
            __nv_bfloat16* kd = ks2[ci & 1];
            __nv_bfloat16* vd = vs2[ci & 1];
            for (int c = threadIdx.x; c < PA_KC * 8; c += nthreads) {
                int kr = c >> 3, piece = c & 7, k = kb + kr;
                bool ok = k <= khi;
                size_t off = ok ? key_offset(table, k, g, n_kv, bs, sh, d) + piece * 8 : 0;
                uint32_t dk = (uint32_t)__cvta_generic_to_shared(kd + kr * PA_LD + piece * 8);
                uint32_t dv = (uint32_t)__cvta_generic_to_shared(vd + kr * PA_LD + piece * 8);
                int sz = ok ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dk), "l"(kc + off), "r"(sz));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dv), "l"(vc + off), "r"(sz));
            }
            asm volatile("cp.async.commit_group;");
        };
        if (c0 < c1) issue(c0);
        for (int ci = c0; ci < c1; ci++) {
            int k0 = klo + ci * PA_KC;
            if (ci + 1 < c1) {
                issue(ci + 1);
                asm volatile("cp.async.wait_group 1;");
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();
            const __nv_bfloat16* ks = ks2[ci & 1];
            const __nv_bfloat16* vs = vs2[ci & 1];
            bool nomask = allin && k0 >= maxlo && k0 + PA_KC - 1 <= minp;
            // S = Q K^T: 16 x 64; ldmatrix.x4 gives keys j*8 + (lane & 7) at columns kp*32 + (lane >> 3) * 8
            float s[8][4];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
                for (int kp = 0; kp < 2; kp++) {
                    uint32_t sa = (uint32_t)__cvta_generic_to_shared(ks + (j * 8 + (lane & 7)) * PA_LD + kp * 32 + (lane >> 3) * 8);
                    uint32_t b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(sa));
                    int kk = 2 * kp;
                    mma_bf16(s[j], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
                    mma_bf16(s[j], ql[kk][0], ql[kk][1], ql[kk][2], ql[kk][3], b0, b1);
                    mma_bf16(s[j], qa[kk + 1][0], qa[kk + 1][1], qa[kk + 1][2], qa[kk + 1][3], b2, b3);
                    mma_bf16(s[j], ql[kk + 1][0], ql[kk + 1][1], ql[kk + 1][2], ql[kk + 1][3], b2, b3);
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
            float f0 = ex2(m0 - u0), f1 = ex2(m1 - u1);
            m0 = n0;
            m1 = n1;
            float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                s[j][0] = ex2(s[j][0] - u0);
                s[j][1] = ex2(s[j][1] - u0);
                s[j][2] = ex2(s[j][2] - u1);
                s[j][3] = ex2(s[j][3] - u1);
                ps0 += s[j][0] + s[j][1];
                ps1 += s[j][2] + s[j][3];
                o[j][0] *= f0;
                o[j][1] *= f0;
                o[j][2] *= f1;
                o[j][3] *= f1;
            }
            l0 = l0 * f0 + ps0;
            l1 = l1 * f1 + ps1;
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
    // a single-run row is written in full by run 0, which marks it done for the merge with pm = +inf
    bool va = t0 + gid < n_tokens, vb = t0 + gid + 8 < n_tokens;
    bool fa = va && (parts == 1 || oneA), fb = vb && (parts == 1 || oneB);
    if (parts > 1) {
        size_t ia = ((size_t)(t0 + gid) * n_heads + h) * parts + z, ib = ((size_t)(t0 + gid + 8) * n_heads + h) * parts + z;
        bool pa = va && !fa, pb = vb && !fb;
        if (tid == 0) {
            if (pa) pm[ia] = m0, pl[ia] = l0;
            if (pb) pm[ib] = m1, pl[ib] = l1;
            if (fa && z == 0) pm[ia] = INFINITY;
            if (fb && z == 0) pm[ib] = INFINITY;
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int c = j * 8 + 2 * tid;
            if (pa && m0 != -INFINITY) *reinterpret_cast<float2*>(po + ia * d + c) = make_float2(o[j][0], o[j][1]);
            if (pb && m1 != -INFINITY) *reinterpret_cast<float2*>(po + ib * d + c) = make_float2(o[j][2], o[j][3]);
        }
        if (z > 0) return;
    }
    float sk = sinks ? bf(sinks[h]) * 1.4426950408889634f : -INFINITY;
    float M0 = fmaxf(m0, sk), M1 = fmaxf(m1, sk);
    float e0 = m0 == -INFINITY ? 0.f : ex2(m0 - M0), e1 = m1 == -INFINITY ? 0.f : ex2(m1 - M1);
    float L0 = l0 * e0 + (sinks ? ex2(sk - M0) : 0.f), L1 = l1 * e1 + (sinks ? ex2(sk - M1) : 0.f);
    float i0 = L0 > 0.f ? e0 / L0 : 0.f, i1 = L1 > 0.f ? e1 / L1 : 0.f;
    int ta = !va ? 0 : sel ? sel[first + t0 + gid] : t0 + gid, tb2 = !vb ? 0 : sel ? sel[first + t0 + gid + 8] : t0 + gid + 8;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int c = j * 8 + 2 * tid;
        if (fa) *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)ta * n_heads + h) * d + c) = __floats2bfloat162_rn(o[j][0] * i0, o[j][1] * i0);
        if (fb) *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tb2 * n_heads + h) * d + c) = __floats2bfloat162_rn(o[j][2] * i1, o[j][3] * i1);
    }
}

// Merges the runs of attention_prefill_tc (parts > 1) into out; a run with no finite max logit has
// no output, and a row whose run 0 has max logit +inf is already in out.
// Grid: (tokens, ceil(n_heads / 8)); block: 256, a warp per head, 2 dims per lane.
extern "C" __global__ void attention_prefill_merge(const __nv_bfloat16* sinks, const float* pm, const float* pl, const float* po, __nv_bfloat16* out,
                                                   int n_heads, int parts, const int* sel, int first) {
    const int d = 64;
    pdl_wait();
    int i = blockIdx.x, t = sel ? sel[first + i] : i, hd = blockIdx.y * 8 + (threadIdx.x >> 5), j = 2 * (threadIdx.x & 31);
    if (hd >= n_heads) return;
    size_t base = ((size_t)i * n_heads + hd) * parts;
    if (pm[base] == INFINITY) return;
    float sink = sinks ? bf(sinks[hd]) * 1.4426950408889634f : -INFINITY;
    float M = sink;
    for (int r = 0; r < parts; r++) M = fmaxf(M, pm[base + r]);
    float L = sinks ? ex2(sink - M) : 0.f, a0 = 0.f, a1 = 0.f;
    for (int r = 0; r < parts; r++) {
        float mr = pm[base + r];
        if (mr == -INFINITY) continue;
        float sc = ex2(mr - M);
        float2 v = *reinterpret_cast<const float2*>(po + (base + r) * d + j);
        L += pl[base + r] * sc;
        a0 += v.x * sc;
        a1 += v.y * sc;
    }
    float inv = L > 0.f ? 1.f / L : 0.f;
    *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)t * n_heads + hd) * d + j) = __floats2bfloat162_rn(a0 * inv, a1 * inv);
}

// The partitions a decode row at position p uses, at least 80 keys each from `first` (the row's
// lowest key, rounded down to 16), and the keys in each.
__device__ __forceinline__ int decode_split(int p, int window, int parts, int* first, int* chunk) {
    *first = (window > 0 ? max(0, p - window + 1) : 0) & ~15;
    int n = p + 1 - *first, used = min(parts, (n + 79) / 80);
    *chunk = ((n + used - 1) / used + 15) & ~15;
    return used;
}

// Tensor-core split-K attention for decode rows: d == 64, 8 query heads per kv head, bs % 16 == 0.
// Grid: (tokens, n_kv, parts); block: 32. The warp's 16 mma rows are the kv group's 8 heads (Q in
// bf16) and Q's rounding remainders; keys go 16 at a time, read straight from the cache. Each
// block writes its partition's max logit (base 2), denominator and unnormalized output for
// attention_decode_merge. Grid x is token sel[x] (x itself if null).
extern "C" __global__ void attention_decode_tc(const float* qkv, const int* positions, const int* tok_bt, const int* tables, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                               float* pm, float* pl, float* po,
                                               int n_heads, int n_kv, int bs, int window, float scale, int parts, const int* sel) {
    const int d = 64;
    const float log2e = 1.4426950408889634f;
    pdl_wait();
    int ti = blockIdx.x, t = sel ? sel[ti] : ti, g = blockIdx.y, part = blockIdx.z;
    int lane = threadIdx.x, gid = lane >> 2, tid = lane & 3, head = g * 8 + gid;
    int p = positions[t], lo = window > 0 ? max(0, p - window + 1) : 0, first, chunk;
    if (part >= decode_split(p, window, parts, &first, &chunk)) return;
    {
        const float qs = scale * log2e;
        const float* qrow = qkv + (size_t)t * (n_heads + 2 * n_kv) * d + head * d + 2 * tid;
        uint32_t qa[4][4];
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
#pragma unroll
            for (int half = 0; half < 2; half++) {
                float2 x = *reinterpret_cast<const float2*>(qrow + kk * 16 + half * 8);
                float a = x.x * qs, b = x.y * qs;
                __nv_bfloat162 hi = __floats2bfloat162_rn(a, b);
                float2 hf = __bfloat1622float2(hi);
                qa[kk][2 * half] = *reinterpret_cast<uint32_t*>(&hi);
                qa[kk][2 * half + 1] = pack_bf2(a - hf.x, b - hf.y);
            }
        }
        float o[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
        float m = -INFINITY, l = 0.f;
        const int* table = tables + tok_bt[t];
        int k0 = first + part * chunk, k1 = min(p + 1, k0 + chunk), sh = bs_shift(bs);
        for (int kb = k0; kb < k1; kb += 16) {
            size_t base = key_offset(table, kb, g, n_kv, bs, sh, d);
            // S = Q K^T: 8 heads x 16 keys
            float s[2][4];
#pragma unroll
            for (int jg = 0; jg < 2; jg++) {
                s[jg][0] = s[jg][1] = s[jg][2] = s[jg][3] = 0.f;
                const __nv_bfloat16* kr = kc + base + (jg * 8 + gid) * d + 2 * tid;
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + kk * 16);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + kk * 16 + 8);
                    mma_bf16(s[jg], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
                }
            }
            float pr[2][2], mx = -INFINITY;
#pragma unroll
            for (int jg = 0; jg < 2; jg++) {
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    int k = kb + jg * 8 + 2 * tid + c;
                    pr[jg][c] = k >= lo && k <= p ? s[jg][c] + s[jg][2 + c] : -INFINITY;
                    mx = fmaxf(mx, pr[jg][c]);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            float nm = fmaxf(m, mx), u = nm == -INFINITY ? 0.f : nm, cf = ex2(m - u);
            m = nm;
            float ps = 0.f;
#pragma unroll
            for (int jg = 0; jg < 2; jg++) {
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    pr[jg][c] = ex2(pr[jg][c] - u);
                    ps += pr[jg][c];
                }
            }
            l = l * cf + ps;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                o[j][0] *= cf;
                o[j][1] *= cf;
                o[j][2] *= cf;
                o[j][3] *= cf;
            }
            // O += P V; P's rounding remainders are the other 8 rows
            uint32_t pa[4];
#pragma unroll
            for (int jg = 0; jg < 2; jg++) {
                __nv_bfloat162 hi = __floats2bfloat162_rn(pr[jg][0], pr[jg][1]);
                float2 hf = __bfloat1622float2(hi);
                pa[2 * jg] = *reinterpret_cast<uint32_t*>(&hi);
                pa[2 * jg + 1] = pack_bf2(pr[jg][0] - hf.x, pr[jg][1] - hf.y);
            }
            const uint16_t* vr = reinterpret_cast<const uint16_t*>(vc + base + 2 * tid * d + gid);
            int kv = kb + 2 * tid;
            bool v0 = kv <= p, v1 = kv + 1 <= p, v2 = kv + 8 <= p, v3 = kv + 9 <= p;
#pragma unroll
            for (int jn = 0; jn < 8; jn++) {
                uint32_t e0 = v0 ? vr[jn * 8] : 0, e1 = v1 ? vr[d + jn * 8] : 0;
                uint32_t e2 = v2 ? vr[8 * d + jn * 8] : 0, e3 = v3 ? vr[9 * d + jn * 8] : 0;
                mma_bf16(o[jn], pa[0], pa[1], pa[2], pa[3], e0 | (e1 << 16), e2 | (e3 << 16));
            }
        }
        l += __shfl_xor_sync(0xffffffff, l, 1);
        l += __shfl_xor_sync(0xffffffff, l, 2);
        size_t idx = ((size_t)ti * n_heads + head) * parts + part;
        if (tid == 0) {
            pm[idx] = m;
            pl[idx] = l;
        }
#pragma unroll
        for (int j = 0; j < 8; j++) *reinterpret_cast<float2*>(po + idx * d + j * 8 + 2 * tid) = make_float2(o[j][0] + o[j][2], o[j][1] + o[j][3]);
    }
}

// Merges the partitions of attention_decode_tc into out. Grid: (tokens, n_heads); block: 64.
extern "C" __global__ void attention_decode_merge(const int* positions, const __nv_bfloat16* sinks, const float* pm, const float* pl, const float* po, __nv_bfloat16* out,
                                                  int n_heads, int window, int parts, const int* sel) {
    const int d = 64;
    pdl_wait();
    int ti = blockIdx.x, t = sel ? sel[ti] : ti, hd = blockIdx.y, j = threadIdx.x, first, chunk;
    int used = decode_split(positions[t], window, parts, &first, &chunk);
    size_t base = ((size_t)ti * n_heads + hd) * parts;
    float sink = sinks ? bf(sinks[hd]) * 1.4426950408889634f : -INFINITY;
    float M = sink;
    for (int i = 0; i < used; i++) M = fmaxf(M, pm[base + i]);
    float L = sinks ? ex2(sink - M) : 0.f, acc = 0.f;
    for (int i = 0; i < used; i++) {
        float mi = pm[base + i];
        float sc = mi == -INFINITY ? 0.f : ex2(mi - M);
        L += pl[base + i] * sc;
        acc += po[(base + i) * d + j] * sc;
    }
    out[((size_t)t * n_heads + hd) * d + j] = __float2bfloat16(acc / L);
}

// q . k * scale for key position k of the table, over d dims of `q` (already scaled).
__device__ __forceinline__ float probe_score(const float* q, const int* table, const __nv_bfloat16* kc, int k, int g, int n_kv, int bs, int d) {
    const __nv_bfloat16* key = kc + kv_offset(table[k / bs], g, k % bs, n_kv, bs, d);
    float s = 0.f;
    for (int j = 0; j < d; j++) s += q[j] * bf(key[j]);
    return s;
}

// Attention probe of token `t`: the softmax mass of its query on each key in [lo, p], summed per
// KV block of the sequence into mass[at + block] and on the learned sink into sink[layer], each
// averaged over heads. Reads what attention reads; writes nothing it does. d <= 128.
// Grid: n_heads; block: 256.
extern "C" __global__ void attention_block_mass(const float* qkv, const int* positions, const int* tok_bt, const int* tables, const __nv_bfloat16* kc, const __nv_bfloat16* sinks,
                                                float* mass, float* sink, int t, int at, int layer, int n_heads, int n_kv, int d, int bs, int window, float scale) {
    __shared__ float red[32];
    __shared__ float q[128];
    pdl_wait();
    int h = blockIdx.x, g = h / (n_heads / n_kv);
    int p = positions[t], lo = window > 0 ? max(0, p - window + 1) : 0;
    const float* qrow = qkv + (size_t)t * (n_heads + 2 * n_kv) * d + h * d;
    for (int j = threadIdx.x; j < d; j += blockDim.x) q[j] = qrow[j] * scale;
    __syncthreads();
    const int* table = tables + tok_bt[t];
    float sk = sinks ? bf(sinks[h]) : -INFINITY;
    float m = sk;
    for (int k = lo + threadIdx.x; k <= p; k += blockDim.x) m = fmaxf(m, probe_score(q, table, kc, k, g, n_kv, bs, d));
    m = block_max(m, red);
    float l = 0.f;
    for (int k = lo + threadIdx.x; k <= p; k += blockDim.x) l += __expf(probe_score(q, table, kc, k, g, n_kv, bs, d) - m);
    l = block_sum(l, red) + (sinks ? __expf(sk - m) : 0.f);
    float inv = 1.f / (l * n_heads);
    for (int k = lo + threadIdx.x; k <= p; k += blockDim.x) atomicAdd(mass + at + k / bs, __expf(probe_score(q, table, kc, k, g, n_kv, bs, d) - m) * inv);
    if (sinks && threadIdx.x == 0) atomicAdd(sink + layer, __expf(sk - m) * inv);
}
