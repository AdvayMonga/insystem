// Sampling one token per row of logits, with its log-probability under the unmodified model.
#include "common.cuh"

__device__ __forceinline__ float uniform01(unsigned long long seed, unsigned long long i) {
    unsigned long long x = seed ^ (i * 0x9e3779b97f4a7c15ull);
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return ((x >> 40) + 0.5f) / 16777216.f;
}

// Greedy when temperature <= 0; otherwise an exact draw at that temperature (Gumbel-max with a
// stream fixed by the row's seed) from the top_k tokens (0: all), then the smallest set of those
// holding top_p of their probability. A row with masked[row] set draws only tokens whose bit is
// set in its `words`-word row of `allow`. Grid: rows; block: 1024.
__device__ __forceinline__ void sample_row_full(const float* logits, const float* temperature, const unsigned long long* seeds, const int* masked, const unsigned* allow, int words, const int* top_k, const float* top_p, int* tokens, float* logprobs, int vocab) {
    __shared__ float s32[32];
    __shared__ float best_v[1024];
    __shared__ int best_i[1024];
    const float* l = logits + (size_t)blockIdx.x * vocab;
    float t = temperature[blockIdx.x];
    unsigned long long seed = seeds[blockIdx.x];
    const unsigned* a = masked[blockIdx.x] ? allow + (size_t)blockIdx.x * words : nullptr;
    int k = top_k[blockIdx.x];
    float p = top_p[blockIdx.x];
    // m: the row's largest logit; hi and lo: the largest and smallest allowed one.
    float m = -INFINITY, hi = -INFINITY, lo = -INFINITY;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        m = fmaxf(m, l[i]);
        if (a && !((a[i >> 5] >> (i & 31)) & 1u)) continue;
        hi = fmaxf(hi, l[i]);
        lo = fmaxf(lo, -l[i]);
    }
    m = block_max(m, s32);
    hi = block_max(hi, s32);
    lo = -block_max(lo, s32);
    // The cut keeps logits >= lo, found by bisection: lo always keeps enough, hi may not.
    if (t > 0.f && k > 0) {
        float h = hi;
        for (int it = 0; it < 30; it++) {
            float mid = 0.5f * (lo + h), c = 0.f;
            for (int i = threadIdx.x; i < vocab; i += blockDim.x)
                if (l[i] >= mid && !(a && !((a[i >> 5] >> (i & 31)) & 1u))) c += 1.f;
            if (block_sum(c, s32) >= (float)k) lo = mid; else h = mid;
        }
    }
    if (t > 0.f && p < 1.f) {
        float h = hi, base = lo, want = 0.f;
        for (int it = 0; it < 31; it++) {
            float mid = it ? 0.5f * (lo + h) : base, c = 0.f;
            for (int i = threadIdx.x; i < vocab; i += blockDim.x)
                if (l[i] >= mid && !(a && !((a[i >> 5] >> (i & 31)) & 1u))) c += __expf((l[i] - hi) / t);
            c = block_sum(c, s32);
            if (!it) want = p * c;
            else if (c >= want) lo = mid; else h = mid;
        }
    }
    float z = 0.f, bv = -INFINITY;
    int bi = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        z += __expf(l[i] - m);
        float score = t > 0.f ? l[i] / t - __logf(-__logf(uniform01(seed, i))) : l[i];
        if (l[i] < lo || (a && !((a[i >> 5] >> (i & 31)) & 1u))) score = -INFINITY;
        if (score > bv) { bv = score; bi = i; }
    }
    z = block_sum(z, s32);
    best_v[threadIdx.x] = bv;
    best_i[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float ov = best_v[threadIdx.x + s];
            int oi = best_i[threadIdx.x + s];
            if (ov > best_v[threadIdx.x] || (ov == best_v[threadIdx.x] && oi < best_i[threadIdx.x])) { best_v[threadIdx.x] = ov; best_i[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int tok = best_i[0];
        tokens[blockIdx.x] = tok;
        logprobs[blockIdx.x] = l[tok] - m - __logf(z);
    }
}

extern "C" __global__ void sample_rows(const float* logits, const float* temperature, const unsigned long long* seeds, const int* masked, const unsigned* allow, int words, const int* top_k, const float* top_p, int* tokens, float* logprobs, int vocab) {
    pdl_wait();
    sample_row_full(logits, temperature, seeds, masked, allow, words, top_k, top_p, tokens, logprobs, vocab);
}

// A row needs the whole-row algorithm (a top-k / top-p cut) or splits into chunks.
__device__ __forceinline__ bool sample_needs_cut(const float* temperature, const int* top_k, const float* top_p, int row) {
    return temperature[row] > 0.f && (top_k[row] > 0 || top_p[row] < 1.f);
}

#define SAMPLE_SPLIT 64

// Per chunk of a row without a cut: the chunk's largest logit, sum of exp(l - that), and best
// score with its index (as sample_rows scores). Grid: (rows, SAMPLE_SPLIT); block: 256.
extern "C" __global__ void sample_partial(const float* logits, const float* temperature, const unsigned long long* seeds, const int* masked, const unsigned* allow, int words, const int* top_k, const float* top_p,
                                          float* pm, float* pz, float* pv, int* pi, int vocab) {
    __shared__ float s32[32];
    __shared__ float bvs[8];
    __shared__ int bis[8];
    pdl_wait();
    int row = blockIdx.x;
    if (sample_needs_cut(temperature, top_k, top_p, row)) return;
    const float* l = logits + (size_t)row * vocab;
    float t = temperature[row];
    unsigned long long seed = seeds[row];
    const unsigned* a = masked[row] ? allow + (size_t)row * words : nullptr;
    int chunk = (vocab + SAMPLE_SPLIT - 1) / SAMPLE_SPLIT;
    int b = blockIdx.y * chunk, e = min(vocab, b + chunk);
    float m = -INFINITY;
    for (int i = b + threadIdx.x; i < e; i += blockDim.x) m = fmaxf(m, l[i]);
    m = block_max(m, s32);
    float z = 0.f, bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = b + threadIdx.x; i < e; i += blockDim.x) {
        float li = l[i];
        z += __expf(li - m);
        float score = t > 0.f ? li / t - __logf(-__logf(uniform01(seed, i))) : li;
        if (a && !((a[i >> 5] >> (i & 31)) & 1u)) score = -INFINITY;
        if (score > bv) { bv = score; bi = i; }
    }
    z = block_sum(z, s32);
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bv, o);
        int oi = __shfl_xor_sync(0xffffffff, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { bvs[warp] = bv; bis[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x >> 5); w++)
            if (bvs[w] > bv || (bvs[w] == bv && bis[w] < bi)) { bv = bvs[w]; bi = bis[w]; }
        int q = row * SAMPLE_SPLIT + blockIdx.y;
        pm[q] = m; pz[q] = z; pv[q] = bv; pi[q] = bi;
    }
}

// Combines a row's chunks, or runs sample_rows' whole-row algorithm for a row with a cut.
// Grid: rows; block: 1024.
extern "C" __global__ void sample_final(const float* logits, const float* temperature, const unsigned long long* seeds, const int* masked, const unsigned* allow, int words, const int* top_k, const float* top_p,
                                        const float* pm, const float* pz, const float* pv, const int* pi, int* tokens, float* logprobs, int vocab) {
    pdl_wait();
    int row = blockIdx.x;
    if (sample_needs_cut(temperature, top_k, top_p, row)) {
        sample_row_full(logits, temperature, seeds, masked, allow, words, top_k, top_p, tokens, logprobs, vocab);
        return;
    }
    if (threadIdx.x >= 32) return;
    int lane = threadIdx.x;
    float m = -INFINITY;
    for (int s = lane; s < SAMPLE_SPLIT; s += 32) m = fmaxf(m, pm[row * SAMPLE_SPLIT + s]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    float z = 0.f, bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int s = lane; s < SAMPLE_SPLIT; s += 32) {
        int q = row * SAMPLE_SPLIT + s;
        if (pm[q] > -INFINITY) z += pz[q] * __expf(pm[q] - m);
        float v = pv[q];
        int i = pi[q];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        z += __shfl_xor_sync(0xffffffff, z, o);
        float ov = __shfl_xor_sync(0xffffffff, bv, o);
        int oi = __shfl_xor_sync(0xffffffff, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        int tok = bi < vocab ? bi : 0;
        tokens[row] = tok;
        logprobs[row] = logits[(size_t)row * vocab + tok] - m - __logf(z);
    }
}
