// Sampling one token per row of logits, with its log-probability under the unmodified model.
#include "common.cuh"

__device__ __forceinline__ float uniform01(unsigned long long seed, unsigned long long i) {
    unsigned long long x = seed ^ (i * 0x9e3779b97f4a7c15ull);
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return ((x >> 40) + 0.5f) / 16777216.f;
}

// Stage 1 of sampling: each block (row, slice) scans one vocabulary slice and writes its local
// max logit, sum of exp(l - local max), best Gumbel score and the index of that score.
// Grid: (rows, slices); block: 256.
extern "C" __global__ void sample_partial(const float* logits, const float* temperature, const unsigned long long* seeds, const int* masked, const unsigned* allow, int words,
                                          float* pm, float* pz, float* pbv, int* pbi, int vocab) {
    pdl_wait();
    __shared__ float s32[32];
    __shared__ float best_v[256];
    __shared__ int best_i[256];
    int nsl = gridDim.y;
    int per = (vocab + nsl - 1) / nsl;
    int lo = blockIdx.y * per, hi = min(vocab, lo + per);
    const float* l = logits + (size_t)blockIdx.x * vocab;
    float t = temperature[blockIdx.x];
    unsigned long long seed = seeds[blockIdx.x];
    const unsigned* a = masked[blockIdx.x] ? allow + (size_t)blockIdx.x * words : nullptr;
    float m = -INFINITY, bv = -INFINITY;
    int bi = 0;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        float li = l[i];
        m = fmaxf(m, li);
        float score = t > 0.f ? li / t - __logf(-__logf(uniform01(seed, i))) : li;
        if (a && !((a[i >> 5] >> (i & 31)) & 1u)) score = -INFINITY;
        if (score > bv) { bv = score; bi = i; }
    }
    m = block_max(m, s32);
    float z = 0.f;
    if (m != -INFINITY)
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) z += __expf(l[i] - m);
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
        size_t o = (size_t)blockIdx.x * nsl + blockIdx.y;
        pm[o] = m;
        pz[o] = z;
        pbv[o] = best_v[0];
        pbi[o] = best_i[0];
    }
}

// Stage 2: merges a row's slices. Grid: rows; block: nslices (<= 1024, a multiple of 32).
extern "C" __global__ void sample_final(const float* logits, const float* pm, const float* pz, const float* pbv, const int* pbi, int* tokens, float* logprobs, int vocab, int nsl) {
    pdl_wait();
    __shared__ float s32[32];
    int j = threadIdx.x;
    size_t b = (size_t)blockIdx.x * nsl + j;
    float m = j < nsl ? pm[b] : -INFINITY;
    float M = block_max(m, s32);
    float z = (j < nsl && m != -INFINITY) ? pz[b] * __expf(m - M) : 0.f;
    float Z = block_sum(z, s32);
    if (j == 0) {
        size_t base = (size_t)blockIdx.x * nsl;
        float bv = pbv[base];
        int bi = pbi[base];
        for (int s = 1; s < nsl; s++) {
            float v = pbv[base + s];
            if (v > bv) { bv = v; bi = pbi[base + s]; }
        }
        tokens[blockIdx.x] = bi;
        logprobs[blockIdx.x] = logits[(size_t)blockIdx.x * vocab + bi] - M - __logf(Z);
    }
}

// Greedy when temperature <= 0; otherwise an exact draw at that temperature (Gumbel-max with a
// stream fixed by the row's seed). A row with masked[row] set draws only tokens whose bit is set
// in its `words`-word row of `allow`. Grid: rows; block: 1024.
extern "C" __global__ void sample_rows(const float* logits, const float* temperature, const unsigned long long* seeds, const int* masked, const unsigned* allow, int words, int* tokens, float* logprobs, int vocab) {
    pdl_wait();
    __shared__ float s32[32];
    __shared__ float best_v[1024];
    __shared__ int best_i[1024];
    const float* l = logits + (size_t)blockIdx.x * vocab;
    float t = temperature[blockIdx.x];
    unsigned long long seed = seeds[blockIdx.x];
    const unsigned* a = masked[blockIdx.x] ? allow + (size_t)blockIdx.x * words : nullptr;
    float m = -INFINITY, bv = -INFINITY;
    int bi = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        m = fmaxf(m, l[i]);
        float score = t > 0.f ? l[i] / t - __logf(-__logf(uniform01(seed, i))) : l[i];
        if (a && !((a[i >> 5] >> (i & 31)) & 1u)) score = -INFINITY;
        if (score > bv) { bv = score; bi = i; }
    }
    m = block_max(m, s32);
    float z = 0.f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) z += __expf(l[i] - m);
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
