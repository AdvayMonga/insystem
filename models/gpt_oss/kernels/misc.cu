// Embedding lookup, bias add, gathering the sampled rows, filling input tokens from samples.
#include "common.cuh"

// out[t, :] = table[ids[t], :] as f32. Grid: tokens; block: any.
extern "C" __global__ void embed_bf16(const int* ids, const __nv_bfloat16* table, float* out, int hidden) {
    pdl_wait();
    const __nv_bfloat16* row = table + (size_t)ids[blockIdx.x] * hidden;
    float* o = out + (size_t)blockIdx.x * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = bf(row[i]);
}

// y[r, c] += bias[c]. Grid: rows; block: any.
extern "C" __global__ void bias_add_f32(float* y, const __nv_bfloat16* bias, int cols) {
    pdl_wait();
    float* row = y + (size_t)blockIdx.x * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) row[c] += bf(bias[c]);
}

// out[s, :] = resid[rows[s], :] + delta[rows[s], :]. Grid: sampled rows; block: any.
extern "C" __global__ void gather_add_f32(const float* resid, const float* delta, const int* rows, float* out, int hidden) {
    pdl_wait();
    size_t r = (size_t)rows[blockIdx.x] * hidden;
    float* o = out + (size_t)blockIdx.x * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = resid[r + i] + delta[r + i];
}

// out = bf16(x), elementwise. Grid-stride.
extern "C" __global__ void to_bf16(const float* x, __nv_bfloat16* out, int n) {
    pdl_wait();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = __float2bfloat16(x[i]);
}

// ids[t] = sampled[src[t]] where src[t] >= 0. Grid-stride over tokens.
extern "C" __global__ void fill_tokens(int* ids, const int* src, const int* sampled, int n) {
    pdl_wait();
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < n; t += gridDim.x * blockDim.x)
        if (src[t] >= 0) ids[t] = sampled[src[t]];
}
