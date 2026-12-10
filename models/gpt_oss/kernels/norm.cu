// RMSNorm, alone or with the residual add before it.
#include "common.cuh"

// out[t] = bf16(x[t] / rms(x[t]) * w). Grid: tokens; block: 256.
extern "C" __global__ void rmsnorm_bf16(const float* x, const __nv_bfloat16* w, __nv_bfloat16* out, int hidden, float eps) {
    pdl_wait();
    __shared__ float s32[32];
    const float* row = x + (size_t)blockIdx.x * hidden;
    float ss = 0.f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) ss += row[i] * row[i];
    float inv = rsqrtf(block_sum(ss, s32) / hidden + eps);
    __nv_bfloat16* o = out + (size_t)blockIdx.x * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = __float2bfloat16(row[i] * inv * bf(w[i]));
}

// resid[t] += delta[t] + bias; out[t] = bf16(rmsnorm(resid[t]) * w). Grid: tokens; block: 256.
extern "C" __global__ void add_bias_rmsnorm_bf16(float* resid, const float* delta, const __nv_bfloat16* bias, const __nv_bfloat16* w, __nv_bfloat16* out, int hidden, float eps) {
    pdl_wait();
    __shared__ float s32[32];
    float* row = resid + (size_t)blockIdx.x * hidden;
    const float* d = delta + (size_t)blockIdx.x * hidden;
    float ss = 0.f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = row[i] + (d[i] + bf(bias[i]));
        row[i] = v;
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss, s32) / hidden + eps);
    __nv_bfloat16* o = out + (size_t)blockIdx.x * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = __float2bfloat16(row[i] * inv * bf(w[i]));
}

// resid[t] += sum_j tw[t k + j] * y[t k + j] (the experts' combine); out[t] = bf16(rmsnorm(resid[t]) * w).
// Grid: tokens; block: 256.
extern "C" __global__ void add_combine_rmsnorm_bf16(float* resid, const float* y, const float* tw, const __nv_bfloat16* w, __nv_bfloat16* out, int hidden, float eps, int k) {
    pdl_wait();
    __shared__ float s32[32];
    float* row = resid + (size_t)blockIdx.x * hidden;
    float ss = 0.f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float s = 0.f;
        for (int j = 0; j < k; j++) s += tw[blockIdx.x * k + j] * y[((size_t)blockIdx.x * k + j) * hidden + i];
        float v = row[i] + s;
        row[i] = v;
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss, s32) / hidden + eps);
    __nv_bfloat16* o = out + (size_t)blockIdx.x * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = __float2bfloat16(row[i] * inv * bf(w[i]));
}

// resid[t] += delta[t]; out[t] = bf16(rmsnorm(resid[t]) * w). Grid: tokens; block: 256.
extern "C" __global__ void add_rmsnorm_bf16(float* resid, const float* delta, const __nv_bfloat16* w, __nv_bfloat16* out, int hidden, float eps) {
    pdl_wait();
    __shared__ float s32[32];
    float* row = resid + (size_t)blockIdx.x * hidden;
    const float* d = delta + (size_t)blockIdx.x * hidden;
    float ss = 0.f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = row[i] + d[i];
        row[i] = v;
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss, s32) / hidden + eps);
    __nv_bfloat16* o = out + (size_t)blockIdx.x * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = __float2bfloat16(row[i] * inv * bf(w[i]));
}
