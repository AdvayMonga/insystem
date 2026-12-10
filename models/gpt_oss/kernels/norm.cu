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

// ---- Latency-oriented variants: block 1024, all loads of a row issued before any use. ----
#define NPER 8  // hidden <= NPER * 1024

__device__ __forceinline__ void q8_store_n(float v, int8_t* q, float* d, int lane) {
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    float s = amax / 127.f;
    int qi = amax > 0.f ? __float2int_rn(v / s) : 0;
    qi = max(-127, min(127, qi));
    int pos = (lane >> 3) * 8 + (lane & 1) * 4 + ((lane & 7) >> 1);
    q[pos] = (int8_t)qi;
    if (lane == 0) *d = s;
}

// resid[t] += delta[t] + bias; out[t] = bf16(rmsnorm(resid[t]) * w), also quantized to permuted q8
// groups (xq, xd) as quantize_q8_bf16 does. Grid: tokens; block: 1024.
extern "C" __global__ void add_bias_rmsnorm_q8_bf16(float* __restrict__ resid, const float* __restrict__ delta, const __nv_bfloat16* __restrict__ bias, const __nv_bfloat16* __restrict__ w,
                                                    __nv_bfloat16* __restrict__ out, int8_t* __restrict__ xq, float* __restrict__ xd, int hidden, float eps, int tcl) {
    __shared__ float s32[32];
    pdl_wait();
    float* row = resid + (size_t)blockIdx.x * hidden;
    const float* d = delta + (size_t)blockIdx.x * hidden;
    float v[NPER];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < NPER; p++) {
        int i = threadIdx.x + p * 1024;
        v[p] = i < hidden ? row[i] + (d[i] + bf(bias[i])) : 0.f;
    }
#pragma unroll
    for (int p = 0; p < NPER; p++) {
        int i = threadIdx.x + p * 1024;
        if (i < hidden) row[i] = v[p];
        ss += v[p] * v[p];
    }
    float inv = rsqrtf(block_sum(ss, s32) / hidden + eps);
    __nv_bfloat16* o = out + (size_t)blockIdx.x * hidden;
    int groups = hidden / 32, lane = threadIdx.x & 31;
#pragma unroll
    for (int p = 0; p < NPER; p++) {
        int i = threadIdx.x + p * 1024;
        if (i < hidden) {
            __nv_bfloat16 b = __float2bfloat16(v[p] * inv * bf(w[i]));
            o[i] = b;
            int g = i >> 5;
            if (tcl) {
                // tensor-core layout: natural order, groups paired in 64-byte blocks, scale / 256
                float x = bf(b), amax = fabsf(x);
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
                float sc = amax / 127.f;
                int qi = amax > 0.f ? max(-127, min(127, __float2int_rn(x / sc))) : 0;
                xq[(size_t)blockIdx.x * hidden + (g >> 1) * 64 + (lane >> 3) * 16 + (g & 1) * 8 + (lane & 7)] = (int8_t)qi;
                if (lane == 0) xd[(size_t)blockIdx.x * groups + g] = amax > 0.f ? sc * (1.f / 256.f) : 1e-30f;
            } else {
                q8_store_n(bf(b), xq + (size_t)blockIdx.x * hidden + g * 32, xd + (size_t)blockIdx.x * groups + g, lane);
            }
        }
    }
}

// resid[t] += sum_j tw[t k + j] * y[t k + j]; out[t] = bf16(rmsnorm(resid[t]) * w). Grid: tokens; block: 1024. k <= 8.
extern "C" __global__ void add_combine_rmsnorm_fast(float* __restrict__ resid, const float* __restrict__ y, const float* __restrict__ tw, const __nv_bfloat16* __restrict__ w,
                                                    __nv_bfloat16* __restrict__ out, int hidden, float eps, int k) {
    __shared__ float s32[32];
    pdl_wait();
    float* row = resid + (size_t)blockIdx.x * hidden;
    float wk[8];
#pragma unroll
    for (int j = 0; j < 8; j++) wk[j] = j < k ? tw[blockIdx.x * k + j] : 0.f;
    float v[NPER];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < NPER; p++) {
        int i = threadIdx.x + p * 1024;
        float s = 0.f;
        if (i < hidden) {
            float r = row[i];
#pragma unroll
            for (int j = 0; j < 8; j++)
                if (j < k) s += wk[j] * y[((size_t)blockIdx.x * k + j) * hidden + i];
            s = r + s;
        }
        v[p] = s;
    }
#pragma unroll
    for (int p = 0; p < NPER; p++) {
        int i = threadIdx.x + p * 1024;
        if (i < hidden) row[i] = v[p];
        ss += v[p] * v[p];
    }
    float inv = rsqrtf(block_sum(ss, s32) / hidden + eps);
    __nv_bfloat16* o = out + (size_t)blockIdx.x * hidden;
#pragma unroll
    for (int p = 0; p < NPER; p++) {
        int i = threadIdx.x + p * 1024;
        if (i < hidden) o[i] = __float2bfloat16(v[p] * inv * bf(w[i]));
    }
}


// out[t] = bf16(x[t] / rms(x[t]) * w), loads hoisted. Grid: tokens; block: 1024. hidden <= NPER * 1024.
extern "C" __global__ void rmsnorm_fast(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out, int hidden, float eps) {
    __shared__ float s32[32];
    pdl_wait();
    const float* row = x + (size_t)blockIdx.x * hidden;
    float v[NPER];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < NPER; p++) {
        int i = threadIdx.x + p * 1024;
        v[p] = i < hidden ? row[i] : 0.f;
    }
#pragma unroll
    for (int p = 0; p < NPER; p++) ss += v[p] * v[p];
    float inv = rsqrtf(block_sum(ss, s32) / hidden + eps);
    __nv_bfloat16* o = out + (size_t)blockIdx.x * hidden;
#pragma unroll
    for (int p = 0; p < NPER; p++) {
        int i = threadIdx.x + p * 1024;
        if (i < hidden) o[i] = __float2bfloat16(v[p] * inv * bf(w[i]));
    }
}
