// Rotary embedding on q and k, rotating the two halves of each head (as gpt-oss and Llama do).
#include "common.cuh"

// Adds the qkv bias, applies RoPE to q and k in qkv, and writes k (rotated) and v into the paged
// cache at slots[t] (skipped when negative). Grid: tokens; block: any.
extern "C" __global__ void rope_bias_kv_f32(float* qkv, const __nv_bfloat16* bias, const int* positions, const float* inv_freq, float scale, const int* slots,
                                            __nv_bfloat16* kc, __nv_bfloat16* vc, int n_heads, int n_kv, int d, int bs) {
    pdl_wait();
    int half = d / 2, stride = (n_heads + 2 * n_kv) * d;
    float* row = qkv + (size_t)blockIdx.x * stride;
    float pos = (float)positions[blockIdx.x];
    int slot = slots[blockIdx.x];
    int blk = slot >= 0 ? slot / bs : 0, sl = slot >= 0 ? slot % bs : 0;
    __shared__ float csh[64], ssh[64];
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        float s, c;
        sincosf(pos * inv_freq[j], &s, &c);
        csh[j] = c * scale;
        ssh[j] = s * scale;
    }
    __syncthreads();
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < (n_heads + n_kv) * half; i += blockDim.x * gridDim.y) {
        int h = i / half, j = i % half;
        float c = csh[j], s = ssh[j];
        float* x = row + h * d;
        float a = x[j] + __bfloat162float(bias[h * d + j]);
        float b = x[j + half] + __bfloat162float(bias[h * d + j + half]);
        float ra = a * c - b * s, rb = b * c + a * s;
        x[j] = ra;
        x[j + half] = rb;
        if (h >= n_heads && slot >= 0) {
            int g = h - n_heads;
            size_t o = (((size_t)blk * n_kv + g) * bs + sl) * d;
            kc[o + j] = __float2bfloat16(ra);
            kc[o + j + half] = __float2bfloat16(rb);
        }
    }
    if (slot >= 0) {
        for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < n_kv * d; i += blockDim.x * gridDim.y) {
            int g = i / d, jj = i % d;
            size_t o = (((size_t)blk * n_kv + g) * bs + sl) * d + jj;
            vc[o] = __float2bfloat16(row[(n_heads + n_kv) * d + i] + __bfloat162float(bias[(n_heads + n_kv) * d + i]));
        }
    }
}

// qkv: [tokens, (n_heads + 2 n_kv) * d] f32, q heads then k heads then v heads. inv_freq: [d/2]
// (with any scaling already applied); cos and sin are multiplied by `scale` (YaRN's attention
// factor, 1 otherwise). Grid: tokens; block: (n_heads + n_kv) * d / 2 threads or fewer.
extern "C" __global__ void rope_f32(float* qkv, const int* positions, const float* inv_freq, float scale, int n_heads, int n_kv, int d) {
    pdl_wait();
    int half = d / 2, stride = (n_heads + 2 * n_kv) * d;
    float* row = qkv + (size_t)blockIdx.x * stride;
    float pos = (float)positions[blockIdx.x];
    for (int i = threadIdx.x; i < (n_heads + n_kv) * half; i += blockDim.x) {
        int h = i / half, j = i % half;
        float s, c;
        sincosf(pos * inv_freq[j], &s, &c);
        c *= scale;
        s *= scale;
        float* x = row + h * d;
        float a = x[j], b = x[j + half];
        x[j] = a * c - b * s;
        x[j + half] = b * c + a * s;
    }
}
