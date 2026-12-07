// Rotary embedding on q and k, rotating the two halves of each head (as gpt-oss and Llama do).
#include "common.cuh"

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
