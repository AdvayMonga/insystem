// Routed experts with MXFP4 weights (gpt-oss): top-k routing, the experts' gate/up projection,
// the clamped SwiGLU, the down projection, and the weighted sum over each token's experts.
//
// An MXFP4 matrix row of n inputs is n/32 groups; each group is 16 bytes of 4-bit values (low
// nibble first) and one scale byte, an exponent with bias 127.
#include "common.cuh"

__constant__ float FP4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float mxfp4_dot_bf16(const uint8_t* blocks, const uint8_t* scales, size_t row, int n, const __nv_bfloat16* x) {
    int groups = n / 32;
    const uint8_t* b = blocks + row * groups * 16;
    const uint8_t* sc = scales + row * groups;
    float acc = 0.f;
    for (int g = 0; g < groups; g++) {
        float s = exp2f((float)sc[g] - 127.f), part = 0.f;
        for (int i = 0; i < 16; i++) {
            uint8_t v = b[g * 16 + i];
            part += FP4[v & 15] * bf(x[g * 32 + 2 * i]) + FP4[v >> 4] * bf(x[g * 32 + 2 * i + 1]);
        }
        acc += s * part;
    }
    return acc;
}

__device__ __forceinline__ float mxfp4_dot_f32(const uint8_t* blocks, const uint8_t* scales, size_t row, int n, const float* x) {
    int groups = n / 32;
    const uint8_t* b = blocks + row * groups * 16;
    const uint8_t* sc = scales + row * groups;
    float acc = 0.f;
    for (int g = 0; g < groups; g++) {
        float s = exp2f((float)sc[g] - 127.f), part = 0.f;
        for (int i = 0; i < 16; i++) {
            uint8_t v = b[g * 16 + i];
            part += FP4[v & 15] * x[g * 32 + 2 * i] + FP4[v >> 4] * x[g * 32 + 2 * i + 1];
        }
        acc += s * part;
    }
    return acc;
}

// The k largest of each token's router logits, and their softmax. Grid: tokens; block: 32.
extern "C" __global__ void topk_softmax(const float* logits, int* idx, float* w, int n_experts, int k) {
    pdl_wait();
    if (threadIdx.x != 0) return;
    const float* l = logits + (size_t)blockIdx.x * n_experts;
    int* oi = idx + (size_t)blockIdx.x * k;
    float* ow = w + (size_t)blockIdx.x * k;
    for (int j = 0; j < k; j++) {
        int best = -1;
        for (int e = 0; e < n_experts; e++) {
            bool taken = false;
            for (int i = 0; i < j; i++) taken |= oi[i] == e;
            if (!taken && (best < 0 || l[e] > l[best])) best = e;
        }
        oi[j] = best;
        ow[j] = l[best];
    }
    float m = ow[0], z = 0.f;
    for (int j = 0; j < k; j++) z += __expf(ow[j] - m);
    for (int j = 0; j < k; j++) ow[j] = __expf(ow[j] - m) / z;
}

// gu[(t k + j), o] = W_gate_up[e] row o . x[t] + bias, for e = idx[t k + j], o < 2 inter.
// Grid: (tokens * k, ceil(2 inter / 256)); block: 256.
extern "C" __global__ void moe_gate_up_mxfp4(const __nv_bfloat16* x, const int* idx, const uint8_t* blocks, const uint8_t* scales, const __nv_bfloat16* bias, float* gu, int hidden, int inter, int k) {
    pdl_wait();
    int pair = blockIdx.x, o = blockIdx.y * blockDim.x + threadIdx.x;
    if (o >= 2 * inter) return;
    size_t e = idx[pair];
    float v = mxfp4_dot_bf16(blocks, scales, e * 2 * inter + o, hidden, x + (size_t)(pair / k) * hidden);
    gu[(size_t)pair * 2 * inter + o] = v + bf(bias[e * 2 * inter + o]);
}

// act[p, i] = (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha g), g = min(gate, limit), with
// gate and up alternating in gu. Grid: tokens * k; block: 256.
extern "C" __global__ void clamped_swiglu(const float* gu, float* act, int inter, float alpha, float limit) {
    pdl_wait();
    const float* r = gu + (size_t)blockIdx.x * 2 * inter;
    float* o = act + (size_t)blockIdx.x * inter;
    for (int i = threadIdx.x; i < inter; i += blockDim.x) {
        float g = fminf(r[2 * i], limit), u = fminf(fmaxf(r[2 * i + 1], -limit), limit);
        o[i] = (u + 1.f) * g / (1.f + __expf(-alpha * g));
    }
}

// y[p, o] = W_down[e] row o . act[p] + bias, for o < hidden. Grid: (tokens * k, ceil(hidden / 256)); block: 256.
extern "C" __global__ void moe_down_mxfp4(const float* act, const int* idx, const uint8_t* blocks, const uint8_t* scales, const __nv_bfloat16* bias, float* y, int hidden, int inter) {
    pdl_wait();
    int pair = blockIdx.x, o = blockIdx.y * blockDim.x + threadIdx.x;
    if (o >= hidden) return;
    size_t e = idx[pair];
    float v = mxfp4_dot_f32(blocks, scales, e * hidden + o, inter, act + (size_t)pair * inter);
    y[(size_t)pair * hidden + o] = v + bf(bias[e * hidden + o]);
}

// delta[t] = sum over j of w[t k + j] * y[t k + j]. Grid: tokens; block: 256.
extern "C" __global__ void moe_combine(const float* y, const float* w, float* delta, int hidden, int k) {
    pdl_wait();
    float* o = delta + (size_t)blockIdx.x * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float s = 0.f;
        for (int j = 0; j < k; j++) s += w[blockIdx.x * k + j] * y[((size_t)blockIdx.x * k + j) * hidden + i];
        o[i] = s;
    }
}
