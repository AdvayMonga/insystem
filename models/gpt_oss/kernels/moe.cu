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

// Warp-per-token top-k with the router bias added first, then softmax over the k logits.
// Grid: tokens; block: 32. n_experts <= 256.
extern "C" __global__ void topk_softmax_bias(const float* logits, const __nv_bfloat16* bias, int* idx, float* w, int n_experts, int k) {
    pdl_wait();
    int lane = threadIdx.x & 31;
    const float* l = logits + (size_t)blockIdx.x * n_experts;
    int* oi = idx + (size_t)blockIdx.x * k;
    float* ow = w + (size_t)blockIdx.x * k;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int e = lane + 32 * i;
        v[i] = e < n_experts ? l[e] + bf(bias[e]) : -INFINITY;
    }
    for (int j = 0; j < k; j++) {
        float bv = -INFINITY;
        int bi = lane;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if (v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, o);
            int oidx = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oidx < bi)) { bv = ov; bi = oidx; }
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if (lane + 32 * i == bi) v[i] = -INFINITY;
        }
        if (lane == 0) {
            oi[j] = bi;
            ow[j] = bv;
        }
    }
    if (lane == 0) {
        float m = ow[0], z = 0.f;
        for (int j = 0; j < k; j++) z += __expf(ow[j] - m);
        for (int j = 0; j < k; j++) ow[j] = __expf(ow[j] - m) / z;
    }
}

// topk_softmax_bias over logits given as the sum of `parts` partial planes `stride` apart.
extern "C" __global__ void topk_softmax_bias_parts(const float* logits, int parts, int stride, const __nv_bfloat16* bias, int* idx, float* w, int n_experts, int k) {
    pdl_wait();
    int lane = threadIdx.x & 31;
    const float* l = logits + (size_t)blockIdx.x * n_experts;
    int* oi = idx + (size_t)blockIdx.x * k;
    float* ow = w + (size_t)blockIdx.x * k;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int e = lane + 32 * i;
        float acc = 0.f;
        if (e < n_experts)
            for (int p = 0; p < parts; p++) acc += l[(size_t)p * stride + e];
        v[i] = e < n_experts ? acc + bf(bias[e]) : -INFINITY;
    }
    for (int j = 0; j < k; j++) {
        float bv = -INFINITY;
        int bi = lane;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if (v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, o);
            int oidx = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oidx < bi)) { bv = ov; bi = oidx; }
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if (lane + 32 * i == bi) v[i] = -INFINITY;
        }
        if (lane == 0) {
            oi[j] = bi;
            ow[j] = bv;
        }
    }
    if (lane == 0) {
        float m = ow[0], z = 0.f;
        for (int j = 0; j < k; j++) z += __expf(ow[j] - m);
        for (int j = 0; j < k; j++) ow[j] = __expf(ow[j] - m) / z;
    }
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

// ---- llama.cpp-style mmvq: MXFP4 weights x q8 activations with dp4a. ----
// Activation groups of 32 are int8 with one f32 scale, stored permuted so that for each 8-element
// word j the 4 even elements come first, then the 4 odd ones (matching low/high nibbles).

__constant__ __align__(16) int8_t MXFP4_I8[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

__device__ __forceinline__ float e8m0_half(uint32_t s) {
    uint32_t bits = s >= 2 ? ((s - 1) << 23) : (0x00200000u << s);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int2 lut_mxfp4(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t lo0 = __byte_perm(t0, t1, q4), hi0 = __byte_perm(t2, t3, q4);
    uint32_t r0 = __byte_perm(lo0, hi0, sel);
    uint32_t lo1 = __byte_perm(t0, t1, q4 >> 16), hi1 = __byte_perm(t2, t3, q4 >> 16);
    uint32_t r1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_int2((int)__byte_perm(r0, r1, 0x6420), (int)__byte_perm(r0, r1, 0x7531));
}

__device__ __forceinline__ int dot_mxfp4_q8(uint4 w, int4 xa, int4 xb, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    int s = 0;
    int2 v = lut_mxfp4(w.x, t0, t1, t2, t3);
    s = __dp4a(v.x, xa.x, s); s = __dp4a(v.y, xa.y, s);
    v = lut_mxfp4(w.y, t0, t1, t2, t3);
    s = __dp4a(v.x, xa.z, s); s = __dp4a(v.y, xa.w, s);
    v = lut_mxfp4(w.z, t0, t1, t2, t3);
    s = __dp4a(v.x, xb.x, s); s = __dp4a(v.y, xb.y, s);
    v = lut_mxfp4(w.w, t0, t1, t2, t3);
    s = __dp4a(v.x, xb.z, s); s = __dp4a(v.y, xb.w, s);
    return s;
}

// Weight loads: read-only, L2 evict_first so streamed expert weights do not push K/V out of L2.
__device__ __forceinline__ uint4 ldg_ef(const uint4* p) {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    uint4 r;
    asm("ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
}
// Every __ldg below is a uint4 weight load.
#define __ldg(p) ldg_ef(p)

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// A warp quantizes 32 values (one per lane) into a permuted q8 group.
__device__ __forceinline__ void q8_store(float v, int8_t* q, float* d, int lane) {
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    float s = amax / 127.f;
    int qi = amax > 0.f ? __float2int_rn(v / s) : 0;
    qi = max(-127, min(127, qi));
    int pos = (lane >> 3) * 8 + (lane & 1) * 4 + ((lane & 7) >> 1);
    q[pos] = (int8_t)qi;
    if (lane == 0) *d = s;
}

// Two-plane q8 for the tensor-core path: v ~= d * (256 q + r), d = amax / 127 / 256. Groups are
// stored in pairs: in the 64-byte block of groups (2p, 2p+1), word j (elements 8j..8j+7) of group
// 2p + h sits at 16 j + 8 h. `q` points at the group pair's block, `h` = g & 1.
__device__ __forceinline__ void q8_store2(float v, int8_t* q, int8_t* q2, int h, float* d, int lane) {
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    float s = amax / 127.f;
    int qi = amax > 0.f ? __float2int_rn(v / s) : 0;
    qi = max(-127, min(127, qi));
    int ri = amax > 0.f ? __float2int_rn((v - (float)qi * s) * 256.f / s) : 0;
    ri = max(-127, min(127, ri));
    int pos = (lane >> 3) * 16 + h * 8 + (lane & 7);
    q[pos] = (int8_t)qi;
    q2[pos] = (int8_t)ri;
    if (lane == 0) *d = amax > 0.f ? s * (1.f / 256.f) : 1e-30f;
}

// Grid: (rows, ceil(n / 256)); block: 256. n multiple of 32.
extern "C" __global__ void quantize_q8x2_bf16(const __nv_bfloat16* x, int8_t* q, int8_t* q2, float* d, int n) {
    pdl_wait();
    int groups = n / 32, g = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (g >= groups) return;
    size_t row = blockIdx.x;
    float v = bf(x[row * n + g * 32 + lane]);
    q8_store2(v, q + row * n + (g >> 1) * 64, q2 + row * n + (g >> 1) * 64, g & 1, d + row * groups + g, lane);
}

// Grid: (rows, ceil(n / 256)); block: 256. n multiple of 32.
extern "C" __global__ void quantize_q8_bf16(const __nv_bfloat16* x, int8_t* q, float* d, int n) {
    pdl_wait();
    int groups = n / 32, g = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (g >= groups) return;
    size_t row = blockIdx.x;
    float v = bf(x[row * n + g * 32 + lane]);
    q8_store(v, q + row * n + g * 32, d + row * groups + g, lane);
}

// act = clamped SwiGLU of (gate, up) rows of W_gate_up[e] . x[t] + bias, quantized to q8.
// Grid: (tokens * k, inter / 32); block: 256 (8 warps x 4 outputs).
extern "C" __global__ void moe_gate_up_swiglu_q8(const int8_t* xq, const float* xd, const int* idx, const uint8_t* blocks, const uint8_t* scales, const __nv_bfloat16* bias,
                                                 int8_t* aq, float* ad, int hidden, int inter, int k, float alpha, float limit) {
    __shared__ float a[32];
    const uint32_t* tb = (const uint32_t*)MXFP4_I8;
    uint32_t t0 = tb[0], t1 = tb[1], t2 = tb[2], t3 = tb[3];
    pdl_wait();
    int pair = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int tok = pair / k;
    size_t e = idx[pair];
    int groups = hidden / 32;
    const int4* xrow = (const int4*)(xq + (size_t)tok * hidden);
    const float* drow = xd + (size_t)tok * groups;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        int i = blockIdx.y * 32 + warp * 4 + r;
        size_t rg = e * 2 * inter + 2 * (size_t)i;
        const uint4* wg = (const uint4*)(blocks + rg * groups * 16);
        const uint4* wu = wg + groups;
        const uint8_t* sg = scales + rg * groups;
        const uint8_t* su = sg + groups;
        float accg = 0.f, accu = 0.f;
        for (int g0 = 0; g0 < groups; g0 += 96) {
            uint4 wa[3], wb[3];
            uint32_t sa[3], sb[3];
#pragma unroll
            for (int u = 0; u < 3; u++) {
                int g = g0 + lane + 32 * u;
                wa[u] = make_uint4(0, 0, 0, 0);
                wb[u] = make_uint4(0, 0, 0, 0);
                sa[u] = 127;
                sb[u] = 127;
                if (g < groups) {
                    wa[u] = __ldg(wg + g);
                    wb[u] = __ldg(wu + g);
                    sa[u] = sg[g];
                    sb[u] = su[g];
                }
            }
#pragma unroll
            for (int u = 0; u < 3; u++) {
                int g = g0 + lane + 32 * u;
                if (g < groups) {
                    int4 xa = xrow[2 * g], xb = xrow[2 * g + 1];
                    float dx = drow[g];
                    int dg = dot_mxfp4_q8(wa[u], xa, xb, t0, t1, t2, t3);
                    int du = dot_mxfp4_q8(wb[u], xa, xb, t0, t1, t2, t3);
                    accg += dx * e8m0_half(sa[u]) * (float)dg;
                    accu += dx * e8m0_half(sb[u]) * (float)du;
                }
            }
        }
        accg = warp_sum(accg);
        accu = warp_sum(accu);
        if (lane == 0) {
            float gv = accg + bf(bias[rg]), uv = accu + bf(bias[rg + 1]);
            gv = fminf(gv, limit);
            uv = fminf(fmaxf(uv, -limit), limit);
            a[warp * 4 + r] = (uv + 1.f) * gv / (1.f + __expf(-alpha * gv));
        }
    }
    __syncthreads();
    if (warp == 0) {
        int ig = inter / 32;
        q8_store(a[lane], aq + (size_t)pair * inter + blockIdx.y * 32, ad + (size_t)pair * ig + blockIdx.y, lane);
    }
}

#define EM_CH 128

// Expert-major gate/up + SwiGLU + q8. Grid: (inter / 32, n_experts); block: 256. Requires hidden / 32 <= 96.
// Each block collects the pairs routed to its expert, then reuses register-held weight rows across them.
extern "C" __global__ void moe_gate_up_swiglu_q8_em(const int8_t* xq, const float* xd, const int* idx, const uint8_t* blocks, const uint8_t* scales, const __nv_bfloat16* bias,
                                                    int8_t* aq, float* ad, int hidden, int inter, int k, float alpha, float limit, int n_pairs) {
    __shared__ float a[EM_CH][32];
    __shared__ int sel[EM_CH];
    __shared__ int cnt;
    const uint32_t* tb = (const uint32_t*)MXFP4_I8;
    uint32_t t0 = tb[0], t1 = tb[1], t2 = tb[2], t3 = tb[3];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    size_t e = blockIdx.y;
    int groups = hidden / 32, ig = inter / 32;
    // Weights are immutable: start streaming the first row pair before waiting on the router.
    uint4 wa[3], wb[3];
    uint32_t sa[3], sb[3];
    auto load = [&](int r, uint4* xa_, uint4* xb_, uint32_t* ya, uint32_t* yb) {
        int i = blockIdx.x * 32 + warp * 4 + r;
        size_t rg = e * 2 * inter + 2 * (size_t)i;
        const uint4* wg = (const uint4*)(blocks + rg * groups * 16);
        const uint4* wu = wg + groups;
        const uint8_t* sg = scales + rg * groups;
        const uint8_t* su = sg + groups;
#pragma unroll
        for (int u = 0; u < 3; u++) {
            int g = lane + 32 * u;
            xa_[u] = make_uint4(0, 0, 0, 0);
            xb_[u] = make_uint4(0, 0, 0, 0);
            ya[u] = 127;
            yb[u] = 127;
            if (g < groups) {
                xa_[u] = __ldg(wg + g);
                xb_[u] = __ldg(wu + g);
                ya[u] = sg[g];
                yb[u] = su[g];
            }
        }
    };
    load(0, wa, wb, sa, sb);
    pdl_wait();
    for (int base = 0; base < n_pairs; base += EM_CH) {
        if (threadIdx.x == 0) cnt = 0;
        __syncthreads();
        if (threadIdx.x < EM_CH && base + (int)threadIdx.x < n_pairs && idx[base + threadIdx.x] == (int)e) {
            int s = atomicAdd(&cnt, 1);
            sel[s] = base + threadIdx.x;
        }
        __syncthreads();
        int n = cnt;
        __syncthreads();
        if (n > 0) {
            bool more = base + EM_CH < n_pairs;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                uint4 na[3], nb[3];
                uint32_t nsa[3], nsb[3];
                if (r < 3 || more) load((r + 1) & 3, na, nb, nsa, nsb);
                int i = blockIdx.x * 32 + warp * 4 + r;
                size_t rg = e * 2 * inter + 2 * (size_t)i;
                float bg = bf(bias[rg]), bu = bf(bias[rg + 1]);
#pragma unroll 1
                for (int j = 0; j < n; j++) {
                    int pair = sel[j];
                    int tok = pair / k;
                    const int4* xrow = (const int4*)(xq + (size_t)tok * hidden);
                    const float* drow = xd + (size_t)tok * groups;
                    float accg = 0.f, accu = 0.f;
#pragma unroll
                    for (int u = 0; u < 3; u++) {
                        int g = lane + 32 * u;
                        if (g < groups) {
                            int4 xa = xrow[2 * g], xb = xrow[2 * g + 1];
                            float dx = drow[g];
                            int dg = dot_mxfp4_q8(wa[u], xa, xb, t0, t1, t2, t3);
                            int du = dot_mxfp4_q8(wb[u], xa, xb, t0, t1, t2, t3);
                            accg += dx * e8m0_half(sa[u]) * (float)dg;
                            accu += dx * e8m0_half(sb[u]) * (float)du;
                        }
                    }
                    accg = warp_sum(accg);
                    accu = warp_sum(accu);
                    if (lane == 0) {
                        float gv = accg + bg, uv = accu + bu;
                        gv = fminf(gv, limit);
                        uv = fminf(fmaxf(uv, -limit), limit);
                        a[j][warp * 4 + r] = (uv + 1.f) * gv / (1.f + __expf(-alpha * gv));
                    }
                }
                if (r < 3 || more) {
#pragma unroll
                    for (int u = 0; u < 3; u++) { wa[u] = na[u]; wb[u] = nb[u]; sa[u] = nsa[u]; sb[u] = nsb[u]; }
                }
            }
            __syncthreads();
            for (int j = warp; j < n; j += 8) {
                int pair = sel[j];
                q8_store(a[j][lane], aq + (size_t)pair * inter + blockIdx.x * 32, ad + (size_t)pair * ig + blockIdx.x, lane);
            }
            __syncthreads();
        }
    }
}

// Expert-major down projection. Grid: (ceil(hidden / 16), n_experts); block: 256. Requires inter / 32 <= 96.
extern "C" __global__ void moe_down_q8_em(const int8_t* aq, const float* ad, const int* idx, const uint8_t* blocks, const uint8_t* scales, const __nv_bfloat16* bias, float* y,
                                          int hidden, int inter, int n_pairs) {
    __shared__ int sel[EM_CH];
    __shared__ int cnt;
    const uint32_t* tb = (const uint32_t*)MXFP4_I8;
    uint32_t t0 = tb[0], t1 = tb[1], t2 = tb[2], t3 = tb[3];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int ob = (blockIdx.x * 8 + warp) * 2;
    bool valid = ob < hidden;
    size_t e = blockIdx.y;
    int groups = inter / 32;
    size_t row0 = e * hidden + ob;
    bool has1 = ob + 1 < hidden;
    const uint4* w0 = (const uint4*)(blocks + row0 * groups * 16);
    const uint4* w1 = w0 + groups;
    const uint8_t* sc0 = scales + row0 * groups;
    const uint8_t* sc1 = sc0 + groups;
    uint4 wa[3], wb[3];
    uint32_t sa[3], sb[3];
#pragma unroll
    for (int u = 0; u < 3; u++) {
        int g = lane + 32 * u;
        wa[u] = make_uint4(0, 0, 0, 0);
        wb[u] = make_uint4(0, 0, 0, 0);
        sa[u] = 127;
        sb[u] = 127;
        if (valid && g < groups) {
            wa[u] = __ldg(w0 + g);
            sa[u] = sc0[g];
            if (has1) {
                wb[u] = __ldg(w1 + g);
                sb[u] = sc1[g];
            }
        }
    }
    pdl_wait();
    for (int base = 0; base < n_pairs; base += EM_CH) {
        if (threadIdx.x == 0) cnt = 0;
        __syncthreads();
        if (threadIdx.x < EM_CH && base + (int)threadIdx.x < n_pairs && idx[base + threadIdx.x] == (int)e) {
            int s = atomicAdd(&cnt, 1);
            sel[s] = base + threadIdx.x;
        }
        __syncthreads();
        int n = cnt;
        __syncthreads();
        if (n > 0 && valid) {
            float b0 = bf(bias[row0]), b1 = has1 ? bf(bias[row0 + 1]) : 0.f;
#pragma unroll 1
            for (int j = 0; j < n; j++) {
                int pair = sel[j];
                const int4* xrow = (const int4*)(aq + (size_t)pair * inter);
                const float* drow = ad + (size_t)pair * groups;
                float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
                for (int u = 0; u < 3; u++) {
                    int g = lane + 32 * u;
                    if (g < groups) {
                        int4 xa = xrow[2 * g], xb = xrow[2 * g + 1];
                        float dx = drow[g];
                        int d0 = dot_mxfp4_q8(wa[u], xa, xb, t0, t1, t2, t3);
                        int d1 = dot_mxfp4_q8(wb[u], xa, xb, t0, t1, t2, t3);
                        acc0 += dx * e8m0_half(sa[u]) * (float)d0;
                        acc1 += dx * e8m0_half(sb[u]) * (float)d1;
                    }
                }
                acc0 = warp_sum(acc0);
                acc1 = warp_sum(acc1);
                if (lane == 0) {
                    y[(size_t)pair * hidden + ob] = acc0 + b0;
                    if (has1) y[(size_t)pair * hidden + ob + 1] = acc1 + b1;
                }
            }
        }
    }
}

// y[p, o] = W_down[e] row o . act[p] + bias. Grid: (tokens * k, ceil(hidden / 8)); block: 256.
extern "C" __global__ void moe_down_q8(const int8_t* aq, const float* ad, const int* idx, const uint8_t* blocks, const uint8_t* scales, const __nv_bfloat16* bias, float* y, int hidden, int inter) {
    const uint32_t* tb = (const uint32_t*)MXFP4_I8;
    uint32_t t0 = tb[0], t1 = tb[1], t2 = tb[2], t3 = tb[3];
    pdl_wait();
    int pair = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int ob = (blockIdx.y * 8 + warp) * 2;
    if (ob >= hidden) return;
    size_t e = idx[pair];
    int groups = inter / 32;
    const int4* xrow = (const int4*)(aq + (size_t)pair * inter);
    const float* drow = ad + (size_t)pair * groups;
    size_t row0 = e * hidden + ob;
    bool has1 = ob + 1 < hidden;
    const uint4* w0 = (const uint4*)(blocks + row0 * groups * 16);
    const uint4* w1 = w0 + groups;
    const uint8_t* sc0 = scales + row0 * groups;
    const uint8_t* sc1 = sc0 + groups;
    float acc0 = 0.f, acc1 = 0.f;
    for (int g0 = 0; g0 < groups; g0 += 96) {
        uint4 wa[3], wb[3];
        uint32_t sa[3], sb[3];
#pragma unroll
        for (int u = 0; u < 3; u++) {
            int g = g0 + lane + 32 * u;
            wa[u] = make_uint4(0, 0, 0, 0);
            wb[u] = make_uint4(0, 0, 0, 0);
            sa[u] = 127;
            sb[u] = 127;
            if (g < groups) {
                wa[u] = __ldg(w0 + g);
                sa[u] = sc0[g];
                if (has1) {
                    wb[u] = __ldg(w1 + g);
                    sb[u] = sc1[g];
                }
            }
        }
#pragma unroll
        for (int u = 0; u < 3; u++) {
            int g = g0 + lane + 32 * u;
            if (g < groups) {
                int4 xa = xrow[2 * g], xb = xrow[2 * g + 1];
                float dx = drow[g];
                int d0 = dot_mxfp4_q8(wa[u], xa, xb, t0, t1, t2, t3);
                int d1 = dot_mxfp4_q8(wb[u], xa, xb, t0, t1, t2, t3);
                acc0 += dx * e8m0_half(sa[u]) * (float)d0;
                acc1 += dx * e8m0_half(sb[u]) * (float)d1;
            }
        }
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        y[(size_t)pair * hidden + ob] = acc0 + bf(bias[row0]);
        if (has1) y[(size_t)pair * hidden + ob + 1] = acc1 + bf(bias[row0 + 1]);
    }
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

// Manifest entries (the definitions carry launch bounds).
extern "C" __global__ void moe_group_pairs(const int*, int, int, int*, int*);
extern "C" __global__ void moe_gate_up_swiglu_gemm(const __nv_bfloat16*, const int*, const int*, const uint8_t*, const uint8_t*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, float, float);
extern "C" __global__ void moe_down_gemm(const __nv_bfloat16*, const int*, const int*, const uint8_t*, const uint8_t*, const __nv_bfloat16*, float*, int, int);
extern "C" __global__ void moe_gate_up_swiglu_q8_tc(const int8_t*, const int8_t*, const float*, const int*, const uint8_t*, const uint8_t*, const __nv_bfloat16*, int8_t*, int8_t*, float*, int, int, int, float, float, int);
extern "C" __global__ void moe_down_q8_tc(const int8_t*, const int8_t*, const float*, const int*, const uint8_t*, const uint8_t*, const __nv_bfloat16*, float*, int, int, int);

// ---- Tensor-core expert-major path (decode batches, n_pairs <= 128) ----
// One mma.m16n8k32 (s8) covers 16 weight rows x 8 routed columns x one 32-value MXFP4 group.
// Thread (gid = lane / 4, tid = lane % 4) supplies word tid of its rows' 16-byte group: the LUT's
// even elements fill k 4tid..4tid+3, the odd ones k 16+4tid..; the permuted q8 activations give
// the same split as the ints at 8tid and 8tid+4.

__device__ __forceinline__ uint32_t ldg_w32(const uint8_t* p) {
    uint32_t r;
    asm("ld.global.nc.L1::evict_last.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

// Elements 0..3 and 4..7 of an MXFP4 word as int8 (x2) in natural order.
__device__ __forceinline__ int2 lut_nat(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    uint32_t m = q4 & 0x77777777u;
    uint32_t sel = 0x32103210u | ((q4 >> 1) & 0x44444444u);
    uint32_t lo0 = __byte_perm(t0, t1, m), hi0 = __byte_perm(t2, t3, m);
    uint32_t lo1 = __byte_perm(t0, t1, m >> 16), hi1 = __byte_perm(t2, t3, m >> 16);
    return make_int2((int)__byte_perm(lo0, hi0, sel), (int)__byte_perm(lo1, hi1, sel >> 16));
}

__device__ __forceinline__ void mma_s8(int* d, int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ int prmt_s(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return (int)r;
}

// W x with W = P - N given as non-negative magnitude planes (see the PRMT decode in tc_stream):
// a nibble with its sign bit set selects in PRMT's sign-replicate mode, which yields 0 from the
// non-negative magnitude table, so prmt(code) is P and prmt(code ^ 8) is N.
__device__ __forceinline__ void mma_pn(int* d, int p0, int p1, int p2, int p3, int n0, int n1, int n2, int n3, int b0, int b1) {
    int dn[4];
    mma_s8(d, p0, p1, p2, p3, b0, b1);
    mma_s8(dn, n0, n1, n2, n3, b0, b1);
#pragma unroll
    for (int q = 0; q < 4; q++) d[q] -= dn[q];
}

#define TC_GS 10            // groups per stage
#define TC_RS 176           // padded smem bytes per row per stage (10 * 16 + 16)
#define TC_NST 3            // stages in the ring
#define TC_WSM (16 * TC_RS * TC_NST + 16 * 96)  // per-warp smem: ring + scales (16 rows x up to 96 groups)

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

// One warp streams 16 consecutive weight rows (row r at wrow + r * groups * 16, scales at srow + r * groups)
// through a cp.async ring and multiplies them by up to 8 q8x2 columns. Slot s (0..15) of the mma
// is row slot_row(s): interleaved (gate/up) puts rows 2s and 2s+1 in slots s and s + 8.
// acc[0..1]: slot gid, cols 2tid, 2tid+1; acc[2..3]: slot gid + 8. groups % TC_GS == 0, groups <= 96.
template <bool TWO>
__device__ __forceinline__ void tc_stream(uint8_t* sm, const uint8_t* wrow, const uint8_t* srow, int groups, bool inter_rows, const int8_t* xcol, const int8_t* xcol2,
                                          const float* d0, const float* d1, float* acc, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    int lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    uint8_t* sc = sm + 16 * TC_RS * TC_NST;
    int nst = groups / TC_GS;
    size_t rb = (size_t)groups * 16;
    uint32_t soff[5], doff[5];
#pragma unroll
    for (int j = 0; j < 5; j++) {
        int c = lane + 32 * j, r = c / TC_GS, gg = c % TC_GS;
        soff[j] = r * (uint32_t)rb + gg * 16;
        doff[j] = r * TC_RS + gg * 16;
    }
    auto issue = [&](int st) {
        uint8_t* buf = sm + (st % TC_NST) * 16 * TC_RS;
        const uint8_t* src = wrow + st * TC_GS * 16;
#pragma unroll
        for (int j = 0; j < 5; j++) cp_async16(buf + doff[j], src + soff[j]);
    };
    // scales of the 16 rows: 16 * groups bytes, contiguous and 16-byte aligned
    for (int c = lane; c < groups; c += 32) cp_async16(sc + c * 16, srow + c * 16);
    issue(0);
    cp_commit();
    if (nst > 1) issue(1);
    cp_commit();
    int ra = inter_rows ? 2 * gid : gid, rbw = inter_rows ? 2 * gid + 1 : gid + 8;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
    for (int st = 0; st < nst; st++) {
        if (st + 2 < nst) issue(st + 2);
        cp_commit();
        cp_wait<2>();
        __syncwarp();
        const uint8_t* buf = sm + (st % TC_NST) * 16 * TC_RS;
        const uint16_t* sa16 = (const uint16_t*)(sc + ra * groups + st * TC_GS);
        const uint16_t* sb16 = (const uint16_t*)(sc + rbw * groups + st * TC_GS);
        const int4* xp = (const int4*)(xcol + st * TC_GS * 32 + 16 * tid);
        const int4* xp2 = (const int4*)(xcol2 + st * TC_GS * 32 + 16 * tid);
        const float2* dp0 = (const float2*)(d0 + st * TC_GS);
        const float2* dp1 = (const float2*)(d1 + st * TC_GS);
#pragma unroll
        for (int pp = 0; pp < TC_GS / 2; pp++) {
            int4 xb = xp[pp * 4], xr = make_int4(0, 0, 0, 0);
            if (TWO) xr = xp2[pp * 4];
            float2 x0 = dp0[pp], x1 = dp1[pp];
            uint32_t sab = sa16[pp], sbb = sb16[pp];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                int gg = 2 * pp + h;
                uint32_t wa = *(const uint32_t*)(buf + ra * TC_RS + gg * 16 + 4 * tid);
                uint32_t wb = *(const uint32_t*)(buf + rbw * TC_RS + gg * 16 + 4 * tid);
                uint32_t wan = wa ^ 0x88888888u, wbn = wb ^ 0x88888888u;
                int pa0 = prmt_s(t0, t1, wa), pa1 = prmt_s(t0, t1, wa >> 16), na0 = prmt_s(t0, t1, wan), na1 = prmt_s(t0, t1, wan >> 16);
                int pb0 = prmt_s(t0, t1, wb), pb1 = prmt_s(t0, t1, wb >> 16), nb0 = prmt_s(t0, t1, wbn), nb1 = prmt_s(t0, t1, wbn >> 16);
                int b0 = h ? xb.z : xb.x, b1 = h ? xb.w : xb.y;
                int r0 = h ? xr.z : xr.x, r1 = h ? xr.w : xr.y;
                int d[4], dr[4];
                mma_pn(d, pa0, pb0, pa1, pb1, na0, nb0, na1, nb1, b0, b1);
                // 2^(s - 128) applied as an exponent add (scales are e8m0, x scales are normal floats)
                int ea = (int)((h ? (sab >> 8) : sab) & 255) - 128, eb = (int)((h ? (sbb >> 8) : sbb) & 255) - 128;
                if (TWO) {
                    mma_pn(dr, pa0, pb0, pa1, pb1, na0, nb0, na1, nb1, r0, r1);
#pragma unroll
                    for (int q = 0; q < 4; q++) d[q] = d[q] * 256 + dr[q];
                } else {
                    ea += 8;  // one plane: x = 256 d q
                    eb += 8;
                }
                int xa0 = __float_as_int(h ? x0.y : x0.x), xa1 = __float_as_int(h ? x1.y : x1.x);
                acc[0] += (float)d[0] * __int_as_float(xa0 + (ea << 23));
                acc[1] += (float)d[1] * __int_as_float(xa1 + (ea << 23));
                acc[2] += (float)d[2] * __int_as_float(xa0 + (eb << 23));
                acc[3] += (float)d[3] * __int_as_float(xa1 + (eb << 23));
            }
        }
        __syncwarp();
    }
}

template <int NB>
__device__ __forceinline__ void tc_stream2(uint8_t* sm, const uint8_t* wrow, const uint8_t* srow, int groups, bool inter_rows, const int8_t* xcol, const int8_t* xcolB,
                                          const float* d0, const float* d1, const float* d0B, const float* d1B, float* acc, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    int lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    uint8_t* sc = sm + 16 * TC_RS * TC_NST;
    int nst = groups / TC_GS;
    size_t rb = (size_t)groups * 16;
    uint32_t soff[5], doff[5];
#pragma unroll
    for (int j = 0; j < 5; j++) {
        int c = lane + 32 * j, r = c / TC_GS, gg = c % TC_GS;
        soff[j] = r * (uint32_t)rb + gg * 16;
        doff[j] = r * TC_RS + gg * 16;
    }
    auto issue = [&](int st) {
        uint8_t* buf = sm + (st % TC_NST) * 16 * TC_RS;
        const uint8_t* src = wrow + st * TC_GS * 16;
#pragma unroll
        for (int j = 0; j < 5; j++) cp_async16(buf + doff[j], src + soff[j]);
    };
    // scales of the 16 rows: 16 * groups bytes, contiguous and 16-byte aligned
    for (int c = lane; c < groups; c += 32) cp_async16(sc + c * 16, srow + c * 16);
    issue(0);
    cp_commit();
    if (nst > 1) issue(1);
    cp_commit();
    int ra = inter_rows ? 2 * gid : gid, rbw = inter_rows ? 2 * gid + 1 : gid + 8;
    for (int q = 0; q < 4 * NB; q++) acc[q] = 0.f;
    for (int st = 0; st < nst; st++) {
        if (st + 2 < nst) issue(st + 2);
        cp_commit();
        cp_wait<2>();
        __syncwarp();
        const uint8_t* buf = sm + (st % TC_NST) * 16 * TC_RS;
        const uint16_t* sa16 = (const uint16_t*)(sc + ra * groups + st * TC_GS);
        const uint16_t* sb16 = (const uint16_t*)(sc + rbw * groups + st * TC_GS);
        const int4* xp = (const int4*)(xcol + st * TC_GS * 32 + 16 * tid);
        const int4* xpB = (const int4*)(xcolB + st * TC_GS * 32 + 16 * tid);
        const float2* dp0 = (const float2*)(d0 + st * TC_GS);
        const float2* dp1 = (const float2*)(d1 + st * TC_GS);
        const float2* dp0B = (const float2*)(d0B + st * TC_GS);
        const float2* dp1B = (const float2*)(d1B + st * TC_GS);
#pragma unroll
        for (int pp = 0; pp < TC_GS / 2; pp++) {
            int4 xb = xp[pp * 4], xbB = make_int4(0, 0, 0, 0);
            float2 x0 = dp0[pp], x1 = dp1[pp], x0B = make_float2(0.f, 0.f), x1B = x0B;
            if (NB > 1) { xbB = xpB[pp * 4]; x0B = dp0B[pp]; x1B = dp1B[pp]; }
            uint32_t sab = sa16[pp], sbb = sb16[pp];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                int gg = 2 * pp + h;
                uint32_t wa = *(const uint32_t*)(buf + ra * TC_RS + gg * 16 + 4 * tid);
                uint32_t wb = *(const uint32_t*)(buf + rbw * TC_RS + gg * 16 + 4 * tid);
                uint32_t wan = wa ^ 0x88888888u, wbn = wb ^ 0x88888888u;
                int pa0 = prmt_s(t0, t1, wa), pa1 = prmt_s(t0, t1, wa >> 16), na0 = prmt_s(t0, t1, wan), na1 = prmt_s(t0, t1, wan >> 16);
                int pb0 = prmt_s(t0, t1, wb), pb1 = prmt_s(t0, t1, wb >> 16), nb0 = prmt_s(t0, t1, wbn), nb1 = prmt_s(t0, t1, wbn >> 16);
                int ea = (int)((h ? (sab >> 8) : sab) & 255) - 128 + 8, eb = (int)((h ? (sbb >> 8) : sbb) & 255) - 128 + 8;
                {
                    int d[4];
                    mma_pn(d, pa0, pb0, pa1, pb1, na0, nb0, na1, nb1, h ? xb.z : xb.x, h ? xb.w : xb.y);
                    int xa0 = __float_as_int(h ? x0.y : x0.x), xa1 = __float_as_int(h ? x1.y : x1.x);
                    acc[0] += (float)d[0] * __int_as_float(xa0 + (ea << 23));
                    acc[1] += (float)d[1] * __int_as_float(xa1 + (ea << 23));
                    acc[2] += (float)d[2] * __int_as_float(xa0 + (eb << 23));
                    acc[3] += (float)d[3] * __int_as_float(xa1 + (eb << 23));
                }
                if (NB > 1) {
                    int d[4];
                    mma_pn(d, pa0, pb0, pa1, pb1, na0, nb0, na1, nb1, h ? xbB.z : xbB.x, h ? xbB.w : xbB.y);
                    int xa0 = __float_as_int(h ? x0B.y : x0B.x), xa1 = __float_as_int(h ? x1B.y : x1B.x);
                    acc[4] += (float)d[0] * __int_as_float(xa0 + (ea << 23));
                    acc[5] += (float)d[1] * __int_as_float(xa1 + (ea << 23));
                    acc[6] += (float)d[2] * __int_as_float(xa0 + (eb << 23));
                    acc[7] += (float)d[3] * __int_as_float(xa1 + (eb << 23));
                }
            }
        }
        __syncwarp();
    }
}

// Grid: (inter / 32, n_experts); block: 128. Warp w: outputs i0 + 8w + gid (gate row 2i, up row 2i+1).
extern "C" __launch_bounds__(128, 3) __global__ void moe_gate_up_swiglu_q8_tc(const int8_t* xq, const int8_t* xq2, const float* xd, const int* idx, const uint8_t* blocks, const uint8_t* scales, const __nv_bfloat16* bias,
                                                    int8_t* aq, int8_t* aq2, float* ad, int hidden, int inter, int k, float alpha, float limit, int n_pairs) {
    __shared__ int sel[256];
    __shared__ int cnt;
    __shared__ float a[16][33];
    __shared__ __align__(16) uint8_t smw[4][TC_WSM];
    const uint32_t* tb = (const uint32_t*)MXFP4_I8;
    uint32_t t0 = tb[0], t1 = tb[1], t2 = tb[2], t3 = tb[3];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    int e = blockIdx.y;
    if (threadIdx.x == 0) cnt = 0;
    pdl_wait();
    __syncthreads();
    for (int q = threadIdx.x; q < n_pairs; q += 128) if (idx[q] == e) sel[atomicAdd(&cnt, 1)] = q;
    __syncthreads();
    int n = cnt;
    if (n == 0) return;
    int groups = hidden / 32, ig = inter / 32;
    int i = blockIdx.x * 32 + warp * 8 + gid;
    size_t rg = (size_t)e * 2 * inter + 2 * (size_t)i;
    size_t rt = (size_t)e * 2 * inter + 2 * (size_t)(blockIdx.x * 32 + warp * 8);
    float bg = bf(bias[rg]), bu = bf(bias[rg + 1]);
    for (int c0 = 0; c0 < n; c0 += 16) {
        int cg = min(c0 + gid, n - 1), ca = min(c0 + 2 * tid, n - 1), cb = min(c0 + 2 * tid + 1, n - 1);
        int cgB = min(c0 + 8 + gid, n - 1), caB = min(c0 + 8 + 2 * tid, n - 1), cbB = min(c0 + 9 + 2 * tid, n - 1);
        int tg = sel[cg] / k, ta = sel[ca] / k, tbk = sel[cb] / k;
        int tgB = sel[cgB] / k, taB = sel[caB] / k, tbB = sel[cbB] / k;
        float acc[8];
        const uint8_t* wr = blocks + rt * groups * 16;
        const uint8_t* sr = scales + rt * groups;
        if (n - c0 > 8)
            tc_stream2<2>(smw[warp], wr, sr, groups, true, xq + (size_t)tg * hidden, xq + (size_t)tgB * hidden, xd + (size_t)ta * groups, xd + (size_t)tbk * groups, xd + (size_t)taB * groups, xd + (size_t)tbB * groups, acc, t0, t1, t2, t3);
        else
            tc_stream2<1>(smw[warp], wr, sr, groups, true, xq + (size_t)tg * hidden, xq + (size_t)tg * hidden, xd + (size_t)ta * groups, xd + (size_t)tbk * groups, xd + (size_t)ta * groups, xd + (size_t)tbk * groups, acc, t0, t1, t2, t3);
#pragma unroll
        for (int nb = 0; nb < 2; nb++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float gv = fminf(acc[4 * nb + h] + bg, limit), uv = fminf(fmaxf(acc[4 * nb + 2 + h] + bu, -limit), limit);
            a[8 * nb + 2 * tid + h][warp * 8 + gid] = (uv + 1.f) * gv / (1.f + __expf(-alpha * gv));
        }
        __syncthreads();
        for (int j = warp; j < 16 && c0 + j < n; j += 4) {
            int pair = sel[c0 + j];
            q8_store2(a[j][lane], aq + (size_t)pair * inter + (blockIdx.x >> 1) * 64, aq2 + (size_t)pair * inter + (blockIdx.x >> 1) * 64, blockIdx.x & 1, ad + (size_t)pair * ig + blockIdx.x, lane);
        }
        __syncthreads();
    }
}

// Grid: (hidden / 64, n_experts); block: 128. Warp w: rows o0 + 16w + gid and + 8.
extern "C" __launch_bounds__(128, 3) __global__ void moe_down_q8_tc(const int8_t* aq, const int8_t* aq2, const float* ad, const int* idx, const uint8_t* blocks, const uint8_t* scales, const __nv_bfloat16* bias, float* y,
                                          int hidden, int inter, int n_pairs) {
    __shared__ int sel[256];
    __shared__ int cnt;
    __shared__ __align__(16) uint8_t smw[4][TC_WSM];
    const uint32_t* tb = (const uint32_t*)MXFP4_I8;
    uint32_t t0 = tb[0], t1 = tb[1], t2 = tb[2], t3 = tb[3];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    int e = blockIdx.y;
    if (threadIdx.x == 0) cnt = 0;
    pdl_wait();
    __syncthreads();
    for (int q = threadIdx.x; q < n_pairs; q += 128) if (idx[q] == e) sel[atomicAdd(&cnt, 1)] = q;
    __syncthreads();
    int n = cnt;
    if (n == 0) return;
    int groups = inter / 32;
    int o0 = blockIdx.x * 64 + warp * 16 + gid, o1 = o0 + 8;
    size_t r0 = (size_t)e * hidden + o0, r1 = (size_t)e * hidden + o1;
    float b0 = bf(bias[r0]), b1 = bf(bias[r1]);
    size_t rt = (size_t)e * hidden + blockIdx.x * 64 + warp * 16;
    for (int c0 = 0; c0 < n; c0 += 16) {
        int cg = min(c0 + gid, n - 1), ca = min(c0 + 2 * tid, n - 1), cb = min(c0 + 2 * tid + 1, n - 1);
        int cgB = min(c0 + 8 + gid, n - 1), caB = min(c0 + 8 + 2 * tid, n - 1), cbB = min(c0 + 9 + 2 * tid, n - 1);
        int pg = sel[cg], pa = sel[ca], pb = sel[cb];
        int pgB = sel[cgB], paB = sel[caB], pbB = sel[cbB];
        float acc[8];
        const uint8_t* wr = blocks + rt * groups * 16;
        const uint8_t* sr = scales + rt * groups;
        if (n - c0 > 8)
            tc_stream2<2>(smw[warp], wr, sr, groups, false, aq + (size_t)pg * inter, aq + (size_t)pgB * inter, ad + (size_t)pa * groups, ad + (size_t)pb * groups, ad + (size_t)paB * groups, ad + (size_t)pbB * groups, acc, t0, t1, t2, t3);
        else
            tc_stream2<1>(smw[warp], wr, sr, groups, false, aq + (size_t)pg * inter, aq + (size_t)pg * inter, ad + (size_t)pa * groups, ad + (size_t)pb * groups, ad + (size_t)pa * groups, ad + (size_t)pb * groups, acc, t0, t1, t2, t3);
#pragma unroll
        for (int nb = 0; nb < 2; nb++) {
            int ja = c0 + 8 * nb + 2 * tid, jb = ja + 1;
            int qa = nb ? paB : pa, qb = nb ? pbB : pb;
            if (ja < n) {
                y[(size_t)qa * hidden + o0] = acc[4 * nb] + b0;
                y[(size_t)qa * hidden + o1] = acc[4 * nb + 2] + b1;
            }
            if (jb < n) {
                y[(size_t)qb * hidden + o0] = acc[4 * nb + 1] + b0;
                y[(size_t)qb * hidden + o1] = acc[4 * nb + 3] + b1;
            }
        }
    }
}

extern "C" __global__ void moe_gate_up_swiglu_q8_tc_ord(const int8_t*, const int8_t*, const float*, const int*, const uint8_t*, const uint8_t*, const __nv_bfloat16*, int8_t*, int8_t*, float*, int, int, int, float, float, int);
extern "C" __global__ void moe_down_q8_tc_ord(const int8_t*, const int8_t*, const float*, const int*, const uint8_t*, const uint8_t*, const __nv_bfloat16*, float*, int, int, int);
// Variants of the two kernels above for batches of more than 64 pairs: blocks take experts in
// decreasing order of routed count.
extern "C" __launch_bounds__(128, 3) __global__ void moe_gate_up_swiglu_q8_tc_ord(const int8_t* xq, const int8_t* xq2, const float* xd, const int* idx, const uint8_t* blocks, const uint8_t* scales, const __nv_bfloat16* bias,
                                                    int8_t* aq, int8_t* aq2, float* ad, int hidden, int inter, int k, float alpha, float limit, int n_pairs) {
    __shared__ int sel[256];
    __shared__ int cnt;
    __shared__ float a[16][33];
    __shared__ __align__(16) uint8_t smw[4][TC_WSM];
    const uint32_t* tb = (const uint32_t*)MXFP4_I8;
    uint32_t t0 = tb[0], t1 = tb[1], t2 = tb[2], t3 = tb[3];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    __shared__ int ecnt[64], eord;
    if (threadIdx.x == 0) cnt = 0;
    if (threadIdx.x < 64) ecnt[threadIdx.x] = 0;
    pdl_wait();
    __syncthreads();
    // Blocks take experts in decreasing order of routed count, so the longest blocks start first.
    if (n_pairs > 64) {
    for (int q = threadIdx.x; q < n_pairs; q += 128) atomicAdd(&ecnt[idx[q]], 1);
    __syncthreads();
    }
    if (n_pairs <= 64) {
        if (threadIdx.x == 0) eord = blockIdx.y;
    } else if ((int)threadIdx.x < (int)gridDim.y) {
        int me = ecnt[threadIdx.x], r = 0;
        for (int j = 0; j < (int)gridDim.y; j++) r += (ecnt[j] > me) || (ecnt[j] == me && j < (int)threadIdx.x);
        if (r == (int)blockIdx.y) eord = threadIdx.x;
    }
    __syncthreads();
    int e = eord;
    for (int q = threadIdx.x; q < n_pairs; q += 128) if (idx[q] == e) sel[atomicAdd(&cnt, 1)] = q;
    __syncthreads();
    int n = cnt;
    if (n == 0) return;
    int groups = hidden / 32, ig = inter / 32;
    int i = blockIdx.x * 32 + warp * 8 + gid;
    size_t rg = (size_t)e * 2 * inter + 2 * (size_t)i;
    size_t rt = (size_t)e * 2 * inter + 2 * (size_t)(blockIdx.x * 32 + warp * 8);
    float bg = bf(bias[rg]), bu = bf(bias[rg + 1]);
    for (int c0 = 0; c0 < n; c0 += 16) {
        int cg = min(c0 + gid, n - 1), ca = min(c0 + 2 * tid, n - 1), cb = min(c0 + 2 * tid + 1, n - 1);
        int cgB = min(c0 + 8 + gid, n - 1), caB = min(c0 + 8 + 2 * tid, n - 1), cbB = min(c0 + 9 + 2 * tid, n - 1);
        int tg = sel[cg] / k, ta = sel[ca] / k, tbk = sel[cb] / k;
        int tgB = sel[cgB] / k, taB = sel[caB] / k, tbB = sel[cbB] / k;
        float acc[8];
        const uint8_t* wr = blocks + rt * groups * 16;
        const uint8_t* sr = scales + rt * groups;
        if (n - c0 > 8)
            tc_stream2<2>(smw[warp], wr, sr, groups, true, xq + (size_t)tg * hidden, xq + (size_t)tgB * hidden, xd + (size_t)ta * groups, xd + (size_t)tbk * groups, xd + (size_t)taB * groups, xd + (size_t)tbB * groups, acc, t0, t1, t2, t3);
        else
            tc_stream2<1>(smw[warp], wr, sr, groups, true, xq + (size_t)tg * hidden, xq + (size_t)tg * hidden, xd + (size_t)ta * groups, xd + (size_t)tbk * groups, xd + (size_t)ta * groups, xd + (size_t)tbk * groups, acc, t0, t1, t2, t3);
#pragma unroll
        for (int nb = 0; nb < 2; nb++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float gv = fminf(acc[4 * nb + h] + bg, limit), uv = fminf(fmaxf(acc[4 * nb + 2 + h] + bu, -limit), limit);
            a[8 * nb + 2 * tid + h][warp * 8 + gid] = (uv + 1.f) * gv / (1.f + __expf(-alpha * gv));
        }
        __syncthreads();
        for (int j = warp; j < 16 && c0 + j < n; j += 4) {
            int pair = sel[c0 + j];
            q8_store2(a[j][lane], aq + (size_t)pair * inter + (blockIdx.x >> 1) * 64, aq2 + (size_t)pair * inter + (blockIdx.x >> 1) * 64, blockIdx.x & 1, ad + (size_t)pair * ig + blockIdx.x, lane);
        }
        __syncthreads();
    }
}

extern "C" __launch_bounds__(128, 3) __global__ void moe_down_q8_tc_ord(const int8_t* aq, const int8_t* aq2, const float* ad, const int* idx, const uint8_t* blocks, const uint8_t* scales, const __nv_bfloat16* bias, float* y,
                                          int hidden, int inter, int n_pairs) {
    __shared__ int sel[256];
    __shared__ int cnt;
    __shared__ __align__(16) uint8_t smw[4][TC_WSM];
    const uint32_t* tb = (const uint32_t*)MXFP4_I8;
    uint32_t t0 = tb[0], t1 = tb[1], t2 = tb[2], t3 = tb[3];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    __shared__ int ecnt[64], eord;
    if (threadIdx.x == 0) cnt = 0;
    if (threadIdx.x < 64) ecnt[threadIdx.x] = 0;
    pdl_wait();
    __syncthreads();
    // Blocks take experts in decreasing order of routed count, so the longest blocks start first.
    if (n_pairs > 64) {
    for (int q = threadIdx.x; q < n_pairs; q += 128) atomicAdd(&ecnt[idx[q]], 1);
    __syncthreads();
    }
    if (n_pairs <= 64) {
        if (threadIdx.x == 0) eord = blockIdx.y;
    } else if ((int)threadIdx.x < (int)gridDim.y) {
        int me = ecnt[threadIdx.x], r = 0;
        for (int j = 0; j < (int)gridDim.y; j++) r += (ecnt[j] > me) || (ecnt[j] == me && j < (int)threadIdx.x);
        if (r == (int)blockIdx.y) eord = threadIdx.x;
    }
    __syncthreads();
    int e = eord;
    for (int q = threadIdx.x; q < n_pairs; q += 128) if (idx[q] == e) sel[atomicAdd(&cnt, 1)] = q;
    __syncthreads();
    int n = cnt;
    if (n == 0) return;
    int groups = inter / 32;
    int o0 = blockIdx.x * 64 + warp * 16 + gid, o1 = o0 + 8;
    size_t r0 = (size_t)e * hidden + o0, r1 = (size_t)e * hidden + o1;
    float b0 = bf(bias[r0]), b1 = bf(bias[r1]);
    size_t rt = (size_t)e * hidden + blockIdx.x * 64 + warp * 16;
    for (int c0 = 0; c0 < n; c0 += 16) {
        int cg = min(c0 + gid, n - 1), ca = min(c0 + 2 * tid, n - 1), cb = min(c0 + 2 * tid + 1, n - 1);
        int cgB = min(c0 + 8 + gid, n - 1), caB = min(c0 + 8 + 2 * tid, n - 1), cbB = min(c0 + 9 + 2 * tid, n - 1);
        int pg = sel[cg], pa = sel[ca], pb = sel[cb];
        int pgB = sel[cgB], paB = sel[caB], pbB = sel[cbB];
        float acc[8];
        const uint8_t* wr = blocks + rt * groups * 16;
        const uint8_t* sr = scales + rt * groups;
        if (n - c0 > 8)
            tc_stream2<2>(smw[warp], wr, sr, groups, false, aq + (size_t)pg * inter, aq + (size_t)pgB * inter, ad + (size_t)pa * groups, ad + (size_t)pb * groups, ad + (size_t)paB * groups, ad + (size_t)pbB * groups, acc, t0, t1, t2, t3);
        else
            tc_stream2<1>(smw[warp], wr, sr, groups, false, aq + (size_t)pg * inter, aq + (size_t)pg * inter, ad + (size_t)pa * groups, ad + (size_t)pb * groups, ad + (size_t)pa * groups, ad + (size_t)pb * groups, acc, t0, t1, t2, t3);
#pragma unroll
        for (int nb = 0; nb < 2; nb++) {
            int ja = c0 + 8 * nb + 2 * tid, jb = ja + 1;
            int qa = nb ? paB : pa, qb = nb ? pbB : pb;
            if (ja < n) {
                y[(size_t)qa * hidden + o0] = acc[4 * nb] + b0;
                y[(size_t)qa * hidden + o1] = acc[4 * nb + 2] + b1;
            }
            if (jb < n) {
                y[(size_t)qb * hidden + o0] = acc[4 * nb + 1] + b0;
                y[(size_t)qb * hidden + o1] = acc[4 * nb + 3] + b1;
            }
        }
    }
}

// ---- Prefill path: pairs grouped by expert, bf16 tensor-core GEMM with MXFP4 weights dequantized in smem ----
#define GB_BM 64
#define GB_BK 64
#define GB_LD (GB_BK + 8)

// One block of 1024 threads. sorted: pairs grouped by expert; tiles[0] = count, then (beg, len, e) triples.
extern "C" __launch_bounds__(1024) __global__ void moe_group_pairs(const int* idx, int n_pairs, int n_experts, int* sorted, int* tiles) {
    __shared__ int cnt[256], off[256], cur[256];
    pdl_wait();
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) { cnt[e] = 0; cur[e] = 0; }
    __syncthreads();
    for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, nt = 0;
        for (int e = 0; e < n_experts; e++) {
            off[e] = o;
            for (int m = 0; m < cnt[e]; m += GB_BM) {
                tiles[1 + 3 * nt] = o + m;
                tiles[2 + 3 * nt] = min(GB_BM, cnt[e] - m);
                tiles[3 + 3 * nt] = e;
                nt++;
            }
            o += cnt[e];
        }
        tiles[0] = nt;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
        int e = idx[p];
        int s = atomicAdd(&cur[e], 1);
        sorted[off[e] + s] = p;
    }
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// MODE 0: gate/up + SwiGLU. A = x (bf16 [tokens][K]) row = pair / k; out = act bf16 [pairs][N/2].
// MODE 1: down. A = act (bf16 [pairs][K]); out = y f32 [pairs][N].
// Grid: (N / BN, max tiles); block 256.
template <int BN, int MODE>
__device__ __forceinline__ void moe_gemm_body(const __nv_bfloat16* A, const int* sorted, const int* tiles, const uint8_t* blocks, const uint8_t* scales,
                                              const __nv_bfloat16* bias, void* out, int N, int K, int k, float alpha, float limit) {
    constexpr int WN = 4, WM = 2;
    constexpr int WTM = GB_BM / WM, WTN = BN / WN, MT = WTM / 16, NT = WTN / 8;
    constexpr int TPT = BN * 2 / 256;  // 16-byte weight groups per thread per k-step
    __shared__ __align__(16) __nv_bfloat16 As[GB_BM * GB_LD];
    __shared__ __align__(16) __nv_bfloat16 Bs[BN * GB_LD];
    __shared__ int rows[GB_BM];
    pdl_wait();
    int tile = blockIdx.y;
    if (tile >= tiles[0]) return;
    int beg = tiles[1 + 3 * tile], len = tiles[2 + 3 * tile], e = tiles[3 + 3 * tile];
    int n0 = blockIdx.x * BN;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
    int wm = warp / WN, wn = warp % WN;
    if (tid < GB_BM) {
        int p = tid < len ? sorted[beg + tid] : -1;
        rows[tid] = p;
    }
    __syncthreads();
    int groups = K / 32;
    const uint4* ap[2];
    bool av[2];
    for (int u = 0; u < 2; u++) {
        int c = tid + 256 * u, r = c >> 3, q = c & 7;
        int p = rows[r];
        av[u] = p >= 0;
        size_t ar = MODE == 0 ? (size_t)(p >= 0 ? p / k : 0) : (size_t)(p >= 0 ? p : 0);
        ap[u] = (const uint4*)(A + ar * K) + q;
    }
    const uint4* bp[TPT];
    const uint8_t* sp[TPT];
#pragma unroll
    for (int u = 0; u < TPT; u++) {
        int c = tid + 256 * u, br = c >> 1, bh = c & 1;
        size_t brow = (size_t)e * N + min(n0 + br, N - 1);
        bp[u] = (const uint4*)(blocks + brow * groups * 16) + bh;
        sp[u] = scales + brow * groups + bh;
    }
    uint4 ra[2], rb[TPT];
    uint32_t rs[TPT];
    auto gload = [&](int kt) {
        for (int u = 0; u < 2; u++) ra[u] = av[u] ? ap[u][kt * (GB_BK / 8)] : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < TPT; u++) {
            rb[u] = __ldg(bp[u] + kt * 2);
            rs[u] = sp[u][kt * 2];
        }
    };
    auto sstore = [&]() {
        for (int u = 0; u < 2; u++) {
            int c = tid + 256 * u, r = c >> 3, q = c & 7;
            // k order within each 8-chunk: 0,4,1,5,2,6,3,7 (matches the weight dequant below).
            uint4 v = ra[u];
            *(uint4*)(As + r * GB_LD + q * 8) = make_uint4(__byte_perm(v.x, v.z, 0x5410), __byte_perm(v.x, v.z, 0x7632), __byte_perm(v.y, v.w, 0x5410), __byte_perm(v.y, v.w, 0x7632));
        }
#pragma unroll
        for (int u = 0; u < TPT; u++) {
            int c = tid + 256 * u, br = c >> 1, bh = c & 1;
            uint4 raw = rb[u];
            // fp4 bits placed in bf16 exponent/mantissa give value * 2^-126; rescale by 2^(S-127).
            __nv_bfloat162 c126 = __halves2bfloat162(__ushort_as_bfloat16((unsigned short)(253u << 7)), __ushort_as_bfloat16((unsigned short)(253u << 7)));
            uint32_t sv = rs[u];
            bool one = sv >= 1 && sv <= 128;
            unsigned short sb = (unsigned short)(one ? ((sv + 126) << 7) : sv == 0 ? 0x0040u : (sv << 7));
            __nv_bfloat162 sc = __halves2bfloat162(__ushort_as_bfloat16(sb), __ushort_as_bfloat16(sb));
            uint32_t bb[4] = {raw.x, raw.y, raw.z, raw.w};
            uint32_t w[16];
#pragma unroll
            for (int j = 0; j < 16; j++) {
                uint32_t v = bb[j >> 2] >> (4 * (j & 3));  // nibbles j&3 and (j&3)+4 of the word
                uint32_t bits = ((v & 0x00070007u) << 6) | ((v & 0x00080008u) << 12);
                __nv_bfloat162 x = *(__nv_bfloat162*)&bits;
                x = one ? __hmul2(x, sc) : __hmul2(__hmul2(x, c126), sc);
                w[j] = *(uint32_t*)&x;
            }
            uint4* dst = (uint4*)(Bs + br * GB_LD + bh * 32);
            dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
            dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
            dst[2] = make_uint4(w[8], w[9], w[10], w[11]);
            dst[3] = make_uint4(w[12], w[13], w[14], w[15]);
        }
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;
    int nk = K / GB_BK;
    gload(0);
    for (int kt = 0; kt < nk; kt++) {
        __syncthreads();
        sstore();
        __syncthreads();
        if (kt + 1 < nk) gload(kt + 1);
        if (wm * WTM < len)
#pragma unroll
        for (int kk = 0; kk < GB_BK; kk += 16) {
            uint32_t af[MT][4];
#pragma unroll
            for (int i = 0; i < MT; i++) {
                const __nv_bfloat16* a0 = As + (wm * WTM + i * 16 + (lane & 15)) * GB_LD + kk + (lane >> 4) * 8;
                ldsm_x4(af[i], a0);
            }
#pragma unroll
            for (int j = 0; j < NT; j += 2) {
                const __nv_bfloat16* b = Bs + (wn * WTN + j * 8 + (lane & 7) + ((lane >> 4) << 3)) * GB_LD + kk + ((lane >> 3) & 1) * 8;
                uint32_t bq[4];
                ldsm_x4(bq, b);
#pragma unroll
                for (int i = 0; i < MT; i++) {
                    if (i == 0 || wm * WTM + i * 16 < len) {
                        mma_bf16(acc[i][j], af[i], bq[0], bq[1]);
                        mma_bf16(acc[i][j + 1], af[i], bq[2], bq[3]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int hr = 0; hr < 2; hr++) {
            int r = wm * WTM + i * 16 + gid + hr * 8;
            int p = rows[r];
            if (p < 0) continue;
#pragma unroll
            for (int j = 0; j < NT; j++) {
                int n = n0 + wn * WTN + j * 8 + 2 * t4;
                if (n >= N) continue;
                float v0 = acc[i][j][2 * hr] + bf(bias[(size_t)e * N + n]);
                float v1 = acc[i][j][2 * hr + 1] + bf(bias[(size_t)e * N + n + 1]);
                if (MODE == 0) {
                    float gv = fminf(v0, limit), uv = fminf(fmaxf(v1, -limit), limit);
                    float a = (uv + 1.f) * gv / (1.f + __expf(-alpha * gv));
                    ((__nv_bfloat16*)out)[(size_t)p * (N / 2) + n / 2] = __float2bfloat16(a);
                } else {
                    *(float2*)((float*)out + (size_t)p * N + n) = make_float2(v0, v1);
                }
            }
        }
}

extern "C" __launch_bounds__(256, 2) __global__ void moe_gate_up_swiglu_gemm(const __nv_bfloat16* x, const int* sorted, const int* tiles, const uint8_t* blocks, const uint8_t* scales,
                                                                       const __nv_bfloat16* bias, __nv_bfloat16* act, int hidden, int inter, int k, float alpha, float limit) {
    moe_gemm_body<256, 0>(x, sorted, tiles, blocks, scales, bias, act, 2 * inter, hidden, k, alpha, limit);
}

extern "C" __launch_bounds__(256) __global__ void moe_down_gemm(const __nv_bfloat16* act, const int* sorted, const int* tiles, const uint8_t* blocks, const uint8_t* scales,
                                                             const __nv_bfloat16* bias, float* y, int hidden, int inter) {
    moe_gemm_body<128, 1>(act, sorted, tiles, blocks, scales, bias, y, hidden, inter, 1, 0.f, 0.f);
}
