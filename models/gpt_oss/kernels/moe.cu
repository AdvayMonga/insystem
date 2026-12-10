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
    pdl_wait();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    size_t e = blockIdx.y;
    int groups = hidden / 32, ig = inter / 32;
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
#pragma unroll 1
            for (int r = 0; r < 4; r++) {
                int i = blockIdx.x * 32 + warp * 4 + r;
                size_t rg = e * 2 * inter + 2 * (size_t)i;
                const uint4* wg = (const uint4*)(blocks + rg * groups * 16);
                const uint4* wu = wg + groups;
                const uint8_t* sg = scales + rg * groups;
                const uint8_t* su = sg + groups;
                uint4 wa[3], wb[3];
                uint32_t sa[3], sb[3];
#pragma unroll
                for (int u = 0; u < 3; u++) {
                    int g = lane + 32 * u;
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
    pdl_wait();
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
            uint4 wa[3], wb[3];
            uint32_t sa[3], sb[3];
#pragma unroll
            for (int u = 0; u < 3; u++) {
                int g = lane + 32 * u;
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
