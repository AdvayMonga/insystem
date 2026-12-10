// Small-batch bf16 projections on tensor cores: y[t, n] = sum_k x[t, k] W[n, k] for t < T <= 16,
// W row-major [N, K] bf16, x [T, K] bf16, y [T, N] f32.
#include "common.cuh"

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Four m16n8k16 steps over a 64-wide k chunk. Lane (gid, q) holds elements 8q..8q+7 (u0) and
// 32+8q..32+8q+7 (u1) of its rows / column; the k order inside the mma is a permutation of the
// chunk's, the same for both operands.
__device__ __forceinline__ void chunk_mma(float (&c)[4], uint4 r0, uint4 r1, uint4 s0, uint4 s1, uint4 x0, uint4 x1) {
    mma_bf16(c, r0.x, s0.x, r0.y, s0.y, x0.x, x0.y);
    mma_bf16(c, r0.z, s0.z, r0.w, s0.w, x0.z, x0.w);
    mma_bf16(c, r1.x, s1.x, r1.y, s1.y, x1.x, x1.y);
    mma_bf16(c, r1.z, s1.z, r1.w, s1.w, x1.z, x1.w);
}

// Grid: (N / 16, ks); block: 256 (8 warps x ks blocks splitting K in 64-wide chunks; block y
// writes its partial sums to y + y T N). K % 64 == 0, N % 16 == 0.
// The weights of each warp's first chunk load before pdl_wait.
extern "C" __global__ void gemv_bf16_mma(const __nv_bfloat16* x, const __nv_bfloat16* W, float* y, int T, int N, int K, int ks);
extern "C" __launch_bounds__(256, 3) __global__ void gemv_bf16_mma(const __nv_bfloat16* x, const __nv_bfloat16* W, float* y, int T, int N, int K, int ks) {
    __shared__ float red[8][32][9];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, q = lane & 3;
    int n0 = blockIdx.x * 16;
    const uint4* w0 = (const uint4*)(W + (size_t)(n0 + gid) * K);
    const uint4* w8 = (const uint4*)(W + (size_t)(n0 + gid + 8) * K);
    int chunks = K / 64;
    int c = blockIdx.y * 8 + warp, cstep = 8 * ks;
    y += (size_t)blockIdx.y * T * N;
    uint4 r0 = make_uint4(0, 0, 0, 0), r1 = r0, s0 = r0, s1 = r0;
    if (c < chunks) {
        r0 = __ldg(w0 + c * 8 + q); r1 = __ldg(w0 + c * 8 + 4 + q);
        s0 = __ldg(w8 + c * 8 + q); s1 = __ldg(w8 + c * 8 + 4 + q);
    }
    pdl_wait();
    const uint4* xa = (const uint4*)(x + (size_t)min(gid, T - 1) * K);
    const uint4* xb = (const uint4*)(x + (size_t)min(8 + gid, T - 1) * K);
    bool two = T > 8;
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (; c < chunks; c += cstep) {
        uint4 nr0 = r0, nr1 = r1, ns0 = s0, ns1 = s1;
        int cn = c + cstep;
        if (cn < chunks) {
            nr0 = __ldg(w0 + cn * 8 + q); nr1 = __ldg(w0 + cn * 8 + 4 + q);
            ns0 = __ldg(w8 + cn * 8 + q); ns1 = __ldg(w8 + cn * 8 + 4 + q);
        }
        uint4 x0 = xa[c * 8 + q], x1 = xa[c * 8 + 4 + q];
        chunk_mma(acc[0], r0, r1, s0, s1, x0, x1);
        if (two) {
            uint4 z0 = xb[c * 8 + q], z1 = xb[c * 8 + 4 + q];
            chunk_mma(acc[1], r0, r1, s0, s1, z0, z1);
        }
        r0 = nr0; r1 = nr1; s0 = ns0; s1 = ns1;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) red[warp][lane][j] = acc[j >> 2][j & 3];
    __syncthreads();
    if (warp == 0) {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float s = 0.f;
            for (int w = 0; w < 8; w++) s += red[w][lane][j];
            v[j] = s;
        }
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int t = nt * 8 + 2 * q + (j & 1), n = n0 + gid + (j >> 1) * 8;
                if (t < T) y[(size_t)t * N + n] = v[nt * 4 + j];
            }
    }
}
// gemv_bf16_mma for the qkv projection with the qkv bias, RoPE and the KV cache write fused in
// (as rope_bias_kv_f32). Each block owns rows j..j+7 and j+d/2..j+d/2+7 of one head so rotation
// pairs meet in one lane. Grid: N / 16; block: 256. d % 16 == 0.
extern "C" __global__ void gemv_qkv_rope(const __nv_bfloat16*, const __nv_bfloat16*, float*, int, int, int, const __nv_bfloat16*, const int*, const float*, float, const int*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);
extern "C" __launch_bounds__(256, 3) __global__ void gemv_qkv_rope(const __nv_bfloat16* x, const __nv_bfloat16* W, float* y, int T, int N, int K,
        const __nv_bfloat16* bias, const int* positions, const float* inv_freq, float scale, const int* slots, __nv_bfloat16* kc, __nv_bfloat16* vc, int n_heads, int n_kv, int d, int bs) {
    __shared__ float red[8][32][9];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, q = lane & 3;
    int half = d / 2, bph = d / 16;
    int head = blockIdx.x / bph, jb = (blockIdx.x % bph) * 8;
    int rlo = head * d + jb + gid, rhi = rlo + half;
    const uint4* w0 = (const uint4*)(W + (size_t)rlo * K);
    const uint4* w8 = (const uint4*)(W + (size_t)rhi * K);
    int chunks = K / 64;
    int c = warp;
    uint4 r0 = make_uint4(0, 0, 0, 0), r1 = r0, s0 = r0, s1 = r0;
    if (c < chunks) {
        r0 = __ldg(w0 + c * 8 + q); r1 = __ldg(w0 + c * 8 + 4 + q);
        s0 = __ldg(w8 + c * 8 + q); s1 = __ldg(w8 + c * 8 + 4 + q);
    }
    pdl_wait();
    const uint4* xa = (const uint4*)(x + (size_t)min(gid, T - 1) * K);
    const uint4* xb = (const uint4*)(x + (size_t)min(8 + gid, T - 1) * K);
    bool two = T > 8;
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (; c < chunks; c += 8) {
        uint4 nr0 = r0, nr1 = r1, ns0 = s0, ns1 = s1;
        int cn = c + 8;
        if (cn < chunks) {
            nr0 = __ldg(w0 + cn * 8 + q); nr1 = __ldg(w0 + cn * 8 + 4 + q);
            ns0 = __ldg(w8 + cn * 8 + q); ns1 = __ldg(w8 + cn * 8 + 4 + q);
        }
        uint4 x0 = xa[c * 8 + q], x1 = xa[c * 8 + 4 + q];
        chunk_mma(acc[0], r0, r1, s0, s1, x0, x1);
        if (two) {
            uint4 z0 = xb[c * 8 + q], z1 = xb[c * 8 + 4 + q];
            chunk_mma(acc[1], r0, r1, s0, s1, z0, z1);
        }
        r0 = nr0; r1 = nr1; s0 = ns0; s1 = ns1;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) red[warp][lane][j] = acc[j >> 2][j & 3];
    __syncthreads();
    if (warp == 0) {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float s = 0.f;
            for (int w = 0; w < 8; w++) s += red[w][lane][j];
            v[j] = s;
        }
        int j = jb + gid;
        float blo = bf(bias[rlo]), bhi = bf(bias[rhi]);
        float fr = inv_freq[j];
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                int t = nt * 8 + 2 * q + jj;
                if (t >= T) continue;
                float a = v[nt * 4 + jj] + blo, b = v[nt * 4 + 2 + jj] + bhi;
                int slot = slots[t];
                int blk = slot >= 0 ? slot / bs : 0, sl = slot >= 0 ? slot % bs : 0;
                float* row = y + (size_t)t * N;
                if (head < n_heads + n_kv) {
                    float sn, cs;
                    sincosf((float)positions[t] * fr, &sn, &cs);
                    cs *= scale;
                    sn *= scale;
                    // Same rounding as rope_bias_kv_f32 compiles to: products with a fused, with b rounded.
                    float ra = __fmaf_rn(a, cs, -__fmul_rn(b, sn)), rb = __fmaf_rn(a, sn, __fmul_rn(b, cs));
                    row[rlo] = ra;
                    row[rhi] = rb;
                    if (head >= n_heads && slot >= 0) {
                        size_t o = (((size_t)blk * n_kv + (head - n_heads)) * bs + sl) * d;
                        kc[o + j] = __float2bfloat16(ra);
                        kc[o + j + half] = __float2bfloat16(rb);
                    }
                } else {
                    row[rlo] = a;
                    row[rhi] = b;
                    if (slot >= 0) {
                        size_t o = (((size_t)blk * n_kv + (head - n_heads - n_kv)) * bs + sl) * d;
                        vc[o + j] = __float2bfloat16(a);
                        vc[o + j + half] = __float2bfloat16(b);
                    }
                }
            }
    }
}
