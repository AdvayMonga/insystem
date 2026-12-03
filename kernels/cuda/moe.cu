// Routed experts with MXFP4 weights (gpt-oss): top-k routing, grouping the (token, expert) pairs
// by expert, the experts' projections as one tiled matmul per expert, the clamped SwiGLU, and the
// weighted sum over each token's experts.
//
// An MXFP4 matrix row of n inputs is n/32 groups; each group is 16 bytes of 4-bit values (low
// nibble first) and one scale byte, an exponent with bias 127.
#include <mma.h>
#include "common.cuh"

using namespace nvcuda;

__constant__ float FP4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// The k largest of each token's router logits, and their softmax. Grid: tokens; block: 32.
extern "C" __global__ void topk_softmax(const float* logits, int* idx, float* w, int n_experts, int k) {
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

// Groups the pairs by expert: `sorted` lists pair ids expert by expert, and each expert's run is
// cut into tiles of at most `bm` pairs for moe_gemm_mxfp4. Pair p is token p / k's choice idx[p].
// Grid: 1; block: 1024; shared: 2 n_experts ints.
extern "C" __global__ void moe_align(const int* idx, int pairs, int n_experts, int bm, int* sorted, int* tile_expert, int* tile_start, int* tile_len, int* num_tiles) {
    extern __shared__ int sh[];
    int *count = sh, *cursor = sh + n_experts;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) count[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) atomicAdd(&count[idx[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int off = 0, nt = 0;
        for (int e = 0; e < n_experts; e++) {
            cursor[e] = off;
            for (int s = 0; s < count[e]; s += bm) {
                tile_expert[nt] = e;
                tile_start[nt] = off + s;
                tile_len[nt] = min(bm, count[e] - s);
                nt++;
            }
            off += count[e];
        }
        *num_tiles = nt;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) sorted[atomicAdd(&cursor[idx[p]], 1)] = p;
}

constexpr int MOE_BM = 32, MOE_BN = 64, MOE_BK = 64, MOE_LD = MOE_BK + 8;

// out[p, o] = W[e] row o . x[p / x_div] + bias[e, o] for each pair p of a tile and e its expert:
// each block dequantizes a 64-row slice of the expert's weights once for up to 32 pairs and
// multiplies on tensor cores (bf16 in, f32 accumulate). n and k are multiples of 64.
// Grid: (most tiles, n / 64); blocks past num_tiles exit. Block: 128.
extern "C" __global__ void moe_gemm_mxfp4(const __nv_bfloat16* x, int x_div, const int* sorted, const int* tile_expert, const int* tile_start, const int* tile_len, const int* num_tiles, const uint8_t* blocks, const uint8_t* scales, const __nv_bfloat16* bias, float* out, int n, int k) {
    if (blockIdx.x >= *num_tiles) return;
    __shared__ __align__(32) __nv_bfloat16 xs[MOE_BM * MOE_LD];
    __shared__ __align__(32) __nv_bfloat16 ws[MOE_BN * MOE_LD];
    __shared__ __align__(32) float cs[MOE_BM * MOE_BN];
    __shared__ int rows[MOE_BM];
    int e = tile_expert[blockIdx.x], o0 = blockIdx.y * MOE_BN, tid = threadIdx.x, warp = tid >> 5;
    if (tid < MOE_BM) rows[tid] = tid < tile_len[blockIdx.x] ? sorted[tile_start[blockIdx.x] + tid] : -1;
    __syncthreads();
    int groups = k / 32;
    const uint8_t* wb = blocks + ((size_t)e * n + o0) * groups * 16;
    const uint8_t* wsc = scales + ((size_t)e * n + o0) * groups;
    // Loads: each thread copies 16 inputs of one pair and dequantizes one group of one row.
    int xr = tid >> 2, xc = (tid & 3) * 16, wr = tid >> 1, wg = tid & 1;
    const __nv_bfloat16* xrow = rows[xr] >= 0 ? x + (size_t)(rows[xr] / x_div) * k : nullptr;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.f);
    wmma::fill_fragment(acc[1], 0.f);
    for (int k0 = 0; k0 < k; k0 += MOE_BK) {
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (xrow) {
            a = *(const uint4*)(xrow + k0 + xc);
            b = *(const uint4*)(xrow + k0 + xc + 8);
        }
        *(uint4*)(xs + xr * MOE_LD + xc) = a;
        *(uint4*)(xs + xr * MOE_LD + xc + 8) = b;
        int g = k0 / 32 + wg;
        uint4 q = *(const uint4*)(wb + ((size_t)wr * groups + g) * 16);
        float sc = exp2f((float)wsc[(size_t)wr * groups + g] - 127.f);
        const uint8_t* qb = (const uint8_t*)&q;
        __nv_bfloat16* dst = ws + wr * MOE_LD + wg * 32;
        for (int i = 0; i < 16; i++) {
            dst[2 * i] = __float2bfloat16(FP4[qb[i] & 15] * sc);
            dst[2 * i + 1] = __float2bfloat16(FP4[qb[i] >> 4] * sc);
        }
        __syncthreads();
        // Warp w computes output columns 16w..16w+15 for both 16-pair halves of the tile.
        for (int kk = 0; kk < MOE_BK; kk += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> wf;
            wmma::load_matrix_sync(wf, ws + warp * 16 * MOE_LD + kk, MOE_LD);
            for (int i = 0; i < 2; i++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> xf;
                wmma::load_matrix_sync(xf, xs + i * 16 * MOE_LD + kk, MOE_LD);
                wmma::mma_sync(acc[i], xf, wf, acc[i]);
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; i++) wmma::store_matrix_sync(cs + i * 16 * MOE_BN + warp * 16, acc[i], MOE_BN, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < MOE_BM * MOE_BN; i += blockDim.x) {
        int r = i / MOE_BN, c = i % MOE_BN;
        if (rows[r] >= 0) out[(size_t)rows[r] * n + o0 + c] = cs[i] + bf(bias[(size_t)e * n + o0 + c]);
    }
}

// act[p, i] = (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha g), g = min(gate, limit), with
// gate and up alternating in gu. Grid: tokens * k; block: 256.
extern "C" __global__ void clamped_swiglu(const float* gu, __nv_bfloat16* act, int inter, float alpha, float limit) {
    const float* r = gu + (size_t)blockIdx.x * 2 * inter;
    __nv_bfloat16* o = act + (size_t)blockIdx.x * inter;
    for (int i = threadIdx.x; i < inter; i += blockDim.x) {
        float g = fminf(r[2 * i], limit), u = fminf(fmaxf(r[2 * i + 1], -limit), limit);
        o[i] = __float2bfloat16((u + 1.f) * g / (1.f + __expf(-alpha * g)));
    }
}

// delta[t] = sum over j of w[t k + j] * y[t k + j]. Grid: tokens; block: 256.
extern "C" __global__ void moe_combine(const float* y, const float* w, float* delta, int hidden, int k) {
    float* o = delta + (size_t)blockIdx.x * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float s = 0.f;
        for (int j = 0; j < k; j++) s += w[blockIdx.x * k + j] * y[((size_t)blockIdx.x * k + j) * hidden + i];
        o[i] = s;
    }
}
