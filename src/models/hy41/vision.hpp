#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <hip/hip_runtime.h>
#include <list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "models/hy41/kernels.cuh"
#include "models/hy41/safetensors.hpp"

namespace engine::hy41 {

// ---------------------------------------------------------------------------
// HY4.1 Flash Native HIP ViT Encoder (27-layer SigLIP-style + rmsnorm_mlp_adapter)
// Runs on GPU 0 with 0 permanent VRAM cost: weights stay in host RAM (~890 MiB BF16)
// and stream 1 layer at a time (~25 MiB) into temporary GPU 0 buffers on image turns.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ float vit_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

// Convert uint8 RGB [H, W, 3] into row-major BF16 patches [gh*gw, 768] in (c, py, px) order,
// normalized as (x / 255.0 - 0.5) / 0.5.
static __global__ void vit_rgb_to_patches_bf16(
    const uint8_t *__restrict__ rgb, // [H, W, 3]
    uint16_t *__restrict__ patches,  // [gh * gw, 768] BF16
    int gw) {
    const int p = blockIdx.x;
    const int k = threadIdx.x; // 0..255
    const int gy = p / gw;
    const int gx = p % gw;
    const int py = k >> 4;
    const int px = k & 15;
    const int W = gw * 16;
    const size_t pix = (size_t(gy * 16 + py) * W + (gx * 16 + px)) * 3;
    const float r = float(rgb[pix + 0]) * (2.0f / 255.0f) - 1.0f;
    const float g = float(rgb[pix + 1]) * (2.0f / 255.0f) - 1.0f;
    const float b = float(rgb[pix + 2]) * (2.0f / 255.0f) - 1.0f;
    uint16_t *dst = patches + size_t(p) * 768;
    dst[0 * 256 + k] = f32_to_bf16(r);
    dst[1 * 256 + k] = f32_to_bf16(g);
    dst[2 * 256 + k] = f32_to_bf16(b);
}

// Add pre-interpolated F32 position embeddings [N, 1152] to x [N, 1152] in-place.
static __global__ void vit_add_f32(
    float *__restrict__ x,
    const float *__restrict__ pos_emb,
    int total_f4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_f4) return;
    float4 a = reinterpret_cast<const float4 *>(x)[i];
    const float4 b = reinterpret_cast<const float4 *>(pos_emb)[i];
    a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    reinterpret_cast<float4 *>(x)[i] = a;
}

// LayerNorm: F32 x [N, D] -> BF16 out [N, D]
static __global__ void vit_layernorm_bf16(
    const float *__restrict__ x,
    const uint16_t *__restrict__ w,
    const uint16_t *__restrict__ b,
    uint16_t *__restrict__ out,
    int D, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads
    __shared__ float smem[8];
    __shared__ float smem_v[8];
    const float *xr = x + size_t(row) * D;
    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) sum += xr[d];
    for (int off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if ((tid & 31) == 0) smem[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += smem[i];
        smem[0] = s / float(D);
    }
    __syncthreads();
    const float mean = smem[0];

    float var = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = xr[d] - mean;
        var += v * v;
    }
    for (int off = 16; off; off >>= 1) var += __shfl_xor(var, off, 32);
    if ((tid & 31) == 0) smem_v[tid >> 5] = var;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += smem_v[i];
        smem_v[0] = rsqrtf(s / float(D) + eps);
    }
    __syncthreads();
    const float inv = smem_v[0];

    uint16_t *orow = out + size_t(row) * D;
    for (int d = tid; d < D; d += 256) {
        const float y = (xr[d] - mean) * inv * bf16_to_f32(w[d]) + bf16_to_f32(b[d]);
        orow[d] = f32_to_bf16(y);
    }
}

// Native gfx1201 BF16 WMMA GEMM for ViT:
// Y[M, N] = A[M, K] @ W[N, K]^T + bias[N]
// Epilogue mode:
//   0 = store F32 to out_f32
//   1 = add to out_f32 (residual)
//   2 = GELU_erf -> store BF16 to out_bf16
//   3 = store BF16 to out_bf16
// Grid: (ceil(N/64), ceil(M/64)), Block: 128 (4 waves = 2x2 warps, each wave 32x32 = 2x2 tiles -> 64x64 tile).
template <int EPI>
static __global__ void vit_gemm_bf16_wmma(
    const uint16_t *__restrict__ A,    // [M, K] BF16
    const uint16_t *__restrict__ W,    // [N, K] BF16
    const uint16_t *__restrict__ bias, // [N] BF16 (optional)
    float *__restrict__ out_f32,       // [M, N] F32 (EPI 0, 1)
    uint16_t *__restrict__ out_bf16,   // [M, N] BF16 (EPI 2, 3)
    int M, int N, int K) {
    const int n0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 32; // 0 or 32
    const int wn = (wave & 1) * 32;  // 0 or 32

    __shared__ uint16_t sA[64][40]; // 64 rows x 32 K (+8 pad = 5 uint4s/row, bank-free, 5.12 KB)
    __shared__ uint16_t sB[64][40]; // 64 cols x 32 K (+8 pad = 5 uint4s/row, bank-free, 5.12 KB)

    Float8 c00 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c01 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c10 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c11 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool full_m = (m0 + 63 < M);
    const bool full_n_tile = (n0 + 63 < N);
    const int r_ld = tid >> 2;
    const int kc = (tid & 3) * 8;
    const int half_id = lane >> 4; // 0 or 1
    const int idx = lane & 15;
    auto load_lds_bf16_8 = [](const uint16_t *p) -> Bf16_8 {
        const uint4 v = *reinterpret_cast<const uint4 *>(p);
        Bf16_8 r;
        r[0] = static_cast<short>(v.x & 0xffffu); r[1] = static_cast<short>(v.x >> 16);
        r[2] = static_cast<short>(v.y & 0xffffu); r[3] = static_cast<short>(v.y >> 16);
        r[4] = static_cast<short>(v.z & 0xffffu); r[5] = static_cast<short>(v.z >> 16);
        r[6] = static_cast<short>(v.w & 0xffffu); r[7] = static_cast<short>(v.w >> 16);
        return r;
    };

    const int k_full_end = K & ~31;
    for (int k0 = 0; k0 < K; k0 += 32) {
        if (k0 < k_full_end && full_m) {
            const uint16_t *ap = A + size_t(m0 + r_ld) * K + k0 + kc;
            *reinterpret_cast<uint4 *>(&sA[r_ld][kc])      = *reinterpret_cast<const uint4 *>(ap);
            *reinterpret_cast<uint4 *>(&sA[r_ld + 32][kc]) = *reinterpret_cast<const uint4 *>(ap + size_t(32) * K);
        } else {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = p * 32 + r_ld;
                const int gm = m0 + r;
                if (gm < M && k0 + kc + 7 < K) {
                    *reinterpret_cast<uint4 *>(&sA[r][kc]) = *reinterpret_cast<const uint4 *>(A + size_t(gm) * K + k0 + kc);
                } else {
                    for (int j = 0; j < 8; ++j)
                        sA[r][kc + j] = (gm < M && k0 + kc + j < K) ? A[size_t(gm) * K + k0 + kc + j] : 0;
                }
            }
        }
        if (k0 < k_full_end && full_n_tile) {
            const uint16_t *wp = W + size_t(n0 + r_ld) * K + k0 + kc;
            *reinterpret_cast<uint4 *>(&sB[r_ld][kc])      = *reinterpret_cast<const uint4 *>(wp);
            *reinterpret_cast<uint4 *>(&sB[r_ld + 32][kc]) = *reinterpret_cast<const uint4 *>(wp + size_t(32) * K);
        } else {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = p * 32 + r_ld;
                const int gn = n0 + r;
                if (gn < N && k0 + kc + 7 < K) {
                    *reinterpret_cast<uint4 *>(&sB[r][kc]) = *reinterpret_cast<const uint4 *>(W + size_t(gn) * K + k0 + kc);
                } else {
                    for (int j = 0; j < 8; ++j)
                        sB[r][kc + j] = (gn < N && k0 + kc + j < K) ? W[size_t(gn) * K + k0 + kc + j] : 0;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const int k_off = kk + half_id * 8;
            const Bf16_8 va0 = load_lds_bf16_8(&sA[wm + idx][k_off]);
            const Bf16_8 va1 = load_lds_bf16_8(&sA[wm + 16 + idx][k_off]);
            const Bf16_8 vb0 = load_lds_bf16_8(&sB[wn + idx][k_off]);
            const Bf16_8 vb1 = load_lds_bf16_8(&sB[wn + 16 + idx][k_off]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb0, va0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb1, va0, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb0, va1, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb1, va1, c11);
        }
        __syncthreads();
    }

    const int n_base = (lane >> 4) * 8;
    const int gn0 = n0 + wn + n_base;
    const int gn1 = gn0 + 16;
    const bool full_n = (gn1 + 7 < N);

    float b0[8], b1[8];
    if (bias) {
        if (full_n) {
            uint16_t tb0[8], tb1[8];
            __builtin_memcpy(tb0, bias + gn0, 16);
            __builtin_memcpy(tb1, bias + gn1, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                b0[j] = bf16_to_f32(tb0[j]);
                b1[j] = bf16_to_f32(tb1[j]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                b0[j] = (gn0 + j < N) ? bf16_to_f32(bias[gn0 + j]) : 0.0f;
                b1[j] = (gn1 + j < N) ? bf16_to_f32(bias[gn1 + j]) : 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) { b0[j] = 0.0f; b1[j] = 0.0f; }
    }

    auto store_row = [&](int gm, const Float8 &r0, const Float8 &r1) {
        if (gm >= M) return;
        if (full_n) {
            if constexpr (EPI == 0) {
                Float8 v0, v1;
                #pragma unroll
                for (int j = 0; j < 8; ++j) { v0[j] = r0[j] + b0[j]; v1[j] = r1[j] + b1[j]; }
                __builtin_memcpy(out_f32 + size_t(gm) * N + gn0, &v0, 32);
                __builtin_memcpy(out_f32 + size_t(gm) * N + gn1, &v1, 32);
            } else if constexpr (EPI == 1) {
                Float8 d0, d1;
                __builtin_memcpy(&d0, out_f32 + size_t(gm) * N + gn0, 32);
                __builtin_memcpy(&d1, out_f32 + size_t(gm) * N + gn1, 32);
                #pragma unroll
                for (int j = 0; j < 8; ++j) { d0[j] += r0[j] + b0[j]; d1[j] += r1[j] + b1[j]; }
                __builtin_memcpy(out_f32 + size_t(gm) * N + gn0, &d0, 32);
                __builtin_memcpy(out_f32 + size_t(gm) * N + gn1, &d1, 32);
            } else if constexpr (EPI == 2) {
                uint16_t o0[8], o1[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o0[j] = f32_to_bf16(vit_gelu_erf(r0[j] + b0[j]));
                    o1[j] = f32_to_bf16(vit_gelu_erf(r1[j] + b1[j]));
                }
                __builtin_memcpy(out_bf16 + size_t(gm) * N + gn0, o0, 16);
                __builtin_memcpy(out_bf16 + size_t(gm) * N + gn1, o1, 16);
            } else {
                uint16_t o0[8], o1[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o0[j] = f32_to_bf16(r0[j] + b0[j]);
                    o1[j] = f32_to_bf16(r1[j] + b1[j]);
                }
                __builtin_memcpy(out_bf16 + size_t(gm) * N + gn0, o0, 16);
                __builtin_memcpy(out_bf16 + size_t(gm) * N + gn1, o1, 16);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (gn0 + j < N) {
                    const float v = r0[j] + b0[j];
                    if constexpr (EPI == 0) out_f32[size_t(gm) * N + gn0 + j] = v;
                    else if constexpr (EPI == 1) out_f32[size_t(gm) * N + gn0 + j] += v;
                    else if constexpr (EPI == 2) out_bf16[size_t(gm) * N + gn0 + j] = f32_to_bf16(vit_gelu_erf(v));
                    else out_bf16[size_t(gm) * N + gn0 + j] = f32_to_bf16(v);
                }
                if (gn1 + j < N) {
                    const float v = r1[j] + b1[j];
                    if constexpr (EPI == 0) out_f32[size_t(gm) * N + gn1 + j] = v;
                    else if constexpr (EPI == 1) out_f32[size_t(gm) * N + gn1 + j] += v;
                    else if constexpr (EPI == 2) out_bf16[size_t(gm) * N + gn1 + j] = f32_to_bf16(vit_gelu_erf(v));
                    else out_bf16[size_t(gm) * N + gn1 + j] = f32_to_bf16(v);
                }
            }
        }
    };

    const int gm0 = m0 + wm + (lane & 15);
    store_row(gm0, c00, c01);
    store_row(gm0 + 16, c10, c11);
}

// Bidirectional BF16 WMMA FlashAttention for ViT: packed QKV [N, 3, 16, 72] BF16 -> Out [N, 16, 72] BF16
// Grid: (ceil(N/64), 16), Block: 128 (4 waves x 16 queries = 64 queries/block, BK=32 in two 16-key sub-tiles).
// Bank-free 16B-aligned sK[32][88] (11 uint4s/row, 5.5 KB) + sVt[80][40] (5 uint4s/row, 6.25 KB) = 11.75 KB LDS,
// wave-shuffle 4x2 transpose into ds_store_b64 (4x fewer LDS stores) and ds_load_b128 into WMMA operands.
static __global__ void vit_flash_attn_bf16_wmma(
    const uint16_t *__restrict__ QKV, // [N, 3456] BF16 (Q: 0..1151, K: 1152..2303, V: 2304..3455)
    uint16_t *__restrict__ O,         // [N, 1152] BF16
    int N) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int h = blockIdx.y;   // 0..15
    const int qi = blockIdx.x * 64 + wave * 16 + r;
    const float scale = 0.11785113019775793f; // 1 / sqrt(72)

    __shared__ uint16_t sK[32][88];  // 5.50 KB (11 uint4/row -> 0 bank conflicts!)
    __shared__ uint16_t sVt[80][40]; // 6.25 KB ( 5 uint4/row -> 0 bank conflicts!)

    auto load_bf16_8 = [](const uint16_t *p) -> Bf16_8 {
        const uint4 v = *reinterpret_cast<const uint4 *>(p);
        Bf16_8 res;
        res[0] = static_cast<short>(v.x & 0xffffu); res[1] = static_cast<short>(v.x >> 16);
        res[2] = static_cast<short>(v.y & 0xffffu); res[3] = static_cast<short>(v.y >> 16);
        res[4] = static_cast<short>(v.z & 0xffffu); res[5] = static_cast<short>(v.z >> 16);
        res[6] = static_cast<short>(v.w & 0xffffu); res[7] = static_cast<short>(v.w >> 16);
        return res;
    };

    Bf16_8 q_reg[5] = {};
    if (qi < N) {
        const uint16_t *qp = QKV + size_t(qi) * 3456 + h * 72;
        #pragma unroll
        for (int c = 0; c < 4; ++c) q_reg[c] = load_bf16_8(qp + c * 16 + half);
        if (half == 0) q_reg[4] = load_bf16_8(qp + 64);
    }

    Float8 o_reg[5] = {};
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const int k_sub = tid >> 3;  // 0..15 (rows within 16-row half-tile)
    const int k_t = tid & 7;     // 0..7 (chunk of 8 BF16 = 16 B)
    const int r4 = (lane >> 3);  // 0..3 (4 consecutive k rows in same wave!)
    const bool r4_odd = (r4 & 1) != 0;
    const bool r4_hi = (r4 & 2) != 0;

    auto store_vt8_b64 = [&](int col, int k_row, uint4 vv) {
        // 4 lanes (r4=0..3) in the same wave hold 4 consecutive k rows for cols [col..col+7].
        // 2-step wave butterfly transposes 4x8 BF16 -> each lane writes 2 aligned uint2 (ds_store_b64)!
        const int k4 = k_row & ~3;
        const uint32_t p0 = __shfl_xor(r4_hi ? vv.x : vv.z, 16, 32);
        const uint32_t p1 = __shfl_xor(r4_hi ? vv.y : vv.w, 16, 32);
        const uint32_t own_a = r4_hi ? p0 : vv.x;
        const uint32_t own_b = r4_hi ? vv.z : p0;
        const uint32_t alt_a = r4_hi ? p1 : vv.y;
        const uint32_t alt_b = r4_hi ? vv.w : p1;
        const uint32_t recv_a = __shfl_xor(r4_odd ? own_a : alt_a, 8, 32);
        const uint32_t recv_b = __shfl_xor(r4_odd ? own_b : alt_b, 8, 32);
        const uint32_t w0 = r4_odd ? recv_a : own_a;
        const uint32_t w1 = r4_odd ? alt_a  : recv_a;
        const uint32_t w2 = r4_odd ? recv_b : own_b;
        const uint32_t w3 = r4_odd ? alt_b  : recv_b;
        const uint2 ev = make_uint2((w0 & 0xffffu) | ((w1 & 0xffffu) << 16),
                                    (w2 & 0xffffu) | ((w3 & 0xffffu) << 16));
        const uint2 od = make_uint2((w0 >> 16) | (w1 & 0xffff0000u),
                                    (w2 >> 16) | (w3 & 0xffff0000u));
        *reinterpret_cast<uint2 *>(&sVt[col + 2 * r4 + 0][k4]) = ev;
        *reinterpret_cast<uint2 *>(&sVt[col + 2 * r4 + 1][k4]) = od;
    };

    for (int k0 = 0; k0 < N; k0 += 32) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int k_row = p * 16 + k_sub;
            const int ki = k0 + k_row;
            const bool k_ok = ki < N;
            const uint16_t *kp = k_ok ? (QKV + size_t(ki) * 3456 + 1152 + h * 72) : nullptr;
            const uint16_t *vp = k_ok ? (QKV + size_t(ki) * 3456 + 2304 + h * 72) : nullptr;
            const int col = k_t * 8;
            const uint4 kv = k_ok ? *reinterpret_cast<const uint4 *>(kp + col) : make_uint4(0, 0, 0, 0);
            const uint4 vv = k_ok ? *reinterpret_cast<const uint4 *>(vp + col) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sK[k_row][col]) = kv;
            store_vt8_b64(col, k_row, vv);
            if (k_t == 0) {
                const uint4 kv8 = k_ok ? *reinterpret_cast<const uint4 *>(kp + 64) : make_uint4(0, 0, 0, 0);
                const uint4 vv8 = k_ok ? *reinterpret_cast<const uint4 *>(vp + 64) : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&sK[k_row][64]) = kv8;
                store_vt8_b64(64, k_row, vv8);
            } else if (k_t == 1) {
                const int k4 = k_row & ~3;
                *reinterpret_cast<uint4 *>(&sK[k_row][72]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint2 *>(&sVt[72 + 2 * r4 + 0][k4]) = make_uint2(0, 0);
                *reinterpret_cast<uint2 *>(&sVt[72 + 2 * r4 + 1][k4]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        // Two 16-key sub-tiles inside the 32-key LDS tile (exact BK=16 online softmax, 2x fewer barriers!)
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            if (k0 + kk >= N) break;
            Float8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                const Bf16_8 kb = load_bf16_8(&sK[kk + r][c * 16 + half]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kb, q_reg[c], s_acc);
            }

            const int k_cnt = min(16, N - (k0 + kk));
            float tmax = -1e30f;
            float sc[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j] = (half + j < k_cnt) ? (s_acc[j] * scale) : -1e30f;
                tmax = fmaxf(tmax, sc[j]);
            }
            tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
            const float nm = fmaxf(m_max, tmax);
            const float alpha = __expf(m_max - nm);
            l_sum *= alpha;
            m_max = nm;
            #pragma unroll
            for (int c = 0; c < 5; ++c)
                #pragma unroll
                for (int j = 0; j < 8; ++j) o_reg[c][j] *= alpha;

            Bf16_8 p_reg;
            float psum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = (half + j < k_cnt) ? __expf(sc[j] - nm) : 0.0f;
                psum += w;
                p_reg[j] = static_cast<short>(f32_to_bf16(w));
            }
            l_sum += psum + __shfl_xor(psum, 16, 32);

            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                const Bf16_8 vb = load_bf16_8(&sVt[c * 16 + r][kk + half]);
                o_reg[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb, p_reg, o_reg[c]);
            }
        }
        __syncthreads();
    }

    if (qi < N) {
        const float inv = 1.0f / l_sum;
        uint16_t *op = O + size_t(qi) * 1152 + h * 72;
        auto pack_o = [&](const Float8 &v) -> uint4 {
            return make_uint4(
                uint32_t(f32_to_bf16(v[0] * inv)) | (uint32_t(f32_to_bf16(v[1] * inv)) << 16),
                uint32_t(f32_to_bf16(v[2] * inv)) | (uint32_t(f32_to_bf16(v[3] * inv)) << 16),
                uint32_t(f32_to_bf16(v[4] * inv)) | (uint32_t(f32_to_bf16(v[5] * inv)) << 16),
                uint32_t(f32_to_bf16(v[6] * inv)) | (uint32_t(f32_to_bf16(v[7] * inv)) << 16));
        };
        #pragma unroll
        for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4 *>(op + c * 16 + half) = pack_o(o_reg[c]);
        if (half == 0) *reinterpret_cast<uint4 *>(op + 64) = pack_o(o_reg[4]);
    }
}

// RMSNorm (eps=1e-5) on x [gh*gw, 1152] F32 + 2x2 channel-first spatial merge into [gh/2 * gw/2, 4608] BF16.
// Matches PyTorch Conv2d(1152, 4608, kernel=2, stride=2) weight layout [4608, 1152, 2, 2]:
//   out[oy * (gw/2) + ox, c*4 + dy*2 + dx] = rmsnorm(x[(2*oy+dy)*gw + (2*ox+dx)])[c]
static __global__ void vit_rmsnorm_merge_bf16(
    const float *__restrict__ x,        // [gh*gw, 1152] F32
    const uint16_t *__restrict__ nw,    // [1152] BF16
    uint16_t *__restrict__ merged,      // [(gh/2)*(gw/2), 4608] BF16
    int gw, float eps) {
    const int p = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads
    __shared__ float smem[8];
    const float *xr = x + size_t(p) * 1152;
    float ss = 0.0f;
    for (int d = tid; d < 1152; d += 256) ss += xr[d] * xr[d];
    for (int off = 16; off; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += smem[i];
        smem[0] = rsqrtf(s / 1152.0f + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    const int gy = p / gw;
    const int gx = p % gw;
    const int oy = gy >> 1, dy = gy & 1;
    const int ox = gx >> 1, dx = gx & 1;
    const int ow = gw >> 1;
    uint16_t *dst = merged + size_t(oy * ow + ox) * 4608;
    const int sub = dy * 2 + dx;
    for (int c = tid; c < 1152; c += 256) {
        dst[c * 4 + sub] = f32_to_bf16(xr[c] * inv * bf16_to_f32(nw[c]));
    }
}

class Hy41VisionEncoder {
public:
    static constexpr int kDim = 1152;
    static constexpr int kFFN = 4304;
    static constexpr int kLayers = 27;
    static constexpr int kOutDim = 3072;
    static constexpr float kEps = 1e-5f;

    explicit Hy41VisionEncoder(const std::string &model_dir) : model_dir_(model_dir) {}
    ~Hy41VisionEncoder() {
        for (int s = 0; s < 2; ++s) {
            if (slot_ready_[s]) (void)hipEventDestroy(slot_ready_[s]);
            if (slot_done_[s]) (void)hipEventDestroy(slot_done_[s]);
        }
        if (compute_st_) (void)hipStreamDestroy(compute_st_);
        if (copy_st_) (void)hipStreamDestroy(copy_st_);
        if (pinned_io_) (void)hipHostFree(pinned_io_);
        if (pinned_slab_) (void)hipHostFree(pinned_slab_);
    }
    Hy41VisionEncoder(const Hy41VisionEncoder &) = delete;
    Hy41VisionEncoder &operator=(const Hy41VisionEncoder &) = delete;

    bool available() const {
        if (checked_) return has_vit_;
        SafetensorsModel sf(model_dir_);
        has_vit_ = sf.has("vit.embeddings.patch_embedding.weight");
        checked_ = true;
        return has_vit_;
    }

    // Encode uint8 RGB image [gh*16, gw*16, 3] into [(gh/2)*(gw/2 + 1), 3072] F32 embeddings.
    // Bounded host-RAM BF16 embedding LRU cache (128 MiB) avoids re-encoding repeated images;
    // cold path uses a compact stage-aliased temporary GPU 0 arena (~83 MiB at 1024x1024, 0 permanent VRAM).
    std::vector<float> encode(const uint8_t *rgb, int gh, int gw) {
        ensure_loaded();
        detail::require(gh > 0 && gw > 0 && (gh & 1) == 0 && (gw & 1) == 0,
                        "ViT grid (gh, gw) must be positive and even");
        const int N = gh * gw;
        const int oh = gh >> 1, ow = gw >> 1;
        const int M = oh * ow;
        const size_t rgb_bytes = size_t(N) * 768;

        // 128-bit full-byte RGB hash for collision-free host-RAM embedding LRU lookup.
        const VisCacheKey ckey = hash_rgb(rgb, rgb_bytes, gh, gw);
        {
            auto it = vis_cache_map_.find(ckey);
            if (it != vis_cache_map_.end()) {
                vis_cache_lru_.splice(vis_cache_lru_.begin(), vis_cache_lru_, it->second);
                return expand_bf16_with_newline(it->second->bf16_proj.data(), oh, ow);
            }
        }

        hip_check(hipSetDevice(0));

        // Reusable pinned host staging buffer (eliminates pageable H2D/D2H driver bounce copies):
        //   - rgb_stage [N*768 B] + aligned pos_stage [N*1152*4 B] (CPU-interpolated exact F32 position embeddings)
        //   - out_stage [M*3072*2 B] (BF16 perc_p2 output, aliased with rgb_stage/pos_stage after Stage 1)
        const size_t rgb_aligned = (rgb_bytes + 63) & ~size_t(63);
        const size_t pos_bytes = size_t(N) * kDim * sizeof(float);
        const size_t out_bf16_bytes = size_t(M) * kOutDim * sizeof(uint16_t);
        const size_t need_io = std::max(rgb_aligned + pos_bytes, out_bf16_bytes);
        if (need_io > pinned_io_cap_) {
            if (pinned_io_) { (void)hipHostFree(pinned_io_); pinned_io_ = nullptr; pinned_io_cap_ = 0; }
            hip_check(hipHostMalloc(reinterpret_cast<void **>(&pinned_io_), need_io));
            pinned_io_cap_ = need_io;
        }
        uint8_t *h_rgb_pinned = pinned_io_;
        float   *h_pos_pinned = reinterpret_cast<float *>(pinned_io_ + rgb_aligned);
        std::memcpy(h_rgb_pinned, rgb, rgb_bytes);

        // Single temporary GPU 0 arena with disjoint Stage 1+2 vs Stage 3 aliasing (~62 MiB smaller peak VRAM!).
        constexpr size_t kAlign = 256;
        auto align_up = [](size_t v) { return (v + kAlign - 1) & ~(kAlign - 1); };
        const size_t norms_bytes   = align_up(norms_slab_.count * sizeof(uint16_t));
        const size_t x_bytes       = align_up(size_t(N) * kDim * sizeof(float));
        // Stage 1+2 (all 27 ViT layers: max layer weight is fc1/fc2 = 4304*1152*2 = 9.46 MiB, vs 40.5 MiB perc_p0!):
        const size_t w_layer_bytes = align_up(size_t(kFFN) * kDim * sizeof(uint16_t));
        const size_t b_layer_bytes = align_up(size_t(kFFN) * sizeof(uint16_t));
        const size_t h_bytes       = align_up(size_t(N) * kDim * sizeof(uint16_t));
        const size_t s1_pat_bytes  = align_up(rgb_bytes) + align_up(size_t(N) * 768 * sizeof(uint16_t));
        const size_t s1_pos_bytes  = align_up(pos_bytes);
        const size_t s2a_bytes     = align_up(size_t(N) * 3 * kDim * sizeof(uint16_t))
                                   + align_up(size_t(N) * kDim * sizeof(uint16_t));
        const size_t s2m_bytes     = align_up(size_t(N) * kFFN * sizeof(uint16_t));
        const size_t stage12_work  = std::max({s1_pat_bytes, s1_pos_bytes, s2a_bytes, s2m_bytes});
        const size_t stage12_bytes = h_bytes + 2 * (w_layer_bytes + b_layer_bytes) + stage12_work;
        // Stage 3 (Perceive adapter: reuses Stage 1+2 region after layer 26 finishes; d_x stays live until merge):
        const size_t perc_w_bytes  = align_up(size_t(4608) * 4608 * sizeof(uint16_t));
        const size_t perc_b_bytes  = align_up(size_t(4608) * sizeof(uint16_t));
        const size_t merged_bytes  = align_up(size_t(M) * 4608 * sizeof(uint16_t));
        const size_t out_gpu_bytes = align_up(out_bf16_bytes);
        const size_t stage3_bytes  = 2 * merged_bytes + out_gpu_bytes + perc_w_bytes + perc_b_bytes;
        const size_t total_bytes   = norms_bytes + x_bytes + std::max(stage12_bytes, stage3_bytes);

        DevBuf<uint8_t> arena(0, total_bytes);
        struct StreamGuard {
            hipStream_t a, b;
            bool done = false;
            ~StreamGuard() {
                if (!done) {
                    (void)hipStreamSynchronize(a);
                    (void)hipStreamSynchronize(b);
                }
            }
        } guard{compute_st_, copy_st_};
        uint8_t  *base    = arena.data();
        uint16_t *d_norms = reinterpret_cast<uint16_t *>(base);
        float    *d_x     = reinterpret_cast<float *>(base + norms_bytes);
        uint8_t  *tail    = base + norms_bytes + x_bytes;

        // Stage 1+2 views inside tail
        size_t off12 = 0;
        auto take12 = [&](size_t bytes) -> uint8_t * {
            uint8_t *p = tail + off12;
            off12 += align_up(bytes);
            return p;
        };
        uint16_t *d_h = reinterpret_cast<uint16_t *>(take12(h_bytes));
        uint16_t *w_slot[2] = {
            reinterpret_cast<uint16_t *>(take12(w_layer_bytes)),
            reinterpret_cast<uint16_t *>(take12(w_layer_bytes)),
        };
        uint16_t *b_slot[2] = {
            reinterpret_cast<uint16_t *>(take12(b_layer_bytes)),
            reinterpret_cast<uint16_t *>(take12(b_layer_bytes)),
        };
        uint8_t  *d_work = take12(stage12_work);
        uint8_t  *d_rgb  = d_work;
        uint16_t *d_pat  = reinterpret_cast<uint16_t *>(d_work + align_up(rgb_bytes));
        float    *d_pos  = reinterpret_cast<float *>(d_work);
        uint16_t *d_qkv  = reinterpret_cast<uint16_t *>(d_work);
        uint16_t *d_o    = reinterpret_cast<uint16_t *>(d_work + align_up(size_t(N) * 3 * kDim * sizeof(uint16_t)));
        uint16_t *d_ff   = reinterpret_cast<uint16_t *>(d_work);

        // Stage 3 views inside tail (strictly after layer 26 FC2 finishes)
        uint16_t *d_merged = reinterpret_cast<uint16_t *>(tail);
        uint16_t *d_mid    = reinterpret_cast<uint16_t *>(tail + merged_bytes);
        uint16_t *d_out    = reinterpret_cast<uint16_t *>(tail + 2 * merged_bytes);
        uint16_t *d_perc_w = reinterpret_cast<uint16_t *>(tail + 2 * merged_bytes + out_gpu_bytes);
        uint16_t *d_perc_b = reinterpret_cast<uint16_t *>(tail + 2 * merged_bytes + out_gpu_bytes + perc_w_bytes);

        bool slot_used[2] = {false, false};
        auto enqueue_copy = [&](int s, HostSpan w, HostSpan b) {
            if (slot_used[s]) hip_check(hipStreamWaitEvent(copy_st_, slot_done_[s], 0));
            if (w.count) hip_check(hipMemcpyAsync(w_slot[s], w.ptr, w.count * 2, hipMemcpyHostToDevice, copy_st_));
            if (b.count) hip_check(hipMemcpyAsync(b_slot[s], b.ptr, b.count * 2, hipMemcpyHostToDevice, copy_st_));
            hip_check(hipEventRecord(slot_ready_[s], copy_st_));
            slot_used[s] = true;
        };
        auto wait_slot = [&](int s) {
            hip_check(hipStreamWaitEvent(compute_st_, slot_ready_[s], 0));
        };
        auto release_slot = [&](int s) {
            hip_check(hipEventRecord(slot_done_[s], compute_st_));
        };
        auto gemm_epi = [&](int epi, const uint16_t *A, const uint16_t *W, const uint16_t *bias,
                            float *yf, uint16_t *yb, int m, int n, int k) {
            dim3 grid((n + 63) / 64, (m + 63) / 64);
            if (epi == 0) vit_gemm_bf16_wmma<0><<<grid, 128, 0, compute_st_>>>(A, W, bias, yf, yb, m, n, k);
            else if (epi == 1) vit_gemm_bf16_wmma<1><<<grid, 128, 0, compute_st_>>>(A, W, bias, yf, yb, m, n, k);
            else if (epi == 2) vit_gemm_bf16_wmma<2><<<grid, 128, 0, compute_st_>>>(A, W, bias, yf, yb, m, n, k);
            else vit_gemm_bf16_wmma<3><<<grid, 128, 0, compute_st_>>>(A, W, bias, yf, yb, m, n, k);
        };

        // Upload all 27 layers' LN weights + perc_norm_w in one 245 KiB transfer + pinned input RGB
        hip_check(hipMemcpyAsync(d_norms, norms_slab_.ptr, norms_slab_.count * 2, hipMemcpyHostToDevice, compute_st_));
        hip_check(hipMemcpyAsync(d_rgb, h_rgb_pinned, rgb_bytes, hipMemcpyHostToDevice, compute_st_));
        vit_rgb_to_patches_bf16<<<N, 256, 0, compute_st_>>>(d_rgb, d_pat, gw);

        // 1. Patch embedding on GPU overlapped with CPU bilinear pos_embed interpolation!
        enqueue_copy(0, patch_w_, patch_b_);
        wait_slot(0);
        gemm_epi(0, d_pat, w_slot[0], b_slot[0], d_x, nullptr, N, kDim, 768);
        release_slot(0);

        // Prefetch layer 0 QKV into slot 0 while CPU computes exact F32 bilinear pos_embed!
        enqueue_copy(0, layers_[0].qkv_w, layers_[0].qkv_b);
        interpolate_pos_cpu(h_pos_pinned, gh, gw);
        // Upload interpolated pos_embed [N, 1152] F32 (2x-8x smaller than 37.75 MiB pos_w!) into d_work after d_pat is consumed
        hip_check(hipMemcpyAsync(d_pos, h_pos_pinned, pos_bytes, hipMemcpyHostToDevice, compute_st_));
        const int total_f4 = (N * kDim) >> 2;
        vit_add_f32<<<(total_f4 + 255) / 256, 256, 0, compute_st_>>>(d_x, d_pos, total_f4);

        // 2. 27 Transformer layers with double-buffered copy_st_ / compute_st_ overlap
        int cur = 0; // slot 0 holds layers_[0].qkv
        for (int il = 0; il < kLayers; ++il) {
            const auto &L = layers_[il];
            const uint16_t *ln1_w = d_norms + size_t(il * 4 + 0) * kDim;
            const uint16_t *ln1_b = d_norms + size_t(il * 4 + 1) * kDim;
            const uint16_t *ln2_w = d_norms + size_t(il * 4 + 2) * kDim;
            const uint16_t *ln2_b = d_norms + size_t(il * 4 + 3) * kDim;

            // LN1 -> fused QKV GEMM (while o_w prefetches into 1 - cur)
            vit_layernorm_bf16<<<N, 256, 0, compute_st_>>>(d_x, ln1_w, ln1_b, d_h, kDim, kEps);
            enqueue_copy(1 - cur, L.o_w, L.o_b);
            wait_slot(cur);
            gemm_epi(3, d_h, w_slot[cur], b_slot[cur], nullptr, d_qkv, N, 3 * kDim, kDim);
            release_slot(cur);
            cur ^= 1;

            // FlashAttn (zero weight reads!) overlaps with o_w finishing + fc1_w prefetching into 1 - cur
            enqueue_copy(1 - cur, L.fc1_w, L.fc1_b);
            vit_flash_attn_bf16_wmma<<<dim3((N + 63) / 64, 16), 128, 0, compute_st_>>>(d_qkv, d_o, N);

            // O proj residual -> LN2
            wait_slot(cur);
            gemm_epi(1, d_o, w_slot[cur], b_slot[cur], d_x, nullptr, N, kDim, kDim);
            release_slot(cur);
            cur ^= 1;

            // Prefetch fc2_w into 1 - cur while LN2 + FC1 run
            enqueue_copy(1 - cur, L.fc2_w, L.fc2_b);
            vit_layernorm_bf16<<<N, 256, 0, compute_st_>>>(d_x, ln2_w, ln2_b, d_h, kDim, kEps);
            wait_slot(cur);
            gemm_epi(2, d_h, w_slot[cur], b_slot[cur], nullptr, d_ff, N, kFFN, kDim);
            release_slot(cur);
            cur ^= 1;

            // Prefetch next layer's QKV into 1 - cur while FC2 runs (last layer transitions cleanly to Stage 3)
            if (il + 1 < kLayers) {
                enqueue_copy(1 - cur, layers_[il + 1].qkv_w, layers_[il + 1].qkv_b);
            }
            wait_slot(cur);
            gemm_epi(1, d_ff, w_slot[cur], b_slot[cur], d_x, nullptr, N, kDim, kFFN);
            release_slot(cur);
            cur ^= 1;
        }

        // 3. rmsnorm_mlp_adapter: Stage 3 reuses tail (after layer 26 FC2 completes on compute_st_!)
        const uint16_t *perc_nw = d_norms + size_t(kLayers * 4) * kDim;
        // Wait for layer 26 FC2 (slot_done_[1 - cur]) before copy_st_ writes perc_p0_w_ into d_perc_w;
        // meanwhile compute_st_ runs vit_rmsnorm_merge_bf16 (writes d_merged, disjoint from d_perc_w!).
        hip_check(hipStreamWaitEvent(copy_st_, slot_done_[1 - cur], 0));
        hip_check(hipMemcpyAsync(d_perc_w, perc_p0_w_.ptr, perc_p0_w_.count * 2, hipMemcpyHostToDevice, copy_st_));
        hip_check(hipMemcpyAsync(d_perc_b, perc_p0_b_.ptr, perc_p0_b_.count * 2, hipMemcpyHostToDevice, copy_st_));
        hip_check(hipEventRecord(slot_ready_[0], copy_st_));

        vit_rmsnorm_merge_bf16<<<N, 256, 0, compute_st_>>>(d_x, perc_nw, d_merged, gw, kEps);
        hip_check(hipStreamWaitEvent(compute_st_, slot_ready_[0], 0));
        gemm_epi(2, d_merged, d_perc_w, d_perc_b, nullptr, d_mid, M, 4608, 4608);
        hip_check(hipEventRecord(slot_done_[0], compute_st_));

        hip_check(hipStreamWaitEvent(copy_st_, slot_done_[0], 0));
        hip_check(hipMemcpyAsync(d_perc_w, perc_p2_w_.ptr, perc_p2_w_.count * 2, hipMemcpyHostToDevice, copy_st_));
        hip_check(hipMemcpyAsync(d_perc_b, perc_p2_b_.ptr, perc_p2_b_.count * 2, hipMemcpyHostToDevice, copy_st_));
        hip_check(hipEventRecord(slot_ready_[1], copy_st_));

        hip_check(hipStreamWaitEvent(compute_st_, slot_ready_[1], 0));
        // BF16 output (EPI=3) matches hy41_inject_vis_hc BF16 rounding and halves D2H transfer!
        gemm_epi(3, d_mid, d_perc_w, d_perc_b, nullptr, d_out, M, kOutDim, 4608);

        uint16_t *h_out_pinned = reinterpret_cast<uint16_t *>(pinned_io_);
        hip_check(hipMemcpyAsync(h_out_pinned, d_out, out_bf16_bytes, hipMemcpyDeviceToHost, compute_st_));
        hip_check(hipStreamSynchronize(compute_st_));
        hip_check(hipStreamSynchronize(copy_st_));
        guard.done = true;

        // Store compact BF16 projection in bounded host-RAM LRU cache (128 MiB cap) and expand with image_newline.
        insert_vis_cache(ckey, h_out_pinned, size_t(M) * kOutDim);
        return expand_bf16_with_newline(h_out_pinned, oh, ow);
    }

private:
    struct VisCacheKey {
        uint64_t h1 = 0, h2 = 0;
        int gh = 0, gw = 0;
        bool operator==(const VisCacheKey &o) const {
            return h1 == o.h1 && h2 == o.h2 && gh == o.gh && gw == o.gw;
        }
    };
    struct VisCacheKeyHash {
        size_t operator()(const VisCacheKey &k) const noexcept {
            return size_t(k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(k.gh) << 32) ^ uint64_t(k.gw));
        }
    };
    struct VisCacheEntry {
        VisCacheKey key;
        std::vector<uint16_t> bf16_proj;
    };
    static constexpr size_t kVisCacheMaxBytes = 128ULL << 20;

    static VisCacheKey hash_rgb(const uint8_t *rgb, size_t nbytes, int gh, int gw) {
        uint64_t h1 = 14695981039346656037ULL ^ (uint64_t(gh) << 32) ^ uint64_t(gw);
        uint64_t h2 = 0x6a09e667f3bcc909ULL ^ uint64_t(nbytes);
        size_t i = 0;
        for (; i + 8 <= nbytes; i += 8) {
            uint64_t w;
            std::memcpy(&w, rgb + i, 8);
            h1 ^= w;
            h1 *= 1099511628211ULL;
            h2 = (h2 ^ (w + 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
        }
        for (; i < nbytes; ++i) {
            h1 ^= rgb[i];
            h1 *= 1099511628211ULL;
            h2 = (h2 ^ rgb[i]) * 0xbf58476d1ce4e5b9ULL;
        }
        h1 ^= h1 >> 33; h2 ^= h2 >> 31;
        return VisCacheKey{h1, h2, gh, gw};
    }

    void interpolate_pos_cpu(float *dst, int gh, int gw) const {
        const float sy = (float(gh) + 0.1f) / 128.0f;
        const float sx = (float(gw) + 0.1f) / 128.0f;
        const uint16_t *pw = pos_w_.ptr;
        auto b2f = [](uint16_t b) -> float {
            uint32_t u = uint32_t(b) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        for (int gy = 0; gy < gh; ++gy) {
            float fy = (float(gy) + 0.5f) / sy - 0.5f;
            fy = std::min(std::max(fy, 0.0f), 127.0f);
            const int y0 = int(std::floor(fy));
            const int y1 = std::min(y0 + 1, 127);
            const float wy = fy - float(y0);
            for (int gx = 0; gx < gw; ++gx) {
                float fx = (float(gx) + 0.5f) / sx - 0.5f;
                fx = std::min(std::max(fx, 0.0f), 127.0f);
                const int x0 = int(std::floor(fx));
                const int x1 = std::min(x0 + 1, 127);
                const float wx = fx - float(x0);
                const float w00 = (1.0f - wy) * (1.0f - wx);
                const float w01 = (1.0f - wy) * wx;
                const float w10 = wy * (1.0f - wx);
                const float w11 = wy * wx;
                const uint16_t *p00 = pw + size_t(y0 * 128 + x0) * kDim;
                const uint16_t *p01 = pw + size_t(y0 * 128 + x1) * kDim;
                const uint16_t *p10 = pw + size_t(y1 * 128 + x0) * kDim;
                const uint16_t *p11 = pw + size_t(y1 * 128 + x1) * kDim;
                float *row = dst + size_t(gy * gw + gx) * kDim;
                for (int d = 0; d < kDim; ++d) {
                    row[d] = w00 * b2f(p00[d]) + w01 * b2f(p01[d])
                           + w10 * b2f(p10[d]) + w11 * b2f(p11[d]);
                }
            }
        }
    }

    std::vector<float> expand_bf16_with_newline(const uint16_t *bf16_proj, int oh, int ow) const {
        std::vector<float> out(size_t(oh) * (ow + 1) * kOutDim);
        for (int r = 0; r < oh; ++r) {
            const uint16_t *src = bf16_proj + size_t(r) * ow * kOutDim;
            float *dst = out.data() + size_t(r) * (ow + 1) * kOutDim;
            const size_t n = size_t(ow) * kOutDim;
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = uint32_t(src[i]) << 16;
                std::memcpy(dst + i, &u, 4);
            }
            std::memcpy(dst + n, image_newline_.data(), size_t(kOutDim) * sizeof(float));
        }
        return out;
    }

    void insert_vis_cache(const VisCacheKey &key, const uint16_t *bf16_proj, size_t count) {
        const size_t bytes = count * sizeof(uint16_t);
        if (bytes > kVisCacheMaxBytes) return;
        auto existing = vis_cache_map_.find(key);
        if (existing != vis_cache_map_.end()) {
            vis_cache_lru_.splice(vis_cache_lru_.begin(), vis_cache_lru_, existing->second);
            return;
        }
        while (!vis_cache_lru_.empty() && vis_cache_bytes_ + bytes > kVisCacheMaxBytes) {
            const auto &back = vis_cache_lru_.back();
            vis_cache_bytes_ -= back.bf16_proj.size() * sizeof(uint16_t);
            vis_cache_map_.erase(back.key);
            vis_cache_lru_.pop_back();
        }
        vis_cache_lru_.push_front(VisCacheEntry{key, std::vector<uint16_t>(bf16_proj, bf16_proj + count)});
        vis_cache_map_[key] = vis_cache_lru_.begin();
        vis_cache_bytes_ += bytes;
    }

    struct HostSpan {
        const uint16_t *ptr = nullptr;
        size_t count = 0;
    };
    struct HostLayer {
        HostSpan qkv_w, qkv_b;
        HostSpan o_w, o_b;
        HostSpan fc1_w, fc1_b, fc2_w, fc2_b;
    };

    void ensure_loaded() {
        if (loaded_) return;
        SafetensorsModel sf(model_dir_);
        detail::require(sf.has("vit.embeddings.patch_embedding.weight"), "HY4.1 checkpoint has no ViT weights");
        const size_t per_layer = size_t(8) * kDim + size_t(4) * kDim * kDim
                               + size_t(2) * kFFN * kDim + size_t(kFFN) + kDim;
        const size_t total_elems = size_t(kDim) * 768 + kDim + size_t(16384) * kDim
                                 + size_t(kLayers) * per_layer
                                 + kDim + size_t(4608) * 4608 + 4608 + size_t(kOutDim) * 4608 + kOutDim;
        if (!pinned_slab_) {
            hip_check(hipHostMalloc(reinterpret_cast<void **>(&pinned_slab_), total_elems * sizeof(uint16_t)));
        }
        if (!compute_st_) {
            hip_check(hipSetDevice(0));
            hip_check(hipStreamCreateWithFlags(&compute_st_, hipStreamNonBlocking));
            hip_check(hipStreamCreateWithFlags(&copy_st_, hipStreamNonBlocking));
            for (int s = 0; s < 2; ++s) {
                hip_check(hipEventCreateWithFlags(&slot_ready_[s], hipEventDisableTiming));
                hip_check(hipEventCreateWithFlags(&slot_done_[s], hipEventDisableTiming));
            }
        }
        size_t cursor = 0;
        auto load_bf16 = [&](const std::string &name, size_t n) -> HostSpan {
            detail::require(cursor + n <= total_elems, "ViT pinned slab overflow");
            uint16_t *dst = pinned_slab_ + cursor;
            cursor += n;
            sf.read_all(name, dst, n * 2);
            return HostSpan{dst, n};
        };
        // Pack all 27 layers' LN weights/biases + perc_norm_w contiguously for 1 single 245 KiB H2D
        const size_t norms_start = cursor;
        for (int il = 0; il < kLayers; ++il) {
            const std::string p = "vit.layers." + std::to_string(il) + ".";
            (void)load_bf16(p + "input_layernorm.weight", kDim);
            (void)load_bf16(p + "input_layernorm.bias", kDim);
            (void)load_bf16(p + "post_attention_layernorm.weight", kDim);
            (void)load_bf16(p + "post_attention_layernorm.bias", kDim);
        }
        (void)load_bf16("vit.perceive.norm.weight", kDim);
        norms_slab_ = HostSpan{pinned_slab_ + norms_start, cursor - norms_start};

        patch_w_ = load_bf16("vit.embeddings.patch_embedding.weight", size_t(kDim) * 768);
        patch_b_ = load_bf16("vit.embeddings.patch_embedding.bias", kDim);
        // Skip row 0 (CLS slot), keep 128*128 rows
        {
            std::vector<uint16_t> full(size_t(16385) * kDim);
            sf.read_all("vit.embeddings.position_embedding.weight", full.data(), full.size() * 2);
            const size_t n = size_t(16384) * kDim;
            detail::require(cursor + n <= total_elems, "ViT pinned slab overflow");
            std::memcpy(pinned_slab_ + cursor, full.data() + kDim, n * 2);
            pos_w_ = HostSpan{pinned_slab_ + cursor, n};
            cursor += n;
        }
        layers_.resize(kLayers);
        for (int il = 0; il < kLayers; ++il) {
            const std::string p = "vit.layers." + std::to_string(il) + ".";
            auto &L = layers_[il];
            // Contiguous QKV weight [3*kDim, kDim] and bias [3*kDim] for single H2D + fused QKV GEMM
            const size_t qkv_w_off = cursor;
            (void)load_bf16(p + "self_attn.q_proj.weight", size_t(kDim) * kDim);
            (void)load_bf16(p + "self_attn.k_proj.weight", size_t(kDim) * kDim);
            (void)load_bf16(p + "self_attn.v_proj.weight", size_t(kDim) * kDim);
            L.qkv_w = HostSpan{pinned_slab_ + qkv_w_off, size_t(3) * kDim * kDim};
            const size_t qkv_b_off = cursor;
            (void)load_bf16(p + "self_attn.q_proj.bias", kDim);
            (void)load_bf16(p + "self_attn.k_proj.bias", kDim);
            (void)load_bf16(p + "self_attn.v_proj.bias", kDim);
            L.qkv_b = HostSpan{pinned_slab_ + qkv_b_off, size_t(3) * kDim};
            L.o_w   = load_bf16(p + "self_attn.o_proj.weight", size_t(kDim) * kDim);
            L.o_b   = load_bf16(p + "self_attn.o_proj.bias", kDim);
            L.fc1_w = load_bf16(p + "mlp.dense_h_to_4h.weight", size_t(kFFN) * kDim);
            L.fc1_b = load_bf16(p + "mlp.dense_h_to_4h.bias", kFFN);
            L.fc2_w = load_bf16(p + "mlp.dense_4h_to_h.weight", size_t(kDim) * kFFN);
            L.fc2_b = load_bf16(p + "mlp.dense_4h_to_h.bias", kDim);
        }
        perc_p0_w_   = load_bf16("vit.perceive.proj.0.weight", size_t(4608) * 4608);
        perc_p0_b_   = load_bf16("vit.perceive.proj.0.bias", 4608);
        perc_p2_w_   = load_bf16("vit.perceive.proj.2.weight", size_t(kOutDim) * 4608);
        perc_p2_b_   = load_bf16("vit.perceive.proj.2.bias", kOutDim);
        std::vector<uint16_t> nl_bf16(kOutDim);
        sf.read_all("vit.perceive.image_newline", nl_bf16.data(), size_t(kOutDim) * 2);
        image_newline_.resize(kOutDim);
        for (int i = 0; i < kOutDim; ++i) {
            uint32_t u = uint32_t(nl_bf16[i]) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            image_newline_[i] = f;
        }
        loaded_ = true;
        checked_ = true;
        has_vit_ = true;
    }

    std::string model_dir_;
    mutable bool checked_ = false;
    mutable bool has_vit_ = false;
    bool loaded_ = false;

    hipStream_t compute_st_ = nullptr;
    hipStream_t copy_st_ = nullptr;
    hipEvent_t slot_ready_[2] = {nullptr, nullptr};
    hipEvent_t slot_done_[2] = {nullptr, nullptr};

    uint16_t *pinned_slab_ = nullptr;
    uint8_t *pinned_io_ = nullptr;
    size_t pinned_io_cap_ = 0;
    HostSpan norms_slab_, patch_w_, patch_b_, pos_w_;
    std::vector<HostLayer> layers_;
    HostSpan perc_p0_w_, perc_p0_b_, perc_p2_w_, perc_p2_b_;
    std::vector<float> image_newline_;
    std::list<VisCacheEntry> vis_cache_lru_;
    std::unordered_map<VisCacheKey, std::list<VisCacheEntry>::iterator, VisCacheKeyHash> vis_cache_map_;
    size_t vis_cache_bytes_ = 0;
};

} // namespace engine::hy41
