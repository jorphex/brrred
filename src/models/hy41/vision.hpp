#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>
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

// Add bilinearly interpolated position_embedding[1:] (128x128x1152 BF16) to x [N, 1152] F32.
// Matches PyTorch F.interpolate(..., scale_factor=((gh+0.1)/128, (gw+0.1)/128), mode='bilinear', align_corners=False).
static __global__ void vit_add_pos_embed(
    float *__restrict__ x,               // [N, 1152] F32 in-place
    const uint16_t *__restrict__ pos_w,  // [128*128, 1152] BF16 (row 0 already skipped)
    int gh, int gw) {
    const int p = blockIdx.x;
    const int gy = p / gw;
    const int gx = p % gw;
    const float sy = (float(gh) + 0.1f) / 128.0f;
    const float sx = (float(gw) + 0.1f) / 128.0f;
    float fy = (float(gy) + 0.5f) / sy - 0.5f;
    float fx = (float(gx) + 0.5f) / sx - 0.5f;
    fy = fminf(fmaxf(fy, 0.0f), 127.0f);
    fx = fminf(fmaxf(fx, 0.0f), 127.0f);
    const int y0 = int(floorf(fy)), x0 = int(floorf(fx));
    const int y1 = min(y0 + 1, 127), x1 = min(x0 + 1, 127);
    const float wy = fy - float(y0), wx = fx - float(x0);
    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;
    const uint16_t *p00 = pos_w + size_t(y0 * 128 + x0) * 1152;
    const uint16_t *p01 = pos_w + size_t(y0 * 128 + x1) * 1152;
    const uint16_t *p10 = pos_w + size_t(y1 * 128 + x0) * 1152;
    const uint16_t *p11 = pos_w + size_t(y1 * 128 + x1) * 1152;
    float *row = x + size_t(p) * 1152;
    for (int d = threadIdx.x; d < 1152; d += blockDim.x) {
        const float pe = w00 * bf16_to_f32(p00[d]) + w01 * bf16_to_f32(p01[d])
                       + w10 * bf16_to_f32(p10[d]) + w11 * bf16_to_f32(p11[d]);
        row[d] += pe;
    }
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
    if ((tid & 31) == 0) smem[tid >> 5] = var;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += smem[i];
        smem[0] = rsqrtf(s / float(D) + eps);
    }
    __syncthreads();
    const float inv = smem[0];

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
// Grid: (ceil(N/64), ceil(M/32)), Block: 128 (4 waves = 2x2 tiles of 16x16, 2x2 output per wave -> 32x64 tile).
template <int EPI>
static __global__ void vit_gemm_bf16_wmma(
    const uint16_t *__restrict__ A,    // [M, K] BF16
    const uint16_t *__restrict__ W,    // [N, K] BF16
    const uint16_t *__restrict__ bias, // [N] BF16 (optional)
    float *__restrict__ out_f32,       // [M, N] F32 (EPI 0, 1)
    uint16_t *__restrict__ out_bf16,   // [M, N] BF16 (EPI 2, 3)
    int M, int N, int K) {
    const int n0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 16; // 0 or 16
    const int wn = (wave & 1) * 32;  // 0 or 32

    __shared__ uint16_t sA[32][40]; // 32 rows x 32 K (+8 pad, bank-free)
    __shared__ uint16_t sB[64][40]; // 64 cols x 32 K (+8 pad, bank-free)

    Float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    Float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Load sA [32, 32] (1024 bf16 = 128 threads x 8 bf16)
        {
            const int r = tid >> 2;        // 0..31
            const int kc = (tid & 3) * 8;  // 0, 8, 16, 24
            const int gm = m0 + r;
            if (gm < M && k0 + kc + 7 < K) {
                *reinterpret_cast<uint4 *>(&sA[r][kc]) = *reinterpret_cast<const uint4 *>(A + size_t(gm) * K + k0 + kc);
            } else {
                for (int j = 0; j < 8; ++j)
                    sA[r][kc + j] = (gm < M && k0 + kc + j < K) ? A[size_t(gm) * K + k0 + kc + j] : 0;
            }
        }
        // Load sB [64, 32] (2048 bf16 = 128 threads x 16 bf16, 2 passes)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 32 + (tid >> 2);
            const int kc = (tid & 3) * 8;
            const int gn = n0 + r;
            if (gn < N && k0 + kc + 7 < K) {
                *reinterpret_cast<uint4 *>(&sB[r][kc]) = *reinterpret_cast<const uint4 *>(W + size_t(gn) * K + k0 + kc);
            } else {
                for (int j = 0; j < 8; ++j)
                    sB[r][kc + j] = (gn < N && k0 + kc + j < K) ? W[size_t(gn) * K + k0 + kc + j] : 0;
            }
        }
        __syncthreads();

        const int half_id = lane >> 4; // 0 or 1
        const int idx = lane & 15;
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const int k_off = kk + half_id * 8;
            Bf16_8 va, vb0, vb1;
            const uint16_t *pa = &sA[wm + idx][k_off];
            const uint16_t *pb0 = &sB[wn + idx][k_off];
            const uint16_t *pb1 = &sB[wn + 16 + idx][k_off];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                va[j]  = static_cast<short>(pa[j]);
                vb0[j] = static_cast<short>(pb0[j]);
                vb1[j] = static_cast<short>(pb1[j]);
            }
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb0, va, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb1, va, c1);
        }
        __syncthreads();
    }

    const int gm = m0 + wm + (lane & 15);
    const int n_base = (lane >> 4) * 8;
    if (gm < M) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gn0 = n0 + wn + n_base + j;
            const int gn1 = gn0 + 16;
            if (gn0 < N) {
                const float v = c0[j] + (bias ? bf16_to_f32(bias[gn0]) : 0.0f);
                if constexpr (EPI == 0) out_f32[size_t(gm) * N + gn0] = v;
                else if constexpr (EPI == 1) out_f32[size_t(gm) * N + gn0] += v;
                else if constexpr (EPI == 2) out_bf16[size_t(gm) * N + gn0] = f32_to_bf16(vit_gelu_erf(v));
                else out_bf16[size_t(gm) * N + gn0] = f32_to_bf16(v);
            }
            if (gn1 < N) {
                const float v = c1[j] + (bias ? bf16_to_f32(bias[gn1]) : 0.0f);
                if constexpr (EPI == 0) out_f32[size_t(gm) * N + gn1] = v;
                else if constexpr (EPI == 1) out_f32[size_t(gm) * N + gn1] += v;
                else if constexpr (EPI == 2) out_bf16[size_t(gm) * N + gn1] = f32_to_bf16(vit_gelu_erf(v));
                else out_bf16[size_t(gm) * N + gn1] = f32_to_bf16(v);
            }
        }
    }
}

// Bidirectional BF16 WMMA FlashAttention for ViT: Q, K, V [N, 16, 72] BF16 -> Out [N, 16, 72] BF16
// Grid: (ceil(N/64), 16), Block: 128 (4 waves x 16 queries = 64 queries/block, D=72 padded to 80).
// Q and O stay in wave registers; sK[16][80] + sVt[80][24] = 6.4 KB LDS -> max CU occupancy.
static __global__ void vit_flash_attn_bf16_wmma(
    const uint16_t *__restrict__ Q, // [N, 1152] BF16
    const uint16_t *__restrict__ K, // [N, 1152] BF16
    const uint16_t *__restrict__ V, // [N, 1152] BF16
    uint16_t *__restrict__ O,       // [N, 1152] BF16
    int N) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int h = blockIdx.y;   // 0..15
    const int qi = blockIdx.x * 64 + wave * 16 + r;
    const float scale = 0.11785113019775793f; // 1 / sqrt(72)

    __shared__ uint16_t sK[16][80];  // 2.56 KB
    __shared__ uint16_t sVt[80][24]; // 3.84 KB (+8 pad, bank-free)

    Bf16_8 q_reg[5] = {};
    if (qi < N) {
        const uint16_t *qp = Q + size_t(qi) * 1152 + h * 72;
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            const int col = c * 16 + half;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                q_reg[c][j] = (col + j < 72) ? static_cast<short>(qp[col + j]) : short(0);
        }
    }

    Float8 o_reg[5] = {};
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const int k_row = tid >> 3; // 0..15
    const int k_t = tid & 7;    // 0..7
    for (int k0 = 0; k0 < N; k0 += 16) {
        const int ki = k0 + k_row;
        const bool k_ok = ki < N;
        const uint16_t *kp = k_ok ? (K + size_t(ki) * 1152 + h * 72) : nullptr;
        const uint16_t *vp = k_ok ? (V + size_t(ki) * 1152 + h * 72) : nullptr;
        #pragma unroll
        for (int step = 0; step < 10; ++step) {
            const int col = step * 8 + k_t; // 0..79
            const bool c_ok = k_ok && (col < 72);
            sK[k_row][col] = c_ok ? kp[col] : 0;
            sVt[col][k_row] = c_ok ? vp[col] : 0;
        }
        __syncthreads();

        Float8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            Bf16_8 kb;
            const uint16_t *pk = &sK[r][c * 16 + half];
            #pragma unroll
            for (int j = 0; j < 8; ++j) kb[j] = static_cast<short>(pk[j]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kb, q_reg[c], s_acc);
        }

        const int k_cnt = min(16, N - k0);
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
            Bf16_8 vb;
            const uint16_t *pv = &sVt[c * 16 + r][half];
            #pragma unroll
            for (int j = 0; j < 8; ++j) vb[j] = static_cast<short>(pv[j]);
            o_reg[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb, p_reg, o_reg[c]);
        }
        __syncthreads();
    }

    if (qi < N) {
        const float inv = 1.0f / l_sum;
        uint16_t *op = O + size_t(qi) * 1152 + h * 72;
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            const int col = c * 16 + half;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (col + j < 72) op[col + j] = f32_to_bf16(o_reg[c][j] * inv);
            }
        }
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
    // Allocates temporary GPU 0 buffers and frees them before returning (0 permanent VRAM cost).
    std::vector<float> encode(const uint8_t *rgb, int gh, int gw) {
        ensure_loaded();
        detail::require(gh > 0 && gw > 0 && (gh & 1) == 0 && (gw & 1) == 0,
                        "ViT grid (gh, gw) must be positive and even");
        const int N = gh * gw;
        const int oh = gh >> 1, ow = gw >> 1;
        const int M = oh * ow;

        hip_check(hipSetDevice(0));
        hipStream_t st = nullptr;
        hip_check(hipStreamCreate(&st));

        try {
            // Temporary GPU 0 buffers (freed on exit)
            DevBuf<float>    d_x(0, size_t(N) * kDim);
            DevBuf<uint16_t> d_w_big(0, size_t(4608) * 4608); // largest single weight (42.5 MiB)
            DevBuf<uint16_t> d_w_sq(0, size_t(kDim) * kDim);
            DevBuf<uint16_t> d_b1(0, 4608);
            DevBuf<uint16_t> d_b2(0, kDim);

            auto up = [&](void *dst, HostSpan src) {
                hip_check(hipMemcpyAsync(dst, src.ptr, src.count * 2, hipMemcpyHostToDevice, st));
            };
            auto gemm_epi = [&](int epi, const uint16_t *A, const uint16_t *W, const uint16_t *bias,
                                float *yf, uint16_t *yb, int m, int n, int k) {
                dim3 grid((n + 63) / 64, (m + 31) / 32);
                if (epi == 0) vit_gemm_bf16_wmma<0><<<grid, 128, 0, st>>>(A, W, bias, yf, yb, m, n, k);
                else if (epi == 1) vit_gemm_bf16_wmma<1><<<grid, 128, 0, st>>>(A, W, bias, yf, yb, m, n, k);
                else if (epi == 2) vit_gemm_bf16_wmma<2><<<grid, 128, 0, st>>>(A, W, bias, yf, yb, m, n, k);
                else vit_gemm_bf16_wmma<3><<<grid, 128, 0, st>>>(A, W, bias, yf, yb, m, n, k);
            };

            // 1. Patch embedding + bilinear position embedding
            {
                DevBuf<uint8_t>  d_rgb(0, size_t(N) * 16 * 16 * 3);
                DevBuf<uint16_t> d_pat(0, size_t(N) * 768);
                hip_check(hipMemcpyAsync(d_rgb.data(), rgb, size_t(N) * 768, hipMemcpyHostToDevice, st));
                vit_rgb_to_patches_bf16<<<N, 256, 0, st>>>(d_rgb.data(), d_pat.data(), gw);
                up(d_w_sq.data(), patch_w_);
                up(d_b2.data(), patch_b_);
                gemm_epi(0, d_pat.data(), d_w_sq.data(), d_b2.data(), d_x.data(), nullptr, N, kDim, 768);
                up(d_w_big.data(), pos_w_); // 128*128*1152 = 18.87M bf16 <= 21.23M bf16 in d_w_big!
                vit_add_pos_embed<<<N, 256, 0, st>>>(d_x.data(), d_w_big.data(), gh, gw);
                hip_check(hipStreamSynchronize(st));
            }

            // 2. 27 Transformer layers (stream weights from host RAM; freed before projector)
            {
                DevBuf<uint16_t> d_h(0, size_t(N) * kDim);
                DevBuf<uint16_t> d_q(0, size_t(N) * kDim);
                DevBuf<uint16_t> d_k(0, size_t(N) * kDim);
                DevBuf<uint16_t> d_v(0, size_t(N) * kDim);
                DevBuf<uint16_t> d_o(0, size_t(N) * kDim);
                DevBuf<uint16_t> d_ff(0, size_t(N) * kFFN);
                for (int il = 0; il < kLayers; ++il) {
                    const auto &L = layers_[il];
                    up(d_b1.data(), L.ln1_w);
                    up(d_b2.data(), L.ln1_b);
                    vit_layernorm_bf16<<<N, 256, 0, st>>>(d_x.data(), d_b1.data(), d_b2.data(), d_h.data(), kDim, kEps);

                    up(d_w_sq.data(), L.q_w); up(d_b2.data(), L.q_b);
                    gemm_epi(3, d_h.data(), d_w_sq.data(), d_b2.data(), nullptr, d_q.data(), N, kDim, kDim);

                    up(d_w_sq.data(), L.k_w); up(d_b2.data(), L.k_b);
                    gemm_epi(3, d_h.data(), d_w_sq.data(), d_b2.data(), nullptr, d_k.data(), N, kDim, kDim);

                    up(d_w_sq.data(), L.v_w); up(d_b2.data(), L.v_b);
                    gemm_epi(3, d_h.data(), d_w_sq.data(), d_b2.data(), nullptr, d_v.data(), N, kDim, kDim);

                    vit_flash_attn_bf16_wmma<<<dim3((N + 63) / 64, 16), 128, 0, st>>>(d_q.data(), d_k.data(), d_v.data(), d_o.data(), N);

                    up(d_w_sq.data(), L.o_w); up(d_b2.data(), L.o_b);
                    gemm_epi(1, d_o.data(), d_w_sq.data(), d_b2.data(), d_x.data(), nullptr, N, kDim, kDim);

                    up(d_b1.data(), L.ln2_w);
                    up(d_b2.data(), L.ln2_b);
                    vit_layernorm_bf16<<<N, 256, 0, st>>>(d_x.data(), d_b1.data(), d_b2.data(), d_h.data(), kDim, kEps);

                    up(d_w_big.data(), L.fc1_w); up(d_b1.data(), L.fc1_b);
                    gemm_epi(2, d_h.data(), d_w_big.data(), d_b1.data(), nullptr, d_ff.data(), N, kFFN, kDim);

                    up(d_w_big.data(), L.fc2_w); up(d_b2.data(), L.fc2_b);
                    gemm_epi(1, d_ff.data(), d_w_big.data(), d_b2.data(), d_x.data(), nullptr, N, kDim, kFFN);
                }
                hip_check(hipStreamSynchronize(st));
            }

            // 3. rmsnorm_mlp_adapter: RMSNorm + 2x2 merge -> proj.0 (GELU_erf) -> proj.2 -> append image_newline
            DevBuf<uint16_t> d_merged(0, size_t(M) * 4608);
            DevBuf<uint16_t> d_mid(0, size_t(M) * 4608);
            DevBuf<float>    d_out(0, size_t(M) * kOutDim);

            up(d_b2.data(), perc_norm_w_);
            vit_rmsnorm_merge_bf16<<<N, 256, 0, st>>>(d_x.data(), d_b2.data(), d_merged.data(), gw, kEps);

            up(d_w_big.data(), perc_p0_w_); up(d_b1.data(), perc_p0_b_);
            gemm_epi(2, d_merged.data(), d_w_big.data(), d_b1.data(), nullptr, d_mid.data(), M, 4608, 4608);

            up(d_w_big.data(), perc_p2_w_); up(d_b1.data(), perc_p2_b_);
            gemm_epi(0, d_mid.data(), d_w_big.data(), d_b1.data(), d_out.data(), nullptr, M, kOutDim, 4608);

            std::vector<float> h_proj(size_t(M) * kOutDim);
            hip_check(hipMemcpyAsync(h_proj.data(), d_out.data(), h_proj.size() * 4, hipMemcpyDeviceToHost, st));
            hip_check(hipStreamSynchronize(st));
            hip_check(hipStreamDestroy(st));

            // Append image_newline at end of every merged row -> [oh * (ow + 1), 3072]
            std::vector<float> out(size_t(oh) * (ow + 1) * kOutDim);
            for (int r = 0; r < oh; ++r) {
                std::memcpy(out.data() + size_t(r) * (ow + 1) * kOutDim,
                            h_proj.data() + size_t(r) * ow * kOutDim,
                            size_t(ow) * kOutDim * sizeof(float));
                std::memcpy(out.data() + (size_t(r) * (ow + 1) + ow) * kOutDim,
                            image_newline_.data(),
                            size_t(kOutDim) * sizeof(float));
            }
            return out;
        } catch (...) {
            (void)hipStreamDestroy(st);
            throw;
        }
    }

private:
    struct HostSpan {
        const uint16_t *ptr = nullptr;
        size_t count = 0;
    };
    struct HostLayer {
        HostSpan ln1_w, ln1_b, ln2_w, ln2_b;
        HostSpan q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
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
        size_t cursor = 0;
        auto load_bf16 = [&](const std::string &name, size_t n) -> HostSpan {
            detail::require(cursor + n <= total_elems, "ViT pinned slab overflow");
            uint16_t *dst = pinned_slab_ + cursor;
            cursor += n;
            sf.read_all(name, dst, n * 2);
            return HostSpan{dst, n};
        };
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
            L.ln1_w = load_bf16(p + "input_layernorm.weight", kDim);
            L.ln1_b = load_bf16(p + "input_layernorm.bias", kDim);
            L.ln2_w = load_bf16(p + "post_attention_layernorm.weight", kDim);
            L.ln2_b = load_bf16(p + "post_attention_layernorm.bias", kDim);
            L.q_w   = load_bf16(p + "self_attn.q_proj.weight", size_t(kDim) * kDim);
            L.q_b   = load_bf16(p + "self_attn.q_proj.bias", kDim);
            L.k_w   = load_bf16(p + "self_attn.k_proj.weight", size_t(kDim) * kDim);
            L.k_b   = load_bf16(p + "self_attn.k_proj.bias", kDim);
            L.v_w   = load_bf16(p + "self_attn.v_proj.weight", size_t(kDim) * kDim);
            L.v_b   = load_bf16(p + "self_attn.v_proj.bias", kDim);
            L.o_w   = load_bf16(p + "self_attn.o_proj.weight", size_t(kDim) * kDim);
            L.o_b   = load_bf16(p + "self_attn.o_proj.bias", kDim);
            L.fc1_w = load_bf16(p + "mlp.dense_h_to_4h.weight", size_t(kFFN) * kDim);
            L.fc1_b = load_bf16(p + "mlp.dense_h_to_4h.bias", kFFN);
            L.fc2_w = load_bf16(p + "mlp.dense_4h_to_h.weight", size_t(kDim) * kFFN);
            L.fc2_b = load_bf16(p + "mlp.dense_4h_to_h.bias", kDim);
        }
        perc_norm_w_ = load_bf16("vit.perceive.norm.weight", kDim);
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

    uint16_t *pinned_slab_ = nullptr;
    HostSpan patch_w_, patch_b_, pos_w_;
    std::vector<HostLayer> layers_;
    HostSpan perc_norm_w_, perc_p0_w_, perc_p0_b_, perc_p2_w_, perc_p2_b_;
    std::vector<float> image_newline_;
};

} // namespace engine::hy41
