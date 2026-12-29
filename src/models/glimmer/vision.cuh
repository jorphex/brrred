#pragma once

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "models/glimmer/tp_device.cuh"

namespace engine::glimmer {

using hip::Buffer;
using hip::check;

// Exact GGUF block layouts used in mmproj-Muse-Glimmer-1.5-30B-INT4.gguf:
// type 3 = Q4_1 (20 bytes / 32 elems), type 8 = Q8_0 (34 bytes / 32 elems), type 30 = BF16 (2 bytes / elem).
struct __attribute__((packed)) VisionQ4_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qs[16];
};
static_assert(sizeof(VisionQ4_1) == 20);

struct __attribute__((packed)) VisionQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(VisionQ8_0) == 34);

static __device__ __forceinline__ float vis_f16_to_f32(uint16_t h) {
    _Float16 f;
    __builtin_memcpy(&f, &h, 2);
    return float(f);
}

static __device__ __forceinline__ float vis_bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static __device__ __forceinline__ float vis_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

// Convert RGB uint8 [H_p*14, W_p*14, 3] + patch_embd [1536, 588] + bilinear pos_embd [32, 32, 1536] -> [N_p, 1536].
static __global__ void vis_patch_and_pos_embed(
    const uint8_t *__restrict__ rgb,
    const float *__restrict__ patch_w, // [1536, 3, 14, 14] = [1536, 588] (W0 + W1 pre-summed)
    const float *__restrict__ pos_tbl, // [1024, 1536] (32x32 grid, row-major)
    float *__restrict__ out,           // [N_p, 1536]
    int H_p, int W_p) {
    const int p = blockIdx.x;          // patch index [0 .. H_p*W_p)
    const int c_out = blockIdx.y * 64 + threadIdx.x;
    if (c_out >= 1536) return;
    const int ph = p / W_p;
    const int pw = p % W_p;
    const int W_px = W_p * 14;
    const float *w = patch_w + size_t(c_out) * 588;
    float acc = 0.0f;
    for (int ch = 0; ch < 3; ++ch) {
        const float *wc = w + ch * 196;
        for (int dy = 0; dy < 14; ++dy) {
            const int py = ph * 14 + dy;
            const uint8_t *row = rgb + (size_t(py) * W_px + pw * 14) * 3 + ch;
            const float *wr = wc + dy * 14;
#pragma unroll
            for (int dx = 0; dx < 14; ++dx) {
                const float pix = float(row[dx * 3]) * (2.0f / 255.0f) - 1.0f;
                acc = fmaf(pix, wr[dx], acc);
            }
        }
    }
    // Bilinear interpolation on 32x32 pos_tbl (align_corners=False, padding=zeros, row=y, col=x for 1.5).
    const float gx = (float(pw) + 0.5f) * (32.0f / float(W_p)) - 0.5f;
    const float gy = (float(ph) + 0.5f) * (32.0f / float(H_p)) - 0.5f;
    const int x0 = int(floorf(gx)), y0 = int(floorf(gy));
    const float fx = gx - float(x0), fy = gy - float(y0);
    auto sample = [&](int ix, int iy) -> float {
        if (ix < 0 || ix >= 32 || iy < 0 || iy >= 32) return 0.0f;
        return pos_tbl[size_t(iy * 32 + ix) * 1536 + c_out];
    };
    const float pe =
        (1.0f - fx) * (1.0f - fy) * sample(x0, y0) +
        (1.0f - fx) * fy          * sample(x0, y0 + 1) +
        fx          * (1.0f - fy) * sample(x0 + 1, y0) +
        fx          * fy          * sample(x0 + 1, y0 + 1);
    out[size_t(p) * 1536 + c_out] = acc + pe;
}

static __global__ void vis_layernorm(
    const float *__restrict__ x,
    const float *__restrict__ w,
    const float *__restrict__ b,
    float *__restrict__ y,
    int dim, float eps) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float *xr = x + size_t(row) * dim;
    float *yr = y + size_t(row) * dim;
    __shared__ float smem[8];
    float sum = 0.0f;
    for (int i = tid; i < dim; i += 256) sum += xr[i];
    for (int d = 16; d; d >>= 1) sum += __shfl_xor(sum, d, 32);
    if (tid % 32 == 0) smem[tid / 32] = sum;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int d = 4; d; d >>= 1) v += __shfl_xor(v, d, 8);
        smem[0] = v / float(dim);
    }
    __syncthreads();
    const float mean = smem[0];
    float var = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float d = xr[i] - mean;
        var += d * d;
    }
    for (int d = 16; d; d >>= 1) var += __shfl_xor(var, d, 32);
    if (tid % 32 == 0) smem[tid / 32] = var;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int d = 4; d; d >>= 1) v += __shfl_xor(v, d, 8);
        smem[0] = rsqrtf(v / float(dim) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < dim; i += 256)
        yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

static __global__ void vis_gather_rows(const float *__restrict__ src, const int *__restrict__ idx,
                                       float *__restrict__ dst, int dim) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float *s = src + size_t(idx[row]) * dim;
    float *d = dst + size_t(row) * dim;
    for (int i = tid; i < dim; i += 256) d[i] = s[i];
}

using VisFloat8 = float __attribute__((ext_vector_type(8)));
using VisHalf8  = _Float16 __attribute__((ext_vector_type(8)));

static __global__ void vis_dequant_q4_1_f16(
    const VisionQ4_1 *__restrict__ W, _Float16 *__restrict__ dst, size_t n_blk) {
    const size_t blk = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (blk >= n_blk) return;
    const int lane = threadIdx.x & 31;
    const VisionQ4_1 &b = W[blk];
    const float d = vis_f16_to_f32(b.d);
    const float m = vis_f16_to_f32(b.m);
    const uint8_t q = (lane < 16) ? (b.qs[lane] & 0x0Fu) : (b.qs[lane - 16] >> 4);
    dst[blk * 32 + lane] = _Float16(fmaf(d, float(q), m));
}

static __global__ void vis_dequant_q8_0_f16(
    const VisionQ8_0 *__restrict__ W, _Float16 *__restrict__ dst, size_t n_blk) {
    const size_t blk = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (blk >= n_blk) return;
    const int lane = threadIdx.x & 31;
    const VisionQ8_0 &b = W[blk];
    const float d = vis_f16_to_f32(b.d);
    dst[blk * 32 + lane] = _Float16(d * float(b.qs[lane]));
}

static __global__ void vis_dequant_bf16_f16(
    const uint16_t *__restrict__ W, _Float16 *__restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) dst[i] = _Float16(vis_bf16_to_f32(W[i]));
}

// Tiled RDNA4 FP16 WMMA GEMM: Y[M, N] = X[M, K] * W_f16[N, K]^T + bias[N] (64 N x 64 M / block, K_tile=32).
// Grid: (ceil(N/64), ceil(M/64)), block: 128 threads.
static __global__ void vis_gemm_wmma_f16(
    const float *__restrict__ X,
    const _Float16 *__restrict__ W,
    const float *__restrict__ bias,
    float *__restrict__ Y,
    int M, int N, int K, bool add_res, bool apply_gelu) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int bn = blockIdx.x * 64;
    const int bm = blockIdx.y * 64;
    if (bn >= N || bm >= M) return;

    __shared__ _Float16 sW[64][32]; // 4 KB
    __shared__ _Float16 sX[64][32]; // 4 KB
    VisFloat8 acc0{}, acc1{}, acc2{}, acc3{};
    const int col = (tid & 3) * 8;
    const int row0 = tid >> 2; // 0..31

    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int wr = row0 + pass * 32;
            const int gn = bn + wr;
            VisHalf8 wh{};
            if (gn < N) __builtin_memcpy(&wh, W + size_t(gn) * K + k0 + col, 16);
            __builtin_memcpy(&sW[wr][col], &wh, 16);
        }
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int xr = row0 + pass * 32;
            const int gm = bm + xr;
            VisHalf8 xh{};
            if (gm < M) {
                VisFloat8 xf;
                __builtin_memcpy(&xf, X + size_t(gm) * K + k0 + col, sizeof(VisFloat8));
                xh = __builtin_convertvector(xf, VisHalf8);
            }
            __builtin_memcpy(&sX[xr][col], &xh, 16);
        }
        __syncthreads();

        const int wr = wave * 16 + r;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kc = sub * 16 + half;
            VisHalf8 wh, xh0, xh1, xh2, xh3;
            __builtin_memcpy(&wh, &sW[wr][kc], 16);
            __builtin_memcpy(&xh0, &sX[r][kc], 16);
            __builtin_memcpy(&xh1, &sX[16 + r][kc], 16);
            __builtin_memcpy(&xh2, &sX[32 + r][kc], 16);
            __builtin_memcpy(&xh3, &sX[48 + r][kc], 16);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, xh0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, xh1, acc1);
            acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, xh2, acc2);
            acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, xh3, acc3);
        }
        __syncthreads();
    }

    const int n0 = bn + wave * 16 + half;
    VisFloat8 accs[4] = {acc0, acc1, acc2, acc3};
    float bvals[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) bvals[i] = (bias && n0 + i < N) ? bias[n0 + i] : 0.0f;

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int gm = bm + mt * 16 + r;
        if (gm < M) {
            float *yr = Y + size_t(gm) * N + n0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (n0 + i < N) {
                    float v = accs[mt][i] + bvals[i];
                    if (apply_gelu) v = vis_gelu(v);
                    if (add_res) yr[i] += v;
                    else yr[i] = v;
                }
            }
        }
    }
}

// 2D Axial RoPE (GGML NORM / interleaved pairs) on Q and K ([N_p, 16, 96]):
// dims [0..47] use pos_w (24 pairs (2j, 2j+1)), dims [48..95] use pos_h (24 pairs (48+2k, 48+2k+1)).
static __global__ void vis_rope_2d(
    float *__restrict__ Q,
    float *__restrict__ K,
    const float *__restrict__ cos_t, // [N_p, 48]
    const float *__restrict__ sin_t, // [N_p, 48]
    int N_p) {
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    const int j = threadIdx.x; // 0..47 (0..23 -> w half, 24..47 -> h half)
    if (p >= N_p || j >= 48) return;
    const float c = cos_t[size_t(p) * 48 + j];
    const float s = sin_t[size_t(p) * 48 + j];
    const size_t base = size_t(p) * 1536 + h * 96 + size_t(j) * 2;
    {
        const float q0 = Q[base], q1 = Q[base + 1];
        Q[base]     = q0 * c - q1 * s;
        Q[base + 1] = q0 * s + q1 * c;
    }
    {
        const float k0 = K[base], k1 = K[base + 1];
        K[base]     = k0 * c - k1 * s;
        K[base + 1] = k0 * s + k1 * c;
    }
}

// Tiled RDNA4 FP16 WMMA bidirectional segmented flash attention (head_dim=96 = 6x16, 16 heads).
// 64 queries/block (4 waves x 16 queries) sharing 16-key K/V tiles in LDS (18.5 KB).
// Grid: (ceil(N_p/64), 16), block: 128 threads.
static __global__ void vis_attention_seg_wmma(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    float *__restrict__ O,
    const int *__restrict__ seg_of_q,
    const int *__restrict__ cu_segs,
    int N_p) {
    const int q0 = blockIdx.x * 64;
    const int h = blockIdx.y;
    if (q0 >= N_p) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;

    __shared__ _Float16 sQ[4][16][96];  // 12 KB
    __shared__ _Float16 sK[16][104];    // 3.25 KB
    __shared__ _Float16 sV[16][104];    // 3.25 KB
    __shared__ int blk_start_s;
    __shared__ int blk_end_s;

    if (tid == 0) { blk_start_s = N_p; blk_end_s = 0; }
    __syncthreads();

    const int q_idx = q0 + wave * 16 + r;
    const bool q_ok = (q_idx < N_p);
    int my_start = 0, my_end = 0;
    if (q_ok) {
        const int seg = seg_of_q[q_idx];
        my_start = cu_segs[seg];
        my_end = cu_segs[seg + 1];
        if (half == 0) {
            atomicMin(&blk_start_s, my_start);
            atomicMax(&blk_end_s, my_end);
        }
    }

    // Load sQ[4][16][96]: 128 threads x 6 passes x 8 floats = 6144 floats!
    {
        const int w = tid >> 5;
        const int qr = (tid & 31) >> 1; // 0..15
        const int c0 = (tid & 1) * 48;  // 0 or 48
        const int gq = q0 + w * 16 + qr;
#pragma unroll
        for (int p = 0; p < 6; ++p) {
            VisHalf8 qh{};
            if (gq < N_p) {
                VisFloat8 qf;
                __builtin_memcpy(&qf, Q + size_t(gq) * 1536 + h * 96 + c0 + p * 8, sizeof(VisFloat8));
                qh = __builtin_convertvector(qf, VisHalf8);
            }
            __builtin_memcpy(&sQ[w][qr][c0 + p * 8], &qh, 16);
        }
    }
    __syncthreads();

    const int blk_start = blk_start_s;
    const int blk_end = blk_end_s;
    const float scale = 0.10206207261596575f; // 1 / sqrt(96)
    float m_max = -1e30f;
    float l_sum = 0.0f;
    VisFloat8 acc[6] = {};

    for (int k0 = blk_start; k0 < blk_end; k0 += 16) {
        // Cooperatively load sK[16][96] and sV[16][96]: 128 threads x 12 floats (1.5x Float8 -> 12 threads/row? 128/16=8 threads/row x 12 floats!)
        {
            const int kr = tid >> 3;         // 0..15
            const int kt = tid & 7;          // 0..7 -> 12 floats each (96 / 8 = 12)
            const int gk = k0 + kr;
            const int kc = kt * 12;
            if (gk < blk_end) {
                const float *kp = K + size_t(gk) * 1536 + h * 96 + kc;
                const float *vp = V + size_t(gk) * 1536 + h * 96 + kc;
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    sK[kr][kc + i] = _Float16(kp[i]);
                    sV[kr][kc + i] = _Float16(vp[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    sK[kr][kc + i] = _Float16(0.0f);
                    sV[kr][kc + i] = _Float16(0.0f);
                }
            }
        }
        __syncthreads();

        // Q @ K^T (6 WMMA ops over head_dim=96)
        VisFloat8 s_acc{};
#pragma unroll
        for (int c = 0; c < 6; ++c) {
            const int dc = c * 16 + half;
            VisHalf8 kh, qh;
            __builtin_memcpy(&kh, &sK[r][dc], 16);
            __builtin_memcpy(&qh, &sQ[wave][r][dc], 16);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kh, qh, s_acc);
        }

        // Online softmax with exact per-query segment mask
        float sc[8];
        float tmax = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int kj = k0 + half + i;
            if (!q_ok || kj < my_start || kj >= my_end) {
                sc[i] = -1e30f;
            } else {
                sc[i] = s_acc[i] * scale;
                tmax = fmaxf(tmax, sc[i]);
            }
        }
        tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
        const float next_m = fmaxf(m_max, tmax);
        const float alpha = (m_max > -1e20f) ? __expf(m_max - next_m) : 0.0f;
        l_sum *= alpha;
        m_max = next_m;
#pragma unroll
        for (int c = 0; c < 6; ++c) acc[c] *= alpha;

        VisHalf8 ph;
        float row_l = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = (sc[i] > -1e20f) ? __expf(sc[i] - next_m) : 0.0f;
            ph[i] = _Float16(w);
            row_l += w;
        }
        row_l += __shfl_xor(row_l, 16, 32);
        l_sum += row_l;

        // O += P @ V (6 WMMA ops over head_dim=96)
#pragma unroll
        for (int c = 0; c < 6; ++c) {
            const int d_col = c * 16 + r;
            VisHalf8 vh;
#pragma unroll
            for (int i = 0; i < 8; ++i) vh[i] = sV[half + i][d_col];
            acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vh, ph, acc[c]);
        }
        __syncthreads();
    }

    if (q_ok && l_sum > 0.0f) {
        const float inv = 1.0f / l_sum;
        float *out = O + size_t(q_idx) * 1536 + h * 96 + half;
#pragma unroll
        for (int c = 0; c < 6; ++c) {
#pragma unroll
            for (int i = 0; i < 8; ++i) out[c * 16 + i] = acc[c][i] * inv;
        }
    }
}

// Channel-major 2x2 pixel shuffle: [H_p, W_p, 1536] -> [H_p/2 * W_p/2, 6144]
// matching transformers MuseGlimmerVisionModel.pixel_shuffle:
// view(-1, 4, 1536).permute(0, 2, 1).reshape(-1, 6144).
static __global__ void vis_pixel_shuffle_2x2(
    const float *__restrict__ src,
    float *__restrict__ dst,
    int /*H_p*/, int W_p) {
    const int idx = blockIdx.x; // [0 .. (H_p/2)*(W_p/2))
    const int mw_n = W_p / 2;
    const int mh = idx / mw_n;
    const int mw = idx % mw_n;
    const int tid = threadIdx.x;
    const int p00 = (mh * 2) * W_p + (mw * 2);
    const int p01 = p00 + 1;
    const int p10 = p00 + W_p;
    const int p11 = p10 + 1;
    float *out = dst + size_t(idx) * 6144;
    for (int c = tid; c < 1536; c += 256) {
        out[c * 4 + 0] = src[size_t(p00) * 1536 + c];
        out[c * 4 + 1] = src[size_t(p01) * 1536 + c];
        out[c * 4 + 2] = src[size_t(p10) * 1536 + c];
        out[c * 4 + 3] = src[size_t(p11) * 1536 + c];
    }
}

class GlimmerVision {
    struct Block {
        std::unique_ptr<Buffer<float>> ln1_w, ln1_b, ln2_w, ln2_b;
        std::unique_ptr<Buffer<VisionQ4_1>> q_w, k_w, o_w, up_w;
        std::unique_ptr<Buffer<VisionQ8_0>> v_w, down_w;
        std::unique_ptr<Buffer<float>> q_b, k_b, v_b, o_b, up_b, down_b;
    };

    hipStream_t stream_ = nullptr;
    std::unique_ptr<Buffer<float>> patch_w, pos_tbl, pre_w, pre_b, post_w, post_b;
    std::unique_ptr<Buffer<uint16_t>> mm0_w, mm1_w, mm2_w;
    std::vector<Block> blocks;

    // Reusable scratch buffers on GPU 0 (grown on demand).
    std::unique_ptr<Buffer<uint8_t>> d_rgb;
    std::unique_ptr<Buffer<float>> d_h0, d_h1, d_norm, d_q, d_k, d_v, d_o, d_ffn, d_shuf, d_mm0, d_mm1;
    std::unique_ptr<Buffer<float>> d_cos, d_sin;
    std::unique_ptr<Buffer<int>> d_win_idx, d_rev_idx, d_seg_win, d_cu_win, d_seg_full, d_cu_full;
    std::unique_ptr<Buffer<_Float16>> d_w_f16; // 54.5 MiB reusable FP16 scratch for WMMA GEMMs
    int cap_patches = 0;

    void ensure_scratch(int N_p) {
        if (!d_w_f16) {
            check(hipSetDevice(0));
            d_w_f16 = std::make_unique<Buffer<_Float16>>(size_t(6656) * 4096);
        }
        if (N_p <= cap_patches) return;
        check(hipSetDevice(0));
        cap_patches = N_p;
        d_rgb = std::make_unique<Buffer<uint8_t>>(size_t(N_p) * 14 * 14 * 3);
        d_h0 = std::make_unique<Buffer<float>>(size_t(N_p) * 1536);
        d_h1 = std::make_unique<Buffer<float>>(size_t(N_p) * 1536);
        d_norm = std::make_unique<Buffer<float>>(size_t(N_p) * 1536);
        d_q = std::make_unique<Buffer<float>>(size_t(N_p) * 1536);
        d_k = std::make_unique<Buffer<float>>(size_t(N_p) * 1536);
        d_v = std::make_unique<Buffer<float>>(size_t(N_p) * 1536);
        d_o = std::make_unique<Buffer<float>>(size_t(N_p) * 1536);
        d_ffn = std::make_unique<Buffer<float>>(size_t(N_p) * 8960);
        const int N_vis = N_p / 4;
        d_shuf = std::make_unique<Buffer<float>>(size_t(N_vis) * 6144);
        d_mm0 = std::make_unique<Buffer<float>>(size_t(N_vis) * 4096);
        d_mm1 = std::make_unique<Buffer<float>>(size_t(N_vis) * 4096);
        d_cos = std::make_unique<Buffer<float>>(size_t(N_p) * 48);
        d_sin = std::make_unique<Buffer<float>>(size_t(N_p) * 48);
        d_win_idx = std::make_unique<Buffer<int>>(N_p);
        d_rev_idx = std::make_unique<Buffer<int>>(N_p);
        d_seg_win = std::make_unique<Buffer<int>>(N_p);
        d_cu_win = std::make_unique<Buffer<int>>(N_p + 1);
        d_seg_full = std::make_unique<Buffer<int>>(N_p);
        d_cu_full = std::make_unique<Buffer<int>>(2);
    }

public:
    explicit GlimmerVision(const char *mmproj_path, hipStream_t stream) : stream_(stream) {
        check(hipSetDevice(0));
        std::ifstream f(mmproj_path, std::ios::binary);
        require(bool(f), "cannot open Glimmer mmproj GGUF");
        auto rd = [&](void *dst, size_t n) {
            f.read(reinterpret_cast<char *>(dst), std::streamsize(n));
            require(bool(f), "truncated Glimmer mmproj GGUF");
        };
        auto rstr = [&]() -> std::string {
            uint64_t n = 0; rd(&n, 8);
            std::string s(n, '\0');
            if (n) rd(s.data(), n);
            return s;
        };
        std::function<void(uint32_t)> skip_val = [&](uint32_t t) {
            if (t == 0 || t == 1 || t == 7) { char c; rd(&c, 1); }
            else if (t == 2 || t == 3) { uint16_t v; rd(&v, 2); }
            else if (t == 4 || t == 5 || t == 6) { uint32_t v; rd(&v, 4); }
            else if (t == 8) { (void)rstr(); }
            else if (t == 9) {
                uint32_t at = 0; uint64_t alen = 0; rd(&at, 4); rd(&alen, 8);
                for (uint64_t i = 0; i < alen; ++i) skip_val(at);
            } else if (t == 10 || t == 11 || t == 12) { uint64_t v; rd(&v, 8); }
            else require(false, "unsupported mmproj GGUF metadata type");
        };
        char magic[4]; uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0;
        rd(magic, 4); rd(&ver, 4); rd(&n_tensors, 8); rd(&n_kv, 8);
        require(std::memcmp(magic, "GGUF", 4) == 0, "invalid mmproj GGUF magic");
        for (uint64_t i = 0; i < n_kv; ++i) {
            (void)rstr();
            uint32_t t = 0; rd(&t, 4);
            skip_val(t);
        }
        struct TInfo { uint32_t type; uint64_t off; uint64_t elems; };
        std::unordered_map<std::string, TInfo> dir;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            std::string name = rstr();
            uint32_t nd = 0; rd(&nd, 4);
            uint64_t elems = 1;
            for (uint32_t d = 0; d < nd; ++d) { uint64_t dim = 0; rd(&dim, 8); elems *= dim; }
            uint32_t tt = 0; uint64_t off = 0; rd(&tt, 4); rd(&off, 8);
            dir[name] = {tt, off, elems};
        }
        const uint64_t pos = uint64_t(f.tellg());
        const uint64_t data_base = (pos + 31ull) & ~31ull;

        auto load_raw = [&](const std::string &name, uint32_t want_type, size_t bytes, void *dst) {
            auto it = dir.find(name);
            require(it != dir.end() && it->second.type == want_type, ("missing or wrong-type mmproj tensor: " + name).c_str());
            f.seekg(std::streamoff(data_base + it->second.off));
            rd(dst, bytes);
        };
        auto up_f32 = [&](const std::string &name, size_t n) {
            std::vector<float> tmp(n);
            load_raw(name, 0, n * 4, tmp.data());
            auto buf = std::make_unique<Buffer<float>>(n);
            check(hipMemcpyAsync(buf->data(), tmp.data(), n * 4, hipMemcpyHostToDevice, stream_));
            return buf;
        };
        auto up_q4_1 = [&](const std::string &name, size_t n_elems) {
            const size_t n_blk = n_elems / 32;
            std::vector<VisionQ4_1> tmp(n_blk);
            load_raw(name, 3, n_blk * sizeof(VisionQ4_1), tmp.data());
            auto buf = std::make_unique<Buffer<VisionQ4_1>>(n_blk);
            check(hipMemcpyAsync(buf->data(), tmp.data(), n_blk * sizeof(VisionQ4_1), hipMemcpyHostToDevice, stream_));
            return buf;
        };
        auto up_q8_0 = [&](const std::string &name, size_t n_elems) {
            const size_t n_blk = n_elems / 32;
            std::vector<VisionQ8_0> tmp(n_blk);
            load_raw(name, 8, n_blk * sizeof(VisionQ8_0), tmp.data());
            auto buf = std::make_unique<Buffer<VisionQ8_0>>(n_blk);
            check(hipMemcpyAsync(buf->data(), tmp.data(), n_blk * sizeof(VisionQ8_0), hipMemcpyHostToDevice, stream_));
            return buf;
        };
        auto up_bf16 = [&](const std::string &name, size_t n_elems) {
            std::vector<uint16_t> tmp(n_elems);
            load_raw(name, 30, n_elems * 2, tmp.data());
            auto buf = std::make_unique<Buffer<uint16_t>>(n_elems);
            check(hipMemcpyAsync(buf->data(), tmp.data(), n_elems * 2, hipMemcpyHostToDevice, stream_));
            return buf;
        };

        // Pre-sum v.patch_embd.weight + v.patch_embd.weight.1 for still images (temporal_patch_size = 2).
        {
            const size_t n = size_t(1536) * 588;
            std::vector<float> w0(n), w1(n);
            load_raw("v.patch_embd.weight", 0, n * 4, w0.data());
            load_raw("v.patch_embd.weight.1", 0, n * 4, w1.data());
            for (size_t i = 0; i < n; ++i) w0[i] += w1[i];
            patch_w = std::make_unique<Buffer<float>>(n);
            check(hipMemcpyAsync(patch_w->data(), w0.data(), n * 4, hipMemcpyHostToDevice, stream_));
        }
        pos_tbl = up_f32("v.position_embd.weight", size_t(1024) * 1536);
        pre_w = up_f32("v.pre_ln.weight", 1536);
        pre_b = up_f32("v.pre_ln.bias", 1536);
        post_w = up_f32("v.post_ln.weight", 1536);
        post_b = up_f32("v.post_ln.bias", 1536);
        mm0_w = up_bf16("mm.0.weight", size_t(4096) * 6144);
        mm1_w = up_bf16("mm.1.weight", size_t(4096) * 4096);
        mm2_w = up_bf16("mm.2.weight", size_t(6656) * 4096);

        blocks.reserve(50);
        for (int i = 0; i < 50; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            blocks.push_back({
                up_f32(p + "ln1.weight", 1536), up_f32(p + "ln1.bias", 1536),
                up_f32(p + "ln2.weight", 1536), up_f32(p + "ln2.bias", 1536),
                up_q4_1(p + "attn_q.weight", size_t(1536) * 1536),
                up_q4_1(p + "attn_k.weight", size_t(1536) * 1536),
                up_q4_1(p + "attn_out.weight", size_t(1536) * 1536),
                up_q4_1(p + "ffn_up.weight", size_t(8960) * 1536),
                up_q8_0(p + "attn_v.weight", size_t(1536) * 1536),
                up_q8_0(p + "ffn_down.weight", size_t(1536) * 8960),
                up_f32(p + "attn_q.bias", 1536), up_f32(p + "attn_k.bias", 1536),
                up_f32(p + "attn_v.bias", 1536), up_f32(p + "attn_out.bias", 1536),
                up_f32(p + "ffn_up.bias", 8960), up_f32(p + "ffn_down.bias", 1536),
            });
        }
        check(hipStreamSynchronize(stream_));
    }

    // Encode raw RGB uint8 [H_p*14, W_p*14, 3] into [N_vis, 6656] float embeddings on GPU 0.
    // Returns a GPU 0 Buffer<float> of size N_vis * 6656 (N_vis = (H_p/2)*(W_p/2)).
    std::unique_ptr<Buffer<float>> encode_rgb(const uint8_t *rgb, int H_p, int W_p) {
        require(H_p >= 2 && W_p >= 2 && (H_p % 2 == 0) && (W_p % 2 == 0), "invalid vision patch grid");
        const int N_p = H_p * W_p;
        require(N_p <= 16384, "vision image exceeds 4096 visual tokens");
        const int N_vis = N_p / 4;
        ensure_scratch(N_p);
        check(hipSetDevice(0));

        // Build 32x32 window partition + reverse indices + 2D axial RoPE cos/sin on host (< 0.1 ms).
        std::vector<int> win_idx;
        win_idx.reserve(N_p);
        std::vector<int> cu_win{0}, seg_win;
        seg_win.reserve(N_p);
        int win_id = 0;
        for (int wh = 0; wh < H_p; wh += 32) {
            for (int ww = 0; ww < W_p; ww += 32) {
                const int h_end = std::min(wh + 32, H_p);
                const int w_end = std::min(ww + 32, W_p);
                for (int r = wh; r < h_end; ++r) {
                    for (int c = ww; c < w_end; ++c) {
                        win_idx.push_back(r * W_p + c);
                        seg_win.push_back(win_id);
                    }
                }
                cu_win.push_back(int(win_idx.size()));
                ++win_id;
            }
        }
        std::vector<int> rev_idx(N_p);
        for (int i = 0; i < N_p; ++i) rev_idx[win_idx[i]] = i;
        std::vector<int> seg_full(N_p, 0), cu_full{0, N_p};

        // 2D axial RoPE: pos_ids = (pw + 1, ph + 1) in window order, inv_freq[0..23] = 1 / 10000^(2k/48).
        float inv_f[24];
        for (int k = 0; k < 24; ++k) inv_f[k] = 1.0f / std::pow(10000.0f, float(2 * k) / 48.0f);
        std::vector<float> h_cos(size_t(N_p) * 48), h_sin(size_t(N_p) * 48);
        for (int i = 0; i < N_p; ++i) {
            const int orig = win_idx[i];
            const float pos0 = float(orig % W_p + 1); // w + 1
            const float pos1 = float(orig / W_p + 1); // h + 1
            for (int k = 0; k < 24; ++k) {
                const float a0 = pos0 * inv_f[k];
                const float a1 = pos1 * inv_f[k];
                h_cos[size_t(i) * 48 + k]      = std::cos(a0);
                h_sin[size_t(i) * 48 + k]      = std::sin(a0);
                h_cos[size_t(i) * 48 + 24 + k] = std::cos(a1);
                h_sin[size_t(i) * 48 + 24 + k] = std::sin(a1);
            }
        }

        check(hipMemcpyAsync(d_rgb->data(), rgb, size_t(N_p) * 14 * 14 * 3, hipMemcpyHostToDevice, stream_));
        check(hipMemcpyAsync(d_win_idx->data(), win_idx.data(), N_p * sizeof(int), hipMemcpyHostToDevice, stream_));
        check(hipMemcpyAsync(d_rev_idx->data(), rev_idx.data(), N_p * sizeof(int), hipMemcpyHostToDevice, stream_));
        check(hipMemcpyAsync(d_seg_win->data(), seg_win.data(), N_p * sizeof(int), hipMemcpyHostToDevice, stream_));
        check(hipMemcpyAsync(d_cu_win->data(), cu_win.data(), cu_win.size() * sizeof(int), hipMemcpyHostToDevice, stream_));
        check(hipMemcpyAsync(d_seg_full->data(), seg_full.data(), N_p * sizeof(int), hipMemcpyHostToDevice, stream_));
        check(hipMemcpyAsync(d_cu_full->data(), cu_full.data(), 2 * sizeof(int), hipMemcpyHostToDevice, stream_));
        check(hipMemcpyAsync(d_cos->data(), h_cos.data(), h_cos.size() * sizeof(float), hipMemcpyHostToDevice, stream_));
        check(hipMemcpyAsync(d_sin->data(), h_sin.data(), h_sin.size() * sizeof(float), hipMemcpyHostToDevice, stream_));

        // 1. Patch conv + bilinear pos_embd -> d_h0
        vis_patch_and_pos_embed<<<dim3(N_p, 24), 64, 0, stream_>>>(
            d_rgb->data(), patch_w->data(), pos_tbl->data(), d_h0->data(), H_p, W_p);
        // 2. pre_ln -> d_h1, window gather -> d_h0
        vis_layernorm<<<N_p, 256, 0, stream_>>>(d_h0->data(), pre_w->data(), pre_b->data(), d_h1->data(), 1536, 1e-5f);
        vis_gather_rows<<<N_p, 256, 0, stream_>>>(d_h1->data(), d_win_idx->data(), d_h0->data(), 1536);

        // 3. 50 ViT blocks (tiled RDNA4 FP16 WMMA GEMM + WMMA Flash Attention!)
        auto gemm_q4_1 = [&](const float *X, const VisionQ4_1 *W, const float *bias, float *Y,
                             int M, int N, int K, bool add_res, bool apply_gelu) {
            const size_t n_blk = size_t(N) * (K >> 5);
            vis_dequant_q4_1_f16<<<(n_blk + 7) / 8, 256, 0, stream_>>>(W, d_w_f16->data(), n_blk);
            vis_gemm_wmma_f16<<<dim3((N + 63) / 64, (M + 63) / 64), 128, 0, stream_>>>(
                X, d_w_f16->data(), bias, Y, M, N, K, add_res, apply_gelu);
        };
        auto gemm_q8_0 = [&](const float *X, const VisionQ8_0 *W, const float *bias, float *Y,
                             int M, int N, int K, bool add_res) {
            const size_t n_blk = size_t(N) * (K >> 5);
            vis_dequant_q8_0_f16<<<(n_blk + 7) / 8, 256, 0, stream_>>>(W, d_w_f16->data(), n_blk);
            vis_gemm_wmma_f16<<<dim3((N + 63) / 64, (M + 63) / 64), 128, 0, stream_>>>(
                X, d_w_f16->data(), bias, Y, M, N, K, add_res, false);
        };
        auto gemm_bf16 = [&](const float *X, const uint16_t *W, float *Y, int M, int N, int K, bool apply_gelu) {
            const size_t n = size_t(N) * K;
            vis_dequant_bf16_f16<<<(n + 255) / 256, 256, 0, stream_>>>(W, d_w_f16->data(), n);
            vis_gemm_wmma_f16<<<dim3((N + 63) / 64, (M + 63) / 64), 128, 0, stream_>>>(
                X, d_w_f16->data(), nullptr, Y, M, N, K, false, apply_gelu);
        };

        for (int i = 0; i < 50; ++i) {
            const auto &blk = blocks[i];
            const bool full = (i % 4 == 3) || (i == 49);
            vis_layernorm<<<N_p, 256, 0, stream_>>>(d_h0->data(), blk.ln1_w->data(), blk.ln1_b->data(), d_norm->data(), 1536, 1e-5f);
            gemm_q4_1(d_norm->data(), blk.q_w->data(), blk.q_b->data(), d_q->data(), N_p, 1536, 1536, false, false);
            gemm_q4_1(d_norm->data(), blk.k_w->data(), blk.k_b->data(), d_k->data(), N_p, 1536, 1536, false, false);
            gemm_q8_0(d_norm->data(), blk.v_w->data(), blk.v_b->data(), d_v->data(), N_p, 1536, 1536, false);
            vis_rope_2d<<<dim3(N_p, 16), 48, 0, stream_>>>(d_q->data(), d_k->data(), d_cos->data(), d_sin->data(), N_p);
            vis_attention_seg_wmma<<<dim3((N_p + 63) / 64, 16), 128, 0, stream_>>>(
                d_q->data(), d_k->data(), d_v->data(), d_o->data(),
                full ? d_seg_full->data() : d_seg_win->data(),
                full ? d_cu_full->data() : d_cu_win->data(), N_p);
            gemm_q4_1(d_o->data(), blk.o_w->data(), blk.o_b->data(), d_h0->data(), N_p, 1536, 1536, true, false);

            vis_layernorm<<<N_p, 256, 0, stream_>>>(d_h0->data(), blk.ln2_w->data(), blk.ln2_b->data(), d_norm->data(), 1536, 1e-5f);
            gemm_q4_1(d_norm->data(), blk.up_w->data(), blk.up_b->data(), d_ffn->data(), N_p, 8960, 1536, false, true);
            gemm_q8_0(d_ffn->data(), blk.down_w->data(), blk.down_b->data(), d_h0->data(), N_p, 1536, 8960, true);
        }

        // 4. Reverse window order + post_ln + channel-major 2x2 pixel shuffle
        vis_gather_rows<<<N_p, 256, 0, stream_>>>(d_h0->data(), d_rev_idx->data(), d_h1->data(), 1536);
        vis_layernorm<<<N_p, 256, 0, stream_>>>(d_h1->data(), post_w->data(), post_b->data(), d_h0->data(), 1536, 1e-5f);
        vis_pixel_shuffle_2x2<<<N_vis, 256, 0, stream_>>>(d_h0->data(), d_shuf->data(), H_p, W_p);

        // 5. 3-layer BF16 MLP projector: mm.0 (6144->4096, GELU) -> mm.1 (4096->4096, GELU) -> mm.2 (4096->6656)
        auto out = std::make_unique<Buffer<float>>(size_t(N_vis) * 6656);
        gemm_bf16(d_shuf->data(), mm0_w->data(), d_mm0->data(), N_vis, 4096, 6144, true);
        gemm_bf16(d_mm0->data(), mm1_w->data(), d_mm1->data(), N_vis, 4096, 4096, true);
        gemm_bf16(d_mm1->data(), mm2_w->data(), out->data(), N_vis, 6656, 4096, false);
        check(hipStreamSynchronize(stream_));
        return out;
    }
};

} // namespace engine::glimmer
