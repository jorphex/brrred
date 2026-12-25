#pragma once

#include "hip/runtime.hpp"
#include "models/nemochonk/hip/weights.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::qwen3_embed::hip {

using engine::hip::Buffer;
using engine::hip::Stream;
using engine::nemochonk::hip::Weights;

constexpr int n_layers = 36;
constexpr int n_embd = 4096;
constexpr int n_ff = 12288;
constexpr int n_heads = 32;
constexpr int n_kv_heads = 8;
constexpr int head_dim = 128;
constexpr int n_vocab = 151665;
constexpr int max_seq = 4096;
constexpr float rms_eps = 1e-6f;
constexpr float rope_theta = 1000000.f;

struct Weight {
    _Float16 d;
    int8_t qs[32];
};
struct Activation {
    struct { _Float16 d, pad; } data;
    int8_t qs[32];
};
static_assert(sizeof(Weight) == 34 && sizeof(Activation) == 36);

static __device__ __forceinline__ float sum32(float v) {
#pragma unroll
    for (int step = 16; step; step /= 2) v += __shfl_xor(v, step, 32);
    return v;
}

static __device__ __forceinline__ int dot8_i8(const int8_t *a, const int8_t *b) {
    int a0, a1, b0, b1;
    __builtin_memcpy(&a0, a, 4);
    __builtin_memcpy(&a1, a + 4, 4);
    __builtin_memcpy(&b0, b, 4);
    __builtin_memcpy(&b1, b + 4, 4);
    int acc = __builtin_amdgcn_sudot4(true, a0, true, b0, 0, false);
    return __builtin_amdgcn_sudot4(true, a1, true, b1, acc, false);
}

static __device__ __forceinline__ void pack_lane(float val, Activation *dst, int idx) {
    const int blk = idx >> 5, lane = idx & 31;
    float amax = fabsf(val);
#pragma unroll
    for (int step = 16; step; step /= 2) amax = fmaxf(amax, __shfl_xor(amax, step, 32));
    const float d = amax / 127.f;
    const float inv = d > 0.f ? (127.f / amax) : 0.f;
    if (!lane) {
        dst[blk].data.d = _Float16(d);
        dst[blk].data.pad = _Float16(0.f);
    }
    int q = int(rintf(val * inv));
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    dst[blk].qs[lane] = int8_t(q);
}

static __global__ void embed_gather(const Weight *__restrict__ table, const int *__restrict__ ids,
                                    float *__restrict__ out) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= n_embd) return;
    const int tok = ids[t];
    const Weight &w = table[size_t(tok) * (n_embd / 32) + (d >> 5)];
    out[size_t(t) * n_embd + d] = float(w.d) * float(w.qs[d & 31]);
}

static __global__ void rms_norm_pack(const float *__restrict__ x, const float *__restrict__ gamma,
                                     Activation *__restrict__ out_q) {
    const int t = blockIdx.x, tid = threadIdx.x; // 256 threads -> 16 elems each (256 * 16 = 4096)
    const float *xt = x + size_t(t) * n_embd;
    float vals[16], sq = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float v = xt[k * 256 + tid];
        vals[k] = v;
        sq = fmaf(v, v, sq);
    }
    __shared__ float waves[8];
    sq = sum32(sq);
    if (!(tid & 31)) waves[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        const float tot = sum32(tid < 8 ? waves[tid] : 0.f);
        if (!tid) waves[0] = rsqrtf(tot / float(n_embd) + rms_eps);
    }
    __syncthreads();
    const float inv = waves[0];
    Activation *dst = out_q + size_t(t) * (n_embd / 32);
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int d = k * 256 + tid;
        pack_lane(vals[k] * inv * gamma[d], dst, d);
    }
}

static __global__ void add_rms_norm_pack(float *__restrict__ x, const float *__restrict__ branch,
                                         const float *__restrict__ gamma, Activation *__restrict__ out_q) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float *xt = x + size_t(t) * n_embd;
    const float *bt = branch + size_t(t) * n_embd;
    float vals[16], sq = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int d = k * 256 + tid;
        const float v = xt[d] + bt[d];
        xt[d] = v;
        vals[k] = v;
        sq = fmaf(v, v, sq);
    }
    __shared__ float waves[8];
    sq = sum32(sq);
    if (!(tid & 31)) waves[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        const float tot = sum32(tid < 8 ? waves[tid] : 0.f);
        if (!tid) waves[0] = rsqrtf(tot / float(n_embd) + rms_eps);
    }
    __syncthreads();
    const float inv = waves[0];
    Activation *dst = out_q + size_t(t) * (n_embd / 32);
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int d = k * 256 + tid;
        pack_lane(vals[k] * inv * gamma[d], dst, d);
    }
}

static __global__ void swiglu_pack(const float *__restrict__ gate, const float *__restrict__ up,
                                   Activation *__restrict__ out_q, int total_rows) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = total_rows * n_ff;
    if (idx >= total) return;
    const float g = gate[idx];
    const float v = (g / (1.f + __expf(-g))) * up[idx];
    pack_lane(v, out_q, idx);
}

static __global__ void add_vec(float *__restrict__ dst, const float *__restrict__ src, int total) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) dst[i] += src[i];
}

template<int Width, int Height>
static __global__ void q8_gemv_batch(const Weight *__restrict__ w, const Activation *__restrict__ x,
                                     float *__restrict__ out) {
    constexpr int blocks = Width / 32;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    if (row >= Height) return;
    const int lane = threadIdx.x & 31;
    const int sub = (lane & 3) * 8;
    const Weight *wr = w + size_t(row) * blocks;
    const Activation *xt = x + size_t(t) * blocks;
    float acc = 0.f;
    for (int b = lane >> 2; b < blocks; b += 8) {
        const Weight &wb = wr[b];
        const Activation &xb = xt[b];
        acc = fmaf(float(wb.d) * float(xb.data.d), float(dot8_i8(wb.qs + sub, xb.qs + sub)), acc);
    }
    acc = sum32(acc);
    if (!lane) out[size_t(t) * Height + row] = acc;
}

template<int Width, int Height>
static __global__ void q8_wmma_i8(const Weight *__restrict__ w, const Activation *__restrict__ x,
                                  float *__restrict__ out, int n) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    constexpr int blocks = Width / 32;
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 16;
    if (row0 >= Height) return;
    const int t0 = blockIdx.y * 16;
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const int w_idx = min(row0 + r, Height - 1);
    const int t_idx = min(t0 + r, n - 1);
    const Weight *w_row = w + size_t(w_idx) * blocks;
    const Activation *x_tok = x + size_t(t_idx) * blocks;

    float acc[8]{};
    for (int b = 0; b < blocks; ++b) {
        const Weight &wb = w_row[b];
        const Activation &xb = x_tok[b];
        Int8x8 a0, a1, b0, b1;
        __builtin_memcpy(&a0, wb.qs + half, 8);
        __builtin_memcpy(&a1, wb.qs + 16 + half, 8);
        __builtin_memcpy(&b0, xb.qs + half, 8);
        __builtin_memcpy(&b1, xb.qs + 16 + half, 8);
        Int32x8 dot{};
        dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, dot, false);
        dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, dot, false);
        const float wd = float(wb.d), xd = float(xb.data.d);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            acc[i] = fmaf(__shfl(wd, half + i, 32) * xd, float(dot[i]), acc[i]);
    }
    if (t0 + r < n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + half + i < Height)
                out[size_t(t0 + r) * Height + (row0 + half + i)] = acc[i];
        }
    }
}

template<int Width, int Height, int Tiles>
static __global__ void q8_wmma_i8_nt(const Weight *__restrict__ w, const Activation *__restrict__ x,
                                     float *__restrict__ out, int n) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    constexpr int blocks = Width / 32;
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 16;
    if (row0 >= Height) return;
    const int t0 = blockIdx.y * (16 * Tiles);
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const int w_idx = min(row0 + r, Height - 1);
    const Weight *w_row = w + size_t(w_idx) * blocks;
    const Activation *xt[Tiles];
#pragma unroll
    for (int k = 0; k < Tiles; ++k) xt[k] = x + size_t(min(t0 + k * 16 + r, n - 1)) * blocks;

    float acc[Tiles][8]{};
    for (int b = 0; b < blocks; ++b) {
        const Weight &wb = w_row[b];
        Int8x8 a0, a1;
        __builtin_memcpy(&a0, wb.qs + half, 8);
        __builtin_memcpy(&a1, wb.qs + 16 + half, 8);
        const float wd = float(wb.d);
        float wds[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wds[i] = __shfl(wd, half + i, 32);
#pragma unroll
        for (int k = 0; k < Tiles; ++k) {
            const Activation &xb = xt[k][b];
            Int8x8 b0, b1;
            __builtin_memcpy(&b0, xb.qs + half, 8);
            __builtin_memcpy(&b1, xb.qs + 16 + half, 8);
            Int32x8 dot{};
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, dot, false);
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, dot, false);
            const float xd = float(xb.data.d);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[k][i] = fmaf(wds[i] * xd, float(dot[i]), acc[k][i]);
        }
    }
#pragma unroll
    for (int k = 0; k < Tiles; ++k) {
        const int t = t0 + k * 16 + r;
        if (t < n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (row0 + half + i < Height)
                    out[size_t(t) * Height + (row0 + half + i)] = acc[k][i];
            }
        }
    }
}

// Fused wup (8-tile 128-token weight reuse) + SiLU(ffn_gate)*up + Q8_0 pack (eliminates ffn_up round-trip & swiglu_pack launch).
template<int Width, int Height, int Tiles>
static __global__ void q8_wmma_i8_nt_swiglu_from_gate(const Weight *__restrict__ wu, const Activation *__restrict__ x,
                                                      const float *__restrict__ gate, Activation *__restrict__ out_q,
                                                      int n) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    constexpr int blocks = Width / 32;
    const int wy = threadIdx.y;
    const int row0 = (blockIdx.x * 4 + wy) * 16;
    const int t0 = blockIdx.y * (16 * Tiles);
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const Weight *w_row = wu + size_t(row0 + r) * blocks;
    const Activation *xt[Tiles];
#pragma unroll
    for (int k = 0; k < Tiles; ++k) xt[k] = x + size_t(min(t0 + k * 16 + r, n - 1)) * blocks;

    float acc[Tiles][8]{};
    for (int b = 0; b < blocks; ++b) {
        const Weight &wb = w_row[b];
        Int8x8 a0, a1;
        __builtin_memcpy(&a0, wb.qs + half, 8);
        __builtin_memcpy(&a1, wb.qs + 16 + half, 8);
        const float wd = float(wb.d);
        float wds[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wds[i] = __shfl(wd, half + i, 32);
#pragma unroll
        for (int k = 0; k < Tiles; ++k) {
            const Activation &xb = xt[k][b];
            Int8x8 b0, b1;
            __builtin_memcpy(&b0, xb.qs + half, 8);
            __builtin_memcpy(&b1, xb.qs + 16 + half, 8);
            Int32x8 dot{};
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, dot, false);
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, dot, false);
            const float xd = float(xb.data.d);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[k][i] = fmaf(wds[i] * xd, float(dot[i]), acc[k][i]);
        }
    }
    __shared__ float smem[16][64];
#pragma unroll
    for (int k = 0; k < Tiles; ++k) {
        const int t = t0 + k * 16 + r;
        if (t < n) {
            const float *gt = gate + size_t(t) * Height + (row0 + half);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float g = gt[i];
                smem[r][wy * 16 + half + i] = (g / (1.f + __expf(-g))) * acc[k][i];
            }
        }
        __syncthreads();
        const int rem = min(16, n - (t0 + k * 16));
        for (int row = wy; row < rem; row += 4) {
            Activation *dst = out_q + size_t(t0 + k * 16 + row) * (Height / 32) + blockIdx.x * 2;
            pack_lane(smem[row][lane], dst, lane);
            pack_lane(smem[row][32 + lane], dst + 1, lane);
        }
        __syncthreads();
    }
}

template<int Width, int Height>
static inline void run_q8(hipStream_t s, const Weight *w, const Activation *x, float *out, int n) {
    if (n >= 256) {
        q8_wmma_i8_nt<Width, Height, 8><<<dim3((Height + 63) / 64, (n + 127) / 128), dim3(32, 4), 0, s>>>(w, x, out, n);
    } else if (n >= 32) {
        q8_wmma_i8_nt<Width, Height, 4><<<dim3((Height + 63) / 64, (n + 63) / 64), dim3(32, 4), 0, s>>>(w, x, out, n);
    } else if (n >= 8) {
        q8_wmma_i8<Width, Height><<<dim3((Height + 63) / 64, (n + 15) / 16), dim3(32, 4), 0, s>>>(w, x, out, n);
    } else {
        q8_gemv_batch<Width, Height><<<dim3((Height + 7) / 8, n), 256, 0, s>>>(w, x, out);
    }
    engine::hip::check(hipGetLastError());
}

// Per-head RMSNorm (128) + NeoX RoPE (pairs j, j+64) in-place using per-token local pos_id.
static __global__ void qk_norm_rope(float *__restrict__ x, const float *__restrict__ gamma,
                                    const int *__restrict__ pos_id, int heads) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int lane = threadIdx.x; // 64 threads = pairs (lane, lane+64)
    float *vec = x + (size_t(t) * heads + h) * head_dim;
    const float a = vec[lane], b = vec[lane + 64];
    float sq = a * a + b * b;
    __shared__ float ssum[2];
    sq = sum32(sq);
    if (!(lane & 31)) ssum[lane >> 5] = sq;
    __syncthreads();
    const float inv = rsqrtf((ssum[0] + ssum[1]) / float(head_dim) + rms_eps);
    const float x0 = a * inv * gamma[lane];
    const float x1 = b * inv * gamma[lane + 64];
    const float freq = powf(rope_theta, -float(2 * lane) / float(head_dim));
    const float ang = float(pos_id[t]) * freq;
    float s, c;
    sincosf(ang, &s, &c);
    vec[lane] = x0 * c - x1 * s;
    vec[lane + 64] = x0 * s + x1 * c;
}

// Packed causal GQA attention: 4 waves per block share 1 KV head and cooperatively stage 4 K/V vectors in LDS.
static __global__ void gqa_causal_pack(const float *__restrict__ q, const float *__restrict__ k,
                                       const float *__restrict__ v, const int *__restrict__ seq_start,
                                       Activation *__restrict__ out_q) {
    const int kvh = blockIdx.x, t = blockIdx.y;
    const int q_sub = threadIdx.y; // 0..3 (4 Q heads per KV head)
    const int h = kvh * 4 + q_sub;
    const int lane = threadIdx.x;  // 32 threads -> 4 dims each
    const int j0 = seq_start[t];
    const float *qt = q + (size_t(t) * n_heads + h) * head_dim;
    constexpr float scale = 0x1.6a09e6p-4f; // 1 / sqrt(128)

    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = qt[i * 32 + lane] * scale;

    __shared__ float sk[4][head_dim], sv[4][head_dim];
    float m = -INFINITY, l = 0.f;
    float acc[4]{};
    for (int jb = j0; jb <= t; jb += 4) {
        const int j_load = jb + q_sub;
        if (j_load <= t) {
            const float *kj = k + (size_t(j_load) * n_kv_heads + kvh) * head_dim;
            const float *vj = v + (size_t(j_load) * n_kv_heads + kvh) * head_dim;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sk[q_sub][i * 32 + lane] = kj[i * 32 + lane];
                sv[q_sub][i * 32 + lane] = vj[i * 32 + lane];
            }
        }
        __syncthreads();
        const int cnt = min(4, t - jb + 1);
        for (int s_idx = 0; s_idx < cnt; ++s_idx) {
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], sk[s_idx][i * 32 + lane], dot);
            const float s = sum32(dot);
            const float m_new = fmaxf(m, s);
            const float e_old = (m == -INFINITY) ? 0.f : expf(m - m_new);
            const float e_cur = expf(s - m_new);
            l = l * e_old + e_cur;
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = acc[i] * e_old + e_cur * sv[s_idx][i * 32 + lane];
            m = m_new;
        }
        __syncthreads();
    }
    const float inv_l = 1.f / l;
    Activation *dst = out_q + size_t(t) * (n_embd / 32) + h * (head_dim / 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        pack_lane(acc[i] * inv_l, dst, i * 32 + lane);
    }
}

// FP16 WMMA FlashAttention for longer sequences (n >= 64): converts F32 Q/K/V on the fly -> packs Q8_0 out.
static __global__ __launch_bounds__(32) void gqa_flash_wmma_pack(
    const float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ v,
    const int *__restrict__ seq_start, Activation *__restrict__ out_q, int n) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int h = blockIdx.x;
    const int q_t0 = blockIdx.y * 16;
    const int kvh = h >> 2;
    const int lane = threadIdx.x;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int q_t = min(q_t0 + r, n - 1);
    const int q_start = seq_start[q_t];
    const int q_end = q_t;
    constexpr float scale = 0x1.6a09e6p-4f;

    int jb_min = q_start;
#pragma unroll
    for (int step = 8; step; step /= 2) jb_min = min(jb_min, __shfl_xor(jb_min, step, 32));
    const int jb_max = min(q_t0 + 15, n - 1);

    Half8 qv[8];
    const float *qp = q + (size_t(q_t) * n_heads + h) * head_dim;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        Float8 raw;
        __builtin_memcpy(&raw, qp + d * 16 + half, sizeof(Float8));
        qv[d] = __builtin_convertvector(raw * scale, Half8);
    }

    __shared__ _Float16 sv[16][head_dim];
    Float8 acc[8]{};
    float m = -INFINITY, l = 0.f;

    for (int jb = jb_min; jb <= jb_max; jb += 16) {
        const int k_t = min(jb + r, n - 1);
        const float *kp = k + (size_t(k_t) * n_kv_heads + kvh) * head_dim;
        const float *vp = v + (size_t(k_t) * n_kv_heads + kvh) * head_dim;

        Float8 scores{};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            Float8 kf, vf;
            __builtin_memcpy(&kf, kp + d * 16 + half, sizeof(Float8));
            __builtin_memcpy(&vf, vp + d * 16 + half, sizeof(Float8));
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                __builtin_convertvector(kf, Half8), qv[d], scores);
            const Half8 vh = __builtin_convertvector(vf, Half8);
            __builtin_memcpy(&sv[r][d * 16 + half], &vh, sizeof(Half8));
        }

        float local_max = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int kj = jb + half + i;
            if (kj < q_start || kj > q_end || kj >= n) scores[i] = -INFINITY;
            local_max = fmaxf(local_max, scores[i]);
        }
        const float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        const float m_new = fmaxf(m, tile_max);
        const float rescale = (m == -INFINITY) ? 0.f : __expf(m - m_new);

        Half8 pw;
        float local_sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = (scores[i] == -INFINITY) ? 0.f : __expf(scores[i] - m_new);
            pw[i] = _Float16(p);
            local_sum += p;
        }
        const float tile_sum = local_sum + __shfl_xor(local_sum, 16, 32);
        l = l * rescale + tile_sum;
        m = m_new;

#pragma unroll
        for (int d = 0; d < 8; ++d) {
            Half8 vv;
            const int col = d * 16 + r;
#pragma unroll
            for (int i = 0; i < 8; ++i) vv[i] = sv[half + i][col];
            acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vv, pw, acc[d] * rescale);
        }
    }

    // Stage 16x128 FP32 output via LDS (reusing sv as 16x128 FP16? Use a 16x32 chunked FP32 pack!)
    __shared__ float sout[16][32];
    const float inv_l = 1.f / l;
    for (int blk = 0; blk < 4; ++blk) {
        // Each blk is 32 dims = 2 d-tiles (blk*2 and blk*2+1).
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int d = blk * 2 + sub;
#pragma unroll
            for (int i = 0; i < 8; ++i) sout[r][sub * 16 + half + i] = acc[d][i] * inv_l;
        }
        // Pack each of the 16 rows in this block (1 wave = 32 lanes = 1 Q8_0 block!).
        for (int row = 0; row < 16; ++row) {
            if (q_t0 + row < n) {
                Activation *dst = out_q + size_t(q_t0 + row) * (n_embd / 32) + h * 4 + blk;
                pack_lane(sout[row][lane], dst, lane);
            }
        }
    }
}

// Batched last-token RMSNorm + L2 normalization -> B x 4096 floats.
static __global__ void last_token_pool_norm(const float *__restrict__ x, const float *__restrict__ gamma,
                                            const int *__restrict__ last_idx, float *__restrict__ out) {
    const int seq = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads -> 16 elems each
    const float *xt = x + size_t(last_idx[seq]) * n_embd;
    float *dst = out + size_t(seq) * n_embd;
    float vals[16], sq = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float v = xt[k * 256 + tid];
        vals[k] = v;
        sq = fmaf(v, v, sq);
    }
    __shared__ float waves[8];
    sq = sum32(sq);
    if (!(tid & 31)) waves[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        const float tot = sum32(tid < 8 ? waves[tid] : 0.f);
        if (!tid) waves[0] = rsqrtf(tot / float(n_embd) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = waves[0];
    float l2 = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int d = k * 256 + tid;
        vals[k] = vals[k] * inv_rms * gamma[d];
        l2 = fmaf(vals[k], vals[k], l2);
    }
    l2 = sum32(l2);
    if (!(tid & 31)) waves[tid >> 5] = l2;
    __syncthreads();
    if (tid < 32) {
        const float tot = sum32(tid < 8 ? waves[tid] : 0.f);
        if (!tid) waves[0] = tot > 0.f ? rsqrtf(tot) : 0.f;
    }
    __syncthreads();
    const float inv_l2 = waves[0];
#pragma unroll
    for (int k = 0; k < 16; ++k) dst[k * 256 + tid] = vals[k] * inv_l2;
}

struct Layer {
    Buffer<float> attn_norm{n_embd}, q_norm{head_dim}, k_norm{head_dim}, ffn_norm{n_embd};
    Buffer<Weight> wq{size_t(n_embd) * (n_embd / 32)};
    Buffer<Weight> wk{size_t(n_kv_heads * head_dim) * (n_embd / 32)};
    Buffer<Weight> wv{size_t(n_kv_heads * head_dim) * (n_embd / 32)};
    Buffer<Weight> wo{size_t(n_embd) * (n_embd / 32)};
    Buffer<Weight> wgate{size_t(n_ff) * (n_embd / 32)};
    Buffer<Weight> wup{size_t(n_ff) * (n_embd / 32)};
    Buffer<Weight> wdown{size_t(n_embd) * (n_ff / 32)};

    void load(const Stream &s, Weights &w, int il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        w.upload(s, attn_norm, p + "attn_norm.weight", 0);
        w.upload(s, q_norm, p + "attn_q_norm.weight", 0);
        w.upload(s, k_norm, p + "attn_k_norm.weight", 0);
        w.upload(s, ffn_norm, p + "ffn_norm.weight", 0);
        w.upload(s, wq, p + "attn_q.weight", 8);
        w.upload(s, wk, p + "attn_k.weight", 8);
        w.upload(s, wv, p + "attn_v.weight", 8);
        w.upload(s, wo, p + "attn_output.weight", 8);
        w.upload(s, wgate, p + "ffn_gate.weight", 8);
        w.upload(s, wup, p + "ffn_up.weight", 8);
        w.upload(s, wdown, p + "ffn_down.weight", 8);
    }
};

class Qwen3EmbedEngine {
    Stream stream{0};
    Buffer<Weight> token_embd{size_t(n_vocab) * (n_embd / 32)};
    Buffer<float> output_norm{n_embd};
    std::vector<std::unique_ptr<Layer>> layers;

    Buffer<int> d_ids{max_seq}, d_pos{max_seq}, d_start{max_seq}, d_last{max_seq};
    Buffer<float> x{size_t(max_seq) * n_embd};
    Buffer<float> branch{size_t(max_seq) * n_embd};
    Buffer<Activation> act_embd{size_t(max_seq) * (n_embd / 32)};
    Buffer<Activation> act_ff{size_t(max_seq) * (n_ff / 32)};
    Buffer<float> q{size_t(max_seq) * n_embd};
    Buffer<float> k{size_t(max_seq) * n_kv_heads * head_dim};
    Buffer<float> v{size_t(max_seq) * n_kv_heads * head_dim};
    Buffer<float> ffn_gate{size_t(max_seq) * n_ff};
    Buffer<float> ffn_up{size_t(max_seq) * n_ff};
    Buffer<float> pooled{size_t(max_seq) * n_embd};

public:
    explicit Qwen3EmbedEngine(const std::string &gguf_path) {
        Weights w(gguf_path);
        w.upload(stream, token_embd, "token_embd.weight", 8);
        w.upload(stream, output_norm, "output_norm.weight", 0);
        layers.reserve(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            auto l = std::make_unique<Layer>();
            l->load(stream, w, il);
            layers.push_back(std::move(l));
        }
        stream.sync();
    }

    // Embed B packed sequences (sum(lengths) <= max_seq) in a single GPU forward pass.
    void embed_batch(const int *ids, const uint32_t *lengths, int n_seqs, float *out_flat) {
        int n = 0;
        std::vector<int> pos_id, seq_start, last_idx;
        last_idx.reserve(size_t(n_seqs));
        for (int s = 0; s < n_seqs; ++s) {
            const int len = int(lengths[s]);
            if (len < 1 || n + len > max_seq) throw std::runtime_error("embedding batch out of range");
            for (int j = 0; j < len; ++j) {
                pos_id.push_back(j);
                seq_start.push_back(n);
            }
            last_idx.push_back(n + len - 1);
            n += len;
        }
        auto st = stream.get();
        d_ids.upload(stream, ids, size_t(n));
        d_pos.upload(stream, pos_id.data(), size_t(n));
        d_start.upload(stream, seq_start.data(), size_t(n));
        d_last.upload(stream, last_idx.data(), size_t(n_seqs));
        embed_gather<<<dim3(n_embd / 256, n), 256, 0, st>>>(token_embd.data(), d_ids.data(), x.data());
        engine::hip::check(hipGetLastError());

        rms_norm_pack<<<n, 256, 0, st>>>(x.data(), layers[0]->attn_norm.data(), act_embd.data());
        engine::hip::check(hipGetLastError());
        for (int il = 0; il < n_layers; ++il) {
            const auto &l = *layers[il];
            run_q8<n_embd, n_embd>(st, l.wq.data(), act_embd.data(), q.data(), n);
            run_q8<n_embd, n_kv_heads * head_dim>(st, l.wk.data(), act_embd.data(), k.data(), n);
            run_q8<n_embd, n_kv_heads * head_dim>(st, l.wv.data(), act_embd.data(), v.data(), n);
            qk_norm_rope<<<dim3(n_heads, n), 64, 0, st>>>(q.data(), l.q_norm.data(), d_pos.data(), n_heads);
            qk_norm_rope<<<dim3(n_kv_heads, n), 64, 0, st>>>(k.data(), l.k_norm.data(), d_pos.data(), n_kv_heads);
            if (n >= 64) {
                gqa_flash_wmma_pack<<<dim3(n_heads, (n + 15) / 16), 32, 0, st>>>(
                    q.data(), k.data(), v.data(), d_start.data(), act_embd.data(), n);
            } else {
                gqa_causal_pack<<<dim3(n_kv_heads, n), dim3(32, 4), 0, st>>>(
                    q.data(), k.data(), v.data(), d_start.data(), act_embd.data());
            }
            engine::hip::check(hipGetLastError());
            run_q8<n_embd, n_embd>(st, l.wo.data(), act_embd.data(), branch.data(), n);
            add_rms_norm_pack<<<n, 256, 0, st>>>(x.data(), branch.data(), l.ffn_norm.data(), act_embd.data());
            engine::hip::check(hipGetLastError());
            run_q8<n_embd, n_ff>(st, l.wgate.data(), act_embd.data(), ffn_gate.data(), n);
            if (n >= 256) {
                q8_wmma_i8_nt_swiglu_from_gate<n_embd, n_ff, 8><<<dim3(n_ff / 64, (n + 127) / 128), dim3(32, 4), 0, st>>>(
                    l.wup.data(), act_embd.data(), ffn_gate.data(), act_ff.data(), n);
            } else if (n >= 32) {
                q8_wmma_i8_nt_swiglu_from_gate<n_embd, n_ff, 4><<<dim3(n_ff / 64, (n + 63) / 64), dim3(32, 4), 0, st>>>(
                    l.wup.data(), act_embd.data(), ffn_gate.data(), act_ff.data(), n);
            } else {
                run_q8<n_embd, n_ff>(st, l.wup.data(), act_embd.data(), ffn_up.data(), n);
                swiglu_pack<<<(n * n_ff + 255) / 256, 256, 0, st>>>(ffn_gate.data(), ffn_up.data(), act_ff.data(), n);
            }
            engine::hip::check(hipGetLastError());
            run_q8<n_ff, n_embd>(st, l.wdown.data(), act_ff.data(), branch.data(), n);
            if (il + 1 < n_layers) {
                add_rms_norm_pack<<<n, 256, 0, st>>>(x.data(), branch.data(), layers[il + 1]->attn_norm.data(), act_embd.data());
            } else {
                add_vec<<<(n * n_embd + 255) / 256, 256, 0, st>>>(x.data(), branch.data(), n * n_embd);
            }
            engine::hip::check(hipGetLastError());
        }

        last_token_pool_norm<<<n_seqs, 256, 0, st>>>(x.data(), output_norm.data(), d_last.data(), pooled.data());
        engine::hip::check(hipGetLastError());
        pooled.read(stream, out_flat, size_t(n_seqs) * n_embd);
    }
};

} // namespace engine::qwen3_embed::hip
