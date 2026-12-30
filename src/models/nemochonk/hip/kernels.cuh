#pragma once

#include "hip/runtime.hpp"

#include <cmath>
#include <cstdint>

namespace engine::nemochonk::hip {

constexpr int n_layers = 40;
constexpr int n_embd = 3072;
constexpr int n_streams = 3;
constexpr int n_vocab = 262144;
constexpr int n_experts = 512;
constexpr int n_active = 10;
constexpr int moe_latent = 768;
constexpr int moe_inner = 4096;
constexpr int dense_inner = 12288;
constexpr int ssm_heads = 24;
constexpr int ssm_d_state = 128;
constexpr int ssm_v_dim = 64;
constexpr int ssm_inner = ssm_heads * ssm_v_dim; // 1536
constexpr int ssm_r = 3;
constexpr int ssm_d_conv = 4;
constexpr int ssm_channels = ssm_heads * (ssm_d_state + ssm_r * (ssm_d_state + ssm_v_dim)); // 16896
constexpr int attn_heads = 16;
constexpr int attn_head_dim = 256;
constexpr int idx_heads = 4;
constexpr int idx_dim = 128;
constexpr int idx_top_k = 2048;
constexpr int max_context = 262144;
constexpr int max_batch = 512; // Prefill tile width (multiple of 16 for WMMA)
constexpr float rms_eps = 1e-5f;
constexpr float ln_eps = 1e-6f;

constexpr bool is_attn_layer(int il) {
    return il == 3 || il == 7 || il == 12 || il == 17 ||
           il == 22 || il == 27 || il == 32 || il == 36;
}
constexpr bool is_dense_layer(int il) { return il == 0 || il == 1 || il == 38 || il == 39; }
constexpr bool is_no_ffn_layer(int il) {
    return il == 2 || il == 6 || il == 11 || il == 16 ||
           il == 21 || il == 26 || il == 31 || il == 35;
}
constexpr bool is_moe_layer(int il) { return !is_dense_layer(il) && !is_no_ffn_layer(il); }

struct Weight {
    _Float16 d;
    int8_t qs[32];
};
struct Activation {
    struct { _Float16 d, pad; } data;
    int8_t qs[32];
};
struct MXFP4 {
    uint8_t exponent;
    uint8_t pairs[16];
};
struct Q4_0 {
    _Float16 d;
    uint8_t qs[16];
};
static_assert(sizeof(Weight) == 34 && sizeof(Activation) == 36 && sizeof(MXFP4) == 17 && sizeof(Q4_0) == 18);

struct Position {
    int start; // 0-based position of first token in batch
    int count; // number of tokens in batch (1 .. max_batch)
};

// ---------------- Wave32 helpers (gfx1201) ----------------

template<int Step>
static __device__ __forceinline__ float add_xor(float x) {
    const int bits = __builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x160 + Step, 15, 15, true);
    return x + __int_as_float(bits);
}

static __device__ __forceinline__ float sum8(float x) {
    return add_xor<4>(add_xor<2>(add_xor<1>(x)));
}

static __device__ __forceinline__ float sum32(float x) {
    x = add_xor<8>(sum8(x));
    const int bits = __builtin_amdgcn_permlanex16(0, __float_as_int(x), 0x76543210, 0xfedcba98, false, true);
    return x + __int_as_float(bits);
}

static __device__ __forceinline__ unsigned scan32(unsigned x, int lane) {
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const unsigned other = __shfl_up(x, step, 32);
        if (lane >= step) x += other;
    }
    return x;
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

static __device__ __forceinline__ float activate_capped_relu2(float x) {
    const float r = fmaxf(16.f * tanhf(x * 0.0625f), 0.f);
    return r * r;
}

static __device__ __forceinline__ float mxfp4_half_scale(uint8_t e) {
    return __uint_as_float(e < 2 ? (0x200000u << e) : ((uint32_t(e) - 1u) << 23));
}

static __device__ __forceinline__ int8_t e2m1_twice(uint8_t nib) {
    static constexpr int8_t lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return lut[nib & 15u];
}

static __device__ __forceinline__ int dot8_i8(const int8_t *w, const int8_t *x) {
    int v[2], u[2];
    __builtin_memcpy(v, w, 8);
    __builtin_memcpy(u, x, 8);
    const int d = __builtin_amdgcn_sudot4(true, v[0], true, u[0], 0, false);
    return __builtin_amdgcn_sudot4(true, v[1], true, u[1], d, false);
}

static __device__ __forceinline__ float pack_lane(float val, Activation *dst, int idx) {
    const int lane = threadIdx.x & 31;
    float peak = isfinite(val) ? fabsf(val) : INFINITY;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) peak = fmaxf(peak, __shfl_xor(peak, step, 32));
    const float scale = peak / 127.f;
    const float safe = (scale <= 0x1p-128f) ? 0.f : scale;
    const _Float16 d = _Float16(safe);
    const int8_t q = int8_t(safe > 0.f ? int(roundf(val / safe)) : 0);
    dst[idx / 32].qs[lane] = q;
    if (!lane) dst[idx / 32].data = {d, _Float16(0)};
    return float(d) * float(q);
}

// ---------------- Embeddings & Packing ----------------

// Replicate Q8_0 token embeddings across all 3 hyper-connection streams: streams[t][s][d].
static __global__ void embed_gather(const Weight *__restrict__ table, const int *__restrict__ ids,
                                    float *__restrict__ streams) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int tok = ids[t];
    const Weight &blk = table[size_t(tok) * (n_embd / 32) + d / 32];
    const float v = float(blk.d) * float(blk.qs[d & 31]);
    float *base = streams + size_t(t) * n_streams * n_embd + d;
    base[0 * n_embd] = v;
    base[1 * n_embd] = v;
    base[2 * n_embd] = v;
}

static __global__ void pack_q8_kernel(const float *__restrict__ x, Activation *__restrict__ dst) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    pack_lane(x[i], dst, i);
}

static __global__ void pack_q8_kernel_gated(const float *__restrict__ x, Activation *__restrict__ dst,
                                            const float *__restrict__ gate) {
    if (gate && *gate == 0.f) return;
    const int i = blockIdx.x * 256 + threadIdx.x;
    pack_lane(x[i], dst, i);
}

static __global__ void activate_and_pack_q8(const float *__restrict__ x, Activation *__restrict__ dst) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    pack_lane(activate_capped_relu2(x[i]), dst, i);
}

// ---------------- 3-Stream Static Hyper-Connections ----------------

// streams layout: [N, 3, 3072]. One block (256 threads) per token.
static __global__ void hc_read_norm(const float *__restrict__ streams, const float *__restrict__ w,
                                    const float *__restrict__ gamma, float *__restrict__ out,
                                    Activation *__restrict__ packed) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const float *s0 = streams + size_t(t) * n_streams * n_embd;
    const float *s1 = s0 + n_embd;
    const float *s2 = s1 + n_embd;
    float sq = 0.f;
    for (int d = tid; d < n_embd; d += 256) {
        const float v = w0 * s0[d] + w1 * s1[d] + w2 * s2[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float waves[8];
    sq = sum32(sq);
    if (!(tid & 31)) waves[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float tot = sum32(tid < 8 ? waves[tid] : 0.f);
        if (!tid) waves[0] = rsqrtf(tot / float(n_embd) + rms_eps);
    }
    __syncthreads();
    const float inv = waves[0];
    float *o = out + size_t(t) * n_embd;
    Activation *p = packed ? (packed + size_t(t) * (n_embd / 32)) : nullptr;
    for (int d = tid; d < n_embd; d += 256) {
        const float v = (w0 * s0[d] + w1 * s1[d] + w2 * s2[d]) * inv * gamma[d];
        o[d] = v;
        if (p) pack_lane(v, p, d);
    }
}

static __global__ void hc_write_mix(float *__restrict__ streams, const uint16_t *__restrict__ mix_bf16,
                                    const float *__restrict__ w, const float *__restrict__ update) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= n_embd) return;
    float *s0 = streams + size_t(t) * n_streams * n_embd + d;
    const float v0 = s0[0 * n_embd], v1 = s0[1 * n_embd], v2 = s0[2 * n_embd];
    const float u = update[size_t(t) * n_embd + d];
    float m[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) m[i] = bf16_to_f32(mix_bf16[i]);
    s0[0 * n_embd] = m[0] * v0 + m[1] * v1 + m[2] * v2 + w[0] * u;
    s0[1 * n_embd] = m[3] * v0 + m[4] * v1 + m[5] * v2 + w[1] * u;
    s0[2 * n_embd] = m[6] * v0 + m[7] * v1 + m[8] * v2 + w[2] * u;
}

static __global__ void add_vec(float *__restrict__ dst, const float *__restrict__ src, int total) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) dst[i] += src[i];
}

// ---------------- LoRA Adapter Kernels (y += scale * B @ (A @ dequant(x_q))) ----------------

static __global__ void lora_a_q8(const Activation *__restrict__ x_q, const float *__restrict__ a,
                                 float *__restrict__ mid, int in_dim, int rank) {
    const int rk = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const Activation *xt = x_q + size_t(t) * (in_dim / 32);
    const float *ar = a + size_t(rk) * in_dim;
    float acc = 0.f;
    for (int i = tid; i < in_dim; i += 256) {
        const Activation &blk = xt[i >> 5];
        const float xv = float(blk.data.d) * float(blk.qs[i & 31]);
        acc = fmaf(ar[i], xv, acc);
    }
    __shared__ float waves[8];
    acc = sum32(acc);
    if (!(tid & 31)) waves[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        const float tot = sum32(tid < 8 ? waves[tid] : 0.f);
        if (!tid) mid[size_t(t) * rank + rk] = tot;
    }
}

static __global__ void lora_b_add(const float *__restrict__ mid, const float *__restrict__ b,
                                  float *__restrict__ out, int out_dim, int rank, float scale,
                                  const float *__restrict__ gate = nullptr) {
    const float g = gate ? *gate : 1.f;
    if (g == 0.f) return;
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= out_dim) return;
    const float *mt = mid + size_t(t) * rank;
    const float *bd = b + size_t(d) * rank;
    float acc = 0.f;
    for (int rk = 0; rk < rank; ++rk) acc = fmaf(bd[rk], mt[rk], acc);
    out[size_t(t) * out_dim + d] += (scale * g) * acc;
}

// ---------------- Q8_0 Dense Projections (Decode GEMV + Prefill INT8 WMMA) ----------------

template<int Width, int Height, typename OutT = float>
static __global__ void q8_gemv_single(const Weight *__restrict__ w, const Activation *__restrict__ x,
                                      OutT *__restrict__ out) {
    constexpr int blocks = Width / 32;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    if (row >= Height) return;
    const int lane = threadIdx.x & 31;
    const int sub = (lane & 3) * 8;
    const Weight *wr0 = w + size_t(row) * blocks;
    const Weight *wr1 = (row + 1 < Height) ? (wr0 + blocks) : wr0;
    float acc0 = 0.f, acc1 = 0.f;
    for (int b = lane >> 2; b < blocks; b += 8) {
        const Activation &xb = x[b];
        const float xd = float(xb.data.d);
        const Weight &wb0 = wr0[b];
        const int d0 = dot8_i8(wb0.qs + sub, xb.qs + sub);
        acc0 = fmaf(float(wb0.d) * xd, float(d0), acc0);
        if (row + 1 < Height) {
            const Weight &wb1 = wr1[b];
            const int d1 = dot8_i8(wb1.qs + sub, xb.qs + sub);
            acc1 = fmaf(float(wb1.d) * xd, float(d1), acc1);
        }
    }
    acc0 = sum32(acc0);
    acc1 = sum32(acc1);
    if (!lane) {
        out[row] = OutT(acc0);
        if (row + 1 < Height) out[row + 1] = OutT(acc1);
    }
}

static __device__ __forceinline__ int dot8_q4_i8(const uint8_t *q4, const int8_t *x) {
    int8_t u[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t p = q4[j];
        u[2 * j] = int8_t(int(p & 0xFu) - 8);
        u[2 * j + 1] = int8_t(int(p >> 4) - 8);
    }
    return dot8_i8(u, x);
}

static __global__ void quantize_q8_to_q4_0(const Weight *__restrict__ src, Q4_0 *__restrict__ dst, size_t total) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const Weight &w = src[i];
    int amax = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int a = w.qs[j] < 0 ? -int(w.qs[j]) : int(w.qs[j]);
        if (a > amax) amax = a;
    }
    Q4_0 out{};
    if (amax == 0) {
        out.d = _Float16(0.f);
#pragma unroll
        for (int j = 0; j < 16; ++j) out.qs[j] = 0x88u;
    } else {
        const float s = float(amax) / 7.f;
        const float inv = 7.f / float(amax);
        out.d = _Float16(float(w.d) * s);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int q0 = int(rintf(float(w.qs[2 * j]) * inv));
            int q1 = int(rintf(float(w.qs[2 * j + 1]) * inv));
            q0 = q0 < -8 ? -8 : (q0 > 7 ? 7 : q0);
            q1 = q1 < -8 ? -8 : (q1 > 7 ? 7 : q1);
            out.qs[j] = uint8_t((q0 + 8) | ((q1 + 8) << 4));
        }
    }
    dst[i] = out;
}

template<int Width, int Height>
static __global__ void q4_0_gemv_single(const Q4_0 *__restrict__ w, const Activation *__restrict__ x,
                                        float *__restrict__ out) {
    constexpr int blocks = Width / 32;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    if (row >= Height) return;
    const int lane = threadIdx.x & 31;
    const int sub_q4 = (lane & 3) * 4;
    const int sub_x = (lane & 3) * 8;
    const Q4_0 *wr0 = w + size_t(row) * blocks;
    const Q4_0 *wr1 = (row + 1 < Height) ? (wr0 + blocks) : wr0;
    float acc0 = 0.f, acc1 = 0.f;
    for (int b = lane >> 2; b < blocks; b += 8) {
        const Activation &xb = x[b];
        const float xd = float(xb.data.d);
        const Q4_0 &wb0 = wr0[b];
        acc0 = fmaf(float(wb0.d) * xd, float(dot8_q4_i8(wb0.qs + sub_q4, xb.qs + sub_x)), acc0);
        if (row + 1 < Height) {
            const Q4_0 &wb1 = wr1[b];
            acc1 = fmaf(float(wb1.d) * xd, float(dot8_q4_i8(wb1.qs + sub_q4, xb.qs + sub_x)), acc1);
        }
    }
    acc0 = sum32(acc0);
    acc1 = sum32(acc1);
    if (!lane) {
        out[row] = acc0;
        if (row + 1 < Height) out[row + 1] = acc1;
    }
}

// N-token batched GEMV (N=2 or 3): 2 rows/wave, reads each activation block ONCE across both rows for 2x MLP.
template<int Width, int Height, int N, typename OutT = float>
static __global__ void q8_gemv_n(const Weight *__restrict__ w, const Activation *__restrict__ x,
                                 OutT *__restrict__ out) {
    constexpr int blocks = Width / 32;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    if (row >= Height) return;
    const int lane = threadIdx.x & 31;
    const int sub = (lane & 3) * 8;
    const Weight *wr0 = w + size_t(row) * blocks;
    const Weight *wr1 = (row + 1 < Height) ? (wr0 + blocks) : wr0;
    float acc0[N]{}, acc1[N]{};
    for (int b = lane >> 2; b < blocks; b += 8) {
        const Weight &wb0 = wr0[b];
        const Weight &wb1 = wr1[b];
        const float wd0 = float(wb0.d);
        const float wd1 = float(wb1.d);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const Activation &at = x[size_t(t) * blocks + b];
            const float xd = float(at.data.d);
            acc0[t] = fmaf(wd0 * xd, float(dot8_i8(wb0.qs + sub, at.qs + sub)), acc0[t]);
            if (row + 1 < Height)
                acc1[t] = fmaf(wd1 * xd, float(dot8_i8(wb1.qs + sub, at.qs + sub)), acc1[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        acc0[t] = sum32(acc0[t]);
        if (row + 1 < Height) acc1[t] = sum32(acc1[t]);
    }
    if (!lane) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            out[size_t(t) * Height + row] = OutT(acc0[t]);
            if (row + 1 < Height) out[size_t(t) * Height + row + 1] = OutT(acc1[t]);
        }
    }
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
        const int d = dot8_i8(wb.qs + sub, xb.qs + sub);
        acc = fmaf(float(wb.d) * float(xb.data.d), float(d), acc);
    }
    acc = sum32(acc);
    if (!lane) out[size_t(t) * Height + row] = acc;
}

template<int Width, int Height>
static __global__ void q8_wmma_i8(const Weight *__restrict__ w, const Activation *__restrict__ x,
                                  float *__restrict__ out) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    constexpr int blocks = Width / 32;
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 16;
    if (row0 >= Height) return;
    const int t0 = blockIdx.y * 16;
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const int w_idx = min(row0 + r, Height - 1);
    const Weight *w_row = w + size_t(w_idx) * blocks;
    const Activation *x_tok = x + size_t(t0 + r) * blocks;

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
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (row0 + half + i < Height)
            out[size_t(t0 + r) * Height + (row0 + half + i)] = acc[i];
    }
}

template<int Width, int Height>
static __global__ void q8_wmma_i8_4t(const Weight *__restrict__ w, const Activation *__restrict__ x,
                                     float *__restrict__ out) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    constexpr int blocks = Width / 32;
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 16;
    if (row0 >= Height) return;
    const int t0 = blockIdx.y * 64;
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const int w_idx = min(row0 + r, Height - 1);
    const Weight *w_row = w + size_t(w_idx) * blocks;

    float acc[4][8]{};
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
        for (int k = 0; k < 4; ++k) {
            const Activation &xb = x[size_t(t0 + k * 16 + r) * blocks + b];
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
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + half + i < Height)
                out[size_t(t0 + k * 16 + r) * Height + (row0 + half + i)] = acc[k][i];
        }
    }
}

template<int Width, int Height>
static __global__ void q8_wmma_i8_8t(const Weight *__restrict__ w, const Activation *__restrict__ x,
                                     float *__restrict__ out) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    constexpr int blocks = Width / 32;
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 16;
    if (row0 >= Height) return;
    const int t0 = blockIdx.y * 128;
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const int w_idx = min(row0 + r, Height - 1);
    const Weight *w_row = w + size_t(w_idx) * blocks;

    float acc[8][8]{};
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
        for (int k = 0; k < 8; ++k) {
            const Activation &xb = x[size_t(t0 + k * 16 + r) * blocks + b];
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
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (row0 + half + i < Height)
                out[size_t(t0 + k * 16 + r) * Height + (row0 + half + i)] = acc[k][i];
        }
    }
}

template<int Width, int Height>
static inline void run_q8_f16(hipStream_t s, const Weight *w, const Activation *x, _Float16 *out, int n) {
    if (n == 1) {
        q8_gemv_single<Width, Height, _Float16><<<(Height + 15) / 16, 256, 0, s>>>(w, x, out);
    } else if (n == 2) {
        q8_gemv_n<Width, Height, 2, _Float16><<<(Height + 15) / 16, 256, 0, s>>>(w, x, out);
    } else {
        q8_gemv_n<Width, Height, 3, _Float16><<<(Height + 15) / 16, 256, 0, s>>>(w, x, out);
    }
    engine::hip::check(hipGetLastError());
}

template<int Width, int Height>
static inline void run_q8(hipStream_t s, const Weight *w, const Activation *x, float *out, int n) {
    if (n == 1) {
        q8_gemv_single<Width, Height><<<(Height + 15) / 16, 256, 0, s>>>(w, x, out);
    } else if (n == 2) {
        q8_gemv_n<Width, Height, 2><<<(Height + 15) / 16, 256, 0, s>>>(w, x, out);
    } else if (n == 3) {
        q8_gemv_n<Width, Height, 3><<<(Height + 15) / 16, 256, 0, s>>>(w, x, out);
    } else if (Height >= 512 && n % 128 == 0) {
        q8_wmma_i8_8t<Width, Height><<<dim3((Height + 63) / 64, n / 128), dim3(32, 4), 0, s>>>(w, x, out);
    } else if (n % 64 == 0) {
        q8_wmma_i8_4t<Width, Height><<<dim3((Height + 63) / 64, n / 64), dim3(32, 4), 0, s>>>(w, x, out);
    } else if (n % 16 == 0) {
        q8_wmma_i8<Width, Height><<<dim3((Height + 63) / 64, n / 16), dim3(32, 4), 0, s>>>(w, x, out);
    } else {
        q8_gemv_batch<Width, Height><<<dim3((Height + 7) / 8, n), 256, 0, s>>>(w, x, out);
    }
    engine::hip::check(hipGetLastError());
}

// ---------------- MoE Routing (Sigmoid + Bias, Top-10, Scale 3.16) ----------------

static __global__ void router_gemv(const float *__restrict__ x, const float *__restrict__ gate,
                                   float *__restrict__ logits) {
    const int e = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float *w = gate + size_t(e) * n_embd;
    const float *xt = x + size_t(t) * n_embd;
    float v = 0.f;
    for (int i = tid; i < n_embd; i += 256) v = fmaf(w[i], xt[i], v);
    __shared__ float waves[8];
    v = sum32(v);
    if (!(tid & 31)) waves[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        v = sum32(tid < 8 ? waves[tid] : 0.f);
        if (!tid) logits[size_t(t) * n_experts + e] = v;
    }
}

// Multi-token router GEMV (N=1..3): reads FP32 gate_inp ONCE for all N tokens via float4 loads.
template<int N>
static __global__ void router_gemv_n(const float *__restrict__ x, const float *__restrict__ gate,
                                     float *__restrict__ logits) {
    const int e = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    const float4 *w = reinterpret_cast<const float4 *>(gate + size_t(e) * n_embd);
    const float4 *x0 = reinterpret_cast<const float4 *>(x);
    const float4 *x1 = reinterpret_cast<const float4 *>(x + n_embd);
    const float4 *x2 = reinterpret_cast<const float4 *>(x + 2 * n_embd);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    for (int i = lane; i < n_embd / 4; i += 32) {
        const float4 wv = w[i];
        const float4 v0 = x0[i];
        a0 = fmaf(wv.x, v0.x, fmaf(wv.y, v0.y, fmaf(wv.z, v0.z, fmaf(wv.w, v0.w, a0))));
        if constexpr (N >= 2) {
            const float4 v1 = x1[i];
            a1 = fmaf(wv.x, v1.x, fmaf(wv.y, v1.y, fmaf(wv.z, v1.z, fmaf(wv.w, v1.w, a1))));
        }
        if constexpr (N >= 3) {
            const float4 v2 = x2[i];
            a2 = fmaf(wv.x, v2.x, fmaf(wv.y, v2.y, fmaf(wv.z, v2.z, fmaf(wv.w, v2.w, a2))));
        }
    }
    a0 = sum32(a0);
    if constexpr (N >= 2) a1 = sum32(a1);
    if constexpr (N >= 3) a2 = sum32(a2);
    if (!lane) {
        logits[e] = a0;
        if constexpr (N >= 2) logits[n_experts + e] = a1;
        if constexpr (N >= 3) logits[2 * n_experts + e] = a2;
    }
}

static __global__ void router_wmma(const float *__restrict__ x, const float *__restrict__ gate,
                                   float *__restrict__ logits) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int e0 = (blockIdx.x * 4 + threadIdx.y) * 16;
    const int t0 = blockIdx.y * 16;
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const float *w_row = gate + size_t(e0 + r) * n_embd;
    const float *x_tok = x + size_t(t0 + r) * n_embd;
    Float8 acc{};
    for (int k = 0; k < n_embd; k += 16) {
        Float8 wf, xf;
        __builtin_memcpy(&wf, w_row + k + half, sizeof(Float8));
        __builtin_memcpy(&xf, x_tok + k + half, sizeof(Float8));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
            __builtin_convertvector(wf, Half8), __builtin_convertvector(xf, Half8), acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        logits[size_t(t0 + r) * n_experts + (e0 + half + i)] = acc[i];
}

// 1 wave per token selects top-10 from 512 experts (16 per lane).
static __global__ void route_top10(const float *__restrict__ logits, const float *__restrict__ bias,
                                   int *__restrict__ ids, float *__restrict__ weights) {
    const int t = blockIdx.x, lane = threadIdx.x;
    float p[16], sc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + 32 * j;
        p[j] = 1.f / (1.f + expf(-logits[size_t(t) * n_experts + e]));
        sc[j] = p[j] + bias[e];
    }
    float sel_p = 0.f, total_p = 0.f;
    for (int rank = 0; rank < n_active; ++rank) {
        int best_id = lane;
        float best_sc = sc[0], best_p = p[0];
#pragma unroll
        for (int j = 1; j < 16; ++j) {
            if (sc[j] > best_sc) {
                best_sc = sc[j];
                best_p = p[j];
                best_id = lane + 32 * j;
            }
        }
#pragma unroll
        for (int step = 16; step; step /= 2) {
            const int oid = __shfl_xor(best_id, step, 32);
            const float osc = __shfl_xor(best_sc, step, 32);
            const float op = __shfl_xor(best_p, step, 32);
            if (osc > best_sc || (osc == best_sc && oid < best_id)) {
                best_id = oid;
                best_sc = osc;
                best_p = op;
            }
        }
        if (lane == rank) {
            ids[t * n_active + rank] = best_id;
            sel_p = best_p;
        }
        if ((best_id & 31) == lane) {
            total_p += best_p;
            sc[best_id >> 5] = -INFINITY;
        }
    }
    const float denom = fmaxf(sum32(total_p), 0x1p-14f);
    if (lane < n_active) weights[t * n_active + lane] = (sel_p / denom) * 3.16f;
}

// ---------------- MXFP4 Expert Kernels (768 -> 4096 -> 768) ----------------

static __device__ __forceinline__ int mxfp4_block_dot(const MXFP4 &w, const Activation &x) {
    uint64_t p0, p1;
    __builtin_memcpy(&p0, w.pairs, 8);
    __builtin_memcpy(&p1, w.pairs + 8, 8);
    int8_t wlo[16], whi[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t q0 = uint8_t(p0 >> (j * 8));
        const uint8_t q1 = uint8_t(p1 >> (j * 8));
        wlo[j] = e2m1_twice(q0 & 15u);
        whi[j] = e2m1_twice(q0 >> 4);
        wlo[8 + j] = e2m1_twice(q1 & 15u);
        whi[8 + j] = e2m1_twice(q1 >> 4);
    }
    return dot8_i8(wlo, x.qs) + dot8_i8(wlo + 8, x.qs + 8) +
           dot8_i8(whi, x.qs + 16) + dot8_i8(whi + 8, x.qs + 24);
}

// Fused res = a + b -> RMSNorm + pack Q8_0 (eliminates D2D copy + add_vec + rms_norm_pack in MtpHead).
static __global__ void add_copy_rms_norm_pack(const float *__restrict__ a, const float *__restrict__ b,
                                              float *__restrict__ res, const float *__restrict__ gamma,
                                              float *__restrict__ out, Activation *__restrict__ packed) {
    const int tid = threadIdx.x;
    float rv[n_embd / 256], sq = 0.f;
#pragma unroll
    for (int i = 0; i < n_embd / 256; ++i) {
        const int d = i * 256 + tid;
        const float v = a[d] + b[d];
        res[d] = v;
        rv[i] = v;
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
#pragma unroll
    for (int i = 0; i < n_embd / 256; ++i) {
        const int d = i * 256 + tid;
        const float v = rv[i] * inv * gamma[d];
        if (out) out[d] = v;
        pack_lane(v, packed, d);
    }
}

// Fused res += u0 + u1 -> RMSNorm + pack Q8_0 (eliminates 2x add_vec + rms_norm_pack in MtpHead).
static __global__ void add3_rms_norm_pack(float *__restrict__ res, const float *__restrict__ u0,
                                          const float *__restrict__ u1, const float *__restrict__ gamma,
                                          Activation *__restrict__ packed) {
    const int tid = threadIdx.x;
    float rv[n_embd / 256], sq = 0.f;
#pragma unroll
    for (int i = 0; i < n_embd / 256; ++i) {
        const int d = i * 256 + tid;
        const float v = res[d] + u0[d] + u1[d];
        res[d] = v;
        rv[i] = v;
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
#pragma unroll
    for (int i = 0; i < n_embd / 256; ++i) {
        const int d = i * 256 + tid;
        pack_lane(rv[i] * inv * gamma[d], packed, d);
    }
}

// Fused N=1 MXFP4 Up GEMV + capped ReLU^2 + Q8_0 pack (eliminates FP32 moe_mid round-trip in MtpHead).
// Grid: dim3(moe_inner / 32, n_active), Block: dim3(32, 8).
static __global__ void mxfp4_expert_single_up_q8(const int *__restrict__ ids, const MXFP4 *__restrict__ w,
                                                 const Activation *__restrict__ x, Activation *__restrict__ out_q) {
    constexpr int blocks = moe_latent / 32; // 24
    constexpr size_t exp_blocks = size_t(moe_inner) * blocks;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x, wave = threadIdx.y;
    const int expert = ids[slot];
    const Activation *xt = x + size_t(slot / n_active) * blocks;
    __shared__ float sm[32];
    const int base_row = blockIdx.x * 32 + wave * 4;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const MXFP4 *wr = w + size_t(expert) * exp_blocks + size_t(base_row + r) * blocks;
        float acc = 0.f;
        if (lane < blocks) {
            const MXFP4 &wb = wr[lane];
            const Activation &xb = xt[lane];
            acc = mxfp4_half_scale(wb.exponent) * float(xb.data.d) * float(mxfp4_block_dot(wb, xb));
        }
        acc = sum32(acc);
        if (!lane) sm[wave * 4 + r] = activate_capped_relu2(acc);
    }
    __syncthreads();
    if (wave == 0) {
        const float v = sm[lane];
        float amax = fabsf(v);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
        const float d = amax / 127.f;
        const float inv = amax > 0.f ? 127.f / amax : 0.f;
        Activation &dst = out_q[size_t(slot) * (moe_inner / 32) + blockIdx.x];
        if (!lane) dst.data.d = _Float16(d);
        dst.qs[lane] = int8_t(__float2int_rn(v * inv));
    }
}

// 2-row-per-wave N=1 MXFP4 Down GEMV (reuses x across 2 rows for 2x MLP in MtpHead).
// Grid: dim3(moe_latent / 8, n_active), Block: dim3(32, 4).
static __global__ void mxfp4_expert_single_down2(const int *__restrict__ ids, const MXFP4 *__restrict__ w,
                                                 const Activation *__restrict__ x, float *__restrict__ out) {
    constexpr int blocks = moe_inner / 32; // 128
    constexpr size_t exp_blocks = size_t(moe_latent) * blocks;
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 2;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x;
    const int expert = ids[slot];
    const MXFP4 *wr0 = w + size_t(expert) * exp_blocks + size_t(row0) * blocks;
    const MXFP4 *wr1 = wr0 + blocks;
    const Activation *xt = x + size_t(slot) * blocks;
    float a0 = 0.f, a1 = 0.f;
    for (int b = lane; b < blocks; b += 32) {
        const Activation &xb = xt[b];
        const float xd = float(xb.data.d);
        const MXFP4 &wb0 = wr0[b];
        const MXFP4 &wb1 = wr1[b];
        a0 = fmaf(mxfp4_half_scale(wb0.exponent) * xd, float(mxfp4_block_dot(wb0, xb)), a0);
        a1 = fmaf(mxfp4_half_scale(wb1.exponent) * xd, float(mxfp4_block_dot(wb1, xb)), a1);
    }
    a0 = sum32(a0);
    a1 = sum32(a1);
    if (!lane) {
        out[size_t(slot) * moe_latent + row0] = a0;
        out[size_t(slot) * moe_latent + row0 + 1] = a1;
    }
}

// Decode (N=1..small): 1 wave per output row, 1 block-y per routed slot (t*10 + rank).
template<bool Up>
static __global__ void mxfp4_expert_single(const int *__restrict__ ids, const MXFP4 *__restrict__ w,
                                           const Activation *__restrict__ x, float *__restrict__ out) {
    constexpr int in_dim = Up ? moe_latent : moe_inner;
    constexpr int out_dim = Up ? moe_inner : moe_latent;
    constexpr int blocks = in_dim / 32; // 24 for Up, 128 for Down
    constexpr size_t exp_blocks = size_t(out_dim) * blocks;

    const int row = blockIdx.x * 4 + threadIdx.y;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x;
    const int expert = ids[slot];
    const int tok = slot / n_active;
    const MXFP4 *wr = w + size_t(expert) * exp_blocks + size_t(row) * blocks;
    const Activation *xt = x + size_t(Up ? tok : slot) * blocks;

    float acc = 0.f;
    for (int b = lane; b < blocks; b += 32) {
        const MXFP4 &wb = wr[b];
        const Activation &xb = xt[b];
        const int d = mxfp4_block_dot(wb, xb);
        acc = fmaf(mxfp4_half_scale(wb.exponent) * float(xb.data.d), float(d), acc);
    }
    acc = sum32(acc);
    if (!lane) {
        if constexpr (Up) acc = activate_capped_relu2(acc);
        out[size_t(slot) * out_dim + row] = acc;
    }
}

// Deduplicate routed experts across small decode batches (n = 2 or 3, up to 30 slots).
// Reuses counts[0..29] for slot counts, members[0..29] for unique expert IDs,
// and members[32..32+90] for up to 3 slot indices per unique expert.
static __global__ void prepare_moe_dedup(const int *__restrict__ ids, int total_slots,
                                         int *__restrict__ dedup_cnt, int *__restrict__ dedup_buf) {
    if (threadIdx.x != 0) return;
    int *exps = dedup_buf;
    int *slots = dedup_buf + 32;
    int uniq = 0;
    for (int s = 0; s < total_slots; ++s) {
        const int e = ids[s];
        int found = -1;
        for (int u = 0; u < uniq; ++u) {
            if (exps[u] == e) { found = u; break; }
        }
        if (found < 0) {
            exps[uniq] = e;
            dedup_cnt[uniq] = 1;
            slots[uniq * 3] = s;
            ++uniq;
        } else {
            const int c = dedup_cnt[found];
            slots[found * 3 + c] = s;
            dedup_cnt[found] = c + 1;
        }
    }
    for (int u = uniq; u < total_slots; ++u) dedup_cnt[u] = 0;
}

// Decode (N=2..3) deduplicated MXFP4 expert GEMV: reads each unique expert weight ONCE!
template<bool Up>
static __global__ void mxfp4_expert_dedup(const int *__restrict__ dedup_cnt, const int *__restrict__ dedup_buf,
                                          const MXFP4 *__restrict__ w, const Activation *__restrict__ x,
                                          float *__restrict__ out) {
    constexpr int in_dim = Up ? moe_latent : moe_inner;
    constexpr int out_dim = Up ? moe_inner : moe_latent;
    constexpr int blocks = in_dim / 32;
    constexpr size_t exp_blocks = size_t(out_dim) * blocks;

    const int u = blockIdx.y;
    const int m = dedup_cnt[u];
    if (!m) return;

    const int row = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    const int expert = dedup_buf[u];
    const int *s_ptr = dedup_buf + 32 + u * 3;
    const int s0 = s_ptr[0];
    const int s1 = m > 1 ? s_ptr[1] : s0;
    const int s2 = m > 2 ? s_ptr[2] : s0;

    const MXFP4 *wr = w + size_t(expert) * exp_blocks + size_t(row) * blocks;
    const Activation *x0 = x + size_t(Up ? (s0 / n_active) : s0) * blocks;
    const Activation *x1 = x + size_t(Up ? (s1 / n_active) : s1) * blocks;
    const Activation *x2 = x + size_t(Up ? (s2 / n_active) : s2) * blocks;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    for (int b = lane; b < blocks; b += 32) {
        const MXFP4 &wb = wr[b];
        const float wd = mxfp4_half_scale(wb.exponent);
        uint64_t p0, p1;
        __builtin_memcpy(&p0, wb.pairs, 8);
        __builtin_memcpy(&p1, wb.pairs + 8, 8);
        int8_t wlo[16], whi[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t q0 = uint8_t(p0 >> (j * 8));
            const uint8_t q1 = uint8_t(p1 >> (j * 8));
            wlo[j] = e2m1_twice(q0 & 15u);
            whi[j] = e2m1_twice(q0 >> 4);
            wlo[8 + j] = e2m1_twice(q1 & 15u);
            whi[8 + j] = e2m1_twice(q1 >> 4);
        }
        auto dot_x = [&](const Activation &xb) -> int {
            return dot8_i8(wlo, xb.qs) + dot8_i8(wlo + 8, xb.qs + 8) +
                   dot8_i8(whi, xb.qs + 16) + dot8_i8(whi + 8, xb.qs + 24);
        };
        const Activation &b0 = x0[b];
        a0 = fmaf(wd * float(b0.data.d), float(dot_x(b0)), a0);
        if (m > 1) {
            const Activation &b1 = x1[b];
            a1 = fmaf(wd * float(b1.data.d), float(dot_x(b1)), a1);
            if (m > 2) {
                const Activation &b2 = x2[b];
                a2 = fmaf(wd * float(b2.data.d), float(dot_x(b2)), a2);
            }
        }
    }
    a0 = sum32(a0);
    if (m > 1) a1 = sum32(a1);
    if (m > 2) a2 = sum32(a2);
    if (!lane) {
        if constexpr (Up) {
            a0 = activate_capped_relu2(a0);
            if (m > 1) a1 = activate_capped_relu2(a1);
            if (m > 2) a2 = activate_capped_relu2(a2);
        }
        out[size_t(s0) * out_dim + row] = a0;
        if (m > 1) out[size_t(s1) * out_dim + row] = a1;
        if (m > 2) out[size_t(s2) * out_dim + row] = a2;
    }
}

// Prefill MoE grouping: 1 block per expert (512 blocks), 512 threads/block (up to max_batch=512).
static __global__ void prepare_moe_wide(const int *__restrict__ ids, int count,
                                        int *__restrict__ counts, int *__restrict__ members) {
    const int e = blockIdx.x, tid = threadIdx.x;
    int member = -1;
    if (tid < count) {
        for (int r = 0; r < n_active; ++r)
            if (ids[tid * n_active + r] == e) member = tid * n_active + r;
    }
    const int wave = tid >> 5, lane = tid & 31;
    const unsigned mask = __ballot(member >= 0);
    const int wcount = __popc(mask);
    const int loff = __popc(mask & ((1u << lane) - 1u));
    __shared__ int wtot[16];
    if (!lane) wtot[wave] = wcount;
    __syncthreads();
    int base = 0;
    for (int w = 0; w < wave; ++w) base += wtot[w];
    if (member >= 0) members[size_t(e) * max_batch + base + loff] = member;
    if (!tid) {
        int tot = 0;
        for (int w = 0; w < 16; ++w) tot += wtot[w];
        counts[e] = tot;
    }
}

// Prefill MXFP4 INT8 WMMA: 16 rows x 16 tokens per wave, exact integer dot product!
template<bool Up>
static __global__ void mxfp4_expert_wmma(const int *__restrict__ counts, const int *__restrict__ members,
                                         const MXFP4 *__restrict__ w, const Activation *__restrict__ x,
                                         float *__restrict__ out) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    constexpr int in_dim = Up ? moe_latent : moe_inner;
    constexpr int out_dim = Up ? moe_inner : moe_latent;
    constexpr int blocks = in_dim / 32;
    constexpr size_t exp_blocks = size_t(out_dim) * blocks;

    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 16;
    const int e = blockIdx.y;
    const int total = counts[e];
    if (!total) return;

    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const MXFP4 *w_row = w + size_t(e) * exp_blocks + size_t(row0 + r) * blocks;
    const int *m = members + size_t(e) * max_batch;

    for (int off = 0; off < total; off += 16) {
        const int n = min(16, total - off);
        const int m_r = m[off + min(r, n - 1)];
        const int tok_r = m_r / n_active;
        const Activation *x_tok = x + size_t(Up ? tok_r : m_r) * blocks;

        float acc[8]{};
        for (int b = 0; b < blocks; ++b) {
            const MXFP4 &wb = w_row[b];
            const Activation &xb = x_tok[b];
            Int8x8 a0, a1, b0, b1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t p = wb.pairs[half + j];
                a0[j] = e2m1_twice(p & 15u);
                a1[j] = e2m1_twice(p >> 4);
            }
            __builtin_memcpy(&b0, xb.qs + half, 8);
            __builtin_memcpy(&b1, xb.qs + 16 + half, 8);
            Int32x8 dot{};
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, dot, false);
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, dot, false);
            const float wd = mxfp4_half_scale(wb.exponent);
            const float xd = float(xb.data.d);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[i] = fmaf(__shfl(wd, half + i, 32) * xd, float(dot[i]), acc[i]);
        }
        if (r < n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = acc[i];
                if constexpr (Up) v = activate_capped_relu2(v);
                out[size_t(m_r) * out_dim + (row0 + half + i)] = v;
            }
        }
    }
}

// Weighted sum of 10 active experts + routed RMSNorm (768) + pack Q8_0.
static __global__ void moe_combine_norm_pack(const float *__restrict__ down, const float *__restrict__ weights,
                                             const float *__restrict__ gamma, Activation *__restrict__ out_q) {
    const int t = blockIdx.x, tid = threadIdx.x; // 256 threads -> 3 elements each (3 * 256 = 768)
    float vals[3];
    float sq = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int d = k * 256 + tid;
        float s = 0.f;
        for (int r = 0; r < n_active; ++r)
            s = fmaf(down[size_t(t * n_active + r) * moe_latent + d], weights[t * n_active + r], s);
        vals[k] = s;
        sq = fmaf(s, s, sq);
    }
    __shared__ float waves[8];
    sq = sum32(sq);
    if (!(tid & 31)) waves[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float tot = sum32(tid < 8 ? waves[tid] : 0.f);
        if (!tid) waves[0] = rsqrtf(tot / float(moe_latent) + rms_eps);
    }
    __syncthreads();
    const float inv = waves[0];
    Activation *dst = out_q + size_t(t) * (moe_latent / 32);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int d = k * 256 + tid;
        pack_lane(vals[k] * inv * gamma[d], dst, d);
    }
}

// ---------------- 3-Householder Gated DeltaNet (SSM) ----------------

// Concat q (3072), k (9216), v (4608) -> conv1d (width 4) -> SiLU, updating conv_buf[3][16896].
// If snap_buf != nullptr and count == 2, saves conv_buf after t==0 for speculative rollback.
static __global__ void gdp_conv_silu(const float *__restrict__ q_in, const float *__restrict__ k_in,
                                     const float *__restrict__ v_in, const float *__restrict__ conv_w,
                                     float *__restrict__ conv_buf, float *__restrict__ snap_buf,
                                     float *__restrict__ mixed, int count) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= ssm_channels) return;
    constexpr int q_dim = ssm_heads * ssm_d_state;           // 3072
    constexpr int k_dim = ssm_heads * ssm_d_state * ssm_r;   // 9216
    constexpr int v_dim = ssm_heads * ssm_v_dim * ssm_r;     // 4608
    const float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1],
                w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float b0 = conv_buf[0 * ssm_channels + c];
    float b1 = conv_buf[1 * ssm_channels + c];
    float b2 = conv_buf[2 * ssm_channels + c];
    for (int t = 0; t < count; ++t) {
        float x;
        if (c < q_dim) x = q_in[size_t(t) * q_dim + c];
        else if (c < q_dim + k_dim) x = k_in[size_t(t) * k_dim + (c - q_dim)];
        else x = v_in[size_t(t) * v_dim + (c - q_dim - k_dim)];
        const float acc = b0 * w0 + b1 * w1 + b2 * w2 + x * w3;
        mixed[size_t(t) * ssm_channels + c] = acc / (1.f + expf(-acc));
        b0 = b1;
        b1 = b2;
        b2 = x;
        if (snap_buf && t < 2) {
            float *dst = snap_buf + size_t(t) * 3 * ssm_channels;
            dst[0 * ssm_channels + c] = b0;
            dst[1 * ssm_channels + c] = b1;
            dst[2 * ssm_channels + c] = b2;
        }
    }
    conv_buf[0 * ssm_channels + c] = b0;
    conv_buf[1 * ssm_channels + c] = b1;
    conv_buf[2 * ssm_channels + c] = b2;
}

// L2-normalize q (1*24*128) and k (3*24*128) in-place inside mixed[t][16896].
static __global__ void gdp_l2_norm(float *__restrict__ mixed) {
    const int blk = blockIdx.x; // 0 .. (1 + ssm_r) * ssm_heads - 1 = 95
    const int t = blockIdx.y;
    const int lane = threadIdx.x; // 32 threads, 4 elements each
    float *vec = mixed + size_t(t) * ssm_channels + size_t(blk) * ssm_d_state;
    float a[4];
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] = vec[lane * 4 + i];
        sq = fmaf(a[i], a[i], sq);
    }
    const float inv = rsqrtf(sum32(sq) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) vec[lane * 4 + i] = a[i] * inv;
}

// 3-Householder Gated DeltaNet recurrence on S[24][64][128] (no v-padding!).
// If snap_state != nullptr and count == 2, saves state after t==0 for speculative rollback.
static __global__ void gdp_recur(const float *__restrict__ mixed, const float *__restrict__ alpha,
                                 const float *__restrict__ dt_bias, const float *__restrict__ ssm_a,
                                 const float *__restrict__ beta_raw, float *__restrict__ state,
                                 float *__restrict__ snap_state, float *__restrict__ out, int count) {
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int col = blockIdx.x * 16 + (tid >> 3); // 0..63
    const int lane = tid & 7;                     // 0..7
    const int base = (h * ssm_v_dim + col) * ssm_d_state + lane;
    float st[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) st[r] = state[base + 8 * r];

    const float dtb = dt_bias[h];
    const float a_val = ssm_a[h];
    constexpr float q_scale = 0x1.6a09e6p-4f; // 1 / sqrt(128)
    __shared__ float sq[ssm_d_state], sk[ssm_r][ssm_d_state];

    for (int t = 0; t < count; ++t) {
        const float *mt = mixed + size_t(t) * ssm_channels;
        sq[tid] = mt[h * ssm_d_state + tid];
#pragma unroll
        for (int m = 0; m < ssm_r; ++m) {
            sk[m][tid] = mt[(ssm_heads + m * ssm_heads + h) * ssm_d_state + tid];
        }
        __syncthreads();

        const float a_in = alpha[size_t(t) * ssm_heads + h] + dtb;
        const float sp = a_in > 20.f ? a_in : log1pf(expf(a_in));
        const float decay0 = expf(sp * a_val);

#pragma unroll
        for (int m = 0; m < ssm_r; ++m) {
            const float *k = sk[m] + lane;
            const float v = mt[ssm_heads * ssm_d_state * (1 + ssm_r) + (m * ssm_heads + h) * ssm_v_dim + col];
            const float beta = 1.f / (1.f + expf(-beta_raw[size_t(t) * (ssm_heads * ssm_r) + m * ssm_heads + h]));
            const float decay = (m == 0) ? decay0 : 1.f;
            float proj = 0.f;
#pragma unroll
            for (int r = 0; r < 16; ++r) proj = fmaf(st[r], k[8 * r], proj);
            const float delta = fmaf(-decay, sum8(proj), v) * beta;
            float y = 0.f;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                st[r] = fmaf(decay, st[r], k[8 * r] * delta);
                if (m == ssm_r - 1) y = fmaf(st[r], sq[lane + 8 * r], y);
            }
            if (m == ssm_r - 1) {
                const float sum = sum8(y);
                if (!lane) out[size_t(t) * ssm_inner + h * ssm_v_dim + col] = sum * q_scale;
            }
        }
        if (snap_state && t < 2) {
            constexpr size_t st_stride = size_t(ssm_heads) * ssm_v_dim * ssm_d_state;
            float *dst = snap_state + size_t(t) * st_stride;
#pragma unroll
            for (int r = 0; r < 16; ++r) dst[base + 8 * r] = st[r];
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) state[base + 8 * r] = st[r];
}

// out * silu(gate) -> per-head RMSNorm (64) -> * ssm_norm -> pack Q8_0.
static __global__ void gdp_gate_norm_pack(const float *__restrict__ core, const float *__restrict__ gate,
                                          const float *__restrict__ norm_w, Activation *__restrict__ out_q) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; // 64 threads = 2 waves = 1 head
    const int idx = h * ssm_v_dim + tid;
    const float g = gate[size_t(t) * ssm_inner + idx];
    const float v = core[size_t(t) * ssm_inner + idx] * (g / (1.f + expf(-g)));
    __shared__ float ws[2];
    const float s = sum32(v * v);
    if (!(tid & 31)) ws[tid >> 5] = s;
    __syncthreads();
    const float inv = rsqrtf((ws[0] + ws[1]) / float(ssm_v_dim) + rms_eps);
    const float y = v * inv * norm_w[idx];
    pack_lane(y, out_q + size_t(t) * (ssm_inner / 32), idx);
}

// ---------------- NoPE MQA Attention + Lightning Indexer ----------------

static __global__ void kv_append_f16(const float *__restrict__ k_in, const float *__restrict__ v_in,
                                     _Float16 *__restrict__ k_cache, _Float16 *__restrict__ v_cache,
                                     const Position *pos) {
    const int t = blockIdx.x, d = threadIdx.x; // 256 threads
    const int p = pos->start + t;
    k_cache[size_t(p) * attn_head_dim + d] = _Float16(k_in[size_t(t) * attn_head_dim + d]);
    v_cache[size_t(p) * attn_head_dim + d] = _Float16(v_in[size_t(t) * attn_head_dim + d]);
}

static __global__ void idx_k_ln_append(const float *__restrict__ raw, const float *__restrict__ w,
                                       const float *__restrict__ b, _Float16 *__restrict__ cache,
                                       const Position *pos) {
    const int t = blockIdx.x, tid = threadIdx.x; // 128 threads = 4 waves
    const float x = raw[size_t(t) * idx_dim + tid];
    __shared__ float ws[4];
    float s = sum32(x);
    if (!(tid & 31)) ws[tid >> 5] = s;
    __syncthreads();
    const float mean = (ws[0] + ws[1] + ws[2] + ws[3]) / float(idx_dim);
    const float diff = x - mean;
    float v = sum32(diff * diff);
    if (!(tid & 31)) ws[tid >> 5] = v;
    __syncthreads();
    const float inv = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / float(idx_dim) + ln_eps);
    const int p = pos->start + t;
    cache[size_t(p) * idx_dim + tid] = _Float16(diff * inv * w[tid] + b[tid]);
}

static __global__ void idx_q_ln_pack(const float *__restrict__ x, const float *__restrict__ w,
                                     const float *__restrict__ b, Activation *__restrict__ out_q) {
    const int t = blockIdx.x, tid = threadIdx.x; // 256 threads
    const float *xt = x + size_t(t) * n_embd;
    __shared__ float ws[8];
    float sum = 0.f;
    for (int d = tid; d < n_embd; d += 256) sum += xt[d];
    sum = sum32(sum);
    if (!(tid & 31)) ws[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float tot = sum32(tid < 8 ? ws[tid] : 0.f);
        if (!tid) ws[0] = tot / float(n_embd);
    }
    __syncthreads();
    const float mean = ws[0];
    float var = 0.f;
    for (int d = tid; d < n_embd; d += 256) {
        const float df = xt[d] - mean;
        var = fmaf(df, df, var);
    }
    var = sum32(var);
    if (!(tid & 31)) ws[tid >> 5] = var;
    __syncthreads();
    if (tid < 32) {
        float tot = sum32(tid < 8 ? ws[tid] : 0.f);
        if (!tid) ws[0] = rsqrtf(tot / float(n_embd) + ln_eps);
    }
    __syncthreads();
    const float inv = ws[0];
    Activation *dst = out_q + size_t(t) * (n_embd / 32);
    for (int d = tid; d < n_embd; d += 256)
        pack_lane((xt[d] - mean) * inv * w[d] + b[d], dst, d);
}

// BF16 indexer_proj [4, 3072] * x[t] * (1 / sqrt(512)) -> w_idx[t][4].
static __global__ void idx_proj_weights(const float *__restrict__ x, const uint16_t *__restrict__ proj_bf16,
                                        float *__restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; // 256 threads
    const uint16_t *wr = proj_bf16 + size_t(h) * n_embd;
    const float *xt = x + size_t(t) * n_embd;
    float acc = 0.f;
    for (int d = tid; d < n_embd; d += 256) acc = fmaf(bf16_to_f32(wr[d]), xt[d], acc);
    __shared__ float ws[8];
    acc = sum32(acc);
    if (!(tid & 31)) ws[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float tot = sum32(tid < 8 ? ws[tid] : 0.f);
        if (!tid) out[size_t(t) * idx_heads + h] = tot * 0x1.6a09e6p-5f; // 1 / sqrt(512)
    }
}

// Lightning Indexer scores: single-token / small batch.
static __global__ void idx_scores_batch(const float *__restrict__ q, const float *__restrict__ w_idx,
                                        const _Float16 *__restrict__ k_cache, const Position *pos,
                                        float *__restrict__ scores) {
    const int t = blockIdx.x, lane = threadIdx.x & 31;
    const int vis = pos->start + t + 1;
    if (vis <= idx_top_k) return;
    const int first = blockIdx.y * 64 + (threadIdx.x >> 5);
    if (first >= vis) return;
    float qv[4][4], wv[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        wv[h] = w_idx[size_t(t) * 4 + h];
        __builtin_memcpy(qv[h], q + size_t(t * 4 + h) * idx_dim + lane * 4, 16);
    }
    for (int ik = first; ik < first + 64 && ik < vis; ik += 8) {
        _Float16 kv[4];
        __builtin_memcpy(kv, k_cache + size_t(ik) * idx_dim + lane * 4, 8);
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) dot = fmaf(qv[h][i], float(kv[i]), dot);
            dot = sum32(dot);
            sc = fmaf(fmaxf(dot, 0.f), wv[h], sc);
        }
        if (!lane) scores[size_t(t) * max_context + ik] = sc;
    }
}

// Lightning Indexer scores: 4-tile (64 queries) x 16 keys FP16 WMMA (4x lower idx_k_cache traffic).
static __global__ void idx_scores_wmma_4t(const float *__restrict__ q, const float *__restrict__ w_idx,
                                          const _Float16 *__restrict__ k_cache, const Position *pos,
                                          float *__restrict__ scores, int t_off = 0) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int lt0 = blockIdx.x * 64;
    const int t0 = t_off + lt0;
    const int k0 = (blockIdx.y * 4 + threadIdx.y) * 16;
    const int max_vis = pos->start + t0 + 64;
    if (max_vis <= idx_top_k || k0 >= max_vis) return;
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const int k_idx = min(k0 + r, max_vis - 1);
    Half8 key[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) __builtin_memcpy(&key[k], k_cache + size_t(k_idx) * idx_dim + k * 16 + half, sizeof(Half8));
    float acc[4][8]{};
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int qt = 0; qt < 4; ++qt) {
            const int tr = t0 + qt * 16 + r;
            const float wv = w_idx[size_t(tr) * 4 + h];
            Float8 dot{};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                Float8 qf;
                __builtin_memcpy(&qf, q + size_t(tr * 4 + h) * idx_dim + k * 16 + half, sizeof(Float8));
                dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key[k], __builtin_convertvector(qf, Half8), dot);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[qt][i] = fmaf(fmaxf(dot[i], 0.f), wv, acc[qt][i]);
        }
    }
#pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
        const int tr = t0 + qt * 16 + r;
        const int vis = pos->start + tr + 1;
        if (vis > idx_top_k) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ik = k0 + half + i;
                if (ik < vis) scores[size_t(lt0 + qt * 16 + r) * max_context + ik] = acc[qt][i];
            }
        }
    }
}

// Lightning Indexer scores: 16 queries x 16 keys FP16 WMMA for prefill.
static __global__ void idx_scores_wmma(const float *__restrict__ q, const float *__restrict__ w_idx,
                                       const _Float16 *__restrict__ k_cache, const Position *pos,
                                       float *__restrict__ scores, int t_off = 0) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int lt0 = blockIdx.x * 16;
    const int t0 = t_off + lt0;
    const int k0 = (blockIdx.y * 4 + threadIdx.y) * 16;
    const int max_vis = pos->start + t0 + 16;
    if (max_vis <= idx_top_k || k0 >= max_vis) return;
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const int k_idx = min(k0 + r, max_vis - 1);
    Half8 key[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) __builtin_memcpy(&key[k], k_cache + size_t(k_idx) * idx_dim + k * 16 + half, sizeof(Half8));
    float acc[8]{};
    for (int h = 0; h < 4; ++h) {
        const float wv = w_idx[size_t(t0 + r) * 4 + h];
        Float8 dot{};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            Float8 qf;
            __builtin_memcpy(&qf, q + size_t((t0 + r) * 4 + h) * idx_dim + k * 16 + half, sizeof(Float8));
            dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key[k], __builtin_convertvector(qf, Half8), dot);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(fmaxf(dot[i], 0.f), wv, acc[i]);
    }
    const int vis = pos->start + t0 + r + 1;
    if (vis > idx_top_k) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ik = k0 + half + i;
            if (ik < vis) scores[size_t(lt0 + r) * max_context + ik] = acc[i];
        }
    }
}

static __device__ __forceinline__ unsigned score_key(float value) {
    const unsigned bits = value == 0.f ? 0u : __float_as_uint(value);
    return (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
}

// Radix histogram top-2048 selection over up to 262,144 scores (1 block of 1024 threads per token).
static __global__ __launch_bounds__(1024) void idx_select_top2048(const float *__restrict__ scores,
                                                                  const Position *pos,
                                                                  int *__restrict__ selected,
                                                                  int t_off = 0) {
    const int lt = blockIdx.x, t = t_off + lt, i = threadIdx.x, wave = i >> 5, lane = i & 31;
    const int vis = pos->start + t + 1;
    if (vis <= idx_top_k) return;
    const float *sc = scores + size_t(lt) * max_context;
    int *dst = selected + size_t(t) * idx_top_k;

    __shared__ unsigned bins[32][256], totals[32], cutoff, needed;
    unsigned prefix = 0, matched = 0, rank = idx_top_k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int j = lane; j < 256; j += 32) bins[wave][j] = 0;
        __syncthreads();
        for (int id = i; id < vis; id += 1024) {
            const unsigned key = score_key(sc[id]);
            if ((key & matched) == prefix) atomicAdd(&bins[wave][(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        unsigned n = 0, end = 0;
        if (i < 256) {
            for (int w = 0; w < 32; ++w) n += bins[w][255 - i];
            end = scan32(n, lane);
            if (lane == 31) totals[wave] = end;
        }
        __syncthreads();
        if (i < 256) {
            const unsigned tot = lane < 8 ? totals[lane] : 0;
            end += __shfl(scan32(tot, lane) - tot, wave, 32);
            if (end - n < rank && rank <= end) {
                cutoff = prefix | (unsigned(255 - i) << shift);
                needed = rank - (end - n);
            }
        }
        __syncthreads();
        prefix = cutoff;
        rank = needed;
        matched |= 255u << shift;
    }

    // Deterministic parallel compaction: ascending position order, cutoff ties broken by smallest position.
    __shared__ unsigned chunk_tot;
    unsigned gt_running = 0, eq_running = 0;
    const unsigned lane_mask = (1u << lane) - 1u;
    for (int base = 0; base < vis; base += 1024) {
        const int id = base + i;
        const bool ok = id < vis;
        const unsigned key = ok ? score_key(sc[id]) : 0u;
        const bool is_gt = ok && key > prefix;
        const bool is_eq = ok && key == prefix;
        const unsigned gt_mask = unsigned(__ballot(is_gt));
        const unsigned eq_mask = unsigned(__ballot(is_eq));
        const unsigned gt_in_wave = __popc(gt_mask & lane_mask);
        const unsigned eq_in_wave = __popc(eq_mask & lane_mask);
        if (!lane) totals[wave] = __popc(gt_mask) | (__popc(eq_mask) << 12);
        __syncthreads();
        if (!wave) {
            const unsigned wt = totals[lane];
            const unsigned incl = scan32(wt, lane);
            totals[lane] = incl - wt;
            if (lane == 31) chunk_tot = incl;
        }
        __syncthreads();
        const unsigned w_excl = totals[wave];
        const unsigned gt_before = gt_running + (w_excl & 0xFFFu) + gt_in_wave;
        const unsigned eq_before = eq_running + (w_excl >> 12) + eq_in_wave;
        if (is_gt || (is_eq && eq_before < rank)) {
            const unsigned slot = gt_before + (eq_before < rank ? eq_before : rank);
            if (slot < idx_top_k) dst[slot] = id;
        }
        const unsigned ct = chunk_tot;
        gt_running += ct & 0xFFFu;
        eq_running += ct >> 12;
        if (gt_running + (eq_running < rank ? eq_running : rank) >= idx_top_k) break;
        __syncthreads();
    }
}

// MQA Split-K FlashAttention (16 Q heads, 1 KV head, d=256, scale=1/16, up to 2048 keys).
constexpr int mqa_keys_per_split = 128;
constexpr int mqa_splits = idx_top_k / mqa_keys_per_split; // 16
constexpr int mqa_record = 264;                            // 256 acc + peak + sum + pad

static __global__ __launch_bounds__(32, 1) void mqa_flash_tiles(
        const float *__restrict__ query, const _Float16 *__restrict__ keys,
        const _Float16 *__restrict__ values, const int *__restrict__ selected,
        const Position *pos, float *__restrict__ scratch) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int t = blockIdx.y, begin = blockIdx.x * mqa_keys_per_split;
    const int vis = pos->start + t + 1;
    const int len = min(vis, idx_top_k);
    if (begin >= len) return;

    const int r = threadIdx.x & 15, half = (threadIdx.x >> 4) * 8;
    const int head = t * attn_heads + r; // All 16 Q heads fit in 1 WMMA tile!
    __shared__ Half8 q[16][32];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        Float8 x;
        __builtin_memcpy(&x, query + size_t(head) * attn_head_dim + k * 16 + half, sizeof(Float8));
        q[k][threadIdx.x] = __builtin_convertvector(x * 0.0625f, Half8);
    }
    __syncthreads();

    Float8 acc[16]{};
    float peak = -INFINITY, sum = 0.f;
    const bool sparse = vis > idx_top_k;
#pragma unroll 1
    for (int tile = begin; tile < min(len, begin + mqa_keys_per_split); tile += 16) {
        const int logical = tile + r;
        const int row = sparse ? selected[size_t(t) * idx_top_k + min(logical, idx_top_k - 1)]
                               : min(logical, vis - 1);
        Float8 scores{};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            Half8 key;
            __builtin_memcpy(&key, keys + size_t(row) * attn_head_dim + k * 16 + half, sizeof(Half8));
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key, q[k][threadIdx.x], scores);
        }
        float next = peak;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (tile + half + i >= len) scores[i] = -INFINITY;
            next = fmaxf(next, scores[i]);
        }
        next = fmaxf(next, __shfl_xor(next, 16, 32));
        const float scale = __expf(peak - next);
        peak = next;
        sum *= scale;
        Half8 weights;
        size_t offsets[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = __expf(scores[i] - peak);
            sum += w;
            weights[i] = _Float16(w);
            offsets[i] = size_t(__shfl(row, half + i, 32)) * attn_head_dim + r;
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            Half8 v;
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = values[offsets[i] + k * 16];
            acc[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v, weights, acc[k] * scale);
        }
    }
    sum += __shfl_xor(sum, 16, 32);
    float *record = scratch + (size_t(head) * mqa_splits + blockIdx.x) * mqa_record;
#pragma unroll
    for (int k = 0; k < 16; ++k) __builtin_memcpy(record + k * 16 + half, &acc[k], sizeof(Float8));
    if (!half) {
        record[256] = peak;
        record[257] = sum;
    }
}

static __global__ void mqa_flash_merge_pack(const float *__restrict__ scratch, const Position *pos,
                                            Activation *__restrict__ out_q) {
    const int head = blockIdx.x, t = head / attn_heads, j = threadIdx.x;
    const int len = min(pos->start + t + 1, idx_top_k);
    const int count = (len + mqa_keys_per_split - 1) / mqa_keys_per_split;
    const float *record = scratch + size_t(head) * mqa_splits * mqa_record;
    __shared__ float factors[mqa_splits], den;
    if (j < 32) {
        const float local = j < count ? record[j * mqa_record + 256] : -INFINITY;
        float peak = local;
#pragma unroll
        for (int step = 16; step; step /= 2) peak = fmaxf(peak, __shfl_xor(peak, step, 32));
        const float scale = __expf(local - peak);
        if (j < count) factors[j] = scale;
        const float sum = sum32(j < count ? record[j * mqa_record + 257] * scale : 0.f);
        if (!j) den = sum;
    }
    __syncthreads();
    float val = 0.f;
    for (int i = 0; i < count; ++i) val = fmaf(record[i * mqa_record + j], factors[i], val);
    pack_lane(val / den, out_q + size_t(t) * (attn_heads * attn_head_dim / 32), (head % attn_heads) * attn_head_dim + j);
}

// ---------------- MTP Helpers (blk.40 on GPU 2) ----------------

static __global__ void rms_norm_pack(const float *__restrict__ x, const float *__restrict__ gamma,
                                     float *__restrict__ out, Activation *__restrict__ packed) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float *xt = x + size_t(t) * n_embd;
    float sq = 0.f;
    for (int d = tid; d < n_embd; d += 256) sq = fmaf(xt[d], xt[d], sq);
    __shared__ float ws[8];
    sq = sum32(sq);
    if (!(tid & 31)) ws[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float tot = sum32(tid < 8 ? ws[tid] : 0.f);
        if (!tid) ws[0] = rsqrtf(tot / float(n_embd) + rms_eps);
    }
    __syncthreads();
    const float inv = ws[0];
    float *o = out ? (out + size_t(t) * n_embd) : nullptr;
    Activation *p = packed ? (packed + size_t(t) * (n_embd / 32)) : nullptr;
    for (int d = tid; d < n_embd; d += 256) {
        const float v = xt[d] * inv * gamma[d];
        if (o) o[d] = v;
        if (p) pack_lane(v, p, d);
    }
}

// MTP input: rms_norm(embd[tok], enorm) concat rms_norm(h, hnorm) -> packed Q8_0 [2 * n_embd / 32].
static __global__ void mtp_input_norm_pack(const Weight *__restrict__ table, const int *__restrict__ tok_ptr,
                                           const float *__restrict__ h, const float *__restrict__ enorm,
                                           const float *__restrict__ hnorm, Activation *__restrict__ out_q) {
    const int tid = threadIdx.x;
    const int tok = tok_ptr[0];
    const Weight *erow = table + size_t(tok) * (n_embd / 32);
    float sq_e = 0.f, sq_h = 0.f;
    for (int d = tid; d < n_embd; d += 256) {
        const Weight &blk = erow[d / 32];
        const float ev = float(blk.d) * float(blk.qs[d & 31]);
        const float hv = h[d];
        sq_e = fmaf(ev, ev, sq_e);
        sq_h = fmaf(hv, hv, sq_h);
    }
    __shared__ float we[8], wh[8];
    sq_e = sum32(sq_e);
    sq_h = sum32(sq_h);
    if (!(tid & 31)) { we[tid >> 5] = sq_e; wh[tid >> 5] = sq_h; }
    __syncthreads();
    if (tid < 32) {
        float te = sum32(tid < 8 ? we[tid] : 0.f);
        float th = sum32(tid < 8 ? wh[tid] : 0.f);
        if (!tid) {
            we[0] = rsqrtf(te / float(n_embd) + rms_eps);
            wh[0] = rsqrtf(th / float(n_embd) + rms_eps);
        }
    }
    __syncthreads();
    const float inv_e = we[0], inv_h = wh[0];
    for (int d = tid; d < n_embd; d += 256) {
        const Weight &blk = erow[d / 32];
        const float ev = float(blk.d) * float(blk.qs[d & 31]) * inv_e * enorm[d];
        const float hv = h[d] * inv_h * hnorm[d];
        pack_lane(ev, out_q, d);
        pack_lane(hv, out_q + (n_embd / 32), d);
    }
}

// ---------------- GPU Argmax for LM Head ----------------

struct Pick {
    float value;
    int id;
};

static __global__ void argmax_pass1(const float *__restrict__ logits, Pick *__restrict__ partials) {
    const int blk = blockIdx.x, tid = threadIdx.x;
    const int base = blk * 1024;
    float best = -INFINITY;
    int best_id = 0;
    for (int i = tid; i < 1024; i += 256) {
        const int idx = base + i;
        const float v = logits[idx];
        if (v > best) { best = v; best_id = idx; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
#pragma unroll
    for (int step = 16; step; step /= 2) {
        const float ov = __shfl_xor(best, step, 32);
        const int oi = __shfl_xor(best_id, step, 32);
        if (ov > best || (ov == best && oi < best_id)) { best = ov; best_id = oi; }
    }
    if (!(tid & 31)) { sv[tid >> 5] = best; si[tid >> 5] = best_id; }
    __syncthreads();
    if (tid < 32) {
        best = tid < 8 ? sv[tid] : -INFINITY;
        best_id = tid < 8 ? si[tid] : 0;
#pragma unroll
        for (int step = 4; step; step /= 2) {
            const float ov = __shfl_xor(best, step, 32);
            const int oi = __shfl_xor(best_id, step, 32);
            if (ov > best || (ov == best && oi < best_id)) { best = ov; best_id = oi; }
        }
        if (!tid) partials[blk] = {best, best_id};
    }
}

static __global__ void argmax_pass2(const Pick *__restrict__ partials, Pick *__restrict__ out) {
    const int tid = threadIdx.x; // 256 threads = 256 partials (256 * 1024 = 262144)
    float best = partials[tid].value;
    int best_id = partials[tid].id;
    __shared__ float sv[8];
    __shared__ int si[8];
#pragma unroll
    for (int step = 16; step; step /= 2) {
        const float ov = __shfl_xor(best, step, 32);
        const int oi = __shfl_xor(best_id, step, 32);
        if (ov > best || (ov == best && oi < best_id)) { best = ov; best_id = oi; }
    }
    if (!(tid & 31)) { sv[tid >> 5] = best; si[tid >> 5] = best_id; }
    __syncthreads();
    if (tid < 32) {
        best = tid < 8 ? sv[tid] : -INFINITY;
        best_id = tid < 8 ? si[tid] : 0;
#pragma unroll
        for (int step = 4; step; step /= 2) {
            const float ov = __shfl_xor(best, step, 32);
            const int oi = __shfl_xor(best_id, step, 32);
            if (ov > best || (ov == best && oi < best_id)) { best = ov; best_id = oi; }
        }
        if (!tid) {
            out[0] = {best, best_id};
            __threadfence_system();
        }
    }
}

// 2-pass multi-block radix top-K over n_vocab=262,144 logits (1 <= k <= 64).
// Pass 1: dim3(16, rows), 256 threads/block; each block reduces 16,384 logits to top-k picks.
static __global__ __launch_bounds__(256) void topk_pass1(const float *__restrict__ logits, int k,
                                                         Pick *__restrict__ partials) {
    constexpr int slice = n_vocab / 16; // 16,384
    const int row = blockIdx.y;
    const int part = blockIdx.x;
    const int base_id = part * slice;
    const float *row_logits = logits + size_t(row) * n_vocab;
    Pick *out = partials + (size_t(row) * 16 + part) * k;

    const int i = threadIdx.x, wave = i >> 5, lane = i & 31;
    __shared__ unsigned bins[8][256], totals[8], cutoff, needed;
    unsigned prefix = 0, matched = 0, rank = unsigned(k);
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int j = lane; j < 256; j += 32) bins[wave][j] = 0;
        __syncthreads();
        for (int off = i; off < slice; off += 256) {
            const unsigned key = score_key(row_logits[base_id + off]);
            if ((key & matched) == prefix) atomicAdd(&bins[wave][(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        unsigned n = 0, end = 0;
        for (int w = 0; w < 8; ++w) n += bins[w][255 - i];
        end = scan32(n, lane);
        if (lane == 31) totals[wave] = end;
        __syncthreads();
        const unsigned tot = lane < 8 ? totals[lane] : 0;
        end += __shfl(scan32(tot, lane) - tot, wave, 32);
        if (end - n < rank && rank <= end) {
            cutoff = prefix | (unsigned(255 - i) << shift);
            needed = rank - (end - n);
        }
        __syncthreads();
        prefix = cutoff;
        rank = needed;
        matched |= 255u << shift;
    }

    __shared__ unsigned gt_cnt, eq_cnt;
    if (!i) { gt_cnt = 0; eq_cnt = 0; }
    __syncthreads();
    for (int off = 0; off < slice; off += 256) {
        const int id = base_id + off + i;
        const float v = row_logits[id];
        const unsigned key = score_key(v);
        if (key > prefix) {
            const unsigned slot = atomicAdd(&gt_cnt, 1u);
            if (slot < unsigned(k)) out[slot] = {v, id};
        } else if (key == prefix) {
            const unsigned eq_slot = atomicAdd(&eq_cnt, 1u);
            if (eq_slot < rank) {
                const unsigned slot = (unsigned(k) - rank) + eq_slot;
                out[slot] = {v, id};
            }
        }
    }
}

// Pass 2: grid=rows, 1024 threads/block; reduces 16*k (<= 1024) partial picks in registers to top-k.
static __global__ __launch_bounds__(1024) void topk_pass2(const Pick *__restrict__ partials, int k,
                                                          Pick *__restrict__ out) {
    const int row = blockIdx.x;
    const int total = 16 * k;
    const Pick *in = partials + size_t(row) * total;
    Pick *dst = out + size_t(row) * 64;

    const int i = threadIdx.x, wave = i >> 5, lane = i & 31;
    const bool valid = i < total;
    const Pick mine = valid ? in[i] : Pick{-INFINITY, 0};
    const unsigned my_key = valid ? score_key(mine.value) : 0u;

    __shared__ unsigned bins[32][256], totals[32], cutoff, needed;
    unsigned prefix = 0, matched = 0, rank = unsigned(k);
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int j = lane; j < 256; j += 32) bins[wave][j] = 0;
        __syncthreads();
        if (valid && (my_key & matched) == prefix) atomicAdd(&bins[wave][(my_key >> shift) & 255u], 1u);
        __syncthreads();
        unsigned n = 0, end = 0;
        if (i < 256) {
            for (int w = 0; w < 32; ++w) n += bins[w][255 - i];
            end = scan32(n, lane);
            if (lane == 31) totals[wave] = end;
        }
        __syncthreads();
        if (i < 256) {
            const unsigned tot = lane < 8 ? totals[lane] : 0;
            end += __shfl(scan32(tot, lane) - tot, wave, 32);
            if (end - n < rank && rank <= end) {
                cutoff = prefix | (unsigned(255 - i) << shift);
                needed = rank - (end - n);
            }
        }
        __syncthreads();
        prefix = cutoff;
        rank = needed;
        matched |= 255u << shift;
    }

    __shared__ unsigned gt_cnt, eq_cnt;
    if (!i) { gt_cnt = 0; eq_cnt = 0; }
    __syncthreads();
    if (valid) {
        if (my_key > prefix) {
            const unsigned slot = atomicAdd(&gt_cnt, 1u);
            if (slot < unsigned(k)) dst[slot] = mine;
        } else if (my_key == prefix) {
            const unsigned eq_slot = atomicAdd(&eq_cnt, 1u);
            if (eq_slot < rank) {
                const unsigned slot = (unsigned(k) - rank) + eq_slot;
                dst[slot] = mine;
            }
        }
    }
}

} // namespace engine::nemochonk::hip
