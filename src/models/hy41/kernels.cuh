#pragma once

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace engine::hy41 {

using Float2 = float __attribute__((ext_vector_type(2)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Half8  = _Float16 __attribute__((ext_vector_type(8)));
using Half2  = _Float16 __attribute__((ext_vector_type(2)));
using Bf16_8 = short __attribute__((ext_vector_type(8)));

// Hardware OCP E4M3FN FP8 -> Half2 decode on gfx1201 (zero memory/LUT traffic, 100% bit-exact!).
template <int Hi>
static __device__ __forceinline__ Half2 fp8x2_to_half2(uint32_t w) {
    Float2 f = __builtin_amdgcn_cvt_pk_f32_fp8(w, Hi);
    return __builtin_convertvector(f, Half2);
}

template <int Hi>
static __device__ __forceinline__ Half2 fp8x2_scale_to_half2(uint32_t w, float sc) {
    Float2 f = __builtin_amdgcn_cvt_pk_f32_fp8(w, Hi);
    return __builtin_convertvector(f * Float2{sc, sc}, Half2);
}

// Constant-cache LUTs (initialized once at engine startup via hipMemcpyToSymbol).
__constant__ float    kFp8Lut[256];
__constant__ _Float16 kFp8Half[256];
__constant__ float2   kFp4Pair[256];
__constant__ Half2    kFp4Half2[256];
__constant__ float    kRopeInvSwa[32];
__constant__ float    kRopeInvMla[32];

inline void init_constant_luts(int dev) {
    float fp8[256];
    _Float16 fp8h[256];
    for (int b = 0; b < 256; ++b) {
        const uint32_t sign = uint32_t(b >> 7) << 31;
        const uint32_t exp = (b >> 3) & 0x0Fu;
        const uint32_t man = b & 0x07u;
        if (exp == 0) {
            float v = float(man) * (1.0f / 512.0f);
            fp8[b] = sign ? -v : v;
        } else {
            uint32_t u = (exp == 15 && man == 7) ? (sign | 0x7FC00000u)
                                                 : (sign | ((exp + 120u) << 23) | (man << 20));
            float f;
            std::memcpy(&f, &u, 4);
            fp8[b] = f;
        }
        fp8h[b] = _Float16(fp8[b]);
    }
    static constexpr float fp4_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    float2 fp4p[256];
    Half2 fp4h2[256];
    for (int b = 0; b < 256; ++b) {
        fp4p[b] = {fp4_lut[b & 0x0F], fp4_lut[b >> 4]};
        fp4h2[b] = {_Float16(fp4_lut[b & 0x0F]), _Float16(fp4_lut[b >> 4])};
    }
    float inv_swa[32], inv_mla[32];
    for (int i = 0; i < 32; ++i) {
        inv_swa[i] = float(std::pow(10000.0, -double(2 * i) / 64.0));
        inv_mla[i] = float(std::pow(10000000.0, -double(2 * i) / 64.0));
    }
    (void)hipSetDevice(dev);
    (void)hipMemcpyToSymbol(HIP_SYMBOL(kFp8Lut), fp8, sizeof(fp8));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(kFp8Half), fp8h, sizeof(fp8h));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(kFp4Pair), fp4p, sizeof(fp4p));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(kFp4Half2), fp4h2, sizeof(fp4h2));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(kRopeInvSwa), inv_swa, sizeof(inv_swa));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(kRopeInvMla), inv_mla, sizeof(inv_mla));
}

static __device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static __device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    if (s == 0) return 0.0f;
    uint32_t u = uint32_t(s) << 23;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    return kFp8Lut[b];
}

static __device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, 4);
    const uint8_t sign = uint8_t((u >> 24) & 0x80u);
    if (isnan(x)) return sign | 0x7Fu;
    float ax = fabsf(x);
    if (ax >= 448.0f) return sign | 0x7Eu;
    if (ax < (1.0f / 1024.0f)) return sign;
    if (ax < (1.0f / 64.0f)) {
        int man = __float2int_rn(ax * 512.0f);
        if (man >= 8) return sign | 0x08u; // promote [15/1024, 16/1024) to smallest normal
        return sign | uint8_t(man);
    }
    __builtin_memcpy(&u, &ax, 4);
    int exp = int((u >> 23) & 0xFFu) - 120;
    int man = int((u >> 20) & 0x07u) + int((u >> 19) & 1u);
    if (man == 8) { man = 0; ++exp; }
    if (exp <= 0) return sign | 0x01u;
    if (exp > 15 || (exp == 15 && man >= 7)) return sign | 0x7Eu;
    return sign | uint8_t((exp << 3) | man);
}

static __device__ __forceinline__ float hy_silu(float x) {
    return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float hy_sig(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Fast load-time BF16 -> MXFP8 (E4M3 + E8M0 block-32) quantizer: 1 wave = 32 elements, 8 waves/block!
static __global__ void hy41_quant_bf16_to_mxfp8(
    const uint16_t *__restrict__ src_bf16,
    uint8_t *__restrict__ dst_w,
    uint8_t *__restrict__ dst_s,
    size_t n_blocks) {
    const size_t blk = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float v = bf16_to_f32(src_bf16[blk * 32 + lane]);
    float am = fabsf(v);
    for (int off = 16; off; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    uint8_t sb = 0;
    uint8_t qb = 0;
    if (am > 0.0f) {
        const float need = am * (1.0f / 448.0f);
        uint32_t u;
        __builtin_memcpy(&u, &need, 4);
        int e = int((u >> 23) & 0xFFu);
        if (u & 0x7FFFFFu) ++e;
        if (e < 113) e = 113; // keep >= 2^-14 so _Float16(e8m0_to_f32(sb)) in WMMA never underflows!
        if (e > 254) e = 254;
        sb = uint8_t(e);
        qb = f32_to_fp8_e4m3(v / e8m0_to_f32(sb));
    }
    dst_w[blk * 32 + lane] = qb;
    if (lane == 0) dst_s[blk] = sb;
}

// Load-time column-wise norm-preserving rank-1 orthogonalization in BF16 [rows, cols] (row-major).
// Runs in-place on q_stage before hy41_quant_bf16_to_mxfp8 (0 extra VRAM, exact FP32 math).
static __global__ void hy41_abliterate_bf16_cols(
    uint16_t *__restrict__ W,
    int rows,
    int cols,
    const float *__restrict__ r_unit,
    float alpha) {
    const int col = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (col >= cols) return;
    float proj = 0.0f;
    float orig_sq = 0.0f;
    for (int i = 0; i < rows; ++i) {
        const float w = bf16_to_f32(W[size_t(i) * cols + col]);
        proj += r_unit[i] * w;
        orig_sq += w * w;
    }
    const float new_sq = fmaxf(0.0f, orig_sq - alpha * (2.0f - alpha) * proj * proj);
    const float col_scale = (orig_sq > 0.0f) ? (sqrtf(orig_sq) / (sqrtf(new_sq) + 1e-8f)) : 1.0f;
    for (int i = 0; i < rows; ++i) {
        const float w = bf16_to_f32(W[size_t(i) * cols + col]);
        W[size_t(i) * cols + col] = f32_to_bf16((w - alpha * r_unit[i] * proj) * col_scale);
    }
}

// Load-time column-wise norm-preserving rank-1 orthogonalization in-place on MXFP8 [rows, cols] (cols % 32 == 0).
// 1 warp (32 lanes) owns 1 MXFP8 column-group of 32 columns across all `rows` -> 0 LDS, 0 extra VRAM.
static __global__ void hy41_abliterate_mxfp8_cols(
    uint8_t *__restrict__ W,
    uint8_t *__restrict__ S,
    int rows,
    int cols,
    const float *__restrict__ r_unit,
    float alpha) {
    const int grp = int(blockIdx.x);
    const int n_grp = cols >> 5;
    if (grp >= n_grp) return;
    const int lane = int(threadIdx.x);
    const int col = (grp << 5) + lane;
    float proj = 0.0f;
    float orig_sq = 0.0f;
    for (int i = 0; i < rows; ++i) {
        const float sc = e8m0_to_f32(S[size_t(i) * n_grp + grp]);
        const float w = fp8_e4m3_to_f32(W[size_t(i) * cols + col]) * sc;
        proj += r_unit[i] * w;
        orig_sq += w * w;
    }
    const float new_sq = fmaxf(0.0f, orig_sq - alpha * (2.0f - alpha) * proj * proj);
    const float col_scale = (orig_sq > 0.0f) ? (sqrtf(orig_sq) / (sqrtf(new_sq) + 1e-8f)) : 1.0f;
    for (int i = 0; i < rows; ++i) {
        const size_t s_idx = size_t(i) * n_grp + grp;
        const size_t w_idx = size_t(i) * cols + col;
        const float sc = e8m0_to_f32(S[s_idx]);
        const float w = fp8_e4m3_to_f32(W[w_idx]) * sc;
        const float wn = (w - alpha * r_unit[i] * proj) * col_scale;
        float am = fabsf(wn);
        for (int off = 16; off; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        uint8_t sb = 0;
        uint8_t qb = 0;
        if (am > 0.0f) {
            const float need = am * (1.0f / 448.0f);
            uint32_t u;
            __builtin_memcpy(&u, &need, 4);
            int e = int((u >> 23) & 0xFFu);
            if (u & 0x7FFFFFu) ++e;
            if (e < 113) e = 113;
            if (e > 254) e = 254;
            sb = uint8_t(e);
            qb = f32_to_fp8_e4m3(wn / e8m0_to_f32(sb));
        }
        W[w_idx] = qb;
        if (lane == 0) S[s_idx] = sb;
    }
}

// ---------------------------------------------------------------------------
// RDNA4 BAR Spin-Barrier & peer copy
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void hy41_p2p_sync_blk(
    volatile uint32_t *flags, int rank, const uint32_t *d_base, uint32_t k) {
    if (flags && threadIdx.x == 0) {
        const uint32_t target = *d_base + k;
        uint32_t *af = const_cast<uint32_t *>(flags);
        if (blockIdx.x == 0 && blockIdx.y == 0) {
            __threadfence_system();
            __hip_atomic_store(&af[rank], target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        while (int32_t(__hip_atomic_load(&af[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - target) < 0 ||
               int32_t(__hip_atomic_load(&af[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - target) < 0 ||
               int32_t(__hip_atomic_load(&af[2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - target) < 0) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    if (flags) __syncthreads();
}

static __global__ void hy41_p2p_barrier(volatile uint32_t *flags, int rank,
                                        const uint32_t *d_base, uint32_t k) {
    const uint32_t target = *d_base + k;
    uint32_t *af = const_cast<uint32_t *>(flags);
    __threadfence_system();
    __hip_atomic_store(&af[rank], target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (int32_t(__hip_atomic_load(&af[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - target) < 0 ||
           int32_t(__hip_atomic_load(&af[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - target) < 0 ||
           int32_t(__hip_atomic_load(&af[2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - target) < 0) {
        __builtin_amdgcn_s_sleep(1);
    }
}

// System-coherent wait on a host-released Engram module flag (allows CPU NVMe pread to overlap verify layers).
static __global__ void hy41_wait_host_flag(uint32_t *flag) {
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 0u) {}
    __threadfence_system();
}

static __global__ void hy41_copy_f32_peer(const float *__restrict__ src, float *__restrict__ dst, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int n4 = n >> 2;
    if (i < n4) {
        reinterpret_cast<float4 *>(dst)[i] = reinterpret_cast<const float4 *>(src)[i];
    }
}

static __global__ void hy41_x4_to_bf16(const float *__restrict__ x, uint16_t *__restrict__ dst_bf16, int T) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (t < T && d < 3072) dst_bf16[size_t(t) * 3072 + d] = f32_to_bf16(x[size_t(t) * 12288 + d]);
}

static __global__ void hy41_bf16_to_x4(const uint16_t *__restrict__ src_bf16, float *__restrict__ x, int T) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (t >= T || d >= 3072) return;
    const float v = bf16_to_f32(src_bf16[size_t(t) * 3072 + d]);
    float *xt = x + size_t(t) * 12288;
    xt[d] = v;
    xt[3072 + d] = v;
    xt[6144 + d] = v;
    xt[9216 + d] = v;
}

// ---------------------------------------------------------------------------
// Embeddings & Multi-CU 4-stream IHC (BF16 hc_fn, 8 blocks/token!)
// ---------------------------------------------------------------------------
static __global__ void hy41_embed_init(
    const uint16_t *__restrict__ embed_w,
    const int32_t *__restrict__ tok_ids,
    float *__restrict__ x,
    int T) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (t >= T || d >= 3072) return;
    const float v = bf16_to_f32(embed_w[size_t(tok_ids[t]) * 3072 + d]);
    float *xt = x + size_t(t) * 12288;
    xt[d] = v;
    xt[3072 + d] = v;
    xt[6144 + d] = v;
    xt[9216 + d] = v;
}

// Step 1 of multi-CU IHC pre: compute x_rms[T] and raw dot[T, 8] across 8 blocks/token (8x more CUs + BF16 hc_fn!).
// Grid: (8, T), block: 256 threads.
static __global__ void hy41_hc_pre_mix(
    const float *__restrict__ x,         // [T, 12288]
    const uint16_t *__restrict__ hc_fn,  // [8, 12288] BF16
    const float *__restrict__ hc_sc,     // [2] F32
    const float *__restrict__ hc_b,      // [8] F32
    float *__restrict__ pre_out,         // [T, 4]
    float *__restrict__ post_out,        // [T, 4]
    float rms_eps, float hc_eps, float hc_mag) {
    const int r = blockIdx.x; // 0..7
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float4 *x4 = reinterpret_cast<const float4 *>(x + size_t(t) * 12288);
    const uint2 *w4 = reinterpret_cast<const uint2 *>(hc_fn + size_t(r) * 12288);
    __shared__ float s_dot[8], s_ss[8];

    float dot = 0.0f, ss = 0.0f;
    for (int i = tid; i < 3072; i += 256) {
        const float4 xv = x4[i];
        const uint2 wv = w4[i];
        ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss))));
        dot = fmaf(xv.x, bf16_to_f32(wv.x & 0xFFFFu), dot);
        dot = fmaf(xv.y, bf16_to_f32(wv.x >> 16), dot);
        dot = fmaf(xv.z, bf16_to_f32(wv.y & 0xFFFFu), dot);
        dot = fmaf(xv.w, bf16_to_f32(wv.y >> 16), dot);
    }
    for (int off = 16; off; off >>= 1) {
        dot += __shfl_xor(dot, off, 32);
        ss += __shfl_xor(ss, off, 32);
    }
    if (tid % 32 == 0) { s_dot[tid / 32] = dot; s_ss[tid / 32] = ss; }
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f, ts = 0.0f;
        for (int w = 0; w < 8; ++w) { td += s_dot[w]; ts += s_ss[w]; }
        const float mix = td * rsqrtf(ts / 12288.0f + rms_eps);
        if (r < 4) pre_out[size_t(t) * 4 + r] = hy_sig(mix * hc_sc[0] + hc_b[r]) + hc_eps;
        else post_out[size_t(t) * 4 + (r - 4)] = hc_mag * hy_sig(mix * hc_sc[1] + hc_b[r]) + hc_eps;
    }
}

// Step 2 of multi-CU IHC pre: cur[t] = rms_norm(sum_h x[t, h] * pre[t, h], nw).
// Grid: (T), block: 256 threads.
static __global__ void hy41_hc_pre_apply(
    const float *__restrict__ x,
    const float *__restrict__ pre,
    const uint16_t *__restrict__ nw,
    float *__restrict__ cur_norm,
    float rms_eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float *xt = x + size_t(t) * 12288;
    const float *pr = pre + size_t(t) * 4;
    const float p0 = pr[0], p1 = pr[1], p2 = pr[2], p3 = pr[3];
    float *out = cur_norm + size_t(t) * 3072;
    __shared__ float smem[8];

    float cs = 0.0f;
    float reg[12];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float v = xt[d] * p0 + xt[3072 + d] * p1 + xt[6144 + d] * p2 + xt[9216 + d] * p3;
        reg[k] = v;
        cs += v * v;
    }
    for (int off = 16; off; off >>= 1) cs += __shfl_xor(cs, off, 32);
    if (tid % 32 == 0) smem[tid / 32] = cs;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_c = smem[0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        out[d] = reg[k] * inv_c * bf16_to_f32(nw[d]);
    }
}

// Prefill-fused IHC pre: 1 block/token reads x[t, 12288] once for ss + all 8 dots, writes post_out,
// and applies pre[0..3] + rms_norm(nw) into cur_norm (saves 8x redundant x reads + 1 launch/call!).
// Grid: (T), block: 256 threads.
static __global__ void hy41_hc_pre_fused(
    const float *__restrict__ x,         // [T, 12288]
    const uint16_t *__restrict__ hc_fn,  // [8, 12288] BF16
    const float *__restrict__ hc_sc,     // [2] F32
    const float *__restrict__ hc_b,      // [8] F32
    const uint16_t *__restrict__ nw,     // [3072] BF16
    float *__restrict__ post_out,        // [T, 4]
    float *__restrict__ cur_norm,        // [T, 3072]
    float rms_eps, float hc_eps, float hc_mag) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float4 *x4 = reinterpret_cast<const float4 *>(x + size_t(t) * 12288);
    __shared__ float s_red[9][8];
    __shared__ float s_pre[4];

    float ss = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    const uint2 *w0 = reinterpret_cast<const uint2 *>(hc_fn + size_t(0) * 12288);
    const uint2 *w1 = reinterpret_cast<const uint2 *>(hc_fn + size_t(1) * 12288);
    const uint2 *w2 = reinterpret_cast<const uint2 *>(hc_fn + size_t(2) * 12288);
    const uint2 *w3 = reinterpret_cast<const uint2 *>(hc_fn + size_t(3) * 12288);
    const uint2 *w4 = reinterpret_cast<const uint2 *>(hc_fn + size_t(4) * 12288);
    const uint2 *w5 = reinterpret_cast<const uint2 *>(hc_fn + size_t(5) * 12288);
    const uint2 *w6 = reinterpret_cast<const uint2 *>(hc_fn + size_t(6) * 12288);
    const uint2 *w7 = reinterpret_cast<const uint2 *>(hc_fn + size_t(7) * 12288);
    auto acc4 = [](float acc, const float4 &xv, const uint2 &wv) -> float {
        acc = fmaf(xv.x, bf16_to_f32(wv.x & 0xFFFFu), acc);
        acc = fmaf(xv.y, bf16_to_f32(wv.x >> 16), acc);
        acc = fmaf(xv.z, bf16_to_f32(wv.y & 0xFFFFu), acc);
        return fmaf(xv.w, bf16_to_f32(wv.y >> 16), acc);
    };
    for (int i = tid; i < 3072; i += 256) {
        const float4 xv = x4[i];
        ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss))));
        d0 = acc4(d0, xv, w0[i]);
        d1 = acc4(d1, xv, w1[i]);
        d2 = acc4(d2, xv, w2[i]);
        d3 = acc4(d3, xv, w3[i]);
        d4 = acc4(d4, xv, w4[i]);
        d5 = acc4(d5, xv, w5[i]);
        d6 = acc4(d6, xv, w6[i]);
        d7 = acc4(d7, xv, w7[i]);
    }
    float vals[9] = {d0, d1, d2, d3, d4, d5, d6, d7, ss};
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        float v = vals[k];
        for (int off = 16; off; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) s_red[k][wave] = v;
    }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f;
        for (int w = 0; w < 8; ++w) ts += s_red[8][w];
        const float inv = rsqrtf(ts / 12288.0f + rms_eps);
        const float sc0 = hc_sc[0], sc1 = hc_sc[1];
        for (int r = 0; r < 8; ++r) {
            float td = 0.0f;
            for (int w = 0; w < 8; ++w) td += s_red[r][w];
            const float mix = td * inv;
            if (r < 4) s_pre[r] = hy_sig(mix * sc0 + hc_b[r]) + hc_eps;
            else post_out[size_t(t) * 4 + (r - 4)] = hc_mag * hy_sig(mix * sc1 + hc_b[r]) + hc_eps;
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const float *xt = x + size_t(t) * 12288;
    float *out = cur_norm + size_t(t) * 3072;
    float cs = 0.0f;
    float reg[12];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float v = xt[d] * p0 + xt[3072 + d] * p1 + xt[6144 + d] * p2 + xt[9216 + d] * p3;
        reg[k] = v;
        cs += v * v;
    }
    for (int off = 16; off; off >>= 1) cs += __shfl_xor(cs, off, 32);
    if (lane == 0) s_red[0][wave] = cs;
    __syncthreads();
    if (tid < 8) {
        float v = s_red[0][tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        s_red[0][0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_c = s_red[0][0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        out[d] = reg[k] * inv_c * bf16_to_f32(nw[d]);
    }
}

// Shared device tail for fused hc_post + next hc_pre_fused (Grid: T, Block: 256):
// Expects normalized sub-layer output s_buf[3072] already in LDS, applies x += s_buf * post[0..3]
// via coalesced float4 RMW while accumulating ss + 8 IHC dots in registers (eliminates 50.33 MB/layer x re-read!),
// updates post[t, 0..3] in place after __syncthreads(), and writes next cur_norm.
static __device__ __forceinline__ void hy41_hc_post_to_pre_fused_tail(
    float *__restrict__ x,
    const float *__restrict__ s_buf,      // [3072] in LDS
    float *__restrict__ post,             // [T, 4] in-place (read before barrier, written after)
    const uint16_t *__restrict__ hc_fn,   // [8, 12288] BF16
    const float *__restrict__ hc_sc,      // [2] F32
    const float *__restrict__ hc_b,       // [8] F32
    const uint16_t *__restrict__ nw_next, // [3072] BF16
    float *__restrict__ cur_norm,         // [T, 3072]
    float rms_eps, float hc_eps, float hc_mag,
    float s_red[9][8], float s_pre[4]) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const float *pin = post + size_t(t) * 4;
    const float pin_arr[4] = {pin[0], pin[1], pin[2], pin[3]};
    float4 *x4 = reinterpret_cast<float4 *>(x + size_t(t) * 12288);
    const float4 *s4 = reinterpret_cast<const float4 *>(s_buf);

    float ss = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    const uint2 *w0 = reinterpret_cast<const uint2 *>(hc_fn + size_t(0) * 12288);
    const uint2 *w1 = reinterpret_cast<const uint2 *>(hc_fn + size_t(1) * 12288);
    const uint2 *w2 = reinterpret_cast<const uint2 *>(hc_fn + size_t(2) * 12288);
    const uint2 *w3 = reinterpret_cast<const uint2 *>(hc_fn + size_t(3) * 12288);
    const uint2 *w4 = reinterpret_cast<const uint2 *>(hc_fn + size_t(4) * 12288);
    const uint2 *w5 = reinterpret_cast<const uint2 *>(hc_fn + size_t(5) * 12288);
    const uint2 *w6 = reinterpret_cast<const uint2 *>(hc_fn + size_t(6) * 12288);
    const uint2 *w7 = reinterpret_cast<const uint2 *>(hc_fn + size_t(7) * 12288);
    auto acc4 = [](float acc, const float4 &xv, const uint2 &wv) -> float {
        acc = fmaf(xv.x, bf16_to_f32(wv.x & 0xFFFFu), acc);
        acc = fmaf(xv.y, bf16_to_f32(wv.x >> 16), acc);
        acc = fmaf(xv.z, bf16_to_f32(wv.y & 0xFFFFu), acc);
        return fmaf(xv.w, bf16_to_f32(wv.y >> 16), acc);
    };
    for (int i = tid; i < 3072; i += 256) {
        const int j = i / 768;
        const float pj = pin_arr[j];
        const float4 sv = s4[i - j * 768];
        float4 xv = x4[i];
        xv.x += sv.x * pj;
        xv.y += sv.y * pj;
        xv.z += sv.z * pj;
        xv.w += sv.w * pj;
        x4[i] = xv;
        ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss))));
        d0 = acc4(d0, xv, w0[i]);
        d1 = acc4(d1, xv, w1[i]);
        d2 = acc4(d2, xv, w2[i]);
        d3 = acc4(d3, xv, w3[i]);
        d4 = acc4(d4, xv, w4[i]);
        d5 = acc4(d5, xv, w5[i]);
        d6 = acc4(d6, xv, w6[i]);
        d7 = acc4(d7, xv, w7[i]);
    }
    float vals[9] = {d0, d1, d2, d3, d4, d5, d6, d7, ss};
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        float v = vals[k];
        for (int off = 16; off; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) s_red[k][wave] = v;
    }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f;
        for (int w = 0; w < 8; ++w) ts += s_red[8][w];
        const float inv = rsqrtf(ts / 12288.0f + rms_eps);
        const float sc0 = hc_sc[0], sc1 = hc_sc[1];
        for (int r = 0; r < 8; ++r) {
            float td = 0.0f;
            for (int w = 0; w < 8; ++w) td += s_red[r][w];
            const float mix = td * inv;
            if (r < 4) s_pre[r] = hy_sig(mix * sc0 + hc_b[r]) + hc_eps;
            else post[size_t(t) * 4 + (r - 4)] = hc_mag * hy_sig(mix * sc1 + hc_b[r]) + hc_eps;
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const float *xt = x + size_t(t) * 12288;
    float *out = cur_norm + size_t(t) * 3072;
    float cs = 0.0f;
    float reg[12];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float v = xt[d] * p0 + xt[3072 + d] * p1 + xt[6144 + d] * p2 + xt[9216 + d] * p3;
        reg[k] = v;
        cs += v * v;
    }
    for (int off = 16; off; off >>= 1) cs += __shfl_xor(cs, off, 32);
    if (lane == 0) s_red[0][wave] = cs;
    __syncthreads();
    if (tid < 8) {
        float v = s_red[0][tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        if (tid == 0) s_red[0][0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_c = s_red[0][0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        out[d] = reg[k] * inv_c * bf16_to_f32(nw_next[d]);
    }
}

// Fused rms_norm_bf16(sub) + hc_post + next hc_pre_fused for hidden=3072 (Grid: T, Block: 256).
static __global__ void hy41_rms_norm_bf16_hc_post_pre_fused(
    float *__restrict__ x,
    const float *__restrict__ sub,
    const uint16_t *__restrict__ nw_post,
    float *__restrict__ post,
    const uint16_t *__restrict__ hc_fn,
    const float *__restrict__ hc_sc,
    const float *__restrict__ hc_b,
    const uint16_t *__restrict__ nw_next,
    float *__restrict__ cur_norm,
    float rms_eps, float hc_eps, float hc_mag) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float *st = sub + size_t(t) * 3072;
    __shared__ float s_buf[3072];
    __shared__ float s_red[9][8];
    __shared__ float s_pre[4];
    float reg[12], cs = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float v = st[d];
        reg[k] = v;
        cs += v * v;
    }
    for (int off = 16; off; off >>= 1) cs += __shfl_xor(cs, off, 32);
    if ((tid & 31) == 0) s_red[0][tid >> 5] = cs;
    __syncthreads();
    if (tid < 8) {
        float v = s_red[0][tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        if (tid == 0) s_red[0][0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_c = s_red[0][0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        s_buf[d] = reg[k] * inv_c * bf16_to_f32(nw_post[d]);
    }
    __syncthreads();
    hy41_hc_post_to_pre_fused_tail(
        x, s_buf, post, hc_fn, hc_sc, hc_b, nw_next, cur_norm,
        rms_eps, hc_eps, hc_mag, s_red, s_pre);
}

// Fused rms_norm_bf16(sub) + hc_post(x, sub, post) for hidden=3072 (Grid: T, Block: 256).
static __global__ void hy41_rms_norm_bf16_hc_post(
    float *__restrict__ x,
    const float *__restrict__ sub,
    const uint16_t *__restrict__ nw,
    const float *__restrict__ post,
    float rms_eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float *st = sub + size_t(t) * 3072;
    const float *p = post + size_t(t) * 4;
    const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    float *xt = x + size_t(t) * 12288;
    __shared__ float smem[8];
    float reg[12], cs = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float v = st[d];
        reg[k] = v;
        cs += v * v;
    }
    for (int off = 16; off; off >>= 1) cs += __shfl_xor(cs, off, 32);
    if (tid % 32 == 0) smem[tid / 32] = cs;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_c = smem[0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float s = reg[k] * inv_c * bf16_to_f32(nw[d]);
        xt[d]        += s * p0;
        xt[3072 + d] += s * p1;
        xt[6144 + d] += s * p2;
        xt[9216 + d] += s * p3;
    }
}

// Fused p2p_sum3_f16 + rms_norm_bf16 + hc_post + next hc_pre_fused for hidden=3072 (Grid: T, Block: 256).
static __global__ void hy41_p2p_sum3_f16_rms_hc_post_pre_fused(
    const _Float16 *__restrict__ a,
    const _Float16 *__restrict__ b,
    const _Float16 *__restrict__ c,
    const uint16_t *__restrict__ nw_post,
    float *__restrict__ post,
    float *__restrict__ x,
    const uint16_t *__restrict__ hc_fn,
    const float *__restrict__ hc_sc,
    const float *__restrict__ hc_b,
    const uint16_t *__restrict__ nw_next,
    float *__restrict__ cur_norm,
    float rms_eps, float hc_eps, float hc_mag,
    volatile uint32_t *p2p_flags = nullptr, int p2p_rank = 0,
    const uint32_t *p2p_bar = nullptr, uint32_t p2p_k = 0) {
    hy41_p2p_sync_blk(p2p_flags, p2p_rank, p2p_bar, p2p_k);
    const int t = blockIdx.x, tid = threadIdx.x;
    const size_t base = size_t(t) * 3072;
    __shared__ float s_buf[3072];
    __shared__ float s_red[9][8];
    __shared__ float s_pre[4];
    float reg[12], cs = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float v = float(a[base + d]) + float(b[base + d]) + float(c[base + d]);
        reg[k] = v;
        cs += v * v;
    }
    for (int off = 16; off; off >>= 1) cs += __shfl_xor(cs, off, 32);
    if ((tid & 31) == 0) s_red[0][tid >> 5] = cs;
    __syncthreads();
    if (tid < 8) {
        float v = s_red[0][tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        if (tid == 0) s_red[0][0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_c = s_red[0][0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        s_buf[d] = reg[k] * inv_c * bf16_to_f32(nw_post[d]);
    }
    __syncthreads();
    hy41_hc_post_to_pre_fused_tail(
        x, s_buf, post, hc_fn, hc_sc, hc_b, nw_next, cur_norm,
        rms_eps, hc_eps, hc_mag, s_red, s_pre);
}

// Fused p2p_sum3_f16 + rms_norm_bf16 + hc_post for hidden=3072 (Grid: T, Block: 256).
static __global__ void hy41_p2p_sum3_f16_rms_hc_post(
    const _Float16 *__restrict__ a,
    const _Float16 *__restrict__ b,
    const _Float16 *__restrict__ c,
    const uint16_t *__restrict__ nw,
    const float *__restrict__ post,
    float *__restrict__ x,
    float rms_eps,
    volatile uint32_t *p2p_flags = nullptr, int p2p_rank = 0,
    const uint32_t *p2p_bar = nullptr, uint32_t p2p_k = 0) {
    hy41_p2p_sync_blk(p2p_flags, p2p_rank, p2p_bar, p2p_k);
    const int t = blockIdx.x, tid = threadIdx.x;
    const size_t base = size_t(t) * 3072;
    const float *p = post + size_t(t) * 4;
    const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    float *xt = x + size_t(t) * 12288;
    __shared__ float smem[8];
    float reg[12], cs = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float v = float(a[base + d]) + float(b[base + d]) + float(c[base + d]);
        reg[k] = v;
        cs += v * v;
    }
    for (int off = 16; off; off >>= 1) cs += __shfl_xor(cs, off, 32);
    if (tid % 32 == 0) smem[tid / 32] = cs;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_c = smem[0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float s = reg[k] * inv_c * bf16_to_f32(nw[d]);
        xt[d]        += s * p0;
        xt[3072 + d] += s * p1;
        xt[6144 + d] += s * p2;
        xt[9216 + d] += s * p3;
    }
}

// Fused DFly p2p_sum3_f16 + rms_resid (Grid: B, Block: 256) and p2p_sum3_f16 + add_inplace.
// Fused DFly attention post-AR: sum3_f16 -> rms_norm(post_proj_ln) -> H += resid -> rms_norm(post_attn_ln) -> cur_out!
static __global__ void hy41_p2p_sum3_f16_dfly_rms_resid_norm(
    const _Float16 *__restrict__ a,
    const _Float16 *__restrict__ b,
    const _Float16 *__restrict__ c,
    const uint16_t *__restrict__ nw,
    const uint16_t *__restrict__ post_ln,
    float *__restrict__ H,
    float *__restrict__ cur_out,
    float rms_eps,
    volatile uint32_t *p2p_flags = nullptr, int p2p_rank = 0,
    const uint32_t *p2p_bar = nullptr, uint32_t p2p_k = 0) {
    hy41_p2p_sync_blk(p2p_flags, p2p_rank, p2p_bar, p2p_k);
    const int t = blockIdx.x, tid = threadIdx.x;
    const size_t base = size_t(t) * 3072;
    float *ht = H + base;
    float *ct = cur_out + base;
    __shared__ float smem[8];
    float reg[12], cs = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float v = float(a[base + d]) + float(b[base + d]) + float(c[base + d]);
        reg[k] = v;
        cs += v * v;
    }
    for (int off = 16; off; off >>= 1) cs += __shfl_xor(cs, off, 32);
    if (tid % 32 == 0) smem[tid / 32] = cs;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_c = smem[0];
    float hs = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float hv = ht[d] + reg[k] * inv_c * bf16_to_f32(nw[d]);
        ht[d] = hv;
        reg[k] = hv;
        hs += hv * hv;
    }
    for (int off = 16; off; off >>= 1) hs += __shfl_xor(hs, off, 32);
    __syncthreads();
    if (tid % 32 == 0) smem[tid / 32] = hs;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_h = smem[0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        ct[d] = reg[k] * inv_h * bf16_to_f32(post_ln[d]);
    }
}

// Fused DFly MLP post-AR: H += sum3_f16 -> rms_norm(next_ln) -> norm_out!
static __global__ void hy41_p2p_sum3_f16_add_rms_norm(
    const _Float16 *__restrict__ a,
    const _Float16 *__restrict__ b,
    const _Float16 *__restrict__ c,
    const uint16_t *__restrict__ next_ln,
    float *__restrict__ H,
    float *__restrict__ norm_out,
    float rms_eps,
    volatile uint32_t *p2p_flags = nullptr, int p2p_rank = 0,
    const uint32_t *p2p_bar = nullptr, uint32_t p2p_k = 0) {
    hy41_p2p_sync_blk(p2p_flags, p2p_rank, p2p_bar, p2p_k);
    const int t = blockIdx.x, tid = threadIdx.x;
    const size_t base = size_t(t) * 3072;
    float *ht = H + base;
    float *nt = norm_out + base;
    __shared__ float smem[8];
    float reg[12], hs = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float hv = ht[d] + (float(a[base + d]) + float(b[base + d]) + float(c[base + d]));
        ht[d] = hv;
        reg[k] = hv;
        hs += hv * hv;
    }
    for (int off = 16; off; off >>= 1) hs += __shfl_xor(hs, off, 32);
    if (tid % 32 == 0) smem[tid / 32] = hs;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_h = smem[0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        nt[d] = reg[k] * inv_h * bf16_to_f32(next_ln[d]);
    }
}

// Single-launch commit of speculative winner state (replaces 16 ungraphed end-of-step D2D copies).
static __global__ void hy41_spec_commit_state(
    const float *__restrict__ cur, float *__restrict__ h_prev,
    const int32_t *__restrict__ dfly_top_g_ver, int32_t *__restrict__ dfly_top_g,
    int n_acc, int dfly_layers, int dfly_block, bool copy_h, bool copy_tg,
    const int32_t *__restrict__ d_pos_gate = nullptr) {
    const int tid = threadIdx.x;
    const int b = blockIdx.x;
    const bool do_tg = d_pos_gate ? ((*d_pos_gate) >= 2048) : copy_tg;
    if (do_tg && b < dfly_layers) {
        const int32_t *src = dfly_top_g_ver + (size_t(b) * dfly_block + size_t(n_acc)) * 511;
        int32_t *dst = dfly_top_g + size_t(b) * 511;
        for (int i = tid; i < 511; i += 256) dst[i] = src[i];
    } else if (copy_h && b == dfly_layers) {
        const float *src = cur + size_t(n_acc) * 3072;
        for (int i = tid; i < 3072; i += 256) h_prev[i] = src[i];
    }
}

// Single-launch multi-slot Phase C commit: writes all S slots directly to slot_h_prev / slot_dfly_top_g
// (and mirrors active_slot into h_prev / dfly_top_g), eliminating up to 144 D2D copies in batched_step!
// Grid: (dfly_layers + (copy_h ? 1 : 0), S), Block: 256.
static __global__ void hy41_batch_commit_state(
    const float *__restrict__ cur,
    float *__restrict__ slot_h_prev,
    float *__restrict__ active_h_prev,
    const int32_t *__restrict__ dfly_top_g_ver,
    int32_t *__restrict__ slot_dfly_top_g,
    int32_t *__restrict__ active_dfly_top_g,
    const int32_t *__restrict__ d_vs,      // [S] vram_slot
    const int32_t *__restrict__ d_tok_idx, // [S] toff + n_acc[si]
    const int32_t *__restrict__ d_copy_tg, // [S] (pos_a[si] + n_acc[si]) >= 2048
    int active_slot, int dfly_layers, int dfly_block, bool copy_h) {
    const int tid = threadIdx.x;
    const int b = blockIdx.x;
    const int si = blockIdx.y;
    const int vs = d_vs[si];
    const int tok_idx = d_tok_idx[si];
    const bool is_active = (vs == active_slot);
    if (b < dfly_layers) {
        if (!d_copy_tg[si]) return;
        const int32_t *src = dfly_top_g_ver + (size_t(b) * dfly_block + size_t(tok_idx)) * 511;
        int32_t *dst_s = slot_dfly_top_g + (size_t(vs) * dfly_layers + size_t(b)) * 511;
        int32_t *dst_a = is_active ? (active_dfly_top_g + size_t(b) * 511) : nullptr;
        for (int i = tid; i < 511; i += 256) {
            const int32_t v = src[i];
            dst_s[i] = v;
            if (dst_a) dst_a[i] = v;
        }
    } else if (copy_h && b == dfly_layers) {
        const float *src = cur + size_t(tok_idx) * 3072;
        float *dst_s = slot_h_prev + size_t(vs) * 3072;
        float *dst_a = is_active ? active_h_prev : nullptr;
        for (int i = tid; i < 3072; i += 256) {
            const float v = src[i];
            dst_s[i] = v;
            if (dst_a) dst_a[i] = v;
        }
    }
}

// Exact per-chunk top-K extraction on GPU for temp>0, top_k<=32 (Grid: (16, rows), Block: 256).
// Each thread holds <=10 chunk logits in registers (1 HBM pass), then runs K fast register-max extractions.
static __global__ void hy41_logits_top_chunks(
    const float *__restrict__ logits, int vcnt, int vbeg, int K,
    float *__restrict__ out_val, int32_t *__restrict__ out_idx) {
    const int ch = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int n_chunks = gridDim.x;
    const int chunk_sz = (vcnt + n_chunks - 1) / n_chunks;
    const int start = ch * chunk_sz;
    const int end = min(vcnt, start + chunk_sz);
    const float *lt = logits + size_t(row) * vcnt;

    float vals[12];
    int32_t ids[12];
    int cnt = 0;
    for (int i = start + tid; i < end && cnt < 12; i += 256) {
        vals[cnt] = lt[i];
        ids[cnt] = vbeg + i;
        ++cnt;
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int wave = tid >> 5, lane = tid & 31;
    const size_t obase = (size_t(row) * n_chunks + ch) * K;
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int32_t bi = INT32_MAX;
        int bl = -1;
        for (int j = 0; j < cnt; ++j) {
            if (ids[j] < 0) continue;
            if (vals[j] > bv || (vals[j] == bv && ids[j] < bi)) {
                bv = vals[j]; bi = ids[j]; bl = j;
            }
        }
        for (int off = 16; off; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[wave] = bv; si[wave] = bi; }
        __syncthreads();
        if (tid < 8) {
            float wv = sv[tid];
            int32_t wi = si[tid];
            for (int off = 4; off; off >>= 1) {
                float ov = __shfl_xor(wv, off, 8);
                int32_t oi = __shfl_xor(wi, off, 8);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (tid == 0) {
                const int32_t out_i = (wi == INT32_MAX) ? -1 : wi;
                sv[0] = wv; si[0] = out_i;
                out_val[obase + k] = wv;
                out_idx[obase + k] = out_i;
            }
        }
        __syncthreads();
        const int32_t win = si[0];
        __syncthreads();
        if (bl >= 0 && ids[bl] == win) ids[bl] = -1;
    }
}

static __global__ void hy41_hc_head_norm(
    const float *__restrict__ x,
    const float *__restrict__ hc_fn,
    const float *__restrict__ hc_sc,
    const float *__restrict__ hc_b,
    const uint16_t *__restrict__ nw,
    float *__restrict__ out,
    float rms_eps, float hc_eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float *xt = x + size_t(t) * 12288;
    __shared__ float smem[8];
    __shared__ float s_pre[4];

    float ss = 0.0f;
    for (int i = tid; i < 12288; i += 256) { float v = xt[i]; ss += v * v; }
    for (int off = 16; off; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (tid % 32 == 0) smem[tid / 32] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[0] = rsqrtf(v / 12288.0f + rms_eps);
    }
    __syncthreads();
    const float inv_fl = smem[0];
    __syncthreads();

    float m[4] = {0, 0, 0, 0};
    for (int i = tid; i < 12288; i += 256) {
        const float xf = xt[i] * inv_fl;
#pragma unroll
        for (int r = 0; r < 4; ++r) m[r] = fmaf(hc_fn[size_t(r) * 12288 + i], xf, m[r]);
    }
    for (int r = 0; r < 4; ++r) {
        float v = m[r];
        for (int off = 16; off; off >>= 1) v += __shfl_xor(v, off, 32);
        if (tid % 32 == 0) smem[tid / 32] = v;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int w = 0; w < 8; ++w) s += smem[w];
            s_pre[r] = hy_sig(s * hc_sc[0] + hc_b[r]) + hc_eps;
        }
        __syncthreads();
    }

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float *yr = out + size_t(t) * 3072;
    float reg[12];
    float cs = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float v = xt[d] * p0 + xt[3072 + d] * p1 + xt[6144 + d] * p2 + xt[9216 + d] * p3;
        reg[k] = v;
        cs += v * v;
    }
    for (int off = 16; off; off >>= 1) cs += __shfl_xor(cs, off, 32);
    if (tid % 32 == 0) smem[tid / 32] = cs;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        if (tid == 0) smem[0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_c = smem[0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        yr[d] = reg[k] * inv_c * bf16_to_f32(nw[d]);
    }
}

static __global__ void hy41_rms_norm_bf16(
    const float *__restrict__ x,
    const uint16_t *__restrict__ w,
    float *__restrict__ y,
    int D, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float *xr = x + size_t(t) * D;
    float *yr = y + size_t(t) * D;
    __shared__ float smem[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) { float v = xr[i]; ss += v * v; }
    for (int off = 16; off; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (tid % 32 == 0) smem[tid / 32] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        smem[0] = rsqrtf(v / float(D) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < D; i += 256) yr[i] = xr[i] * inv * (w ? bf16_to_f32(w[i]) : 1.0f);
}

// ---------------------------------------------------------------------------
// Engram GPU kernels
// ---------------------------------------------------------------------------
static __global__ void hy41_engram_head_norm(
    const uint16_t *__restrict__ raw_bf16,
    const uint16_t *__restrict__ ln_w,
    const uint8_t *__restrict__ valid,
    float *__restrict__ out_f32) {
    const int t = blockIdx.x, ch = blockIdx.y, lane = threadIdx.x;
    const uint16_t *src = raw_bf16 + (size_t(t) * 16 + ch) * 96;
    const uint16_t *w = ln_w + ch * 96;
    float v0 = bf16_to_f32(src[lane]);
    float v1 = bf16_to_f32(src[lane + 32]);
    float v2 = bf16_to_f32(src[lane + 64]);
    float ss = v0 * v0 + v1 * v1 + v2 * v2;
    for (int off = 16; off; off >>= 1) ss += __shfl_xor(ss, off, 32);
    const float inv = rsqrtf(ss / 96.0f + 1.1920929e-7f) * (valid[t] ? 1.0f : 0.0f);
    float *dst = out_f32 + (size_t(t) * 16 + ch) * 96;
    dst[lane]      = v0 * inv * bf16_to_f32(w[lane]);
    dst[lane + 32] = v1 * inv * bf16_to_f32(w[lane + 32]);
    dst[lane + 64] = v2 * inv * bf16_to_f32(w[lane + 64]);
}

// 3-way sharded Engram: R0 computes gates[0..1], R1 computes gates[2..3], R2 computes base_v (2.5x faster, 0 extra barriers!)
static __global__ void hy41_engram_compute_gates2(
    const float *__restrict__ x,
    const float *__restrict__ kv2,
    const uint16_t *__restrict__ norm_k2,
    const uint16_t *__restrict__ norm_q2,
    const uint8_t *__restrict__ valid,
    float *__restrict__ gates_out,
    int j_off) {
    const int t = blockIdx.x, tid = threadIdx.x;
    if (!valid[t]) {
        if (tid == 0) gates_out[size_t(t) * 2] = -1.0f;
        return;
    }
    constexpr float EPS = 1.1920929e-7f;
    __shared__ float smem[8];
    for (int j_loc = 0; j_loc < 2; ++j_loc) {
        const int j = j_off + j_loc;
        const float *xs = x + (size_t(t) * 4 + j) * 3072;
        const float *key = kv2 + (size_t(t) * 2 + j_loc) * 3072;
        const uint16_t *nk = norm_k2 + j_loc * 3072;
        const uint16_t *nq = norm_q2 + j_loc * 3072;
        float sx = 0.0f, sk = 0.0f;
        for (int d = tid; d < 3072; d += 256) {
            float xv = xs[d], kvv = key[d];
            sx += xv * xv;
            sk += kvv * kvv;
        }
        for (int off = 16; off; off >>= 1) { sx += __shfl_xor(sx, off, 32); sk += __shfl_xor(sk, off, 32); }
        if (tid % 32 == 0) smem[tid / 32] = sx;
        __syncthreads();
        if (tid < 8) { float v = smem[tid]; for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8); if (tid == 0) smem[0] = rsqrtf(v / 3072.0f + EPS); }
        __syncthreads();
        const float xinv = smem[0];
        __syncthreads();
        if (tid % 32 == 0) smem[tid / 32] = sk;
        __syncthreads();
        if (tid < 8) { float v = smem[tid]; for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8); if (tid == 0) smem[0] = rsqrtf(v / 3072.0f + EPS); }
        __syncthreads();
        const float kinv = smem[0];
        __syncthreads();

        float dot = 0.0f;
        for (int d = tid; d < 3072; d += 256)
            dot += (xs[d] * xinv) * (key[d] * kinv) * (bf16_to_f32(nk[d]) * bf16_to_f32(nq[d]));
        for (int off = 16; off; off >>= 1) dot += __shfl_xor(dot, off, 32);
        if (tid % 32 == 0) smem[tid / 32] = dot;
        __syncthreads();
        if (tid < 8) {
            float v = smem[tid];
            for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
            float dotf = v * 0.018042195912175808f;
            float mag = sqrtf(fmaxf(fabsf(dotf), 1e-6f));
            if (tid == 0) gates_out[size_t(t) * 2 + j_loc] = hy_sig(dotf < 0.0f ? -mag : mag);
        }
        __syncthreads();
    }
}

static __global__ void hy41_engram_compute_basev(
    const float *__restrict__ val_in,
    const uint16_t *__restrict__ pre_gamma,
    const uint8_t *__restrict__ valid,
    uint16_t *__restrict__ base_v_bf16_out,
    float *__restrict__ base_v_f32_out) {
    const int t = blockIdx.x, tid = threadIdx.x;
    if (!valid[t]) return;
    constexpr float EPS = 1.1920929e-7f;
    const float *val = val_in + size_t(t) * 3072;
    __shared__ float smem[8];
    float sv = 0.0f;
    for (int d = tid; d < 3072; d += 256) { float v = val[d]; sv += v * v; }
    for (int off = 16; off; off >>= 1) sv += __shfl_xor(sv, off, 32);
    if (tid % 32 == 0) smem[tid / 32] = sv;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        if (tid == 0) smem[0] = rsqrtf(v / 3072.0f + EPS);
    }
    __syncthreads();
    const float vinv = smem[0];
    if (base_v_bf16_out) {
        uint16_t *bv_dst = base_v_bf16_out + size_t(t) * 3072;
        for (int d = tid; d < 3072; d += 256)
            bv_dst[d] = f32_to_bf16(val[d] * vinv * bf16_to_f32(pre_gamma[d]));
    } else if (base_v_f32_out) {
        float *bv_dst = base_v_f32_out + size_t(t) * 3072;
        for (int d = tid; d < 3072; d += 256)
            bv_dst[d] = val[d] * vinv * bf16_to_f32(pre_gamma[d]);
    }
}

static __global__ void hy41_engram_apply_sharded_bf16(
    float *__restrict__ x,
    const uint16_t *__restrict__ base_v_bf16,
    const float *__restrict__ g01,
    const float *__restrict__ g23,
    const uint16_t *__restrict__ hc_scales,
    int T) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (t >= T || d >= 3072) return;
    const float g0 = g01[size_t(t) * 2];
    if (g0 < 0.0f) return;
    const float bv = bf16_to_f32(base_v_bf16[size_t(t) * 3072 + d]);
    float *xt = x + size_t(t) * 12288;
    xt[d]        += bv * (g0                         + bf16_to_f32(hc_scales[d]));
    xt[3072 + d] += bv * (g01[size_t(t) * 2 + 1]     + bf16_to_f32(hc_scales[3072 + d]));
    xt[6144 + d] += bv * (g23[size_t(t) * 2 + 0]     + bf16_to_f32(hc_scales[6144 + d]));
    xt[9216 + d] += bv * (g23[size_t(t) * 2 + 1]     + bf16_to_f32(hc_scales[9216 + d]));
}

static __global__ void hy41_engram_apply_sharded_f32(
    float *__restrict__ x,
    const float *__restrict__ base_v_f32,
    const float *__restrict__ g01,
    const float *__restrict__ g23,
    const uint16_t *__restrict__ hc_scales,
    int T) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (t >= T || d >= 3072) return;
    const float g0 = g01[size_t(t) * 2];
    if (g0 < 0.0f) return;
    const float bv = base_v_f32[size_t(t) * 3072 + d];
    float *xt = x + size_t(t) * 12288;
    xt[d]        += bv * (g0                         + bf16_to_f32(hc_scales[d]));
    xt[3072 + d] += bv * (g01[size_t(t) * 2 + 1]     + bf16_to_f32(hc_scales[3072 + d]));
    xt[6144 + d] += bv * (g23[size_t(t) * 2 + 0]     + bf16_to_f32(hc_scales[6144 + d]));
    xt[9216 + d] += bv * (g23[size_t(t) * 2 + 1]     + bf16_to_f32(hc_scales[9216 + d]));
}

// ---------------------------------------------------------------------------
// Fast BF16 GEMV (M=1) + RDNA4 WMMA BF16 Prefill GEMM (M>=16)
// ---------------------------------------------------------------------------
template <typename OutT = float>
static __global__ void hy41_gemv_bf16(
    const float *__restrict__ X,
    const uint16_t *__restrict__ W,
    const uint16_t *__restrict__ bias,
    OutT *__restrict__ Y,
    int N, int K, bool add_out,
    const int32_t *__restrict__ d_pos_gate = nullptr,
    int min_pos = 0) {
    if (d_pos_gate && ((*d_pos_gate) + 1 <= min_pos)) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wave;
    if (n >= N) return;
    const uint16_t *wr = W + size_t(n) * K;
    const int k8 = K >> 3;
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    const uint4 *w8 = reinterpret_cast<const uint4 *>(wr);
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const float4 xa = x4[2 * i];
        const float4 xb = x4[2 * i + 1];
        const uint4 wv = w8[i];
        acc = fmaf(xa.x, bf16_to_f32(wv.x & 0xFFFFu), acc);
        acc = fmaf(xa.y, bf16_to_f32(wv.x >> 16), acc);
        acc = fmaf(xa.z, bf16_to_f32(wv.y & 0xFFFFu), acc);
        acc = fmaf(xa.w, bf16_to_f32(wv.y >> 16), acc);
        acc = fmaf(xb.x, bf16_to_f32(wv.z & 0xFFFFu), acc);
        acc = fmaf(xb.y, bf16_to_f32(wv.z >> 16), acc);
        acc = fmaf(xb.z, bf16_to_f32(wv.w & 0xFFFFu), acc);
        acc = fmaf(xb.w, bf16_to_f32(wv.w >> 16), acc);
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) {
        if (bias) acc += bf16_to_f32(bias[n]);
        if (add_out) Y[n] = OutT(float(Y[n]) + acc);
        else Y[n] = OutT(acc);
    }
}

// High-occupancy batched BF16 GEMV for small M (T=2..8):
// 4 rows/block (full 64-CU saturation even at N=512!), zero LDS, zero syncthreads, 1x W read for all M tokens!
template <int M, typename OutT = float>
static __global__ void hy41_gemv_bf16_m(
    const float *__restrict__ X,
    const uint16_t *__restrict__ W,
    const uint16_t *__restrict__ bias,
    OutT *__restrict__ Y,
    int N, int K, bool add_out,
    const int32_t *__restrict__ d_pos_gate = nullptr,
    int min_pos = 0) {
    if (d_pos_gate && ((*d_pos_gate) + M <= min_pos)) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wave;
    if (n >= N) return;
    const int k8 = K >> 3;
    const int k4 = K >> 2;
    const uint4 *w8 = reinterpret_cast<const uint4 *>(W + size_t(n) * K);
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const uint4 wv = w8[i];
        const float w0 = bf16_to_f32(wv.x & 0xFFFFu), w1 = bf16_to_f32(wv.x >> 16);
        const float w2 = bf16_to_f32(wv.y & 0xFFFFu), w3 = bf16_to_f32(wv.y >> 16);
        const float w4 = bf16_to_f32(wv.z & 0xFFFFu), w5 = bf16_to_f32(wv.z >> 16);
        const float w6 = bf16_to_f32(wv.w & 0xFFFFu), w7 = bf16_to_f32(wv.w >> 16);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xa = x4[size_t(m) * k4 + 2 * i];
            const float4 xb = x4[size_t(m) * k4 + 2 * i + 1];
            float a = acc[m];
            a = fmaf(xa.x, w0, a); a = fmaf(xa.y, w1, a);
            a = fmaf(xa.z, w2, a); a = fmaf(xa.w, w3, a);
            a = fmaf(xb.x, w4, a); a = fmaf(xb.y, w5, a);
            a = fmaf(xb.z, w6, a); a = fmaf(xb.w, w7, a);
            acc[m] = a;
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        for (int off = 16; off; off >>= 1) a += __shfl_xor(a, off, 32);
        if (lane == 0) {
            if (bias) a += bf16_to_f32(bias[n]);
            if (add_out) Y[size_t(m) * N + n] = OutT(float(Y[size_t(m) * N + n]) + a);
            else Y[size_t(m) * N + n] = OutT(a);
        }
    }
}

// Fused 2-way BF16 GEMV sharing input X (DFly q_a + kv_a, bit-exact with separate hy41_gemv_bf16_m launches!).
template <int M>
static __global__ void hy41_gemv_bf16_qk_m(
    const float *__restrict__ X,
    const uint16_t *__restrict__ W0, float *__restrict__ Y0, int N0,
    const uint16_t *__restrict__ W1, float *__restrict__ Y1, int N1,
    int K) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b0 = N0 >> 2;
    const uint16_t *W; float *Y; int N; int n;
    if (int(blockIdx.x) < b0) {
        W = W0; Y = Y0; N = N0; n = int(blockIdx.x) * 4 + wave;
    } else {
        W = W1; Y = Y1; N = N1; n = (int(blockIdx.x) - b0) * 4 + wave;
        if (n >= N1) return;
    }
    const int k8 = K >> 3;
    const int k4 = K >> 2;
    const uint4 *w8 = reinterpret_cast<const uint4 *>(W + size_t(n) * K);
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const uint4 wv = w8[i];
        const float w0 = bf16_to_f32(wv.x & 0xFFFFu), w1 = bf16_to_f32(wv.x >> 16);
        const float w2 = bf16_to_f32(wv.y & 0xFFFFu), w3 = bf16_to_f32(wv.y >> 16);
        const float w4 = bf16_to_f32(wv.z & 0xFFFFu), w5 = bf16_to_f32(wv.z >> 16);
        const float w6 = bf16_to_f32(wv.w & 0xFFFFu), w7 = bf16_to_f32(wv.w >> 16);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xa = x4[size_t(m) * k4 + 2 * i];
            const float4 xb = x4[size_t(m) * k4 + 2 * i + 1];
            float a = acc[m];
            a = fmaf(xa.x, w0, a); a = fmaf(xa.y, w1, a);
            a = fmaf(xa.z, w2, a); a = fmaf(xa.w, w3, a);
            a = fmaf(xb.x, w4, a); a = fmaf(xb.y, w5, a);
            a = fmaf(xb.z, w6, a); a = fmaf(xb.w, w7, a);
            acc[m] = a;
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        for (int off = 16; off; off >>= 1) a += __shfl_xor(a, off, 32);
        if (lane == 0) Y[size_t(m) * N + n] = a;
    }
}

// Fused BF16 gate + up + SwiGLU GEMV for decode/verify (M=1..8): 1x X read, -2 launches/layer!
template <int M>
static __global__ void hy41_gemv_bf16_swiglu_m(
    const float *__restrict__ X,
    const uint16_t *__restrict__ Wg,
    const uint16_t *__restrict__ Wu,
    float *__restrict__ Y,
    int N, int K) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wave;
    if (n >= N) return;
    const int k8 = K >> 3;
    const int k4 = K >> 2;
    const uint4 *wg8 = reinterpret_cast<const uint4 *>(Wg + size_t(n) * K);
    const uint4 *wu8 = reinterpret_cast<const uint4 *>(Wu + size_t(n) * K);
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    float ag[M], au[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
    for (int i = lane; i < k8; i += 32) {
        const uint4 gv = wg8[i], uv = wu8[i];
        const float g0 = bf16_to_f32(gv.x & 0xFFFFu), g1 = bf16_to_f32(gv.x >> 16);
        const float g2 = bf16_to_f32(gv.y & 0xFFFFu), g3 = bf16_to_f32(gv.y >> 16);
        const float g4 = bf16_to_f32(gv.z & 0xFFFFu), g5 = bf16_to_f32(gv.z >> 16);
        const float g6 = bf16_to_f32(gv.w & 0xFFFFu), g7 = bf16_to_f32(gv.w >> 16);
        const float u0 = bf16_to_f32(uv.x & 0xFFFFu), u1 = bf16_to_f32(uv.x >> 16);
        const float u2 = bf16_to_f32(uv.y & 0xFFFFu), u3 = bf16_to_f32(uv.y >> 16);
        const float u4 = bf16_to_f32(uv.z & 0xFFFFu), u5 = bf16_to_f32(uv.z >> 16);
        const float u6 = bf16_to_f32(uv.w & 0xFFFFu), u7 = bf16_to_f32(uv.w >> 16);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xa = x4[size_t(m) * k4 + 2 * i];
            const float4 xb = x4[size_t(m) * k4 + 2 * i + 1];
            float a = ag[m];
            a = fmaf(xa.x, g0, a); a = fmaf(xa.y, g1, a); a = fmaf(xa.z, g2, a); a = fmaf(xa.w, g3, a);
            a = fmaf(xb.x, g4, a); a = fmaf(xb.y, g5, a); a = fmaf(xb.z, g6, a); a = fmaf(xb.w, g7, a);
            ag[m] = a;
            float b = au[m];
            b = fmaf(xa.x, u0, b); b = fmaf(xa.y, u1, b); b = fmaf(xa.z, u2, b); b = fmaf(xa.w, u3, b);
            b = fmaf(xb.x, u4, b); b = fmaf(xb.y, u5, b); b = fmaf(xb.z, u6, b); b = fmaf(xb.w, u7, b);
            au[m] = b;
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float a = ag[m], b = au[m];
        for (int off = 16; off; off >>= 1) {
            a += __shfl_xor(a, off, 32);
            b += __shfl_xor(b, off, 32);
        }
        if (lane == 0) Y[size_t(m) * N + n] = hy_silu(a) * b;
    }
}

// Fast LDS-coalesced RDNA4 WMMA BF16 GEMM for 2 <= M <= 16 (DFly 2.1 B=7 & Verify T=8): 64x16 tile, 5 KB LDS!
// Grid: (ceil(N/64), 1), block: 128 threads.
static __global__ void hy41_gemm_bf16_wmma_m16(
    const float *__restrict__ X,
    const uint16_t *__restrict__ W,
    const uint16_t *__restrict__ bias,
    float *__restrict__ Y,
    int M, int N, int K, bool add_out) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int bn = blockIdx.x * 64;
    if (bn >= N) return;

    __shared__ uint16_t sW[64][40]; // 5.0 KB (+8 pad, 16B-aligned bank-free native BF16)
    __shared__ uint16_t sX[16][40]; // 1.25 KB

    Float8 acc{};
    const int w_col = (tid & 3) * 8;
    const int w_row0 = tid >> 2;
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int wr = w_row0 + pass * 32;
            const int gn = bn + wr;
            uint4 wv = {0, 0, 0, 0};
            if (gn < N) __builtin_memcpy(&wv, W + size_t(gn) * K + k0 + w_col, 16);
            __builtin_memcpy(&sW[wr][w_col], &wv, 16);
        }
        if (tid < 64) {
            const int xr = tid >> 2;
            const int xc = (tid & 3) * 8;
            uint16_t xb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (xr < M) {
                Float8 xf;
                __builtin_memcpy(&xf, X + size_t(xr) * K + k0 + xc, sizeof(Float8));
#pragma unroll
                for (int i = 0; i < 8; ++i) xb[i] = f32_to_bf16(xf[i]);
            }
            __builtin_memcpy(&sX[xr][xc], xb, 16);
        }
        __syncthreads();

        const int wr = wave * 16 + r;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kc = sub * 16 + half;
            Bf16_8 wb, xb;
            __builtin_memcpy(&wb, &sW[wr][kc], 16);
            __builtin_memcpy(&xb, &sX[r][kc], 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wb, xb, acc);
        }
        __syncthreads();
    }

    const int n0 = bn + wave * 16;
    if (r < M) {
        float *yr = Y + size_t(r) * N + n0 + half;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (n0 + half + i < N) {
                float v = acc[i] + (bias ? bf16_to_f32(bias[n0 + half + i]) : 0.0f);
                if (add_out) yr[i] += v; else yr[i] = v;
            }
        }
    }
}

// Native gfx1201 BF16 WMMA GEMM: 64 output rows x 64 tokens per block!
// ZERO weight conversion (direct uint4 BF16 copy into LDS -> native wmma_f32_16x16x16_bf16_w32_gfx12)!
// Grid: (ceil(N/64), ceil(M/64)), block: 128 threads.
static __global__ void hy41_gemm_bf16_wmma(
    const float *__restrict__ X,
    const uint16_t *__restrict__ W,
    const uint16_t *__restrict__ bias,
    float *__restrict__ Y,
    int M, int N, int K, bool add_out) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int bn = blockIdx.x * 64;
    const int bm = blockIdx.y * 64;
    if (bn >= N || bm >= M) return;

    __shared__ uint16_t sW[64][40]; // 5 KB (+8 pad, bank-free BF16)
    __shared__ uint16_t sX[64][40]; // 5 KB (+8 pad, bank-free BF16)

    Float8 acc0{}, acc1{}, acc2{}, acc3{};
    const int w_col = (tid & 3) * 8;
    const int w_row0 = tid >> 2;
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int wr = w_row0 + pass * 32;
            const int gn = bn + wr;
            uint4 wv = {0, 0, 0, 0};
            if (gn < N) __builtin_memcpy(&wv, W + size_t(gn) * K + k0 + w_col, 16);
            __builtin_memcpy(&sW[wr][w_col], &wv, 16);
        }
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int xr = w_row0 + pass * 32;
            const int gm = bm + xr;
            uint16_t xb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (gm < M) {
                Float8 xf;
                __builtin_memcpy(&xf, X + size_t(gm) * K + k0 + w_col, sizeof(Float8));
#pragma unroll
                for (int i = 0; i < 8; ++i) xb[i] = f32_to_bf16(xf[i]);
            }
            __builtin_memcpy(&sX[xr][w_col], xb, 16);
        }
        __syncthreads();

        const int wr = wave * 16 + r;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kc = sub * 16 + half;
            Bf16_8 wb, xb0, xb1, xb2, xb3;
            __builtin_memcpy(&wb,  &sW[wr][kc], 16);
            __builtin_memcpy(&xb0, &sX[r][kc], 16);
            __builtin_memcpy(&xb1, &sX[16 + r][kc], 16);
            __builtin_memcpy(&xb2, &sX[32 + r][kc], 16);
            __builtin_memcpy(&xb3, &sX[48 + r][kc], 16);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wb, xb0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wb, xb1, acc1);
            acc2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wb, xb2, acc2);
            acc3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wb, xb3, acc3);
        }
        __syncthreads();
    }

    const int n0 = bn + wave * 16;
    const bool full_n = (n0 + half + 7 < N);
    Float8 bv{};
    if (bias) {
        if (full_n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) bv[i] = bf16_to_f32(bias[n0 + half + i]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) bv[i] = (n0 + half + i < N) ? bf16_to_f32(bias[n0 + half + i]) : 0.0f;
        }
    }
    const Float8 accs[4] = {acc0, acc1, acc2, acc3};
    if (full_n) {
        if (add_out) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int gm = bm + t * 16 + r;
                if (gm < M) {
                    float *yr = Y + size_t(gm) * N + n0 + half;
                    Float8 d;
                    __builtin_memcpy(&d, yr, sizeof(Float8));
                    d += accs[t] + bv;
                    __builtin_memcpy(yr, &d, sizeof(Float8));
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int gm = bm + t * 16 + r;
                if (gm < M) {
                    Float8 d = accs[t] + bv;
                    __builtin_memcpy(Y + size_t(gm) * N + n0 + half, &d, sizeof(Float8));
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int gm = bm + t * 16 + r;
            if (gm < M) {
                float *yr = Y + size_t(gm) * N + n0 + half;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (n0 + half + i < N) {
                        float v = accs[t][i] + bv[i];
                        if (add_out) yr[i] += v; else yr[i] = v;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fast MXFP8 GEMV (gfx1201 hardware v_cvt_pk_f32_fp8, 0 LDS) + RDNA4 WMMA MXFP8 Prefill GEMM
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float dot_fp8_u32_f4(uint32_t w, float4 x) {
    const Float2 lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, 0);
    const Float2 hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, 1);
    float s = lo[0] * x.x;
    s = fmaf(lo[1], x.y, s);
    s = fmaf(hi[0], x.z, s);
    s = fmaf(hi[1], x.w, s);
    return s;
}

template <typename OutT = float>
static __global__ void hy41_gemv_mxfp8(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W,
    const uint8_t *__restrict__ S,
    OutT *__restrict__ Y,
    int N, int K, bool add_out, int K_stride = 0) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wave;
    if (n >= N) return;
    const int nblk = K >> 5;
    const int ks = K_stride ? K_stride : K;
    const uint4 *w16 = reinterpret_cast<const uint4 *>(W + size_t(n) * ks);
    const uint8_t *sr = S + size_t(n) * (ks >> 5);
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    float acc = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const float sc = e8m0_to_f32(sr[b]);
        const uint4 wa = w16[2 * b];
        const uint4 wb = w16[2 * b + 1];
        const int xb = b << 3;
        float s = dot_fp8_u32_f4(wa.x, x4[xb + 0])
                + dot_fp8_u32_f4(wa.y, x4[xb + 1])
                + dot_fp8_u32_f4(wa.z, x4[xb + 2])
                + dot_fp8_u32_f4(wa.w, x4[xb + 3])
                + dot_fp8_u32_f4(wb.x, x4[xb + 4])
                + dot_fp8_u32_f4(wb.y, x4[xb + 5])
                + dot_fp8_u32_f4(wb.z, x4[xb + 6])
                + dot_fp8_u32_f4(wb.w, x4[xb + 7]);
        acc = fmaf(sc, s, acc);
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) {
        if (add_out) Y[n] = OutT(float(Y[n]) + acc);
        else Y[n] = OutT(acc);
    }
}

// Fused 2-way or 3-way MXFP8 GEMV sharing input X (q_a + kv_a + optional gate, bit-exact with separate launches!).
static __global__ void hy41_gemv_mxfp8_qkg(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W0, const uint8_t *__restrict__ S0, float *__restrict__ Y0, int N0,
    const uint8_t *__restrict__ W1, const uint8_t *__restrict__ S1, float *__restrict__ Y1, int N1,
    const uint8_t *__restrict__ W2, const uint8_t *__restrict__ S2, float *__restrict__ Y2, int N2,
    int K) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b0 = N0 >> 2, b1 = N1 >> 2;
    const uint8_t *W; const uint8_t *S; float *Y; int n;
    if (int(blockIdx.x) < b0) {
        W = W0; S = S0; Y = Y0; n = int(blockIdx.x) * 4 + wave;
    } else if (int(blockIdx.x) < b0 + b1) {
        W = W1; S = S1; Y = Y1; n = (int(blockIdx.x) - b0) * 4 + wave;
    } else {
        W = W2; S = S2; Y = Y2; n = (int(blockIdx.x) - b0 - b1) * 4 + wave;
        if (n >= N2) return;
    }
    const int nblk = K >> 5;
    const uint4 *w16 = reinterpret_cast<const uint4 *>(W + size_t(n) * K);
    const uint8_t *sr = S + size_t(n) * nblk;
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    float acc = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const float sc = e8m0_to_f32(sr[b]);
        const uint4 wa = w16[2 * b];
        const uint4 wb = w16[2 * b + 1];
        const int xb = b << 3;
        float s = dot_fp8_u32_f4(wa.x, x4[xb + 0])
                + dot_fp8_u32_f4(wa.y, x4[xb + 1])
                + dot_fp8_u32_f4(wa.z, x4[xb + 2])
                + dot_fp8_u32_f4(wa.w, x4[xb + 3])
                + dot_fp8_u32_f4(wb.x, x4[xb + 4])
                + dot_fp8_u32_f4(wb.y, x4[xb + 5])
                + dot_fp8_u32_f4(wb.z, x4[xb + 6])
                + dot_fp8_u32_f4(wb.w, x4[xb + 7]);
        acc = fmaf(sc, s, acc);
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[n] = acc;
}

template <int M>
static __global__ void hy41_gemv_mxfp8_qkg_m(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W0, const uint8_t *__restrict__ S0, float *__restrict__ Y0, int N0,
    const uint8_t *__restrict__ W1, const uint8_t *__restrict__ S1, float *__restrict__ Y1, int N1,
    const uint8_t *__restrict__ W2, const uint8_t *__restrict__ S2, float *__restrict__ Y2, int N2,
    int K) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b0 = N0 >> 2, b1 = N1 >> 2;
    const uint8_t *W; const uint8_t *S; float *Y; int N; int n;
    if (int(blockIdx.x) < b0) {
        W = W0; S = S0; Y = Y0; N = N0; n = int(blockIdx.x) * 4 + wave;
    } else if (int(blockIdx.x) < b0 + b1) {
        W = W1; S = S1; Y = Y1; N = N1; n = (int(blockIdx.x) - b0) * 4 + wave;
    } else {
        W = W2; S = S2; Y = Y2; N = N2; n = (int(blockIdx.x) - b0 - b1) * 4 + wave;
        if (n >= N2) return;
    }
    const int nblk = K >> 5;
    const int k4 = K >> 2;
    const uint4 *w16 = reinterpret_cast<const uint4 *>(W + size_t(n) * K);
    const uint8_t *sr = S + size_t(n) * nblk;
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const float sc = e8m0_to_f32(sr[b]);
        const uint4 wa = w16[2 * b];
        const uint4 wb = w16[2 * b + 1];
        const uint32_t words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        const int xb = b << 3;
        float s[M];
#pragma unroll
        for (int m = 0; m < M; ++m) s[m] = 0.0f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t w = words[g];
            const Float2 lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, 0);
            const Float2 hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, 1);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 xv = x4[size_t(m) * k4 + xb + g];
                s[m] = fmaf(lo[0], xv.x, fmaf(lo[1], xv.y, fmaf(hi[0], xv.z, fmaf(hi[1], xv.w, s[m]))));
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = fmaf(sc, s[m], acc[m]);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        for (int off = 16; off; off >>= 1) acc[m] += __shfl_xor(acc[m], off, 32);
        if (lane == 0) Y[size_t(m) * N + n] = acc[m];
    }
}

// High-occupancy batched MXFP8 GEMV for small M (DFly B=7 & Verify T=8):
// 4 rows/block, hardware v_cvt_pk_f32_fp8 (0 LDS, 0 LUT traffic), 1x W for all M tokens!
template <int M, typename OutT = float>
static __global__ void hy41_gemv_mxfp8_m(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W,
    const uint8_t *__restrict__ S,
    OutT *__restrict__ Y,
    int N, int K, bool add_out, int K_stride = 0) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wave;
    if (n >= N) return;
    const int nblk = K >> 5;
    const int k4 = K >> 2;
    const int ks = K_stride ? K_stride : K;
    const uint4 *w16 = reinterpret_cast<const uint4 *>(W + size_t(n) * ks);
    const uint8_t *sr = S + size_t(n) * (ks >> 5);
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const float sc = e8m0_to_f32(sr[b]);
        const uint4 wa = w16[2 * b];
        const uint4 wb = w16[2 * b + 1];
        const uint32_t words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        const int xb = b << 3;
        float s[M];
#pragma unroll
        for (int m = 0; m < M; ++m) s[m] = 0.0f;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t w = words[g];
            const Float2 lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, 0);
            const Float2 hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, 1);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 xv = x4[size_t(m) * k4 + xb + g];
                s[m] = fmaf(lo[0], xv.x, fmaf(lo[1], xv.y, fmaf(hi[0], xv.z, fmaf(hi[1], xv.w, s[m]))));
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = fmaf(sc, s[m], acc[m]);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        for (int off = 16; off; off >>= 1) a += __shfl_xor(a, off, 32);
        if (lane == 0) {
            if (add_out) Y[size_t(m) * N + n] = OutT(float(Y[size_t(m) * N + n]) + a);
            else Y[size_t(m) * N + n] = OutT(a);
        }
    }
}

// 16-lane half-wave MXFP8 GEMV for K divisible by 512 (K=1024, 1536, 2560, 5632):
// 8 rows/block, 0 idle lanes on odd multiples of 16 blocks, exact 32-lane butterfly reduction order!
template <typename OutT = float>
static __global__ void hy41_gemv_mxfp8_hw16(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W,
    const uint8_t *__restrict__ S,
    OutT *__restrict__ Y,
    int N, int K, bool add_out, int K_stride = 0) {
    const int hw = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int n = blockIdx.x * 8 + hw;
    if (n >= N) return;
    const int nblk = K >> 5;
    const int ks = K_stride ? K_stride : K;
    const uint4 *w16 = reinterpret_cast<const uint4 *>(W + size_t(n) * ks);
    const uint8_t *sr = S + size_t(n) * (ks >> 5);
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    float acc_lo = 0.0f;
    for (int b = hl; b < nblk; b += 32) {
        const float sc = e8m0_to_f32(sr[b]);
        const uint4 wa = w16[2 * b];
        const uint4 wb = w16[2 * b + 1];
        const int xb = b << 3;
        float s = dot_fp8_u32_f4(wa.x, x4[xb + 0])
                + dot_fp8_u32_f4(wa.y, x4[xb + 1])
                + dot_fp8_u32_f4(wa.z, x4[xb + 2])
                + dot_fp8_u32_f4(wa.w, x4[xb + 3])
                + dot_fp8_u32_f4(wb.x, x4[xb + 4])
                + dot_fp8_u32_f4(wb.y, x4[xb + 5])
                + dot_fp8_u32_f4(wb.z, x4[xb + 6])
                + dot_fp8_u32_f4(wb.w, x4[xb + 7]);
        acc_lo = fmaf(sc, s, acc_lo);
    }
    float acc_hi = 0.0f;
    for (int b = hl + 16; b < nblk; b += 32) {
        const float sc = e8m0_to_f32(sr[b]);
        const uint4 wa = w16[2 * b];
        const uint4 wb = w16[2 * b + 1];
        const int xb = b << 3;
        float s = dot_fp8_u32_f4(wa.x, x4[xb + 0])
                + dot_fp8_u32_f4(wa.y, x4[xb + 1])
                + dot_fp8_u32_f4(wa.z, x4[xb + 2])
                + dot_fp8_u32_f4(wa.w, x4[xb + 3])
                + dot_fp8_u32_f4(wb.x, x4[xb + 4])
                + dot_fp8_u32_f4(wb.y, x4[xb + 5])
                + dot_fp8_u32_f4(wb.z, x4[xb + 6])
                + dot_fp8_u32_f4(wb.w, x4[xb + 7]);
        acc_hi = fmaf(sc, s, acc_hi);
    }
    float acc = acc_lo + acc_hi;
    for (int off = 8; off; off >>= 1) acc += __shfl_xor(acc, off, 16);
    if (hl == 0) {
        if (add_out) Y[n] = OutT(float(Y[n]) + acc);
        else Y[n] = OutT(acc);
    }
}

template <int M, typename OutT = float>
static __global__ void hy41_gemv_mxfp8_m_hw16(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W,
    const uint8_t *__restrict__ S,
    OutT *__restrict__ Y,
    int N, int K, bool add_out, int K_stride = 0) {
    const int hw = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int n = blockIdx.x * 8 + hw;
    if (n >= N) return;
    const int nblk = K >> 5;
    const int k4 = K >> 2;
    const int ks = K_stride ? K_stride : K;
    const uint4 *w16 = reinterpret_cast<const uint4 *>(W + size_t(n) * ks);
    const uint8_t *sr = S + size_t(n) * (ks >> 5);
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    float acc_lo[M], acc_hi[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }
    for (int b = hl; b < nblk; b += 32) {
        const float sc = e8m0_to_f32(sr[b]);
        const uint4 wa = w16[2 * b];
        const uint4 wb = w16[2 * b + 1];
        const uint32_t words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        const int xb = b << 3;
        float s[M];
#pragma unroll
        for (int m = 0; m < M; ++m) s[m] = 0.0f;
#pragma nounroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t w = words[g];
            const Float2 lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, 0);
            const Float2 hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, 1);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 xv = x4[size_t(m) * k4 + xb + g];
                s[m] = fmaf(lo[0], xv.x, fmaf(lo[1], xv.y, fmaf(hi[0], xv.z, fmaf(hi[1], xv.w, s[m]))));
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) acc_lo[m] = fmaf(sc, s[m], acc_lo[m]);
    }
    for (int b = hl + 16; b < nblk; b += 32) {
        const float sc = e8m0_to_f32(sr[b]);
        const uint4 wa = w16[2 * b];
        const uint4 wb = w16[2 * b + 1];
        const uint32_t words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        const int xb = b << 3;
        float s[M];
#pragma unroll
        for (int m = 0; m < M; ++m) s[m] = 0.0f;
#pragma nounroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t w = words[g];
            const Float2 lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, 0);
            const Float2 hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, 1);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 xv = x4[size_t(m) * k4 + xb + g];
                s[m] = fmaf(lo[0], xv.x, fmaf(lo[1], xv.y, fmaf(hi[0], xv.z, fmaf(hi[1], xv.w, s[m]))));
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) acc_hi[m] = fmaf(sc, s[m], acc_hi[m]);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float a = acc_lo[m] + acc_hi[m];
        for (int off = 8; off; off >>= 1) a += __shfl_xor(a, off, 16);
        if (hl == 0) {
            if (add_out) Y[size_t(m) * N + n] = OutT(float(Y[size_t(m) * N + n]) + a);
            else Y[size_t(m) * N + n] = OutT(a);
        }
    }
}

// 16-lane half-wave MXFP8 GEMV specialized for K == 512 (16 blocks, 8 rows/block, 0 idle lanes!).
template <typename OutT = float>
static __global__ void hy41_gemv_mxfp8_k512(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W,
    const uint8_t *__restrict__ S,
    OutT *__restrict__ Y,
    int N, bool add_out, int K_stride = 0) {
    const int hw = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int n = blockIdx.x * 8 + hw;
    if (n >= N) return;
    const int ks = K_stride ? K_stride : 512;
    const uint4 *w16 = reinterpret_cast<const uint4 *>(W + size_t(n) * ks);
    const uint8_t *sr = S + size_t(n) * (ks >> 5);
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    const int xb = hl << 3;
    const uint4 wa = w16[2 * hl];
    const uint4 wb = w16[2 * hl + 1];
    float s = dot_fp8_u32_f4(wa.x, x4[xb + 0])
            + dot_fp8_u32_f4(wa.y, x4[xb + 1])
            + dot_fp8_u32_f4(wa.z, x4[xb + 2])
            + dot_fp8_u32_f4(wa.w, x4[xb + 3])
            + dot_fp8_u32_f4(wb.x, x4[xb + 4])
            + dot_fp8_u32_f4(wb.y, x4[xb + 5])
            + dot_fp8_u32_f4(wb.z, x4[xb + 6])
            + dot_fp8_u32_f4(wb.w, x4[xb + 7]);
    float acc = e8m0_to_f32(sr[hl]) * s;
    for (int off = 8; off; off >>= 1) acc += __shfl_xor(acc, off, 16);
    if (hl == 0) {
        if (add_out) Y[n] = OutT(float(Y[n]) + acc);
        else Y[n] = OutT(acc);
    }
}

template <int M, typename OutT = float>
static __global__ void hy41_gemv_mxfp8_m_k512(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W,
    const uint8_t *__restrict__ S,
    OutT *__restrict__ Y,
    int N, bool add_out, int K_stride = 0) {
    const int hw = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int n = blockIdx.x * 8 + hw;
    if (n >= N) return;
    const int ks = K_stride ? K_stride : 512;
    const uint4 *w16 = reinterpret_cast<const uint4 *>(W + size_t(n) * ks);
    const uint8_t *sr = S + size_t(n) * (ks >> 5);
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    const float sc = e8m0_to_f32(sr[hl]);
    const uint4 wa = w16[2 * hl];
    const uint4 wb = w16[2 * hl + 1];
    const uint32_t words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    const int xb = hl << 3;
    float s[M];
#pragma unroll
    for (int m = 0; m < M; ++m) s[m] = 0.0f;
#pragma nounroll
    for (int g = 0; g < 8; ++g) {
        const uint32_t w = words[g];
        const Float2 lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, 0);
        const Float2 hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, 1);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xv = x4[size_t(m) * 128 + xb + g];
            s[m] = fmaf(lo[0], xv.x, fmaf(lo[1], xv.y, fmaf(hi[0], xv.z, fmaf(hi[1], xv.w, s[m]))));
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float a = sc * s[m];
        for (int off = 8; off; off >>= 1) a += __shfl_xor(a, off, 16);
        if (hl == 0) {
            if (add_out) Y[size_t(m) * N + n] = OutT(float(Y[size_t(m) * N + n]) + a);
            else Y[size_t(m) * N + n] = OutT(a);
        }
    }
}

// Fused MXFP8 gate + up + SwiGLU GEMV for DFly MLP (M=1..8): 1x X read, hardware v_cvt_pk_f32_fp8, 0 LDS!
template <int M>
static __global__ void hy41_gemv_mxfp8_swiglu_m(
    const float *__restrict__ X,
    const uint8_t *__restrict__ Wg, const uint8_t *__restrict__ Sg,
    const uint8_t *__restrict__ Wu, const uint8_t *__restrict__ Su,
    float *__restrict__ Y,
    int N, int K) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wave;
    if (n >= N) return;
    const int nblk = K >> 5;
    const int k4 = K >> 2;
    const uint4 *wg16 = reinterpret_cast<const uint4 *>(Wg + size_t(n) * K);
    const uint8_t *sg = Sg + size_t(n) * nblk;
    const uint4 *wu16 = reinterpret_cast<const uint4 *>(Wu + size_t(n) * K);
    const uint8_t *su = Su + size_t(n) * nblk;
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    float ag[M], au[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
    for (int b = lane; b < nblk; b += 32) {
        const float scg = e8m0_to_f32(sg[b]), scu = e8m0_to_f32(su[b]);
        const uint4 ga = wg16[2 * b], gb = wg16[2 * b + 1];
        const uint4 ua = wu16[2 * b], ub = wu16[2 * b + 1];
        const uint32_t gw[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
        const uint32_t uw[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
        const int xb = b << 3;
        float sg_m[M], su_m[M];
#pragma unroll
        for (int m = 0; m < M; ++m) { sg_m[m] = 0.0f; su_m[m] = 0.0f; }
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t w1 = gw[g], w2 = uw[g];
            const Float2 glo = __builtin_amdgcn_cvt_pk_f32_fp8(w1, 0);
            const Float2 ghi = __builtin_amdgcn_cvt_pk_f32_fp8(w1, 1);
            const Float2 ulo = __builtin_amdgcn_cvt_pk_f32_fp8(w2, 0);
            const Float2 uhi = __builtin_amdgcn_cvt_pk_f32_fp8(w2, 1);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 xv = x4[size_t(m) * k4 + xb + g];
                sg_m[m] = fmaf(glo[0], xv.x, fmaf(glo[1], xv.y, fmaf(ghi[0], xv.z, fmaf(ghi[1], xv.w, sg_m[m]))));
                su_m[m] = fmaf(ulo[0], xv.x, fmaf(ulo[1], xv.y, fmaf(uhi[0], xv.z, fmaf(uhi[1], xv.w, su_m[m]))));
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            ag[m] = fmaf(scg, sg_m[m], ag[m]);
            au[m] = fmaf(scu, su_m[m], au[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float a = ag[m], b = au[m];
        for (int off = 16; off; off >>= 1) {
            a += __shfl_xor(a, off, 32);
            b += __shfl_xor(b, off, 32);
        }
        if (lane == 0) Y[size_t(m) * N + n] = hy_silu(a) * b;
    }
}

// Fused MoE r_down (N0=1536, 16-lane hw16 -> z) + shared expert gate/up SwiGLU (N1=512, 32-lane -> mlp_u).
// Sharing rk.cur in L1/L2 eliminates 41 launches/step and 41 rk.cur reloads with exact 32-lane butterfly order!
template <int M>
static __global__ void hy41_gemv_mxfp8_rdown_shgu_m(
    const float *__restrict__ X,
    const uint8_t *__restrict__ Wr, const uint8_t *__restrict__ Sr, float *__restrict__ Yr, int N0,
    const uint8_t *__restrict__ Wg, const uint8_t *__restrict__ Sg,
    const uint8_t *__restrict__ Wu, const uint8_t *__restrict__ Su, float *__restrict__ Ys, int N1,
    int K) {
    const int b0 = N0 >> 3; // 192 blocks @ 8 rows/block
    const int nblk = K >> 5;
    const int k4 = K >> 2;
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    if (int(blockIdx.x) < b0) {
        const int hw = threadIdx.x >> 4;
        const int hl = threadIdx.x & 15;
        const int n = int(blockIdx.x) * 8 + hw;
        if (n >= N0) return;
        const uint4 *w16 = reinterpret_cast<const uint4 *>(Wr + size_t(n) * K);
        const uint8_t *sr = Sr + size_t(n) * nblk;
        if constexpr (M == 1) {
            float acc_lo = 0.0f;
            for (int b = hl; b < nblk; b += 32) {
                const float sc = e8m0_to_f32(sr[b]);
                const uint4 wa = w16[2 * b], wb = w16[2 * b + 1];
                const int xb = b << 3;
                float s = dot_fp8_u32_f4(wa.x, x4[xb + 0])
                        + dot_fp8_u32_f4(wa.y, x4[xb + 1])
                        + dot_fp8_u32_f4(wa.z, x4[xb + 2])
                        + dot_fp8_u32_f4(wa.w, x4[xb + 3])
                        + dot_fp8_u32_f4(wb.x, x4[xb + 4])
                        + dot_fp8_u32_f4(wb.y, x4[xb + 5])
                        + dot_fp8_u32_f4(wb.z, x4[xb + 6])
                        + dot_fp8_u32_f4(wb.w, x4[xb + 7]);
                acc_lo = fmaf(sc, s, acc_lo);
            }
            float acc_hi = 0.0f;
            for (int b = hl + 16; b < nblk; b += 32) {
                const float sc = e8m0_to_f32(sr[b]);
                const uint4 wa = w16[2 * b], wb = w16[2 * b + 1];
                const int xb = b << 3;
                float s = dot_fp8_u32_f4(wa.x, x4[xb + 0])
                        + dot_fp8_u32_f4(wa.y, x4[xb + 1])
                        + dot_fp8_u32_f4(wa.z, x4[xb + 2])
                        + dot_fp8_u32_f4(wa.w, x4[xb + 3])
                        + dot_fp8_u32_f4(wb.x, x4[xb + 4])
                        + dot_fp8_u32_f4(wb.y, x4[xb + 5])
                        + dot_fp8_u32_f4(wb.z, x4[xb + 6])
                        + dot_fp8_u32_f4(wb.w, x4[xb + 7]);
                acc_hi = fmaf(sc, s, acc_hi);
            }
            float a = acc_lo + acc_hi;
            for (int off = 8; off; off >>= 1) a += __shfl_xor(a, off, 16);
            if (hl == 0) Yr[n] = a;
            return;
        }
        float acc_lo[M], acc_hi[M];
#pragma unroll
        for (int m = 0; m < M; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }
        for (int b = hl; b < nblk; b += 32) {
            const float sc = e8m0_to_f32(sr[b]);
            const uint4 wa = w16[2 * b], wb = w16[2 * b + 1];
            const uint32_t words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            const int xb = b << 3;
            float s[M];
#pragma unroll
            for (int m = 0; m < M; ++m) s[m] = 0.0f;
#pragma nounroll
            for (int g = 0; g < 8; ++g) {
                const uint32_t w = words[g];
                const Float2 lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, 0);
                const Float2 hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, 1);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float4 xv = x4[size_t(m) * k4 + xb + g];
                    s[m] = fmaf(lo[0], xv.x, fmaf(lo[1], xv.y, fmaf(hi[0], xv.z, fmaf(hi[1], xv.w, s[m]))));
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc_lo[m] = fmaf(sc, s[m], acc_lo[m]);
        }
        for (int b = hl + 16; b < nblk; b += 32) {
            const float sc = e8m0_to_f32(sr[b]);
            const uint4 wa = w16[2 * b], wb = w16[2 * b + 1];
            const uint32_t words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            const int xb = b << 3;
            float s[M];
#pragma unroll
            for (int m = 0; m < M; ++m) s[m] = 0.0f;
#pragma nounroll
            for (int g = 0; g < 8; ++g) {
                const uint32_t w = words[g];
                const Float2 lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, 0);
                const Float2 hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, 1);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float4 xv = x4[size_t(m) * k4 + xb + g];
                    s[m] = fmaf(lo[0], xv.x, fmaf(lo[1], xv.y, fmaf(hi[0], xv.z, fmaf(hi[1], xv.w, s[m]))));
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc_hi[m] = fmaf(sc, s[m], acc_hi[m]);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float a = acc_lo[m] + acc_hi[m];
            for (int off = 8; off; off >>= 1) a += __shfl_xor(a, off, 16);
            if (hl == 0) Yr[size_t(m) * N0 + n] = a;
        }
    } else {
        const int wave = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int n = (int(blockIdx.x) - b0) * 4 + wave;
        if (n >= N1) return;
        const uint4 *wg16 = reinterpret_cast<const uint4 *>(Wg + size_t(n) * K);
        const uint8_t *sg = Sg + size_t(n) * nblk;
        const uint4 *wu16 = reinterpret_cast<const uint4 *>(Wu + size_t(n) * K);
        const uint8_t *su = Su + size_t(n) * nblk;
        float ag[M], au[M];
#pragma unroll
        for (int m = 0; m < M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
        for (int b = lane; b < nblk; b += 32) {
            const float scg = e8m0_to_f32(sg[b]), scu = e8m0_to_f32(su[b]);
            const uint4 ga = wg16[2 * b], gb = wg16[2 * b + 1];
            const uint4 ua = wu16[2 * b], ub = wu16[2 * b + 1];
            const uint32_t gw[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
            const uint32_t uw[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
            const int xb = b << 3;
            float sg_m[M], su_m[M];
#pragma unroll
            for (int m = 0; m < M; ++m) { sg_m[m] = 0.0f; su_m[m] = 0.0f; }
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const uint32_t w1 = gw[g], w2 = uw[g];
                const Float2 glo = __builtin_amdgcn_cvt_pk_f32_fp8(w1, 0);
                const Float2 ghi = __builtin_amdgcn_cvt_pk_f32_fp8(w1, 1);
                const Float2 ulo = __builtin_amdgcn_cvt_pk_f32_fp8(w2, 0);
                const Float2 uhi = __builtin_amdgcn_cvt_pk_f32_fp8(w2, 1);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float4 xv = x4[size_t(m) * k4 + xb + g];
                    sg_m[m] = fmaf(glo[0], xv.x, fmaf(glo[1], xv.y, fmaf(ghi[0], xv.z, fmaf(ghi[1], xv.w, sg_m[m]))));
                    su_m[m] = fmaf(ulo[0], xv.x, fmaf(ulo[1], xv.y, fmaf(uhi[0], xv.z, fmaf(uhi[1], xv.w, su_m[m]))));
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                ag[m] = fmaf(scg, sg_m[m], ag[m]);
                au[m] = fmaf(scu, su_m[m], au[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float a = ag[m], b = au[m];
            for (int off = 16; off; off >>= 1) {
                a += __shfl_xor(a, off, 32);
                b += __shfl_xor(b, off, 32);
            }
            if (lane == 0) Ys[size_t(m) * N1 + n] = hy_silu(a) * b;
        }
    }
}

// Fast LDS-coalesced RDNA4 WMMA MXFP8 GEMM for 2 <= M <= 16 (DFly 2.1 B=7 & Verify T=8): 64x16 tile, 5 KB LDS!
static __global__ void hy41_gemm_mxfp8_wmma_m16(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W,
    const uint8_t *__restrict__ S,
    float *__restrict__ Y,
    int M, int N, int K, bool add_out) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int bn = blockIdx.x * 64;
    if (bn >= N) return;

    __shared__ _Float16 sW[64][40]; // 5.0 KB (+8 pad: 16B-aligned ds_load_b128)
    __shared__ _Float16 sX[16][40]; // 1.25 KB
    const int nblk = K >> 5;

    Float8 acc{};
    const int w_col = (tid & 3) * 8;
    const int w_row0 = tid >> 2;
    for (int b = 0; b < nblk; ++b) {
        const int k0 = b * 32;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int wr = w_row0 + pass * 32;
            const int gn = bn + wr;
            _Float16 *dst = &sW[wr][w_col];
            if (gn < N) {
                const _Float16 sc_h = _Float16(e8m0_to_f32(S[size_t(gn) * nblk + b]));
                const Half2 hsc = {sc_h, sc_h};
                uint2 wv;
                __builtin_memcpy(&wv, W + size_t(gn) * K + k0 + w_col, 8);
                Half2 *dst2 = reinterpret_cast<Half2 *>(dst);
                dst2[0] = fp8x2_to_half2<0>(wv.x) * hsc;
                dst2[1] = fp8x2_to_half2<1>(wv.x) * hsc;
                dst2[2] = fp8x2_to_half2<0>(wv.y) * hsc;
                dst2[3] = fp8x2_to_half2<1>(wv.y) * hsc;
            } else {
                Half8 z{};
                __builtin_memcpy(dst, &z, 16);
            }
        }
        if (tid < 64) {
            const int xr = tid >> 2;
            const int xc = (tid & 3) * 8;
            Half8 xh{};
            if (xr < M) {
                Float8 xf;
                __builtin_memcpy(&xf, X + size_t(xr) * K + k0 + xc, sizeof(Float8));
                xh = __builtin_convertvector(xf, Half8);
            }
            __builtin_memcpy(&sX[xr][xc], &xh, 16);
        }
        __syncthreads();

        const int wr = wave * 16 + r;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kc = sub * 16 + half;
            Half8 wh, xh;
            __builtin_memcpy(&wh, &sW[wr][kc], 16);
            __builtin_memcpy(&xh, &sX[r][kc], 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, xh, acc);
        }
        __syncthreads();
    }

    const int n0 = bn + wave * 16;
    if (r < M) {
        float *yr = Y + size_t(r) * N + n0 + half;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (n0 + half + i < N) { if (add_out) yr[i] += acc[i]; else yr[i] = acc[i]; }
        }
    }
}

// Fused MXFP8 gate + up + SwiGLU WMMA GEMM (64x64, K_tile=32, 9 KB LDS -> 4 blocks/CU, 1x X read, 0 mlp_u HBM!).
// Grid: (ceil(N/64), ceil(M/64)), block: 128 threads. Bit-exact FP16 WMMA + FP32 hy_silu(g)*u.
static __global__ void hy41_gemm_mxfp8_wmma_swiglu(
    const float *__restrict__ X,
    const uint8_t *__restrict__ Wg, const uint8_t *__restrict__ Sg,
    const uint8_t *__restrict__ Wu, const uint8_t *__restrict__ Su,
    float *__restrict__ Y,
    int M, int N, int K) {
    const int bn = blockIdx.x * 64;
    const int bm = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int nblk = K >> 5;

    __shared__ _Float16 sWg[64][40]; // 5.0 KB (+8 pad: 16B-aligned ds_load_b128)
    __shared__ _Float16 sWu[64][40]; // 5.0 KB (+8 pad)
    __shared__ _Float16 sX[64][40];  // 5.0 KB (+8 pad, total 15.0 KB -> 4 blocks/CU)

    Float8 g0{}, g1{}, g2{}, g3{};
    Float8 u0{}, u1{}, u2{}, u3{};
    const int w_col = (tid & 3) * 8;
    const int w_row0 = tid >> 2;
    const int wr = wave * 16 + r;

    for (int b = 0; b < nblk; ++b) {
        const int k0 = b * 32;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int xr = w_row0 + pass * 32;
            const int gm = bm + xr;
            Half8 xh{};
            if (gm < M) {
                Float8 xf;
                __builtin_memcpy(&xf, X + size_t(gm) * K + k0 + w_col, sizeof(Float8));
                xh = __builtin_convertvector(xf, Half8);
            }
            __builtin_memcpy(&sX[xr][w_col], &xh, 16);
        }
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int row = w_row0 + pass * 32;
            const int gn = bn + row;
            _Float16 *dst_g = &sWg[row][w_col];
            _Float16 *dst_u = &sWu[row][w_col];
            if (gn < N) {
                const _Float16 sc_g = _Float16(e8m0_to_f32(Sg[size_t(gn) * nblk + b]));
                const _Float16 sc_u = _Float16(e8m0_to_f32(Su[size_t(gn) * nblk + b]));
                const Half2 hscg = {sc_g, sc_g};
                const Half2 hscu = {sc_u, sc_u};
                uint2 wvg, wvu;
                __builtin_memcpy(&wvg, Wg + size_t(gn) * K + k0 + w_col, 8);
                __builtin_memcpy(&wvu, Wu + size_t(gn) * K + k0 + w_col, 8);
                Half2 *dg2 = reinterpret_cast<Half2 *>(dst_g);
                Half2 *du2 = reinterpret_cast<Half2 *>(dst_u);
                dg2[0] = fp8x2_to_half2<0>(wvg.x) * hscg;
                dg2[1] = fp8x2_to_half2<1>(wvg.x) * hscg;
                dg2[2] = fp8x2_to_half2<0>(wvg.y) * hscg;
                dg2[3] = fp8x2_to_half2<1>(wvg.y) * hscg;
                du2[0] = fp8x2_to_half2<0>(wvu.x) * hscu;
                du2[1] = fp8x2_to_half2<1>(wvu.x) * hscu;
                du2[2] = fp8x2_to_half2<0>(wvu.y) * hscu;
                du2[3] = fp8x2_to_half2<1>(wvu.y) * hscu;
            } else {
                Half8 z{};
                __builtin_memcpy(dst_g, &z, 16);
                __builtin_memcpy(dst_u, &z, 16);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const int kc = kk + half;
            Half8 wg, wu, xh0, xh1, xh2, xh3;
            __builtin_memcpy(&wg,  &sWg[wr][kc], 16);
            __builtin_memcpy(&wu,  &sWu[wr][kc], 16);
            __builtin_memcpy(&xh0, &sX[r][kc], 16);
            __builtin_memcpy(&xh1, &sX[16 + r][kc], 16);
            __builtin_memcpy(&xh2, &sX[32 + r][kc], 16);
            __builtin_memcpy(&xh3, &sX[48 + r][kc], 16);
            g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wg, xh0, g0);
            g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wg, xh1, g1);
            g2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wg, xh2, g2);
            g3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wg, xh3, g3);
            u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wu, xh0, u0);
            u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wu, xh1, u1);
            u2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wu, xh2, u2);
            u3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wu, xh3, u3);
        }
        __syncthreads();
    }

    const int n_base = bn + wave * 16 + half;
    const Float8 gv[4] = {g0, g1, g2, g3};
    const Float8 uv[4] = {u0, u1, u2, u3};
    const bool full_n = (n_base + 7 < N);
    if (full_n) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int gm = bm + t * 16 + r;
            if (gm < M) {
                Float8 ov;
#pragma unroll
                for (int i = 0; i < 8; ++i) ov[i] = hy_silu(gv[t][i]) * uv[t][i];
                __builtin_memcpy(Y + size_t(gm) * N + n_base, &ov, sizeof(Float8));
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int gm = bm + t * 16 + r;
            if (gm < M) {
                float *dst = Y + size_t(gm) * N + n_base;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (n_base + i < N) dst[i] = hy_silu(gv[t][i]) * uv[t][i];
                }
            }
        }
    }
}

// LDS-coalesced RDNA4 WMMA MXFP8 GEMM: 128 output rows x 64 tokens per block, K_tile=32 (15.0 KB LDS, 2x X reuse!).
// OutMode: 0 = F32 Y, 1 = fused Q8_0 (o_proj, N%128==0), 2 = fused F16 into Y (r_down -> MoE grouped, N%128==0).
// Grid: (ceil(N/128), ceil(M/64)), block: 128 threads (4 waves x 2 N-tiles x 4 M-tiles).
template <int OutMode = 0>
static __global__ void hy41_gemm_mxfp8_wmma(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W,
    const uint8_t *__restrict__ S,
    float *__restrict__ Y,
    int M, int N, int K, bool add_out,
    int8_t *__restrict__ dst_q = nullptr,
    _Float16 *__restrict__ dst_sc = nullptr) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int bn = blockIdx.x * 128;
    const int bm = blockIdx.y * 64;
    if (bn >= N || bm >= M) return;

    __shared__ _Float16 sW[128][40]; // 10.0 KB (+8 pad: 16B-aligned ds_load_b128)
    __shared__ _Float16 sX[64][40];  //  5.0 KB (total 15.0 KB -> 4 blocks/CU)
    const int nblk = K >> 5;

    Float8 a0{}, a1{}, a2{}, a3{};
    Float8 b0{}, b1{}, b2{}, b3{};
    const int w_col = (tid & 3) * 8;
    const int w_row0 = tid >> 2;
    for (int b = 0; b < nblk; ++b) {
        const int k0 = b * 32;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int wr = w_row0 + pass * 32;
            const int gn = bn + wr;
            _Float16 *dst = &sW[wr][w_col];
            if (gn < N) {
                const _Float16 sc_h = _Float16(e8m0_to_f32(S[size_t(gn) * nblk + b]));
                const Half2 hsc = {sc_h, sc_h};
                uint2 wv;
                __builtin_memcpy(&wv, W + size_t(gn) * K + k0 + w_col, 8);
                Half2 *dst2 = reinterpret_cast<Half2 *>(dst);
                dst2[0] = fp8x2_to_half2<0>(wv.x) * hsc;
                dst2[1] = fp8x2_to_half2<1>(wv.x) * hsc;
                dst2[2] = fp8x2_to_half2<0>(wv.y) * hsc;
                dst2[3] = fp8x2_to_half2<1>(wv.y) * hsc;
            } else {
                Half8 z{};
                __builtin_memcpy(dst, &z, 16);
            }
        }
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int xr = w_row0 + pass * 32;
            const int gm = bm + xr;
            Half8 xh{};
            if (gm < M) {
                Float8 xf;
                __builtin_memcpy(&xf, X + size_t(gm) * K + k0 + w_col, sizeof(Float8));
                xh = __builtin_convertvector(xf, Half8);
            }
            __builtin_memcpy(&sX[xr][w_col], &xh, 16);
        }
        __syncthreads();

        const int wr0 = wave * 32 + r;
        const int wr1 = wr0 + 16;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kc = sub * 16 + half;
            Half8 wh0, wh1, xh0, xh1, xh2, xh3;
            __builtin_memcpy(&wh0, &sW[wr0][kc], 16);
            __builtin_memcpy(&wh1, &sW[wr1][kc], 16);
            __builtin_memcpy(&xh0, &sX[r][kc], 16);
            __builtin_memcpy(&xh1, &sX[16 + r][kc], 16);
            __builtin_memcpy(&xh2, &sX[32 + r][kc], 16);
            __builtin_memcpy(&xh3, &sX[48 + r][kc], 16);
            a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh0, xh0, a0);
            a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh0, xh1, a1);
            a2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh0, xh2, a2);
            a3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh0, xh3, a3);
            b0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh1, xh0, b0);
            b1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh1, xh1, b1);
            b2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh1, xh2, b2);
            b3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh1, xh3, b3);
        }
        __syncthreads();
    }

    const int n0 = bn + wave * 32;
    const int n1 = n0 + 16;
    const Float8 as[4] = {a0, a1, a2, a3};
    const Float8 bs[4] = {b0, b1, b2, b3};
    if constexpr (OutMode == 1) {
        auto pack_q8 = [](const Float8 &v, float sc) -> uint2 {
            const uint32_t q0 = uint8_t(static_cast<int8_t>(__float2int_rn(v[0] / sc)));
            const uint32_t q1 = uint8_t(static_cast<int8_t>(__float2int_rn(v[1] / sc)));
            const uint32_t q2 = uint8_t(static_cast<int8_t>(__float2int_rn(v[2] / sc)));
            const uint32_t q3 = uint8_t(static_cast<int8_t>(__float2int_rn(v[3] / sc)));
            const uint32_t q4 = uint8_t(static_cast<int8_t>(__float2int_rn(v[4] / sc)));
            const uint32_t q5 = uint8_t(static_cast<int8_t>(__float2int_rn(v[5] / sc)));
            const uint32_t q6 = uint8_t(static_cast<int8_t>(__float2int_rn(v[6] / sc)));
            const uint32_t q7 = uint8_t(static_cast<int8_t>(__float2int_rn(v[7] / sc)));
            return make_uint2(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24),
                              q4 | (q5 << 8) | (q6 << 16) | (q7 << 24));
        };
        const int n_blks = N >> 5;
        const int blk_col = n0 >> 5;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int gm = bm + t * 16 + r;
            float am = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fmaxf(fabsf(as[t][i]), fabsf(bs[t][i])));
            am = fmaxf(am, __shfl_xor(am, 16, 32));
            if (gm < M) {
                const float sc = am > 0.0f ? (am / 127.0f) : 1.0f;
                const uint2 q0 = pack_q8(as[t], sc);
                const uint2 q1 = pack_q8(bs[t], sc);
                *reinterpret_cast<uint2 *>(dst_q + size_t(gm) * N + n0 + half) = q0;
                *reinterpret_cast<uint2 *>(dst_q + size_t(gm) * N + n1 + half) = q1;
                if (half == 0) dst_sc[size_t(gm) * n_blks + blk_col] = _Float16(sc);
            }
        }
        return;
    }
    if constexpr (OutMode == 2) {
        _Float16 *Yf = reinterpret_cast<_Float16 *>(Y);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int gm = bm + t * 16 + r;
            if (gm < M) {
                Half8 h0 = __builtin_convertvector(as[t], Half8);
                Half8 h1 = __builtin_convertvector(bs[t], Half8);
                __builtin_memcpy(Yf + size_t(gm) * N + n0 + half, &h0, 16);
                __builtin_memcpy(Yf + size_t(gm) * N + n1 + half, &h1, 16);
            }
        }
        return;
    }
    const bool full_n = (n1 + half + 7 < N);
    if (full_n) {
        if (add_out) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int gm = bm + t * 16 + r;
                if (gm < M) {
                    float *yr0 = Y + size_t(gm) * N + n0 + half;
                    float *yr1 = Y + size_t(gm) * N + n1 + half;
                    Float8 v0, v1;
                    __builtin_memcpy(&v0, yr0, sizeof(Float8));
                    __builtin_memcpy(&v1, yr1, sizeof(Float8));
                    v0 += as[t]; v1 += bs[t];
                    __builtin_memcpy(yr0, &v0, sizeof(Float8));
                    __builtin_memcpy(yr1, &v1, sizeof(Float8));
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int gm = bm + t * 16 + r;
                if (gm < M) {
                    __builtin_memcpy(Y + size_t(gm) * N + n0 + half, &as[t], sizeof(Float8));
                    __builtin_memcpy(Y + size_t(gm) * N + n1 + half, &bs[t], sizeof(Float8));
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int gm = bm + t * 16 + r;
            if (gm < M) {
                float *yr0 = Y + size_t(gm) * N + n0 + half;
                float *yr1 = Y + size_t(gm) * N + n1 + half;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (n0 + half + i < N) { if (add_out) yr0[i] += as[t][i]; else yr0[i] = as[t][i]; }
                    if (n1 + half + i < N) { if (add_out) yr1[i] += bs[t][i]; else yr1[i] = bs[t][i]; }
                }
            }
        }
    }
}

// Interleaved 3D M-RoPE position lookup (mrope_section=[12,10,10], mrope_interleaved=true):
//   i in 0..31: axis 1 (H) if i<30 && i%3==1, axis 2 (W) if i<30 && i%3==2, else axis 0 (T).
static __device__ __forceinline__ int hy41_mrope_pos(
    const int32_t *__restrict__ d_pos,
    const int32_t *__restrict__ d_rope_delta,
    const int32_t *__restrict__ d_pos3,
    int t, int T, int i) {
    if (d_pos3) {
        const int axis = (i < 30 && (i % 3) == 1) ? 1 : ((i < 30 && (i % 3) == 2) ? 2 : 0);
        return d_pos3[axis * T + t];
    }
    return (*d_pos) + t + (d_rope_delta ? *d_rope_delta : 0);
}

// Scatter visual embeddings [n_vis, 3072] into HC stream tensor x [T, 4, 3072] at tile indices vis_t[n_vis].
static __global__ void hy41_inject_vis_hc(
    float *__restrict__ x,            // [T, 12288]
    const float *__restrict__ vis,    // [n_vis, 3072]
    const int32_t *__restrict__ vis_t // [n_vis]
) {
    const int k = blockIdx.x;
    const int t = vis_t[k];
    const float *src = vis + size_t(k) * 3072;
    float *dst = x + size_t(t) * 12288;
    for (int d = threadIdx.x; d < 3072; d += blockDim.x) {
        // Round to BF16 on Rank 0 so all 3 TP ranks hold bit-identical visual inputs after P2P broadcast.
        const float v = bf16_to_f32(f32_to_bf16(src[d]));
        dst[0 * 3072 + d] = v;
        dst[1 * 3072 + d] = v;
        dst[2 * 3072 + d] = v;
        dst[3 * 3072 + d] = v;
    }
}

// ---------------------------------------------------------------------------
// Attention: Fast LUT RoPE, FP8 E4M3 KV, Coalesced Transposed W_UK, Split-KV
// Paged MLA KV pool: 1024 tokens (256 DSA pools) per physical block, 0 MiB extra VRAM.
// ---------------------------------------------------------------------------
static constexpr int kHy41KvBlkShift = 10;
static constexpr int kHy41KvPoolBlkShift = 8;
static __device__ __forceinline__ int hy41_phys_tok(const int32_t *__restrict__ bt, int p) {
    return bt ? ((bt[p >> kHy41KvBlkShift] << kHy41KvBlkShift) | (p & 1023)) : p;
}
static __device__ __forceinline__ int hy41_phys_pool(const int32_t *__restrict__ bt, int g) {
    return bt ? ((bt[g >> kHy41KvPoolBlkShift] << kHy41KvPoolBlkShift) | (g & 255)) : g;
}

static __global__ void hy41_kv_split_norm_rope_fp8(
    const float *__restrict__ kva,
    const uint16_t *__restrict__ nw,
    uint8_t *__restrict__ kv_cache,
    float *__restrict__ kv_scales,
    const int32_t *__restrict__ d_pos,
    int cache_cap, bool is_swa, float rms_eps,
    const int32_t *__restrict__ d_rope_delta = nullptr,
    const int32_t *__restrict__ d_pos3 = nullptr,
    int T_pos3 = 0,
    const int32_t *__restrict__ d_kv_base = nullptr,
    bool per_tok = false,
    const int32_t *__restrict__ blk_tbl = nullptr) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int32_t *bt = nullptr;
    if (!is_swa && blk_tbl) {
        const int off = d_kv_base ? (per_tok ? d_kv_base[t] : *d_kv_base) : 0;
        bt = blk_tbl + off;
    } else if (d_kv_base) {
        const size_t kb = size_t(per_tok ? d_kv_base[t] : *d_kv_base);
        kv_cache += kb * 576;
        kv_scales += kb * 2;
    }
    const float *src = kva + size_t(t) * 576;
    const int pos = per_tok ? d_pos[t] : ((*d_pos) + t);
    const int slot = is_swa ? (pos % cache_cap) : hy41_phys_tok(bt, pos);
    uint8_t *dst = kv_cache + size_t(slot) * 576;
    __shared__ float smem[8];
    __shared__ float smem_am[8];
    __shared__ float s_buf[512];

    float ss = 0.0f;
    for (int i = tid; i < 512; i += 256) { float v = src[i]; ss += v * v; }
    for (int off = 16; off; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (tid % 32 == 0) smem[tid / 32] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        if (tid == 0) smem[0] = rsqrtf(v / 512.0f + rms_eps);
    }
    __syncthreads();
    const float inv = smem[0];

    float amax_c = 0.0f;
    for (int i = tid; i < 512; i += 256) {
        float v = src[i] * inv * bf16_to_f32(nw[i]);
        s_buf[i] = v;
        amax_c = fmaxf(amax_c, fabsf(v));
    }
    for (int off = 16; off; off >>= 1) amax_c = fmaxf(amax_c, __shfl_xor(amax_c, off, 32));
    if (tid % 32 == 0) smem_am[tid / 32] = amax_c;
    __syncthreads();
    if (tid < 8) {
        float v = smem_am[tid];
        for (int off = 4; off; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 8));
        if (tid == 0) smem_am[0] = v > 1e-30f ? (v / 448.0f) : 1.0f;
    }
    __syncthreads();
    const float sc_c = smem_am[0];
    const float inv_sc_c = 1.0f / sc_c;
    for (int i = tid; i < 512; i += 256) dst[i] = f32_to_fp8_e4m3(s_buf[i] * inv_sc_c);

    if (tid < 32) {
        const int rpos = per_tok ? (pos + (d_rope_delta ? d_rope_delta[t] : 0))
                                 : hy41_mrope_pos(d_pos, d_rope_delta, d_pos3, t, T_pos3, tid);
        const float a = float(rpos) * (is_swa ? kRopeInvSwa[tid] : kRopeInvMla[tid]);
        float s, c;
        __sincosf(a, &s, &c);
        const float x0 = src[512 + 2 * tid], x1 = src[512 + 2 * tid + 1];
        const float r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
        float am = fmaxf(fabsf(r0), fabsf(r1));
        for (int off = 16; off; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        const float sc_k = am > 1e-30f ? (am / 448.0f) : 1.0f;
        const float inv_sc_k = 1.0f / sc_k;
        dst[512 + 2 * tid]     = f32_to_fp8_e4m3(r0 * inv_sc_k);
        dst[512 + 2 * tid + 1] = f32_to_fp8_e4m3(r1 * inv_sc_k);
        if (tid == 0) {
            kv_scales[size_t(slot) * 2 + 0] = sc_c;
            kv_scales[size_t(slot) * 2 + 1] = sc_k;
        }
    }
}

static __global__ void hy41_q_rope_dpos(
    float *__restrict__ q,
    int local_NH, const int32_t *__restrict__ d_pos, bool is_swa,
    const int32_t *__restrict__ d_rope_delta = nullptr,
    const int32_t *__restrict__ d_pos3 = nullptr,
    int T_pos3 = 0,
    bool per_tok = false) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    if (h >= local_NH) return;
    const int rpos = per_tok ? (d_pos[t] + (d_rope_delta ? d_rope_delta[t] : 0))
                             : hy41_mrope_pos(d_pos, d_rope_delta, d_pos3, t, T_pos3, i);
    const float a = float(rpos) * (is_swa ? kRopeInvSwa[i] : kRopeInvMla[i]);
    float s, c;
    __sincosf(a, &s, &c);
    float *qr = q + (size_t(t) * local_NH + h) * 256 + 192;
    const float x0 = qr[2 * i], x1 = qr[2 * i + 1];
    qr[2 * i]     = x0 * c - x1 * s;
    qr[2 * i + 1] = x0 * s + x1 * c;
}

// Coalesced W_UK^T ([local_NH, 512, 192] BF16) dot with q_nope ([T, local_NH, 192]).
// Grid: (512/4, local_NH, T), block: 128 threads (4 waves = 4 latent dims c).
static __global__ void hy41_mla_absorb_q_coal(
    const float *__restrict__ q,        // [T, local_NH, 256]
    const uint16_t *__restrict__ w_ukT, // [local_NH, 512, 192] BF16
    float *__restrict__ q_abs,          // [T, local_NH, 512]
    int local_NH) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + wave;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (h >= local_NH) return;
    const float4 *qn = reinterpret_cast<const float4 *>(q + (size_t(t) * local_NH + h) * 256);
    const uint4 *wk = reinterpret_cast<const uint4 *>(w_ukT + (size_t(h) * 512 + c) * 192);
    // 192 / 8 = 24 uint4 loads -> lane 0..23 each does 1 uint4 load!
    float acc = 0.0f;
    if (lane < 24) {
        const float4 xa = qn[2 * lane];
        const float4 xb = qn[2 * lane + 1];
        const uint4 wv = wk[lane];
        acc = fmaf(xa.x, bf16_to_f32(wv.x & 0xFFFFu), acc);
        acc = fmaf(xa.y, bf16_to_f32(wv.x >> 16), acc);
        acc = fmaf(xa.z, bf16_to_f32(wv.y & 0xFFFFu), acc);
        acc = fmaf(xa.w, bf16_to_f32(wv.y >> 16), acc);
        acc = fmaf(xb.x, bf16_to_f32(wv.z & 0xFFFFu), acc);
        acc = fmaf(xb.y, bf16_to_f32(wv.z >> 16), acc);
        acc = fmaf(xb.z, bf16_to_f32(wv.w & 0xFFFFu), acc);
        acc = fmaf(xb.w, bf16_to_f32(wv.w >> 16), acc);
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) q_abs[(size_t(t) * local_NH + h) * 512 + c] = acc;
}

// RDNA4 WMMA FlashAttention for FP8 MLA KV Cache (Prefill T > 1): 16 queries x 16 keys per tile!
// Grid: (ceil(T/16), local_NH), block: 128 threads (4 waves cooperating on 512 latent dims).
static __global__ void hy41_mla_attn_fp8_wmma(
    const float *__restrict__ q_abs,
    const float *__restrict__ q_full,
    const uint8_t *__restrict__ kv,
    const float *__restrict__ kv_scales,
    const float *__restrict__ sinks,
    float *__restrict__ lat_out,
    int T, int local_NH, const int32_t *__restrict__ d_pos, int cache_cap, bool is_swa, int window,
    const int32_t *__restrict__ blk_tbl = nullptr) {
    const int q0 = blockIdx.x * 16;
    const int h = blockIdx.y;
    if (h >= local_NH || q0 >= T) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int pos0 = *d_pos;
    const int q_cnt = min(16, T - q0);
    const int j_min = is_swa ? max(0, (pos0 + q0) - window + 1) : 0;
    const int j_max = pos0 + q0 + q_cnt;

    __shared__ _Float16 sK[16][520];  // 16.25 KB (+8 pad avoids LDS bank conflicts on transpose)
    __shared__ _Float16 sKr[16][72];  // 2.25 KB (+8 pad)
    __shared__ float sS[4][16][17];   // 4.25 KB (+1 pad eliminates 8-way LDS bank conflicts; 22.75 KB -> 2 blocks/CU!)

    const int pos_q = pos0 + q0 + r;
    const bool q_ok = r < q_cnt;
    const int d_base = wave * 128;

    // Hold each lane's Q slice directly in registers (eliminates 18 KB LDS + 8 LDS loads/tile!)
    Half8 q_reg[8];
    if (q_ok) {
        const float *qrp = q_abs + (size_t(q0 + r) * local_NH + h) * 512 + d_base + half;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            Float8 qf;
            __builtin_memcpy(&qf, qrp + c * 16, sizeof(Float8));
            q_reg[c] = __builtin_convertvector(qf, Half8);
        }
    } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) q_reg[c] = Half8{};
    }
    Half8 qr_reg[4];
    if (wave == 0 && q_ok) {
        const float *qrr = q_full + (size_t(q0 + r) * local_NH + h) * 256 + 192 + half;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            Float8 qf;
            __builtin_memcpy(&qf, qrr + c * 16, sizeof(Float8));
            qr_reg[c] = __builtin_convertvector(qf, Half8);
        }
    } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) qr_reg[c] = Half8{};
    }

    float m_max = sinks[h];
    float l_sum = 1.0f;
    Float8 O[8] = {};

    for (int k0 = j_min; k0 < j_max; k0 += 16) {
        // Coalesced load & dequant sK[16][512]: 128 threads x 4 passes x 16 FP8 bytes!
        const int kc = (tid & 31) * 16;
        const int kr0 = tid >> 5; // 0..3
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kr = kr0 + p * 4;
            const int kj = k0 + kr;
            _Float16 *dst = &sK[kr][kc];
            if (kj < j_max) {
                const int slot = is_swa ? (kj % cache_cap) : hy41_phys_tok(blk_tbl, kj);
                const _Float16 sc_h = _Float16(kv_scales[size_t(slot) * 2 + 0]);
                const Half2 hsc = {sc_h, sc_h};
                uint4 kv4;
                __builtin_memcpy(&kv4, kv + size_t(slot) * 576 + kc, 16);
                uint32_t words[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
                Half2 *dst2 = reinterpret_cast<Half2 *>(dst);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w = words[j];
                    dst2[j * 2 + 0] = fp8x2_to_half2<0>(w) * hsc;
                    dst2[j * 2 + 1] = fp8x2_to_half2<1>(w) * hsc;
                }
            } else {
                Half8 z{};
                __builtin_memcpy(dst, &z, 16);
                __builtin_memcpy(dst + 8, &z, 16);
            }
        }
        // Coalesced load & dequant sKr[16][64]: tid 0..63 x 16 FP8 bytes!
        if (tid < 64) {
            const int kr = tid >> 2;
            const int krc = (tid & 3) * 16;
            const int kj = k0 + kr;
            _Float16 *dst = &sKr[kr][krc];
            if (kj < j_max) {
                const int slot = is_swa ? (kj % cache_cap) : hy41_phys_tok(blk_tbl, kj);
                const float sc_k = kv_scales[size_t(slot) * 2 + 1];
                uint4 kv4;
                __builtin_memcpy(&kv4, kv + size_t(slot) * 576 + 512 + krc, 16);
                uint32_t words[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
                Half2 *dst2 = reinterpret_cast<Half2 *>(dst);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w = words[j];
                    dst2[j * 2 + 0] = fp8x2_scale_to_half2<0>(w, sc_k);
                    dst2[j * 2 + 1] = fp8x2_scale_to_half2<1>(w, sc_k);
                }
            } else {
                Half8 z{};
                __builtin_memcpy(dst, &z, 16);
                __builtin_memcpy(dst + 8, &z, 16);
            }
        }
        __syncthreads();

        // Q @ K^T split across 4 waves (128 latent dims/wave + wave 0 adds 64 rope dims)
        Float8 s_acc{};
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int dc = d_base + c * 16 + half;
            Half8 kh;
            __builtin_memcpy(&kh, &sK[r][dc], 16);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kh, q_reg[c], s_acc);
        }
        if (wave == 0) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int dc = c * 16 + half;
                Half8 kh;
                __builtin_memcpy(&kh, &sKr[r][dc], 16);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kh, qr_reg[c], s_acc);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sS[wave][r][half + i] = s_acc[i];
        __syncthreads();

        // Exact online softmax in registers (1 shfl_xor across half-waves!)
        float sc[8];
        float tmax = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int kj = k0 + half + i;
            if (!q_ok || kj > pos_q || kj >= j_max || (is_swa && kj < pos_q - window + 1)) {
                sc[i] = -1e30f;
            } else {
                sc[i] = (sS[0][r][half + i] + sS[1][r][half + i] + sS[2][r][half + i] + sS[3][r][half + i]) * 0.0625f;
                tmax = fmaxf(tmax, sc[i]);
            }
        }
        tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
        const float next_m = fmaxf(m_max, tmax);
        const float alpha = __expf(m_max - next_m);
        l_sum *= alpha;
        m_max = next_m;
#pragma unroll
        for (int c = 0; c < 8; ++c) O[c] *= alpha;

        Half8 ph;
        float row_l = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = (sc[i] > -1e20f) ? __expf(sc[i] - next_m) : 0.0f;
            ph[i] = _Float16(w);
            row_l += w;
        }
        row_l += __shfl_xor(row_l, 16, 32);
        l_sum += row_l;

        // O += P @ V_c (V_c = sK) via WMMA!
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d_col = d_base + c * 16 + r;
            Half8 vh;
#pragma unroll
            for (int i = 0; i < 8; ++i) vh[i] = sK[half + i][d_col];
            O[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vh, ph, O[c]);
        }
        __syncthreads();
    }

    if (q_ok) {
        const float inv = 1.0f / l_sum;
        float *out = lat_out + (size_t(q0 + r) * local_NH + h) * 512 + d_base + half;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            Float8 ov = O[c] * inv;
            __builtin_memcpy(out + c * 16, &ov, sizeof(Float8));
        }
    }
}

// Coalesced uint4 FP8 KV attention for prefill (kept as fallback for T=1): each lane loads 16 contiguous FP8 bytes in 1 uint4!
static __global__ void hy41_mla_attn_fp8(
    const float *__restrict__ q_abs,
    const float *__restrict__ q_full,
    const uint8_t *__restrict__ kv,
    const float *__restrict__ kv_scales,
    const float *__restrict__ sinks,
    float *__restrict__ lat_out,
    int local_NH, const int32_t *__restrict__ d_pos, int cache_cap, bool is_swa, int window,
    const int32_t *__restrict__ blk_tbl = nullptr) {
    const int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (h >= local_NH) return;
    const int pos = (*d_pos) + t;
    const int j_start = is_swa ? max(0, pos - window + 1) : 0;
    const int j_end = pos + 1;
    const float scale = 0.0625f;

    const float4 *qa4 = reinterpret_cast<const float4 *>(q_abs + (size_t(t) * local_NH + h) * 512) + lane * 4;
    const float4 q0 = qa4[0], q1 = qa4[1], q2 = qa4[2], q3 = qa4[3];
    const float *qr = q_full + (size_t(t) * local_NH + h) * 256 + 192;
    const float qr0 = qr[2 * lane], qr1 = qr[2 * lane + 1];

    float m_max = sinks[h];
    float l_sum = 1.0f;
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0;

    for (int j = j_start; j < j_end; ++j) {
        const int slot = is_swa ? (j % cache_cap) : hy41_phys_tok(blk_tbl, j);
        const uint8_t *kj = kv + size_t(slot) * 576;
        const float sc_c = kv_scales[size_t(slot) * 2 + 0];
        const float sc_k = kv_scales[size_t(slot) * 2 + 1];
        const uint4 kv4 = reinterpret_cast<const uint4 *>(kj)[lane];
        const Float2 kv01 = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.x, 0), kv23 = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.x, 1);
        const Float2 kv45 = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.y, 0), kv67 = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.y, 1);
        const Float2 kv89 = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.z, 0), kvab = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.z, 1);
        const Float2 kvcd = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.w, 0), kvef = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.w, 1);
        const float k0 = kv01[0], k1 = kv01[1], k2 = kv23[0], k3 = kv23[1];
        const float k4 = kv45[0], k5 = kv45[1], k6 = kv67[0], k7 = kv67[1];
        const float k8 = kv89[0], k9 = kv89[1], k10 = kvab[0], k11 = kvab[1];
        const float k12 = kvcd[0], k13 = kvcd[1], k14 = kvef[0], k15 = kvef[1];
        float dot_c = fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)))
                    + fmaf(q1.x, k4, fmaf(q1.y, k5, fmaf(q1.z, k6, q1.w * k7)))
                    + fmaf(q2.x, k8, fmaf(q2.y, k9, fmaf(q2.z, k10, q2.w * k11)))
                    + fmaf(q3.x, k12, fmaf(q3.y, k13, fmaf(q3.z, k14, q3.w * k15)));
        const uint16_t kp2 = reinterpret_cast<const uint16_t *>(kj + 512)[lane];
        const Float2 kpf = __builtin_amdgcn_cvt_pk_f32_fp8(uint32_t(kp2), 0);
        float dot_k = qr0 * kpf[0] + qr1 * kpf[1];
        float dot = dot_c * sc_c + dot_k * sc_k;
        for (int off = 16; off; off >>= 1) dot += __shfl_xor(dot, off, 32);
        const float sc = dot * scale;
        const float next_m = fmaxf(m_max, sc);
        const float alpha = __expf(m_max - next_m);
        const float w = __expf(sc - next_m);
        const float ws = w * sc_c;
        m_max = next_m;
        l_sum = l_sum * alpha + w;
        a0 = a0*alpha + ws*k0; a1 = a1*alpha + ws*k1; a2 = a2*alpha + ws*k2; a3 = a3*alpha + ws*k3;
        a4 = a4*alpha + ws*k4; a5 = a5*alpha + ws*k5; a6 = a6*alpha + ws*k6; a7 = a7*alpha + ws*k7;
        a8 = a8*alpha + ws*k8; a9 = a9*alpha + ws*k9; a10 = a10*alpha + ws*k10; a11 = a11*alpha + ws*k11;
        a12 = a12*alpha + ws*k12; a13 = a13*alpha + ws*k13; a14 = a14*alpha + ws*k14; a15 = a15*alpha + ws*k15;
    }
    const float inv = 1.0f / l_sum;
    float4 *out4 = reinterpret_cast<float4 *>(lat_out + (size_t(t) * local_NH + h) * 512) + lane * 4;
    out4[0] = {a0*inv, a1*inv, a2*inv, a3*inv};
    out4[1] = {a4*inv, a5*inv, a6*inv, a7*inv};
    out4[2] = {a8*inv, a9*inv, a10*inv, a11*inv};
    out4[3] = {a12*inv, a13*inv, a14*inv, a15*inv};
}

// ---------------------------------------------------------------------------
// DSA Compressed Indexer Kernels (12 MLA layers, kp=4, NH=16, D=128, topk=2048)
// ---------------------------------------------------------------------------
static __global__ void hy41_idx_q_rope(
    float *__restrict__ iq, // [T, 16, 128]
    const int32_t *__restrict__ d_pos,
    const int32_t *__restrict__ d_rope_delta = nullptr,
    const int32_t *__restrict__ d_pos3 = nullptr,
    int T_pos3 = 0,
    bool per_tok = false) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x; // 32 threads
    if (!per_tok && !d_pos3 && ((*d_pos) + t) < 2048) return;
    const int rpos = per_tok ? (d_pos[t] + (d_rope_delta ? d_rope_delta[t] : 0))
                             : hy41_mrope_pos(d_pos, d_rope_delta, d_pos3, t, T_pos3, i);
    const float a = float(rpos) * kRopeInvMla[i];
    float s, c;
    __sincosf(a, &s, &c);
    float *qr = iq + (size_t(t) * 16 + h) * 128 + 64;
    const float x0 = qr[2 * i], x1 = qr[2 * i + 1];
    qr[2 * i]     = x0 * c - x1 * s;
    qr[2 * i + 1] = x0 * s + x1 * c;
}

// Parallel prefill indexer step 1: compute iv[t, 128] & ig[t, 128] for all T tokens in parallel (Grid: T, Block: 128)!
static __global__ void hy41_idx_prefill_iv_ig(
    const float *__restrict__ ikp,       // [T, 128]
    const uint16_t *__restrict__ tkn_w,  // [128] BF16
    const float *__restrict__ kv_w,      // [128, 128] F32
    const float *__restrict__ kg_w,      // [128, 128] F32
    float *__restrict__ iv_tile,         // [T, 128]
    float *__restrict__ ig_tile,         // [T, 128]
    float rms_eps) {
    const int t = blockIdx.x, d = threadIdx.x;
    __shared__ float s_ik[128], smem[4];
    const float v = ikp[size_t(t) * 128 + d];
    float ss = v * v;
    for (int off = 16; off; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if ((d & 31) == 0) smem[d >> 5] = ss;
    __syncthreads();
    if (d == 0) smem[0] = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + rms_eps);
    __syncthreads();
    s_ik[d] = v * smem[0] * bf16_to_f32(tkn_w[d]);
    __syncthreads();
    float av = 0.0f, ag = 0.0f;
    const float *kvr = kv_w + size_t(d) * 128;
    const float *kgr = kg_w + size_t(d) * 128;
    for (int k = 0; k < 128; ++k) {
        const float x = s_ik[k];
        av = fmaf(kvr[k], x, av);
        ag = fmaf(kgr[k], x, ag);
    }
    iv_tile[size_t(t) * 128 + d] = av;
    ig_tile[size_t(t) * 128 + d] = ag;
}

// Commit the last min(16, T) entries of iv_tile/ig_tile into the 16-slot ring AFTER hy41_idx_prefill_pools reads prior ring slots.
static __global__ void hy41_idx_ring_commit(
    const float *__restrict__ iv_tile,
    const float *__restrict__ ig_tile,
    float *__restrict__ iv_ring,
    float *__restrict__ ig_ring,
    int pos0, int T) {
    const int n_tail = min(16, T);
    const int idx = blockIdx.x;
    if (idx >= n_tail) return;
    const int t = T - n_tail + idx;
    const int d = threadIdx.x;
    const int rslot = (pos0 + t) & 15;
    iv_ring[rslot * 128 + d] = iv_tile[size_t(t) * 128 + d];
    ig_ring[rslot * 128 + d] = ig_tile[size_t(t) * 128 + d];
}

// Parallel prefill indexer step 2: finalize all completed 4-token pools in [pos0..pos0+T-1] in parallel!
static __global__ void hy41_idx_prefill_pools(
    const float *__restrict__ iv_tile,
    const float *__restrict__ ig_tile,
    const float *__restrict__ iv_ring,
    const float *__restrict__ ig_ring,
    const float *__restrict__ ape,
    const float *__restrict__ kn_w,
    _Float16 *__restrict__ pool_k,
    int pos0, int g_start, float rms_eps,
    const int32_t *__restrict__ blk_tbl = nullptr,
    const int32_t *__restrict__ d_rope_delta = nullptr,
    const int32_t *__restrict__ d_pos3 = nullptr,
    int T_pos3 = 0) {
    const int g = g_start + blockIdx.x;
    const int pg = hy41_phys_pool(blk_tbl, g);
    const int d = threadIdx.x;
    __shared__ float s_pool[128], smem[4];
    float l[4], v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = g * 4 + j;
        if (p >= pos0) {
            const int t = p - pos0;
            l[j] = ig_tile[size_t(t) * 128 + d] + ape[j * 128 + d];
            v[j] = iv_tile[size_t(t) * 128 + d];
        } else {
            const int rslot = p & 15;
            l[j] = ig_ring[rslot * 128 + d] + ape[j * 128 + d];
            v[j] = iv_ring[rslot * 128 + d];
        }
    }
    const float mx = fmaxf(fmaxf(l[0], l[1]), fmaxf(l[2], l[3]));
    const float e0 = __expf(l[0] - mx), e1 = __expf(l[1] - mx), e2 = __expf(l[2] - mx), e3 = __expf(l[3] - mx);
    const float pv = (e0 * v[0] + e1 * v[1] + e2 * v[2] + e3 * v[3]) / (e0 + e1 + e2 + e3);
    float pss = pv * pv;
    for (int off = 16; off; off >>= 1) pss += __shfl_xor(pss, off, 32);
    if ((d & 31) == 0) smem[d >> 5] = pss;
    __syncthreads();
    if (d == 0) smem[0] = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + rms_eps);
    __syncthreads();
    s_pool[d] = pv * smem[0] * kn_w[d];
    __syncthreads();
    if (d < 64) {
        pool_k[size_t(pg) * 128 + d] = _Float16(s_pool[d]);
    } else if (d < 96) {
        const int i = d - 64;
        int rpos;
        if (d_pos3 && T_pos3 > 0) {
            const int t0 = g * 4 - pos0;
            if (t0 >= 0 && t0 < T_pos3) rpos = hy41_mrope_pos(nullptr, nullptr, d_pos3, t0, T_pos3, i);
            else if (t0 < 0) rpos = hy41_mrope_pos(nullptr, nullptr, d_pos3, 0, T_pos3, i) + t0;
            else rpos = g * 4 + (d_rope_delta ? *d_rope_delta : 0);
        } else {
            rpos = g * 4 + (d_rope_delta ? *d_rope_delta : 0);
        }
        const float a = float(rpos) * kRopeInvMla[i];
        float s, c;
        __sincosf(a, &s, &c);
        const float x0 = s_pool[64 + 2 * i], x1 = s_pool[64 + 2 * i + 1];
        pool_k[size_t(pg) * 128 + 64 + 2 * i]     = _Float16(x0 * c - x1 * s);
        pool_k[size_t(pg) * 128 + 64 + 2 * i + 1] = _Float16(x0 * s + x1 * c);
    }
}

// Compute ik -> iv, ig into 16-slot ring (for rollback safety) and finalize any completed 4-token pool into idx_pool_k!
// Grid: 1 block of 128 threads (sequential over T tokens so completed pools are immediately visible).
static __global__ void hy41_idx_update_pools(
    const float *__restrict__ ikp,       // [T, 128]
    const uint16_t *__restrict__ tkn_w,  // [128] BF16
    const float *__restrict__ kv_w,      // [128, 128] F32
    const float *__restrict__ kg_w,      // [128, 128] F32
    const float *__restrict__ ape,       // [4, 128] F32
    const float *__restrict__ kn_w,      // [128] F32
    float *__restrict__ iv_ring,         // [16, 128] F32
    float *__restrict__ ig_ring,         // [16, 128] F32
    _Float16 *__restrict__ pool_k,       // [max_ctx/4, 128] FP16
    const int32_t *__restrict__ d_pos,
    int T, float rms_eps,
    const int32_t *__restrict__ d_mla_base = nullptr,
    const int32_t *__restrict__ d_slot_idx = nullptr,
    bool per_tok = false,
    const int32_t *__restrict__ blk_tbl = nullptr,
    const int32_t *__restrict__ d_rope_delta = nullptr,
    const int32_t *__restrict__ d_pos3 = nullptr,
    int T_pos3 = 0) {
    const int d = threadIdx.x; // 0..127
    __shared__ float s_ik[128];
    __shared__ float s_pool[128];
    __shared__ float smem[4];
    const int pos0 = per_tok ? 0 : *d_pos;
    const int32_t *bt0 = (!per_tok && blk_tbl) ? (blk_tbl + (d_mla_base ? *d_mla_base : 0)) : nullptr;
    if (!per_tok) {
        if (!blk_tbl && d_mla_base) pool_k += size_t((*d_mla_base) >> 2) * 128;
        if (d_slot_idx) {
            const size_t roff = size_t(*d_slot_idx) * 16 * 128;
            iv_ring += roff;
            ig_ring += roff;
        }
    }

    for (int t = 0; t < T; ++t) {
        const int pos = per_tok ? d_pos[t] : (pos0 + t);
        float *iv_r = iv_ring;
        float *ig_r = ig_ring;
        _Float16 *pk_r = pool_k;
        const int32_t *bt = bt0;
        if (per_tok) {
            if (blk_tbl) bt = blk_tbl + (d_mla_base ? d_mla_base[t] : 0);
            else if (d_mla_base) pk_r += size_t(d_mla_base[t] >> 2) * 128;
            if (d_slot_idx) {
                const size_t roff = size_t(d_slot_idx[t]) * 16 * 128;
                iv_r += roff;
                ig_r += roff;
            }
        }
        const float v = ikp[size_t(t) * 128 + d];
        float ss = v * v;
        for (int off = 16; off; off >>= 1) ss += __shfl_xor(ss, off, 32);
        if ((d & 31) == 0) smem[d >> 5] = ss;
        __syncthreads();
        if (d == 0) smem[0] = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + rms_eps);
        __syncthreads();
        s_ik[d] = v * smem[0] * bf16_to_f32(tkn_w[d]);
        __syncthreads();

        // Linear projections iv[d] = dot(kv_w[d, :], s_ik), ig[d] = dot(kg_w[d, :], s_ik)
        float av = 0.0f, ag = 0.0f;
        const float *kvr = kv_w + size_t(d) * 128;
        const float *kgr = kg_w + size_t(d) * 128;
        for (int k = 0; k < 128; ++k) {
            const float x = s_ik[k];
            av = fmaf(kvr[k], x, av);
            ag = fmaf(kgr[k], x, ag);
        }
        const int rslot = pos & 15;
        iv_r[rslot * 128 + d] = av;
        ig_r[rslot * 128 + d] = ag;
        __syncthreads();

        // Finalize 4-token pool g = pos / 4 when pos % 4 == 3!
        if ((pos & 3) == 3) {
            const int g = pos >> 2;
            const int rbase = (pos - 3) & 15;
            float l0 = ig_r[((rbase + 0) & 15) * 128 + d] + ape[0 * 128 + d];
            float l1 = ig_r[((rbase + 1) & 15) * 128 + d] + ape[1 * 128 + d];
            float l2 = ig_r[((rbase + 2) & 15) * 128 + d] + ape[2 * 128 + d];
            float l3 = ig_r[((rbase + 3) & 15) * 128 + d] + ape[3 * 128 + d];
            float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            float e0 = __expf(l0 - mx), e1 = __expf(l1 - mx), e2 = __expf(l2 - mx), e3 = __expf(l3 - mx);
            float inv_s = 1.0f / (e0 + e1 + e2 + e3);
            float pv = (e0 * iv_r[((rbase + 0) & 15) * 128 + d]
                      + e1 * iv_r[((rbase + 1) & 15) * 128 + d]
                      + e2 * iv_r[((rbase + 2) & 15) * 128 + d]
                      + e3 * iv_r[((rbase + 3) & 15) * 128 + d]) * inv_s;
            float pss = pv * pv;
            for (int off = 16; off; off >>= 1) pss += __shfl_xor(pss, off, 32);
            if ((d & 31) == 0) smem[d >> 5] = pss;
            __syncthreads();
            if (d == 0) smem[0] = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + rms_eps);
            __syncthreads();
            s_pool[d] = pv * smem[0] * kn_w[d];
            __syncthreads();
            const int pg = hy41_phys_pool(bt, g);
            if (d < 64) {
                pk_r[size_t(pg) * 128 + d] = _Float16(s_pool[d]);
            } else if (d < 96) {
                const int i = d - 64;
                int rpos;
                if (d_pos3 && !per_tok && T_pos3 > 0) {
                    const int t0 = g * 4 - pos0;
                    if (t0 >= 0 && t0 < T_pos3) rpos = hy41_mrope_pos(nullptr, nullptr, d_pos3, t0, T_pos3, i);
                    else if (t0 < 0) rpos = hy41_mrope_pos(nullptr, nullptr, d_pos3, 0, T_pos3, i) + t0;
                    else rpos = g * 4 + (d_rope_delta ? *d_rope_delta : 0);
                } else {
                    const int rd = d_rope_delta ? (per_tok ? d_rope_delta[t] : *d_rope_delta) : 0;
                    rpos = g * 4 + rd;
                }
                const float a = float(rpos) * kRopeInvMla[i];
                float s, c;
                __sincosf(a, &s, &c);
                const float x0 = s_pool[64 + 2 * i], x1 = s_pool[64 + 2 * i + 1];
                pk_r[size_t(pg) * 128 + 64 + 2 * i]     = _Float16(x0 * c - x1 * s);
                pk_r[size_t(pg) * 128 + 64 + 2 * i + 1] = _Float16(x0 * s + x1 * c);
            }
            __syncthreads();
        }
    }
}

// Score all completed pools g < (pos/4) for all T tokens in one pass over pk: 1 wave = 1 pool g, 4 waves/block!
// Grid: (min(ceil(max_pools_needed / 4), 256), 1), block: 128 threads.
static __global__ void hy41_idx_score_pools(
    const float *__restrict__ iq,      // [T, 16, 128]
    const float *__restrict__ hw,      // [T, 16]
    const _Float16 *__restrict__ pk,   // [max_ctx/4, 128]
    float *__restrict__ scores,        // [T, max_pools]
    int max_pools, const int32_t *__restrict__ d_pos, int T,
    const int32_t *__restrict__ d_mla_base = nullptr,
    int pos_off = 0,
    const int32_t *__restrict__ blk_tbl = nullptr) {
    const int32_t *bt = blk_tbl ? (blk_tbl + (d_mla_base ? *d_mla_base : 0)) : nullptr;
    if (!blk_tbl && d_mla_base) pk += size_t((*d_mla_base) >> 2) * 128;
    const int pos0 = *d_pos + pos_off;
    const int max_grp = (pos0 + T - 1) >> 2;
    if (max_grp <= 511) return; // dense exact below 2048!
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float hscale = 0.0220970869f; // 1.0f / sqrtf(16 * 128)
    const int stride = gridDim.x * 4;

    for (int g = blockIdx.x * 4 + wave; g < max_grp; g += stride) {
        const int pg = hy41_phys_pool(bt, g);
        const _Float16 *pkr = pk + size_t(pg) * 128 + lane * 4;
        const float k0 = float(pkr[0]), k1 = float(pkr[1]), k2 = float(pkr[2]), k3 = float(pkr[3]);
        for (int t = 0; t < T; ++t) {
            const int grp = (pos0 + t) >> 2;
            if (grp <= 511 || g >= grp) continue;
            const float *iqt = iq + size_t(t) * 2048;
            const float *hwt = hw + size_t(t) * 16;
            float total = 0.0f;
            for (int h = 0; h < 16; ++h) {
                const float4 qv = reinterpret_cast<const float4 *>(iqt + h * 128)[lane];
                float d = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
                for (int off = 16; off; off >>= 1) d += __shfl_xor(d, off, 32);
                if (lane == 0) total = fmaf(fmaxf(d, 0.0f), hwt[h] * hscale, total);
            }
            if (lane == 0) scores[size_t(t) * max_pools + g] = total;
        }
    }
}

// RDNA4 WMMA DSA pool scorer for Prefill/Verify: 16 tokens x 32 pools/block (2 waves x 16 pools, 13.75 KB LDS -> 4 WGs/CU!).
// Grid: (min(ceil(active_pools / 32), 256), ceil(cc / 16)), block: 64 threads.
static __global__ void hy41_idx_score_pools_wmma(
    const float *__restrict__ iq,      // [cc, 16, 128]
    const float *__restrict__ hw,      // [cc, 16]
    const _Float16 *__restrict__ pk,   // [max_ctx/4, 128]
    float *__restrict__ scores,        // [cc, max_pools]
    int cc, int active_pools, int max_pools, const int32_t *__restrict__ d_pos,
    const int32_t *__restrict__ d_mla_base = nullptr,
    const int32_t *__restrict__ d_slot_off = nullptr,
    const int32_t *__restrict__ d_slot_cnt = nullptr,
    int pos_off = 0,
    const int32_t *__restrict__ blk_tbl = nullptr) {
    if (d_slot_off) {
        const int si = blockIdx.z;
        const int s_off = d_slot_off[si];
        const int s_cnt = d_slot_cnt[si];
        if (s_cnt <= 0) return;
        iq += size_t(s_off) * 2048;
        hw += size_t(s_off) * 16;
        scores += size_t(s_off) * max_pools;
        cc = s_cnt;
        d_pos += s_off;
        if (d_mla_base) d_mla_base += s_off;
    }
    const int32_t *bt = blk_tbl ? (blk_tbl + (d_mla_base ? *d_mla_base : 0)) : nullptr;
    if (!blk_tbl && d_mla_base) pk += size_t((*d_mla_base) >> 2) * 128;
    const int t0 = blockIdx.y * 16;
    if (t0 >= cc) return;
    const int pos0 = *d_pos + pos_off;
    const int t_cnt = min(16, cc - t0);
    const int max_grp = (pos0 + t0 + t_cnt - 1) >> 2;
    if (max_grp <= 511) return;
    if (active_pools <= 0) active_pools = max_grp;

    const int tid = threadIdx.x; // 0..63
    const int wave = tid >> 5;   // 0..1
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int t_idx = t0 + r;
    const bool t_ok = (r < t_cnt);
    const int grp_t = (pos0 + t_idx) >> 2;
    const float hscale = 0.0220970869f;

    __shared__ _Float16 sK[2][16][136]; // 8.5 KB (+8 pad -> 0 LDS bank conflicts)
    __shared__ _Float16 sQ[16][136];    // 4.25 KB
    __shared__ float sHw[16][16];       // 1 KB (total 13.75 KB <= 16 KB -> 4 WGs/CU!)

    // Load sHw[16][16] once (64 threads x 4 floats)
    {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 64;
            const int tr = idx >> 4;
            const int hh = idx & 15;
            sHw[tr][hh] = (tr < t_cnt) ? (hw[size_t(t0 + tr) * 16 + hh] * hscale) : 0.0f;
        }
    }

    for (int g_blk = blockIdx.x * 32; g_blk < active_pools; g_blk += gridDim.x * 32) {
        // Load 32 pools x 128 FP16 into sK[2][16][128] (64 threads x 8 Half8)
        {
            const int w = tid >> 5;          // 0..1
            const int gr0 = (tid & 31) >> 4; // 0..1
            const int gc = (tid & 15) * 8;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int gr = gr0 + p * 2;
                const int g = g_blk + w * 16 + gr;
                Half8 kh{};
                if (g < active_pools) {
                    const int pg = hy41_phys_pool(bt, g);
                    __builtin_memcpy(&kh, pk + size_t(pg) * 128 + gc, 16);
                }
                __builtin_memcpy(&sK[w][gr][gc], &kh, 16);
            }
        }
        Float8 tot_acc{};
        for (int h = 0; h < 16; ++h) {
            // Load sQ[16][128] for head h (64 threads x 4 Half8)
            const int qc = (tid & 15) * 8;
            const int qr0 = tid >> 4; // 0..3
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int qr = qr0 + p * 4;
                Half8 qh{};
                if (qr < t_cnt) {
                    Float8 qf;
                    __builtin_memcpy(&qf, iq + (size_t(t0 + qr) * 16 + h) * 128 + qc, sizeof(Float8));
                    qh = __builtin_convertvector(qf, Half8);
                }
                __builtin_memcpy(&sQ[qr][qc], &qh, 16);
            }
            __syncthreads();

            Float8 d_acc{};
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int dc = c * 16 + half;
                Half8 kh, qh;
                __builtin_memcpy(&kh, &sK[wave][r][dc], 16);
                __builtin_memcpy(&qh, &sQ[r][dc], 16);
                d_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kh, qh, d_acc);
            }
            const float hw_th = sHw[r][h];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                tot_acc[i] = fmaf(fmaxf(d_acc[i], 0.0f), hw_th, tot_acc[i]);
            }
            __syncthreads();
        }
        if (t_ok && grp_t > 511) {
            const int g_base = g_blk + wave * 16 + half;
            float *dst = scores + size_t(t_idx) * max_pools + g_base;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (g_base + i < grp_t) dst[i] = tot_acc[i];
            }
        }
    }
}

static __device__ __forceinline__ uint32_t idx_f2key(float f) {
    uint32_t b = __float_as_uint(f);
    return b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

// 4-pass MSB-first 8-bit radix top-511 selector per token t! Grid: (T), block: 256 threads.
static __global__ void hy41_idx_top511(
    const float *__restrict__ scores,
    int32_t *__restrict__ top_g, // [T, 511]
    int max_pools, const int32_t *__restrict__ d_pos,
    bool per_tok = false,
    int pos_off = 0) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int pos = per_tok ? d_pos[t] : ((*d_pos) + pos_off + t);
    const int grp = pos >> 2;
    if (grp <= 511) return;
    const float *sc = scores + size_t(t) * max_pools;
    int32_t *out = top_g + size_t(t) * 511;

    __shared__ int hist[4][256]; // 4-bank replicated histogram -> 4x less LDS atomic contention at 64K-262K ctx
    __shared__ int s_wt[8];
    __shared__ uint32_t prefix_s;
    __shared__ int need_s;
    __shared__ uint32_t thr_s;
    const int wave = tid >> 5, lane = tid & 31;
    const int hbank = wave & 3;
    if (tid == 0) { prefix_s = 0; need_s = 511; }
    __syncthreads();

    const int grp4 = grp >> 2;
    const float4 *sc4 = reinterpret_cast<const float4 *>(sc);
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
        hist[0][tid] = 0; hist[1][tid] = 0; hist[2][tid] = 0; hist[3][tid] = 0;
        const uint32_t pref = prefix_s;
        const int rem = need_s;
        __syncthreads();
        if (pass == 0) {
            for (int g4 = tid; g4 < grp4; g4 += 256) {
                const float4 v = sc4[g4];
                atomicAdd(&hist[hbank][(idx_f2key(v.x) >> 24) & 255u], 1);
                atomicAdd(&hist[hbank][(idx_f2key(v.y) >> 24) & 255u], 1);
                atomicAdd(&hist[hbank][(idx_f2key(v.z) >> 24) & 255u], 1);
                atomicAdd(&hist[hbank][(idx_f2key(v.w) >> 24) & 255u], 1);
            }
            const int tail = (grp4 << 2) + tid;
            if (tail < grp) atomicAdd(&hist[hbank][(idx_f2key(sc[tail]) >> 24) & 255u], 1);
        } else {
            for (int g4 = tid; g4 < grp4; g4 += 256) {
                const float4 v = sc4[g4];
                const uint32_t kx = idx_f2key(v.x), ky = idx_f2key(v.y);
                const uint32_t kz = idx_f2key(v.z), kw = idx_f2key(v.w);
                if ((kx & mask) == pref) atomicAdd(&hist[hbank][(kx >> shift) & 255u], 1);
                if ((ky & mask) == pref) atomicAdd(&hist[hbank][(ky >> shift) & 255u], 1);
                if ((kz & mask) == pref) atomicAdd(&hist[hbank][(kz >> shift) & 255u], 1);
                if ((kw & mask) == pref) atomicAdd(&hist[hbank][(kw >> shift) & 255u], 1);
            }
            const int tail = (grp4 << 2) + tid;
            if (tail < grp) {
                const uint32_t k = idx_f2key(sc[tail]);
                if ((k & mask) == pref) atomicAdd(&hist[hbank][(k >> shift) & 255u], 1);
            }
        }
        __syncthreads();
        const int rev_b = 255 - tid;
        const int c = hist[0][rev_b] + hist[1][rev_b] + hist[2][rev_b] + hist[3][rev_b];
        int wi = c;
#pragma unroll
        for (int step = 1; step < 32; step <<= 1) {
            const int other = __shfl_up(wi, step, 32);
            if (lane >= step) wi += other;
        }
        if (lane == 31) s_wt[wave] = wi;
        __syncthreads();
        if (wave == 0) {
            int wt = (lane < 8) ? s_wt[lane] : 0;
            int incl = wt;
#pragma unroll
            for (int step = 1; step < 8; step <<= 1) {
                const int other = __shfl_up(incl, step, 32);
                if (lane >= step) incl += other;
            }
            if (lane < 8) s_wt[lane] = incl - wt;
        }
        __syncthreads();
        const int incl = s_wt[wave] + wi;
        const int excl = incl - c;
        if (excl < rem && incl >= rem) {
            prefix_s = pref | (uint32_t(rev_b) << shift);
            need_s = rem - excl;
        }
        __syncthreads();
    }
    if (tid == 0) { thr_s = prefix_s; }
    __syncthreads();
    const uint32_t thr = thr_s;
    const uint32_t rank = uint32_t(need_s);
    // Deterministic parallel compaction: ascending pool order, cutoff ties broken by smallest pool g.
    __shared__ uint32_t wtot[8];
    __shared__ uint32_t chunk_tot;
    const uint32_t lane_mask = (1u << lane) - 1u;
    uint32_t gt_running = 0, eq_running = 0;
    for (int base = 0; base < grp; base += 256) {
        const int g = base + tid;
        const bool ok = g < grp;
        const uint32_t k = ok ? idx_f2key(sc[g]) : 0u;
        const bool is_gt = ok && k > thr;
        const bool is_eq = ok && k == thr;
        const uint32_t gt_mask = uint32_t(__ballot(is_gt));
        const uint32_t eq_mask = uint32_t(__ballot(is_eq));
        const uint32_t gt_in_wave = __popc(gt_mask & lane_mask);
        const uint32_t eq_in_wave = __popc(eq_mask & lane_mask);
        if (lane == 0) wtot[wave] = uint32_t(__popc(gt_mask)) | (uint32_t(__popc(eq_mask)) << 10);
        __syncthreads();
        if (wave == 0) {
            uint32_t wt = (lane < 8) ? wtot[lane] : 0u;
            uint32_t incl = wt;
#pragma unroll
            for (int step = 1; step < 8; step <<= 1) {
                const uint32_t other = __shfl_up(incl, step, 32);
                if (lane >= step) incl += other;
            }
            if (lane < 8) wtot[lane] = incl - wt;
            if (lane == 7) chunk_tot = incl;
        }
        __syncthreads();
        const uint32_t w_excl = wtot[wave];
        const uint32_t gt_before = gt_running + (w_excl & 0x3FFu) + gt_in_wave;
        const uint32_t eq_before = eq_running + (w_excl >> 10) + eq_in_wave;
        if (is_gt || (is_eq && eq_before < rank)) {
            const uint32_t slot = gt_before + (eq_before < rank ? eq_before : rank);
            if (slot < 511u) out[slot] = g;
        }
        const uint32_t ct = chunk_tot;
        gt_running += ct & 0x3FFu;
        eq_running += ct >> 10;
        if (gt_running + (eq_running < rank ? eq_running : rank) >= 511u) break;
        __syncthreads();
    }
}

// Head-tiled RDNA4 WMMA Sparse FP8 MLA attention for prefill when pos >= 2048!
// 1 block = 1 token t x all local_NH heads (<= 11 <= 16): reads each selected KV row 1x instead of 11x!
// Grid: (T), block: 128 threads (4 waves cooperating on 512 latent dims).
static __global__ void hy41_mla_attn_fp8_sparse_wmma(
    const float *__restrict__ q_abs,
    const float *__restrict__ q_full,
    const uint8_t *__restrict__ kv,
    const float *__restrict__ kv_scales,
    const float *__restrict__ sinks,
    const int32_t *__restrict__ top_g, // [T, 511]
    float *__restrict__ lat_out,
    int local_NH, const int32_t *__restrict__ d_pos,
    const int32_t *__restrict__ blk_tbl = nullptr) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int pos = (*d_pos) + t;
    const int grp = pos >> 2;
    const bool sparse = (grp > 511);
    const int n_keys = sparse ? (511 * 4 + (pos & 3) + 1) : (pos + 1);
    const int32_t *tg = top_g + size_t(t) * 511;

    __shared__ _Float16 sK[16][520];  // 16.25 KB
    __shared__ _Float16 sKr[16][72];  // 2.25 KB (+8 pad)
    __shared__ float sS[4][16][17];   // 4.25 KB (+1 pad eliminates 8-way LDS bank conflicts; 22.75 KB -> 2 blocks/CU!)

    const bool h_ok = (r < local_NH);
    const int d_base = wave * 128;

    // Register-resident Q per lane (eliminates 18 KB LDS -> 2x occupancy on all 12 DSA layers!)
    Half8 q_reg[8];
    if (h_ok) {
        const float *qrp = q_abs + (size_t(t) * local_NH + r) * 512 + d_base + half;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            Float8 qf;
            __builtin_memcpy(&qf, qrp + c * 16, sizeof(Float8));
            q_reg[c] = __builtin_convertvector(qf, Half8);
        }
    } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) q_reg[c] = Half8{};
    }
    Half8 qr_reg[4];
    if (wave == 0 && h_ok) {
        const float *qrr = q_full + (size_t(t) * local_NH + r) * 256 + 192 + half;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            Float8 qf;
            __builtin_memcpy(&qf, qrr + c * 16, sizeof(Float8));
            qr_reg[c] = __builtin_convertvector(qf, Half8);
        }
    } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) qr_reg[c] = Half8{};
    }

    float m_max = h_ok ? sinks[r] : -1e30f;
    float l_sum = 1.0f;
    Float8 O[8] = {};

    for (int k0 = 0; k0 < n_keys; k0 += 16) {
        // Gather & dequant 16 selected KV rows ONCE for all local_NH heads!
        const int kc = (tid & 31) * 16;
        const int kr0 = tid >> 5; // 0..3
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kr = kr0 + p * 4;
            const int idx = k0 + kr;
            _Float16 *dst = &sK[kr][kc];
            if (idx < n_keys) {
                const int lslot = sparse ? ((idx < 2044) ? (tg[idx >> 2] * 4 + (idx & 3)) : (grp * 4 + (idx - 2044))) : idx;
                const int slot = hy41_phys_tok(blk_tbl, lslot);
                const _Float16 sc_h = _Float16(kv_scales[size_t(slot) * 2 + 0]);
                const Half2 hsc = {sc_h, sc_h};
                uint4 kv4;
                __builtin_memcpy(&kv4, kv + size_t(slot) * 576 + kc, 16);
                uint32_t words[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
                Half2 *dst2 = reinterpret_cast<Half2 *>(dst);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w = words[j];
                    dst2[j * 2 + 0] = fp8x2_to_half2<0>(w) * hsc;
                    dst2[j * 2 + 1] = fp8x2_to_half2<1>(w) * hsc;
                }
            } else {
                Half8 z{};
                __builtin_memcpy(dst, &z, 16);
                __builtin_memcpy(dst + 8, &z, 16);
            }
        }
        if (tid < 64) {
            const int kr = tid >> 2;
            const int krc = (tid & 3) * 16;
            const int idx = k0 + kr;
            _Float16 *dst = &sKr[kr][krc];
            if (idx < n_keys) {
                const int lslot = sparse ? ((idx < 2044) ? (tg[idx >> 2] * 4 + (idx & 3)) : (grp * 4 + (idx - 2044))) : idx;
                const int slot = hy41_phys_tok(blk_tbl, lslot);
                const float sc_k = kv_scales[size_t(slot) * 2 + 1];
                uint4 kv4;
                __builtin_memcpy(&kv4, kv + size_t(slot) * 576 + 512 + krc, 16);
                uint32_t words[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
                Half2 *dst2 = reinterpret_cast<Half2 *>(dst);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w = words[j];
                    dst2[j * 2 + 0] = fp8x2_scale_to_half2<0>(w, sc_k);
                    dst2[j * 2 + 1] = fp8x2_scale_to_half2<1>(w, sc_k);
                }
            } else {
                Half8 z{};
                __builtin_memcpy(dst, &z, 16);
                __builtin_memcpy(dst + 8, &z, 16);
            }
        }
        __syncthreads();

        Float8 s_acc{};
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int dc = d_base + c * 16 + half;
            Half8 kh;
            __builtin_memcpy(&kh, &sK[r][dc], 16);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kh, q_reg[c], s_acc);
        }
        if (wave == 0) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int dc = c * 16 + half;
                Half8 kh;
                __builtin_memcpy(&kh, &sKr[r][dc], 16);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kh, qr_reg[c], s_acc);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sS[wave][r][half + i] = s_acc[i];
        __syncthreads();

        float sc[8];
        float tmax = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = k0 + half + i;
            if (!h_ok || idx >= n_keys) {
                sc[i] = -1e30f;
            } else {
                sc[i] = (sS[0][r][half + i] + sS[1][r][half + i] + sS[2][r][half + i] + sS[3][r][half + i]) * 0.0625f;
                tmax = fmaxf(tmax, sc[i]);
            }
        }
        tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
        const float next_m = fmaxf(m_max, tmax);
        const float alpha = __expf(m_max - next_m);
        l_sum *= alpha;
        m_max = next_m;
#pragma unroll
        for (int c = 0; c < 8; ++c) O[c] *= alpha;

        Half8 ph;
        float row_l = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = (sc[i] > -1e20f) ? __expf(sc[i] - next_m) : 0.0f;
            ph[i] = _Float16(w);
            row_l += w;
        }
        row_l += __shfl_xor(row_l, 16, 32);
        l_sum += row_l;

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d_col = d_base + c * 16 + r;
            Half8 vh;
#pragma unroll
            for (int i = 0; i < 8; ++i) vh[i] = sK[half + i][d_col];
            O[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vh, ph, O[c]);
        }
        __syncthreads();
    }

    if (h_ok) {
        const float inv = 1.0f / l_sum;
        float *out = lat_out + (size_t(t) * local_NH + r) * 512 + d_base + half;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            Float8 ov = O[c] * inv;
            __builtin_memcpy(out + c * 16, &ov, sizeof(Float8));
        }
    }
}

// Head-tiled Split-KV RDNA4 WMMA FlashDecoding for T >= 2 verify & DFly!
// Reads each KV row ONCE for up to 16 heads (11x fewer KV reads on MLA/DFly, 11x fewer on SWA) with 8 splits.
// Grid: (8, ceil(local_NH/16), T), block: 128 threads (4 waves x 128 latent dims).
static __global__ void hy41_mla_attn_fp8_split_wmma(
    const float *__restrict__ q_abs,
    const float *__restrict__ q_full,
    const uint8_t *__restrict__ kv,
    const float *__restrict__ kv_scales,
    float *__restrict__ part_acc,
    float *__restrict__ part_m,
    float *__restrict__ part_l,
    int local_NH, const int32_t *__restrict__ d_pos, int cache_cap, bool is_swa, int window,
    const int32_t *__restrict__ top_g = nullptr,
    bool shared_top_g = false,
    const int32_t *__restrict__ d_kv_base = nullptr,
    bool per_tok = false,
    const int32_t *__restrict__ blk_tbl = nullptr,
    const int32_t *__restrict__ d_anchor_pos = nullptr,
    const int32_t *__restrict__ d_tg_slot_idx = nullptr,
    int tg_slot_stride = 0) {
    const int sp = blockIdx.x;
    const int h_base = blockIdx.y * 16;
    const int t = blockIdx.z;
    const int32_t *bt = nullptr;
    if (!is_swa && blk_tbl) {
        const int off = d_kv_base ? (per_tok ? d_kv_base[t] : *d_kv_base) : 0;
        bt = blk_tbl + off;
    } else if (d_kv_base) {
        const size_t kb = size_t(per_tok ? d_kv_base[t] : *d_kv_base);
        kv += kb * 576;
        kv_scales += kb * 2;
    }
    const int h_cnt = min(16, local_NH - h_base);
    if (h_cnt <= 0) return;

    const int pos = per_tok ? d_pos[t] : ((*d_pos) + t);
    const int anchor_pos = d_anchor_pos ? d_anchor_pos[t] : (*d_pos);
    const int grp = pos >> 2;
    const bool sparse = (!is_swa && top_g != nullptr && (shared_top_g ? (anchor_pos > 2048) : (grp > 511)));
    const int tail_start = shared_top_g ? (((anchor_pos - 1) >> 2) * 4) : (grp * 4);
    const int j_start = sparse ? 0 : (is_swa ? max(0, pos - window + 1) : 0);
    const int j_end = sparse ? (511 * 4 + (pos - tail_start + 1)) : (pos + 1);
    const int len = j_end - j_start;
    const int n_splits = gridDim.x;
    const int chunk = (len + n_splits - 1) / n_splits;
    const int a = j_start + sp * chunk;
    const int b = min(j_end, a + chunk);

    const int tid = threadIdx.x;
    const int wave = tid >> 5; // 0..3 -> d_base = wave * 128
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int d_base = wave * 128;
    const bool h_ok = r < h_cnt;

    if (a >= b) {
        if (h_ok && wave == 0 && half == 0) {
            const size_t th = size_t(t) * local_NH + (h_base + r);
            part_m[th * n_splits + sp] = -1e30f;
            part_l[th * n_splits + sp] = 0.0f;
        }
        return;
    }

    const int32_t *tg = sparse
        ? (shared_top_g
            ? (d_tg_slot_idx ? (top_g + size_t(d_tg_slot_idx[t]) * tg_slot_stride) : top_g)
            : (top_g + size_t(t) * 511))
        : nullptr;

    __shared__ _Float16 sK[16][520];  // 16.25 KB (+8 pad)
    __shared__ _Float16 sKr[16][72];  //  2.25 KB (+8 pad, bank-free)
    __shared__ float sS[4][16][17];   //  4.25 KB (+1 pad eliminates 8-way LDS bank conflicts, keeps 2 WGs/CU)

    // Load Q_abs [h_cnt, 512] and Q_rope [h_cnt, 64] directly into wave registers
    Half8 q_reg[8] = {};
    Half8 qr_reg[4] = {};
    if (h_ok) {
        const float *qa_row = q_abs + (size_t(t) * local_NH + h_base + r) * 512 + d_base + half;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            Float8 qf;
            __builtin_memcpy(&qf, qa_row + c * 16, sizeof(Float8));
            q_reg[c] = __builtin_convertvector(qf, Half8);
        }
        if (wave == 0) {
            const float *qr_row = q_full + (size_t(t) * local_NH + h_base + r) * 256 + 192 + half;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                Float8 qf;
                __builtin_memcpy(&qf, qr_row + c * 16, sizeof(Float8));
                qr_reg[c] = __builtin_convertvector(qf, Half8);
            }
        }
    }

    Float8 O[8] = {};
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const int kc = (tid & 31) * 16; // 32 lanes cover 512 bytes = 1 contiguous KV row per wave!
    const int kr0 = tid >> 5;       // 4 waves x 4 passes = 16 rows
    for (int k0 = a; k0 < b; k0 += 16) {
        const int k_cnt = min(16, b - k0);
        // Load 16 FP8 KV rows into sK[16][512] + sKr[16][64] with coalesced 1-row/wave reads.
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int row = kr0 + pass * 4;
            const int j = k0 + row;
            Half2 *dst2 = reinterpret_cast<Half2 *>(&sK[row][kc]);
            if (j < b) {
                const int lslot = sparse ? ((j < 2044) ? (tg[j >> 2] * 4 + (j & 3)) : (tail_start + (j - 2044)))
                                         : (is_swa ? (j % cache_cap) : j);
                const int slot = is_swa ? lslot : hy41_phys_tok(bt, lslot);
                const _Float16 sc_c = _Float16(kv_scales[size_t(slot) * 2 + 0]);
                const Half2 hsc = {sc_c, sc_c};
                uint4 kv4;
                __builtin_memcpy(&kv4, kv + size_t(slot) * 576 + kc, 16);
                dst2[0] = fp8x2_to_half2<0>(kv4.x) * hsc;
                dst2[1] = fp8x2_to_half2<1>(kv4.x) * hsc;
                dst2[2] = fp8x2_to_half2<0>(kv4.y) * hsc;
                dst2[3] = fp8x2_to_half2<1>(kv4.y) * hsc;
                dst2[4] = fp8x2_to_half2<0>(kv4.z) * hsc;
                dst2[5] = fp8x2_to_half2<1>(kv4.z) * hsc;
                dst2[6] = fp8x2_to_half2<0>(kv4.w) * hsc;
                dst2[7] = fp8x2_to_half2<1>(kv4.w) * hsc;
            } else {
                Half8 z{};
                __builtin_memcpy(dst2, &z, 16);
                __builtin_memcpy(dst2 + 4, &z, 16);
            }
        }
        {
            const int row = tid >> 3;
            const int col = (tid & 7) * 8;
            const int j = k0 + row;
            Half2 *dst2 = reinterpret_cast<Half2 *>(&sKr[row][col]);
            if (j < b) {
                const int lslot = sparse ? ((j < 2044) ? (tg[j >> 2] * 4 + (j & 3)) : (tail_start + (j - 2044)))
                                         : (is_swa ? (j % cache_cap) : j);
                const int slot = is_swa ? lslot : hy41_phys_tok(bt, lslot);
                const float sc_k = kv_scales[size_t(slot) * 2 + 1];
                uint2 kp2;
                __builtin_memcpy(&kp2, kv + size_t(slot) * 576 + 512 + col, 8);
                dst2[0] = fp8x2_scale_to_half2<0>(kp2.x, sc_k);
                dst2[1] = fp8x2_scale_to_half2<1>(kp2.x, sc_k);
                dst2[2] = fp8x2_scale_to_half2<0>(kp2.y, sc_k);
                dst2[3] = fp8x2_scale_to_half2<1>(kp2.y, sc_k);
            } else {
                Half8 z{};
                __builtin_memcpy(dst2, &z, 16);
            }
        }
        __syncthreads();

        Float8 s_acc{};
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int dc = d_base + c * 16 + half;
            Half8 kh;
            __builtin_memcpy(&kh, &sK[r][dc], 16);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kh, q_reg[c], s_acc);
        }
        if (wave == 0) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int dc = c * 16 + half;
                Half8 kh;
                __builtin_memcpy(&kh, &sKr[r][dc], 16);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kh, qr_reg[c], s_acc);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sS[wave][r][half + i] = s_acc[i];
        __syncthreads();

        float sc[8];
        float tmax = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (!h_ok || (half + i) >= k_cnt) {
                sc[i] = -1e30f;
            } else {
                sc[i] = (sS[0][r][half + i] + sS[1][r][half + i] + sS[2][r][half + i] + sS[3][r][half + i]) * 0.0625f;
                tmax = fmaxf(tmax, sc[i]);
            }
        }
        tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
        const float next_m = fmaxf(m_max, tmax);
        const float alpha = __expf(m_max - next_m);
        l_sum *= alpha;
        m_max = next_m;
#pragma unroll
        for (int c = 0; c < 8; ++c) O[c] *= alpha;

        Half8 ph;
        float row_l = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = (sc[i] > -1e20f) ? __expf(sc[i] - next_m) : 0.0f;
            ph[i] = _Float16(w);
            row_l += w;
        }
        row_l += __shfl_xor(row_l, 16, 32);
        l_sum += row_l;

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d_col = d_base + c * 16 + r;
            Half8 vh;
#pragma unroll
            for (int i = 0; i < 8; ++i) vh[i] = sK[half + i][d_col];
            O[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vh, ph, O[c]);
        }
        __syncthreads();
    }

    if (h_ok) {
        const size_t th = size_t(t) * local_NH + (h_base + r);
        const size_t ph = (size_t(t) * n_splits + sp) * local_NH + (h_base + r);
        float *out = part_acc + ph * 512 + d_base + half;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            __builtin_memcpy(out + c * 16, &O[c], sizeof(Float8));
        }
        if (wave == 0 && half == 0) {
            part_m[th * n_splits + sp] = m_max;
            part_l[th * n_splits + sp] = l_sum;
        }
    }
}

// Coalesced uint4 Split-KV FlashDecoding for T >= 1 decode/verify/draft (supports optional DSA top_g or DFly sink+recency cap!).
static __global__ void hy41_mla_attn_fp8_split(
    const float *__restrict__ q_abs,
    const float *__restrict__ q_full,
    const uint8_t *__restrict__ kv,
    const float *__restrict__ kv_scales,
    float *__restrict__ part_acc,
    float *__restrict__ part_m,
    float *__restrict__ part_l,
    int local_NH, const int32_t *__restrict__ d_pos, int cache_cap, bool is_swa, int window,
    const int32_t *__restrict__ top_g = nullptr,
    bool shared_top_g = false,
    const int32_t *__restrict__ d_kv_base = nullptr,
    const int32_t *__restrict__ blk_tbl = nullptr) {
    const int32_t *bt = nullptr;
    if (!is_swa && blk_tbl) {
        bt = blk_tbl + (d_kv_base ? *d_kv_base : 0);
    } else if (d_kv_base) {
        const size_t kb = size_t(*d_kv_base);
        kv += kb * 576;
        kv_scales += kb * 2;
    }
    const int sp = blockIdx.x, h = blockIdx.y, t = blockIdx.z, lane = threadIdx.x;
    if (h >= local_NH) return;
    const int pos = (*d_pos) + t;
    const int grp = pos >> 2;
    const bool sparse = (!is_swa && top_g != nullptr && (shared_top_g ? ((*d_pos) > 2048) : (grp > 511)));
    const int tail_start = shared_top_g ? ((((*d_pos) - 1) >> 2) * 4) : (grp * 4);
    const int j_start = sparse ? 0 : (is_swa ? max(0, pos - window + 1) : 0);
    const int j_end = sparse ? (511 * 4 + (pos - tail_start + 1)) : (pos + 1);
    const int len = j_end - j_start;
    const int n_splits = gridDim.x;
    const int chunk = (len + n_splits - 1) / n_splits;
    const int a = j_start + sp * chunk;
    const int b = min(j_end, a + chunk);
    const int32_t *tg = sparse ? (shared_top_g ? top_g : (top_g + size_t(t) * 511)) : nullptr;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0;

    if (a < b) {
        const float scale = 0.0625f;
        const float4 *qa4 = reinterpret_cast<const float4 *>(q_abs + (size_t(t) * local_NH + h) * 512) + lane * 4;
        const float4 q0 = qa4[0], q1 = qa4[1], q2 = qa4[2], q3 = qa4[3];
        const float *qr = q_full + (size_t(t) * local_NH + h) * 256 + 192;
        const float qr0 = qr[2 * lane], qr1 = qr[2 * lane + 1];

        for (int j = a; j < b; ++j) {
            const int lslot = sparse ? ((j < 2044) ? (tg[j >> 2] * 4 + (j & 3)) : (tail_start + (j - 2044)))
                                     : (is_swa ? (j % cache_cap) : j);
            const int slot = is_swa ? lslot : hy41_phys_tok(bt, lslot);
            const uint8_t *kj = kv + size_t(slot) * 576;
            const float sc_c = kv_scales[size_t(slot) * 2 + 0];
            const float sc_k = kv_scales[size_t(slot) * 2 + 1];
            const uint4 kv4 = reinterpret_cast<const uint4 *>(kj)[lane];
            const Float2 kv01 = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.x, 0), kv23 = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.x, 1);
            const Float2 kv45 = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.y, 0), kv67 = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.y, 1);
            const Float2 kv89 = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.z, 0), kvab = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.z, 1);
            const Float2 kvcd = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.w, 0), kvef = __builtin_amdgcn_cvt_pk_f32_fp8(kv4.w, 1);
            const float k0 = kv01[0], k1 = kv01[1], k2 = kv23[0], k3 = kv23[1];
            const float k4 = kv45[0], k5 = kv45[1], k6 = kv67[0], k7 = kv67[1];
            const float k8 = kv89[0], k9 = kv89[1], k10 = kvab[0], k11 = kvab[1];
            const float k12 = kvcd[0], k13 = kvcd[1], k14 = kvef[0], k15 = kvef[1];
            float dot_c = fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)))
                        + fmaf(q1.x, k4, fmaf(q1.y, k5, fmaf(q1.z, k6, q1.w * k7)))
                        + fmaf(q2.x, k8, fmaf(q2.y, k9, fmaf(q2.z, k10, q2.w * k11)))
                        + fmaf(q3.x, k12, fmaf(q3.y, k13, fmaf(q3.z, k14, q3.w * k15)));
            const uint16_t kp2 = reinterpret_cast<const uint16_t *>(kj + 512)[lane];
            const Float2 kpf = __builtin_amdgcn_cvt_pk_f32_fp8(uint32_t(kp2), 0);
            float dot_k = qr0 * kpf[0] + qr1 * kpf[1];
            float dot = dot_c * sc_c + dot_k * sc_k;
            for (int off = 16; off; off >>= 1) dot += __shfl_xor(dot, off, 32);
            const float sc = dot * scale;
            const float next_m = fmaxf(m_max, sc);
            const float alpha = __expf(m_max - next_m);
            const float w = __expf(sc - next_m);
            const float ws = w * sc_c;
            m_max = next_m;
            l_sum = l_sum * alpha + w;
            a0 = a0*alpha + ws*k0; a1 = a1*alpha + ws*k1; a2 = a2*alpha + ws*k2; a3 = a3*alpha + ws*k3;
            a4 = a4*alpha + ws*k4; a5 = a5*alpha + ws*k5; a6 = a6*alpha + ws*k6; a7 = a7*alpha + ws*k7;
            a8 = a8*alpha + ws*k8; a9 = a9*alpha + ws*k9; a10 = a10*alpha + ws*k10; a11 = a11*alpha + ws*k11;
            a12 = a12*alpha + ws*k12; a13 = a13*alpha + ws*k13; a14 = a14*alpha + ws*k14; a15 = a15*alpha + ws*k15;
        }
    }
    const size_t th = size_t(t) * local_NH + h;
    const size_t ph = (size_t(t) * n_splits + sp) * local_NH + h;
    float4 *out4 = reinterpret_cast<float4 *>(part_acc + ph * 512) + lane * 4;
    out4[0] = {a0, a1, a2, a3};
    out4[1] = {a4, a5, a6, a7};
    out4[2] = {a8, a9, a10, a11};
    out4[3] = {a12, a13, a14, a15};
    if (lane == 0) {
        part_m[th * n_splits + sp] = m_max;
        part_l[th * n_splits + sp] = l_sum;
    }
}

// Grid: (local_NH, T), block: 128 (4 waves x float4 = 512 dims, 2x occupancy + 4x fewer memory ops).
static __global__ void hy41_mla_attn_combine(
    const float *__restrict__ part_acc,
    const float *__restrict__ part_m,
    const float *__restrict__ part_l,
    const float *__restrict__ sinks,
    float *__restrict__ lat_out,
    int local_NH = 0, int n_splits = 16) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int NH = local_NH > 0 ? local_NH : gridDim.x;
    const int ns = min(n_splits, 16);
    const size_t th = size_t(t) * NH + h;
    __shared__ float sm[16], sl[16], sw[16], s_inv;
    if (tid < ns) {
        sm[tid] = part_m[th * n_splits + tid];
        sl[tid] = part_l[th * n_splits + tid];
    }
    __syncthreads();
    if (tid == 0) {
        float gmax = sinks[h];
        for (int s = 0; s < ns; ++s) gmax = fmaxf(gmax, sm[s]);
        float gsum = __expf(sinks[h] - gmax);
        for (int s = 0; s < ns; ++s) {
            float w = sl[s] > 0.0f ? __expf(sm[s] - gmax) : 0.0f;
            sw[s] = w;
            gsum += w * sl[s];
        }
        s_inv = 1.0f / gsum;
    }
    __syncthreads();
    const float inv = s_inv;
    float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < ns; ++s) {
        const float w = sw[s];
        if (w > 0.0f) {
            const float *p = part_acc + ((size_t(t) * n_splits + s) * NH + h) * 512;
            const float4 pv = reinterpret_cast<const float4 *>(p)[tid];
            acc.x = fmaf(w, pv.x, acc.x);
            acc.y = fmaf(w, pv.y, acc.y);
            acc.z = fmaf(w, pv.z, acc.z);
            acc.w = fmaf(w, pv.w, acc.w);
        }
    }
    float4 *out4 = reinterpret_cast<float4 *>(lat_out + th * 512);
    out4[tid] = {acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
}

// WMMA W_UK for verify/DFly/small-T (T > 1): q_abs[T, NH, 512] = q_nope[T, NH, 192] @ W_UK[NH, 512, 192]^T
// Grid: (512/32, ceil(T/16), NH), block: 64 threads (2 waves = 32 latent dims x 16 tokens -> 160-352 blocks across 64 CUs).
static __global__ void hy41_mla_absorb_q_wmma(
    const float *__restrict__ q,        // [T, local_NH, 256]
    const uint16_t *__restrict__ w_ukT, // [local_NH, 512, 192] BF16
    float *__restrict__ q_abs,          // [T, local_NH, 512]
    int T, int local_NH) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int c0 = (blockIdx.x * 2 + wave) * 16;
    const int t0 = blockIdx.y * 16;
    const int h = blockIdx.z;
    if (h >= local_NH || c0 >= 512 || t0 >= T) return;
    const bool t_ok = (t0 + r) < T;
    const uint16_t *w_row = w_ukT + (size_t(h) * 512 + c0 + r) * 192;
    const float *q_row = t_ok ? (q + (size_t(t0 + r) * local_NH + h) * 256) : q;

    Float8 acc{};
    for (int k = 0; k < 192; k += 16) {
        uint4 wv;
        __builtin_memcpy(&wv, w_row + k + half, 16);
        Half8 wh, qh{};
        wh[0] = _Float16(bf16_to_f32(wv.x & 0xFFFFu)); wh[1] = _Float16(bf16_to_f32(wv.x >> 16));
        wh[2] = _Float16(bf16_to_f32(wv.y & 0xFFFFu)); wh[3] = _Float16(bf16_to_f32(wv.y >> 16));
        wh[4] = _Float16(bf16_to_f32(wv.z & 0xFFFFu)); wh[5] = _Float16(bf16_to_f32(wv.z >> 16));
        wh[6] = _Float16(bf16_to_f32(wv.w & 0xFFFFu)); wh[7] = _Float16(bf16_to_f32(wv.w >> 16));
        if (t_ok) {
            Float8 qf;
            __builtin_memcpy(&qf, q_row + k + half, sizeof(Float8));
            qh = __builtin_convertvector(qf, Half8);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, qh, acc);
    }
    if (t_ok) {
        float *out = q_abs + (size_t(t0 + r) * local_NH + h) * 512 + c0 + half;
        __builtin_memcpy(out, &acc, sizeof(Float8));
    }
}

// WMMA W_UV + sigmoid(gate) for verify/DFly/small-T (T > 1): attn_out[T, NH, 256] = (lat_out[T, NH, 512] @ W_UV[NH, 256, 512]^T) * sig(gate)
// Grid: (256/16, ceil(T/16), NH), block: 32 threads (1 wave = 16 dims -> 160-352 blocks across 64 CUs, 0 idle CUs!).
static __global__ void hy41_mla_v_gate_wmma(
    const float *__restrict__ lat_out, // [T, local_NH, 512]
    const uint16_t *__restrict__ w_uv, // [local_NH, 256, 512] BF16
    const float *__restrict__ gate,    // [T, local_NH, 256]
    float *__restrict__ attn_out,      // [T, local_NH, 256]
    int T, int local_NH) {
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int d0 = blockIdx.x * 16;
    const int t0 = blockIdx.y * 16;
    const int h = blockIdx.z;
    if (h >= local_NH || d0 >= 256 || t0 >= T) return;
    const bool t_ok = (t0 + r) < T;
    const uint16_t *w_row = w_uv + (size_t(h) * 256 + d0 + r) * 512;
    const float *l_row = t_ok ? (lat_out + (size_t(t0 + r) * local_NH + h) * 512) : lat_out;

    Float8 acc{};
    for (int k = 0; k < 512; k += 16) {
        uint4 wv;
        __builtin_memcpy(&wv, w_row + k + half, 16);
        Half8 wh, lh{};
        wh[0] = _Float16(bf16_to_f32(wv.x & 0xFFFFu)); wh[1] = _Float16(bf16_to_f32(wv.x >> 16));
        wh[2] = _Float16(bf16_to_f32(wv.y & 0xFFFFu)); wh[3] = _Float16(bf16_to_f32(wv.y >> 16));
        wh[4] = _Float16(bf16_to_f32(wv.z & 0xFFFFu)); wh[5] = _Float16(bf16_to_f32(wv.z >> 16));
        wh[6] = _Float16(bf16_to_f32(wv.w & 0xFFFFu)); wh[7] = _Float16(bf16_to_f32(wv.w >> 16));
        if (t_ok) {
            Float8 lf;
            __builtin_memcpy(&lf, l_row + k + half, sizeof(Float8));
            lh = __builtin_convertvector(lf, Half8);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, lh, acc);
    }
    if (t_ok) {
        const size_t base = (size_t(t0 + r) * local_NH + h) * 256 + d0 + half;
        Float8 gv;
        __builtin_memcpy(&gv, gate + base, sizeof(Float8));
        Float8 res;
#pragma unroll
        for (int i = 0; i < 8; ++i) res[i] = acc[i] * hy_sig(gv[i]);
        __builtin_memcpy(attn_out + base, &res, sizeof(Float8));
    }
}

// LDS-tiled 64x64 FP16 WMMA absorb_q for prefill (T >= 32): 4x less weight/activation conversion traffic!
// Grid: (512/64, ceil(T/64), NH), block: 128 threads (4 waves x 4 WMMAs/wave).
static __global__ void hy41_mla_absorb_q_wmma_t64(
    const float *__restrict__ q,        // [T, local_NH, 256]
    const uint16_t *__restrict__ w_ukT, // [local_NH, 512, 192] BF16
    float *__restrict__ q_abs,          // [T, local_NH, 512]
    int T, int local_NH) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int c_blk = blockIdx.x * 64;
    const int t_blk = blockIdx.y * 64;
    const int h = blockIdx.z;
    if (h >= local_NH || c_blk >= 512 || t_blk >= T) return;

    __shared__ _Float16 sW[64][40]; // 5 KB (+8 pad, bank-free)
    __shared__ _Float16 sQ[64][40]; // 5 KB (+8 pad, bank-free)

    Float8 acc0{}, acc1{}, acc2{}, acc3{};
    const int kc = (tid & 3) * 8;
    const int row0 = tid >> 2; // 0..31
    const uint16_t *wh_base = w_ukT + (size_t(h) * 512 + c_blk) * 192;

    for (int k0 = 0; k0 < 192; k0 += 32) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int wr = row0 + p * 32;
            uint4 wv;
            __builtin_memcpy(&wv, wh_base + size_t(wr) * 192 + k0 + kc, 16);
            Half8 wh;
            wh[0] = _Float16(bf16_to_f32(wv.x & 0xFFFFu)); wh[1] = _Float16(bf16_to_f32(wv.x >> 16));
            wh[2] = _Float16(bf16_to_f32(wv.y & 0xFFFFu)); wh[3] = _Float16(bf16_to_f32(wv.y >> 16));
            wh[4] = _Float16(bf16_to_f32(wv.z & 0xFFFFu)); wh[5] = _Float16(bf16_to_f32(wv.z >> 16));
            wh[6] = _Float16(bf16_to_f32(wv.w & 0xFFFFu)); wh[7] = _Float16(bf16_to_f32(wv.w >> 16));
            __builtin_memcpy(&sW[wr][kc], &wh, 16);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tr = row0 + p * 32;
            const int gt = t_blk + tr;
            Half8 qh{};
            if (gt < T) {
                Float8 qf;
                __builtin_memcpy(&qf, q + (size_t(gt) * local_NH + h) * 256 + k0 + kc, sizeof(Float8));
                qh = __builtin_convertvector(qf, Half8);
            }
            __builtin_memcpy(&sQ[tr][kc], &qh, 16);
        }
        __syncthreads();

        const int wr = wave * 16 + r;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ko = sub * 16 + half;
            Half8 wh, q0, q1, q2, q3;
            __builtin_memcpy(&wh, &sW[wr][ko], 16);
            __builtin_memcpy(&q0, &sQ[r][ko], 16);
            __builtin_memcpy(&q1, &sQ[16 + r][ko], 16);
            __builtin_memcpy(&q2, &sQ[32 + r][ko], 16);
            __builtin_memcpy(&q3, &sQ[48 + r][ko], 16);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, q0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, q1, acc1);
            acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, q2, acc2);
            acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, q3, acc3);
        }
        __syncthreads();
    }

    const int c0 = c_blk + wave * 16 + half;
    const Float8 accs[4] = {acc0, acc1, acc2, acc3};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int gt = t_blk + m * 16 + r;
        if (gt < T) {
            __builtin_memcpy(q_abs + (size_t(gt) * local_NH + h) * 512 + c0, &accs[m], sizeof(Float8));
        }
    }
}

// LDS-tiled 64x64 FP16 WMMA v_gate for prefill (T >= 32): 4x less weight/activation traffic!
// Grid: (256/64, ceil(T/64), NH), block: 128 threads.
static __global__ void hy41_mla_v_gate_wmma_t64(
    const float *__restrict__ lat_out, // [T, local_NH, 512]
    const uint16_t *__restrict__ w_uv, // [local_NH, 256, 512] BF16
    const float *__restrict__ gate,    // [T, local_NH, 256]
    float *__restrict__ attn_out,      // [T, local_NH, 256]
    int T, int local_NH) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int d_blk = blockIdx.x * 64;
    const int t_blk = blockIdx.y * 64;
    const int h = blockIdx.z;
    if (h >= local_NH || d_blk >= 256 || t_blk >= T) return;

    __shared__ _Float16 sW[64][40]; // 5 KB
    __shared__ _Float16 sL[64][40]; // 5 KB

    Float8 acc0{}, acc1{}, acc2{}, acc3{};
    const int kc = (tid & 3) * 8;
    const int row0 = tid >> 2;
    const uint16_t *wh_base = w_uv + (size_t(h) * 256 + d_blk) * 512;

    for (int k0 = 0; k0 < 512; k0 += 32) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int wr = row0 + p * 32;
            uint4 wv;
            __builtin_memcpy(&wv, wh_base + size_t(wr) * 512 + k0 + kc, 16);
            Half8 wh;
            wh[0] = _Float16(bf16_to_f32(wv.x & 0xFFFFu)); wh[1] = _Float16(bf16_to_f32(wv.x >> 16));
            wh[2] = _Float16(bf16_to_f32(wv.y & 0xFFFFu)); wh[3] = _Float16(bf16_to_f32(wv.y >> 16));
            wh[4] = _Float16(bf16_to_f32(wv.z & 0xFFFFu)); wh[5] = _Float16(bf16_to_f32(wv.z >> 16));
            wh[6] = _Float16(bf16_to_f32(wv.w & 0xFFFFu)); wh[7] = _Float16(bf16_to_f32(wv.w >> 16));
            __builtin_memcpy(&sW[wr][kc], &wh, 16);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tr = row0 + p * 32;
            const int gt = t_blk + tr;
            Half8 lh{};
            if (gt < T) {
                Float8 lf;
                __builtin_memcpy(&lf, lat_out + (size_t(gt) * local_NH + h) * 512 + k0 + kc, sizeof(Float8));
                lh = __builtin_convertvector(lf, Half8);
            }
            __builtin_memcpy(&sL[tr][kc], &lh, 16);
        }
        __syncthreads();

        const int wr = wave * 16 + r;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ko = sub * 16 + half;
            Half8 wh, l0, l1, l2, l3;
            __builtin_memcpy(&wh, &sW[wr][ko], 16);
            __builtin_memcpy(&l0, &sL[r][ko], 16);
            __builtin_memcpy(&l1, &sL[16 + r][ko], 16);
            __builtin_memcpy(&l2, &sL[32 + r][ko], 16);
            __builtin_memcpy(&l3, &sL[48 + r][ko], 16);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, l0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, l1, acc1);
            acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, l2, acc2);
            acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, l3, acc3);
        }
        __syncthreads();
    }

    const int d0 = d_blk + wave * 16 + half;
    const Float8 accs[4] = {acc0, acc1, acc2, acc3};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int gt = t_blk + m * 16 + r;
        if (gt < T) {
            const size_t base = (size_t(gt) * local_NH + h) * 256 + d0;
            Float8 gf, ov;
            __builtin_memcpy(&gf, gate + base, sizeof(Float8));
#pragma unroll
            for (int i = 0; i < 8; ++i) ov[i] = accs[m][i] * hy_sig(gf[i]);
            __builtin_memcpy(attn_out + base, &ov, sizeof(Float8));
        }
    }
}

// 4-row-per-block vectorized W_UV + sigmoid(gate) for decode (T=1). Grid: (256/4, local_NH, T), block: 128 threads.
static __global__ void hy41_mla_v_gate(
    const float *__restrict__ lat_out,
    const uint16_t *__restrict__ w_uv, // [local_NH, 256, 512] BF16
    const float *__restrict__ gate,
    float *__restrict__ attn_out,
    int local_NH) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + wave;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (h >= local_NH) return;
    const float4 *x4 = reinterpret_cast<const float4 *>(lat_out + (size_t(t) * local_NH + h) * 512);
    const uint4 *w8 = reinterpret_cast<const uint4 *>(w_uv + (size_t(h) * 256 + d) * 512);
    float acc = 0.0f;
    for (int i = lane; i < 64; i += 32) {
        const float4 xa = x4[2 * i];
        const float4 xb = x4[2 * i + 1];
        const uint4 wv = w8[i];
        acc = fmaf(xa.x, bf16_to_f32(wv.x & 0xFFFFu), acc);
        acc = fmaf(xa.y, bf16_to_f32(wv.x >> 16), acc);
        acc = fmaf(xa.z, bf16_to_f32(wv.y & 0xFFFFu), acc);
        acc = fmaf(xa.w, bf16_to_f32(wv.y >> 16), acc);
        acc = fmaf(xb.x, bf16_to_f32(wv.z & 0xFFFFu), acc);
        acc = fmaf(xb.y, bf16_to_f32(wv.z >> 16), acc);
        acc = fmaf(xb.z, bf16_to_f32(wv.w & 0xFFFFu), acc);
        acc = fmaf(xb.w, bf16_to_f32(wv.w >> 16), acc);
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) {
        const size_t idx = (size_t(t) * local_NH + h) * 256 + d;
        attn_out[idx] = acc * hy_sig(gate[idx]);
    }
}

static __global__ void hy41_swiglu_mul(float *__restrict__ gate, const float *__restrict__ up, int n) {
    const int i4 = blockIdx.x * 256 + threadIdx.x;
    const int base = i4 * 4;
    if (base + 3 < n) {
        float4 gv = reinterpret_cast<const float4 *>(gate)[i4];
        const float4 uv = reinterpret_cast<const float4 *>(up)[i4];
        gv.x = hy_silu(gv.x) * uv.x;
        gv.y = hy_silu(gv.y) * uv.y;
        gv.z = hy_silu(gv.z) * uv.z;
        gv.w = hy_silu(gv.w) * uv.w;
        reinterpret_cast<float4 *>(gate)[i4] = gv;
    } else {
        for (int i = base; i < n && i < base + 4; ++i) gate[i] = hy_silu(gate[i]) * up[i];
    }
}

// ---------------------------------------------------------------------------
// Wave-parallel MoE Router (1 wave = 32 lanes, 16 experts/lane, coalesced + low VGPR!)
// ---------------------------------------------------------------------------
static __global__ void hy41_moe_router(
    const float *__restrict__ logits,
    const float *__restrict__ bias,
    int32_t *__restrict__ top_idx,
    float *__restrict__ top_w,
    float routed_scale) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const float *lg = logits + size_t(t) * 512;
    float pr[16], sel[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = i * 32 + lane;
        pr[i] = hy_sig(lg[e]);
        sel[i] = pr[i] + bias[e];
    }
    int my_e = 512;
    float my_p = 0.0f;
    float sum = 0.0f;
    for (int k = 0; k < 16; ++k) {
        float best_s = -1e30f, best_p = 0.0f;
        int best_e = 512, best_i = -1;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (sel[i] > best_s) { best_s = sel[i]; best_p = pr[i]; best_e = i * 32 + lane; best_i = i; }
        }
        float ws = best_s, wp = best_p;
        int we = best_e;
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            float os = __shfl_xor(ws, off, 32);
            float op = __shfl_xor(wp, off, 32);
            int oe = __shfl_xor(we, off, 32);
            if (os > ws || (os == ws && oe < we)) { ws = os; wp = op; we = oe; }
        }
        if (we == best_e && best_i >= 0) sel[best_i] = -1e30f;
        if (lane == k) { my_e = we; my_p = wp; }
        sum += wp;
    }
    if (lane < 16) {
        const float inv = routed_scale / (sum + 1e-20f);
        top_idx[size_t(t) * 16 + lane] = my_e;
        top_w[size_t(t) * 16 + lane] = my_p * inv;
    }
}

// ---------------------------------------------------------------------------
// Fast LDS Pair-LUT MXFP4 MoE Kernels (2 KB __shared__ s_fp4[256] -> ds_load_b64!)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float dot_fp4_u32_f8(uint32_t w, float4 xa, float4 xb, const float2 *__restrict__ lut) {
    float2 p0 = lut[w & 0xFFu];
    float2 p1 = lut[(w >> 8) & 0xFFu];
    float2 p2 = lut[(w >> 16) & 0xFFu];
    float2 p3 = lut[(w >> 24) & 0xFFu];
    float s = p0.x * xa.x;
    s = fmaf(p0.y, xa.y, s);
    s = fmaf(p1.x, xa.z, s);
    s = fmaf(p1.y, xa.w, s);
    s = fmaf(p2.x, xb.x, s);
    s = fmaf(p2.y, xb.y, s);
    s = fmaf(p3.x, xb.z, s);
    s = fmaf(p3.y, xb.w, s);
    return s;
}

static __device__ __forceinline__ float dot_fp4_blk32(uint4 wb, const float4 *x4, const float2 *__restrict__ lut) {
    return dot_fp4_u32_f8(wb.x, x4[0], x4[1], lut)
         + dot_fp4_u32_f8(wb.y, x4[2], x4[3], lut)
         + dot_fp4_u32_f8(wb.z, x4[4], x4[5], lut)
         + dot_fp4_u32_f8(wb.w, x4[6], x4[7], lut);
}

struct Fp4Dequant32 {
    float2 p[16];
};

static __device__ __forceinline__ Fp4Dequant32 dequant_fp4_blk32(uint4 wb, const float2 *__restrict__ lut) {
    Fp4Dequant32 q;
    const uint32_t u[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q.p[i * 4 + 0] = lut[u[i] & 0xFFu];
        q.p[i * 4 + 1] = lut[(u[i] >> 8) & 0xFFu];
        q.p[i * 4 + 2] = lut[(u[i] >> 16) & 0xFFu];
        q.p[i * 4 + 3] = lut[(u[i] >> 24) & 0xFFu];
    }
    return q;
}

static __device__ __forceinline__ float dot_dequant_fp4_blk32(const Fp4Dequant32 &q, const float4 *x4) {
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 xa = x4[i * 2 + 0], xb = x4[i * 2 + 1];
        float s = q.p[i * 4 + 0].x * xa.x;
        s = fmaf(q.p[i * 4 + 0].y, xa.y, s);
        s = fmaf(q.p[i * 4 + 1].x, xa.z, s);
        s = fmaf(q.p[i * 4 + 1].y, xa.w, s);
        s = fmaf(q.p[i * 4 + 2].x, xb.x, s);
        s = fmaf(q.p[i * 4 + 2].y, xb.y, s);
        s = fmaf(q.p[i * 4 + 3].x, xb.z, s);
        s = fmaf(q.p[i * 4 + 3].y, xb.w, s);
        tot += s;
    }
    return tot;
}

// Grouped-expert prefill index builder (1 block of 256 threads):
// Groups all (t, slot) with top_idx in [e_begin, e_end) into contiguous per-local-expert buckets.
static __global__ void hy41_moe_group_local(
    const int32_t *__restrict__ top_idx, // [T, 16]
    int T, int e_begin, int e_end,
    int32_t *__restrict__ e_off,         // [n_local + 1]
    int32_t *__restrict__ e_tok,         // [T * 16] (packed: t*16 + slot)
    int32_t *__restrict__ e_active_ids,  // [n_local] (or [512] packed (base<<16)|le when flat_tiles=true)
    int32_t *__restrict__ e_num_active,  // [1]
    bool flat_tiles = false)
{
    const int tid = threadIdx.x;
    const int n_local = e_end - e_begin;
    __shared__ int32_t cnt[180];
    __shared__ int32_t off[180];
    if (tid < n_local) cnt[tid] = 0;
    __syncthreads();
    const int total = T * 16;
    for (int i = tid; i < total; i += 256) {
        int e = top_idx[i];
        if (e >= e_begin && e < e_end) atomicAdd(&cnt[e - e_begin], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, act = 0;
        for (int le = 0; le < n_local; ++le) {
            off[le] = acc;
            e_off[le] = acc;
            const int c = cnt[le];
            if (c > 0) {
                if (flat_tiles) {
                    for (int base = 0; base < c; base += 64) e_active_ids[act++] = (base << 16) | le;
                } else {
                    e_active_ids[act++] = le;
                }
            }
            acc += c;
        }
        e_off[n_local] = acc;
        *e_num_active = act;
    }
    __syncthreads();
    for (int i = tid; i < total; i += 256) {
        int e = top_idx[i];
        if (e >= e_begin && e < e_end) {
            int pos = atomicAdd(&off[e - e_begin], 1);
            e_tok[pos] = i; // t = i / 16, slot = i % 16
        }
    }
}

// 64x64 K_tile=64 Bank-Conflict-Free (18KB LDS) RDNA4 WMMA Grouped-Expert MXFP4 gate_up + clamped SwiGLU -> FP16 h_mid!
// Flat 64-tok work-tile grid-stride: splits hot experts across CUs, skips empty experts!
// Grid: (1536/64, 256), block: 128 threads.
template <bool ZIsF16 = false>
static __global__ void hy41_moe_mxfp4_gate_up_grouped(
    const float *__restrict__ z,
    const int32_t *__restrict__ e_off,
    const int32_t *__restrict__ e_tok,
    const int32_t *__restrict__ e_work_tiles,
    const int32_t *__restrict__ e_num_tiles,
    const uint8_t *__restrict__ gu_packed,
    const uint8_t *__restrict__ gu_scale,
    _Float16 *__restrict__ h_mid,
    float swiglu_limit) {
    const int num_tiles = *e_num_tiles;
    if (int(blockIdx.y) >= num_tiles) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5; // 0..3 -> 64 output rows (16/wave)
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int bd = blockIdx.x * 64;

    __shared__ _Float16 sW[64][72]; // 9 KB (+8 pad -> 0 LDS bank conflicts!)
    __shared__ _Float16 sZ[64][72]; // 9 KB
    __shared__ Half2 s_fp4[256];    // 1 KB (total 19 KB -> 3 blocks/CU!)
    s_fp4[tid] = kFp4Half2[tid];
    s_fp4[tid + 128] = kFp4Half2[tid + 128];
    __syncthreads();

    const int w_b = tid & 1;   // 0..1 (2 MXFP4 blocks = 64 K elems)
    const int w_r = tid >> 1;  // 0..63 (1 pass loads all 64 rows!)
    const int z_col = (tid & 7) * 8;
    const int z_r0 = tid >> 3; // 0..15 (1 pass loads 16 rows!)

    for (int ti = blockIdx.y; ti < num_tiles; ti += gridDim.y) {
        const int packed = e_work_tiles[ti];
        const int le = packed & 0xFFFF;
        const int base = packed >> 16;
        const int start = e_off[le], end = e_off[le + 1];
        const int n_tok = end - start;
        const int cnt = min(64, n_tok - base);
        const bool has_m1 = cnt > 16, has_m2 = cnt > 32, has_m3 = cnt > 48;
        const int z_passes = (cnt + 15) >> 4;
        int tok_r[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int zr = z_r0 + p * 16;
            tok_r[p] = (zr < cnt) ? (e_tok[start + base + zr] >> 4) : -1;
        }

        Float8 ag0{}, au0{}, ag1{}, au1{}, ag2{}, au2{}, ag3{}, au3{};
        const size_t row_g = size_t(le) * 3072 + bd + w_r;
        const size_t row_u = row_g + 1536;
        const uint8_t *gp_row = gu_packed + row_g * 768;
        const uint8_t *gs_row = gu_scale + row_g * 48;
        const uint8_t *up_row = gu_packed + row_u * 768;
        const uint8_t *us_row = gu_scale + row_u * 48;
        uint4 wb_g;
        __builtin_memcpy(&wb_g, gp_row + w_b * 16, 16);
        uint8_t sc_g = gs_row[w_b];
        for (int b0 = 0; b0 < 48; b0 += 2) {
            const int k0 = b0 * 32;
            for (int p = 0; p < z_passes; ++p) {
                const int zr = z_r0 + p * 16;
                Half8 zh{};
                if (tok_r[p] >= 0) {
                    if constexpr (ZIsF16) {
                        const _Float16 *zf16 = reinterpret_cast<const _Float16 *>(z);
                        __builtin_memcpy(&zh, zf16 + size_t(tok_r[p]) * 1536 + k0 + z_col, 16);
                    } else {
                        Float8 zf;
                        __builtin_memcpy(&zf, z + size_t(tok_r[p]) * 1536 + k0 + z_col, sizeof(Float8));
                        zh = __builtin_convertvector(zf, Half8);
                    }
                }
                __builtin_memcpy(&sZ[zr][z_col], &zh, 16);
            }
            {
                const _Float16 sc_h = _Float16(e8m0_to_f32(sc_g));
                const Half2 hsc = {sc_h, sc_h};
                Half2 *dst2 = reinterpret_cast<Half2 *>(&sW[w_r][w_b * 32]);
                uint32_t words[4] = {wb_g.x, wb_g.y, wb_g.z, wb_g.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w = words[j];
                    dst2[j * 4 + 0] = s_fp4[w & 0xFFu] * hsc;
                    dst2[j * 4 + 1] = s_fp4[(w >> 8) & 0xFFu] * hsc;
                    dst2[j * 4 + 2] = s_fp4[(w >> 16) & 0xFFu] * hsc;
                    dst2[j * 4 + 3] = s_fp4[(w >> 24) & 0xFFu] * hsc;
                }
            }
            __syncthreads();
            // Prefetch Up-proj packed weights into VGPRs overlapped with Gate WMMAs!
            uint4 wb_u;
            __builtin_memcpy(&wb_u, up_row + (b0 + w_b) * 16, 16);
            uint8_t sc_u = us_row[b0 + w_b];
            const int wr = wave * 16 + r;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kc = sub * 16 + half;
                Half8 wh, zh0;
                __builtin_memcpy(&wh, &sW[wr][kc], 16);
                __builtin_memcpy(&zh0, &sZ[r][kc], 16);
                ag0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, zh0, ag0);
                if (has_m1) { Half8 zh1; __builtin_memcpy(&zh1, &sZ[16 + r][kc], 16); ag1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, zh1, ag1); }
                if (has_m2) { Half8 zh2; __builtin_memcpy(&zh2, &sZ[32 + r][kc], 16); ag2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, zh2, ag2); }
                if (has_m3) { Half8 zh3; __builtin_memcpy(&zh3, &sZ[48 + r][kc], 16); ag3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, zh3, ag3); }
            }
            __syncthreads();

            {
                const _Float16 sc_h = _Float16(e8m0_to_f32(sc_u));
                const Half2 hsc = {sc_h, sc_h};
                Half2 *dst2 = reinterpret_cast<Half2 *>(&sW[w_r][w_b * 32]);
                uint32_t words[4] = {wb_u.x, wb_u.y, wb_u.z, wb_u.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w = words[j];
                    dst2[j * 4 + 0] = s_fp4[w & 0xFFu] * hsc;
                    dst2[j * 4 + 1] = s_fp4[(w >> 8) & 0xFFu] * hsc;
                    dst2[j * 4 + 2] = s_fp4[(w >> 16) & 0xFFu] * hsc;
                    dst2[j * 4 + 3] = s_fp4[(w >> 24) & 0xFFu] * hsc;
                }
            }
            __syncthreads();
            // Prefetch next Gate-proj packed weights overlapped with Up WMMAs!
            if (b0 + 2 < 48) {
                __builtin_memcpy(&wb_g, gp_row + (b0 + 2 + w_b) * 16, 16);
                sc_g = gs_row[b0 + 2 + w_b];
            }
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kc = sub * 16 + half;
                Half8 wh, zh0;
                __builtin_memcpy(&wh, &sW[wr][kc], 16);
                __builtin_memcpy(&zh0, &sZ[r][kc], 16);
                au0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, zh0, au0);
                if (has_m1) { Half8 zh1; __builtin_memcpy(&zh1, &sZ[16 + r][kc], 16); au1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, zh1, au1); }
                if (has_m2) { Half8 zh2; __builtin_memcpy(&zh2, &sZ[32 + r][kc], 16); au2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, zh2, au2); }
                if (has_m3) { Half8 zh3; __builtin_memcpy(&zh3, &sZ[48 + r][kc], 16); au3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wh, zh3, au3); }
            }
            __syncthreads();
        }
        const int d0 = bd + wave * 16;
        const Float8 ags[4] = {ag0, ag1, ag2, ag3};
        const Float8 aus[4] = {au0, au1, au2, au3};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int lr = m * 16 + r;
            if (lr < cnt) {
                const int ts = e_tok[start + base + lr];
                Half8 oh;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s = fminf(hy_silu(ags[m][i]), swiglu_limit);
                    const float uc = fmaxf(-swiglu_limit, fminf(aus[m][i], swiglu_limit));
                    oh[i] = _Float16(s * uc);
                }
                __builtin_memcpy(h_mid + size_t(ts) * 1536 + d0 + half, &oh, 16);
            }
        }
    }
}

// 64x64 K_tile=64 Bank-Conflict-Free (18KB LDS) RDNA4 WMMA Grouped-Expert MXFP4 down_proj!
// Flat 64-tok work-tile grid-stride: splits hot experts across CUs, skips empty experts!
// Grid: (1536/64, 256), block: 128 threads.
static __global__ void hy41_moe_mxfp4_down_grouped(
    const _Float16 *__restrict__ h_mid,
    const float *__restrict__ top_w,
    const int32_t *__restrict__ e_off,
    const int32_t *__restrict__ e_tok,
    const int32_t *__restrict__ e_work_tiles,
    const int32_t *__restrict__ e_num_tiles,
    const uint8_t *__restrict__ dn_packed,
    const uint8_t *__restrict__ dn_scale,
    float *__restrict__ slot_out) {
    const int num_tiles = *e_num_tiles;
    if (int(blockIdx.y) >= num_tiles) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5; // 0..3 -> 64 output rows
    const int lane = tid & 31;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int bd = blockIdx.x * 64;

    __shared__ _Float16 sD[64][72]; // 9 KB (+8 pad -> 0 LDS bank conflicts!)
    __shared__ _Float16 sH[64][72]; // 9 KB
    __shared__ Half2 s_fp4[256];    // 1 KB (total 19 KB -> 3 blocks/CU!)
    s_fp4[tid] = kFp4Half2[tid];
    s_fp4[tid + 128] = kFp4Half2[tid + 128];
    __syncthreads();

    const int w_b = tid & 1;
    const int w_r = tid >> 1;
    const int h_col = (tid & 7) * 8;
    const int h_r0 = tid >> 3;

    for (int ti = blockIdx.y; ti < num_tiles; ti += gridDim.y) {
        const int packed = e_work_tiles[ti];
        const int le = packed & 0xFFFF;
        const int base = packed >> 16;
        const int start = e_off[le], end = e_off[le + 1];
        const int n_tok = end - start;
        const int cnt = min(64, n_tok - base);
        const bool has_m1 = cnt > 16, has_m2 = cnt > 32, has_m3 = cnt > 48;
        const int h_passes = (cnt + 15) >> 4;
        int idx_r[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int hr = h_r0 + p * 16;
            idx_r[p] = (hr < cnt) ? e_tok[start + base + hr] : -1;
        }

        Float8 acc0{}, acc1{}, acc2{}, acc3{};
        const size_t row = size_t(le) * 1536 + bd + w_r;
        const uint8_t *dp_row = dn_packed + row * 768;
        const uint8_t *ds_row = dn_scale + row * 48;
        uint4 wb_cur;
        __builtin_memcpy(&wb_cur, dp_row + w_b * 16, 16);
        uint8_t sc_cur = ds_row[w_b];
        for (int b0 = 0; b0 < 48; b0 += 2) {
            const int k0 = b0 * 32;
            for (int p = 0; p < h_passes; ++p) {
                const int hr = h_r0 + p * 16;
                Half8 hh{};
                if (idx_r[p] >= 0) {
                    __builtin_memcpy(&hh, h_mid + size_t(idx_r[p]) * 1536 + k0 + h_col, 16);
                }
                __builtin_memcpy(&sH[hr][h_col], &hh, 16);
            }
            {
                const _Float16 sd_h = _Float16(e8m0_to_f32(sc_cur));
                const Half2 hsd = {sd_h, sd_h};
                Half2 *dst2 = reinterpret_cast<Half2 *>(&sD[w_r][w_b * 32]);
                uint32_t words[4] = {wb_cur.x, wb_cur.y, wb_cur.z, wb_cur.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w = words[j];
                    dst2[j * 4 + 0] = s_fp4[w & 0xFFu] * hsd;
                    dst2[j * 4 + 1] = s_fp4[(w >> 8) & 0xFFu] * hsd;
                    dst2[j * 4 + 2] = s_fp4[(w >> 16) & 0xFFu] * hsd;
                    dst2[j * 4 + 3] = s_fp4[(w >> 24) & 0xFFu] * hsd;
                }
            }
            __syncthreads();
            // Prefetch next down_proj packed weights overlapped with current WMMAs!
            if (b0 + 2 < 48) {
                __builtin_memcpy(&wb_cur, dp_row + (b0 + 2 + w_b) * 16, 16);
                sc_cur = ds_row[b0 + 2 + w_b];
            }

            const int wr = wave * 16 + r;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int kc = sub * 16 + half;
                Half8 dh, hh0;
                __builtin_memcpy(&dh, &sD[wr][kc], 16);
                __builtin_memcpy(&hh0, &sH[r][kc], 16);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(dh, hh0, acc0);
                if (has_m1) { Half8 hh1; __builtin_memcpy(&hh1, &sH[16 + r][kc], 16); acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(dh, hh1, acc1); }
                if (has_m2) { Half8 hh2; __builtin_memcpy(&hh2, &sH[32 + r][kc], 16); acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(dh, hh2, acc2); }
                if (has_m3) { Half8 hh3; __builtin_memcpy(&hh3, &sH[48 + r][kc], 16); acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(dh, hh3, acc3); }
            }
            __syncthreads();
        }
        const int d0 = bd + wave * 16;
        const Float8 accs[4] = {acc0, acc1, acc2, acc3};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int lr = m * 16 + r;
            if (lr < cnt) {
                const int ts = e_tok[start + base + lr];
                const float w = top_w[ts];
                Float8 ov = accs[m] * w;
                __builtin_memcpy(slot_out + size_t(ts) * 1536 + d0 + half, &ov, sizeof(Float8));
            }
        }
    }
}

// Deterministic fixed-order (slot 0..15) reduction of per-(t, slot) MoE down_proj outputs.
// Shared by prefill (down_grouped) and speculative verify (down_ver).
// Grid: (1536/256, T), block: 256 threads.
template <typename OutT = float>
static __global__ void hy41_moe_reduce_slots(
    const float *__restrict__ slot_out,
    const int32_t *__restrict__ top_idx,
    int e_begin, int e_end,
    OutT *__restrict__ zout) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int32_t *ti = top_idx + size_t(t) * 16;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int e = ti[s];
        if (e >= e_begin && e < e_end) sum += slot_out[size_t(t * 16 + s) * 1536 + d];
    }
    zout[size_t(t) * 1536 + d] = OutT(sum);
}

// Fused deterministic MoE slot reduction + Q8_0 pack for prefill (eliminates zout_part HBM round-trip + 41 launches).
// Grid: (1536/256, T), block: 256 threads (8 waves x 32 lanes = 8 exact Q8 blocks).
static __global__ void hy41_moe_reduce_slots_q8(
    const float *__restrict__ slot_out,
    const int32_t *__restrict__ top_idx,
    int e_begin, int e_end,
    int8_t *__restrict__ dst_q,
    _Float16 *__restrict__ dst_sc) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int blk = t * 48 + blockIdx.x * 8 + (threadIdx.x >> 5);
    const int32_t *ti = top_idx + size_t(t) * 16;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int e = ti[s];
        if (e >= e_begin && e < e_end) sum += slot_out[size_t(t * 16 + s) * 1536 + d];
    }
    float am = fabsf(sum);
    for (int off = 16; off; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = am > 0.0f ? (am / 127.0f) : 1.0f;
    dst_q[size_t(blk) * 32 + lane] = static_cast<int8_t>(__float2int_rn(sum / sc));
    if (lane == 0) dst_sc[blk] = _Float16(sc);
}

// Grouped-expert MXFP4 gate_up for T=2..8 speculative verify: 16-lane half-waves (3x16=48 blocks, 0 idle lanes!)
// Grid: (1536/8, min(n_local, T*16)), block: 128 threads (8 half-waves = 8 output rows d).
static __global__ void hy41_moe_mxfp4_gate_up_ver(
    const float *__restrict__ z,
    const int32_t *__restrict__ e_off,
    const int32_t *__restrict__ e_tok,
    const int32_t *__restrict__ e_active_ids,
    const int32_t *__restrict__ e_num_active,
    const uint8_t *__restrict__ gu_packed,
    const uint8_t *__restrict__ gu_scale,
    float *__restrict__ h_mid,
    float swiglu_limit) {
    const int num_act = *e_num_active;
    if (int(blockIdx.y) >= num_act) return;
    __shared__ float2 s_fp4[256];
    s_fp4[threadIdx.x] = kFp4Pair[threadIdx.x];
    s_fp4[threadIdx.x + 128] = kFp4Pair[threadIdx.x + 128];
    __syncthreads();
    const int half_wave = threadIdx.x >> 4; // 0..7
    const int hl = threadIdx.x & 15;        // 0..15 (3 blocks each -> 48 exact!)
    const int d = blockIdx.x * 8 + half_wave;

    for (int ai = blockIdx.y; ai < num_act; ai += gridDim.y) {
        const int le = e_active_ids[ai];
        const int start = e_off[le];
        const int cnt = min(8, e_off[le + 1] - start);
        if (cnt <= 0) continue;

        const size_t g_row = size_t(le) * 3072 + d;
        const size_t u_row = g_row + 1536;
        const uint4 *gp = reinterpret_cast<const uint4 *>(gu_packed + g_row * 768);
        const uint8_t *gs = gu_scale + g_row * 48;
        const uint4 *up = reinterpret_cast<const uint4 *>(gu_packed + u_row * 768);
        const uint8_t *us = gu_scale + u_row * 48;

        if (cnt == 1) {
            const int ts0 = e_tok[start];
            const float4 *z0 = reinterpret_cast<const float4 *>(z + size_t(ts0 >> 4) * 1536);
            float ag0 = 0.0f, au0 = 0.0f;
#pragma nounroll
            for (int b = hl; b < 48; b += 16) {
                const float4 *zb = z0 + (b << 3);
                ag0 = fmaf(e8m0_to_f32(gs[b]), dot_fp4_blk32(gp[b], zb, s_fp4), ag0);
                au0 = fmaf(e8m0_to_f32(us[b]), dot_fp4_blk32(up[b], zb, s_fp4), au0);
            }
            for (int off = 8; off; off >>= 1) {
                ag0 += __shfl_xor(ag0, off, 16);
                au0 += __shfl_xor(au0, off, 16);
            }
            if (hl == 0) {
                const float s = fminf(hy_silu(ag0), swiglu_limit);
                const float uc = fmaxf(-swiglu_limit, fminf(au0, swiglu_limit));
                h_mid[size_t(ts0) * 1536 + d] = s * uc;
            }
            continue;
        }
        if (cnt == 2) {
            const int ts0 = e_tok[start], ts1 = e_tok[start + 1];
            const float4 *z0 = reinterpret_cast<const float4 *>(z + size_t(ts0 >> 4) * 1536);
            const float4 *z1 = reinterpret_cast<const float4 *>(z + size_t(ts1 >> 4) * 1536);
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
#pragma nounroll
            for (int b = hl; b < 48; b += 16) {
                // Keep only ONE Fp4Dequant32 (32 VGPRs) live at a time for higher CU occupancy!
                {
                    const Fp4Dequant32 gq = dequant_fp4_blk32(gp[b], s_fp4);
                    const float gsc = e8m0_to_f32(gs[b]);
                    ag0 = fmaf(gsc, dot_dequant_fp4_blk32(gq, z0 + (b << 3)), ag0);
                    ag1 = fmaf(gsc, dot_dequant_fp4_blk32(gq, z1 + (b << 3)), ag1);
                }
                {
                    const Fp4Dequant32 uq = dequant_fp4_blk32(up[b], s_fp4);
                    const float usc = e8m0_to_f32(us[b]);
                    au0 = fmaf(usc, dot_dequant_fp4_blk32(uq, z0 + (b << 3)), au0);
                    au1 = fmaf(usc, dot_dequant_fp4_blk32(uq, z1 + (b << 3)), au1);
                }
            }
            for (int off = 8; off; off >>= 1) {
                ag0 += __shfl_xor(ag0, off, 16); au0 += __shfl_xor(au0, off, 16);
                ag1 += __shfl_xor(ag1, off, 16); au1 += __shfl_xor(au1, off, 16);
            }
            if (hl == 0) {
                h_mid[size_t(ts0) * 1536 + d] = fminf(hy_silu(ag0), swiglu_limit) * fmaxf(-swiglu_limit, fminf(au0, swiglu_limit));
                h_mid[size_t(ts1) * 1536 + d] = fminf(hy_silu(ag1), swiglu_limit) * fmaxf(-swiglu_limit, fminf(au1, swiglu_limit));
            }
            continue;
        }

        int ts[8], tok[8];
        float ag[8], au[8];
        for (int c = 0; c < cnt; ++c) {
            ts[c] = e_tok[start + c];
            tok[c] = ts[c] >> 4;
            ag[c] = 0.0f;
            au[c] = 0.0f;
        }

#pragma nounroll
        for (int b = hl; b < 48; b += 16) {
            {
                const Fp4Dequant32 gq = dequant_fp4_blk32(gp[b], s_fp4);
                const float gsc = e8m0_to_f32(gs[b]);
                for (int c = 0; c < cnt; ++c) {
                    const float4 *zb = reinterpret_cast<const float4 *>(z + size_t(tok[c]) * 1536) + (b << 3);
                    ag[c] = fmaf(gsc, dot_dequant_fp4_blk32(gq, zb), ag[c]);
                }
            }
            {
                const Fp4Dequant32 uq = dequant_fp4_blk32(up[b], s_fp4);
                const float usc = e8m0_to_f32(us[b]);
                for (int c = 0; c < cnt; ++c) {
                    const float4 *zb = reinterpret_cast<const float4 *>(z + size_t(tok[c]) * 1536) + (b << 3);
                    au[c] = fmaf(usc, dot_dequant_fp4_blk32(uq, zb), au[c]);
                }
            }
        }
        for (int c = 0; c < cnt; ++c) {
            float g_val = ag[c], u_val = au[c];
            for (int off = 8; off; off >>= 1) {
                g_val += __shfl_xor(g_val, off, 16);
                u_val += __shfl_xor(u_val, off, 16);
            }
            if (hl == 0) {
                const float s = fminf(hy_silu(g_val), swiglu_limit);
                const float uc = fmaxf(-swiglu_limit, fminf(u_val, swiglu_limit));
                h_mid[size_t(ts[c]) * 1536 + d] = s * uc;
            }
        }
    }
}

// Grouped-expert MXFP4 down_proj for T=2..8 speculative verify: 16-lane half-waves (3x16=48 blocks, 0 idle lanes!)
// Grid: (1536/8, min(max_act, 32)), block: 128 threads (8 half-waves = 8 output rows d).
static __global__ void hy41_moe_mxfp4_down_ver(
    const float *__restrict__ h_mid,
    const float *__restrict__ top_w,
    const int32_t *__restrict__ e_off,
    const int32_t *__restrict__ e_tok,
    const int32_t *__restrict__ e_active_ids,
    const int32_t *__restrict__ e_num_active,
    const uint8_t *__restrict__ dn_packed,
    const uint8_t *__restrict__ dn_scale,
    float *__restrict__ slot_out) {
    const int num_act = *e_num_active;
    if (int(blockIdx.y) >= num_act) return;
    __shared__ float2 s_fp4[256];
    s_fp4[threadIdx.x] = kFp4Pair[threadIdx.x];
    s_fp4[threadIdx.x + 128] = kFp4Pair[threadIdx.x + 128];
    __syncthreads();
    const int half_wave = threadIdx.x >> 4; // 0..7
    const int hl = threadIdx.x & 15;        // 0..15
    const int d = blockIdx.x * 8 + half_wave;

    for (int ai = blockIdx.y; ai < num_act; ai += gridDim.y) {
        const int le = e_active_ids[ai];
        const int start = e_off[le];
        const int cnt = min(8, e_off[le + 1] - start);
        if (cnt <= 0) continue;

        const size_t row = size_t(le) * 1536 + d;
        const uint4 *dp = reinterpret_cast<const uint4 *>(dn_packed + row * 768);
        const uint8_t *ds = dn_scale + row * 48;

        if (cnt == 1) {
            const int ts0 = e_tok[start];
            const float4 *h0 = reinterpret_cast<const float4 *>(h_mid + size_t(ts0) * 1536);
            float a0 = 0.0f;
#pragma nounroll
            for (int b = hl; b < 48; b += 16)
                a0 = fmaf(e8m0_to_f32(ds[b]), dot_fp4_blk32(dp[b], h0 + (b << 3), s_fp4), a0);
            for (int off = 8; off; off >>= 1) a0 += __shfl_xor(a0, off, 16);
            if (hl == 0) slot_out[size_t(ts0) * 1536 + d] = a0 * top_w[ts0];
            continue;
        }
        if (cnt == 2) {
            const int ts0 = e_tok[start], ts1 = e_tok[start + 1];
            const float4 *h0 = reinterpret_cast<const float4 *>(h_mid + size_t(ts0) * 1536);
            const float4 *h1 = reinterpret_cast<const float4 *>(h_mid + size_t(ts1) * 1536);
            float a0 = 0.0f, a1 = 0.0f;
#pragma nounroll
            for (int b = hl; b < 48; b += 16) {
                const Fp4Dequant32 dq = dequant_fp4_blk32(dp[b], s_fp4);
                const float dsc = e8m0_to_f32(ds[b]);
                a0 = fmaf(dsc, dot_dequant_fp4_blk32(dq, h0 + (b << 3)), a0);
                a1 = fmaf(dsc, dot_dequant_fp4_blk32(dq, h1 + (b << 3)), a1);
            }
            for (int off = 8; off; off >>= 1) {
                a0 += __shfl_xor(a0, off, 16);
                a1 += __shfl_xor(a1, off, 16);
            }
            if (hl == 0) {
                slot_out[size_t(ts0) * 1536 + d] = a0 * top_w[ts0];
                slot_out[size_t(ts1) * 1536 + d] = a1 * top_w[ts1];
            }
            continue;
        }

        int ts[8];
        float acc[8];
        for (int c = 0; c < cnt; ++c) {
            ts[c] = e_tok[start + c];
            acc[c] = 0.0f;
        }

#pragma nounroll
        for (int b = hl; b < 48; b += 16) {
            const Fp4Dequant32 dq = dequant_fp4_blk32(dp[b], s_fp4);
            const float dsc = e8m0_to_f32(ds[b]);
            for (int c = 0; c < cnt; ++c) {
                const float4 *hb = reinterpret_cast<const float4 *>(h_mid + size_t(ts[c]) * 1536) + (b << 3);
                acc[c] = fmaf(dsc, dot_dequant_fp4_blk32(dq, hb), acc[c]);
            }
        }
        for (int c = 0; c < cnt; ++c) {
            float v = acc[c];
            for (int off = 8; off; off >>= 1) v += __shfl_xor(v, off, 16);
            if (hl == 0) slot_out[size_t(ts[c]) * 1536 + d] = v * top_w[ts[c]];
        }
    }
}

static __global__ void hy41_moe_mxfp4_gate_up_v4(
    const float *__restrict__ z,
    const int32_t *__restrict__ top_idx,
    const uint8_t *__restrict__ gu_packed,
    const uint8_t *__restrict__ gu_scale,
    float *__restrict__ h_mid,
    int e_begin, int e_end, float swiglu_limit) {
    const int slot = blockIdx.y;
    const int t = blockIdx.z;
    const int e = top_idx[size_t(t) * 16 + slot];
    if (e < e_begin || e >= e_end) return;
    __shared__ float2 s_fp4[256];
    s_fp4[threadIdx.x] = kFp4Pair[threadIdx.x];
    s_fp4[threadIdx.x + 128] = kFp4Pair[threadIdx.x + 128];
    __syncthreads();
    const int le = e - e_begin;
    const int half_wave = threadIdx.x >> 4; // 0..7 -> 8 rows/block
    const int hl = threadIdx.x & 15;        // 0..15 -> 3x16=48 exact, 0 idle lanes!
    const int d = blockIdx.x * 8 + half_wave;

    const float4 *z4 = reinterpret_cast<const float4 *>(z + size_t(t) * 1536);
    const size_t g_row = size_t(le) * 3072 + d;
    const size_t u_row = g_row + 1536;
    const uint4 *gp = reinterpret_cast<const uint4 *>(gu_packed + g_row * 768);
    const uint8_t *gs = gu_scale + g_row * 48;
    const uint4 *up = reinterpret_cast<const uint4 *>(gu_packed + u_row * 768);
    const uint8_t *us = gu_scale + u_row * 48;

    float ag = 0.0f, au = 0.0f;
#pragma nounroll
    for (int b = hl; b < 48; b += 16) {
        const float4 *zb = z4 + (b << 3);
        ag = fmaf(e8m0_to_f32(gs[b]), dot_fp4_blk32(gp[b], zb, s_fp4), ag);
        au = fmaf(e8m0_to_f32(us[b]), dot_fp4_blk32(up[b], zb, s_fp4), au);
    }
    for (int off = 8; off; off >>= 1) {
        ag += __shfl_xor(ag, off, 16);
        au += __shfl_xor(au, off, 16);
    }
    if (hl == 0) {
        const float s = fminf(hy_silu(ag), swiglu_limit);
        const float uc = fmaxf(-swiglu_limit, fminf(au, swiglu_limit));
        h_mid[(size_t(t) * 16 + slot) * 1536 + d] = s * uc;
    }
}

template <typename OutT = float>
static __global__ void hy41_moe_mxfp4_down_accum_v4(
    const float *__restrict__ h_mid,
    const int32_t *__restrict__ top_idx,
    const float *__restrict__ top_w,
    const uint8_t *__restrict__ dn_packed,
    const uint8_t *__restrict__ dn_scale,
    OutT *__restrict__ zout,
    int e_begin, int e_end) {
    __shared__ float2 s_fp4[256];
    s_fp4[threadIdx.x] = kFp4Pair[threadIdx.x];
    s_fp4[threadIdx.x + 128] = kFp4Pair[threadIdx.x + 128];
    __syncthreads();
    const int half_wave = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int d = blockIdx.x * 8 + half_wave;
    const int t = blockIdx.y;
    float total = 0.0f;
    for (int slot = 0; slot < 16; ++slot) {
        const int e = top_idx[size_t(t) * 16 + slot];
        if (e < e_begin || e >= e_end) continue;
        const int le = e - e_begin;
        const float w = top_w[size_t(t) * 16 + slot];
        const float4 *h4 = reinterpret_cast<const float4 *>(h_mid + (size_t(t) * 16 + slot) * 1536);
        const size_t row = size_t(le) * 1536 + d;
        const uint4 *dp = reinterpret_cast<const uint4 *>(dn_packed + row * 768);
        const uint8_t *ds = dn_scale + row * 48;
        float acc = 0.0f;
#pragma unroll
        for (int b = hl; b < 48; b += 16) {
            acc = fmaf(e8m0_to_f32(ds[b]), dot_fp4_blk32(dp[b], h4 + (b << 3), s_fp4), acc);
        }
        total = fmaf(w, acc, total);
    }
    for (int off = 8; off; off >>= 1) total += __shfl_xor(total, off, 16);
    if (hl == 0) zout[size_t(t) * 1536 + d] = OutT(total);
}

// ---------------------------------------------------------------------------
// Vectorized Half8 (16-byte!) Direct P2P BAR All-Reduce (6x faster over PCIe!)
// ---------------------------------------------------------------------------
static __global__ void hy41_p2p_sum3_unpack2_f16(
    const _Float16 *__restrict__ a,
    const _Float16 *__restrict__ b,
    const _Float16 *__restrict__ c,
    float *__restrict__ d0, int n0,
    float *__restrict__ d1, int n1,
    volatile uint32_t *p2p_flags = nullptr, int p2p_rank = 0,
    const uint32_t *p2p_bar = nullptr, uint32_t p2p_k = 0) {
    hy41_p2p_sync_blk(p2p_flags, p2p_rank, p2p_bar, p2p_k);
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int n0_8 = n0 >> 3, n1_8 = n1 >> 3;
    if (i < n0_8 + n1_8) {
        Half8 ha, hb, hc;
        __builtin_memcpy(&ha, a + i * 8, sizeof(Half8));
        __builtin_memcpy(&hb, b + i * 8, sizeof(Half8));
        __builtin_memcpy(&hc, c + i * 8, sizeof(Half8));
        Float8 s = __builtin_convertvector(ha, Float8)
                 + __builtin_convertvector(hb, Float8)
                 + __builtin_convertvector(hc, Float8);
        if (i < n0_8) __builtin_memcpy(d0 + i * 8, &s, sizeof(Float8));
        else __builtin_memcpy(d1 + (i - n0_8) * 8, &s, sizeof(Float8));
    }
}

// ---------------------------------------------------------------------------
// Q8_0 (1.0625 B/elem, 16-byte burst BAR reads) P2P All-Reduce for Prefill!
// ---------------------------------------------------------------------------
static __global__ void hy41_f32_to_q8(
    const float *__restrict__ src, int8_t *__restrict__ dst_q, _Float16 *__restrict__ dst_sc, int n) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= (n >> 5)) return;
    const float v = src[size_t(blk) * 32 + lane];
    float am = fabsf(v);
    for (int off = 16; off; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = am > 0.0f ? (am / 127.0f) : 1.0f;
    dst_q[size_t(blk) * 32 + lane] = static_cast<int8_t>(__float2int_rn(v / sc));
    if (lane == 0) dst_sc[blk] = _Float16(sc);
}

static __global__ void hy41_p2p_sum3_q8(
    const int8_t *__restrict__ qa, const _Float16 *__restrict__ sa,
    const int8_t *__restrict__ qb, const _Float16 *__restrict__ sb,
    const int8_t *__restrict__ qc, const _Float16 *__restrict__ sc,
    float *__restrict__ dst, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x; // 16 elements per thread = 1 uint4 BAR read/peer!
    const int lane = threadIdx.x & 31;
    const int n16 = n >> 4;
    const int blk0 = (i - lane) >> 1;
    // Coalesce 16 consecutive _Float16 scales (32B) across lanes 0..15 once per wave instead of 32 duplicate 2B reads.
    const int sb_idx = blk0 + lane;
    const bool s_ok = (lane < 16) && (sb_idx < (n >> 5));
    const float la = s_ok ? float(sa[sb_idx]) : 0.0f;
    const float lb = s_ok ? float(sb[sb_idx]) : 0.0f;
    const float lc = s_ok ? float(sc[sb_idx]) : 0.0f;
    const float fa = __shfl(la, lane >> 1, 32);
    const float fb = __shfl(lb, lane >> 1, 32);
    const float fc = __shfl(lc, lane >> 1, 32);
    if (i >= n16) return;
    int8_t a[16], b[16], c[16];
    __builtin_memcpy(a, qa + size_t(i) * 16, 16);
    __builtin_memcpy(b, qb + size_t(i) * 16, 16);
    __builtin_memcpy(c, qc + size_t(i) * 16, 16);
    float4 out[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int k = g * 4;
        out[g] = {
            a[k + 0] * fa + b[k + 0] * fb + c[k + 0] * fc,
            a[k + 1] * fa + b[k + 1] * fb + c[k + 1] * fc,
            a[k + 2] * fa + b[k + 2] * fb + c[k + 2] * fc,
            a[k + 3] * fa + b[k + 3] * fb + c[k + 3] * fc,
        };
    }
    __builtin_memcpy(dst + size_t(i) * 16, out, 64);
}

// Fused prefill Q8 P2P all-reduce + RMSNorm + HC-post for hidden=3072:
// Coalesced 128B/wave PCIe BAR reads (uint32_t + __shfl scales -> 4x fewer TLPs, 12x fewer scale loads),
// staged via 12 KB LDS to preserve 100% bit-exact 256-thread cs reduction order!
static __global__ void hy41_p2p_sum3_q8_rms_hc_post(
    const int8_t *__restrict__ qa, const _Float16 *__restrict__ sa,
    const int8_t *__restrict__ qb, const _Float16 *__restrict__ sb,
    const int8_t *__restrict__ qc, const _Float16 *__restrict__ sc,
    float *__restrict__ x,
    const uint16_t *__restrict__ nw,
    const float *__restrict__ post,
    float rms_eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float *p = post + size_t(t) * 4;
    const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    float *xt = x + size_t(t) * 12288;
    __shared__ float s_buf[3072];
    __shared__ float smem[8];
    const size_t t_blk0 = size_t(t) * 96;
    const int sub_blk = lane >> 3;     // 0..3 (4 Q8 blocks per wave per pass)
    const int lane_off4 = (lane & 7) * 4;
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int b4 = (g * 8 + wave) * 4; // 0,4,8,...,92
        float sa_l = 0.0f, sb_l = 0.0f, sc_l = 0.0f;
        if (lane < 4) {
            sa_l = float(sa[t_blk0 + b4 + lane]);
            sb_l = float(sb[t_blk0 + b4 + lane]);
            sc_l = float(sc[t_blk0 + b4 + lane]);
        }
        const float fa = __shfl(sa_l, sub_blk, 32);
        const float fb = __shfl(sb_l, sub_blk, 32);
        const float fc = __shfl(sc_l, sub_blk, 32);
        const size_t off = (t_blk0 + b4 + sub_blk) * 32 + lane_off4;
        int8_t a4[4], b4v[4], c4[4];
        __builtin_memcpy(a4,  qa + off, 4);
        __builtin_memcpy(b4v, qb + off, 4);
        __builtin_memcpy(c4,  qc + off, 4);
        const float4 v4 = {
            a4[0] * fa + b4v[0] * fb + c4[0] * fc,
            a4[1] * fa + b4v[1] * fb + c4[1] * fc,
            a4[2] * fa + b4v[2] * fb + c4[2] * fc,
            a4[3] * fa + b4v[3] * fb + c4[3] * fc,
        };
        __builtin_memcpy(s_buf + (b4 + sub_blk) * 32 + lane_off4, &v4, 16);
    }
    __syncthreads();
    float reg[12], cs = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const float v = s_buf[k * 256 + tid];
        reg[k] = v;
        cs += v * v;
    }
    for (int off = 16; off; off >>= 1) cs += __shfl_xor(cs, off, 32);
    if (lane == 0) smem[wave] = cs;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        if (tid == 0) smem[0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_c = smem[0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        const float s = reg[k] * inv_c * bf16_to_f32(nw[d]);
        xt[d]        += s * p0;
        xt[3072 + d] += s * p1;
        xt[6144 + d] += s * p2;
        xt[9216 + d] += s * p3;
    }
}

// Fused Q8 P2P all-reduce + RMSNorm + HC-post + next HC-pre_fused (eliminates 50.33 MB/layer x re-read + 42 launches!).
// Grid: (T), block: 256 threads, 12.3 KB LDS.
static __global__ void hy41_p2p_sum3_q8_rms_hc_post_pre_fused(
    const int8_t *__restrict__ qa, const _Float16 *__restrict__ sa,
    const int8_t *__restrict__ qb, const _Float16 *__restrict__ sb,
    const int8_t *__restrict__ qc, const _Float16 *__restrict__ sc,
    float *__restrict__ x,
    const uint16_t *__restrict__ nw_post,
    float *__restrict__ post,
    const uint16_t *__restrict__ hc_fn,
    const float *__restrict__ hc_sc,
    const float *__restrict__ hc_b,
    const uint16_t *__restrict__ nw_next,
    float *__restrict__ cur_norm,
    float rms_eps, float hc_eps, float hc_mag) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    __shared__ float s_buf[3072];
    __shared__ float s_red[9][8];
    __shared__ float s_pre[4];
    const size_t t_blk0 = size_t(t) * 96;
    const int sub_blk = lane >> 3;
    const int lane_off4 = (lane & 7) * 4;
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int b4 = (g * 8 + wave) * 4;
        float sa_l = 0.0f, sb_l = 0.0f, sc_l = 0.0f;
        if (lane < 4) {
            sa_l = float(sa[t_blk0 + b4 + lane]);
            sb_l = float(sb[t_blk0 + b4 + lane]);
            sc_l = float(sc[t_blk0 + b4 + lane]);
        }
        const float fa = __shfl(sa_l, sub_blk, 32);
        const float fb = __shfl(sb_l, sub_blk, 32);
        const float fc = __shfl(sc_l, sub_blk, 32);
        const size_t off = (t_blk0 + b4 + sub_blk) * 32 + lane_off4;
        int8_t a4[4], b4v[4], c4[4];
        __builtin_memcpy(a4,  qa + off, 4);
        __builtin_memcpy(b4v, qb + off, 4);
        __builtin_memcpy(c4,  qc + off, 4);
        const float4 v4 = {
            a4[0] * fa + b4v[0] * fb + c4[0] * fc,
            a4[1] * fa + b4v[1] * fb + c4[1] * fc,
            a4[2] * fa + b4v[2] * fb + c4[2] * fc,
            a4[3] * fa + b4v[3] * fb + c4[3] * fc,
        };
        __builtin_memcpy(s_buf + (b4 + sub_blk) * 32 + lane_off4, &v4, 16);
    }
    __syncthreads();
    float reg[12], cs = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const float v = s_buf[k * 256 + tid];
        reg[k] = v;
        cs += v * v;
    }
    for (int off = 16; off; off >>= 1) cs += __shfl_xor(cs, off, 32);
    if (lane == 0) s_red[0][wave] = cs;
    __syncthreads();
    if (tid < 8) {
        float v = s_red[0][tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        if (tid == 0) s_red[0][0] = rsqrtf(v / 3072.0f + rms_eps);
    }
    __syncthreads();
    const float inv_c = s_red[0][0];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int d = k * 256 + tid;
        s_buf[d] = reg[k] * inv_c * bf16_to_f32(nw_post[d]);
    }
    __syncthreads();
    hy41_hc_post_to_pre_fused_tail(
        x, s_buf, post, hc_fn, hc_sc, hc_b, nw_next, cur_norm,
        rms_eps, hc_eps, hc_mag, s_red, s_pre);
}

// Generic MXFP4 GEMV (M=1) for DFly 2.1 logit_correction.{gate,up,down,out}_proj!
// Grid: (ceil(N/4), 1), block: 128 threads (4 waves = 4 output rows).
static __global__ void hy41_gemv_mxfp4(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W_packed,
    const uint8_t *__restrict__ W_scale,
    float *__restrict__ Y,
    int N, int K, bool add_out) {
    __shared__ float2 s_fp4[256];
    s_fp4[threadIdx.x] = kFp4Pair[threadIdx.x];
    s_fp4[threadIdx.x + 128] = kFp4Pair[threadIdx.x + 128];
    __syncthreads();
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wave;
    if (n >= N) return;
    const int nblk = K >> 5;
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    const uint4 *wp = reinterpret_cast<const uint4 *>(W_packed + size_t(n) * (K >> 1));
    const uint8_t *ws = W_scale + size_t(n) * nblk;
    float acc = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        acc = fmaf(e8m0_to_f32(ws[b]), dot_fp4_blk32(wp[b], x4 + (b << 3), s_fp4), acc);
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) {
        if (add_out) Y[n] += acc;
        else Y[n] = acc;
    }
}

// Fused MXFP4 gate + up + SwiGLU GEMV for DFly LC (M=1): 1x X read, 2 KB LDS LUT, -2 launches/slot!
static __global__ void hy41_gemv_mxfp4_swiglu(
    const float *__restrict__ X,
    const uint8_t *__restrict__ Wg_p, const uint8_t *__restrict__ Wg_s,
    const uint8_t *__restrict__ Wu_p, const uint8_t *__restrict__ Wu_s,
    float *__restrict__ Y, int N, int K) {
    __shared__ float2 s_fp4[256];
    s_fp4[threadIdx.x] = kFp4Pair[threadIdx.x];
    s_fp4[threadIdx.x + 128] = kFp4Pair[threadIdx.x + 128];
    __syncthreads();
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wave;
    if (n >= N) return;
    const int nblk = K >> 5;
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    const uint4 *gp = reinterpret_cast<const uint4 *>(Wg_p + size_t(n) * (K >> 1));
    const uint8_t *gs = Wg_s + size_t(n) * nblk;
    const uint4 *up = reinterpret_cast<const uint4 *>(Wu_p + size_t(n) * (K >> 1));
    const uint8_t *us = Wu_s + size_t(n) * nblk;
    float ag = 0.0f, au = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const float4 *xb = x4 + (b << 3);
        ag = fmaf(e8m0_to_f32(gs[b]), dot_fp4_blk32(gp[b], xb, s_fp4), ag);
        au = fmaf(e8m0_to_f32(us[b]), dot_fp4_blk32(up[b], xb, s_fp4), au);
    }
    for (int off = 16; off; off >>= 1) {
        ag += __shfl_xor(ag, off, 32);
        au += __shfl_xor(au, off, 32);
    }
    if (lane == 0) Y[n] = hy_silu(ag) * au;
}

// Fast 4-lane-per-row MXFP4 GEMV for K=128 + fused 32-row block argmax (eliminates 805 KB dfly_slot_logits writes!).
// Grid: (ceil(N/32), 1), block: 128 threads (32 rows/block!).
static __global__ void hy41_gemv_mxfp4_k128_add_argmax(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W_packed,
    const uint8_t *__restrict__ W_scale,
    const float *__restrict__ base_logits,
    int N, int vbeg,
    float *__restrict__ blk_val,
    int32_t *__restrict__ blk_idx) {
    __shared__ float2 s_fp4[256];
    s_fp4[threadIdx.x] = kFp4Pair[threadIdx.x];
    s_fp4[threadIdx.x + 128] = kFp4Pair[threadIdx.x + 128];
    __syncthreads();
    const int row_in_blk = threadIdx.x >> 2; // 0..31
    const int b = threadIdx.x & 3;           // 0..3 (K=128 = 4 blocks!)
    const int n = blockIdx.x * 32 + row_in_blk;
    float val = -INFINITY;
    if (n < N) {
        const float4 *x4 = reinterpret_cast<const float4 *>(X);
        const uint4 wb = reinterpret_cast<const uint4 *>(W_packed + size_t(n) * 64)[b];
        const float sc = e8m0_to_f32(W_scale[size_t(n) * 4 + b]);
        float acc = sc * dot_fp4_blk32(wb, x4 + (b << 3), s_fp4);
        acc += __shfl_xor(acc, 2, 32);
        acc += __shfl_xor(acc, 1, 32);
        if (b == 0) val = base_logits[n] + acc;
    }
    __shared__ float sv[32];
    if (b == 0) sv[row_in_blk] = val;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int g_n = int(blockIdx.x) * 32 + int(threadIdx.x);
        float bv = sv[threadIdx.x];
        int32_t bi = vbeg + g_n;
        if (g_n >= N) { bv = -INFINITY; bi = INT32_MAX; }
        for (int off = 16; off; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (threadIdx.x == 0) {
            blk_val[blockIdx.x] = bv;
            blk_idx[blockIdx.x] = bi;
        }
    }
}

// Reduce ~1,259 (val, idx) block-argmax pairs into 1 shard argmax (32x less work than scanning 40,288 floats!).
static __global__ void hy41_argmax_pairs(
    const float *__restrict__ vals,
    const int32_t *__restrict__ idxs,
    int n,
    float *__restrict__ out_val,
    int32_t *__restrict__ out_idx) {
    const int tid = threadIdx.x;
    float bv = -INFINITY;
    int32_t bi = INT32_MAX;
    for (int i = tid; i < n; i += 256) {
        const float v = vals[i];
        const int32_t id = idxs[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    for (int off = 16; off; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid < 8) {
        float wv = sv[tid];
        int32_t wi = si[tid];
        for (int off = 4; off; off >>= 1) {
            float ov = __shfl_xor(wv, off, 8);
            int32_t oi = __shfl_xor(wi, off, 8);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (tid == 0) { *out_val = wv; *out_idx = wi; }
    }
}

// In-graph 3-rank greedy argmax reduction on GPU 0 for T=1..8 verify rows with coherent host completion!
static __global__ void hy41_verify_argmax3(
    const float *__restrict__ v0, const int32_t *__restrict__ i0,
    const float *__restrict__ v1, const int32_t *__restrict__ i1,
    const float *__restrict__ v2, const int32_t *__restrict__ i2,
    int32_t *__restrict__ out_best_id, int T,
    uint32_t *done_seq = nullptr, const uint32_t *req_seq = nullptr) {
    const int t = threadIdx.x;
    if (t < T) {
        float bv = v0[t]; int32_t bi = i0[t];
        float v = v1[t]; int32_t id = i1[t];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        v = v2[t]; id = i2[t];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        out_best_id[t] = bi;
    }
    if (done_seq && req_seq) {
        __threadfence_system();
        if (t == 0) __hip_atomic_store(done_seq, *req_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// ---------------------------------------------------------------------------
// DFly 2.1 Helper Kernels (Embed, MTP Fuse012, Cat2Norm, RMS-Resid, Conf, Argmax3)
// ---------------------------------------------------------------------------
static __global__ void hy41_dfly_embed_rows(
    const uint16_t *__restrict__ embed_w,
    const int32_t *__restrict__ tok_ids,
    float *__restrict__ out, int B) {
    const int t = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (t >= B || d >= 3072) return;
    out[size_t(t) * 3072 + d] = bf16_to_f32(embed_w[size_t(tok_ids[t]) * 3072 + d]);
}

static __global__ void hy41_dfly_cat2_norm(
    const float *__restrict__ a, const uint16_t *__restrict__ wa,
    const float *__restrict__ b, const uint16_t *__restrict__ wb,
    float *__restrict__ out, float eps) {
    const int tid = threadIdx.x;
    __shared__ float smem[16];
    float reg_a[12], reg_b[12];
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int i = k * 256 + tid;
        const float va = a[i], vb = b[i];
        reg_a[k] = va;
        reg_b[k] = vb;
        sa += va * va;
        sb += vb * vb;
    }
    for (int off = 16; off; off >>= 1) { sa += __shfl_xor(sa, off, 32); sb += __shfl_xor(sb, off, 32); }
    if (tid % 32 == 0) { smem[tid / 32] = sa; smem[8 + tid / 32] = sb; }
    __syncthreads();
    if (tid < 8) {
        float va = smem[tid], vb = smem[8 + tid];
        for (int off = 4; off; off >>= 1) { va += __shfl_xor(va, off, 8); vb += __shfl_xor(vb, off, 8); }
        if (tid == 0) {
            smem[0] = rsqrtf(va / 3072.0f + eps);
            smem[8] = rsqrtf(vb / 3072.0f + eps);
        }
    }
    __syncthreads();
    const float ia = smem[0], ib = smem[8];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int i = k * 256 + tid;
        out[i]        = reg_a[k] * ia * bf16_to_f32(wa[i]);
        out[3072 + i] = reg_b[k] * ib * bf16_to_f32(wb[i]);
    }
}

// Fused embed lookup + cat2_norm for DFly LC loop (eliminates K_draft embed launches & dfly_ec round-trip!).
static __global__ void hy41_dfly_cat2_norm_embed(
    const float *__restrict__ a, const uint16_t *__restrict__ wa,
    const uint16_t *__restrict__ embed_w, const int32_t *__restrict__ tok_id,
    const uint16_t *__restrict__ wb, float *__restrict__ out, float eps) {
    const int tid = threadIdx.x;
    const uint16_t *erow = embed_w + size_t(*tok_id) * 3072;
    __shared__ float smem[16];
    float reg_b[12];
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int i = k * 256 + tid;
        const float va = a[i];
        const float vb = bf16_to_f32(erow[i]);
        reg_b[k] = vb;
        sa += va * va;
        sb += vb * vb;
    }
    for (int off = 16; off; off >>= 1) { sa += __shfl_xor(sa, off, 32); sb += __shfl_xor(sb, off, 32); }
    if (tid % 32 == 0) { smem[tid / 32] = sa; smem[8 + tid / 32] = sb; }
    __syncthreads();
    if (tid < 8) {
        float va = smem[tid], vb = smem[8 + tid];
        for (int off = 4; off; off >>= 1) { va += __shfl_xor(va, off, 8); vb += __shfl_xor(vb, off, 8); }
        if (tid == 0) {
            smem[0] = rsqrtf(va / 3072.0f + eps);
            smem[8] = rsqrtf(vb / 3072.0f + eps);
        }
    }
    __syncthreads();
    const float ia = smem[0], ib = smem[8];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int i = k * 256 + tid;
        out[i]        = a[i] * ia * bf16_to_f32(wa[i]);
        out[3072 + i] = reg_b[k] * ib * bf16_to_f32(wb[i]);
    }
}

static __global__ void hy41_dfly_fuse012(
    float *__restrict__ H,
    const uint16_t *__restrict__ g0,
    const uint16_t *__restrict__ g1,
    const uint16_t *__restrict__ g2,
    const float *__restrict__ f, int B) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= 3072) return;
    const float fv = f[i];
    H[i] += bf16_to_f32(g0[i]) * fv;
    if (B >= 2) H[3072 + i] += bf16_to_f32(g1[i]) * fv;
    if (B >= 3) H[6144 + i] += bf16_to_f32(g2[i]) * fv;
}

// Scale dfly_lc[0..127] by slot_scale[slot] AND compute DFly 2.1 confidence head:
// conf[slot] = sigmoid(dot(Hf_j[0..3071], cw[0..3071]) + dot(lc[0..127], cw[3072..3199]) + cb[0])
static __global__ void hy41_dfly_sum3_scale_lc_conf(
    const float *__restrict__ lc0,
    const float *__restrict__ lc1,
    const float *__restrict__ lc2,
    float *__restrict__ dst_lc,
    const uint16_t *__restrict__ slot_scale,
    const float *__restrict__ Hf_j,
    const uint16_t *__restrict__ cw,
    const uint16_t *__restrict__ cb,
    float *__restrict__ out_conf,
    int slot,
    volatile uint32_t *p2p_flags = nullptr, int p2p_rank = 0,
    const uint32_t *p2p_bar = nullptr, uint32_t p2p_k = 0) {
    hy41_p2p_sync_blk(p2p_flags, p2p_rank, p2p_bar, p2p_k);
    const int tid = threadIdx.x; // 256 threads
    const float sc = bf16_to_f32(slot_scale[slot]);
    float v_lc = 0.0f;
    if (tid < 128) {
        v_lc = (lc0[tid] + lc1[tid] + lc2[tid]) * sc;
        dst_lc[tid] = v_lc;
    }
    if (!out_conf) return;
    __shared__ float smem[8];
    float dot = 0.0f;
    for (int i = tid; i < 3072; i += 256) dot = fmaf(Hf_j[i], bf16_to_f32(cw[i]), dot);
    if (tid < 128) dot = fmaf(v_lc, bf16_to_f32(cw[3072 + tid]), dot);
    for (int off = 16; off; off >>= 1) dot += __shfl_xor(dot, off, 32);
    if ((tid & 31) == 0) smem[tid >> 5] = dot;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        if (tid == 0) out_conf[slot] = hy_sig(v + bf16_to_f32(cb[0]));
    }
}

static __global__ void hy41_dfly_argmax3_write(
    const float *__restrict__ v0, const int32_t *__restrict__ i0,
    const float *__restrict__ v1, const int32_t *__restrict__ i1,
    const float *__restrict__ v2, const int32_t *__restrict__ i2,
    int32_t *__restrict__ out_tok,
    volatile uint32_t *p2p_flags = nullptr, int p2p_rank = 0,
    const uint32_t *p2p_bar = nullptr, uint32_t p2p_k = 0,
    int32_t *__restrict__ host_tok = nullptr,
    uint32_t *done_seq = nullptr, const uint32_t *req_seq = nullptr) {
    hy41_p2p_sync_blk(p2p_flags, p2p_rank, p2p_bar, p2p_k);
    float bv = *v0; int32_t bi = *i0;
    float c1 = *v1; int32_t j1 = *i1;
    float c2 = *v2; int32_t j2 = *i2;
    if (c1 > bv || (c1 == bv && j1 < bi)) { bv = c1; bi = j1; }
    if (c2 > bv || (c2 == bv && j2 < bi)) { bv = c2; bi = j2; }
    *out_tok = bi;
    if (host_tok) *host_tok = bi;
    if (done_seq && req_seq) {
        __threadfence_system();
        __hip_atomic_store(done_seq, *req_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// ---------------------------------------------------------------------------
// Batched Multi-Slot DFly 2.1 Kernels (M = 2..4 speculative slots in 1 graph!)
// ---------------------------------------------------------------------------
static __global__ void hy41_dfly_cat2_norm_batch(
    const float *__restrict__ H, const uint16_t *__restrict__ wa,
    const float *__restrict__ slot_h_prev, const uint16_t *__restrict__ wb,
    float *__restrict__ out,
    const int32_t *__restrict__ slot_off,
    const int32_t *__restrict__ slot_vs,
    int M, float eps) {
    const int s = blockIdx.x;
    if (s >= M) return;
    const int tid = threadIdx.x;
    const float *a = H + size_t(slot_off[s]) * 3072;
    const float *b = slot_h_prev + size_t(slot_vs[s]) * 3072;
    float *dst = out + size_t(s) * 6144;
    __shared__ float smem[16];
    float reg_a[12], reg_b[12];
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int i = k * 256 + tid;
        const float va = a[i], vb = b[i];
        reg_a[k] = va;
        reg_b[k] = vb;
        sa += va * va;
        sb += vb * vb;
    }
    for (int off = 16; off; off >>= 1) { sa += __shfl_xor(sa, off, 32); sb += __shfl_xor(sb, off, 32); }
    if (tid % 32 == 0) { smem[tid / 32] = sa; smem[8 + tid / 32] = sb; }
    __syncthreads();
    if (tid < 8) {
        float va = smem[tid], vb = smem[8 + tid];
        for (int off = 4; off; off >>= 1) { va += __shfl_xor(va, off, 8); vb += __shfl_xor(vb, off, 8); }
        if (tid == 0) {
            smem[0] = rsqrtf(va / 3072.0f + eps);
            smem[8] = rsqrtf(vb / 3072.0f + eps);
        }
    }
    __syncthreads();
    const float ia = smem[0], ib = smem[8];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int i = k * 256 + tid;
        dst[i]        = reg_a[k] * ia * bf16_to_f32(wa[i]);
        dst[3072 + i] = reg_b[k] * ib * bf16_to_f32(wb[i]);
    }
}

static __global__ void hy41_dfly_fuse012_batch(
    float *__restrict__ H,
    const uint16_t *__restrict__ g0,
    const uint16_t *__restrict__ g1,
    const uint16_t *__restrict__ g2,
    const float *__restrict__ f,
    const int32_t *__restrict__ slot_off,
    const int32_t *__restrict__ slot_k,
    int M) {
    const int s = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (s >= M || i >= 3072) return;
    const int off = slot_off[s];
    const int ks = slot_k[s];
    const float fv = f[size_t(s) * 3072 + i];
    H[size_t(off) * 3072 + i] += bf16_to_f32(g0[i]) * fv;
    if (ks >= 2) H[size_t(off + 1) * 3072 + i] += bf16_to_f32(g1[i]) * fv;
    if (ks >= 3) H[size_t(off + 2) * 3072 + i] += bf16_to_f32(g2[i]) * fv;
}

static __global__ void hy41_dfly_cat2_norm_embed_batch(
    const float *__restrict__ Hf, const uint16_t *__restrict__ wa,
    const uint16_t *__restrict__ embed_w,
    const int32_t *__restrict__ d_bids,
    const int32_t *__restrict__ d_chain,
    const uint16_t *__restrict__ wb, float *__restrict__ out,
    const int32_t *__restrict__ slot_off,
    const int32_t *__restrict__ slot_k,
    int M, int j, float eps) {
    const int s = blockIdx.x;
    if (s >= M) return;
    const int tid = threadIdx.x;
    const int ks = slot_k[s];
    const int row = slot_off[s] + ((j < ks) ? j : 0);
    const int32_t tok = (j == 0 || j >= ks) ? d_bids[slot_off[s]] : d_chain[slot_off[s] + j - 1];
    const float *a = Hf + size_t(row) * 3072;
    const uint16_t *erow = embed_w + size_t(tok) * 3072;
    float *dst = out + size_t(s) * 6144;
    __shared__ float smem[16];
    float reg_a[12], reg_b[12];
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int i = k * 256 + tid;
        const float va = a[i];
        const float vb = bf16_to_f32(erow[i]);
        reg_a[k] = va;
        reg_b[k] = vb;
        sa += va * va;
        sb += vb * vb;
    }
    for (int off = 16; off; off >>= 1) { sa += __shfl_xor(sa, off, 32); sb += __shfl_xor(sb, off, 32); }
    if (tid % 32 == 0) { smem[tid / 32] = sa; smem[8 + tid / 32] = sb; }
    __syncthreads();
    if (tid < 8) {
        float va = smem[tid], vb = smem[8 + tid];
        for (int off = 4; off; off >>= 1) { va += __shfl_xor(va, off, 8); vb += __shfl_xor(vb, off, 8); }
        if (tid == 0) {
            smem[0] = rsqrtf(va / 3072.0f + eps);
            smem[8] = rsqrtf(vb / 3072.0f + eps);
        }
    }
    __syncthreads();
    const float ia = smem[0], ib = smem[8];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int i = k * 256 + tid;
        dst[i]        = reg_a[k] * ia * bf16_to_f32(wa[i]);
        dst[3072 + i] = reg_b[k] * ib * bf16_to_f32(wb[i]);
    }
}

template <int M>
static __global__ void hy41_gemv_mxfp4_swiglu_m(
    const float *__restrict__ X,
    const uint8_t *__restrict__ Wg_p, const uint8_t *__restrict__ Wg_s,
    const uint8_t *__restrict__ Wu_p, const uint8_t *__restrict__ Wu_s,
    float *__restrict__ Y, int N, int K) {
    __shared__ float2 s_fp4[256];
    s_fp4[threadIdx.x] = kFp4Pair[threadIdx.x];
    s_fp4[threadIdx.x + 128] = kFp4Pair[threadIdx.x + 128];
    __syncthreads();
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wave;
    if (n >= N) return;
    const int nblk = K >> 5;
    const int k4 = K >> 2;
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    const uint4 *gp = reinterpret_cast<const uint4 *>(Wg_p + size_t(n) * (K >> 1));
    const uint8_t *gs = Wg_s + size_t(n) * nblk;
    const uint4 *up = reinterpret_cast<const uint4 *>(Wu_p + size_t(n) * (K >> 1));
    const uint8_t *us = Wu_s + size_t(n) * nblk;
    float ag[M], au[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
    for (int b = lane; b < nblk; b += 32) {
        const uint4 gw = gp[b];
        const float gsc = e8m0_to_f32(gs[b]);
        const uint4 uw = up[b];
        const float usc = e8m0_to_f32(us[b]);
        const int xb = b << 3;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 *xm = x4 + size_t(m) * k4 + xb;
            ag[m] = fmaf(gsc, dot_fp4_blk32(gw, xm, s_fp4), ag[m]);
            au[m] = fmaf(usc, dot_fp4_blk32(uw, xm, s_fp4), au[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        for (int off = 16; off; off >>= 1) {
            ag[m] += __shfl_xor(ag[m], off, 32);
            au[m] += __shfl_xor(au[m], off, 32);
        }
        if (lane == 0) Y[size_t(m) * N + n] = hy_silu(ag[m]) * au[m];
    }
}

template <int M>
static __global__ void hy41_gemv_mxfp4_m(
    const float *__restrict__ X,
    const uint8_t *__restrict__ W_packed,
    const uint8_t *__restrict__ W_scale,
    float *__restrict__ Y, int N, int K) {
    __shared__ float2 s_fp4[256];
    s_fp4[threadIdx.x] = kFp4Pair[threadIdx.x];
    s_fp4[threadIdx.x + 128] = kFp4Pair[threadIdx.x + 128];
    __syncthreads();
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wave;
    if (n >= N) return;
    const int nblk = K >> 5;
    const int k4 = K >> 2;
    const float4 *x4 = reinterpret_cast<const float4 *>(X);
    const uint4 *wp = reinterpret_cast<const uint4 *>(W_packed + size_t(n) * (K >> 1));
    const uint8_t *ws = W_scale + size_t(n) * nblk;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const uint4 wb = wp[b];
        const float sc = e8m0_to_f32(ws[b]);
        const int xb = b << 3;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] = fmaf(sc, dot_fp4_blk32(wb, x4 + size_t(m) * k4 + xb, s_fp4), acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        for (int off = 16; off; off >>= 1) acc[m] += __shfl_xor(acc[m], off, 32);
        if (lane == 0) Y[size_t(m) * N + n] = acc[m];
    }
}

static __global__ void hy41_dfly_sum3_scale_lc_conf_batch(
    const float *__restrict__ lc0,
    const float *__restrict__ lc1,
    const float *__restrict__ lc2,
    float *__restrict__ dst_lc,
    const uint16_t *__restrict__ slot_scale,
    const float *__restrict__ Hf,
    const uint16_t *__restrict__ cw,
    const uint16_t *__restrict__ cb,
    float *__restrict__ out_conf,
    const int32_t *__restrict__ slot_off,
    const int32_t *__restrict__ slot_k,
    int M, int j,
    volatile uint32_t *p2p_flags = nullptr, int p2p_rank = 0,
    const uint32_t *p2p_bar = nullptr, uint32_t p2p_k = 0) {
    hy41_p2p_sync_blk(p2p_flags, p2p_rank, p2p_bar, p2p_k);
    const int s = blockIdx.x;
    if (s >= M) return;
    const int tid = threadIdx.x; // 256 threads
    const float sc = bf16_to_f32(slot_scale[j]);
    float v_lc = 0.0f;
    if (tid < 128) {
        const size_t idx = size_t(s) * 128 + tid;
        v_lc = (lc0[idx] + lc1[idx] + lc2[idx]) * sc;
        dst_lc[idx] = v_lc;
    }
    if (!out_conf || j >= slot_k[s]) return;
    const int row = slot_off[s] + j;
    const float *Hf_j = Hf + size_t(row) * 3072;
    __shared__ float smem[8];
    float dot = 0.0f;
    for (int i = tid; i < 3072; i += 256) dot = fmaf(Hf_j[i], bf16_to_f32(cw[i]), dot);
    if (tid < 128) dot = fmaf(v_lc, bf16_to_f32(cw[3072 + tid]), dot);
    for (int off = 16; off; off >>= 1) dot += __shfl_xor(dot, off, 32);
    if ((tid & 31) == 0) smem[tid >> 5] = dot;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        for (int off = 4; off; off >>= 1) v += __shfl_xor(v, off, 8);
        if (tid == 0) out_conf[row] = hy_sig(v + bf16_to_f32(cb[0]));
    }
}

template <int M>
static __global__ void hy41_gemv_mxfp4_k128_add_argmax_m(
    const float *__restrict__ X, // [M, 128]
    const uint8_t *__restrict__ W_packed,
    const uint8_t *__restrict__ W_scale,
    const float *__restrict__ base_logits, // [B_tot, N]
    const int32_t *__restrict__ slot_off,
    const int32_t *__restrict__ slot_k,
    int j, int N, int vbeg,
    float *__restrict__ blk_buf) { // [M, 4096] -> per m: [0..2047]=val, [2048..4095]=idx
    __shared__ float2 s_fp4[256];
    s_fp4[threadIdx.x] = kFp4Pair[threadIdx.x];
    s_fp4[threadIdx.x + 128] = kFp4Pair[threadIdx.x + 128];
    __syncthreads();
    const int row_in_blk = threadIdx.x >> 2; // 0..31
    const int b = threadIdx.x & 3;           // 0..3
    const int n = blockIdx.x * 32 + row_in_blk;
    __shared__ float sv[M][32];
    int rows[M];
#pragma unroll
    for (int m = 0; m < M; ++m) rows[m] = slot_off[m] + ((j < slot_k[m]) ? j : 0);
    if (n < N) {
        const float4 *x4 = reinterpret_cast<const float4 *>(X);
        const uint4 wb = reinterpret_cast<const uint4 *>(W_packed + size_t(n) * 64)[b];
        const float sc = e8m0_to_f32(W_scale[size_t(n) * 4 + b]);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float acc = sc * dot_fp4_blk32(wb, x4 + size_t(m) * 32 + (b << 3), s_fp4);
            acc += __shfl_xor(acc, 2, 32);
            acc += __shfl_xor(acc, 1, 32);
            if (b == 0) sv[m][row_in_blk] = base_logits[size_t(rows[m]) * N + n] + acc;
        }
    } else if (b == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) sv[m][row_in_blk] = -INFINITY;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int g_n = int(blockIdx.x) * 32 + int(threadIdx.x);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float bv = sv[m][threadIdx.x];
            int32_t bi = vbeg + g_n;
            if (g_n >= N) { bv = -INFINITY; bi = INT32_MAX; }
            for (int off = 16; off; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                int32_t oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (threadIdx.x == 0) {
                float *mv = blk_buf + size_t(m) * 4096;
                int32_t *mi = reinterpret_cast<int32_t *>(mv + 2048);
                mv[blockIdx.x] = bv;
                mi[blockIdx.x] = bi;
            }
        }
    }
}

static __global__ void hy41_argmax_pairs_batch(
    const float *__restrict__ blk_buf, // [M, 4096]
    int n,
    float *__restrict__ out_val,   // [M]
    int32_t *__restrict__ out_idx) { // [M]
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float *vals = blk_buf + size_t(m) * 4096;
    const int32_t *idxs = reinterpret_cast<const int32_t *>(vals + 2048);
    float bv = -INFINITY;
    int32_t bi = INT32_MAX;
    for (int i = tid; i < n; i += 256) {
        const float v = vals[i];
        const int32_t id = idxs[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    for (int off = 16; off; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid < 8) {
        float wv = sv[tid];
        int32_t wi = si[tid];
        for (int off = 4; off; off >>= 1) {
            float ov = __shfl_xor(wv, off, 8);
            int32_t oi = __shfl_xor(wi, off, 8);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (tid == 0) { out_val[m] = wv; out_idx[m] = wi; }
    }
}

static __global__ void hy41_dfly_argmax3_write_batch(
    const float *__restrict__ v0, const int32_t *__restrict__ i0,
    const float *__restrict__ v1, const int32_t *__restrict__ i1,
    const float *__restrict__ v2, const int32_t *__restrict__ i2,
    const int32_t *__restrict__ slot_off,
    const int32_t *__restrict__ slot_k,
    int M, int j,
    int32_t *__restrict__ out_chain,
    volatile uint32_t *p2p_flags = nullptr, int p2p_rank = 0,
    const uint32_t *p2p_bar = nullptr, uint32_t p2p_k = 0,
    int32_t *__restrict__ host_chain = nullptr,
    uint32_t *done_seq = nullptr, const uint32_t *req_seq = nullptr) {
    hy41_p2p_sync_blk(p2p_flags, p2p_rank, p2p_bar, p2p_k);
    const int m = threadIdx.x;
    if (m < M && j < slot_k[m]) {
        float bv = v0[m]; int32_t bi = i0[m];
        float c1 = v1[m]; int32_t j1 = i1[m];
        float c2 = v2[m]; int32_t j2 = i2[m];
        if (c1 > bv || (c1 == bv && j1 < bi)) { bv = c1; bi = j1; }
        if (c2 > bv || (c2 == bv && j2 < bi)) { bv = c2; bi = j2; }
        const int idx = slot_off[m] + j;
        out_chain[idx] = bi;
        if (host_chain) host_chain[idx] = bi;
    }
    if (done_seq && req_seq) {
        __threadfence_system();
        if (m == 0) __hip_atomic_store(done_seq, *req_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

static __global__ void hy41_argmax_local(
    const float *__restrict__ logits, int n_local, int vocab_offset,
    float *__restrict__ out_val, int32_t *__restrict__ out_idx) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float *lg = logits + size_t(row) * n_local;
    float bv = -INFINITY;
    int32_t bi = INT32_MAX;
    for (int i = tid; i < n_local; i += 256) {
        const float v = lg[i];
        const int32_t id = vocab_offset + i;
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    for (int off = 16; off; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid < 8) {
        float wv = sv[tid];
        int32_t wi = si[tid];
        for (int off = 4; off; off >>= 1) {
            const float ov = __shfl_xor(wv, off, 8);
            const int32_t oi = __shfl_xor(wi, off, 8);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (tid == 0) { out_val[row] = wv; out_idx[row] = wi; }
    }
}

} // namespace engine::hy41
