#pragma once

#include "models/nemochonk/hip/kernels.cuh"

namespace engine::nemochonk::hip {

constexpr int tp_ssm_heads = ssm_heads / 3;       // 8
constexpr int tp_ssm_inner = ssm_inner / 3;       // 512
constexpr int tp_ssm_channels = ssm_channels / 3; // 5632
constexpr int tp_ssm_gate_off = tp_ssm_channels;                                   // 5632
constexpr int tp_ssm_alpha_off = tp_ssm_gate_off + tp_ssm_inner;                   // 6144
constexpr int tp_ssm_beta_off = tp_ssm_alpha_off + tp_ssm_heads;                   // 6152
constexpr int tp_ssm_proj_raw = tp_ssm_beta_off + tp_ssm_heads * ssm_r;            // 6176
constexpr int tp_ssm_proj_dim = (tp_ssm_proj_raw + 63) & ~63;                      // 6208 (97 * 64)
constexpr int tp_dense_inner = dense_inner / 3;   // 4096
constexpr int tp_max_batch = 2048;                // 2x MoE tokens/expert (~40 vs ~20) & half P2P tile syncs vs 1024

// Optional runtime EP=3 expert split via ENGINE_NEMOCHONK_EP_SPLIT=c0,c1,c2 (sum == 512; default 171,171,170).
inline void resolve_ep_split(int out_start[3], int out_count[3]) {
    int c[3] = {171, 171, 170};
    if (const char *env = std::getenv("ENGINE_NEMOCHONK_EP_SPLIT"); env && *env) {
        int a = 0, b = 0, d = 0;
        if (std::sscanf(env, "%d,%d,%d", &a, &b, &d) == 3 && a > 0 && b > 0 && d > 0 && a + b + d == n_experts) {
            c[0] = a; c[1] = b; c[2] = d;
        }
    }
    out_start[0] = 0;
    out_start[1] = c[0];
    out_start[2] = c[0] + c[1];
    out_count[0] = c[0];
    out_count[1] = c[1];
    out_count[2] = c[2];
}

constexpr int tp_shexp_off[3] = {0, 1408, 2752};
constexpr int tp_shexp_cnt[3] = {1408, 1344, 1344}; // 1408 + 1344 + 1344 = 4096 (all multiples of 64)

constexpr int tp_vocab_off[3] = {0, 87392, 174784};
constexpr int tp_vocab_cnt[3] = {87392, 87392, 87360};

// Fast 1-block copy of 3,456-byte Activation vector (96 * 36B = 864 u32s) from peer BAR to local VRAM.
static __global__ void p2p_copy_u32(uint32_t *__restrict__ dst, const uint32_t *__restrict__ src, int n_u32) {
    for (int i = threadIdx.x; i < n_u32; i += 256) dst[i] = src[i];
}

static __device__ __forceinline__ int load_sys_i32(const int *p) {
    return *reinterpret_cast<const volatile int *>(p);
}

static __device__ __forceinline__ Pick load_pick_sys(const Pick *p) {
    Pick out;
    out.value = *reinterpret_cast<const volatile float *>(&p->value);
    out.id = *reinterpret_cast<const volatile int *>(&p->id);
    return out;
}

// GPU-side 3-way argmax merge over P2P BAR (scope:SCOPE_SYS loads bypass stale local L2 cache across GPUs).
static __global__ void p2p_merge_argmax3_dev(const Pick *__restrict__ p0, const Pick *__restrict__ p1,
                                             const Pick *__restrict__ p2, int *__restrict__ dst_id) {
    Pick best = load_pick_sys(p0);
    const Pick b1 = load_pick_sys(p1), b2 = load_pick_sys(p2);
    if (b1.value > best.value || (b1.value == best.value && b1.id < best.id)) best = b1;
    if (b2.value > best.value || (b2.value == best.value && b2.id < best.id)) best = b2;
    *dst_id = best.id;
    __threadfence_system();
}

// GPU-side merge of d2 + assembly of [tok, d1, d2] directly in GPU 0 d_ids (and drafts_out for host verify).
static __global__ void p2p_merge_triple_dev(int tok, const int *__restrict__ d1_ptr,
                                            const Pick *__restrict__ p0, const Pick *__restrict__ p1,
                                            const Pick *__restrict__ p2, int *__restrict__ d_ids,
                                            int *__restrict__ drafts_out) {
    Pick best = load_pick_sys(p0);
    const Pick b1 = load_pick_sys(p1), b2 = load_pick_sys(p2);
    if (b1.value > best.value || (b1.value == best.value && b1.id < best.id)) best = b1;
    if (b2.value > best.value || (b2.value == best.value && b2.id < best.id)) best = b2;
    const int d1 = load_sys_i32(d1_ptr);
    const int d2 = best.id;
    d_ids[0] = tok;
    d_ids[1] = d1;
    d_ids[2] = d2;
    drafts_out[0] = d1;
    drafts_out[1] = d2;
}

// Fused decode (N=1..3) deduplicated MXFP4 Up GEMV + capped ReLU^2 + Q8_0 pack (eliminates moe_mid FP32 & 2/3 wasted pack).
// Grid: dim3(moe_inner / 32, n * n_active), Block: dim3(32, 8) (8 waves, 4 rows/wave = 32 rows = 1 Q8_0 Activation block).
static __global__ void mxfp4_expert_dedup_up_q8(const int *__restrict__ dedup_cnt, const int *__restrict__ dedup_buf,
                                                const MXFP4 *__restrict__ w, const Activation *__restrict__ x,
                                                Activation *__restrict__ out_q) {
    constexpr int blocks = moe_latent / 32; // 24
    constexpr size_t exp_blocks = size_t(moe_inner) * blocks;
    const int u = blockIdx.y;
    const int m = dedup_cnt[u];
    if (!m) return;

    const int lane = threadIdx.x, wave = threadIdx.y;
    const int expert = dedup_buf[u];
    const int *s_ptr = dedup_buf + 32 + u * 3;
    const int s0 = s_ptr[0];
    const int s1 = m > 1 ? s_ptr[1] : s0;
    const int s2 = m > 2 ? s_ptr[2] : s0;

    const Activation *x0 = x + size_t(s0 / n_active) * blocks;
    const Activation *x1 = x + size_t(s1 / n_active) * blocks;
    const Activation *x2 = x + size_t(s2 / n_active) * blocks;

    __shared__ float sm[3][32];
    const int base_row = blockIdx.x * 32 + wave * 4;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = base_row + r;
        const MXFP4 *wr = w + size_t(expert) * exp_blocks + size_t(row) * blocks;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f;
        if (lane < blocks) {
            const MXFP4 &wb = wr[lane];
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
            const Activation &b0 = x0[lane];
            a0 = wd * float(b0.data.d) * float(dot_x(b0));
            if (m > 1) {
                const Activation &b1 = x1[lane];
                a1 = wd * float(b1.data.d) * float(dot_x(b1));
                if (m > 2) {
                    const Activation &b2 = x2[lane];
                    a2 = wd * float(b2.data.d) * float(dot_x(b2));
                }
            }
        }
        a0 = sum32(a0);
        if (m > 1) a1 = sum32(a1);
        if (m > 2) a2 = sum32(a2);
        if (!lane) {
            sm[0][wave * 4 + r] = activate_capped_relu2(a0);
            if (m > 1) sm[1][wave * 4 + r] = activate_capped_relu2(a1);
            if (m > 2) sm[2][wave * 4 + r] = activate_capped_relu2(a2);
        }
    }
    __syncthreads();
    if (wave < m) {
        const int s = (wave == 0) ? s0 : (wave == 1 ? s1 : s2);
        const float v = sm[wave][lane];
        float amax = fabsf(v);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
        const float d = amax / 127.f;
        const float inv = amax > 0.f ? 127.f / amax : 0.f;
        Activation &dst = out_q[size_t(s) * (moe_inner / 32) + blockIdx.x];
        if (!lane) dst.data.d = _Float16(d);
        dst.qs[lane] = int8_t(__float2int_rn(v * inv));
    }
}

// 2-row-per-wave decode (N=1..3) deduplicated MXFP4 Down GEMV (reuses x0..x2 across 2 rows, 2x MLP).
// Grid: dim3(moe_latent / 8, n * n_active), Block: dim3(32, 4).
static __global__ void mxfp4_expert_dedup_down2(const int *__restrict__ dedup_cnt, const int *__restrict__ dedup_buf,
                                                const MXFP4 *__restrict__ w, const Activation *__restrict__ x,
                                                float *__restrict__ out) {
    constexpr int blocks = moe_inner / 32; // 128
    constexpr size_t exp_blocks = size_t(moe_latent) * blocks;
    const int u = blockIdx.y;
    const int m = dedup_cnt[u];
    if (!m) return;

    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 2;
    const int lane = threadIdx.x;
    const int expert = dedup_buf[u];
    const int *s_ptr = dedup_buf + 32 + u * 3;
    const int s0 = s_ptr[0];
    const int s1 = m > 1 ? s_ptr[1] : s0;
    const int s2 = m > 2 ? s_ptr[2] : s0;

    const MXFP4 *wr0 = w + size_t(expert) * exp_blocks + size_t(row0) * blocks;
    const MXFP4 *wr1 = wr0 + blocks;
    const Activation *x0 = x + size_t(s0) * blocks;
    const Activation *x1 = x + size_t(s1) * blocks;
    const Activation *x2 = x + size_t(s2) * blocks;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    float b0 = 0.f, b1 = 0.f, b2 = 0.f;
    for (int b = lane; b < blocks; b += 32) {
        const Activation &xb0 = x0[b];
        const float xd0 = float(xb0.data.d);
        Activation xb1, xb2;
        float xd1 = 0.f, xd2 = 0.f;
        if (m > 1) { xb1 = x1[b]; xd1 = float(xb1.data.d); }
        if (m > 2) { xb2 = x2[b]; xd2 = float(xb2.data.d); }
        auto accum_row = [&](const MXFP4 &wb, float &r0, float &r1, float &r2) {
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
            r0 = fmaf(wd * xd0, float(dot_x(xb0)), r0);
            if (m > 1) r1 = fmaf(wd * xd1, float(dot_x(xb1)), r1);
            if (m > 2) r2 = fmaf(wd * xd2, float(dot_x(xb2)), r2);
        };
        accum_row(wr0[b], a0, a1, a2);
        accum_row(wr1[b], b0, b1, b2);
    }
    a0 = sum32(a0); b0 = sum32(b0);
    if (m > 1) { a1 = sum32(a1); b1 = sum32(b1); }
    if (m > 2) { a2 = sum32(a2); b2 = sum32(b2); }
    if (!lane) {
        out[size_t(s0) * moe_latent + row0] = a0;
        out[size_t(s0) * moe_latent + row0 + 1] = b0;
        if (m > 1) {
            out[size_t(s1) * moe_latent + row0] = a1;
            out[size_t(s1) * moe_latent + row0 + 1] = b1;
        }
        if (m > 2) {
            out[size_t(s2) * moe_latent + row0] = a2;
            out[size_t(s2) * moe_latent + row0 + 1] = b2;
        }
    }
}

// Dual pre-attention hc_read_norm: reads streams once and produces both attn norm_x/act_embd and MoE shortcut_x/act_shortcut.
static __global__ void tp_hc_read_norm_dual(const float *__restrict__ streams,
                                            const float *__restrict__ w1, const float *__restrict__ g1,
                                            float *__restrict__ out1, Activation *__restrict__ pack1,
                                            const float *__restrict__ w2, const float *__restrict__ g2,
                                            float *__restrict__ out2, Activation *__restrict__ pack2) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float w10 = w1[0], w11 = w1[1], w12 = w1[2];
    const float w20 = w2[0], w21 = w2[1], w22 = w2[2];
    const float *s0 = streams + size_t(t) * n_streams * n_embd;
    const float *s1 = s0 + n_embd;
    const float *s2 = s1 + n_embd;
    float sq1 = 0.f, sq2 = 0.f;
    for (int d = tid; d < n_embd; d += 256) {
        const float a = s0[d], b = s1[d], c = s2[d];
        const float v1 = w10 * a + w11 * b + w12 * c;
        const float v2 = w20 * a + w21 * b + w22 * c;
        sq1 = fmaf(v1, v1, sq1);
        sq2 = fmaf(v2, v2, sq2);
    }
    __shared__ float wv1[8], wv2[8];
    sq1 = sum32(sq1);
    sq2 = sum32(sq2);
    if (!(tid & 31)) { wv1[tid >> 5] = sq1; wv2[tid >> 5] = sq2; }
    __syncthreads();
    if (tid < 32) {
        const float t1 = sum32(tid < 8 ? wv1[tid] : 0.f);
        const float t2 = sum32(tid < 8 ? wv2[tid] : 0.f);
        if (!tid) {
            wv1[0] = rsqrtf(t1 / float(n_embd) + rms_eps);
            wv2[0] = rsqrtf(t2 / float(n_embd) + rms_eps);
        }
    }
    __syncthreads();
    const float inv1 = wv1[0], inv2 = wv2[0];
    float *o1 = out1 + size_t(t) * n_embd;
    float *o2 = out2 + size_t(t) * n_embd;
    Activation *p1 = pack1 + size_t(t) * (n_embd / 32);
    Activation *p2 = pack2 + size_t(t) * (n_embd / 32);
    for (int d = tid; d < n_embd; d += 256) {
        const float a = s0[d], b = s1[d], c = s2[d];
        const float v1 = (w10 * a + w11 * b + w12 * c) * inv1 * g1[d];
        const float v2 = (w20 * a + w21 * b + w22 * c) * inv2 * g2[d];
        o1[d] = v1;
        o2[d] = v2;
        pack_lane(v1, p1, d);
        pack_lane(v2, p2, d);
    }
}

using Half4 = _Float16 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ float4 load_bar_f4(const float *p, size_t idx4) {
    return reinterpret_cast<const float4 *>(p)[idx4];
}
static __device__ __forceinline__ float4 load_bar_f4(const _Float16 *p, size_t idx4) {
    const Half4 h = reinterpret_cast<const Half4 *>(p)[idx4];
    return {float(h[0]), float(h[1]), float(h[2]), float(h[3])};
}

// Fused hc_write_mix + hc_read_norm (float4 / half4 vectorized): writes mixed streams and computes norm_x/act_embd from registers.
template<typename PeerT = float>
static __global__ void tp_hc_write_mix_read_norm(float *__restrict__ streams,
                                                 const uint16_t *__restrict__ mix_bf16,
                                                 const float *__restrict__ w_write,
                                                 const PeerT *__restrict__ update,
                                                 const float *__restrict__ w_read,
                                                 const float *__restrict__ gamma,
                                                 float *__restrict__ out,
                                                 Activation *__restrict__ packed) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float m[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) m[i] = bf16_to_f32(mix_bf16[i]);
    const float ww0 = w_write[0], ww1 = w_write[1], ww2 = w_write[2];
    const float wr0 = w_read[0], wr1 = w_read[1], wr2 = w_read[2];
    constexpr int n4 = n_embd / 4; // 768 = 3 * 256
    float4 *s0 = reinterpret_cast<float4 *>(streams + size_t(t) * n_streams * n_embd);
    float4 *s1 = s0 + n4;
    float4 *s2 = s1 + n4;
    const PeerT *ut = update + size_t(t) * n_embd;
    float4 rv[3];
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int d4 = i * 256 + tid;
        const float4 v0 = s0[d4], v1 = s1[d4], v2 = s2[d4];
        const float4 u = load_bar_f4(ut, d4);
        const float4 n0{m[0] * v0.x + m[1] * v1.x + m[2] * v2.x + ww0 * u.x,
                        m[0] * v0.y + m[1] * v1.y + m[2] * v2.y + ww0 * u.y,
                        m[0] * v0.z + m[1] * v1.z + m[2] * v2.z + ww0 * u.z,
                        m[0] * v0.w + m[1] * v1.w + m[2] * v2.w + ww0 * u.w};
        const float4 n1{m[3] * v0.x + m[4] * v1.x + m[5] * v2.x + ww1 * u.x,
                        m[3] * v0.y + m[4] * v1.y + m[5] * v2.y + ww1 * u.y,
                        m[3] * v0.z + m[4] * v1.z + m[5] * v2.z + ww1 * u.z,
                        m[3] * v0.w + m[4] * v1.w + m[5] * v2.w + ww1 * u.w};
        const float4 n2{m[6] * v0.x + m[7] * v1.x + m[8] * v2.x + ww2 * u.x,
                        m[6] * v0.y + m[7] * v1.y + m[8] * v2.y + ww2 * u.y,
                        m[6] * v0.z + m[7] * v1.z + m[8] * v2.z + ww2 * u.z,
                        m[6] * v0.w + m[7] * v1.w + m[8] * v2.w + ww2 * u.w};
        s0[d4] = n0;
        s1[d4] = n1;
        s2[d4] = n2;
        const float4 r{wr0 * n0.x + wr1 * n1.x + wr2 * n2.x,
                       wr0 * n0.y + wr1 * n1.y + wr2 * n2.y,
                       wr0 * n0.z + wr1 * n1.z + wr2 * n2.z,
                       wr0 * n0.w + wr1 * n1.w + wr2 * n2.w};
        rv[i] = r;
        sq = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, fmaf(r.w, r.w, sq))));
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
    float4 *o4 = reinterpret_cast<float4 *>(out + size_t(t) * n_embd);
    const float4 *g4 = reinterpret_cast<const float4 *>(gamma);
    Activation *p = packed + size_t(t) * (n_embd / 32);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int d4 = i * 256 + tid;
        const float4 gv = g4[d4], r = rv[i];
        const float4 v{r.x * inv * gv.x, r.y * inv * gv.y, r.z * inv * gv.z, r.w * inv * gv.w};
        o4[d4] = v;
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor(amax, 4));
        amax = fmaxf(amax, __shfl_xor(amax, 2));
        amax = fmaxf(amax, __shfl_xor(amax, 1));
        const float sc = amax / 127.f;
        const float inv_s = amax > 0.f ? 127.f / amax : 0.f;
        const int blk = d4 >> 3, sub = (d4 & 7) << 2;
        if (!(d4 & 7)) p[blk].data.d = _Float16(sc);
        p[blk].qs[sub + 0] = int8_t(__float2int_rn(v.x * inv_s));
        p[blk].qs[sub + 1] = int8_t(__float2int_rn(v.y * inv_s));
        p[blk].qs[sub + 2] = int8_t(__float2int_rn(v.z * inv_s));
        p[blk].qs[sub + 3] = int8_t(__float2int_rn(v.w * inv_s));
    }
}

// Fused add_vec + hc_write_mix for MoE finish (float4 vectorized, eliminates separate add_vec launch and ffn_out round-trip).
static __global__ void tp_hc_write_mix_add2(float *__restrict__ streams, const uint16_t *__restrict__ mix_bf16,
                                            const float *__restrict__ w, const float *__restrict__ u0,
                                            const float *__restrict__ u1) {
    const int t = blockIdx.y;
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    if (d4 >= n_embd / 4) return;
    const int d = d4 * 4;
    float4 *s0 = reinterpret_cast<float4 *>(streams + size_t(t) * n_streams * n_embd + d);
    const float4 v0 = s0[0];
    const float4 v1 = s0[n_embd / 4];
    const float4 v2 = s0[2 * (n_embd / 4)];
    const float4 a = *reinterpret_cast<const float4 *>(u0 + size_t(t) * n_embd + d);
    const float4 b = *reinterpret_cast<const float4 *>(u1 + size_t(t) * n_embd + d);
    const float ux = a.x + b.x, uy = a.y + b.y, uz = a.z + b.z, uw = a.w + b.w;
    float m[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) m[i] = bf16_to_f32(mix_bf16[i]);
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    s0[0] = {
        m[0] * v0.x + m[1] * v1.x + m[2] * v2.x + w0 * ux,
        m[0] * v0.y + m[1] * v1.y + m[2] * v2.y + w0 * uy,
        m[0] * v0.z + m[1] * v1.z + m[2] * v2.z + w0 * uz,
        m[0] * v0.w + m[1] * v1.w + m[2] * v2.w + w0 * uw,
    };
    s0[n_embd / 4] = {
        m[3] * v0.x + m[4] * v1.x + m[5] * v2.x + w1 * ux,
        m[3] * v0.y + m[4] * v1.y + m[5] * v2.y + w1 * uy,
        m[3] * v0.z + m[4] * v1.z + m[5] * v2.z + w1 * uz,
        m[3] * v0.w + m[4] * v1.w + m[5] * v2.w + w1 * uw,
    };
    s0[2 * (n_embd / 4)] = {
        m[6] * v0.x + m[7] * v1.x + m[8] * v2.x + w2 * ux,
        m[6] * v0.y + m[7] * v1.y + m[8] * v2.y + w2 * uy,
        m[6] * v0.z + m[7] * v1.z + m[8] * v2.z + w2 * uz,
        m[6] * v0.w + m[7] * v1.w + m[8] * v2.w + w2 * uw,
    };
}

// Fused direct-BAR-read 3-GPU shexp partial sum + local moe_routed_out + hc_write_mix (float4 / half4 vectorized).
template<typename PeerT = float>
static __global__ void p2p_sum3_hc_write_mix_add(float *__restrict__ streams, const uint16_t *__restrict__ mix_bf16,
                                                 const float *__restrict__ w,
                                                 const PeerT *__restrict__ s_a, const PeerT *__restrict__ s_b,
                                                 const PeerT *__restrict__ s_c, const float *__restrict__ u_routed) {
    const int t = blockIdx.y;
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    constexpr int n4 = n_embd / 4;
    if (d4 >= n4) return;
    float4 *s0 = reinterpret_cast<float4 *>(streams + size_t(t) * n_streams * n_embd) + d4;
    const float4 v0 = s0[0], v1 = s0[n4], v2 = s0[2 * n4];
    const size_t idx4 = size_t(t) * n4 + d4;
    const float4 pa = load_bar_f4(s_a, idx4);
    const float4 pb = load_bar_f4(s_b, idx4);
    const float4 pc = load_bar_f4(s_c, idx4);
    const float4 pr = reinterpret_cast<const float4 *>(u_routed)[idx4];
    const float ux = pa.x + pb.x + pc.x + pr.x, uy = pa.y + pb.y + pc.y + pr.y;
    const float uz = pa.z + pb.z + pc.z + pr.z, uw = pa.w + pb.w + pc.w + pr.w;
    float m[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) m[i] = bf16_to_f32(mix_bf16[i]);
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    s0[0] = {m[0] * v0.x + m[1] * v1.x + m[2] * v2.x + w0 * ux,
             m[0] * v0.y + m[1] * v1.y + m[2] * v2.y + w0 * uy,
             m[0] * v0.z + m[1] * v1.z + m[2] * v2.z + w0 * uz,
             m[0] * v0.w + m[1] * v1.w + m[2] * v2.w + w0 * uw};
    s0[n4] = {m[3] * v0.x + m[4] * v1.x + m[5] * v2.x + w1 * ux,
              m[3] * v0.y + m[4] * v1.y + m[5] * v2.y + w1 * uy,
              m[3] * v0.z + m[4] * v1.z + m[5] * v2.z + w1 * uz,
              m[3] * v0.w + m[4] * v1.w + m[5] * v2.w + w1 * uw};
    s0[2 * n4] = {m[6] * v0.x + m[7] * v1.x + m[8] * v2.x + w2 * ux,
                  m[6] * v0.y + m[7] * v1.y + m[8] * v2.y + w2 * uy,
                  m[6] * v0.z + m[7] * v1.z + m[8] * v2.z + w2 * uz,
                  m[6] * v0.w + m[7] * v1.w + m[8] * v2.w + w2 * uw};
}

// Fused direct-BAR-read (float4 / half4 vectorized) 3-GPU all-reduce + hc_write_mix + hc_read_norm.
template<typename PeerT = float>
static __global__ void p2p_sum3_hc_write_mix_read_norm(float *__restrict__ streams,
                                                       const uint16_t *__restrict__ mix_bf16,
                                                       const float *__restrict__ w_write,
                                                       const PeerT *__restrict__ a,
                                                       const PeerT *__restrict__ b,
                                                       const PeerT *__restrict__ c,
                                                       const float *__restrict__ w_read,
                                                       const float *__restrict__ gamma,
                                                       float *__restrict__ out,
                                                       Activation *__restrict__ packed) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float m[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) m[i] = bf16_to_f32(mix_bf16[i]);
    const float ww0 = w_write[0], ww1 = w_write[1], ww2 = w_write[2];
    const float wr0 = w_read[0], wr1 = w_read[1], wr2 = w_read[2];
    constexpr int n4 = n_embd / 4; // 768 = 3 * 256
    float4 *s0 = reinterpret_cast<float4 *>(streams + size_t(t) * n_streams * n_embd);
    float4 *s1 = s0 + n4;
    float4 *s2 = s1 + n4;
    const PeerT *at = a + size_t(t) * n_embd;
    const PeerT *bt = b + size_t(t) * n_embd;
    const PeerT *ct = c + size_t(t) * n_embd;
    float4 rv[3];
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int d4 = i * 256 + tid;
        const float4 v0 = s0[d4], v1 = s1[d4], v2 = s2[d4];
        const float4 pa = load_bar_f4(at, d4), pb = load_bar_f4(bt, d4), pc = load_bar_f4(ct, d4);
        const float ux = pa.x + pb.x + pc.x, uy = pa.y + pb.y + pc.y;
        const float uz = pa.z + pb.z + pc.z, uw = pa.w + pb.w + pc.w;
        const float4 n0{m[0] * v0.x + m[1] * v1.x + m[2] * v2.x + ww0 * ux,
                        m[0] * v0.y + m[1] * v1.y + m[2] * v2.y + ww0 * uy,
                        m[0] * v0.z + m[1] * v1.z + m[2] * v2.z + ww0 * uz,
                        m[0] * v0.w + m[1] * v1.w + m[2] * v2.w + ww0 * uw};
        const float4 n1{m[3] * v0.x + m[4] * v1.x + m[5] * v2.x + ww1 * ux,
                        m[3] * v0.y + m[4] * v1.y + m[5] * v2.y + ww1 * uy,
                        m[3] * v0.z + m[4] * v1.z + m[5] * v2.z + ww1 * uz,
                        m[3] * v0.w + m[4] * v1.w + m[5] * v2.w + ww1 * uw};
        const float4 n2{m[6] * v0.x + m[7] * v1.x + m[8] * v2.x + ww2 * ux,
                        m[6] * v0.y + m[7] * v1.y + m[8] * v2.y + ww2 * uy,
                        m[6] * v0.z + m[7] * v1.z + m[8] * v2.z + ww2 * uz,
                        m[6] * v0.w + m[7] * v1.w + m[8] * v2.w + ww2 * uw};
        s0[d4] = n0;
        s1[d4] = n1;
        s2[d4] = n2;
        const float4 r{wr0 * n0.x + wr1 * n1.x + wr2 * n2.x,
                       wr0 * n0.y + wr1 * n1.y + wr2 * n2.y,
                       wr0 * n0.z + wr1 * n1.z + wr2 * n2.z,
                       wr0 * n0.w + wr1 * n1.w + wr2 * n2.w};
        rv[i] = r;
        sq = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, fmaf(r.w, r.w, sq))));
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
    float4 *o4 = reinterpret_cast<float4 *>(out + size_t(t) * n_embd);
    const float4 *g4 = reinterpret_cast<const float4 *>(gamma);
    Activation *p = packed + size_t(t) * (n_embd / 32);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int d4 = i * 256 + tid;
        const float4 gv = g4[d4], r = rv[i];
        const float4 v{r.x * inv * gv.x, r.y * inv * gv.y, r.z * inv * gv.z, r.w * inv * gv.w};
        o4[d4] = v;
        // Pack 4 lanes across 8 contiguous threads (= 32 elements = 1 Activation block).
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor(amax, 4));
        amax = fmaxf(amax, __shfl_xor(amax, 2));
        amax = fmaxf(amax, __shfl_xor(amax, 1));
        const float sc = amax / 127.f;
        const float inv_s = amax > 0.f ? 127.f / amax : 0.f;
        const int blk = d4 >> 3, sub = (d4 & 7) << 2;
        if (!(d4 & 7)) p[blk].data.d = _Float16(sc);
        p[blk].qs[sub + 0] = int8_t(__float2int_rn(v.x * inv_s));
        p[blk].qs[sub + 1] = int8_t(__float2int_rn(v.y * inv_s));
        p[blk].qs[sub + 2] = int8_t(__float2int_rn(v.z * inv_s));
        p[blk].qs[sub + 3] = int8_t(__float2int_rn(v.w * inv_s));
    }
}

// Fused direct-BAR-read (float4 / half4 vectorized) 3-GPU all-reduce + hc_write_mix.
template<typename PeerT = float>
static __global__ void p2p_sum3_hc_write_mix(float *__restrict__ streams, const uint16_t *__restrict__ mix_bf16,
                                             const float *__restrict__ w,
                                             const PeerT *__restrict__ a, const PeerT *__restrict__ b,
                                             const PeerT *__restrict__ c) {
    const int t = blockIdx.y;
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    constexpr int n4 = n_embd / 4;
    if (d4 >= n4) return;
    float4 *s0 = reinterpret_cast<float4 *>(streams + size_t(t) * n_streams * n_embd) + d4;
    const float4 v0 = s0[0], v1 = s0[n4], v2 = s0[2 * n4];
    const size_t idx4 = size_t(t) * n4 + d4;
    const float4 pa = load_bar_f4(a, idx4);
    const float4 pb = load_bar_f4(b, idx4);
    const float4 pc = load_bar_f4(c, idx4);
    const float ux = pa.x + pb.x + pc.x, uy = pa.y + pb.y + pc.y;
    const float uz = pa.z + pb.z + pc.z, uw = pa.w + pb.w + pc.w;
    float m[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) m[i] = bf16_to_f32(mix_bf16[i]);
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    s0[0] = {m[0] * v0.x + m[1] * v1.x + m[2] * v2.x + w0 * ux,
             m[0] * v0.y + m[1] * v1.y + m[2] * v2.y + w0 * uy,
             m[0] * v0.z + m[1] * v1.z + m[2] * v2.z + w0 * uz,
             m[0] * v0.w + m[1] * v1.w + m[2] * v2.w + w0 * uw};
    s0[n4] = {m[3] * v0.x + m[4] * v1.x + m[5] * v2.x + w1 * ux,
              m[3] * v0.y + m[4] * v1.y + m[5] * v2.y + w1 * uy,
              m[3] * v0.z + m[4] * v1.z + m[5] * v2.z + w1 * uz,
              m[3] * v0.w + m[4] * v1.w + m[5] * v2.w + w1 * uw};
    s0[2 * n4] = {m[6] * v0.x + m[7] * v1.x + m[8] * v2.x + w2 * ux,
                  m[6] * v0.y + m[7] * v1.y + m[8] * v2.y + w2 * uy,
                  m[6] * v0.z + m[7] * v1.z + m[8] * v2.z + w2 * uz,
                  m[6] * v0.w + m[7] * v1.w + m[8] * v2.w + w2 * uw};
}

// Fused direct-BAR-read (float4 / half4 vectorized) 3-GPU MoE latent all-reduce + RMSNorm (768) + pack Q8_0.
template<typename PeerT = float>
static __global__ void p2p_moe_sum_norm_pack(const PeerT *__restrict__ a, const PeerT *__restrict__ b,
                                             const PeerT *__restrict__ c, const float *__restrict__ gamma,
                                             Activation *__restrict__ out_q) {
    const int t = blockIdx.x, tid = threadIdx.x; // 192 threads = 6 waves -> 1 float4/half4 each (768 elems)
    const PeerT *at = a + size_t(t) * moe_latent;
    const PeerT *bt = b + size_t(t) * moe_latent;
    const PeerT *ct = c + size_t(t) * moe_latent;
    const float4 pa = load_bar_f4(at, tid), pb = load_bar_f4(bt, tid), pc = load_bar_f4(ct, tid);
    const float4 v{pa.x + pb.x + pc.x, pa.y + pb.y + pc.y, pa.z + pb.z + pc.z, pa.w + pb.w + pc.w};
    float sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
    __shared__ float waves[6];
    sq = sum32(sq);
    if (!(tid & 31)) waves[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        const float tot = sum32(tid < 6 ? waves[tid] : 0.f);
        if (!tid) waves[0] = rsqrtf(tot / float(moe_latent) + rms_eps);
    }
    __syncthreads();
    const float inv = waves[0];
    const float4 gv = reinterpret_cast<const float4 *>(gamma)[tid];
    const float4 r{v.x * inv * gv.x, v.y * inv * gv.y, v.z * inv * gv.z, v.w * inv * gv.w};
    float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    const float sc = amax / 127.f;
    const float inv_s = amax > 0.f ? 127.f / amax : 0.f;
    Activation *dst = out_q + size_t(t) * (moe_latent / 32);
    const int blk = tid >> 3, sub = (tid & 7) << 2;
    if (!(tid & 7)) dst[blk].data.d = _Float16(sc);
    dst[blk].qs[sub + 0] = int8_t(__float2int_rn(r.x * inv_s));
    dst[blk].qs[sub + 1] = int8_t(__float2int_rn(r.y * inv_s));
    dst[blk].qs[sub + 2] = int8_t(__float2int_rn(r.z * inv_s));
    dst[blk].qs[sub + 3] = int8_t(__float2int_rn(r.w * inv_s));
}

static __global__ void tp_cast_f32_to_f16(const float *__restrict__ src, _Float16 *__restrict__ dst, int total) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) dst[i] = _Float16(src[i]);
}

static __global__ void tp_sum3_f16_to_f32(float *__restrict__ dst, const float *__restrict__ self,
                                          const _Float16 *__restrict__ a, const _Float16 *__restrict__ b, int total) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) dst[i] = self[i] + float(a[i]) + float(b[i]);
}

static __global__ void tp_cast_f16_to_f32(const _Float16 *__restrict__ src, float *__restrict__ dst, int total) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) dst[i] = float(src[i]);
}

// Gather Q8_0 embeddings into streams[t][0..2][d] AND a compact 1-stream FP16 buffer for peer broadcast (6x smaller).
static __global__ void tp_embed_gather_f16(const Weight *__restrict__ table, const int *__restrict__ ids,
                                           float *__restrict__ streams, _Float16 *__restrict__ bcast_h) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int tok = ids[t];
    const Weight &blk = table[size_t(tok) * (n_embd / 32) + d / 32];
    const _Float16 vh = _Float16(float(blk.d) * float(blk.qs[d & 31]));
    const float v = float(vh);
    bcast_h[size_t(t) * n_embd + d] = vh;
    float *base = streams + size_t(t) * n_streams * n_embd + d;
    base[0 * n_embd] = v;
    base[1 * n_embd] = v;
    base[2 * n_embd] = v;
}

// Replicate a single FP16 embedding vector across all 3 hyper-connection streams: streams[t][0..2][d].
static __global__ void tp_embed_f16_to_streams(const _Float16 *__restrict__ src, float *__restrict__ streams, int n) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (t >= n || d >= n_embd) return;
    const float v = float(src[size_t(t) * n_embd + d]);
    float *base = streams + size_t(t) * n_streams * n_embd + d;
    base[0 * n_embd] = v;
    base[1 * n_embd] = v;
    base[2 * n_embd] = v;
}

// Q8_0 (Activation) compressed reduce-scatter: 36 B / 32 elems (-44% PCIe vs FP16).
// Writes bit-identical dequantized FP32 to dst_chunk and packed Q8_0 to red_q.
static __global__ void tp_rs_q8(float *__restrict__ dst_chunk, Activation *__restrict__ red_q,
                                const float *__restrict__ self_chunk,
                                const Activation *__restrict__ a, const Activation *__restrict__ b, int n_blocks) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const int i = blk * 32 + lane;
    const float va = float(a[blk].data.d) * float(a[blk].qs[lane]);
    const float vb = float(b[blk].data.d) * float(b[blk].qs[lane]);
    const float sum = self_chunk[i] + va + vb;
    pack_lane(sum, red_q + blk, lane);
    dst_chunk[i] = float(red_q[blk].data.d) * float(red_q[blk].qs[lane]);
}

// Q8_0 all-gather unpack: dequantize both peer Q8_0 chunks into destination FP32 slices in one launch.
static __global__ void tp_ag_q8_to_f32(float *__restrict__ dst_a, const Activation *__restrict__ src_a, int blk_a,
                                       float *__restrict__ dst_b, const Activation *__restrict__ src_b, int blk_b) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk < blk_a) dst_a[blk * 32 + lane] = float(src_a[blk].data.d) * float(src_a[blk].qs[lane]);
    if (blk < blk_b) dst_b[blk * 32 + lane] = float(src_b[blk].data.d) * float(src_b[blk].qs[lane]);
}

// Monotonic coherent 3-GPU spin-barrier for single-graph TP=3 decode (wrap-safe, zero hipEvent overhead).
static __global__ void p2p_barrier(volatile uint32_t *flags, int rank, const uint32_t *d_base, uint32_t k) {
    const uint32_t target = *d_base + k;
    __threadfence_system();
    flags[rank] = target;
    __threadfence_system();
    while (int32_t(flags[0] - target) < 0 || int32_t(flags[1] - target) < 0 || int32_t(flags[2] - target) < 0) {}
}

// ---------------- Local TP=3 SSM Kernels (8 heads, 5632 channels, 512 inner) ----------------

static __global__ void tp_gdp_conv_silu(const float *__restrict__ proj, const float *__restrict__ conv_w,
                                        float *__restrict__ conv_buf, float *__restrict__ snap_buf,
                                        float *__restrict__ mixed, int count) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= tp_ssm_channels) return;
    const float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1],
                w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float b0 = conv_buf[0 * tp_ssm_channels + c];
    float b1 = conv_buf[1 * tp_ssm_channels + c];
    float b2 = conv_buf[2 * tp_ssm_channels + c];
    for (int t = 0; t < count; ++t) {
        const float x = proj[size_t(t) * tp_ssm_proj_dim + c];
        const float acc = b0 * w0 + b1 * w1 + b2 * w2 + x * w3;
        mixed[size_t(t) * tp_ssm_channels + c] = acc / (1.f + expf(-acc));
        b0 = b1;
        b1 = b2;
        b2 = x;
        if (snap_buf && t < 2) {
            float *dst = snap_buf + size_t(t) * 3 * tp_ssm_channels;
            dst[0 * tp_ssm_channels + c] = b0;
            dst[1 * tp_ssm_channels + c] = b1;
            dst[2 * tp_ssm_channels + c] = b2;
        }
    }
    conv_buf[0 * tp_ssm_channels + c] = b0;
    conv_buf[1 * tp_ssm_channels + c] = b1;
    conv_buf[2 * tp_ssm_channels + c] = b2;
}

// Parallel-over-t prefill conv1d + SiLU (count >= 4).
static __global__ void tp_gdp_conv_silu_prefill(const float *__restrict__ proj, const float *__restrict__ conv_w,
                                                const float *__restrict__ conv_buf, float *__restrict__ mixed, int count) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= tp_ssm_channels) return;
    const int t0 = blockIdx.y * 8;
    const float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1],
                w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    auto get_x = [&](int t) -> float {
        return t < 0 ? conv_buf[size_t(t + 3) * tp_ssm_channels + c]
                     : proj[size_t(t) * tp_ssm_proj_dim + c];
    };
    float b0 = get_x(t0 - 3), b1 = get_x(t0 - 2), b2 = get_x(t0 - 1);
    const int tend = t0 + 8 < count ? t0 + 8 : count;
    for (int t = t0; t < tend; ++t) {
        const float x = proj[size_t(t) * tp_ssm_proj_dim + c];
        const float acc = b0 * w0 + b1 * w1 + b2 * w2 + x * w3;
        mixed[size_t(t) * tp_ssm_channels + c] = acc / (1.f + expf(-acc));
        b0 = b1;
        b1 = b2;
        b2 = x;
    }
}

static __global__ void tp_gdp_conv_save(const float *__restrict__ proj, float *__restrict__ conv_buf, int count) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= tp_ssm_channels) return;
    conv_buf[0 * tp_ssm_channels + c] = proj[size_t(count - 3) * tp_ssm_proj_dim + c];
    conv_buf[1 * tp_ssm_channels + c] = proj[size_t(count - 2) * tp_ssm_proj_dim + c];
    conv_buf[2 * tp_ssm_channels + c] = proj[size_t(count - 1) * tp_ssm_proj_dim + c];
}

static __global__ void tp_gdp_l2_norm(float *__restrict__ mixed) {
    const int blk = blockIdx.x; // 0 .. (1 + ssm_r) * tp_ssm_heads - 1 = 31
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    float *vec = mixed + size_t(t) * tp_ssm_channels + size_t(blk) * ssm_d_state;
    float a[4], sq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] = vec[lane * 4 + i];
        sq = fmaf(a[i], a[i], sq);
    }
    const float inv = rsqrtf(sum32(sq) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) vec[lane * 4 + i] = a[i] * inv;
}

// Barrier-free 1-wave-per-col float4 SSM recurrence (512 waves = 8 waves/CU, 1 float4/lane, 0 __syncthreads).
static __global__ void tp_gdp_recur(const float *__restrict__ mixed, const float *__restrict__ proj,
                                    const float *__restrict__ dt_bias, const float *__restrict__ ssm_a,
                                    float *__restrict__ state, float *__restrict__ snap_state,
                                    float *__restrict__ out, int count) {
    const int h = blockIdx.y;                       // 0..7
    const int col = blockIdx.x * 4 + threadIdx.y;   // 0..63
    const int lane = threadIdx.x;                   // 0..31 (1 float4 = 4 state elems per lane)
    const int base = (h * ssm_v_dim + col) * ssm_d_state + lane * 4;
    float4 st = *reinterpret_cast<const float4 *>(state + base);

    const float dtb = dt_bias[h];
    const float a_val = ssm_a[h];
    constexpr float q_scale = 0x1.6a09e6p-4f;

    for (int t = 0; t < count; ++t) {
        const float *mt = mixed + size_t(t) * tp_ssm_channels;
        const float *pt = proj + size_t(t) * tp_ssm_proj_dim;
        const float a_in = pt[tp_ssm_alpha_off + h] + dtb;
        const float sp = a_in > 20.f ? a_in : __logf(1.f + __expf(a_in));
        const float decay0 = __expf(sp * a_val);

#pragma unroll
        for (int m = 0; m < ssm_r; ++m) {
            const float4 kv = *reinterpret_cast<const float4 *>(
                mt + (tp_ssm_heads + m * tp_ssm_heads + h) * ssm_d_state + lane * 4);
            const float dot = fmaf(st.x, kv.x, fmaf(st.y, kv.y, fmaf(st.z, kv.z, st.w * kv.w)));
            const float v = mt[tp_ssm_heads * ssm_d_state * (1 + ssm_r) + (m * tp_ssm_heads + h) * ssm_v_dim + col];
            const float beta = 1.f / (1.f + __expf(-pt[tp_ssm_beta_off + m * tp_ssm_heads + h]));
            const float decay = (m == 0) ? decay0 : 1.f;
            const float delta = fmaf(-decay, sum32(dot), v) * beta;
            st.x = fmaf(decay, st.x, kv.x * delta);
            st.y = fmaf(decay, st.y, kv.y * delta);
            st.z = fmaf(decay, st.z, kv.z * delta);
            st.w = fmaf(decay, st.w, kv.w * delta);
            if (m == ssm_r - 1) {
                const float4 qv = *reinterpret_cast<const float4 *>(mt + h * ssm_d_state + lane * 4);
                const float y = fmaf(st.x, qv.x, fmaf(st.y, qv.y, fmaf(st.z, qv.z, st.w * qv.w)));
                const float sum = sum32(y);
                if (!lane) out[size_t(t) * tp_ssm_inner + h * ssm_v_dim + col] = sum * q_scale;
            }
        }
        if (snap_state && t < 2) {
            constexpr size_t st_stride = size_t(tp_ssm_heads) * ssm_v_dim * ssm_d_state;
            *reinterpret_cast<float4 *>(snap_state + size_t(t) * st_stride + base) = st;
        }
    }
    *reinterpret_cast<float4 *>(state + base) = st;
}

static __global__ void tp_gdp_gate_norm_pack(const float *__restrict__ core, const float *__restrict__ proj,
                                             const float *__restrict__ norm_w, Activation *__restrict__ out_q) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; // 64 threads = 1 head
    const int idx = h * ssm_v_dim + tid;
    const float g = proj[size_t(t) * tp_ssm_proj_dim + tp_ssm_gate_off + idx];
    const float v = core[size_t(t) * tp_ssm_inner + idx] * (g / (1.f + expf(-g)));
    __shared__ float ssum[2];
    const float sq = sum32(v * v);
    if (!(tid & 31)) ssum[tid >> 5] = sq;
    __syncthreads();
    const float inv = rsqrtf((ssum[0] + ssum[1]) / float(ssm_v_dim) + rms_eps);
    Activation *dst = out_q + size_t(t) * (tp_ssm_inner / 32);
    pack_lane(v * inv * norm_w[idx], dst, idx);
}

// Fused 8-tile INT8 WMMA + optional capped ReLU^2 + Q8_0 pack (Height must be a multiple of 64, n % 128 == 0).
template<int Width, int Height, bool Act>
static __global__ void tp_q8_wmma_i8_8t_pack(const Weight *__restrict__ w, const Activation *__restrict__ x,
                                             Activation *__restrict__ out_q) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    constexpr int blocks = Width / 32;
    const int wy = threadIdx.y;
    const int row0 = (blockIdx.x * 4 + wy) * 16;
    const int t0 = blockIdx.y * 128;
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const Weight *w_row = w + size_t(row0 + r) * blocks;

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
            for (int i = 0; i < 8; ++i) acc[k][i] = fmaf(wds[i] * xd, float(dot[i]), acc[k][i]);
        }
    }
    __shared__ float smem[16][64];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = acc[k][i];
            if constexpr (Act) v = activate_capped_relu2(v);
            smem[r][wy * 16 + half + i] = v;
        }
        __syncthreads();
        for (int row = wy; row < 16; row += 4) {
            Activation *dst = out_q + size_t(t0 + k * 16 + row) * (Height / 32) + blockIdx.x * 2;
            pack_lane(smem[row][lane], dst, lane);
            pack_lane(smem[row][32 + lane], dst + 1, lane);
        }
        __syncthreads();
    }
}

// ---------------- EP=3 MoE Kernels (171 / 171 / 170 experts per GPU) ----------------

static __global__ void prepare_moe_dedup_ep(const int *__restrict__ ids, int total_slots,
                                            int e_start, int e_end,
                                            int *__restrict__ dedup_cnt, int *__restrict__ dedup_buf) {
    if (threadIdx.x != 0) return;
    int *exps = dedup_buf;
    int *slots = dedup_buf + 32;
    int uniq = 0;
    for (int s = 0; s < total_slots; ++s) {
        const int e = ids[s];
        if (e < e_start || e >= e_end) continue;
        const int le = e - e_start;
        int found = -1;
        for (int u = 0; u < uniq; ++u) {
            if (exps[u] == le) { found = u; break; }
        }
        if (found < 0) {
            exps[uniq] = le;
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

static __global__ void prepare_moe_wide_ep(const int *__restrict__ ids, int count, int e_start,
                                           int *__restrict__ counts, int *__restrict__ members) {
    const int le = blockIdx.x;
    const int e = e_start + le;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    __shared__ int wtot[32];
    int running = 0;
    for (int chunk = 0; chunk < count; chunk += 1024) {
        const int t = chunk + tid;
        int member = -1;
        if (t < count) {
            for (int r = 0; r < n_active; ++r)
                if (ids[t * n_active + r] == e) member = t * n_active + r;
        }
        const unsigned mask = __ballot(member >= 0);
        const int wcount = __popc(mask);
        const int loff = __popc(mask & ((1u << lane) - 1u));
        if (!lane) wtot[wave] = wcount;
        __syncthreads();
        int base = 0;
        for (int w = 0; w < wave; ++w) base += wtot[w];
        if (member >= 0) members[size_t(le) * tp_max_batch + running + base + loff] = member;
        int chunk_tot = 0;
        for (int w = 0; w < 32; ++w) chunk_tot += wtot[w];
        running += chunk_tot;
        __syncthreads();
    }
    if (!tid) counts[le] = running;
}

// Fused MXFP4 up-projection WMMA (4-tile 64-token weight reuse, 64-bit loads) + capped ReLU^2 + Q8_0 pack.
static __global__ void mxfp4_expert_wmma_up_q8(const int *__restrict__ counts, const int *__restrict__ members,
                                               const MXFP4 *__restrict__ w, const Activation *__restrict__ x,
                                               Activation *__restrict__ out_q) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    constexpr int blocks = moe_latent / 32;
    constexpr size_t exp_blocks = size_t(moe_inner) * blocks;

    const int wy = threadIdx.y;
    const int row0 = (blockIdx.x * 4 + wy) * 16;
    const int e = blockIdx.y;
    const int total = counts[e];
    if (int(blockIdx.z) * 64 >= total) return;

    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const MXFP4 *w_row = w + size_t(e) * exp_blocks + size_t(row0 + r) * blocks;
    const int *m = members + size_t(e) * tp_max_batch;
    __shared__ float smem[16][64];

    for (int off = int(blockIdx.z) * 64; off < total; off += int(gridDim.z) * 64) {
        const int rem = total - off;
        const int nt = (rem + 15) / 16 < 4 ? (rem + 15) / 16 : 4;
        int ns[4]{};
        const Activation *xt[4]{};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int rk = rem - k * 16;
            ns[k] = rk > 0 ? (rk < 16 ? rk : 16) : 0;
            const int mr = ns[k] ? m[off + k * 16 + min(r, ns[k] - 1)] : m[off];
            xt[k] = x + size_t(mr / n_active) * blocks;
        }

        float acc[4][8]{};
        for (int b = 0; b < blocks; ++b) {
            const MXFP4 &wb = w_row[b];
            uint64_t p64;
            __builtin_memcpy(&p64, wb.pairs + half, 8);
            Int8x8 a0, a1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t p = uint8_t(p64 >> (j * 8));
                a0[j] = e2m1_twice(p & 15u);
                a1[j] = e2m1_twice(p >> 4);
            }
            const float wd = mxfp4_half_scale(wb.exponent);
            float wds[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) wds[i] = __shfl(wd, half + i, 32);

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= nt) break;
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
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= nt) break;
            if (r < ns[k]) {
#pragma unroll
                for (int i = 0; i < 8; ++i) smem[r][wy * 16 + half + i] = activate_capped_relu2(acc[k][i]);
            }
            __syncthreads();
            for (int row = wy; row < ns[k]; row += 4) {
                const int mr = m[off + k * 16 + row];
                Activation *dst = out_q + size_t(mr) * (moe_inner / 32) + blockIdx.x * 2;
                pack_lane(smem[row][lane], dst, lane);
                pack_lane(smem[row][32 + lane], dst + 1, lane);
            }
            __syncthreads();
        }
    }
}

// MXFP4 down-projection WMMA with 4-tile (64-token) weight reuse and 64-bit loads.
static __global__ void mxfp4_expert_wmma_down_4t(const int *__restrict__ counts, const int *__restrict__ members,
                                                 const MXFP4 *__restrict__ w, const Activation *__restrict__ x,
                                                 float *__restrict__ out) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    constexpr int blocks = moe_inner / 32;
    constexpr size_t exp_blocks = size_t(moe_latent) * blocks;

    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 16;
    const int e = blockIdx.y;
    const int total = counts[e];
    if (int(blockIdx.z) * 64 >= total) return;

    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const MXFP4 *w_row = w + size_t(e) * exp_blocks + size_t(row0 + r) * blocks;
    const int *m = members + size_t(e) * tp_max_batch;

    for (int off = int(blockIdx.z) * 64; off < total; off += int(gridDim.z) * 64) {
        const int rem = total - off;
        const int nt = (rem + 15) / 16 < 4 ? (rem + 15) / 16 : 4;
        int ns[4]{}, mr[4]{};
        const Activation *xt[4]{};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int rk = rem - k * 16;
            ns[k] = rk > 0 ? (rk < 16 ? rk : 16) : 0;
            mr[k] = ns[k] ? m[off + k * 16 + min(r, ns[k] - 1)] : m[off];
            xt[k] = x + size_t(mr[k]) * blocks;
        }

        float acc[4][8]{};
        for (int b = 0; b < blocks; ++b) {
            const MXFP4 &wb = w_row[b];
            uint64_t p64;
            __builtin_memcpy(&p64, wb.pairs + half, 8);
            Int8x8 a0, a1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t p = uint8_t(p64 >> (j * 8));
                a0[j] = e2m1_twice(p & 15u);
                a1[j] = e2m1_twice(p >> 4);
            }
            const float wd = mxfp4_half_scale(wb.exponent);
            float wds[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) wds[i] = __shfl(wd, half + i, 32);

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= nt) break;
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
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < nt && r < ns[k]) {
#pragma unroll
                for (int i = 0; i < 8; ++i) out[size_t(mr[k]) * moe_latent + (row0 + half + i)] = acc[k][i];
            }
        }
    }
}

// Weighted sum of ONLY the local rank's experts into partial_sum[n * 768].
template<typename OutT = float>
static __global__ void moe_ep_partial_sum(const int *__restrict__ ids, const float *__restrict__ down,
                                          const float *__restrict__ weights, int e_start, int e_end,
                                          OutT *__restrict__ partial_sum) {
    const int t = blockIdx.x, tid = threadIdx.x; // 256 threads -> 3 elements each (768)
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int d = k * 256 + tid;
        float s = 0.f;
        for (int r = 0; r < n_active; ++r) {
            const int e = ids[t * n_active + r];
            if (e >= e_start && e < e_end) {
                s = fmaf(down[size_t(t * n_active + r) * moe_latent + d], weights[t * n_active + r], s);
            }
        }
        partial_sum[size_t(t) * moe_latent + d] = OutT(s);
    }
}

// RMSNorm (768) + pack Q8_0 on the all-reduced routed sum[n * 768].
static __global__ void moe_sum_norm_pack(const float *__restrict__ sum_in, const float *__restrict__ gamma,
                                         Activation *__restrict__ out_q) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float vals[3], sq = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float v = sum_in[size_t(t) * moe_latent + k * 256 + tid];
        vals[k] = v;
        sq = fmaf(v, v, sq);
    }
    __shared__ float waves[8];
    sq = sum32(sq);
    if (!(tid & 31)) waves[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        const float tot = sum32(tid < 8 ? waves[tid] : 0.f);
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

// ---------------- Vocab-Parallel Head Reductions (vocab_cnt = 87,392 or 87,360) ----------------

static __global__ void tp_argmax_pass1(const float *__restrict__ logits, int vocab_cnt, int vocab_off,
                                       Pick *__restrict__ partials) {
    const int tid = threadIdx.x;
    float best = -INFINITY;
    int best_id = 0;
    for (int idx = blockIdx.x * 256 + tid; idx < vocab_cnt; idx += 256 * 256) {
        const float v = logits[idx];
        const int gid = vocab_off + idx;
        if (v > best || (v == best && gid < best_id)) { best = v; best_id = gid; }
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
        if (!tid) partials[blockIdx.x] = {best, best_id};
    }
}

static __global__ __launch_bounds__(256) void tp_topk_pass1(const float *__restrict__ logits,
                                                            int vocab_cnt, int vocab_off, int k,
                                                            Pick *__restrict__ partials) {
    const int slice = (vocab_cnt + 15) / 16;
    const int row = blockIdx.y;
    const int part = blockIdx.x;
    const int base_id = part * slice;
    const int end_id = min(base_id + slice, vocab_cnt);
    const float *row_logits = logits + size_t(row) * vocab_cnt;
    Pick *out = partials + (size_t(row) * 16 + part) * k;

    const int i = threadIdx.x, wave = i >> 5, lane = i & 31;
    __shared__ unsigned bins[8][256], totals[8], cutoff, needed;
    unsigned prefix = 0, matched = 0, rank = unsigned(k);
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int j = lane; j < 256; j += 32) bins[wave][j] = 0;
        __syncthreads();
        for (int id = base_id + i; id < end_id; id += 256) {
            const unsigned key = score_key(row_logits[id]);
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
    for (int base = base_id; base < end_id; base += 256) {
        const int id = base + i;
        if (id >= end_id) continue;
        const float v = row_logits[id];
        const unsigned key = score_key(v);
        if (key > prefix) {
            const unsigned slot = atomicAdd(&gt_cnt, 1u);
            if (slot < unsigned(k)) out[slot] = {v, vocab_off + id};
        } else if (key == prefix) {
            const unsigned eq_slot = atomicAdd(&eq_cnt, 1u);
            if (eq_slot < rank) {
                const unsigned slot = (unsigned(k) - rank) + eq_slot;
                out[slot] = {v, vocab_off + id};
            }
        }
    }
}

struct LsePair {
    float max_v;
    float sum_e;
};

struct LogprobEntry {
    uint32_t id;
    float logprob;
};
static_assert(sizeof(LogprobEntry) == 8);

static __device__ __forceinline__ LsePair lse_merge(LsePair a, LsePair b) {
    if (a.sum_e == 0.f) return b;
    if (b.sum_e == 0.f) return a;
    const float m = fmaxf(a.max_v, b.max_v);
    return {m, a.sum_e * __expf(a.max_v - m) + b.sum_e * __expf(b.max_v - m)};
}

static __global__ void tp_logsumexp_pass1(const float *__restrict__ logits, int vocab_cnt,
                                          LsePair *__restrict__ partials) {
    const int tid = threadIdx.x;
    LsePair acc = {-INFINITY, 0.f};
    for (int idx = blockIdx.x * 256 + tid; idx < vocab_cnt; idx += 256 * 256) {
        const float v = logits[idx];
        acc = lse_merge(acc, {v, 1.f});
    }
#pragma unroll
    for (int step = 16; step; step /= 2) {
        LsePair o = {__shfl_xor(acc.max_v, step, 32), __shfl_xor(acc.sum_e, step, 32)};
        acc = lse_merge(acc, o);
    }
    __shared__ LsePair sv[8];
    if (!(tid & 31)) sv[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        acc = tid < 8 ? sv[tid] : LsePair{-INFINITY, 0.f};
#pragma unroll
        for (int step = 4; step; step /= 2) {
            LsePair o = {__shfl_xor(acc.max_v, step, 32), __shfl_xor(acc.sum_e, step, 32)};
            acc = lse_merge(acc, o);
        }
        if (!tid) partials[blockIdx.x] = acc;
    }
}

static __global__ void tp_logsumexp_pass2(const LsePair *__restrict__ partials, LsePair *__restrict__ out) {
    const int tid = threadIdx.x;
    LsePair acc = partials[tid];
#pragma unroll
    for (int step = 16; step; step /= 2) {
        LsePair o = {__shfl_xor(acc.max_v, step, 32), __shfl_xor(acc.sum_e, step, 32)};
        acc = lse_merge(acc, o);
    }
    __shared__ LsePair sv[8];
    if (!(tid & 31)) sv[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        acc = tid < 8 ? sv[tid] : LsePair{-INFINITY, 0.f};
#pragma unroll
        for (int step = 4; step; step /= 2) {
            LsePair o = {__shfl_xor(acc.max_v, step, 32), __shfl_xor(acc.sum_e, step, 32)};
            acc = lse_merge(acc, o);
        }
        if (!tid) out[0] = acc;
    }
}

} // namespace engine::nemochonk::hip
