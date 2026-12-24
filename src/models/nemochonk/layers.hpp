#pragma once

#include "latent.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

namespace engine::nemochonk {

constexpr int layers_count = 40;
constexpr int hc_streams = 3;
constexpr int ssm_heads = 24, ssm_state = 128, ssm_vdim = 64, ssm_inner = ssm_heads * ssm_vdim;
constexpr int ssm_householder = 3, ssm_conv = 4;
constexpr int ssm_channels = ssm_heads * (ssm_state + ssm_householder * (ssm_state + ssm_vdim));
constexpr int attn_heads = 16, attn_kv_heads = 1, attn_head_dim = 256;
constexpr int idx_heads = 4, idx_dim = 128, idx_top_k = 2048;
constexpr int dense_ffn_dim = 12288;
constexpr float rms_eps = 1e-5f, ln_eps = 1e-6f;

constexpr bool is_attention_layer(int il) {
    return il == 3 || il == 7 || il == 12 || il == 17 ||
           il == 22 || il == 27 || il == 32 || il == 36;
}

constexpr bool is_dense_ffn_layer(int il) {
    return il == 0 || il == 1 || il == 38 || il == 39;
}

constexpr bool is_no_ffn_layer(int il) {
    return il == 2 || il == 6 || il == 11 || il == 16 ||
           il == 21 || il == 26 || il == 31 || il == 35;
}

constexpr bool is_moe_layer(int il) {
    return il >= 0 && il < layers_count && !is_dense_ffn_layer(il) && !is_no_ffn_layer(il);
}

inline float bf16_to_f32(std::uint16_t bits) {
    return std::bit_cast<float>(std::uint32_t(bits) << 16);
}

inline float silu(float x) {
    return x / (1.f + std::exp(-x));
}

template<int N>
inline std::array<float, N> rms_norm(std::span<const float, N> x,
                                     std::span<const float, N> w, float eps = rms_eps) {
    double sum = 0;
    for (float v : x) sum += double(v) * double(v);
    const float scale = 1.f / std::sqrt(float(sum / N) + eps);
    std::array<float, N> out;
    for (int i = 0; i < N; ++i) out[i] = x[i] * scale * w[i];
    return out;
}

template<int N>
inline std::array<float, N> layer_norm(std::span<const float, N> x,
                                       std::span<const float, N> w,
                                       std::span<const float, N> b, float eps = ln_eps) {
    double mean = 0;
    for (float v : x) mean += v;
    mean /= N;
    double var = 0;
    for (float v : x) {
        const double d = v - mean;
        var += d * d;
    }
    const float scale = 1.f / std::sqrt(float(var / N) + eps);
    std::array<float, N> out;
    for (int i = 0; i < N; ++i) out[i] = float(x[i] - mean) * scale * w[i] + b[i];
    return out;
}

// 3-stream static hyper-connections: streams[d * 3 + s].
using Streams = std::array<float, embedding * hc_streams>;

inline std::array<float, embedding> hc_read(const Streams &streams,
                                            std::span<const float, hc_streams> weights,
                                            std::span<const float, embedding> norm) {
    std::array<float, embedding> sum;
    for (int d = 0; d < embedding; ++d) {
        const float *s = &streams[d * hc_streams];
        sum[d] = weights[0] * s[0] + weights[1] * s[1] + weights[2] * s[2];
    }
    return rms_norm<embedding>(sum, norm);
}

inline void hc_write(Streams &streams,
                     std::span<const std::uint16_t, hc_streams * hc_streams> mix_bf16,
                     std::span<const float, hc_streams> weights,
                     std::span<const float, embedding> update) {
    float m[hc_streams][hc_streams];
    for (int r = 0; r < hc_streams; ++r)
        for (int c = 0; c < hc_streams; ++c)
            m[r][c] = bf16_to_f32(mix_bf16[r * hc_streams + c]);
    for (int d = 0; d < embedding; ++d) {
        float *s = &streams[d * hc_streams];
        const float s0 = s[0], s1 = s[1], s2 = s[2], u = update[d];
        for (int r = 0; r < hc_streams; ++r)
            s[r] = m[r][0] * s0 + m[r][1] * s1 + m[r][2] * s2 + weights[r] * u;
    }
}

inline std::array<float, embedding> dense_ffn(
        std::span<const Q8Block, dense_ffn_dim * embedding / 32> up,
        std::span<const Q8Block, embedding * dense_ffn_dim / 32> down,
        std::span<const float, embedding> x) {
    auto hidden = project_latent<embedding, dense_ffn_dim>(up, x);
    for (float &v : hidden) v = activate(v);
    return project_latent<dense_ffn_dim, embedding>(down, hidden);
}

// Per-layer recurrent state for 3-Householder Gated DeltaNet (v=64, no padding needed).
struct SsmState {
    std::vector<float> conv_buf = std::vector<float>((ssm_conv - 1) * ssm_channels, 0.f);
    // [head][col_v=64][row_k=128]
    std::vector<float> state = std::vector<float>(ssm_heads * ssm_vdim * ssm_state, 0.f);
};

// One token of 3-Householder Gated DeltaNet (matching nemochonk.cpp build_gdp).
inline std::array<float, ssm_inner> gdp_core(
        SsmState &st,
        std::span<const float, ssm_channels> qkv,
        std::span<const float, ssm_conv * ssm_channels> conv_w,
        std::span<const float, ssm_heads> alpha,
        std::span<const float, ssm_heads> dt_bias,
        std::span<const float, ssm_heads> ssm_a,
        std::span<const float, ssm_heads * ssm_householder> beta_raw,
        std::span<const float, ssm_inner> gate_raw,
        std::span<const float, ssm_inner> ssm_norm) {
    // Depthwise causal conv1d (width 4) + SiLU.
    std::vector<float> mixed(ssm_channels);
    for (int c = 0; c < ssm_channels; ++c) {
        const float *w = &conv_w[c * ssm_conv];
        float acc = st.conv_buf[0 * ssm_channels + c] * w[0] +
                    st.conv_buf[1 * ssm_channels + c] * w[1] +
                    st.conv_buf[2 * ssm_channels + c] * w[2] +
                    qkv[c] * w[3];
        st.conv_buf[0 * ssm_channels + c] = st.conv_buf[1 * ssm_channels + c];
        st.conv_buf[1 * ssm_channels + c] = st.conv_buf[2 * ssm_channels + c];
        st.conv_buf[2 * ssm_channels + c] = qkv[c];
        mixed[c] = silu(acc);
    }

    auto l2_norm = [](const float *src, float *dst) {
        double sum = 0;
        for (int i = 0; i < ssm_state; ++i) sum += double(src[i]) * double(src[i]);
        const float inv = 1.f / std::sqrt(float(sum) + 1e-6f);
        for (int i = 0; i < ssm_state; ++i) dst[i] = src[i] * inv;
    };

    constexpr float q_scale = 0x1.6a09e6p-4f; // 1 / sqrt(128)
    std::array<float, ssm_inner> out{};
    for (int h = 0; h < ssm_heads; ++h) {
        float q[ssm_state];
        l2_norm(&mixed[h * ssm_state], q);
        const float a_in = alpha[h] + dt_bias[h];
        const float sp = a_in > 20.f ? a_in : std::log1p(std::exp(a_in));
        const float decay0 = std::exp(sp * ssm_a[h]);

        for (int m = 0; m < ssm_householder; ++m) {
            float k[ssm_state];
            const int k_off = ssm_heads * ssm_state + (m * ssm_heads + h) * ssm_state;
            const int v_off = ssm_heads * ssm_state * (1 + ssm_householder) + (m * ssm_heads + h) * ssm_vdim;
            l2_norm(&mixed[k_off], k);
            const float beta = 1.f / (1.f + std::exp(-beta_raw[m * ssm_heads + h]));
            const float decay = m == 0 ? decay0 : 1.f;

            for (int col = 0; col < ssm_vdim; ++col) {
                float *s = &st.state[(h * ssm_vdim + col) * ssm_state];
                float proj = 0;
                for (int r = 0; r < ssm_state; ++r) proj += s[r] * k[r];
                const float delta = (mixed[v_off + col] - decay * proj) * beta;
                float y = 0;
                for (int r = 0; r < ssm_state; ++r) {
                    s[r] = decay * s[r] + k[r] * delta;
                    if (m == ssm_householder - 1) y += s[r] * q[r];
                }
                if (m == ssm_householder - 1) out[h * ssm_vdim + col] = y * q_scale;
            }
        }
        // Output gate * SiLU + per-head RMSNorm + ssm_norm.
        double sq = 0;
        for (int col = 0; col < ssm_vdim; ++col) {
            const int idx = h * ssm_vdim + col;
            out[idx] *= silu(gate_raw[idx]);
            sq += double(out[idx]) * double(out[idx]);
        }
        const float inv = 1.f / std::sqrt(float(sq / ssm_vdim) + rms_eps);
        for (int col = 0; col < ssm_vdim; ++col) {
            const int idx = h * ssm_vdim + col;
            out[idx] = out[idx] * inv * ssm_norm[idx];
        }
    }
    return out;
}

// Lightning Indexer scoring + top-k selection for one token at position pos (0-based).
inline std::vector<int> lightning_top_k(
        std::span<const float, idx_heads * idx_dim> q,
        std::span<const float, idx_heads> proj_w,
        const std::vector<std::array<float, idx_dim>> &k_cache,
        int pos, int top_k = idx_top_k) {
    const int n_kv = pos + 1;
    std::vector<int> ids(n_kv);
    std::iota(ids.begin(), ids.end(), 0);
    if (n_kv <= top_k) return ids;

    const float scale = 1.f / std::sqrt(float(idx_dim * idx_heads));
    std::vector<float> scores(n_kv, 0.f);
    for (int ik = 0; ik < n_kv; ++ik) {
        float s = 0;
        for (int h = 0; h < idx_heads; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_dim; ++d) dot += q[h * idx_dim + d] * k_cache[ik][d];
            s += std::max(dot, 0.f) * (proj_w[h] * scale);
        }
        scores[ik] = s;
    }
    std::partial_sort(ids.begin(), ids.begin() + top_k, ids.end(), [&](int a, int b) {
        return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    });
    ids.resize(top_k);
    return ids;
}

// NoPE MQA attention over selected KV indices (16 Q heads, 1 KV head, d=256).
inline std::array<float, attn_heads * attn_head_dim> mqa_attend(
        std::span<const float, attn_heads * attn_head_dim> q,
        const std::vector<std::array<float, attn_head_dim>> &k_cache,
        const std::vector<std::array<float, attn_head_dim>> &v_cache,
        std::span<const int> selected) {
    constexpr float scale = 1.f / 16.f; // 1 / sqrt(256)
    std::array<float, attn_heads * attn_head_dim> out{};
    std::vector<float> logits(selected.size());
    for (int h = 0; h < attn_heads; ++h) {
        float peak = -INFINITY;
        for (size_t i = 0; i < selected.size(); ++i) {
            const auto &k = k_cache[selected[i]];
            float dot = 0;
            for (int d = 0; d < attn_head_dim; ++d) dot += q[h * attn_head_dim + d] * k[d];
            logits[i] = dot * scale;
            peak = std::max(peak, logits[i]);
        }
        float den = 0;
        for (float &v : logits) {
            v = std::exp(v - peak);
            den += v;
        }
        const float inv = 1.f / den;
        for (size_t i = 0; i < selected.size(); ++i) {
            const float w = logits[i] * inv;
            const auto &v = v_cache[selected[i]];
            for (int d = 0; d < attn_head_dim; ++d) out[h * attn_head_dim + d] += w * v[d];
        }
    }
    return out;
}

} // namespace engine::nemochonk
