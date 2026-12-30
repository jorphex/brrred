#pragma once

#include "models/nemochonk/hip/engine.hpp"
#include "models/nemochonk/hip/tp_kernels.cuh"

namespace engine::nemochonk::hip {

// Balanced 3 / 2 / 3 ownership of the 8 MQA attention layers (keeps GPU 1 VRAM lowest).
constexpr int tp_attn_owner(int il) {
    if (il == 3 || il == 17 || il == 32) return 0;
    if (il == 7 || il == 22) return 1;
    return 2; // 12, 27, 36
}

struct TpScratch {
    Buffer<float> streams{size_t(tp_max_batch) * n_streams * n_embd};
    Buffer<float> norm_x{size_t(tp_max_batch) * n_embd};
    Buffer<float> shortcut_x{size_t(tp_max_batch) * n_embd};
    Buffer<float> partial[4]{
        Buffer<float>{size_t(tp_max_batch) * n_embd},
        Buffer<float>{size_t(tp_max_batch) * n_embd},
        Buffer<float>{size_t(tp_max_batch) * n_embd},
        Buffer<float>{size_t(tp_max_batch) * n_embd},
    };
    Buffer<_Float16> partial_h[4]{
        Buffer<_Float16>{size_t(tp_max_batch) * n_embd},
        Buffer<_Float16>{size_t(tp_max_batch) * n_embd},
        Buffer<_Float16>{size_t(tp_max_batch) * n_embd},
        Buffer<_Float16>{size_t(tp_max_batch) * n_embd},
    };
    Buffer<Activation> partial_q[4]{
        Buffer<Activation>{size_t(tp_max_batch) * (n_embd / 32)},
        Buffer<Activation>{size_t(tp_max_batch) * (n_embd / 32)},
        Buffer<Activation>{size_t(tp_max_batch) * (n_embd / 32)},
        Buffer<Activation>{size_t(tp_max_batch) * (n_embd / 32)},
    };
    Buffer<Activation> reduced_q[4]{
        Buffer<Activation>{size_t(tp_max_batch) * ((n_embd / 32 + 2) / 3)},
        Buffer<Activation>{size_t(tp_max_batch) * ((n_embd / 32 + 2) / 3)},
        Buffer<Activation>{size_t(tp_max_batch) * ((n_embd / 32 + 2) / 3)},
        Buffer<Activation>{size_t(tp_max_batch) * ((n_embd / 32 + 2) / 3)},
    };
    Buffer<Activation> peer_qa{size_t(tp_max_batch) * (n_embd / 32)};
    Buffer<Activation> peer_qb{size_t(tp_max_batch) * (n_embd / 32)};
    Buffer<_Float16> peer_a{size_t(tp_max_batch) * n_embd};
    Buffer<_Float16> peer_b{size_t(tp_max_batch) * n_embd};
    Buffer<float> branch_out{size_t(tp_max_batch) * n_embd};
    Buffer<float> ffn_out{size_t(tp_max_batch) * n_embd};
    Buffer<_Float16> ffn_out_h{size_t(3) * n_embd};
    Buffer<Activation> act_embd{size_t(tp_max_batch) * (n_embd / 32)};
    Buffer<Activation> act_shortcut{size_t(tp_max_batch) * (n_embd / 32)};
    Buffer<Activation> act_inner{size_t(tp_max_batch) * (tp_dense_inner / 32)};
    Buffer<float> dense_mid{size_t(tp_max_batch) * tp_dense_inner};

    // Local TP=3 SSM scratch (1/3 width; fused [q, k, v, gate, alpha, beta, pad] projection)
    Buffer<float> ssm_proj{size_t(tp_max_batch) * tp_ssm_proj_dim};
    Buffer<float> ssm_mixed{size_t(tp_max_batch) * tp_ssm_channels};
    Buffer<float> ssm_core{size_t(tp_max_batch) * tp_ssm_inner};

    // Attention + Indexer scratch (used only on layers owned by this GPU)
    Buffer<float> attn_q{size_t(tp_max_batch) * attn_heads * attn_head_dim};
    Buffer<float> attn_k{size_t(tp_max_batch) * attn_head_dim};
    Buffer<float> attn_v{size_t(tp_max_batch) * attn_head_dim};
    Buffer<float> idx_k_raw{size_t(tp_max_batch) * idx_dim};
    Buffer<float> idx_q{size_t(tp_max_batch) * idx_heads * idx_dim};
    Buffer<float> idx_w{size_t(tp_max_batch) * idx_heads};
    // Sized to 576 * max_context (604 MB): holds 512-row sparse indexer chunks AND full 2048-tok MQA flash scratch (554 MB).
    Buffer<float> idx_scores{size_t(576) * max_context};
    Buffer<int> idx_selected{size_t(tp_max_batch) * idx_top_k};

    // EP=3 MoE scratch (moe_mid only used by n<=3 decode; prefill fuses up+pack into moe_mid_q)
    Buffer<float> moe_logits{size_t(tp_max_batch) * n_experts};
    Buffer<int> moe_ids{size_t(tp_max_batch) * n_active};
    Buffer<float> moe_weights{size_t(tp_max_batch) * n_active};
    Buffer<int> moe_counts{n_experts};
    Buffer<int> moe_members{size_t(256) * tp_max_batch};
    Buffer<float> moe_latent_in{size_t(tp_max_batch) * moe_latent};
    Buffer<Activation> moe_latent_q{size_t(tp_max_batch) * (moe_latent / 32)};
    Buffer<float> moe_mid{size_t(3) * n_active * moe_inner};
    Buffer<Activation> moe_mid_q{size_t(tp_max_batch) * n_active * (moe_inner / 32)};
    Buffer<float> moe_down{size_t(tp_max_batch) * n_active * moe_latent};
    Buffer<float> moe_sum{size_t(tp_max_batch) * moe_latent};
    Buffer<float> moe_routed_out{size_t(tp_max_batch) * n_embd};
    Buffer<float> lora_mid{size_t(tp_max_batch) * max_lora_rank};
};

struct TpSsmWeights {
    Buffer<Weight> w_proj{size_t(tp_ssm_proj_dim) * (n_embd / 32)};
    Buffer<Weight> wo{size_t(n_embd) * (tp_ssm_inner / 32)};
    Buffer<float> ssm_conv1d{size_t(tp_ssm_channels) * ssm_d_conv};
    Buffer<float> ssm_a{tp_ssm_heads}, ssm_dt_b{tp_ssm_heads}, ssm_norm{tp_ssm_inner};

    Buffer<float> conv_buf{size_t(ssm_d_conv - 1) * tp_ssm_channels};
    Buffer<float> state{size_t(tp_ssm_heads) * ssm_v_dim * ssm_d_state};
    Buffer<float> snap_conv{size_t(2) * (ssm_d_conv - 1) * tp_ssm_channels};
    Buffer<float> snap_state{size_t(2) * tp_ssm_heads * ssm_v_dim * ssm_d_state};
    Buffer<float> anchor_conv{size_t(ssm_d_conv - 1) * tp_ssm_channels};
    Buffer<float> anchor_state{size_t(tp_ssm_heads) * ssm_v_dim * ssm_d_state};
};

struct TpDenseWeights {
    Buffer<Weight> up{size_t(tp_dense_inner) * (n_embd / 32)};
    Buffer<Weight> down{size_t(n_embd) * (tp_dense_inner / 32)};
};

struct TpMoeWeights {
    Buffer<float> hc_moe_read{n_streams};
    Buffer<float> pre_exp_norm{n_embd};
    Buffer<float> gate_inp{size_t(n_experts) * n_embd};
    Buffer<float> exp_probs_b{n_experts};
    Buffer<Weight> latent_down{size_t(moe_latent) * (n_embd / 32)};
    Buffer<Weight> latent_up{size_t(n_embd) * (moe_latent / 32)};
    Buffer<float> routed_norm{moe_latent};
    Buffer<MXFP4> up_exps;
    Buffer<MXFP4> down_exps;
    Buffer<Weight> up_shexp{size_t(moe_inner) * (n_embd / 32)};     // full for zero-AR prefill; decode reads TP=3 row slice
    Buffer<Weight> down_shexp{size_t(n_embd) * (moe_inner / 32)};   // full for zero-AR prefill
    Buffer<Weight> down_shexp_tp;                                   // TP=3 col shard (1408/1344/1344) for fast decode

    explicit TpMoeWeights(int rank, int ec)
        : up_exps(size_t(ec) * moe_inner * (moe_latent / 32)),
          down_exps(size_t(ec) * moe_latent * (moe_inner / 32)),
          down_shexp_tp(size_t(n_embd) * (tp_shexp_cnt[rank] / 32)) {}
};

struct TpBlock {
    int rank = 0;
    int layer = 0;
    int attn_owner = -1;
    int ep_s = 0, ep_c = 0;
    Buffer<float> hc_attn_read{n_streams}, hc_attn_write{n_streams};
    Buffer<uint16_t> hc_attn_mix{n_streams * n_streams};
    Buffer<float> attn_norm{n_embd};

    std::unique_ptr<TpSsmWeights> ssm;
    std::unique_ptr<AttnWeights> attn;

    std::unique_ptr<Buffer<float>> hc_ffn_read, hc_ffn_write, ffn_norm;
    std::unique_ptr<Buffer<uint16_t>> hc_ffn_mix;
    std::unique_ptr<TpDenseWeights> dense;
    std::unique_ptr<TpMoeWeights> moe;
    LoraStack lora_wq, lora_wk, lora_wv, lora_wo;
    LoraStack lora_up, lora_down, lora_latent_down, lora_latent_up;
    LoraStack lora_up_shexp, lora_down_shexp, lora_up_shexp_tp, lora_down_shexp_tp;
    LoraStack lora_ffn_in_res;
    const float *d_lora_gate = nullptr;

    void load(const Stream &s, Weights &w, int r, int il, int es, int ec,
              LoraSet *lora = nullptr, const float *lora_gate = nullptr) {
        d_lora_gate = lora_gate;
        rank = r;
        layer = il;
        ep_s = es;
        ep_c = ec;
        const std::string p = "blk." + std::to_string(il) + ".";
        w.upload(s, hc_attn_read, p + "hc_attn_read.weight", 0);
        w.upload(s, hc_attn_mix, p + "hc_attn_mix.weight", 30);
        w.upload(s, hc_attn_write, p + "hc_attn_write.weight", 0);
        w.upload(s, attn_norm, p + "attn_norm.weight", 0);

        constexpr size_t row_q8_embd = size_t(n_embd / 32) * sizeof(Weight);
        if (is_attn_layer(il)) {
            attn_owner = tp_attn_owner(il);
            if (attn_owner == rank) {
                attn = std::make_unique<AttnWeights>();
                w.upload(s, attn->wq, p + "attn_q.weight", 8);
                w.upload(s, attn->wk, p + "attn_k.weight", 8);
                w.upload(s, attn->wv, p + "attn_v.weight", 8);
                w.upload(s, attn->wo, p + "attn_output.weight", 8);
                w.upload(s, attn->idx_k, p + "indexer.attn_k.weight", 8);
                w.upload(s, attn->idx_q_b, p + "indexer.attn_q_b.weight", 8);
                w.upload(s, attn->idx_proj, p + "indexer.proj.weight", 30);
                w.upload(s, attn->idx_k_norm, p + "indexer.k_norm.weight", 0);
                w.upload(s, attn->idx_k_norm_b, p + "indexer.k_norm.bias", 0);
                w.upload(s, attn->idx_q_norm, p + "indexer.q_norm.weight", 0);
                w.upload(s, attn->idx_q_norm_b, p + "indexer.q_norm.bias", 0);
                if (lora) {
                    lora_wq = lora->load_stack(s, p + "attn_q.weight", n_embd, attn_heads * attn_head_dim);
                    lora_wk = lora->load_stack(s, p + "attn_k.weight", n_embd, attn_head_dim);
                    lora_wv = lora->load_stack(s, p + "attn_v.weight", n_embd, attn_head_dim);
                    lora_wo = lora->load_stack(s, p + "attn_output.weight", attn_heads * attn_head_dim, n_embd);
                }
            }
        } else {
            ssm = std::make_unique<TpSsmWeights>();
            const size_t h_off = size_t(rank) * tp_ssm_heads;
            constexpr size_t q_bytes = size_t(tp_ssm_heads) * ssm_d_state * row_q8_embd;
            constexpr size_t k_bytes = size_t(tp_ssm_heads) * ssm_d_state * ssm_r * row_q8_embd;
            constexpr size_t v_bytes = size_t(tp_ssm_heads) * ssm_v_dim * ssm_r * row_q8_embd;
            constexpr size_t g_bytes = size_t(tp_ssm_inner) * row_q8_embd;
            constexpr size_t a_bytes = size_t(tp_ssm_heads) * row_q8_embd;
            engine::hip::check(hipMemsetAsync(ssm->w_proj.data() + size_t(tp_ssm_proj_raw) * (n_embd / 32), 0,
                                              size_t(tp_ssm_proj_dim - tp_ssm_proj_raw) * row_q8_embd, s.get()));
            w.upload_range(s, ssm->w_proj, p + "attn_q.weight", 8,
                           h_off * ssm_d_state * row_q8_embd, q_bytes, 0);
            w.upload_strided(s, ssm->w_proj, p + "attn_k.weight", 8, ssm_r,
                             size_t(ssm_heads) * ssm_d_state * row_q8_embd,
                             h_off * ssm_d_state * row_q8_embd, tp_ssm_heads * ssm_d_state * row_q8_embd, 0, q_bytes);
            w.upload_strided(s, ssm->w_proj, p + "attn_v.weight", 8, ssm_r,
                             size_t(ssm_heads) * ssm_v_dim * row_q8_embd,
                             h_off * ssm_v_dim * row_q8_embd, tp_ssm_heads * ssm_v_dim * row_q8_embd, 0, q_bytes + k_bytes);
            w.upload_range(s, ssm->w_proj, p + "attn_gate.weight", 8,
                           h_off * ssm_v_dim * row_q8_embd, g_bytes, q_bytes + k_bytes + v_bytes);
            w.upload_range(s, ssm->w_proj, p + "ssm_alpha.weight", 8,
                           h_off * row_q8_embd, a_bytes, q_bytes + k_bytes + v_bytes + g_bytes);
            w.upload_strided(s, ssm->w_proj, p + "ssm_beta.weight", 8, ssm_r,
                             size_t(ssm_heads) * row_q8_embd,
                             h_off * row_q8_embd, tp_ssm_heads * row_q8_embd, 0,
                             q_bytes + k_bytes + v_bytes + g_bytes + a_bytes);
            w.upload_strided(s, ssm->wo, p + "attn_output.weight", 8, n_embd,
                             size_t(ssm_inner / 32) * sizeof(Weight),
                             size_t(rank) * (tp_ssm_inner / 32) * sizeof(Weight),
                             size_t(tp_ssm_inner / 32) * sizeof(Weight));
            // Pack conv1d [q(1024), k(3*1024), v(3*512)] * 4 floats
            constexpr size_t c4 = ssm_d_conv * sizeof(float);
            constexpr size_t full_q = size_t(ssm_heads) * ssm_d_state * c4;
            constexpr size_t full_k = size_t(ssm_r) * ssm_heads * ssm_d_state * c4;
            constexpr size_t loc_q = size_t(tp_ssm_heads) * ssm_d_state * c4;
            constexpr size_t loc_k = size_t(ssm_r) * tp_ssm_heads * ssm_d_state * c4;
            w.upload_range(s, ssm->ssm_conv1d, p + "ssm_conv1d.weight", 0,
                           h_off * ssm_d_state * c4, loc_q, 0);
            w.upload_strided(s, ssm->ssm_conv1d, p + "ssm_conv1d.weight", 0, ssm_r,
                             size_t(ssm_heads) * ssm_d_state * c4,
                             h_off * ssm_d_state * c4, tp_ssm_heads * ssm_d_state * c4, full_q, loc_q);
            w.upload_strided(s, ssm->ssm_conv1d, p + "ssm_conv1d.weight", 0, ssm_r,
                             size_t(ssm_heads) * ssm_v_dim * c4,
                             h_off * ssm_v_dim * c4, tp_ssm_heads * ssm_v_dim * c4, full_q + full_k, loc_q + loc_k);
            w.upload_range(s, ssm->ssm_a, p + "ssm_a.weight", 0, h_off * sizeof(float), tp_ssm_heads * sizeof(float));
            w.upload_range(s, ssm->ssm_dt_b, p + "ssm_dt.bias", 0, h_off * sizeof(float), tp_ssm_heads * sizeof(float));
            w.upload_range(s, ssm->ssm_norm, p + "ssm_norm.weight", 0,
                           h_off * ssm_v_dim * sizeof(float), tp_ssm_inner * sizeof(float));
            if (lora) {
                lora_wo = lora->load_stack(s, p + "attn_output.weight", ssm_inner, n_embd,
                                           rank * tp_ssm_inner, tp_ssm_inner, 0, n_embd);
            }
            reset(s);
        }

        if (is_no_ffn_layer(il)) return;
        hc_ffn_read = std::make_unique<Buffer<float>>(n_streams);
        hc_ffn_mix = std::make_unique<Buffer<uint16_t>>(n_streams * n_streams);
        hc_ffn_write = std::make_unique<Buffer<float>>(n_streams);
        ffn_norm = std::make_unique<Buffer<float>>(n_embd);
        w.upload(s, *hc_ffn_read, p + "hc_ffn_read.weight", 0);
        w.upload(s, *hc_ffn_mix, p + "hc_ffn_mix.weight", 30);
        w.upload(s, *hc_ffn_write, p + "hc_ffn_write.weight", 0);
        w.upload(s, *ffn_norm, p + "ffn_norm.weight", 0);

        if (is_dense_layer(il)) {
            dense = std::make_unique<TpDenseWeights>();
            w.upload_range(s, dense->up, p + "ffn_up.weight", 8,
                           size_t(rank) * tp_dense_inner * row_q8_embd, tp_dense_inner * row_q8_embd);
            w.upload_strided(s, dense->down, p + "ffn_down.weight", 8, n_embd,
                             size_t(dense_inner / 32) * sizeof(Weight),
                             size_t(rank) * (tp_dense_inner / 32) * sizeof(Weight),
                             size_t(tp_dense_inner / 32) * sizeof(Weight));
            if (lora) {
                lora_up = lora->load_stack(s, p + "ffn_up.weight", n_embd, dense_inner,
                                           0, n_embd, rank * tp_dense_inner, tp_dense_inner);
                lora_down = lora->load_stack(s, p + "ffn_down.weight", dense_inner, n_embd,
                                             rank * tp_dense_inner, tp_dense_inner, 0, n_embd);
                if (rank == 0) lora_ffn_in_res = lora->load_stack(s, p + "ffn_in_res.weight", n_embd, n_embd);
            }
        } else {
            moe = std::make_unique<TpMoeWeights>(rank, ep_c);
            w.upload(s, moe->hc_moe_read, p + "hc_moe_read.weight", 0);
            w.upload(s, moe->pre_exp_norm, p + "ffn_pre_exp_norm.weight", 0);
            w.upload(s, moe->gate_inp, p + "ffn_gate_inp.weight", 0);
            w.upload(s, moe->exp_probs_b, p + "exp_probs_b.bias", 0);
            w.upload(s, moe->latent_down, p + "ffn_latent_down.weight", 8);
            w.upload(s, moe->latent_up, p + "ffn_latent_up.weight", 8);
            w.upload(s, moe->routed_norm, p + "ffn_routed_norm.weight", 0);
            constexpr size_t up_exp_bytes = size_t(moe_inner) * (moe_latent / 32) * sizeof(MXFP4);
            constexpr size_t dn_exp_bytes = size_t(moe_latent) * (moe_inner / 32) * sizeof(MXFP4);
            w.upload_range(s, moe->up_exps, p + "ffn_up_exps.weight", 39,
                           size_t(ep_s) * up_exp_bytes, size_t(ep_c) * up_exp_bytes);
            w.upload_range(s, moe->down_exps, p + "ffn_down_exps.weight", 39,
                           size_t(ep_s) * dn_exp_bytes, size_t(ep_c) * dn_exp_bytes);
            const int sh_off = tp_shexp_off[rank], sh_cnt = tp_shexp_cnt[rank];
            w.upload(s, moe->up_shexp, p + "ffn_up_shexp.weight", 8);
            w.upload(s, moe->down_shexp, p + "ffn_down_shexp.weight", 8);
            w.upload_strided(s, moe->down_shexp_tp, p + "ffn_down_shexp.weight", 8, n_embd,
                             size_t(moe_inner / 32) * sizeof(Weight),
                             size_t(sh_off / 32) * sizeof(Weight),
                             size_t(sh_cnt / 32) * sizeof(Weight));
            if (lora) {
                lora_latent_down = lora->load_stack(s, p + "ffn_latent_down.weight", n_embd, moe_latent);
                lora_latent_up = lora->load_stack(s, p + "ffn_latent_up.weight", moe_latent, n_embd);
                lora_up_shexp = lora->load_stack(s, p + "ffn_up_shexp.weight", n_embd, moe_inner);
                lora_down_shexp = lora->load_stack(s, p + "ffn_down_shexp.weight", moe_inner, n_embd);
                lora_up_shexp_tp = lora->load_stack(s, p + "ffn_up_shexp.weight", n_embd, moe_inner,
                                                    0, n_embd, sh_off, sh_cnt);
                lora_down_shexp_tp = lora->load_stack(s, p + "ffn_down_shexp.weight", moe_inner, n_embd,
                                                      sh_off, sh_cnt, 0, n_embd);
                if (rank == 0) lora_ffn_in_res = lora->load_stack(s, p + "ffn_in_res.weight", n_embd, n_embd);
            }
        }
    }

    void reset(const Stream &s) {
        if (ssm) {
            engine::hip::check(hipMemsetAsync(ssm->conv_buf.data(), 0, ssm->conv_buf.size() * sizeof(float), s.get()));
            engine::hip::check(hipMemsetAsync(ssm->state.data(), 0, ssm->state.size() * sizeof(float), s.get()));
        }
    }
    void rollback_to(const Stream &s, int slot) {
        if (!ssm) return;
        const size_t cb = size_t(ssm_d_conv - 1) * tp_ssm_channels;
        const size_t sb = size_t(tp_ssm_heads) * ssm_v_dim * ssm_d_state;
        engine::hip::check(hipMemcpyAsync(ssm->conv_buf.data(), ssm->snap_conv.data() + size_t(slot) * cb,
                                          cb * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
        engine::hip::check(hipMemcpyAsync(ssm->state.data(), ssm->snap_state.data() + size_t(slot) * sb,
                                          sb * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
    }
    void save_anchor(const Stream &s) {
        if (!ssm) return;
        engine::hip::check(hipMemcpyAsync(ssm->anchor_conv.data(), ssm->conv_buf.data(),
                                          ssm->conv_buf.size() * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
        engine::hip::check(hipMemcpyAsync(ssm->anchor_state.data(), ssm->state.data(),
                                          ssm->state.size() * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
    }
    void restore_anchor(const Stream &s) {
        if (!ssm) return;
        engine::hip::check(hipMemcpyAsync(ssm->conv_buf.data(), ssm->anchor_conv.data(),
                                          ssm->conv_buf.size() * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
        engine::hip::check(hipMemcpyAsync(ssm->state.data(), ssm->anchor_state.data(),
                                          ssm->state.size() * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
    }
    void capture_ssm(const Stream &s, float *conv_dst, float *state_dst, bool from_anchor) const {
        if (!ssm) return;
        const auto &cb = from_anchor ? ssm->anchor_conv : ssm->conv_buf;
        const auto &sb = from_anchor ? ssm->anchor_state : ssm->state;
        engine::hip::check(hipMemcpyAsync(conv_dst, cb.data(), cb.size() * sizeof(float), hipMemcpyDeviceToHost, s.get()));
        engine::hip::check(hipMemcpyAsync(state_dst, sb.data(), sb.size() * sizeof(float), hipMemcpyDeviceToHost, s.get()));
    }
    void restore_ssm(const Stream &s, const float *conv_src, const float *state_src, bool to_anchor) {
        if (!ssm) return;
        engine::hip::check(hipMemcpyAsync(ssm->conv_buf.data(), conv_src, ssm->conv_buf.size() * sizeof(float), hipMemcpyHostToDevice, s.get()));
        engine::hip::check(hipMemcpyAsync(ssm->state.data(), state_src, ssm->state.size() * sizeof(float), hipMemcpyHostToDevice, s.get()));
        if (to_anchor) save_anchor(s);
    }
    void capture_kv(const Stream &s, int n_toks, _Float16 *dst) const {
        if (!attn) return;
        const size_t kv = size_t(n_toks) * attn_head_dim;
        const size_t ik = size_t(n_toks) * idx_dim;
        engine::hip::check(hipMemcpyAsync(dst, attn->k_cache.data(), kv * sizeof(_Float16), hipMemcpyDeviceToHost, s.get()));
        engine::hip::check(hipMemcpyAsync(dst + kv, attn->v_cache.data(), kv * sizeof(_Float16), hipMemcpyDeviceToHost, s.get()));
        engine::hip::check(hipMemcpyAsync(dst + 2 * kv, attn->idx_k_cache.data(), ik * sizeof(_Float16), hipMemcpyDeviceToHost, s.get()));
    }
    void restore_kv(const Stream &s, int n_toks, const _Float16 *src, int stride_toks = 0) {
        if (!attn) return;
        const int st = stride_toks ? stride_toks : n_toks;
        const size_t kv = size_t(n_toks) * attn_head_dim;
        const size_t ik = size_t(n_toks) * idx_dim;
        const size_t kv_s = size_t(st) * attn_head_dim;
        engine::hip::check(hipMemcpyAsync(attn->k_cache.data(), src, kv * sizeof(_Float16), hipMemcpyHostToDevice, s.get()));
        engine::hip::check(hipMemcpyAsync(attn->v_cache.data(), src + kv_s, kv * sizeof(_Float16), hipMemcpyHostToDevice, s.get()));
        engine::hip::check(hipMemcpyAsync(attn->idx_k_cache.data(), src + 2 * kv_s, ik * sizeof(_Float16), hipMemcpyHostToDevice, s.get()));
    }

    // Stage A: pre-attention norm + SSM partial or owned Attn output into sc.partial[slot] (or partial_h[slot] in FP16 decode).
    void forward_branch_local(hipStream_t s, TpScratch &sc, const Position *d_pos, int n, bool sparse, int slot,
                              int max_vis = 0, bool fp16_bar = false) const {
        if (moe) {
            tp_hc_read_norm_dual<<<n, 256, 0, s>>>(
                sc.streams.data(), hc_attn_read.data(), attn_norm.data(), sc.norm_x.data(), sc.act_embd.data(),
                moe->hc_moe_read.data(), moe->pre_exp_norm.data(), sc.shortcut_x.data(), sc.act_shortcut.data());
            engine::hip::check(hipGetLastError());
        } else {
            hc_read_norm<<<n, 256, 0, s>>>(sc.streams.data(), hc_attn_read.data(), attn_norm.data(),
                                           sc.norm_x.data(), sc.act_embd.data());
            engine::hip::check(hipGetLastError());
        }
        if (ssm) {
            run_q8<n_embd, tp_ssm_proj_dim>(s, ssm->w_proj.data(), sc.act_embd.data(), sc.ssm_proj.data(), n);
            if (n >= 4) {
                tp_gdp_conv_silu_prefill<<<dim3((tp_ssm_channels + 255) / 256, (n + 7) / 8), 256, 0, s>>>(
                    sc.ssm_proj.data(), ssm->ssm_conv1d.data(), ssm->conv_buf.data(), sc.ssm_mixed.data(), n);
                tp_gdp_conv_save<<<(tp_ssm_channels + 255) / 256, 256, 0, s>>>(
                    sc.ssm_proj.data(), ssm->conv_buf.data(), n);
            } else {
                tp_gdp_conv_silu<<<(tp_ssm_channels + 255) / 256, 256, 0, s>>>(
                    sc.ssm_proj.data(), ssm->ssm_conv1d.data(), ssm->conv_buf.data(),
                    (n == 2 || n == 3) ? ssm->snap_conv.data() : nullptr, sc.ssm_mixed.data(), n);
            }
            tp_gdp_l2_norm<<<dim3((1 + ssm_r) * tp_ssm_heads, n), 32, 0, s>>>(sc.ssm_mixed.data());
            tp_gdp_recur<<<dim3(16, tp_ssm_heads), dim3(32, 4), 0, s>>>(
                sc.ssm_mixed.data(), sc.ssm_proj.data(), ssm->ssm_dt_b.data(), ssm->ssm_a.data(),
                ssm->state.data(), (n == 2 || n == 3) ? ssm->snap_state.data() : nullptr, sc.ssm_core.data(), n);
            tp_gdp_gate_norm_pack<<<dim3(tp_ssm_heads, n), ssm_v_dim, 0, s>>>(
                sc.ssm_core.data(), sc.ssm_proj.data(), ssm->ssm_norm.data(), sc.act_inner.data());
            if (fp16_bar) {
                run_q8_f16<tp_ssm_inner, n_embd>(s, ssm->wo.data(), sc.act_inner.data(), sc.partial_h[slot].data(), n);
            } else {
                run_q8<tp_ssm_inner, n_embd>(s, ssm->wo.data(), sc.act_inner.data(), sc.partial[slot].data(), n);
                apply_lora_stack(s, lora_wo, sc.act_inner.data(), sc.lora_mid.data(), sc.partial[slot].data(), n, d_lora_gate);
            }
        } else if (attn) {
            run_q8<n_embd, attn_heads * attn_head_dim>(s, attn->wq.data(), sc.act_embd.data(), sc.attn_q.data(), n);
            apply_lora_stack(s, lora_wq, sc.act_embd.data(), sc.lora_mid.data(), sc.attn_q.data(), n, d_lora_gate);
            run_q8<n_embd, attn_head_dim>(s, attn->wk.data(), sc.act_embd.data(), sc.attn_k.data(), n);
            apply_lora_stack(s, lora_wk, sc.act_embd.data(), sc.lora_mid.data(), sc.attn_k.data(), n, d_lora_gate);
            run_q8<n_embd, attn_head_dim>(s, attn->wv.data(), sc.act_embd.data(), sc.attn_v.data(), n);
            apply_lora_stack(s, lora_wv, sc.act_embd.data(), sc.lora_mid.data(), sc.attn_v.data(), n, d_lora_gate);
            kv_append_f16<<<n, attn_head_dim, 0, s>>>(sc.attn_k.data(), sc.attn_v.data(), attn->k_cache.data(), attn->v_cache.data(), d_pos);
            run_q8<n_embd, idx_dim>(s, attn->idx_k.data(), sc.act_embd.data(), sc.idx_k_raw.data(), n);
            idx_k_ln_append<<<n, idx_dim, 0, s>>>(sc.idx_k_raw.data(), attn->idx_k_norm.data(), attn->idx_k_norm_b.data(), attn->idx_k_cache.data(), d_pos);
            if (sparse) {
                idx_q_ln_pack<<<n, 256, 0, s>>>(sc.norm_x.data(), attn->idx_q_norm.data(), attn->idx_q_norm_b.data(), sc.act_embd.data());
                run_q8<n_embd, idx_heads * idx_dim>(s, attn->idx_q_b.data(), sc.act_embd.data(), sc.idx_q.data(), n);
                idx_proj_weights<<<dim3(idx_heads, n), 256, 0, s>>>(sc.norm_x.data(), attn->idx_proj.data(), sc.idx_w.data());
                for (int t0 = 0; t0 < n; t0 += 512) {
                    const int m = (n - t0) < 512 ? (n - t0) : 512;
                    if (m % 64 == 0) {
                        const int k_blks = max_vis > 0 ? (max_vis + 63) / 64 : (max_context / 64);
                        idx_scores_wmma_4t<<<dim3(m / 64, k_blks), dim3(32, 4), 0, s>>>(
                            sc.idx_q.data(), sc.idx_w.data(), attn->idx_k_cache.data(), d_pos, sc.idx_scores.data(), t0);
                    } else if (m % 16 == 0) {
                        const int k_blks = max_vis > 0 ? (max_vis + 63) / 64 : (max_context / 64);
                        idx_scores_wmma<<<dim3(m / 16, k_blks), dim3(32, 4), 0, s>>>(
                            sc.idx_q.data(), sc.idx_w.data(), attn->idx_k_cache.data(), d_pos, sc.idx_scores.data(), t0);
                    } else {
                        idx_scores_batch<<<dim3(m, max_context / 64), 256, 0, s>>>(
                            sc.idx_q.data(), sc.idx_w.data(), attn->idx_k_cache.data(), d_pos, sc.idx_scores.data());
                    }
                    idx_select_top2048<<<m, 1024, 0, s>>>(sc.idx_scores.data(), d_pos, sc.idx_selected.data(), t0);
                }
            }
            mqa_flash_tiles<<<dim3(mqa_splits, n), 32, 0, s>>>(
                sc.attn_q.data(), attn->k_cache.data(), attn->v_cache.data(), sc.idx_selected.data(), d_pos, sc.idx_scores.data());
            mqa_flash_merge_pack<<<n * attn_heads, attn_head_dim, 0, s>>>(sc.idx_scores.data(), d_pos, sc.act_inner.data());
            if (fp16_bar) {
                run_q8_f16<attn_heads * attn_head_dim, n_embd>(s, attn->wo.data(), sc.act_inner.data(), sc.partial_h[slot].data(), n);
            } else {
                run_q8<attn_heads * attn_head_dim, n_embd>(s, attn->wo.data(), sc.act_inner.data(), sc.partial[slot].data(), n);
                apply_lora_stack(s, lora_wo, sc.act_inner.data(), sc.lora_mid.data(), sc.partial[slot].data(), n, d_lora_gate);
            }
        }
    }

    // Routed MoE only (depends strictly on pre-attention shortcut_x; overlaps with branch all-reduce!).
    void forward_moe_routed_local(hipStream_t s, TpScratch &sc, int n, int slot, bool fp16_bar = false) const {
        if (n % 16 == 0) {
            router_wmma<<<dim3(n_experts / 64, n / 16), dim3(32, 4), 0, s>>>(sc.shortcut_x.data(), moe->gate_inp.data(), sc.moe_logits.data());
        } else if (n == 1) {
            router_gemv_n<1><<<n_experts / 4, dim3(32, 4), 0, s>>>(sc.shortcut_x.data(), moe->gate_inp.data(), sc.moe_logits.data());
        } else if (n == 2) {
            router_gemv_n<2><<<n_experts / 4, dim3(32, 4), 0, s>>>(sc.shortcut_x.data(), moe->gate_inp.data(), sc.moe_logits.data());
        } else if (n == 3) {
            router_gemv_n<3><<<n_experts / 4, dim3(32, 4), 0, s>>>(sc.shortcut_x.data(), moe->gate_inp.data(), sc.moe_logits.data());
        } else {
            router_gemv<<<dim3(n_experts, n), 256, 0, s>>>(sc.shortcut_x.data(), moe->gate_inp.data(), sc.moe_logits.data());
        }
        route_top10<<<n, 32, 0, s>>>(sc.moe_logits.data(), moe->exp_probs_b.data(), sc.moe_ids.data(), sc.moe_weights.data());
        if (n % 128 == 0 && lora_latent_down.empty()) {
            tp_q8_wmma_i8_8t_pack<n_embd, moe_latent, false><<<dim3(moe_latent / 64, n / 128), dim3(32, 4), 0, s>>>(
                moe->latent_down.data(), sc.act_shortcut.data(), sc.moe_latent_q.data());
        } else {
            run_q8<n_embd, moe_latent>(s, moe->latent_down.data(), sc.act_shortcut.data(), sc.moe_latent_in.data(), n);
            apply_lora_stack(s, lora_latent_down, sc.act_shortcut.data(), sc.lora_mid.data(), sc.moe_latent_in.data(), n, d_lora_gate);
            pack_q8_kernel<<<n * moe_latent / 256, 256, 0, s>>>(sc.moe_latent_in.data(), sc.moe_latent_q.data());
        }

        const int es = ep_s, ec = ep_c, ee = es + ec;
        if (n >= 4) {
            const int z_split = n >= 256 ? 4 : 1;
            prepare_moe_wide_ep<<<ec, 1024, 0, s>>>(sc.moe_ids.data(), n, es, sc.moe_counts.data(), sc.moe_members.data());
            mxfp4_expert_wmma_up_q8<<<dim3(moe_inner / 64, ec, z_split), dim3(32, 4), 0, s>>>(
                sc.moe_counts.data(), sc.moe_members.data(), moe->up_exps.data(), sc.moe_latent_q.data(), sc.moe_mid_q.data());
            mxfp4_expert_wmma_down_4t<<<dim3(moe_latent / 64, ec, z_split), dim3(32, 4), 0, s>>>(
                sc.moe_counts.data(), sc.moe_members.data(), moe->down_exps.data(), sc.moe_mid_q.data(), sc.moe_down.data());
        } else {
            prepare_moe_dedup_ep<<<1, 32, 0, s>>>(sc.moe_ids.data(), n * n_active, es, ee, sc.moe_counts.data(), sc.moe_members.data());
            mxfp4_expert_dedup_up_q8<<<dim3(moe_inner / 32, n * n_active), dim3(32, 8), 0, s>>>(
                sc.moe_counts.data(), sc.moe_members.data(), moe->up_exps.data(), sc.moe_latent_q.data(), sc.moe_mid_q.data());
            mxfp4_expert_dedup_down2<<<dim3(moe_latent / 8, n * n_active), dim3(32, 4), 0, s>>>(
                sc.moe_counts.data(), sc.moe_members.data(), moe->down_exps.data(), sc.moe_mid_q.data(), sc.moe_down.data());
        }
        if (fp16_bar) {
            moe_ep_partial_sum<_Float16><<<n, 256, 0, s>>>(sc.moe_ids.data(), sc.moe_down.data(), sc.moe_weights.data(),
                                                           es, ee, sc.partial_h[slot].data());
        } else {
            moe_ep_partial_sum<float><<<n, 256, 0, s>>>(sc.moe_ids.data(), sc.moe_down.data(), sc.moe_weights.data(),
                                                        es, ee, sc.partial[slot].data());
        }
    }

    template<int ShCnt>
    void run_shexp_shard(hipStream_t s, TpScratch &sc, int n, float *dst, _Float16 *dst_h = nullptr) const {
        const Weight *up_ptr = moe->up_shexp.data() + size_t(tp_shexp_off[rank]) * (n_embd / 32);
        run_q8<n_embd, ShCnt>(s, up_ptr, sc.act_embd.data(), sc.dense_mid.data(), n);
        apply_lora_stack(s, lora_up_shexp_tp, sc.act_embd.data(), sc.lora_mid.data(), sc.dense_mid.data(), n, d_lora_gate);
        activate_and_pack_q8<<<n * ShCnt / 256, 256, 0, s>>>(sc.dense_mid.data(), sc.act_inner.data());
        if (dst_h) {
            run_q8_f16<ShCnt, n_embd>(s, moe->down_shexp_tp.data(), sc.act_inner.data(), dst_h, n);
        } else {
            run_q8<ShCnt, n_embd>(s, moe->down_shexp_tp.data(), sc.act_inner.data(), dst, n);
            apply_lora_stack(s, lora_down_shexp_tp, sc.act_inner.data(), sc.lora_mid.data(), dst, n, d_lora_gate);
            apply_lora_stack(s, lora_ffn_in_res, sc.act_embd.data(), sc.lora_mid.data(), dst, n, d_lora_gate);
        }
    }

    // Shared FFN only: TP=3 sharded in decode (n<=3, zero extra barriers), replicated in prefill (n>=4, zero extra AR).
    template<typename BranchT = float>
    void forward_shexp_local(hipStream_t s, TpScratch &sc, const BranchT *branch_src, int n, bool fp16_bar = false) const {
        if (branch_src) {
            tp_hc_write_mix_read_norm<BranchT><<<n, 256, 0, s>>>(
                sc.streams.data(), hc_attn_mix.data(), hc_attn_write.data(), branch_src,
                hc_ffn_read->data(), ffn_norm->data(), sc.norm_x.data(), sc.act_embd.data());
        } else {
            hc_read_norm<<<n, 256, 0, s>>>(sc.streams.data(), hc_ffn_read->data(), ffn_norm->data(),
                                           sc.norm_x.data(), sc.act_embd.data());
        }
        engine::hip::check(hipGetLastError());
        if (n <= 3) {
            _Float16 *dh = fp16_bar ? sc.ffn_out_h.data() : nullptr;
            if (rank == 0) run_shexp_shard<1408>(s, sc, n, sc.ffn_out.data(), dh);
            else run_shexp_shard<1344>(s, sc, n, sc.ffn_out.data(), dh);
            return;
        }
        if (n % 128 == 0 && lora_up_shexp.empty()) {
            tp_q8_wmma_i8_8t_pack<n_embd, moe_inner, true><<<dim3(moe_inner / 64, n / 128), dim3(32, 4), 0, s>>>(
                moe->up_shexp.data(), sc.act_embd.data(), sc.act_inner.data());
        } else {
            run_q8<n_embd, moe_inner>(s, moe->up_shexp.data(), sc.act_embd.data(), sc.dense_mid.data(), n);
            apply_lora_stack(s, lora_up_shexp, sc.act_embd.data(), sc.lora_mid.data(), sc.dense_mid.data(), n, d_lora_gate);
            activate_and_pack_q8<<<n * moe_inner / 256, 256, 0, s>>>(sc.dense_mid.data(), sc.act_inner.data());
        }
        run_q8<moe_inner, n_embd>(s, moe->down_shexp.data(), sc.act_inner.data(), sc.ffn_out.data(), n);
        apply_lora_stack(s, lora_down_shexp, sc.act_inner.data(), sc.lora_mid.data(), sc.ffn_out.data(), n, d_lora_gate);
        apply_lora_stack(s, lora_ffn_in_res, sc.act_embd.data(), sc.lora_mid.data(), sc.ffn_out.data(), n, d_lora_gate);
    }

    // Stage B: mix branch_out -> streams (unless branch_src == nullptr, already mixed), then run local FFN/MoE into sc.partial[slot].
    template<typename BranchT = float>
    void forward_ffn_local(hipStream_t s, TpScratch &sc, const BranchT *branch_src, int n, int slot,
                           bool norm_done = false, bool fp16_bar = false) const {
        if (!ffn_norm) {
            if constexpr (std::is_same_v<BranchT, float>) {
                if (branch_src) {
                    hc_write_mix<<<dim3((n_embd + 255) / 256, n), 256, 0, s>>>(
                        sc.streams.data(), hc_attn_mix.data(), hc_attn_write.data(), branch_src);
                    engine::hip::check(hipGetLastError());
                }
            }
            return;
        }
        if (!norm_done) {
            if (branch_src) {
                tp_hc_write_mix_read_norm<BranchT><<<n, 256, 0, s>>>(
                    sc.streams.data(), hc_attn_mix.data(), hc_attn_write.data(), branch_src,
                    hc_ffn_read->data(), ffn_norm->data(), sc.norm_x.data(), sc.act_embd.data());
            } else {
                hc_read_norm<<<n, 256, 0, s>>>(sc.streams.data(), hc_ffn_read->data(), ffn_norm->data(),
                                               sc.norm_x.data(), sc.act_embd.data());
            }
            engine::hip::check(hipGetLastError());
        }
        if (dense) {
            if (n % 128 == 0 && lora_up.empty()) {
                tp_q8_wmma_i8_8t_pack<n_embd, tp_dense_inner, true><<<dim3(tp_dense_inner / 64, n / 128), dim3(32, 4), 0, s>>>(
                    dense->up.data(), sc.act_embd.data(), sc.act_inner.data());
            } else {
                run_q8<n_embd, tp_dense_inner>(s, dense->up.data(), sc.act_embd.data(), sc.dense_mid.data(), n);
                apply_lora_stack(s, lora_up, sc.act_embd.data(), sc.lora_mid.data(), sc.dense_mid.data(), n, d_lora_gate);
                activate_and_pack_q8<<<n * tp_dense_inner / 256, 256, 0, s>>>(sc.dense_mid.data(), sc.act_inner.data());
            }
            if (fp16_bar) {
                run_q8_f16<tp_dense_inner, n_embd>(s, dense->down.data(), sc.act_inner.data(), sc.partial_h[slot].data(), n);
            } else {
                run_q8<tp_dense_inner, n_embd>(s, dense->down.data(), sc.act_inner.data(), sc.partial[slot].data(), n);
                apply_lora_stack(s, lora_down, sc.act_inner.data(), sc.lora_mid.data(), sc.partial[slot].data(), n, d_lora_gate);
                apply_lora_stack(s, lora_ffn_in_res, sc.act_embd.data(), sc.lora_mid.data(), sc.partial[slot].data(), n, d_lora_gate);
            }
        } else {
            _Float16 *dh = fp16_bar ? sc.ffn_out_h.data() : nullptr;
            if (rank == 0) run_shexp_shard<1408>(s, sc, n, sc.ffn_out.data(), dh);
            else run_shexp_shard<1344>(s, sc, n, sc.ffn_out.data(), dh);
            forward_moe_routed_local(s, sc, n, slot, fp16_bar);
        }
    }

    // Stage C (decode fused): p2p_sum3 + hc_write_mix (dense) or p2p_moe_sum_norm_pack + latent_up + p2p_sum3_hc_write_mix_add (MoE).
    template<typename PeerT = float>
    void forward_ffn_finish_p2p(hipStream_t s, TpScratch &sc, int n,
                                const PeerT *p0, const PeerT *p1, const PeerT *p2,
                                const PeerT *s0 = nullptr, const PeerT *s1 = nullptr, const PeerT *s2 = nullptr) const {
        if (!ffn_norm) return;
        if (moe) {
            p2p_moe_sum_norm_pack<PeerT><<<n, 192, 0, s>>>(p0, p1, p2, moe->routed_norm.data(), sc.moe_latent_q.data());
            run_q8<moe_latent, n_embd>(s, moe->latent_up.data(), sc.moe_latent_q.data(), sc.moe_routed_out.data(), n);
            apply_lora_stack(s, lora_latent_up, sc.moe_latent_q.data(), sc.lora_mid.data(), sc.moe_routed_out.data(), n, d_lora_gate);
            p2p_sum3_hc_write_mix_add<PeerT><<<dim3((n_embd / 4 + 255) / 256, n), 256, 0, s>>>(
                sc.streams.data(), hc_ffn_mix->data(), hc_ffn_write->data(), s0, s1, s2, sc.moe_routed_out.data());
        } else {
            p2p_sum3_hc_write_mix<PeerT><<<dim3((n_embd / 4 + 255) / 256, n), 256, 0, s>>>(
                sc.streams.data(), hc_ffn_mix->data(), hc_ffn_write->data(), p0, p1, p2);
        }
        engine::hip::check(hipGetLastError());
    }

    // Stage C: finish FFN after all-reduce (dense: ffn_out already reduced; MoE: norm + latent_up + hc_write_mix_add2).
    void forward_ffn_finish(hipStream_t s, TpScratch &sc, int n) const {
        if (!ffn_norm) return;
        if (moe) {
            moe_sum_norm_pack<<<n, 256, 0, s>>>(sc.moe_sum.data(), moe->routed_norm.data(), sc.moe_latent_q.data());
            run_q8<moe_latent, n_embd>(s, moe->latent_up.data(), sc.moe_latent_q.data(), sc.moe_routed_out.data(), n);
            apply_lora_stack(s, lora_latent_up, sc.moe_latent_q.data(), sc.lora_mid.data(), sc.moe_routed_out.data(), n, d_lora_gate);
            tp_hc_write_mix_add2<<<dim3((n_embd / 4 + 255) / 256, n), 256, 0, s>>>(
                sc.streams.data(), hc_ffn_mix->data(), hc_ffn_write->data(), sc.ffn_out.data(), sc.moe_routed_out.data());
        } else {
            hc_write_mix<<<dim3((n_embd + 255) / 256, n), 256, 0, s>>>(
                sc.streams.data(), hc_ffn_mix->data(), hc_ffn_write->data(), sc.ffn_out.data());
        }
        engine::hip::check(hipGetLastError());
    }
};

struct TpHead {
    int rank = 0, v_off = 0, v_cnt = 0;
    Buffer<float> hc_head_read{n_streams};
    Buffer<float> output_norm{n_embd};
    Buffer<Weight> output;
    std::unique_ptr<Buffer<Q4_0>> draft_output;
    Buffer<float> norm_x{3 * n_embd};
    Buffer<Activation> act{3 * (n_embd / 32)};
    Buffer<float> logits;
    Buffer<Pick> partials{256}, best{3}, topk{192}, topk_partials{3 * 16 * 64};
    Buffer<LsePair> lse_partials{256}, lse_out{1};

    struct Graph {
        hipGraphExec_t exec{};
        const float *streams = nullptr;
        int k = 0;
        void reset() { if (exec) { engine::hip::cleanup(hipGraphExecDestroy(exec)); exec = nullptr; } }
        ~Graph() { reset(); }
    } g_argmax[3], g_topk[3], g_draft;

    template<typename Fn>
    static void run_graph(Graph &g, const Stream &s, const float *streams, int k, Fn &&fn) {
        if (!g.exec || g.streams != streams || g.k != k) {
            g.reset();
            s.sync();
            hipGraph_t raw{};
            engine::hip::check(hipStreamBeginCapture(s.get(), hipStreamCaptureModeThreadLocal));
            try {
                fn();
            } catch (...) {
                hipGraph_t dummy{};
                engine::hip::cleanup(hipStreamEndCapture(s.get(), &dummy));
                if (dummy) engine::hip::cleanup(hipGraphDestroy(dummy));
                throw;
            }
            engine::hip::check(hipStreamEndCapture(s.get(), &raw));
            auto st = hipGraphInstantiate(&g.exec, raw, nullptr, nullptr, 0);
            engine::hip::cleanup(hipGraphDestroy(raw));
            engine::hip::check(st);
            g.streams = streams;
            g.k = k;
        }
        engine::hip::check(hipGraphLaunch(g.exec, s.get()));
    }

    LoraStack lora_readout;
    Buffer<float> lora_mid{size_t(3) * max_lora_rank};
    const float *d_lora_gate = nullptr;

    explicit TpHead(int r)
        : rank(r), v_off(tp_vocab_off[r]), v_cnt(tp_vocab_cnt[r]),
          output(size_t(v_cnt) * (n_embd / 32)), logits(3 * size_t(v_cnt)) {}

    void load(const Stream &s, Weights &w, LoraSet *lora = nullptr, const float *lora_gate = nullptr) {
        d_lora_gate = lora_gate;
        w.upload(s, hc_head_read, "hc_head_read.weight", 0);
        w.upload(s, output_norm, "output_norm.weight", 0);
        constexpr size_t row_b = size_t(n_embd / 32) * sizeof(Weight);
        w.upload_range(s, output, "output.weight", 8, size_t(v_off) * row_b, size_t(v_cnt) * row_b);
        if (lora) lora_readout = lora->load_stack(s, "output_norm.readout.weight", n_embd, n_embd);
    }

    void init_draft_output(const Stream &s) {
        const size_t n_blks = size_t(v_cnt) * (n_embd / 32);
        draft_output = std::make_unique<Buffer<Q4_0>>(n_blks);
        quantize_q8_to_q4_0<<<(n_blks + 255) / 256, 256, 0, s.get()>>>(output.data(), draft_output->data(), n_blks);
        engine::hip::check(hipGetLastError());
    }

    void launch_draft_argmax(const Stream &s, const Activation *act_src) {
        run_graph(g_draft, s, reinterpret_cast<const float *>(act_src), 0, [&] {
            auto st = s.get();
            const Activation *local_act = act_src;
            if (rank != 2) {
                constexpr int n_u32 = int(size_t(n_embd / 32) * sizeof(Activation) / sizeof(uint32_t));
                p2p_copy_u32<<<1, 256, 0, st>>>(
                    reinterpret_cast<uint32_t *>(act.data()),
                    reinterpret_cast<const uint32_t *>(act_src), n_u32);
                local_act = act.data();
            }
            if (v_cnt == 87392) q4_0_gemv_single<n_embd, 87392><<<(87392 + 15) / 16, 256, 0, st>>>(draft_output->data(), local_act, logits.data());
            else q4_0_gemv_single<n_embd, 87360><<<(87360 + 15) / 16, 256, 0, st>>>(draft_output->data(), local_act, logits.data());
            tp_argmax_pass1<<<256, 256, 0, st>>>(logits.data(), v_cnt, v_off, partials.data());
            argmax_pass2<<<1, 256, 0, st>>>(partials.data(), best.data());
        });
    }

    template<int N>
    void launch_gemv(hipStream_t st, const float *streams_src) {
        hc_read_norm<<<N, 256, 0, st>>>(streams_src, hc_head_read.data(), output_norm.data(), norm_x.data(), act.data());
        if (!lora_readout.empty()) {
            apply_lora_stack(st, lora_readout, act.data(), lora_mid.data(), norm_x.data(), N, d_lora_gate);
            bool any_always = false;
            for (const auto &p : lora_readout) any_always |= !p->think_only;
            pack_q8_kernel_gated<<<N * (n_embd / 256), 256, 0, st>>>(norm_x.data(), act.data(), any_always ? nullptr : d_lora_gate);
        }
        if constexpr (N == 1) {
            if (v_cnt == 87392) q8_gemv_single<n_embd, 87392><<<(87392 + 15) / 16, 256, 0, st>>>(output.data(), act.data(), logits.data());
            else q8_gemv_single<n_embd, 87360><<<(87360 + 15) / 16, 256, 0, st>>>(output.data(), act.data(), logits.data());
        } else {
            if (v_cnt == 87392) q8_gemv_n<n_embd, 87392, N><<<87392 / 16, 256, 0, st>>>(output.data(), act.data(), logits.data());
            else q8_gemv_n<n_embd, 87360, N><<<87360 / 16, 256, 0, st>>>(output.data(), act.data(), logits.data());
        }
        engine::hip::check(hipGetLastError());
    }

    template<int N>
    void launch_argmax(const Stream &s, const float *streams_src, bool capture) {
        auto body = [&] {
            auto st = s.get();
            launch_gemv<N>(st, streams_src);
            for (int r = 0; r < N; ++r) {
                tp_argmax_pass1<<<256, 256, 0, st>>>(logits.data() + size_t(r) * v_cnt, v_cnt, v_off, partials.data());
                argmax_pass2<<<1, 256, 0, st>>>(partials.data(), best.data() + r);
            }
        };
        if (capture) run_graph(g_argmax[N - 1], s, streams_src, 0, body);
        else body();
    }

    template<int N>
    void launch_topk(const Stream &s, const float *streams_src, int k, bool capture) {
        auto body = [&] {
            auto st = s.get();
            launch_gemv<N>(st, streams_src);
            tp_topk_pass1<<<dim3(16, N), 256, 0, st>>>(logits.data(), v_cnt, v_off, k, topk_partials.data());
            topk_pass2<<<N, 1024, 0, st>>>(topk_partials.data(), k, topk.data());
        };
        if (capture) run_graph(g_topk[N - 1], s, streams_src, k, body);
        else body();
    }

    void launch_logsumexp(const Stream &s) {
        auto st = s.get();
        tp_logsumexp_pass1<<<256, 256, 0, st>>>(logits.data(), v_cnt, lse_partials.data());
        tp_logsumexp_pass2<<<1, 256, 0, st>>>(lse_partials.data(), lse_out.data());
        engine::hip::check(hipGetLastError());
    }
};

struct TpRank {
    int rank = 0;
    Stream stream;
    Stream copy_stream;
    TpScratch scratch;
    std::vector<std::unique_ptr<TpBlock>> blocks;
    std::unique_ptr<TpHead> head;
    Buffer<Position> d_pos{1};
    Position *h_pos = nullptr;
    Buffer<uint32_t> d_base{1};
    uint32_t *h_base = nullptr;
    Buffer<float> d_lora_gate{1};
    float *h_lora_gate = nullptr;
    Pick *h_best = nullptr;
    Pick *h_topk = nullptr;
    LsePair *h_lse = nullptr;
    hipEvent_t ev = nullptr, ev2 = nullptr;
    hipEvent_t ev_cb = nullptr, ev_cf = nullptr, ev_db = nullptr, ev_df = nullptr;
    struct Graph {
        hipGraphExec_t exec{};
        ~Graph() { if (exec) engine::hip::cleanup(hipGraphExecDestroy(exec)); }
    } decode_graphs[3][2], rollback_graphs[2], anchor_save_graph, anchor_restore_graph; // [n-1: 0..2][sparse: 0..1]

    template<typename Fn>
    void launch_graph(Graph &g, Fn &&fn) {
        if (!g.exec) {
            stream.sync();
            hipGraph_t raw{};
            auto st = stream.get();
            engine::hip::check(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
            try {
                fn();
            } catch (...) {
                hipGraph_t dummy{};
                engine::hip::cleanup(hipStreamEndCapture(st, &dummy));
                if (dummy) engine::hip::cleanup(hipGraphDestroy(dummy));
                throw;
            }
            engine::hip::check(hipStreamEndCapture(st, &raw));
            auto status = hipGraphInstantiate(&g.exec, raw, nullptr, nullptr, 0);
            engine::hip::cleanup(hipGraphDestroy(raw));
            engine::hip::check(status);
        }
        engine::hip::check(hipGraphLaunch(g.exec, stream.get()));
    }

    TpRank(int r, Weights &w, int ep_s, int ep_c, LoraSet *lora = nullptr) : rank(r), stream(r), copy_stream(r) {
        ScopedDevice guard(r);
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&h_pos), sizeof(Position), hipHostMallocPortable));
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&h_base), sizeof(uint32_t), hipHostMallocPortable));
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&h_lora_gate), sizeof(float), hipHostMallocPortable));
        *h_lora_gate = 1.f;
        d_lora_gate.upload(stream, h_lora_gate, 1);
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&h_best), 3 * sizeof(Pick), hipHostMallocPortable));
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&h_topk), 192 * sizeof(Pick), hipHostMallocPortable));
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&h_lse), sizeof(LsePair), hipHostMallocPortable));
        engine::hip::check(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
        engine::hip::check(hipEventCreateWithFlags(&ev2, hipEventDisableTiming));
        engine::hip::check(hipEventCreateWithFlags(&ev_cb, hipEventDisableTiming));
        engine::hip::check(hipEventCreateWithFlags(&ev_cf, hipEventDisableTiming));
        engine::hip::check(hipEventCreateWithFlags(&ev_db, hipEventDisableTiming));
        engine::hip::check(hipEventCreateWithFlags(&ev_df, hipEventDisableTiming));
        blocks.reserve(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            auto b = std::make_unique<TpBlock>();
            b->load(stream, w, r, il, ep_s, ep_c, lora, d_lora_gate.data());
            blocks.push_back(std::move(b));
        }
        head = std::make_unique<TpHead>(r);
        head->load(stream, w, lora, d_lora_gate.data());
        stream.sync();
    }

    ~TpRank() {
        ScopedDevice guard(rank);
        if (ev_df) engine::hip::cleanup(hipEventDestroy(ev_df));
        if (ev_db) engine::hip::cleanup(hipEventDestroy(ev_db));
        if (ev_cf) engine::hip::cleanup(hipEventDestroy(ev_cf));
        if (ev_cb) engine::hip::cleanup(hipEventDestroy(ev_cb));
        if (ev2) engine::hip::cleanup(hipEventDestroy(ev2));
        if (ev) engine::hip::cleanup(hipEventDestroy(ev));
        if (h_lse) engine::hip::cleanup(hipHostFree(h_lse));
        if (h_topk) engine::hip::cleanup(hipHostFree(h_topk));
        if (h_best) engine::hip::cleanup(hipHostFree(h_best));
        if (h_pos) engine::hip::cleanup(hipHostFree(h_pos));
        if (h_lora_gate) engine::hip::cleanup(hipHostFree(h_lora_gate));
        if (h_base) engine::hip::cleanup(hipHostFree(h_base));
    }
};

class NemoChonkTpEngine {
    std::unique_ptr<TpRank> ranks[3];
    std::unique_ptr<Buffer<Weight>> token_embd;
    std::unique_ptr<Buffer<int>> d_ids;
    struct MtpHeadBuf {
        Buffer<float> norm_x{3 * n_embd};
        Buffer<Activation> act{3 * (n_embd / 32)};
        Buffer<float> logits{size_t(n_vocab)};
        Buffer<Pick> partials{256}, best{2};
    };
    struct MtpScratch {
        Buffer<float> norm_x{n_embd};
        Buffer<float> shortcut_x{n_embd};
        Buffer<float> branch_out{n_embd};
        Buffer<float> ffn_out{n_embd};
        Buffer<Activation> act_embd{n_embd / 32};
        Buffer<Activation> act_shortcut{n_embd / 32};
        Buffer<Activation> act_inner{(attn_heads * attn_head_dim > moe_inner ? attn_heads * attn_head_dim : moe_inner) / 32};
        Buffer<float> dense_mid{moe_inner};
        Buffer<float> attn_q{attn_heads * attn_head_dim};
        Buffer<float> attn_k{attn_head_dim};
        Buffer<float> attn_v{attn_head_dim};
        Buffer<float> idx_k_raw{idx_dim};
        Buffer<float> idx_q{idx_heads * idx_dim};
        Buffer<float> idx_w{idx_heads};
        Buffer<float> idx_scores{max_context};
        Buffer<int> idx_selected{idx_top_k};
        Buffer<float> moe_logits{n_experts};
        Buffer<int> moe_ids{n_active};
        Buffer<float> moe_weights{n_active};
        Buffer<float> moe_latent_in{moe_latent};
        Buffer<Activation> moe_latent_q{moe_latent / 32};
        Buffer<float> moe_mid{n_active * moe_inner};
        Buffer<Activation> moe_mid_q{n_active * (moe_inner / 32)};
        Buffer<float> moe_down{n_active * moe_latent};
        Buffer<float> moe_routed_out{n_embd};
    };
    std::unique_ptr<MtpHeadBuf> mtp_head_scratch; // ~1 MB (no 856 MB output.weight on GPU 2!)
    std::unique_ptr<MtpHead> mtp;
    std::unique_ptr<MtpScratch> mtp_sc; // ~1.5 MB (n=1 only; replaces ~800 MB PartitionScratch)
    std::unique_ptr<Buffer<int>> d_mtp_d1; // device int on GPU 2 for zero-host-sync d1 -> d2 chain
    std::unique_ptr<Buffer<int>> d_drafts; // device int[2] on GPU 0 for [d1, d2] readback
    int *h_drafts = nullptr;               // pinned int[2] host buffer for [d1, d2]
    volatile uint32_t *bar_flags = nullptr; // coherent mapped 3-GPU spin-barrier flags
    float *h_stage = nullptr;               // pinned 32 MiB host staging buffer for async 3-GPU SSM cache DMA
    uint32_t bar_epoch = 0;
    int pos = 0, mtp_pos = 0;
    bool has_lora = false;
    bool lora_think_only = false;
    bool in_thinking = false;

    void update_thinking_state(const int *ids, int n) {
        if (!lora_think_only) return;
        for (int i = 0; i < n; ++i) {
            if (ids[i] == 34) in_thinking = true;       // [THINK]
            else if (ids[i] == 35) in_thinking = false; // [/THINK]
        }
    }

    void set_lora_gate(float val) {
        if (!lora_think_only) return;
        for (int r = 0; r < 3; ++r) {
            ScopedDevice dr(r);
            *ranks[r]->h_lora_gate = val;
            ranks[r]->d_lora_gate.upload(ranks[r]->stream, ranks[r]->h_lora_gate, 1);
        }
    }

    void allreduce_3_prefill(int total, int slot, bool to_branch, bool to_moe_sum = false, bool use_copy = false) {
        auto get_st = [&](int r) { return use_copy ? ranks[r]->copy_stream.get() : ranks[r]->stream.get(); };
        if (total < 65536) {
            const size_t hbytes = size_t(total) * sizeof(_Float16);
            for (int r = 0; r < 3; ++r) {
                ScopedDevice d(r);
                auto st = get_st(r);
                tp_cast_f32_to_f16<<<(total + 255) / 256, 256, 0, st>>>(
                    ranks[r]->scratch.partial[slot].data(), ranks[r]->scratch.partial_h[slot].data(), total);
                engine::hip::check(hipEventRecord(ranks[r]->ev, st));
            }
            for (int r = 0; r < 3; ++r) {
                ScopedDevice d(r);
                auto st = get_st(r);
                const int o1 = (r + 1) % 3, o2 = (r + 2) % 3;
                engine::hip::check(hipStreamWaitEvent(st, ranks[o1]->ev, 0));
                engine::hip::check(hipStreamWaitEvent(st, ranks[o2]->ev, 0));
                engine::hip::check(hipMemcpyPeerAsync(ranks[r]->scratch.peer_a.data(), r,
                                                      ranks[o1]->scratch.partial_h[slot].data(), o1, hbytes, st));
                engine::hip::check(hipMemcpyPeerAsync(ranks[r]->scratch.peer_b.data(), r,
                                                      ranks[o2]->scratch.partial_h[slot].data(), o2, hbytes, st));
                float *dst = to_branch ? ranks[r]->scratch.branch_out.data()
                                       : (to_moe_sum ? ranks[r]->scratch.moe_sum.data() : ranks[r]->scratch.ffn_out.data());
                tp_sum3_f16_to_f32<<<(total + 255) / 256, 256, 0, st>>>(
                    dst, ranks[r]->scratch.partial[slot].data(),
                    ranks[r]->scratch.peer_a.data(), ranks[r]->scratch.peer_b.data(), total);
            }
            return;
        }
        // Q8_0 compressed Reduce-Scatter + All-Gather: 36 B / 32 elems (-44% PCIe vs FP16 RS+AG).
        const int n_blks = total / 32;
        const int b0 = n_blks / 3;
        const int boff[3] = {0, b0, 2 * b0};
        const int blen[3] = {b0, b0, n_blks - 2 * b0};
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            auto st = get_st(r);
            const int o1 = (r + 1) % 3, o2 = (r + 2) % 3;
            if ((blen[o1] & 7) == 0 && (blen[o2] & 7) == 0) {
                pack_q8_kernel<<<(blen[o1] * 32) / 256, 256, 0, st>>>(
                    ranks[r]->scratch.partial[slot].data() + boff[o1] * 32,
                    ranks[r]->scratch.partial_q[slot].data() + boff[o1]);
                pack_q8_kernel<<<(blen[o2] * 32) / 256, 256, 0, st>>>(
                    ranks[r]->scratch.partial[slot].data() + boff[o2] * 32,
                    ranks[r]->scratch.partial_q[slot].data() + boff[o2]);
            } else {
                pack_q8_kernel<<<total / 256, 256, 0, st>>>(
                    ranks[r]->scratch.partial[slot].data(), ranks[r]->scratch.partial_q[slot].data());
            }
            engine::hip::check(hipEventRecord(ranks[r]->ev, st));
        }
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            auto st = get_st(r);
            const int o1 = (r + 1) % 3, o2 = (r + 2) % 3;
            const size_t cbytes = size_t(blen[r]) * sizeof(Activation);
            engine::hip::check(hipStreamWaitEvent(st, ranks[o1]->ev, 0));
            engine::hip::check(hipStreamWaitEvent(st, ranks[o2]->ev, 0));
            engine::hip::check(hipMemcpyPeerAsync(ranks[r]->scratch.peer_qa.data(), r,
                                                  ranks[o1]->scratch.partial_q[slot].data() + boff[r], o1, cbytes, st));
            engine::hip::check(hipMemcpyPeerAsync(ranks[r]->scratch.peer_qb.data(), r,
                                                  ranks[o2]->scratch.partial_q[slot].data() + boff[r], o2, cbytes, st));
            float *dst = to_branch ? ranks[r]->scratch.branch_out.data()
                                   : (to_moe_sum ? ranks[r]->scratch.moe_sum.data() : ranks[r]->scratch.ffn_out.data());
            tp_rs_q8<<<(blen[r] + 7) / 8, 256, 0, st>>>(
                dst + boff[r] * 32, ranks[r]->scratch.reduced_q[slot].data(),
                ranks[r]->scratch.partial[slot].data() + boff[r] * 32,
                ranks[r]->scratch.peer_qa.data(), ranks[r]->scratch.peer_qb.data(), blen[r]);
            engine::hip::check(hipEventRecord(ranks[r]->ev2, st));
        }
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            auto st = get_st(r);
            const int o1 = (r + 1) % 3, o2 = (r + 2) % 3;
            engine::hip::check(hipStreamWaitEvent(st, ranks[o1]->ev2, 0));
            engine::hip::check(hipStreamWaitEvent(st, ranks[o2]->ev2, 0));
            engine::hip::check(hipMemcpyPeerAsync(ranks[r]->scratch.peer_qa.data(), r,
                                                  ranks[o1]->scratch.reduced_q[slot].data(), o1,
                                                  size_t(blen[o1]) * sizeof(Activation), st));
            engine::hip::check(hipMemcpyPeerAsync(ranks[r]->scratch.peer_qb.data(), r,
                                                  ranks[o2]->scratch.reduced_q[slot].data(), o2,
                                                  size_t(blen[o2]) * sizeof(Activation), st));
            float *dst = to_branch ? ranks[r]->scratch.branch_out.data()
                                   : (to_moe_sum ? ranks[r]->scratch.moe_sum.data() : ranks[r]->scratch.ffn_out.data());
            const int mblk = blen[o1] > blen[o2] ? blen[o1] : blen[o2];
            tp_ag_q8_to_f32<<<(mblk + 7) / 8, 256, 0, st>>>(
                dst + boff[o1] * 32, ranks[r]->scratch.peer_qa.data(), blen[o1],
                dst + boff[o2] * 32, ranks[r]->scratch.peer_qb.data(), blen[o2]);
        }
    }

    // Record all 40 layers for one rank `r` into stream `st` using coherent spin-barriers (graph-capturable!).
    void record_rank_decode(int r, int n, bool sparse) {
        auto st = ranks[r]->stream.get();
        auto &sc = ranks[r]->scratch;
        const uint32_t *d_base = ranks[r]->d_base.data();
        const Position *d_pos = ranks[r]->d_pos.data();
        uint32_t k = 0;
        int slot = 0;
        // Wait for GPU 0 tp_embed_gather_f16 -> compact 1-stream FP16 broadcast over BAR (6x less BAR traffic!)
        p2p_barrier<<<1, 1, 0, st>>>(bar_flags, r, d_base, ++k);
        if (r > 0) {
            tp_embed_f16_to_streams<<<dim3(n_embd / 256, n), 256, 0, st>>>(
                ranks[0]->scratch.partial_h[3].data(), sc.streams.data(), n);
        }
        for (int il = 0; il < n_layers; ++il) {
            const bool attn_layer = is_attn_layer(il);
            const int owner = attn_layer ? tp_attn_owner(il) : -1;
            const bool no_ffn = is_no_ffn_layer(il);
            const int b_slot = slot++ & 3;
            const int f_slot = slot++ & 3;
            const bool overlap_moe = attn_layer && !no_ffn && !is_dense_layer(il) && (r != owner);
            const bool fp16_bar = !has_lora;
            ranks[r]->blocks[il]->forward_branch_local(st, sc, d_pos, n, sparse, b_slot, 0, fp16_bar);
            // Non-owner GPUs overlap routed MoE (depends only on pre-attn shortcut_x) while owner runs Attention!
            if (overlap_moe) {
                ranks[r]->blocks[il]->forward_moe_routed_local(st, sc, n, f_slot, fp16_bar);
            }
            p2p_barrier<<<1, 1, 0, st>>>(bar_flags, r, d_base, ++k);
            bool ffn_norm_done = false;
            if (!attn_layer) {
                if (!no_ffn) {
                    if (fp16_bar) {
                        p2p_sum3_hc_write_mix_read_norm<_Float16><<<n, 256, 0, st>>>(
                            sc.streams.data(),
                            ranks[r]->blocks[il]->hc_attn_mix.data(),
                            ranks[r]->blocks[il]->hc_attn_write.data(),
                            ranks[0]->scratch.partial_h[b_slot].data(),
                            ranks[1]->scratch.partial_h[b_slot].data(),
                            ranks[2]->scratch.partial_h[b_slot].data(),
                            ranks[r]->blocks[il]->hc_ffn_read->data(),
                            ranks[r]->blocks[il]->ffn_norm->data(),
                            sc.norm_x.data(), sc.act_embd.data());
                    } else {
                        p2p_sum3_hc_write_mix_read_norm<float><<<n, 256, 0, st>>>(
                            sc.streams.data(),
                            ranks[r]->blocks[il]->hc_attn_mix.data(),
                            ranks[r]->blocks[il]->hc_attn_write.data(),
                            ranks[0]->scratch.partial[b_slot].data(),
                            ranks[1]->scratch.partial[b_slot].data(),
                            ranks[2]->scratch.partial[b_slot].data(),
                            ranks[r]->blocks[il]->hc_ffn_read->data(),
                            ranks[r]->blocks[il]->ffn_norm->data(),
                            sc.norm_x.data(), sc.act_embd.data());
                    }
                    ffn_norm_done = true;
                } else {
                    if (fp16_bar) {
                        p2p_sum3_hc_write_mix<_Float16><<<dim3((n_embd / 4 + 255) / 256, n), 256, 0, st>>>(
                            sc.streams.data(),
                            ranks[r]->blocks[il]->hc_attn_mix.data(),
                            ranks[r]->blocks[il]->hc_attn_write.data(),
                            ranks[0]->scratch.partial_h[b_slot].data(),
                            ranks[1]->scratch.partial_h[b_slot].data(),
                            ranks[2]->scratch.partial_h[b_slot].data());
                    } else {
                        p2p_sum3_hc_write_mix<float><<<dim3((n_embd / 4 + 255) / 256, n), 256, 0, st>>>(
                            sc.streams.data(),
                            ranks[r]->blocks[il]->hc_attn_mix.data(),
                            ranks[r]->blocks[il]->hc_attn_write.data(),
                            ranks[0]->scratch.partial[b_slot].data(),
                            ranks[1]->scratch.partial[b_slot].data(),
                            ranks[2]->scratch.partial[b_slot].data());
                    }
                }
            }
            if (fp16_bar) {
                const _Float16 *b_src_h = attn_layer ? ranks[owner]->scratch.partial_h[b_slot].data() : nullptr;
                if (overlap_moe) {
                    ranks[r]->blocks[il]->forward_shexp_local(st, sc, b_src_h, n, true);
                } else {
                    ranks[r]->blocks[il]->forward_ffn_local(st, sc, b_src_h, n, f_slot, ffn_norm_done, true);
                }
            } else {
                const float *b_src = attn_layer ? ranks[owner]->scratch.partial[b_slot].data() : nullptr;
                if (overlap_moe) {
                    ranks[r]->blocks[il]->forward_shexp_local(st, sc, b_src, n, false);
                } else {
                    ranks[r]->blocks[il]->forward_ffn_local(st, sc, b_src, n, f_slot, ffn_norm_done, false);
                }
            }
            if (!no_ffn) {
                p2p_barrier<<<1, 1, 0, st>>>(bar_flags, r, d_base, ++k);
                if (fp16_bar) {
                    ranks[r]->blocks[il]->forward_ffn_finish_p2p<_Float16>(
                        st, sc, n,
                        ranks[0]->scratch.partial_h[f_slot].data(),
                        ranks[1]->scratch.partial_h[f_slot].data(),
                        ranks[2]->scratch.partial_h[f_slot].data(),
                        ranks[0]->scratch.ffn_out_h.data(),
                        ranks[1]->scratch.ffn_out_h.data(),
                        ranks[2]->scratch.ffn_out_h.data());
                } else {
                    ranks[r]->blocks[il]->forward_ffn_finish_p2p<float>(
                        st, sc, n,
                        ranks[0]->scratch.partial[f_slot].data(),
                        ranks[1]->scratch.partial[f_slot].data(),
                        ranks[2]->scratch.partial[f_slot].data(),
                        ranks[0]->scratch.ffn_out.data(),
                        ranks[1]->scratch.ffn_out.data(),
                        ranks[2]->scratch.ffn_out.data());
                }
            }
        }
    }

    void forward_tile(const int *ids, int n, bool ids_on_device = false) {
        const bool sparse = (pos + n) > idx_top_k;
        if (n >= 1 && n <= 3) {
            const int gi = n - 1, si = sparse ? 1 : 0;
            // Capture 1 independent HIP graph per GPU on first call!
            if (!ranks[0]->decode_graphs[gi][si].exec) {
                for (int r = 0; r < 3; ++r) {
                    ScopedDevice dr(r);
                    ranks[r]->stream.sync();
                    hipGraph_t raw{};
                    auto st = ranks[r]->stream.get();
                    engine::hip::check(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
                    try {
                        record_rank_decode(r, n, sparse);
                    } catch (...) {
                        hipGraph_t dummy{};
                        engine::hip::cleanup(hipStreamEndCapture(st, &dummy));
                        if (dummy) engine::hip::cleanup(hipGraphDestroy(dummy));
                        throw;
                    }
                    engine::hip::check(hipStreamEndCapture(st, &raw));
                    auto status = hipGraphInstantiate(&ranks[r]->decode_graphs[gi][si].exec, raw, nullptr, nullptr, 0);
                    engine::hip::cleanup(hipGraphDestroy(raw));
                    engine::hip::check(status);
                }
            }
            bar_epoch += 128;
            {
                ScopedDevice d0(0);
                auto st0 = ranks[0]->stream.get();
                if (!ids_on_device) d_ids->upload(ranks[0]->stream, ids, size_t(n));
                tp_embed_gather_f16<<<dim3(n_embd / 256, n), 256, 0, st0>>>(
                    token_embd->data(), d_ids->data(), ranks[0]->scratch.streams.data(),
                    ranks[0]->scratch.partial_h[3].data());
            }
            const float lg = (!lora_think_only || in_thinking) ? 1.f : 0.f;
            for (int r = 0; r < 3; ++r) {
                ScopedDevice dr(r);
                *ranks[r]->h_pos = {pos, n};
                ranks[r]->d_pos.upload(ranks[r]->stream, ranks[r]->h_pos, 1);
                *ranks[r]->h_base = bar_epoch;
                ranks[r]->d_base.upload(ranks[r]->stream, ranks[r]->h_base, 1);
                if (lora_think_only) {
                    *ranks[r]->h_lora_gate = lg;
                    ranks[r]->d_lora_gate.upload(ranks[r]->stream, ranks[r]->h_lora_gate, 1);
                }
                engine::hip::check(hipGraphLaunch(ranks[r]->decode_graphs[gi][si].exec, ranks[r]->stream.get()));
            }
            pos += n;
            return;
        }

        // Prefill path (n >= 4): broadcast 1-stream FP16 embedding (6x smaller than 3-stream FP32) then replicate locally.
        const size_t emb_hbytes = size_t(n) * n_embd * sizeof(_Float16);
        {
            ScopedDevice d0(0);
            auto st0 = ranks[0]->stream.get();
            d_ids->upload(ranks[0]->stream, ids, size_t(n));
            tp_embed_gather_f16<<<dim3(n_embd / 256, n), 256, 0, st0>>>(
                token_embd->data(), d_ids->data(), ranks[0]->scratch.streams.data(),
                ranks[0]->scratch.partial_h[0].data());
            engine::hip::check(hipEventRecord(ranks[0]->ev, st0));
        }
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            auto st = ranks[r]->stream.get();
            *ranks[r]->h_pos = {pos, n};
            ranks[r]->d_pos.upload(ranks[r]->stream, ranks[r]->h_pos, 1);
            if (r > 0) {
                engine::hip::check(hipStreamWaitEvent(st, ranks[0]->ev, 0));
                engine::hip::check(hipMemcpyPeerAsync(ranks[r]->scratch.peer_a.data(), r,
                                                      ranks[0]->scratch.partial_h[0].data(), 0, emb_hbytes, st));
                tp_embed_f16_to_streams<<<dim3(n_embd / 256, n), 256, 0, st>>>(
                    ranks[r]->scratch.peer_a.data(), ranks[r]->scratch.streams.data(), n);
            }
        }

        int slot = 0;
        for (int il = 0; il < n_layers; ++il) {
            const bool attn_layer = is_attn_layer(il);
            const int owner = attn_layer ? tp_attn_owner(il) : -1;
            const bool moe_layer = !is_no_ffn_layer(il) && !is_dense_layer(il);
            const int b_slot = slot++ & 3;
            for (int r = 0; r < 3; ++r) {
                ScopedDevice d(r);
                ranks[r]->blocks[il]->forward_branch_local(
                    ranks[r]->stream.get(), ranks[r]->scratch, ranks[r]->d_pos.data(), n, sparse, b_slot, pos + n);
                if (moe_layer) {
                    engine::hip::check(hipEventRecord(ranks[r]->ev_cb, ranks[r]->stream.get()));
                    engine::hip::check(hipStreamWaitEvent(ranks[r]->copy_stream.get(), ranks[r]->ev_cb, 0));
                }
            }
            auto get_bst = [&](int r) { return moe_layer ? ranks[r]->copy_stream.get() : ranks[r]->stream.get(); };
            if (!attn_layer) {
                allreduce_3_prefill(n * n_embd, b_slot, true, false, moe_layer);
            } else {
                const int tot = n * n_embd;
                const int p1 = (owner + 1) % 3, p2 = (owner + 2) % 3;
                if (tot < 65536) {
                    const size_t hbytes = size_t(tot) * sizeof(_Float16);
                    {
                        ScopedDevice d_own(owner);
                        auto st = get_bst(owner);
                        tp_cast_f32_to_f16<<<(tot + 255) / 256, 256, 0, st>>>(
                            ranks[owner]->scratch.partial[b_slot].data(), ranks[owner]->scratch.partial_h[b_slot].data(), tot);
                        engine::hip::check(hipEventRecord(ranks[owner]->ev, st));
                    }
                    for (int r : {p1, p2}) {
                        ScopedDevice d(r);
                        auto st = get_bst(r);
                        engine::hip::check(hipStreamWaitEvent(st, ranks[owner]->ev, 0));
                        engine::hip::check(hipMemcpyPeerAsync(ranks[r]->scratch.peer_a.data(), r,
                                                              ranks[owner]->scratch.partial_h[b_slot].data(), owner, hbytes, st));
                        tp_cast_f16_to_f32<<<(tot + 255) / 256, 256, 0, st>>>(
                            ranks[r]->scratch.peer_a.data(), ranks[r]->scratch.branch_out.data(), tot);
                    }
                } else {
                    // Q8_0 split-broadcast: owner sends 1/2 Q8_0 to each peer, peers swap halves (-44% vs FP16).
                    const int n_blks = tot / 32;
                    const int bhalf = n_blks / 2, brem = n_blks - bhalf;
                    {
                        ScopedDevice d_own(owner);
                        auto st = get_bst(owner);
                        pack_q8_kernel<<<tot / 256, 256, 0, st>>>(
                            ranks[owner]->scratch.partial[b_slot].data(), ranks[owner]->scratch.partial_q[b_slot].data());
                        engine::hip::check(hipEventRecord(ranks[owner]->ev, st));
                    }
                    {
                        ScopedDevice d(p1);
                        auto st = get_bst(p1);
                        engine::hip::check(hipStreamWaitEvent(st, ranks[owner]->ev, 0));
                        engine::hip::check(hipMemcpyPeerAsync(ranks[p1]->scratch.peer_qa.data(), p1,
                                                              ranks[owner]->scratch.partial_q[b_slot].data(), owner,
                                                              size_t(bhalf) * sizeof(Activation), st));
                        engine::hip::check(hipEventRecord(ranks[p1]->ev2, st));
                    }
                    {
                        ScopedDevice d(p2);
                        auto st = get_bst(p2);
                        engine::hip::check(hipStreamWaitEvent(st, ranks[owner]->ev, 0));
                        engine::hip::check(hipMemcpyPeerAsync(ranks[p2]->scratch.peer_qa.data(), p2,
                                                              ranks[owner]->scratch.partial_q[b_slot].data() + bhalf, owner,
                                                              size_t(brem) * sizeof(Activation), st));
                        engine::hip::check(hipEventRecord(ranks[p2]->ev2, st));
                    }
                    {
                        ScopedDevice d(p1);
                        auto st = get_bst(p1);
                        engine::hip::check(hipStreamWaitEvent(st, ranks[p2]->ev2, 0));
                        engine::hip::check(hipMemcpyPeerAsync(ranks[p1]->scratch.peer_qb.data(), p1,
                                                              ranks[p2]->scratch.peer_qa.data(), p2,
                                                              size_t(brem) * sizeof(Activation), st));
                        tp_ag_q8_to_f32<<<(brem + 7) / 8, 256, 0, st>>>(
                            ranks[p1]->scratch.branch_out.data(), ranks[p1]->scratch.peer_qa.data(), bhalf,
                            ranks[p1]->scratch.branch_out.data() + bhalf * 32, ranks[p1]->scratch.peer_qb.data(), brem);
                    }
                    {
                        ScopedDevice d(p2);
                        auto st = get_bst(p2);
                        engine::hip::check(hipStreamWaitEvent(st, ranks[p1]->ev2, 0));
                        engine::hip::check(hipMemcpyPeerAsync(ranks[p2]->scratch.peer_qb.data(), p2,
                                                              ranks[p1]->scratch.peer_qa.data(), p1,
                                                              size_t(bhalf) * sizeof(Activation), st));
                        tp_ag_q8_to_f32<<<(brem + 7) / 8, 256, 0, st>>>(
                            ranks[p2]->scratch.branch_out.data(), ranks[p2]->scratch.peer_qb.data(), bhalf,
                            ranks[p2]->scratch.branch_out.data() + bhalf * 32, ranks[p2]->scratch.peer_qa.data(), brem);
                    }
                }
            }
            const int f_slot = slot++ & 3;
            if (moe_layer) {
                // Overlap 1: branch all-reduce runs on copy_stream while routed MoE runs on stream!
                for (int r = 0; r < 3; ++r) {
                    ScopedDevice d(r);
                    engine::hip::check(hipEventRecord(ranks[r]->ev_db, ranks[r]->copy_stream.get()));
                    ranks[r]->blocks[il]->forward_moe_routed_local(ranks[r]->stream.get(), ranks[r]->scratch, n, f_slot);
                    engine::hip::check(hipEventRecord(ranks[r]->ev_cf, ranks[r]->stream.get()));
                    engine::hip::check(hipStreamWaitEvent(ranks[r]->copy_stream.get(), ranks[r]->ev_cf, 0));
                }
                // Ensure all ranks finished reading peer_qa / reduced_q from branch AR before MoE AR reuses them.
                for (int r = 0; r < 3; ++r) {
                    ScopedDevice d(r);
                    const int o1 = (r + 1) % 3, o2 = (r + 2) % 3;
                    engine::hip::check(hipStreamWaitEvent(ranks[r]->copy_stream.get(), ranks[o1]->ev_db, 0));
                    engine::hip::check(hipStreamWaitEvent(ranks[r]->copy_stream.get(), ranks[o2]->ev_db, 0));
                }
                // Overlap 2: MoE all-reduce runs on copy_stream while shared FFN runs on stream!
                allreduce_3_prefill(n * moe_latent, f_slot, false, true, true);
                for (int r = 0; r < 3; ++r) {
                    ScopedDevice d(r);
                    engine::hip::check(hipEventRecord(ranks[r]->ev_df, ranks[r]->copy_stream.get()));
                    const float *b_src = (attn_layer && r == owner) ? ranks[owner]->scratch.partial[b_slot].data()
                                                                    : ranks[r]->scratch.branch_out.data();
                    engine::hip::check(hipStreamWaitEvent(ranks[r]->stream.get(), ranks[r]->ev_db, 0));
                    ranks[r]->blocks[il]->forward_shexp_local(ranks[r]->stream.get(), ranks[r]->scratch, b_src, n);
                    engine::hip::check(hipStreamWaitEvent(ranks[r]->stream.get(), ranks[r]->ev_df, 0));
                    ranks[r]->blocks[il]->forward_ffn_finish(ranks[r]->stream.get(), ranks[r]->scratch, n);
                }
                // Ensure all ranks finished MoE AR before next layer's branch AR reuses peer_qa / ev / ev2.
                for (int r = 0; r < 3; ++r) {
                    ScopedDevice d(r);
                    const int o1 = (r + 1) % 3, o2 = (r + 2) % 3;
                    engine::hip::check(hipStreamWaitEvent(ranks[r]->copy_stream.get(), ranks[o1]->ev_df, 0));
                    engine::hip::check(hipStreamWaitEvent(ranks[r]->copy_stream.get(), ranks[o2]->ev_df, 0));
                }
            } else {
                for (int r = 0; r < 3; ++r) {
                    ScopedDevice d(r);
                    const float *b_src = (attn_layer && r == owner) ? ranks[owner]->scratch.partial[b_slot].data()
                                                                    : ranks[r]->scratch.branch_out.data();
                    ranks[r]->blocks[il]->forward_ffn_local(ranks[r]->stream.get(), ranks[r]->scratch, b_src, n, f_slot);
                }
                if (!is_no_ffn_layer(il)) {
                    allreduce_3_prefill(n * n_embd, f_slot, false, false, false);
                    for (int r = 0; r < 3; ++r) {
                        ScopedDevice d(r);
                        ranks[r]->blocks[il]->forward_ffn_finish(ranks[r]->stream.get(), ranks[r]->scratch, n);
                    }
                }
            }
        }
        sync_output(); // keeps h_pos / d_pos / events race-free across multi-tile prefill_slice calls
        pos += n;
    }

    static int merge_argmax_3(const Pick p[3]) {
        Pick best = p[0];
        for (int r = 1; r < 3; ++r) {
            if (p[r].value > best.value || (p[r].value == best.value && p[r].id < best.id)) best = p[r];
        }
        return best.id;
    }

    static int merge_sample_3(const Pick *p0, const Pick *p1, const Pick *p2, int k,
                              std::mt19937 &rng, float temperature, float top_p, float min_p = 0.f) {
        Pick all[192];
        std::memcpy(all, p0, size_t(k) * sizeof(Pick));
        std::memcpy(all + k, p1, size_t(k) * sizeof(Pick));
        std::memcpy(all + 2 * k, p2, size_t(k) * sizeof(Pick));
        std::nth_element(all, all + k, all + 3 * k, [](const Pick &a, const Pick &b) {
            return a.value > b.value || (a.value == b.value && a.id < b.id);
        });
        return NemoChonkEngine::sample_from_picks(all, k, rng, temperature, top_p, min_p);
    }

    template<int N>
    void project_argmax_n(int out_ids[N], int row_off = 0) {
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            const float *src = ranks[r]->scratch.streams.data() + size_t(row_off) * n_streams * n_embd;
            ranks[r]->head->launch_argmax<N>(ranks[r]->stream, src, row_off == 0);
            engine::hip::check(hipMemcpyAsync(ranks[r]->h_best, ranks[r]->head->best.data(),
                                              size_t(N) * sizeof(Pick), hipMemcpyDeviceToHost, ranks[r]->stream.get()));
        }
        for (int r = 0; r < 3; ++r) { ScopedDevice d(r); ranks[r]->stream.sync(); }
        for (int row = 0; row < N; ++row) {
            Pick cand[3] = {ranks[0]->h_best[row], ranks[1]->h_best[row], ranks[2]->h_best[row]};
            out_ids[row] = merge_argmax_3(cand);
        }
    }

    template<int N>
    void project_sample_n(int out_ids[N], int k, std::mt19937 &rng, float temperature, float top_p,
                          int row_off = 0, float min_p = 0.f) {
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            const float *src = ranks[r]->scratch.streams.data() + size_t(row_off) * n_streams * n_embd;
            ranks[r]->head->launch_topk<N>(ranks[r]->stream, src, k, row_off == 0);
            engine::hip::check(hipMemcpyAsync(ranks[r]->h_topk, ranks[r]->head->topk.data(),
                                              size_t(N) * 64 * sizeof(Pick), hipMemcpyDeviceToHost, ranks[r]->stream.get()));
        }
        for (int r = 0; r < 3; ++r) { ScopedDevice d(r); ranks[r]->stream.sync(); }
        for (int row = 0; row < N; ++row) {
            out_ids[row] = merge_sample_3(ranks[0]->h_topk + row * 64, ranks[1]->h_topk + row * 64,
                                          ranks[2]->h_topk + row * 64, k, rng, temperature, top_p, min_p);
        }
    }

public:
    explicit NemoChonkTpEngine(const std::string &gguf_path, const std::string &mtp_path = "",
                               const std::string &lora_path = "", float lora_scale = 1.f,
                               const std::string &lora_scales_csv = "") {
        int ndev = 0;
        engine::hip::check(hipGetDeviceCount(&ndev));
        if (ndev < 3) throw std::runtime_error("NemoChonk TP=3 requires 3 visible GPUs");

        for (int i = 0; i < 3; ++i) {
            ScopedDevice di(i);
            for (int j = 0; j < 3; ++j) {
                if (i == j) continue;
                int can = 0;
                engine::hip::check(hipDeviceCanAccessPeer(&can, i, j));
                if (!can) throw std::runtime_error("NemoChonk TP=3 requires full 3-GPU P2P");
                auto e = hipDeviceEnablePeerAccess(j, 0);
                if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) engine::hip::check(e);
                (void)hipGetLastError();
            }
        }

        const auto lora_specs = parse_lora_specs(lora_path, lora_scale, lora_scales_csv);
        int ep_s[3]{}, ep_c[3]{};
        resolve_ep_split(ep_s, ep_c);
        std::exception_ptr errs[3]{};
        std::vector<std::set<std::string>> matched[3];
        std::thread threads[3];
        for (int r = 0; r < 3; ++r) {
            threads[r] = std::thread([&, r] {
                try {
                    ScopedDevice dr(r);
                    Weights w(gguf_path);
                    std::unique_ptr<LoraSet> lora = lora_specs.empty() ? nullptr : std::make_unique<LoraSet>(lora_specs);
                    ranks[r] = std::make_unique<TpRank>(r, w, ep_s[r], ep_c[r], lora.get());
                    if (lora) matched[r] = lora->matched_per_adapter();
                    if (r == 0) {
                        token_embd = std::make_unique<Buffer<Weight>>(size_t(n_vocab) * (n_embd / 32));
                        d_ids = std::make_unique<Buffer<int>>(tp_max_batch);
                        d_drafts = std::make_unique<Buffer<int>>(4);
                        w.upload(ranks[0]->stream, *token_embd, "token_embd.weight", 8);
                        ranks[0]->stream.sync();
                    }
                    if (!mtp_path.empty()) {
                        ranks[r]->head->init_draft_output(ranks[r]->stream);
                        if (r == 2) {
                            mtp_head_scratch = std::make_unique<MtpHeadBuf>();
                            mtp = std::make_unique<MtpHead>(ranks[2]->stream, w, nullptr, mtp_path);
                            mtp_sc = std::make_unique<MtpScratch>();
                            d_mtp_d1 = std::make_unique<Buffer<int>>(1);
                        }
                        ranks[r]->stream.sync();
                    }
                } catch (...) { errs[r] = std::current_exception(); }
            });
        }
        for (auto &t : threads) t.join();
        for (int r = 0; r < 3; ++r) if (errs[r]) std::rethrow_exception(errs[r]);
        has_lora = !lora_specs.empty();
        if (!lora_specs.empty()) {
            std::vector<std::set<std::string>> all(lora_specs.size());
            for (int r = 0; r < 3; ++r)
                for (size_t i = 0; i < lora_specs.size(); ++i)
                    all[i].insert(matched[r][i].begin(), matched[r][i].end());
            LoraSet check_lora(lora_specs);
            check_lora.verify_matched_sets(all);
            lora_think_only = check_lora.any_think_only();
        }
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(const_cast<uint32_t **>(&bar_flags)),
                                         3 * sizeof(uint32_t), hipHostMallocCoherent | hipHostMallocMapped));
        for (int r = 0; r < 3; ++r) bar_flags[r] = 0;
        constexpr size_t ssm_stage_floats = size_t(3) * 32 *
            (size_t(ssm_d_conv - 1) * tp_ssm_channels + size_t(tp_ssm_heads) * ssm_v_dim * ssm_d_state);
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&h_stage),
                                         ssm_stage_floats * sizeof(float), hipHostMallocPortable));
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&h_drafts),
                                         4 * sizeof(int), hipHostMallocPortable));
    }

    ~NemoChonkTpEngine() {
        if (h_drafts) engine::hip::cleanup(hipHostFree(h_drafts));
        if (h_stage) engine::hip::cleanup(hipHostFree(h_stage));
        if (bar_flags) engine::hip::cleanup(hipHostFree(const_cast<uint32_t *>(bar_flags)));
        { ScopedDevice d2(2); d_mtp_d1.reset(); mtp.reset(); mtp_sc.reset(); mtp_head_scratch.reset(); ranks[2].reset(); }
        { ScopedDevice d1(1); ranks[1].reset(); }
        { ScopedDevice d0(0); d_drafts.reset(); d_ids.reset(); token_embd.reset(); ranks[0].reset(); }
    }

    bool has_mtp() const { return mtp != nullptr; }
    int position() const { return pos; }

    void reset() {
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            for (auto &b : ranks[r]->blocks) b->reset(ranks[r]->stream);
            ranks[r]->stream.sync();
        }
        pos = mtp_pos = 0;
        in_thinking = false;
    }

    void sync_output() {
        for (int r = 0; r < 3; ++r) { ScopedDevice d(r); ranks[r]->stream.sync(); ranks[r]->copy_stream.sync(); }
    }

    void save_anchor() {
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            ranks[r]->launch_graph(ranks[r]->anchor_save_graph, [&] {
                for (auto &b : ranks[r]->blocks) b->save_anchor(ranks[r]->stream);
            });
        }
    }

    void restore_anchor(int new_pos) {
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            ranks[r]->launch_graph(ranks[r]->anchor_restore_graph, [&] {
                for (auto &b : ranks[r]->blocks) b->restore_anchor(ranks[r]->stream);
            });
        }
        pos = new_pos;
        mtp_pos = 0;
    }

    void set_pos_keep_live(int new_pos) {
        pos = new_pos;
        mtp_pos = 0;
    }

    void capture_ssm(SsmSnapshot &out, bool from_anchor = false) const {
        constexpr int n_ssm = 32;
        constexpr size_t c_sz = size_t(ssm_d_conv - 1) * tp_ssm_channels;
        constexpr size_t s_sz = size_t(tp_ssm_heads) * ssm_v_dim * ssm_d_state;
        constexpr size_t total_c = size_t(3) * n_ssm * c_sz;
        constexpr size_t total_s = size_t(3) * n_ssm * s_sz;
        float *cp = h_stage;
        float *sp = h_stage + total_c;
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            for (const auto &b : ranks[r]->blocks) {
                if (b->ssm) {
                    b->capture_ssm(ranks[r]->stream, cp, sp, from_anchor);
                    cp += c_sz;
                    sp += s_sz;
                }
            }
        }
        for (int r = 0; r < 3; ++r) { ScopedDevice d(r); ranks[r]->stream.sync(); }
        out.conv.resize(total_c);
        out.state.resize(total_s);
        std::memcpy(out.conv.data(), h_stage, total_c * sizeof(float));
        std::memcpy(out.state.data(), h_stage + total_c, total_s * sizeof(float));
    }

    void restore_ssm(const SsmSnapshot &in, int new_pos, bool to_anchor = false) {
        constexpr int n_ssm = 32;
        constexpr size_t c_sz = size_t(ssm_d_conv - 1) * tp_ssm_channels;
        constexpr size_t s_sz = size_t(tp_ssm_heads) * ssm_v_dim * ssm_d_state;
        constexpr size_t total_c = size_t(3) * n_ssm * c_sz;
        constexpr size_t total_s = size_t(3) * n_ssm * s_sz;
        std::memcpy(h_stage, in.conv.data(), total_c * sizeof(float));
        std::memcpy(h_stage + total_c, in.state.data(), total_s * sizeof(float));
        const float *cp = h_stage;
        const float *sp = h_stage + total_c;
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            for (auto &b : ranks[r]->blocks) {
                if (b->ssm) {
                    b->restore_ssm(ranks[r]->stream, cp, sp, to_anchor);
                    cp += c_sz;
                    sp += s_sz;
                }
            }
        }
        for (int r = 0; r < 3; ++r) { ScopedDevice d(r); ranks[r]->stream.sync(); }
        pos = new_pos;
        mtp_pos = 0;
    }

    void spill_slot(const std::vector<int> &ids, SlotSnapshot &out) const {
        out.ids = ids;
        capture_ssm(out.ssm, true);
        const int n_toks = int(ids.size());
        const size_t per_layer = size_t(n_toks) * (2 * attn_head_dim + idx_dim);
        out.kv.resize(size_t(8) * per_layer);
        _Float16 *dst = out.kv.data();
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            for (const auto &b : ranks[r]->blocks) {
                if (b->attn) {
                    b->capture_kv(ranks[r]->stream, n_toks, dst);
                    dst += per_layer;
                }
            }
        }
        for (int r = 0; r < 3; ++r) { ScopedDevice d(r); ranks[r]->stream.sync(); }
    }

    void restore_slot(const SlotSnapshot &in) {
        const int n_toks = int(in.ids.size());
        const size_t per_layer = size_t(n_toks) * (2 * attn_head_dim + idx_dim);
        const _Float16 *src = in.kv.data();
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            for (auto &b : ranks[r]->blocks) {
                if (b->attn) {
                    b->restore_kv(ranks[r]->stream, n_toks, src);
                    src += per_layer;
                }
            }
        }
        for (int r = 0; r < 3; ++r) { ScopedDevice d(r); ranks[r]->stream.sync(); }
        restore_ssm(in.ssm, n_toks, true);
    }

    void restore_slot_checkpoint(const SlotSnapshot &in, int cp) {
        const int stride_toks = int(in.ids.size());
        const size_t stride = size_t(stride_toks) * (2 * attn_head_dim + idx_dim);
        const _Float16 *src = in.kv.data();
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            for (auto &b : ranks[r]->blocks) {
                if (b->attn) {
                    b->restore_kv(ranks[r]->stream, cp, src, stride_toks);
                    src += stride;
                }
            }
        }
        for (int r = 0; r < 3; ++r) { ScopedDevice d(r); ranks[r]->stream.sync(); }
        restore_ssm(in.checkpoints.at(cp), cp, false);
    }

    int decode_mtp_round(int &tok, int &last_h_row, std::vector<int> &out, int limit, int &accepted,
                         std::mt19937 *rng = nullptr, float temperature = 1.f, float top_p = 0.95f,
                         int top_k = 64, float min_p = 0.f) {
        update_thinking_state(&tok, 1);
        sync_mtp_h(last_h_row);
        const int draft = propose_tp(tok, 0, mtp_pos++, true);
        const int pair[2] = {tok, draft};
        forward_tile(pair, 2);
        int t[2]{};
        if (!rng) {
            project_argmax_n<2>(t);
        } else {
            const int k = std::clamp(top_k > 0 ? top_k : 64, 1, 64);
            project_sample_n<2>(t, k, *rng, temperature, top_p, 0, min_p);
        }
        out.push_back(t[0]);
        if (t[0] == 2 || (lora_think_only && t[0] == 35) || int(out.size()) >= limit) {
            rollback_all(0);
            pos -= 1;
            mtp_pos -= 1;
            tok = t[0];
            last_h_row = 0;
            return 1;
        }
        if (t[0] != draft) {
            rollback_all(0);
            pos -= 1;
            mtp_pos -= 1;
            tok = t[0];
            last_h_row = 0;
            return 1;
        }
        ++accepted;
        out.push_back(t[1]);
        tok = t[1];
        last_h_row = 1;
        return 2;
    }

    int prefill_slice(const int *ids, int count) {
        if (lora_think_only) set_lora_gate(0.f);
        int last_n = 0;
        for (int off = 0; off < count; ) {
            const int rem = count - off;
            const int n = rem >= tp_max_batch ? tp_max_batch : (rem >= 16 ? (rem / 16) * 16 : rem);
            forward_tile(ids + off, n);
            off += n;
            last_n = n;
        }
        update_thinking_state(ids, count);
        return last_n;
    }

    int prefill(const std::vector<int> &prompt) {
        const int last_n = prefill_slice(prompt.data(), int(prompt.size()));
        return project_row(last_n - 1);
    }

    void read_logits(std::vector<float> &out) const {
        out.resize(n_vocab);
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            ranks[r]->head->logits.read(ranks[r]->stream, out.data() + tp_vocab_off[r], size_t(tp_vocab_cnt[r]));
        }
    }

    int project_row(int row, std::mt19937 *rng = nullptr, float temperature = 1.f,
                    float top_p = 0.95f, int top_k = 64, float min_p = 0.f,
                    int n_logprobs = 0, std::vector<std::pair<uint32_t, float>> *lp_out = nullptr) {
        if (n_logprobs > 0 && lp_out) {
            const int k_samp = rng ? std::clamp(top_k > 0 ? top_k : 64, 1, 64) : 1;
            const int k = std::clamp(std::max(k_samp, n_logprobs), 1, 64);
            for (int r = 0; r < 3; ++r) {
                ScopedDevice d(r);
                const float *src = ranks[r]->scratch.streams.data() + size_t(row) * n_streams * n_embd;
                ranks[r]->head->launch_topk<1>(ranks[r]->stream, src, k, row == 0);
                ranks[r]->head->launch_logsumexp(ranks[r]->stream);
                engine::hip::check(hipMemcpyAsync(ranks[r]->h_topk, ranks[r]->head->topk.data(),
                                                  size_t(k) * sizeof(Pick), hipMemcpyDeviceToHost, ranks[r]->stream.get()));
                engine::hip::check(hipMemcpyAsync(ranks[r]->h_lse, ranks[r]->head->lse_out.data(),
                                                  sizeof(LsePair), hipMemcpyDeviceToHost, ranks[r]->stream.get()));
            }
            for (int r = 0; r < 3; ++r) { ScopedDevice d(r); ranks[r]->stream.sync(); }
            const float m = std::max({ranks[0]->h_lse->max_v, ranks[1]->h_lse->max_v, ranks[2]->h_lse->max_v});
            double sum_e = 0.0;
            for (int r = 0; r < 3; ++r) sum_e += double(ranks[r]->h_lse->sum_e) * std::exp(double(ranks[r]->h_lse->max_v - m));
            const float logZ = m + float(std::log(sum_e));
            Pick all[192];
            std::memcpy(all, ranks[0]->h_topk, size_t(k) * sizeof(Pick));
            std::memcpy(all + k, ranks[1]->h_topk, size_t(k) * sizeof(Pick));
            std::memcpy(all + 2 * k, ranks[2]->h_topk, size_t(k) * sizeof(Pick));
            std::partial_sort(all, all + k, all + 3 * k, [](const Pick &a, const Pick &b) {
                return a.value > b.value || (a.value == b.value && a.id < b.id);
            });
            int chosen = all[0].id;
            float chosen_v = all[0].value;
            if (rng) {
                Pick samp_copy[64];
                std::memcpy(samp_copy, all, size_t(k_samp) * sizeof(Pick));
                chosen = NemoChonkEngine::sample_from_picks(samp_copy, k_samp, *rng, temperature, top_p, min_p);
                for (int i = 0; i < k; ++i) {
                    if (all[i].id == chosen) { chosen_v = all[i].value; break; }
                }
            }
            lp_out->push_back({uint32_t(chosen), chosen_v - logZ});
            const int n_top = n_logprobs - 1;
            for (int i = 0; i < n_top; ++i) lp_out->push_back({uint32_t(all[i].id), all[i].value - logZ});
            return chosen;
        }
        int out[1]{};
        if (!rng) {
            project_argmax_n<1>(out, row);
        } else {
            const int k = std::clamp(top_k > 0 ? top_k : 64, 1, 64);
            project_sample_n<1>(out, k, *rng, temperature, top_p, row, min_p);
        }
        return out[0];
    }

    int decode_one(int token, std::mt19937 *rng = nullptr, float temperature = 1.f,
                   float top_p = 0.95f, int top_k = 64, float min_p = 0.f,
                   int n_logprobs = 0, std::vector<std::pair<uint32_t, float>> *lp_out = nullptr) {
        update_thinking_state(&token, 1);
        forward_tile(&token, 1);
        return project_row(0, rng, temperature, top_p, top_k, min_p, n_logprobs, lp_out);
    }

    // Copy GPU 2's TpHead::norm_x[row] into mtp_head_scratch->norm_x[0] for MtpHead::propose (h_src=0).
    void sync_mtp_h(int row) {
        ScopedDevice d2(2);
        engine::hip::check(hipMemcpyAsync(mtp_head_scratch->norm_x.data(),
                                          ranks[2]->head->norm_x.data() + size_t(row) * n_embd,
                                          size_t(n_embd) * sizeof(float), hipMemcpyDeviceToDevice,
                                          ranks[2]->stream.get()));
    }

    void rollback_all(int slot) {
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            ranks[r]->launch_graph(ranks[r]->rollback_graphs[slot & 1], [&] {
                for (auto &b : ranks[r]->blocks) b->rollback_to(ranks[r]->stream, slot);
            });
        }
    }

    int propose_tp(int tok, int h_src, int pos_mtp, bool need_draft = true) {
        {
            ScopedDevice d2(2);
            auto &st2 = ranks[2]->stream;
            *mtp->h_tok = tok;
            mtp->d_tok.upload(st2, mtp->h_tok, 1);
            mtp->h_pos[0] = {pos_mtp, 1};
            mtp->d_pos.upload(st2, mtp->h_pos, 1);
            if (h_src == 3) {
                engine::hip::check(hipMemcpyAsync(mtp->prev_res.data(), mtp->res_buf.data(), n_embd * sizeof(float),
                                                  hipMemcpyDeviceToDevice, st2.get()));
            }
            mtp->launch_step(st2, *mtp_sc, *mtp_head_scratch, h_src, (pos_mtp + 1) > idx_top_k, need_draft,
                             mtp->d_tok.data(), mtp->d_pos.data(), nullptr, false);
            if (!need_draft) return -1;
            engine::hip::check(hipEventRecord(ranks[2]->ev, st2.get()));
        }
        const Activation *act_src = mtp_head_scratch->act.data();
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            auto &st = ranks[r]->stream;
            if (r != 2) engine::hip::check(hipStreamWaitEvent(st.get(), ranks[2]->ev, 0));
            ranks[r]->head->launch_draft_argmax(st, act_src);
            engine::hip::check(hipMemcpyAsync(ranks[r]->h_best, ranks[r]->head->best.data(),
                                              sizeof(Pick), hipMemcpyDeviceToHost, st.get()));
        }
        for (int r = 0; r < 3; ++r) { ScopedDevice d(r); ranks[r]->stream.sync(); }
        Pick cand[3] = {ranks[0]->h_best[0], ranks[1]->h_best[0], ranks[2]->h_best[0]};
        return merge_argmax_3(cand);
    }

    int decode_mtp2_round(int &tok, int &last_h_row, std::vector<int> &out, int limit, int &accepted,
                          std::mt19937 *rng = nullptr, float temperature = 1.f, float top_p = 0.95f,
                          int top_k = 64, float min_p = 0.f) {
        const Activation *act_src = mtp_head_scratch->act.data();
        const int p0 = mtp_pos, p1 = mtp_pos + 1;
        mtp_pos += 2;
        // Stage 1 (zero host sync): GPU 2 sync_mtp_h + MTP step 1 -> all 3 GPUs argmax(d1).
        {
            ScopedDevice d2(2);
            auto &st2 = ranks[2]->stream;
            engine::hip::check(hipMemcpyAsync(mtp_head_scratch->norm_x.data(),
                                              ranks[2]->head->norm_x.data() + size_t(last_h_row) * n_embd,
                                              size_t(n_embd) * sizeof(float), hipMemcpyDeviceToDevice, st2.get()));
            *mtp->h_tok = tok;
            mtp->d_tok.upload(st2, mtp->h_tok, 1);
            mtp->h_pos[0] = {p0, 1};
            mtp->d_pos.upload(st2, mtp->h_pos, 1);
            mtp->launch_step(st2, *mtp_sc, *mtp_head_scratch, 0, (p0 + 1) > idx_top_k, true,
                             mtp->d_tok.data(), mtp->d_pos.data(), nullptr, false);
            engine::hip::check(hipEventRecord(ranks[2]->ev, st2.get()));
        }
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            auto &st = ranks[r]->stream;
            if (r != 2) engine::hip::check(hipStreamWaitEvent(st.get(), ranks[2]->ev, 0));
            ranks[r]->head->launch_draft_argmax(st, act_src);
            if (r != 2) engine::hip::check(hipEventRecord(ranks[r]->ev2, st.get()));
        }
        // Stage 2 (zero host sync): GPU 2 merges d1 over BAR -> MTP step 2 -> all 3 GPUs argmax(d2).
        {
            ScopedDevice d2(2);
            auto &st2 = ranks[2]->stream;
            engine::hip::check(hipStreamWaitEvent(st2.get(), ranks[0]->ev2, 0));
            engine::hip::check(hipStreamWaitEvent(st2.get(), ranks[1]->ev2, 0));
            p2p_merge_argmax3_dev<<<1, 1, 0, st2.get()>>>(
                ranks[0]->head->best.data(), ranks[1]->head->best.data(), ranks[2]->head->best.data(),
                d_mtp_d1->data());
            mtp->h_pos[1] = {p1, 1};
            engine::hip::check(hipMemcpyAsync(mtp->d_pos.data(), mtp->h_pos + 1, sizeof(Position),
                                              hipMemcpyHostToDevice, st2.get()));
            engine::hip::check(hipMemcpyAsync(mtp->prev_res.data(), mtp->res_buf.data(), n_embd * sizeof(float),
                                              hipMemcpyDeviceToDevice, st2.get()));
            mtp->launch_step(st2, *mtp_sc, *mtp_head_scratch, 3, (p1 + 1) > idx_top_k, true,
                             d_mtp_d1->data(), mtp->d_pos.data(), nullptr, false);
            engine::hip::check(hipEventRecord(ranks[2]->ev, st2.get()));
        }
        for (int r = 0; r < 3; ++r) {
            ScopedDevice d(r);
            auto &st = ranks[r]->stream;
            if (r != 2) engine::hip::check(hipStreamWaitEvent(st.get(), ranks[2]->ev, 0));
            ranks[r]->head->launch_draft_argmax(st, act_src);
            if (r != 0) engine::hip::check(hipEventRecord(ranks[r]->ev2, st.get()));
        }
        // Stage 3 (zero host sync): GPU 0 merges [tok, d1, d2] directly into d_ids + async D2H of [d1, d2].
        {
            ScopedDevice d0(0);
            auto &st0 = ranks[0]->stream;
            engine::hip::check(hipStreamWaitEvent(st0.get(), ranks[1]->ev2, 0));
            engine::hip::check(hipStreamWaitEvent(st0.get(), ranks[2]->ev2, 0));
            p2p_merge_triple_dev<<<1, 1, 0, st0.get()>>>(
                tok, d_mtp_d1->data(),
                ranks[0]->head->best.data(), ranks[1]->head->best.data(), ranks[2]->head->best.data(),
                d_ids->data(), d_drafts->data());
            engine::hip::check(hipMemcpyAsync(h_drafts, d_drafts->data(), 2 * sizeof(int),
                                              hipMemcpyDeviceToHost, st0.get()));
        }
        forward_tile(nullptr, 3, /*ids_on_device=*/true);
        int t[3]{};
        if (!rng) {
            project_argmax_n<3>(t);
        } else {
            const int k = std::clamp(top_k > 0 ? top_k : 64, 1, 64);
            project_sample_n<3>(t, k, *rng, temperature, top_p, 0, min_p);
        }
        const int d1 = h_drafts[0], d2 = h_drafts[1];
        out.push_back(t[0]);
        if (t[0] == 2 || int(out.size()) >= limit) {
            rollback_all(0);
            pos -= 2;
            mtp_pos -= 2;
            tok = t[0];
            last_h_row = 0;
            return 1;
        }
        if (t[0] != d1) {
            rollback_all(0);
            pos -= 2;
            mtp_pos -= 2;
            tok = t[0];
            last_h_row = 0;
            return 1;
        }
        ++accepted;
        out.push_back(t[1]);
        if (t[1] == 2 || int(out.size()) >= limit) {
            rollback_all(1);
            pos -= 1;
            mtp_pos -= 1;
            tok = t[1];
            last_h_row = 1;
            return 2;
        }
        if (t[1] != d2) {
            rollback_all(1);
            pos -= 1;
            mtp_pos -= 1;
            tok = t[1];
            last_h_row = 1;
            return 2;
        }
        ++accepted;
        out.push_back(t[2]);
        tok = t[2];
        last_h_row = 2;
        return 3;
    }
};

} // namespace engine::nemochonk::hip
