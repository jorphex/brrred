#pragma once

#include "kernels.cuh"
#include "lora.hpp"
#include "weights.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace engine::nemochonk::hip {

using engine::hip::Buffer;
using engine::hip::Stream;

class ScopedDevice {
    int prev = 0;
public:
    explicit ScopedDevice(int dev) {
        engine::hip::check(hipGetDevice(&prev));
        engine::hip::check(hipSetDevice(dev));
    }
    ScopedDevice(const ScopedDevice &) = delete;
    ~ScopedDevice() { engine::hip::cleanup(hipSetDevice(prev)); }
};

// One shared scratch pool per GPU (all layers on a GPU run strictly sequentially).
struct PartitionScratch {
    Buffer<float> streams{size_t(max_batch) * n_streams * n_embd};
    Buffer<float> norm_x{size_t(max_batch) * n_embd};
    Buffer<float> shortcut_x{size_t(max_batch) * n_embd};
    Buffer<float> branch_out{size_t(max_batch) * n_embd};
    Buffer<float> ffn_out{size_t(max_batch) * n_embd};
    Buffer<Activation> act_embd{size_t(max_batch) * (n_embd / 32)};
    Buffer<Activation> act_shortcut{size_t(max_batch) * (n_embd / 32)};
    Buffer<Activation> act_inner{size_t(max_batch) * (dense_inner / 32)};
    Buffer<float> dense_mid{size_t(max_batch) * dense_inner};

    // SSM scratch
    Buffer<float> ssm_q{size_t(max_batch) * ssm_heads * ssm_d_state};
    Buffer<float> ssm_k{size_t(max_batch) * ssm_heads * ssm_d_state * ssm_r};
    Buffer<float> ssm_v{size_t(max_batch) * ssm_heads * ssm_v_dim * ssm_r};
    Buffer<float> ssm_mixed{size_t(max_batch) * ssm_channels};
    Buffer<float> ssm_alpha{size_t(max_batch) * ssm_heads};
    Buffer<float> ssm_beta{size_t(max_batch) * ssm_heads * ssm_r};
    Buffer<float> ssm_gate{size_t(max_batch) * ssm_inner};
    Buffer<float> ssm_core{size_t(max_batch) * ssm_inner};

    // Attention + Indexer scratch
    Buffer<float> attn_q{size_t(max_batch) * attn_heads * attn_head_dim};
    Buffer<float> attn_k{size_t(max_batch) * attn_head_dim};
    Buffer<float> attn_v{size_t(max_batch) * attn_head_dim};
    Buffer<float> idx_k_raw{size_t(max_batch) * idx_dim};
    Buffer<float> idx_q{size_t(max_batch) * idx_heads * idx_dim};
    Buffer<float> idx_w{size_t(max_batch) * idx_heads};
    Buffer<float> idx_scores{size_t(max_batch) * max_context};
    Buffer<int> idx_selected{size_t(max_batch) * idx_top_k};

    // MoE scratch
    Buffer<float> moe_logits{size_t(max_batch) * n_experts};
    Buffer<int> moe_ids{size_t(max_batch) * n_active};
    Buffer<float> moe_weights{size_t(max_batch) * n_active};
    Buffer<int> moe_counts{n_experts};
    Buffer<int> moe_members{size_t(n_experts) * max_batch};
    Buffer<float> moe_latent_in{size_t(max_batch) * moe_latent};
    Buffer<Activation> moe_latent_q{size_t(max_batch) * (moe_latent / 32)};
    Buffer<float> moe_mid{size_t(max_batch) * n_active * moe_inner};
    Buffer<Activation> moe_mid_q{size_t(max_batch) * n_active * (moe_inner / 32)};
    Buffer<float> moe_down{size_t(max_batch) * n_active * moe_latent};
    Buffer<float> moe_routed_out{size_t(max_batch) * n_embd};
    Buffer<float> lora_mid{size_t(max_batch) * max_lora_rank};
};

struct SsmWeights {
    Buffer<Weight> wq{size_t(ssm_heads * ssm_d_state) * (n_embd / 32)};
    Buffer<Weight> wk{size_t(ssm_heads * ssm_d_state * ssm_r) * (n_embd / 32)};
    Buffer<Weight> wv{size_t(ssm_heads * ssm_v_dim * ssm_r) * (n_embd / 32)};
    Buffer<Weight> wg{size_t(ssm_inner) * (n_embd / 32)};
    Buffer<Weight> wo{size_t(n_embd) * (ssm_inner / 32)};
    Buffer<Weight> ssm_alpha{size_t(ssm_heads) * (n_embd / 32)};
    Buffer<Weight> ssm_beta{size_t(ssm_heads * ssm_r) * (n_embd / 32)};
    Buffer<float> ssm_conv1d{size_t(ssm_channels) * ssm_d_conv};
    Buffer<float> ssm_a{ssm_heads}, ssm_dt_b{ssm_heads}, ssm_norm{ssm_inner};
    // Persistent recurrent state + 2-slot speculative rollback snapshot + VRAM prompt anchor
    Buffer<float> conv_buf{size_t(ssm_d_conv - 1) * ssm_channels};
    Buffer<float> state{size_t(ssm_heads) * ssm_v_dim * ssm_d_state};
    Buffer<float> snap_conv{size_t(2) * (ssm_d_conv - 1) * ssm_channels};
    Buffer<float> snap_state{size_t(2) * ssm_heads * ssm_v_dim * ssm_d_state};
    Buffer<float> anchor_conv{size_t(ssm_d_conv - 1) * ssm_channels};
    Buffer<float> anchor_state{size_t(ssm_heads) * ssm_v_dim * ssm_d_state};
};

struct SsmSnapshot {
    std::vector<float> conv;
    std::vector<float> state;
};

struct SlotSnapshot {
    std::vector<int> ids;
    SsmSnapshot ssm;
    std::vector<_Float16> kv;
    std::map<int, SsmSnapshot> checkpoints;
};

struct AttnWeights {
    Buffer<Weight> wq{size_t(attn_heads * attn_head_dim) * (n_embd / 32)};
    Buffer<Weight> wk{size_t(attn_head_dim) * (n_embd / 32)};
    Buffer<Weight> wv{size_t(attn_head_dim) * (n_embd / 32)};
    Buffer<Weight> wo{size_t(n_embd) * (attn_heads * attn_head_dim / 32)};
    Buffer<Weight> idx_k{size_t(idx_dim) * (n_embd / 32)};
    Buffer<Weight> idx_q_b{size_t(idx_heads * idx_dim) * (n_embd / 32)};
    Buffer<uint16_t> idx_proj{size_t(idx_heads) * n_embd};
    Buffer<float> idx_k_norm{idx_dim}, idx_k_norm_b{idx_dim};
    Buffer<float> idx_q_norm{n_embd}, idx_q_norm_b{n_embd};
    // Persistent 262K KV + Indexer K cache (FP16)
    Buffer<_Float16> k_cache{size_t(max_context) * attn_head_dim};
    Buffer<_Float16> v_cache{size_t(max_context) * attn_head_dim};
    Buffer<_Float16> idx_k_cache{size_t(max_context) * idx_dim};
};

struct DenseFfnWeights {
    Buffer<Weight> up{size_t(dense_inner) * (n_embd / 32)};
    Buffer<Weight> down{size_t(n_embd) * (dense_inner / 32)};
};

struct MoeWeights {
    Buffer<float> hc_moe_read{n_streams};
    Buffer<float> pre_exp_norm{n_embd};
    Buffer<float> gate_inp{size_t(n_experts) * n_embd};
    Buffer<float> exp_probs_b{n_experts};
    Buffer<Weight> latent_down{size_t(moe_latent) * (n_embd / 32)};
    Buffer<Weight> latent_up{size_t(n_embd) * (moe_latent / 32)};
    Buffer<float> routed_norm{moe_latent};
    Buffer<MXFP4> up_exps{size_t(n_experts) * moe_inner * (moe_latent / 32)};
    Buffer<MXFP4> down_exps{size_t(n_experts) * moe_latent * (moe_inner / 32)};
    Buffer<Weight> up_shexp{size_t(moe_inner) * (n_embd / 32)};
    Buffer<Weight> down_shexp{size_t(n_embd) * (moe_inner / 32)};
};

struct Block {
    int index = 0;
    Buffer<float> attn_norm{n_embd};
    Buffer<float> hc_attn_read{n_streams}, hc_attn_write{n_streams};
    Buffer<uint16_t> hc_attn_mix{n_streams * n_streams};
    std::unique_ptr<SsmWeights> ssm;
    std::unique_ptr<AttnWeights> attn;

    std::unique_ptr<Buffer<float>> ffn_norm, hc_ffn_read, hc_ffn_write;
    std::unique_ptr<Buffer<uint16_t>> hc_ffn_mix;
    std::unique_ptr<DenseFfnWeights> dense;
    std::unique_ptr<MoeWeights> moe;
    std::unique_ptr<LoraPair> lora_wq, lora_wk, lora_wv, lora_wo;
    std::unique_ptr<LoraPair> lora_up, lora_down, lora_latent_down, lora_latent_up, lora_up_shexp, lora_down_shexp;

    void load(const Stream &s, Weights &w, int il, LoraAdapter *lora = nullptr) {
        index = il;
        const std::string p = "blk." + std::to_string(il) + ".";
        w.upload(s, attn_norm, p + "attn_norm.weight", 0);
        w.upload(s, hc_attn_read, p + "hc_attn_read.weight", 0);
        w.upload(s, hc_attn_write, p + "hc_attn_write.weight", 0);
        w.upload(s, hc_attn_mix, p + "hc_attn_mix.weight", 30);

        if (is_attn_layer(il)) {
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
                lora_wq = lora->load_pair(s, p + "attn_q.weight", n_embd, attn_heads * attn_head_dim);
                lora_wk = lora->load_pair(s, p + "attn_k.weight", n_embd, attn_head_dim);
                lora_wv = lora->load_pair(s, p + "attn_v.weight", n_embd, attn_head_dim);
                lora_wo = lora->load_pair(s, p + "attn_output.weight", attn_heads * attn_head_dim, n_embd);
            }
        } else {
            ssm = std::make_unique<SsmWeights>();
            w.upload(s, ssm->wq, p + "attn_q.weight", 8);
            w.upload(s, ssm->wk, p + "attn_k.weight", 8);
            w.upload(s, ssm->wv, p + "attn_v.weight", 8);
            w.upload(s, ssm->wg, p + "attn_gate.weight", 8);
            w.upload(s, ssm->wo, p + "attn_output.weight", 8);
            w.upload(s, ssm->ssm_alpha, p + "ssm_alpha.weight", 8);
            w.upload(s, ssm->ssm_beta, p + "ssm_beta.weight", 8);
            w.upload(s, ssm->ssm_conv1d, p + "ssm_conv1d.weight", 0);
            w.upload(s, ssm->ssm_a, p + "ssm_a.weight", 0);
            w.upload(s, ssm->ssm_dt_b, p + "ssm_dt.bias", 0);
            w.upload(s, ssm->ssm_norm, p + "ssm_norm.weight", 0);
            if (lora) {
                lora_wo = lora->load_pair(s, p + "attn_output.weight", ssm_inner, n_embd);
            }
        }

        if (!is_no_ffn_layer(il)) {
            ffn_norm = std::make_unique<Buffer<float>>(n_embd);
            hc_ffn_read = std::make_unique<Buffer<float>>(n_streams);
            hc_ffn_write = std::make_unique<Buffer<float>>(n_streams);
            hc_ffn_mix = std::make_unique<Buffer<uint16_t>>(n_streams * n_streams);
            w.upload(s, *ffn_norm, p + "ffn_norm.weight", 0);
            w.upload(s, *hc_ffn_read, p + "hc_ffn_read.weight", 0);
            w.upload(s, *hc_ffn_write, p + "hc_ffn_write.weight", 0);
            w.upload(s, *hc_ffn_mix, p + "hc_ffn_mix.weight", 30);
            if (is_dense_layer(il)) {
                dense = std::make_unique<DenseFfnWeights>();
                w.upload(s, dense->up, p + "ffn_up.weight", 8);
                w.upload(s, dense->down, p + "ffn_down.weight", 8);
                if (lora) {
                    lora_up = lora->load_pair(s, p + "ffn_up.weight", n_embd, dense_inner);
                    lora_down = lora->load_pair(s, p + "ffn_down.weight", dense_inner, n_embd);
                }
            } else {
                moe = std::make_unique<MoeWeights>();
                w.upload(s, moe->hc_moe_read, p + "hc_moe_read.weight", 0);
                w.upload(s, moe->pre_exp_norm, p + "ffn_pre_exp_norm.weight", 0);
                w.upload(s, moe->gate_inp, p + "ffn_gate_inp.weight", 0);
                w.upload(s, moe->exp_probs_b, p + "exp_probs_b.bias", 0);
                w.upload(s, moe->latent_down, p + "ffn_latent_down.weight", 8);
                w.upload(s, moe->latent_up, p + "ffn_latent_up.weight", 8);
                w.upload(s, moe->routed_norm, p + "ffn_routed_norm.weight", 0);
                w.upload(s, moe->up_exps, p + "ffn_up_exps.weight", 39);
                w.upload(s, moe->down_exps, p + "ffn_down_exps.weight", 39);
                w.upload(s, moe->up_shexp, p + "ffn_up_shexp.weight", 8);
                w.upload(s, moe->down_shexp, p + "ffn_down_shexp.weight", 8);
                if (lora) {
                    lora_latent_down = lora->load_pair(s, p + "ffn_latent_down.weight", n_embd, moe_latent);
                    lora_latent_up = lora->load_pair(s, p + "ffn_latent_up.weight", moe_latent, n_embd);
                    lora_up_shexp = lora->load_pair(s, p + "ffn_up_shexp.weight", n_embd, moe_inner);
                    lora_down_shexp = lora->load_pair(s, p + "ffn_down_shexp.weight", moe_inner, n_embd);
                }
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
        if (ssm) {
            const size_t c_sz = ssm->conv_buf.size();
            const size_t s_sz = ssm->state.size();
            engine::hip::check(hipMemcpyAsync(ssm->conv_buf.data(), ssm->snap_conv.data() + size_t(slot) * c_sz,
                                              c_sz * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
            engine::hip::check(hipMemcpyAsync(ssm->state.data(), ssm->snap_state.data() + size_t(slot) * s_sz,
                                              s_sz * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
        }
    }

    void save_anchor(const Stream &s) {
        if (ssm) {
            engine::hip::check(hipMemcpyAsync(ssm->anchor_conv.data(), ssm->conv_buf.data(),
                                              ssm->conv_buf.size() * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
            engine::hip::check(hipMemcpyAsync(ssm->anchor_state.data(), ssm->state.data(),
                                              ssm->state.size() * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
        }
    }

    void restore_anchor(const Stream &s) {
        if (ssm) {
            engine::hip::check(hipMemcpyAsync(ssm->conv_buf.data(), ssm->anchor_conv.data(),
                                              ssm->conv_buf.size() * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
            engine::hip::check(hipMemcpyAsync(ssm->state.data(), ssm->anchor_state.data(),
                                              ssm->state.size() * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
        }
    }

    void capture_ssm(const Stream &s, float *conv_dst, float *state_dst, bool from_anchor) const {
        if (ssm) {
            const auto &c = from_anchor ? ssm->anchor_conv : ssm->conv_buf;
            const auto &st = from_anchor ? ssm->anchor_state : ssm->state;
            engine::hip::check(hipMemcpyAsync(conv_dst, c.data(), c.size() * sizeof(float), hipMemcpyDeviceToHost, s.get()));
            engine::hip::check(hipMemcpyAsync(state_dst, st.data(), st.size() * sizeof(float), hipMemcpyDeviceToHost, s.get()));
        }
    }

    void restore_ssm(const Stream &s, const float *conv_src, const float *state_src, bool to_anchor) {
        if (ssm) {
            engine::hip::check(hipMemcpyAsync(ssm->conv_buf.data(), conv_src, ssm->conv_buf.size() * sizeof(float), hipMemcpyHostToDevice, s.get()));
            engine::hip::check(hipMemcpyAsync(ssm->state.data(), state_src, ssm->state.size() * sizeof(float), hipMemcpyHostToDevice, s.get()));
            if (to_anchor) {
                engine::hip::check(hipMemcpyAsync(ssm->anchor_conv.data(), ssm->conv_buf.data(), ssm->conv_buf.size() * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
                engine::hip::check(hipMemcpyAsync(ssm->anchor_state.data(), ssm->state.data(), ssm->state.size() * sizeof(float), hipMemcpyDeviceToDevice, s.get()));
            }
        }
    }

    bool has_ssm() const { return bool(ssm); }
    bool has_attn() const { return bool(attn); }

    void capture_kv(const Stream &s, int n_toks, _Float16 *dst) const {
        if (!attn || n_toks <= 0) return;
        const size_t kv_n = size_t(n_toks) * attn_head_dim;
        const size_t idx_n = size_t(n_toks) * idx_dim;
        engine::hip::check(hipMemcpyAsync(dst, attn->k_cache.data(), kv_n * sizeof(_Float16), hipMemcpyDeviceToHost, s.get()));
        engine::hip::check(hipMemcpyAsync(dst + kv_n, attn->v_cache.data(), kv_n * sizeof(_Float16), hipMemcpyDeviceToHost, s.get()));
        engine::hip::check(hipMemcpyAsync(dst + 2 * kv_n, attn->idx_k_cache.data(), idx_n * sizeof(_Float16), hipMemcpyDeviceToHost, s.get()));
    }

    void restore_kv(const Stream &s, int n_toks, const _Float16 *src, int stride_toks = 0) {
        if (!attn || n_toks <= 0) return;
        const int st = stride_toks ? stride_toks : n_toks;
        const size_t kv_n = size_t(n_toks) * attn_head_dim;
        const size_t idx_n = size_t(n_toks) * idx_dim;
        const size_t kv_s = size_t(st) * attn_head_dim;
        engine::hip::check(hipMemcpyAsync(attn->k_cache.data(), src, kv_n * sizeof(_Float16), hipMemcpyHostToDevice, s.get()));
        engine::hip::check(hipMemcpyAsync(attn->v_cache.data(), src + kv_s, kv_n * sizeof(_Float16), hipMemcpyHostToDevice, s.get()));
        engine::hip::check(hipMemcpyAsync(attn->idx_k_cache.data(), src + 2 * kv_s, idx_n * sizeof(_Float16), hipMemcpyHostToDevice, s.get()));
    }

    void forward(hipStream_t s, PartitionScratch &sc, const Position *d_pos, int n, bool sparse_attn) const {
        // 1. Read pre-attention stream + optional pre-attention MoE shortcut
        hc_read_norm<<<n, 256, 0, s>>>(sc.streams.data(), hc_attn_read.data(), attn_norm.data(),
                                       sc.norm_x.data(), sc.act_embd.data());
        engine::hip::check(hipGetLastError());
        if (moe) {
            hc_read_norm<<<n, 256, 0, s>>>(sc.streams.data(), moe->hc_moe_read.data(), moe->pre_exp_norm.data(),
                                           sc.shortcut_x.data(), sc.act_shortcut.data());
            engine::hip::check(hipGetLastError());
        }

        // 2. SSM or MQA Attention branch
        if (ssm) {
            run_q8<n_embd, ssm_heads * ssm_d_state>(s, ssm->wq.data(), sc.act_embd.data(), sc.ssm_q.data(), n);
            run_q8<n_embd, ssm_heads * ssm_d_state * ssm_r>(s, ssm->wk.data(), sc.act_embd.data(), sc.ssm_k.data(), n);
            run_q8<n_embd, ssm_heads * ssm_v_dim * ssm_r>(s, ssm->wv.data(), sc.act_embd.data(), sc.ssm_v.data(), n);
            run_q8<n_embd, ssm_heads>(s, ssm->ssm_alpha.data(), sc.act_embd.data(), sc.ssm_alpha.data(), n);
            run_q8<n_embd, ssm_heads * ssm_r>(s, ssm->ssm_beta.data(), sc.act_embd.data(), sc.ssm_beta.data(), n);
            run_q8<n_embd, ssm_inner>(s, ssm->wg.data(), sc.act_embd.data(), sc.ssm_gate.data(), n);

            gdp_conv_silu<<<(ssm_channels + 255) / 256, 256, 0, s>>>(
                sc.ssm_q.data(), sc.ssm_k.data(), sc.ssm_v.data(),
                ssm->ssm_conv1d.data(), ssm->conv_buf.data(),
                (n == 2 || n == 3) ? ssm->snap_conv.data() : nullptr, sc.ssm_mixed.data(), n);
            engine::hip::check(hipGetLastError());
            gdp_l2_norm<<<dim3((1 + ssm_r) * ssm_heads, n), 32, 0, s>>>(sc.ssm_mixed.data());
            engine::hip::check(hipGetLastError());
            gdp_recur<<<dim3(4, ssm_heads), 128, 0, s>>>(
                sc.ssm_mixed.data(), sc.ssm_alpha.data(), ssm->ssm_dt_b.data(), ssm->ssm_a.data(),
                sc.ssm_beta.data(), ssm->state.data(),
                (n == 2 || n == 3) ? ssm->snap_state.data() : nullptr, sc.ssm_core.data(), n);
            engine::hip::check(hipGetLastError());
            gdp_gate_norm_pack<<<dim3(ssm_heads, n), ssm_v_dim, 0, s>>>(
                sc.ssm_core.data(), sc.ssm_gate.data(), ssm->ssm_norm.data(), sc.act_inner.data());
            engine::hip::check(hipGetLastError());
            run_q8<ssm_inner, n_embd>(s, ssm->wo.data(), sc.act_inner.data(), sc.branch_out.data(), n);
            apply_lora(s, lora_wo.get(), sc.act_inner.data(), sc.lora_mid.data(), sc.branch_out.data(), n);
        } else {
            run_q8<n_embd, attn_heads * attn_head_dim>(s, attn->wq.data(), sc.act_embd.data(), sc.attn_q.data(), n);
            apply_lora(s, lora_wq.get(), sc.act_embd.data(), sc.lora_mid.data(), sc.attn_q.data(), n);
            run_q8<n_embd, attn_head_dim>(s, attn->wk.data(), sc.act_embd.data(), sc.attn_k.data(), n);
            apply_lora(s, lora_wk.get(), sc.act_embd.data(), sc.lora_mid.data(), sc.attn_k.data(), n);
            run_q8<n_embd, attn_head_dim>(s, attn->wv.data(), sc.act_embd.data(), sc.attn_v.data(), n);
            apply_lora(s, lora_wv.get(), sc.act_embd.data(), sc.lora_mid.data(), sc.attn_v.data(), n);
            kv_append_f16<<<n, attn_head_dim, 0, s>>>(
                sc.attn_k.data(), sc.attn_v.data(), attn->k_cache.data(), attn->v_cache.data(), d_pos);
            engine::hip::check(hipGetLastError());

            // Always append indexer K cache
            run_q8<n_embd, idx_dim>(s, attn->idx_k.data(), sc.act_embd.data(), sc.idx_k_raw.data(), n);
            idx_k_ln_append<<<n, idx_dim, 0, s>>>(
                sc.idx_k_raw.data(), attn->idx_k_norm.data(), attn->idx_k_norm_b.data(),
                attn->idx_k_cache.data(), d_pos);
            engine::hip::check(hipGetLastError());

            if (sparse_attn) {
                idx_q_ln_pack<<<n, 256, 0, s>>>(
                    sc.norm_x.data(), attn->idx_q_norm.data(), attn->idx_q_norm_b.data(), sc.act_embd.data());
                engine::hip::check(hipGetLastError());
                run_q8<n_embd, idx_heads * idx_dim>(s, attn->idx_q_b.data(), sc.act_embd.data(), sc.idx_q.data(), n);
                idx_proj_weights<<<dim3(idx_heads, n), 256, 0, s>>>(
                    sc.norm_x.data(), attn->idx_proj.data(), sc.idx_w.data());
                engine::hip::check(hipGetLastError());
                if (n % 16 == 0) {
                    idx_scores_wmma<<<dim3(n / 16, max_context / 64), dim3(32, 4), 0, s>>>(
                        sc.idx_q.data(), sc.idx_w.data(), attn->idx_k_cache.data(), d_pos, sc.idx_scores.data());
                } else {
                    idx_scores_batch<<<dim3(n, max_context / 64), 256, 0, s>>>(
                        sc.idx_q.data(), sc.idx_w.data(), attn->idx_k_cache.data(), d_pos, sc.idx_scores.data());
                }
                engine::hip::check(hipGetLastError());
                idx_select_top2048<<<n, 1024, 0, s>>>(sc.idx_scores.data(), d_pos, sc.idx_selected.data());
                engine::hip::check(hipGetLastError());
            }

            // MQA FlashAttention (reuses idx_scores as split-K scratch after selection!)
            mqa_flash_tiles<<<dim3(mqa_splits, n), 32, 0, s>>>(
                sc.attn_q.data(), attn->k_cache.data(), attn->v_cache.data(),
                sc.idx_selected.data(), d_pos, sc.idx_scores.data());
            engine::hip::check(hipGetLastError());
            mqa_flash_merge_pack<<<n * attn_heads, attn_head_dim, 0, s>>>(
                sc.idx_scores.data(), d_pos, sc.act_inner.data());
            engine::hip::check(hipGetLastError());
            run_q8<attn_heads * attn_head_dim, n_embd>(s, attn->wo.data(), sc.act_inner.data(), sc.branch_out.data(), n);
            apply_lora(s, lora_wo.get(), sc.act_inner.data(), sc.lora_mid.data(), sc.branch_out.data(), n);
        }

        hc_write_mix<<<dim3((n_embd + 255) / 256, n), 256, 0, s>>>(
            sc.streams.data(), hc_attn_mix.data(), hc_attn_write.data(), sc.branch_out.data());
        engine::hip::check(hipGetLastError());

        // 3. FFN (Dense or Latent MoE + Shared)
        if (!ffn_norm) return;
        hc_read_norm<<<n, 256, 0, s>>>(sc.streams.data(), hc_ffn_read->data(), ffn_norm->data(),
                                       sc.norm_x.data(), sc.act_embd.data());
        engine::hip::check(hipGetLastError());
        if (dense) {
            run_q8<n_embd, dense_inner>(s, dense->up.data(), sc.act_embd.data(), sc.dense_mid.data(), n);
            apply_lora(s, lora_up.get(), sc.act_embd.data(), sc.lora_mid.data(), sc.dense_mid.data(), n);
            activate_and_pack_q8<<<n * dense_inner / 256, 256, 0, s>>>(sc.dense_mid.data(), sc.act_inner.data());
            engine::hip::check(hipGetLastError());
            run_q8<dense_inner, n_embd>(s, dense->down.data(), sc.act_inner.data(), sc.ffn_out.data(), n);
            apply_lora(s, lora_down.get(), sc.act_inner.data(), sc.lora_mid.data(), sc.ffn_out.data(), n);
        } else {
            // Shared FFN on post-attention norm_x
            run_q8<n_embd, moe_inner>(s, moe->up_shexp.data(), sc.act_embd.data(), sc.dense_mid.data(), n);
            apply_lora(s, lora_up_shexp.get(), sc.act_embd.data(), sc.lora_mid.data(), sc.dense_mid.data(), n);
            activate_and_pack_q8<<<n * moe_inner / 256, 256, 0, s>>>(sc.dense_mid.data(), sc.act_inner.data());
            engine::hip::check(hipGetLastError());
            run_q8<moe_inner, n_embd>(s, moe->down_shexp.data(), sc.act_inner.data(), sc.ffn_out.data(), n);
            apply_lora(s, lora_down_shexp.get(), sc.act_inner.data(), sc.lora_mid.data(), sc.ffn_out.data(), n);

            // Routed Latent MoE on pre-attention shortcut_x
            if (n % 16 == 0) {
                router_wmma<<<dim3(n_experts / 64, n / 16), dim3(32, 4), 0, s>>>(
                    sc.shortcut_x.data(), moe->gate_inp.data(), sc.moe_logits.data());
            } else {
                router_gemv<<<dim3(n_experts, n), 256, 0, s>>>(
                    sc.shortcut_x.data(), moe->gate_inp.data(), sc.moe_logits.data());
            }
            engine::hip::check(hipGetLastError());
            route_top10<<<n, 32, 0, s>>>(
                sc.moe_logits.data(), moe->exp_probs_b.data(), sc.moe_ids.data(), sc.moe_weights.data());
            engine::hip::check(hipGetLastError());

            run_q8<n_embd, moe_latent>(s, moe->latent_down.data(), sc.act_shortcut.data(), sc.moe_latent_in.data(), n);
            apply_lora(s, lora_latent_down.get(), sc.act_shortcut.data(), sc.lora_mid.data(), sc.moe_latent_in.data(), n);
            pack_q8_kernel<<<n * moe_latent / 256, 256, 0, s>>>(sc.moe_latent_in.data(), sc.moe_latent_q.data());
            engine::hip::check(hipGetLastError());

            if (n >= 16) {
                prepare_moe_wide<<<n_experts, 512, 0, s>>>(
                    sc.moe_ids.data(), n, sc.moe_counts.data(), sc.moe_members.data());
                engine::hip::check(hipGetLastError());
                mxfp4_expert_wmma<true><<<dim3(moe_inner / 64, n_experts), dim3(32, 4), 0, s>>>(
                    sc.moe_counts.data(), sc.moe_members.data(), moe->up_exps.data(),
                    sc.moe_latent_q.data(), sc.moe_mid.data());
                engine::hip::check(hipGetLastError());
                pack_q8_kernel<<<n * n_active * moe_inner / 256, 256, 0, s>>>(sc.moe_mid.data(), sc.moe_mid_q.data());
                engine::hip::check(hipGetLastError());
                mxfp4_expert_wmma<false><<<dim3(moe_latent / 64, n_experts), dim3(32, 4), 0, s>>>(
                    sc.moe_counts.data(), sc.moe_members.data(), moe->down_exps.data(),
                    sc.moe_mid_q.data(), sc.moe_down.data());
                engine::hip::check(hipGetLastError());
            } else if (n == 2 || n == 3) {
                prepare_moe_dedup<<<1, 32, 0, s>>>(sc.moe_ids.data(), n * n_active,
                                                   sc.moe_counts.data(), sc.moe_members.data());
                engine::hip::check(hipGetLastError());
                mxfp4_expert_dedup<true><<<dim3(moe_inner / 4, n * n_active), dim3(32, 4), 0, s>>>(
                    sc.moe_counts.data(), sc.moe_members.data(), moe->up_exps.data(),
                    sc.moe_latent_q.data(), sc.moe_mid.data());
                engine::hip::check(hipGetLastError());
                pack_q8_kernel<<<n * n_active * moe_inner / 256, 256, 0, s>>>(sc.moe_mid.data(), sc.moe_mid_q.data());
                engine::hip::check(hipGetLastError());
                mxfp4_expert_dedup<false><<<dim3(moe_latent / 4, n * n_active), dim3(32, 4), 0, s>>>(
                    sc.moe_counts.data(), sc.moe_members.data(), moe->down_exps.data(),
                    sc.moe_mid_q.data(), sc.moe_down.data());
                engine::hip::check(hipGetLastError());
            } else {
                mxfp4_expert_single<true><<<dim3(moe_inner / 4, n * n_active), dim3(32, 4), 0, s>>>(
                    sc.moe_ids.data(), moe->up_exps.data(), sc.moe_latent_q.data(), sc.moe_mid.data());
                engine::hip::check(hipGetLastError());
                pack_q8_kernel<<<n * n_active * moe_inner / 256, 256, 0, s>>>(sc.moe_mid.data(), sc.moe_mid_q.data());
                engine::hip::check(hipGetLastError());
                mxfp4_expert_single<false><<<dim3(moe_latent / 4, n * n_active), dim3(32, 4), 0, s>>>(
                    sc.moe_ids.data(), moe->down_exps.data(), sc.moe_mid_q.data(), sc.moe_down.data());
                engine::hip::check(hipGetLastError());
            }

            moe_combine_norm_pack<<<n, 256, 0, s>>>(
                sc.moe_down.data(), sc.moe_weights.data(), moe->routed_norm.data(), sc.moe_latent_q.data());
            engine::hip::check(hipGetLastError());
            run_q8<moe_latent, n_embd>(s, moe->latent_up.data(), sc.moe_latent_q.data(), sc.moe_routed_out.data(), n);
            apply_lora(s, lora_latent_up.get(), sc.moe_latent_q.data(), sc.lora_mid.data(), sc.moe_routed_out.data(), n);
            add_vec<<<(n * n_embd + 255) / 256, 256, 0, s>>>(sc.ffn_out.data(), sc.moe_routed_out.data(), n * n_embd);
            engine::hip::check(hipGetLastError());
        }
        hc_write_mix<<<dim3((n_embd + 255) / 256, n), 256, 0, s>>>(
            sc.streams.data(), hc_ffn_mix->data(), hc_ffn_write->data(), sc.ffn_out.data());
        engine::hip::check(hipGetLastError());
    }
};

// One GPU's contiguous slice of layers with HIP Graph capture for N=1 decode.
class Partition {
    int dev_id;
    Stream stream;
    PartitionScratch scratch;
    Buffer<Position> d_pos{1};
    Position *h_pos = nullptr;
    std::vector<std::unique_ptr<Block>> blocks;
    struct Graph {
        hipGraphExec_t exec{};
        ~Graph() { if (exec) engine::hip::cleanup(hipGraphExecDestroy(exec)); }
    } decode_graphs[3][2]; // [n-1 for n in 1..3][sparse_attn]

public:
    Partition(int device, int first_layer, int end_layer, Weights &w, LoraAdapter *lora = nullptr)
        : dev_id(device), stream(device) {
        ScopedDevice guard(dev_id);
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&h_pos), sizeof(Position), hipHostMallocPortable));
        for (int il = first_layer; il < end_layer; ++il) {
            auto blk = std::make_unique<Block>();
            blk->load(stream, w, il, lora);
            blocks.push_back(std::move(blk));
        }
    }

    ~Partition() {
        if (h_pos) engine::hip::cleanup(hipHostFree(h_pos));
    }

    int device() const { return dev_id; }
    const Stream &get_stream() const { return stream; }
    PartitionScratch &get_scratch() { return scratch; }

    void reset() {
        ScopedDevice guard(dev_id);
        for (auto &b : blocks) b->reset(stream);
        stream.sync();
    }

    void rollback_to(int slot) {
        ScopedDevice guard(dev_id);
        for (auto &b : blocks) b->rollback_to(stream, slot);
    }

    void save_anchor() {
        ScopedDevice guard(dev_id);
        for (auto &b : blocks) b->save_anchor(stream);
        stream.sync();
    }

    void restore_anchor() {
        ScopedDevice guard(dev_id);
        for (auto &b : blocks) b->restore_anchor(stream);
        stream.sync();
    }

    int count_ssm() const {
        int c = 0;
        for (const auto &b : blocks) c += b->has_ssm();
        return c;
    }

    int count_attn() const {
        int c = 0;
        for (const auto &b : blocks) c += b->has_attn();
        return c;
    }

    void capture_ssm(float *&conv_ptr, float *&state_ptr, bool from_anchor) const {
        ScopedDevice guard(dev_id);
        constexpr size_t c_sz = size_t(ssm_d_conv - 1) * ssm_channels;
        constexpr size_t s_sz = size_t(ssm_heads) * ssm_v_dim * ssm_d_state;
        for (const auto &b : blocks) {
            if (b->has_ssm()) {
                b->capture_ssm(stream, conv_ptr, state_ptr, from_anchor);
                conv_ptr += c_sz;
                state_ptr += s_sz;
            }
        }
        stream.sync();
    }

    void restore_ssm(const float *&conv_ptr, const float *&state_ptr, bool to_anchor) {
        ScopedDevice guard(dev_id);
        constexpr size_t c_sz = size_t(ssm_d_conv - 1) * ssm_channels;
        constexpr size_t s_sz = size_t(ssm_heads) * ssm_v_dim * ssm_d_state;
        for (auto &b : blocks) {
            if (b->has_ssm()) {
                b->restore_ssm(stream, conv_ptr, state_ptr, to_anchor);
                conv_ptr += c_sz;
                state_ptr += s_sz;
            }
        }
        stream.sync();
    }

    void capture_kv(int n_toks, _Float16 *&dst) const {
        ScopedDevice guard(dev_id);
        const size_t per_layer = size_t(n_toks) * (2 * attn_head_dim + idx_dim);
        for (const auto &b : blocks) {
            if (b->has_attn()) {
                b->capture_kv(stream, n_toks, dst);
                dst += per_layer;
            }
        }
        stream.sync();
    }

    void restore_kv(int n_toks, const _Float16 *&src, int stride_toks = 0) {
        ScopedDevice guard(dev_id);
        const int st = stride_toks ? stride_toks : n_toks;
        const size_t stride = size_t(st) * (2 * attn_head_dim + idx_dim);
        for (auto &b : blocks) {
            if (b->has_attn()) {
                b->restore_kv(stream, n_toks, src, st);
                src += stride;
            }
        }
        stream.sync();
    }

    void run(int start_pos, int n) {
        ScopedDevice guard(dev_id);
        *h_pos = {start_pos, n};
        d_pos.upload(stream, h_pos, 1);
        const bool sparse = (start_pos + n) > idx_top_k;
        if (n >= 1 && n <= 3) {
            auto &g = decode_graphs[n - 1][sparse ? 1 : 0].exec;
            if (!g) {
                stream.sync();
                hipGraph_t raw{};
                engine::hip::check(hipStreamBeginCapture(stream.get(), hipStreamCaptureModeThreadLocal));
                try {
                    for (const auto &b : blocks) b->forward(stream.get(), scratch, d_pos.data(), n, sparse);
                } catch (...) {
                    hipGraph_t dummy{};
                    engine::hip::cleanup(hipStreamEndCapture(stream.get(), &dummy));
                    if (dummy) engine::hip::cleanup(hipGraphDestroy(dummy));
                    throw;
                }
                engine::hip::check(hipStreamEndCapture(stream.get(), &raw));
                auto st = hipGraphInstantiate(&g, raw, nullptr, nullptr, 0);
                engine::hip::cleanup(hipGraphDestroy(raw));
                engine::hip::check(st);
            }
            engine::hip::check(hipGraphLaunch(g, stream.get()));
        } else {
            for (const auto &b : blocks) b->forward(stream.get(), scratch, d_pos.data(), n, sparse);
        }
    }
};

struct Head {
    Buffer<float> hc_head_read{n_streams};
    Buffer<float> output_norm{n_embd};
    Buffer<Weight> output{size_t(n_vocab) * (n_embd / 32)};
    Buffer<float> norm_x{3 * n_embd};
    Buffer<Activation> act{3 * (n_embd / 32)};
    Buffer<float> logits{3 * size_t(n_vocab)};
    Buffer<Pick> partials{256}, best{3}, topk{192}, topk_partials{3 * 16 * 64};

    struct Graph {
        hipGraphExec_t exec{};
        const float *streams = nullptr;
        int k = 0;
        void reset() { if (exec) { engine::hip::cleanup(hipGraphExecDestroy(exec)); exec = nullptr; } }
        ~Graph() { reset(); }
    } g_argmax2, g_argmax3, g_topk2, g_topk3;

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

    void load(const Stream &s, Weights &w) {
        w.upload(s, hc_head_read, "hc_head_read.weight", 0);
        w.upload(s, output_norm, "output_norm.weight", 0);
        w.upload(s, output, "output.weight", 8);
    }

    int project_argmax(const Stream &s, const Buffer<float> &streams, int row) {
        const float *src = streams.data() + size_t(row) * n_streams * n_embd;
        hc_read_norm<<<1, 256, 0, s.get()>>>(src, hc_head_read.data(), output_norm.data(), norm_x.data(), act.data());
        engine::hip::check(hipGetLastError());
        q8_gemv_single<n_embd, n_vocab><<<(n_vocab + 15) / 16, 256, 0, s.get()>>>(output.data(), act.data(), logits.data());
        engine::hip::check(hipGetLastError());
        argmax_pass1<<<256, 256, 0, s.get()>>>(logits.data(), partials.data());
        engine::hip::check(hipGetLastError());
        argmax_pass2<<<1, 256, 0, s.get()>>>(partials.data(), best.data());
        engine::hip::check(hipGetLastError());
        Pick p{};
        best.read(s, &p, 1);
        return p.id;
    }

    // Project 2 rows simultaneously using q8_gemv_2 (reads 856 MB output.weight ONCE!).
    std::pair<int, int> project_argmax_2(const Stream &s, const Buffer<float> &streams) {
        run_graph(g_argmax2, s, streams.data(), 0, [&] {
            hc_read_norm<<<2, 256, 0, s.get()>>>(streams.data(), hc_head_read.data(), output_norm.data(), norm_x.data(), act.data());
            engine::hip::check(hipGetLastError());
            q8_gemv_n<n_embd, n_vocab, 2><<<n_vocab / 16, 256, 0, s.get()>>>(output.data(), act.data(), logits.data());
            engine::hip::check(hipGetLastError());
            for (int r = 0; r < 2; ++r) {
                argmax_pass1<<<256, 256, 0, s.get()>>>(logits.data() + size_t(r) * n_vocab, partials.data());
                engine::hip::check(hipGetLastError());
                argmax_pass2<<<1, 256, 0, s.get()>>>(partials.data(), best.data() + r);
                engine::hip::check(hipGetLastError());
            }
        });
        Pick p[2]{};
        best.read(s, p, 2);
        return {p[0].id, p[1].id};
    }

    void project_top_k(const Stream &s, const Buffer<float> &streams, int row, int k, Pick *out) {
        const float *src = streams.data() + size_t(row) * n_streams * n_embd;
        hc_read_norm<<<1, 256, 0, s.get()>>>(src, hc_head_read.data(), output_norm.data(), norm_x.data(), act.data());
        engine::hip::check(hipGetLastError());
        q8_gemv_single<n_embd, n_vocab><<<(n_vocab + 15) / 16, 256, 0, s.get()>>>(output.data(), act.data(), logits.data());
        engine::hip::check(hipGetLastError());
        topk_pass1<<<dim3(16, 1), 256, 0, s.get()>>>(logits.data(), k, topk_partials.data());
        engine::hip::check(hipGetLastError());
        topk_pass2<<<1, 1024, 0, s.get()>>>(topk_partials.data(), k, topk.data());
        engine::hip::check(hipGetLastError());
        topk.read(s, out, size_t(k));
    }

    void project_top_k_2(const Stream &s, const Buffer<float> &streams, int k, Pick *out0, Pick *out1) {
        run_graph(g_topk2, s, streams.data(), k, [&] {
            hc_read_norm<<<2, 256, 0, s.get()>>>(streams.data(), hc_head_read.data(), output_norm.data(), norm_x.data(), act.data());
            engine::hip::check(hipGetLastError());
            q8_gemv_n<n_embd, n_vocab, 2><<<n_vocab / 16, 256, 0, s.get()>>>(output.data(), act.data(), logits.data());
            engine::hip::check(hipGetLastError());
            topk_pass1<<<dim3(16, 2), 256, 0, s.get()>>>(logits.data(), k, topk_partials.data());
            engine::hip::check(hipGetLastError());
            topk_pass2<<<2, 1024, 0, s.get()>>>(topk_partials.data(), k, topk.data());
            engine::hip::check(hipGetLastError());
        });
        Pick both[128];
        topk.read(s, both, 128);
        std::memcpy(out0, both, size_t(k) * sizeof(Pick));
        std::memcpy(out1, both + 64, size_t(k) * sizeof(Pick));
    }

    // Project 3 rows simultaneously using q8_gemv_3 (reads 856 MB output.weight ONCE!).
    std::tuple<int, int, int> project_argmax_3(const Stream &s, const Buffer<float> &streams) {
        run_graph(g_argmax3, s, streams.data(), 0, [&] {
            hc_read_norm<<<3, 256, 0, s.get()>>>(streams.data(), hc_head_read.data(), output_norm.data(), norm_x.data(), act.data());
            engine::hip::check(hipGetLastError());
            q8_gemv_n<n_embd, n_vocab, 3><<<n_vocab / 16, 256, 0, s.get()>>>(output.data(), act.data(), logits.data());
            engine::hip::check(hipGetLastError());
            for (int r = 0; r < 3; ++r) {
                argmax_pass1<<<256, 256, 0, s.get()>>>(logits.data() + size_t(r) * n_vocab, partials.data());
                engine::hip::check(hipGetLastError());
                argmax_pass2<<<1, 256, 0, s.get()>>>(partials.data(), best.data() + r);
                engine::hip::check(hipGetLastError());
            }
        });
        Pick p[3]{};
        best.read(s, p, 3);
        return {p[0].id, p[1].id, p[2].id};
    }

    void project_top_k_3(const Stream &s, const Buffer<float> &streams, int k, Pick *out0, Pick *out1, Pick *out2) {
        run_graph(g_topk3, s, streams.data(), k, [&] {
            hc_read_norm<<<3, 256, 0, s.get()>>>(streams.data(), hc_head_read.data(), output_norm.data(), norm_x.data(), act.data());
            engine::hip::check(hipGetLastError());
            q8_gemv_n<n_embd, n_vocab, 3><<<n_vocab / 16, 256, 0, s.get()>>>(output.data(), act.data(), logits.data());
            engine::hip::check(hipGetLastError());
            topk_pass1<<<dim3(16, 3), 256, 0, s.get()>>>(logits.data(), k, topk_partials.data());
            engine::hip::check(hipGetLastError());
            topk_pass2<<<3, 1024, 0, s.get()>>>(topk_partials.data(), k, topk.data());
            engine::hip::check(hipGetLastError());
        });
        Pick all[192];
        topk.read(s, all, 192);
        std::memcpy(out0, all, size_t(k) * sizeof(Pick));
        std::memcpy(out1, all + 64, size_t(k) * sizeof(Pick));
        std::memcpy(out2, all + 128, size_t(k) * sizeof(Pick));
    }

    void read_logits(const Stream &s, std::vector<float> &out) const {
        out.resize(n_vocab);
        logits.read(s, out.data(), n_vocab);
    }
};

// Optional 1-layer MTP draft head (blk.40 on GPU 2, shares output.weight from Head).
struct MtpHead {
    Buffer<Weight> token_embd{size_t(n_vocab) * (n_embd / 32)};
    std::unique_ptr<Buffer<Q4_0>> draft_output;
    Buffer<Weight> eh_proj{size_t(n_embd) * (2 * n_embd / 32)};
    Buffer<float> enorm{n_embd}, hnorm{n_embd}, shared_head_norm{n_embd};
    Buffer<float> attn_norm{n_embd}, ffn_norm{n_embd};
    AttnWeights attn;
    MoeWeights moe;
    Buffer<int> d_tok{1};
    int *h_tok = nullptr;
    Buffer<Position> d_pos{2};
    Position *h_pos = nullptr;
    Buffer<Activation> act_2embd{2 * n_embd / 32};
    Buffer<float> x_buf{n_embd}, res_buf{n_embd}, prev_res{n_embd};
    struct Graph {
        hipGraphExec_t exec{};
        ~Graph() { if (exec) engine::hip::cleanup(hipGraphExecDestroy(exec)); }
    } graphs[4][2][2]; // [h_src: 0..2=target_h[0..2], 3=prev_res][need_draft][sparse]

    MtpHead(const Stream &s, Weights &target_w, const Buffer<Weight> *head_output, const std::string &mtp_path) {
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&h_tok), sizeof(int), hipHostMallocPortable));
        engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&h_pos), 2 * sizeof(Position), hipHostMallocPortable));
        if (head_output) {
            constexpr size_t out_blocks = size_t(n_vocab) * (n_embd / 32);
            draft_output = std::make_unique<Buffer<Q4_0>>(out_blocks);
            quantize_q8_to_q4_0<<<(out_blocks + 255) / 256, 256, 0, s.get()>>>(
                head_output->data(), draft_output->data(), out_blocks);
            engine::hip::check(hipGetLastError());
        }
        target_w.upload(s, token_embd, "token_embd.weight", 8);
        Weights mw(mtp_path);
        const std::string p = "blk.40.";
        mw.upload(s, eh_proj, p + "nextn.eh_proj.weight", 8);
        mw.upload(s, enorm, p + "nextn.enorm.weight", 0);
        mw.upload(s, hnorm, p + "nextn.hnorm.weight", 0);
        mw.upload(s, shared_head_norm, p + "nextn.shared_head_norm.weight", 0);
        mw.upload(s, attn_norm, p + "attn_norm.weight", 0);
        mw.upload(s, ffn_norm, p + "ffn_norm.weight", 0);
        mw.upload(s, attn.wq, p + "attn_q.weight", 8);
        mw.upload(s, attn.wk, p + "attn_k.weight", 8);
        mw.upload(s, attn.wv, p + "attn_v.weight", 8);
        mw.upload(s, attn.wo, p + "attn_output.weight", 8);
        mw.upload(s, attn.idx_k, p + "indexer.attn_k.weight", 8);
        mw.upload(s, attn.idx_q_b, p + "indexer.attn_q_b.weight", 8);
        mw.upload(s, attn.idx_proj, p + "indexer.proj.weight", 30);
        mw.upload(s, attn.idx_k_norm, p + "indexer.k_norm.weight", 0);
        mw.upload(s, attn.idx_k_norm_b, p + "indexer.k_norm.bias", 0);
        mw.upload(s, attn.idx_q_norm, p + "indexer.q_norm.weight", 0);
        mw.upload(s, attn.idx_q_norm_b, p + "indexer.q_norm.bias", 0);
        mw.upload(s, moe.pre_exp_norm, p + "ffn_pre_exp_norm.weight", 0);
        mw.upload(s, moe.gate_inp, p + "ffn_gate_inp.weight", 0);
        mw.upload(s, moe.exp_probs_b, p + "exp_probs_b.bias", 0);
        mw.upload(s, moe.latent_down, p + "ffn_latent_down.weight", 8);
        mw.upload(s, moe.latent_up, p + "ffn_latent_up.weight", 8);
        mw.upload(s, moe.routed_norm, p + "ffn_routed_norm.weight", 0);
        mw.upload(s, moe.up_exps, p + "ffn_up_exps.weight", 39);
        mw.upload(s, moe.down_exps, p + "ffn_down_exps.weight", 39);
        mw.upload(s, moe.up_shexp, p + "ffn_up_shexp.weight", 8);
        mw.upload(s, moe.down_shexp, p + "ffn_down_shexp.weight", 8);
    }

    ~MtpHead() {
        if (h_tok) engine::hip::cleanup(hipHostFree(h_tok));
        if (h_pos) engine::hip::cleanup(hipHostFree(h_pos));
    }

    template<class ScratchT, class HeadT>
    void launch_step(const Stream &s, ScratchT &sc, HeadT &head, int h_src, bool sparse, bool need_draft,
                     const int *tok_ptr, const Position *pos_ptr, Pick *best_out, bool run_lm_head = true) {
        const auto st = s.get();
        const float *target_h = (h_src == 3) ? prev_res.data() : (head.norm_x.data() + size_t(h_src) * n_embd);

        auto &g = graphs[h_src & 3][need_draft ? 1 : 0][sparse ? 1 : 0].exec;
        if (!g) {
            s.sync();
            hipGraph_t raw{};
            engine::hip::check(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
            try {
                mtp_input_norm_pack<<<1, 256, 0, st>>>(
                    token_embd.data(), tok_ptr, target_h, enorm.data(), hnorm.data(), act_2embd.data());
                engine::hip::check(hipGetLastError());
                run_q8<2 * n_embd, n_embd>(st, eh_proj.data(), act_2embd.data(), x_buf.data(), 1);

                rms_norm_pack<<<1, 256, 0, st>>>(x_buf.data(), attn_norm.data(), sc.norm_x.data(), sc.act_embd.data());
                engine::hip::check(hipGetLastError());
                run_q8<n_embd, attn_head_dim>(st, attn.wk.data(), sc.act_embd.data(), sc.attn_k.data(), 1);
                run_q8<n_embd, attn_head_dim>(st, attn.wv.data(), sc.act_embd.data(), sc.attn_v.data(), 1);
                kv_append_f16<<<1, attn_head_dim, 0, st>>>(
                    sc.attn_k.data(), sc.attn_v.data(), attn.k_cache.data(), attn.v_cache.data(), pos_ptr);
                run_q8<n_embd, idx_dim>(st, attn.idx_k.data(), sc.act_embd.data(), sc.idx_k_raw.data(), 1);
                idx_k_ln_append<<<1, idx_dim, 0, st>>>(
                    sc.idx_k_raw.data(), attn.idx_k_norm.data(), attn.idx_k_norm_b.data(), attn.idx_k_cache.data(), pos_ptr);
                if (need_draft) {
                    run_q8<n_embd, attn_heads * attn_head_dim>(st, attn.wq.data(), sc.act_embd.data(), sc.attn_q.data(), 1);
                    if (sparse) {
                        idx_q_ln_pack<<<1, 256, 0, st>>>(sc.norm_x.data(), attn.idx_q_norm.data(), attn.idx_q_norm_b.data(), sc.act_embd.data());
                        run_q8<n_embd, idx_heads * idx_dim>(st, attn.idx_q_b.data(), sc.act_embd.data(), sc.idx_q.data(), 1);
                        idx_proj_weights<<<dim3(idx_heads, 1), 256, 0, st>>>(sc.norm_x.data(), attn.idx_proj.data(), sc.idx_w.data());
                        idx_scores_batch<<<dim3(1, max_context / 64), 256, 0, st>>>(
                            sc.idx_q.data(), sc.idx_w.data(), attn.idx_k_cache.data(), pos_ptr, sc.idx_scores.data());
                        idx_select_top2048<<<1, 1024, 0, st>>>(sc.idx_scores.data(), pos_ptr, sc.idx_selected.data());
                    }
                    mqa_flash_tiles<<<dim3(mqa_splits, 1), 32, 0, st>>>(
                        sc.attn_q.data(), attn.k_cache.data(), attn.v_cache.data(), sc.idx_selected.data(), pos_ptr, sc.idx_scores.data());
                    mqa_flash_merge_pack<<<attn_heads, attn_head_dim, 0, st>>>(sc.idx_scores.data(), pos_ptr, sc.act_inner.data());
                    run_q8<attn_heads * attn_head_dim, n_embd>(st, attn.wo.data(), sc.act_inner.data(), sc.branch_out.data(), 1);

                    engine::hip::check(hipMemcpyAsync(res_buf.data(), x_buf.data(), n_embd * sizeof(float), hipMemcpyDeviceToDevice, st));
                    add_vec<<<(n_embd + 255) / 256, 256, 0, st>>>(res_buf.data(), sc.branch_out.data(), n_embd);

                    rms_norm_pack<<<1, 256, 0, st>>>(res_buf.data(), ffn_norm.data(), sc.norm_x.data(), sc.act_embd.data());
                    rms_norm_pack<<<1, 256, 0, st>>>(x_buf.data(), moe.pre_exp_norm.data(), sc.shortcut_x.data(), sc.act_shortcut.data());
                    run_q8<n_embd, moe_inner>(st, moe.up_shexp.data(), sc.act_embd.data(), sc.dense_mid.data(), 1);
                    activate_and_pack_q8<<<moe_inner / 256, 256, 0, st>>>(sc.dense_mid.data(), sc.act_inner.data());
                    run_q8<moe_inner, n_embd>(st, moe.down_shexp.data(), sc.act_inner.data(), sc.ffn_out.data(), 1);

                    router_gemv_n<1><<<n_experts / 4, dim3(32, 4), 0, st>>>(sc.shortcut_x.data(), moe.gate_inp.data(), sc.moe_logits.data());
                    route_top10<<<1, 32, 0, st>>>(sc.moe_logits.data(), moe.exp_probs_b.data(), sc.moe_ids.data(), sc.moe_weights.data());
                    run_q8<n_embd, moe_latent>(st, moe.latent_down.data(), sc.act_shortcut.data(), sc.moe_latent_in.data(), 1);
                    pack_q8_kernel<<<moe_latent / 256, 256, 0, st>>>(sc.moe_latent_in.data(), sc.moe_latent_q.data());
                    mxfp4_expert_single<true><<<dim3(moe_inner / 4, n_active), dim3(32, 4), 0, st>>>(
                        sc.moe_ids.data(), moe.up_exps.data(), sc.moe_latent_q.data(), sc.moe_mid.data());
                    pack_q8_kernel<<<n_active * moe_inner / 256, 256, 0, st>>>(sc.moe_mid.data(), sc.moe_mid_q.data());
                    mxfp4_expert_single<false><<<dim3(moe_latent / 4, n_active), dim3(32, 4), 0, st>>>(
                        sc.moe_ids.data(), moe.down_exps.data(), sc.moe_mid_q.data(), sc.moe_down.data());
                    moe_combine_norm_pack<<<1, 256, 0, st>>>(sc.moe_down.data(), sc.moe_weights.data(), moe.routed_norm.data(), sc.moe_latent_q.data());
                    run_q8<moe_latent, n_embd>(st, moe.latent_up.data(), sc.moe_latent_q.data(), sc.moe_routed_out.data(), 1);
                    add_vec<<<(n_embd + 255) / 256, 256, 0, st>>>(sc.ffn_out.data(), sc.moe_routed_out.data(), n_embd);
                    add_vec<<<(n_embd + 255) / 256, 256, 0, st>>>(res_buf.data(), sc.ffn_out.data(), n_embd);

                    rms_norm_pack<<<1, 256, 0, st>>>(res_buf.data(), shared_head_norm.data(), nullptr, head.act.data());
                    if (run_lm_head) {
                        q4_0_gemv_single<n_embd, n_vocab><<<(n_vocab + 15) / 16, 256, 0, st>>>(draft_output->data(), head.act.data(), head.logits.data());
                        argmax_pass1<<<256, 256, 0, st>>>(head.logits.data(), head.partials.data());
                        argmax_pass2<<<1, 256, 0, st>>>(head.partials.data(), best_out);
                    }
                }
            } catch (...) {
                hipGraph_t dummy{};
                engine::hip::cleanup(hipStreamEndCapture(st, &dummy));
                if (dummy) engine::hip::cleanup(hipGraphDestroy(dummy));
                throw;
            }
            engine::hip::check(hipStreamEndCapture(st, &raw));
            auto status = hipGraphInstantiate(&g, raw, nullptr, nullptr, 0);
            engine::hip::cleanup(hipGraphDestroy(raw));
            engine::hip::check(status);
        }
        engine::hip::check(hipGraphLaunch(g, st));
    }

    // Propose 1 draft token from (tok, h_src) at MTP KV position mtp_pos.
    template<class ScratchT, class HeadT>
    int propose(const Stream &s, ScratchT &sc, HeadT &head, int tok, int h_src, int mtp_pos, bool need_draft = true) {
        *h_tok = tok;
        d_tok.upload(s, h_tok, 1);
        h_pos[0] = {mtp_pos, 1};
        d_pos.upload(s, h_pos, 1);
        if (h_src == 3) {
            engine::hip::check(hipMemcpyAsync(prev_res.data(), res_buf.data(), n_embd * sizeof(float),
                                              hipMemcpyDeviceToDevice, s.get()));
        }
        launch_step(s, sc, head, h_src, (mtp_pos + 1) > idx_top_k, need_draft,
                    d_tok.data(), d_pos.data(), head.best.data());
        if (!need_draft) return -1;
        Pick p{};
        head.best.read(s, &p, 1);
        return p.id;
    }

    // Propose 2 chained draft tokens (d1, d2) with a single GPU->CPU sync.
    template<class ScratchT, class HeadT>
    void propose_pair(const Stream &s, ScratchT &sc, HeadT &head, int tok, int h_src, int mtp_pos, int &d1, int &d2) {
        *h_tok = tok;
        d_tok.upload(s, h_tok, 1);
        h_pos[0] = {mtp_pos, 1};
        h_pos[1] = {mtp_pos + 1, 1};
        d_pos.upload(s, h_pos, 2);
        launch_step(s, sc, head, h_src, (mtp_pos + 1) > idx_top_k, true,
                    d_tok.data(), d_pos.data(), head.best.data());
        engine::hip::check(hipMemcpyAsync(prev_res.data(), res_buf.data(), n_embd * sizeof(float),
                                          hipMemcpyDeviceToDevice, s.get()));
        launch_step(s, sc, head, 3, (mtp_pos + 2) > idx_top_k, true,
                    &head.best.data()->id, d_pos.data() + 1, head.best.data() + 1);
        Pick p[2]{};
        head.best.read(s, p, 2);
        d1 = p[0].id;
        d2 = p[1].id;
    }
};

class NemoChonkEngine {
    std::unique_ptr<Partition> parts[3];
    std::unique_ptr<Buffer<Weight>> token_embd;
    std::unique_ptr<Buffer<int>> d_ids;
    std::unique_ptr<Head> head;
    std::unique_ptr<MtpHead> mtp;
    float *bridge01[2] = {nullptr, nullptr}; // double-buffered pinned GPU 0 -> GPU 1
    float *bridge12[2] = {nullptr, nullptr}; // double-buffered pinned GPU 1 -> GPU 2
    std::unique_ptr<Buffer<float>> p2p_in1[2], p2p_in2[2]; // double-buffered P2P prefill staging
    hipEvent_t ev01 = nullptr, ev12 = nullptr;
    bool p2p01 = false, p2p12 = false;
    int pos = 0, mtp_pos = 0;

public:
    explicit NemoChonkEngine(const std::string &gguf_path, const std::string &mtp_path = "",
                             const std::string &lora_path = "", float lora_scale = 1.f) {
        int ndev = 0;
        engine::hip::check(hipGetDeviceCount(&ndev));
        if (ndev < 3) throw std::runtime_error("NemoChonk requires 3 visible GPUs");

        // Balanced 10 / 9 / 9 MoE split loaded in parallel across 3 host threads (~2.5x faster cold load):
        // GPU 0: blk.0..14 (10 MoE), GPU 1: blk.15..26 (9 MoE), GPU 2: blk.27..39 (9 MoE) + Head + MTP
        std::exception_ptr errs[3]{};
        std::set<std::string> matched[3];
        std::thread t0([&] {
            try {
                ScopedDevice d0(0);
                Weights w0(gguf_path);
                std::unique_ptr<LoraAdapter> lora = lora_path.empty() ? nullptr : std::make_unique<LoraAdapter>(lora_path, lora_scale);
                parts[0] = std::make_unique<Partition>(0, 0, 15, w0, lora.get());
                if (lora) matched[0] = lora->matched_names();
                token_embd = std::make_unique<Buffer<Weight>>(size_t(n_vocab) * (n_embd / 32));
                d_ids = std::make_unique<Buffer<int>>(max_batch);
                w0.upload(parts[0]->get_stream(), *token_embd, "token_embd.weight", 8);
                const size_t bbytes = size_t(max_batch) * n_streams * n_embd * sizeof(float);
                for (int i = 0; i < 2; ++i) {
                    engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&bridge01[i]), bbytes, hipHostMallocPortable));
                    engine::hip::check(hipHostMalloc(reinterpret_cast<void **>(&bridge12[i]), bbytes, hipHostMallocPortable));
                }
            } catch (...) { errs[0] = std::current_exception(); }
        });
        std::thread t1([&] {
            try {
                ScopedDevice d1(1);
                Weights w1(gguf_path);
                std::unique_ptr<LoraAdapter> lora = lora_path.empty() ? nullptr : std::make_unique<LoraAdapter>(lora_path, lora_scale);
                parts[1] = std::make_unique<Partition>(1, 15, 27, w1, lora.get());
                if (lora) matched[1] = lora->matched_names();
            } catch (...) { errs[1] = std::current_exception(); }
        });
        std::thread t2([&] {
            try {
                ScopedDevice d2(2);
                Weights w2(gguf_path);
                std::unique_ptr<LoraAdapter> lora = lora_path.empty() ? nullptr : std::make_unique<LoraAdapter>(lora_path, lora_scale);
                parts[2] = std::make_unique<Partition>(2, 27, 40, w2, lora.get());
                if (lora) matched[2] = lora->matched_names();
                head = std::make_unique<Head>();
                head->load(parts[2]->get_stream(), w2);
                if (!mtp_path.empty()) mtp = std::make_unique<MtpHead>(parts[2]->get_stream(), w2, &head->output, mtp_path);
            } catch (...) { errs[2] = std::current_exception(); }
        });
        t0.join();
        t1.join();
        t2.join();
        for (int i = 0; i < 3; ++i) if (errs[i]) std::rethrow_exception(errs[i]);
        if (!lora_path.empty()) {
            std::set<std::string> all;
            for (int i = 0; i < 3; ++i) all.insert(matched[i].begin(), matched[i].end());
            LoraAdapter(lora_path, lora_scale).verify_matched_set(all);
        }
        {
            ScopedDevice d0(0);
            engine::hip::check(hipEventCreateWithFlags(&ev01, hipEventDisableTiming));
            int can = 0;
            if (hipDeviceCanAccessPeer(&can, 0, 1) == hipSuccess && can) {
                if (hipDeviceEnablePeerAccess(1, 0) == hipSuccess || hipGetLastError() == hipErrorPeerAccessAlreadyEnabled)
                    p2p01 = true;
            }
        }
        {
            ScopedDevice d1(1);
            engine::hip::check(hipEventCreateWithFlags(&ev12, hipEventDisableTiming));
            for (int i = 0; i < 2; ++i) {
                if (p2p01) p2p_in1[i] = std::make_unique<Buffer<float>>(size_t(max_batch) * n_streams * n_embd);
            }
            int can = 0;
            if (hipDeviceCanAccessPeer(&can, 1, 2) == hipSuccess && can) {
                if (hipDeviceEnablePeerAccess(2, 0) == hipSuccess || hipGetLastError() == hipErrorPeerAccessAlreadyEnabled)
                    p2p12 = true;
            }
        }
        {
            ScopedDevice d2(2);
            for (int i = 0; i < 2; ++i) {
                if (p2p12) p2p_in2[i] = std::make_unique<Buffer<float>>(size_t(max_batch) * n_streams * n_embd);
            }
        }
    }

    ~NemoChonkEngine() {
        if (ev01) { ScopedDevice d0(0); engine::hip::cleanup(hipEventDestroy(ev01)); }
        if (ev12) { ScopedDevice d1(1); engine::hip::cleanup(hipEventDestroy(ev12)); }
        for (int i = 0; i < 2; ++i) {
            if (bridge01[i]) engine::hip::cleanup(hipHostFree(bridge01[i]));
            if (bridge12[i]) engine::hip::cleanup(hipHostFree(bridge12[i]));
        }
        { ScopedDevice d2(2); p2p_in2[0].reset(); p2p_in2[1].reset(); mtp.reset(); head.reset(); parts[2].reset(); }
        { ScopedDevice d1(1); p2p_in1[0].reset(); p2p_in1[1].reset(); parts[1].reset(); }
        { ScopedDevice d0(0); d_ids.reset(); token_embd.reset(); parts[0].reset(); }
    }

    bool has_mtp() const { return mtp != nullptr; }

    void reset() {
        for (int i = 0; i < 3; ++i) parts[i]->reset();
        pos = mtp_pos = 0;
    }

    int position() const { return pos; }

    // Process a single tile of n tokens (1 <= n <= max_batch) across all 3 GPUs asynchronously.
    void forward_tile(const int *ids, int n) {
        const size_t bytes = size_t(n) * n_streams * n_embd * sizeof(float);
        {
            ScopedDevice d0(0);
            const auto &s0 = parts[0]->get_stream();
            d_ids->upload(s0, ids, n);
            embed_gather<<<dim3(n_embd / 256, n), 256, 0, s0.get()>>>(
                token_embd->data(), d_ids->data(), parts[0]->get_scratch().streams.data());
            engine::hip::check(hipGetLastError());
            parts[0]->run(pos, n);
            if (p2p01) {
                engine::hip::check(hipMemcpyPeerAsync(parts[1]->get_scratch().streams.data(), 1,
                                                      parts[0]->get_scratch().streams.data(), 0, bytes, s0.get()));
            } else {
                engine::hip::check(hipMemcpyAsync(bridge01[0], parts[0]->get_scratch().streams.data(),
                                                  bytes, hipMemcpyDeviceToHost, s0.get()));
            }
            engine::hip::check(hipEventRecord(ev01, s0.get()));
        }
        {
            ScopedDevice d1(1);
            const auto &s1 = parts[1]->get_stream();
            engine::hip::check(hipStreamWaitEvent(s1.get(), ev01, 0));
            if (!p2p01) {
                engine::hip::check(hipMemcpyAsync(parts[1]->get_scratch().streams.data(), bridge01[0],
                                                  bytes, hipMemcpyHostToDevice, s1.get()));
            }
            parts[1]->run(pos, n);
            if (p2p12) {
                engine::hip::check(hipMemcpyPeerAsync(parts[2]->get_scratch().streams.data(), 2,
                                                      parts[1]->get_scratch().streams.data(), 1, bytes, s1.get()));
            } else {
                engine::hip::check(hipMemcpyAsync(bridge12[0], parts[1]->get_scratch().streams.data(),
                                                  bytes, hipMemcpyDeviceToHost, s1.get()));
            }
            engine::hip::check(hipEventRecord(ev12, s1.get()));
        }
        {
            ScopedDevice d2(2);
            const auto &s2 = parts[2]->get_stream();
            engine::hip::check(hipStreamWaitEvent(s2.get(), ev12, 0));
            if (!p2p12) {
                engine::hip::check(hipMemcpyAsync(parts[2]->get_scratch().streams.data(), bridge12[0],
                                                  bytes, hipMemcpyHostToDevice, s2.get()));
            }
            parts[2]->run(pos, n);
        }
        pos += n;
    }

    static inline uint64_t minp_samples = 0;
    static inline uint64_t minp_hit_cap64 = 0;

    static void log_minp_stats(const char *tag = "periodic") {
        if (!minp_samples) return;
        fprintf(stderr, "nemochonk min_p_cap64 (%s): %llu/%llu (%.2f%%)\n",
                tag, static_cast<unsigned long long>(minp_hit_cap64),
                static_cast<unsigned long long>(minp_samples),
                100.0 * double(minp_hit_cap64) / double(minp_samples));
        fflush(stderr);
    }

    // Sample from GPU-selected top-K picks using temperature, min_p, and top_p.
    static int sample_from_picks(Pick *picks, int k, std::mt19937 &rng, float temperature, float top_p, float min_p = 0.f) {
        std::sort(picks, picks + k, [](const Pick &a, const Pick &b) {
            return a.value > b.value || (a.value == b.value && a.id < b.id);
        });
        const float peak = picks[0].value;
        float probs[64];
        float sum = 0.f;
        int valid = 0;
        for (int i = 0; i < k; ++i) {
            const float p = std::exp((picks[i].value - peak) / temperature);
            if (i > 0 && min_p > 0.f && p < min_p) break;
            probs[valid++] = p;
            sum += p;
        }
        if (min_p > 0.f && k == 64) {
            ++minp_samples;
            if (valid == 64) ++minp_hit_cap64;
            if ((minp_samples % 1000) == 0) log_minp_stats();
        }
        const float inv = 1.f / sum;
        float cum = 0.f;
        int keep = 0;
        for (int i = 0; i < valid; ++i) {
            probs[i] *= inv;
            cum += probs[i];
            ++keep;
            if (cum >= top_p) break;
        }
        std::uniform_real_distribution<float> dist(0.f, cum);
        const float r = dist(rng);
        float acc = 0.f;
        for (int i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) return picks[i].id;
        }
        return picks[keep - 1].id;
    }

    int project_row(int row, std::mt19937 *rng = nullptr, float temperature = 1.f,
                    float top_p = 0.95f, int top_k = 64, float min_p = 0.f,
                    int n_logprobs = 0, std::vector<std::pair<uint32_t, float>> *lp_out = nullptr) {
        ScopedDevice d2(2);
        int chosen = 0;
        if (!rng) {
            chosen = head->project_argmax(parts[2]->get_stream(), parts[2]->get_scratch().streams, row);
        } else {
            const int k = std::clamp(top_k > 0 ? top_k : 64, 1, 64);
            Pick picks[64];
            head->project_top_k(parts[2]->get_stream(), parts[2]->get_scratch().streams, row, k, picks);
            chosen = sample_from_picks(picks, k, *rng, temperature, top_p, min_p);
        }
        if (n_logprobs > 0 && lp_out) {
            std::vector<float> logits;
            read_logits(logits);
            float max_v = -INFINITY;
            for (float v : logits) if (v > max_v) max_v = v;
            double sum_e = 0.0;
            for (float v : logits) sum_e += std::exp(double(v - max_v));
            const float logZ = max_v + float(std::log(sum_e));
            lp_out->push_back({uint32_t(chosen), logits[chosen] - logZ});
            const int n_top = n_logprobs - 1;
            if (n_top > 0) {
                std::vector<int> idx(logits.size());
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + n_top, idx.end(),
                                  [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });
                for (int i = 0; i < n_top; ++i) lp_out->push_back({uint32_t(idx[i]), logits[idx[i]] - logZ});
            }
        }
        return chosen;
    }

    // Prefill a contiguous slice of count tokens (returns last tile width for project_row).
    int prefill_slice(const int *ids, int count) {
        struct Tile { int off, n, p; };
        std::vector<Tile> tiles;
        for (int off = 0; off < count; ) {
            const int rem = count - off;
            const int n = rem >= max_batch ? max_batch : (rem >= 16 ? (rem / 16) * 16 : rem);
            tiles.push_back({off, n, pos + off});
            off += n;
        }
        const int m = int(tiles.size());
        if (m == 1) {
            forward_tile(ids, tiles[0].n);
            return tiles[0].n;
        }
        if (p2p01 && p2p12) {
            // Double-buffered P2P pipeline: all 3 GPUs overlap per step; sync before next tile
            // keeps Partition::h_pos / d_pos race-free while avoiding host-RAM staging bounces.
            for (int s = 0; s < m + 2; ++s) {
                if (s - 1 >= 0 && s - 1 < m) { ScopedDevice d0(0); parts[0]->get_stream().sync(); }
                if (s - 2 >= 0 && s - 2 < m) { ScopedDevice d1(1); parts[1]->get_stream().sync(); }
                if (s - 3 >= 0 && s - 3 < m) { ScopedDevice d2(2); parts[2]->get_stream().sync(); }

                if (s < m) {
                    const int slot = s & 1;
                    const auto &t = tiles[s];
                    const size_t bytes = size_t(t.n) * n_streams * n_embd * sizeof(float);
                    ScopedDevice d0(0);
                    const auto &s0 = parts[0]->get_stream();
                    d_ids->upload(s0, ids + t.off, t.n);
                    embed_gather<<<dim3(n_embd / 256, t.n), 256, 0, s0.get()>>>(
                        token_embd->data(), d_ids->data(), parts[0]->get_scratch().streams.data());
                    engine::hip::check(hipGetLastError());
                    parts[0]->run(t.p, t.n);
                    engine::hip::check(hipMemcpyPeerAsync(p2p_in1[slot]->data(), 1,
                                                          parts[0]->get_scratch().streams.data(), 0, bytes, s0.get()));
                }
                if (s - 1 >= 0 && s - 1 < m) {
                    const int slot = (s - 1) & 1;
                    const auto &t = tiles[s - 1];
                    const size_t bytes = size_t(t.n) * n_streams * n_embd * sizeof(float);
                    ScopedDevice d1(1);
                    const auto &s1 = parts[1]->get_stream();
                    engine::hip::check(hipMemcpyAsync(parts[1]->get_scratch().streams.data(), p2p_in1[slot]->data(),
                                                      bytes, hipMemcpyDeviceToDevice, s1.get()));
                    parts[1]->run(t.p, t.n);
                    engine::hip::check(hipMemcpyPeerAsync(p2p_in2[slot]->data(), 2,
                                                          parts[1]->get_scratch().streams.data(), 1, bytes, s1.get()));
                }
                if (s - 2 >= 0 && s - 2 < m) {
                    const int slot = (s - 2) & 1;
                    const auto &t = tiles[s - 2];
                    const size_t bytes = size_t(t.n) * n_streams * n_embd * sizeof(float);
                    ScopedDevice d2(2);
                    const auto &s2 = parts[2]->get_stream();
                    engine::hip::check(hipMemcpyAsync(parts[2]->get_scratch().streams.data(), p2p_in2[slot]->data(),
                                                      bytes, hipMemcpyDeviceToDevice, s2.get()));
                    parts[2]->run(t.p, t.n);
                }
            }
            pos += count;
            return tiles.back().n;
        }
        for (int s = 0; s < m + 2; ++s) {
            if (s - 1 >= 0 && s - 1 < m) { ScopedDevice d0(0); parts[0]->get_stream().sync(); }
            if (s - 2 >= 0 && s - 2 < m) { ScopedDevice d1(1); parts[1]->get_stream().sync(); }
            if (s - 3 >= 0 && s - 3 < m) { ScopedDevice d2(2); parts[2]->get_stream().sync(); }

            if (s < m) {
                const auto &t = tiles[s];
                const size_t bytes = size_t(t.n) * n_streams * n_embd * sizeof(float);
                ScopedDevice d0(0);
                const auto &s0 = parts[0]->get_stream();
                d_ids->upload(s0, ids + t.off, t.n);
                embed_gather<<<dim3(n_embd / 256, t.n), 256, 0, s0.get()>>>(
                    token_embd->data(), d_ids->data(), parts[0]->get_scratch().streams.data());
                engine::hip::check(hipGetLastError());
                parts[0]->run(t.p, t.n);
                engine::hip::check(hipMemcpyAsync(bridge01[s & 1], parts[0]->get_scratch().streams.data(),
                                                  bytes, hipMemcpyDeviceToHost, s0.get()));
            }
            if (s - 1 >= 0 && s - 1 < m) {
                const auto &t = tiles[s - 1];
                const size_t bytes = size_t(t.n) * n_streams * n_embd * sizeof(float);
                ScopedDevice d1(1);
                const auto &s1 = parts[1]->get_stream();
                engine::hip::check(hipMemcpyAsync(parts[1]->get_scratch().streams.data(), bridge01[(s - 1) & 1],
                                                  bytes, hipMemcpyHostToDevice, s1.get()));
                parts[1]->run(t.p, t.n);
                engine::hip::check(hipMemcpyAsync(bridge12[(s - 1) & 1], parts[1]->get_scratch().streams.data(),
                                                  bytes, hipMemcpyDeviceToHost, s1.get()));
            }
            if (s - 2 >= 0 && s - 2 < m) {
                const auto &t = tiles[s - 2];
                const size_t bytes = size_t(t.n) * n_streams * n_embd * sizeof(float);
                ScopedDevice d2(2);
                const auto &s2 = parts[2]->get_stream();
                engine::hip::check(hipMemcpyAsync(parts[2]->get_scratch().streams.data(), bridge12[(s - 2) & 1],
                                                  bytes, hipMemcpyHostToDevice, s2.get()));
                parts[2]->run(t.p, t.n);
            }
        }
        pos += count;
        return tiles.back().n;
    }

    void sync_output() {
        ScopedDevice d2(2);
        parts[2]->get_stream().sync();
    }

    void save_anchor() {
        for (int i = 0; i < 3; ++i) parts[i]->save_anchor();
    }

    void restore_anchor(int new_pos) {
        for (int i = 0; i < 3; ++i) parts[i]->restore_anchor();
        pos = new_pos;
        mtp_pos = 0;
    }

    void set_pos_keep_live(int new_pos) {
        pos = new_pos;
        mtp_pos = 0;
    }

    void capture_ssm(SsmSnapshot &out, bool from_anchor = false) const {
        int n_ssm = 0;
        for (int i = 0; i < 3; ++i) n_ssm += parts[i]->count_ssm();
        constexpr size_t c_sz = size_t(ssm_d_conv - 1) * ssm_channels;
        constexpr size_t s_sz = size_t(ssm_heads) * ssm_v_dim * ssm_d_state;
        out.conv.resize(size_t(n_ssm) * c_sz);
        out.state.resize(size_t(n_ssm) * s_sz);
        float *cp = out.conv.data();
        float *sp = out.state.data();
        for (int i = 0; i < 3; ++i) parts[i]->capture_ssm(cp, sp, from_anchor);
    }

    void restore_ssm(const SsmSnapshot &in, int new_pos, bool to_anchor = false) {
        const float *cp = in.conv.data();
        const float *sp = in.state.data();
        for (int i = 0; i < 3; ++i) parts[i]->restore_ssm(cp, sp, to_anchor);
        pos = new_pos;
        mtp_pos = 0;
    }

    void spill_slot(const std::vector<int> &ids, SlotSnapshot &out) const {
        out.ids = ids;
        capture_ssm(out.ssm, true);
        int n_attn = 0;
        for (int i = 0; i < 3; ++i) n_attn += parts[i]->count_attn();
        const int n_toks = int(ids.size());
        const size_t per_layer = size_t(n_toks) * (2 * attn_head_dim + idx_dim);
        out.kv.resize(size_t(n_attn) * per_layer);
        _Float16 *dst = out.kv.data();
        for (int i = 0; i < 3; ++i) parts[i]->capture_kv(n_toks, dst);
    }

    void restore_slot(const SlotSnapshot &in) {
        const int n_toks = int(in.ids.size());
        const _Float16 *src = in.kv.data();
        for (int i = 0; i < 3; ++i) parts[i]->restore_kv(n_toks, src);
        restore_ssm(in.ssm, n_toks, true);
    }

    void restore_slot_checkpoint(const SlotSnapshot &in, int cp) {
        const int stride = int(in.ids.size());
        const _Float16 *src = in.kv.data();
        for (int i = 0; i < 3; ++i) parts[i]->restore_kv(cp, src, stride);
        restore_ssm(in.checkpoints.at(cp), cp, false);
    }

    // 3-GPU pipelined prefill: overlaps GPU 0 (tile s), GPU 1 (tile s-1), GPU 2 (tile s-2).
    int prefill(const std::vector<int> &prompt) {
        const int last_n = prefill_slice(prompt.data(), int(prompt.size()));
        return project_row(last_n - 1);
    }

    int decode_one(int token, std::mt19937 *rng = nullptr, float temperature = 1.f,
                   float top_p = 0.95f, int top_k = 64, float min_p = 0.f,
                   int n_logprobs = 0, std::vector<std::pair<uint32_t, float>> *lp_out = nullptr) {
        forward_tile(&token, 1);
        return project_row(0, rng, temperature, top_p, top_k, min_p, n_logprobs, lp_out);
    }

    // Speculative 1-step MTP round: proposes draft from (tok0, head->norm_x[last_row]),
    // verifies [tok0, draft] in 1 batched N=2 pass, rolls back SSM if rejected.
    // Supports both greedy (rng == nullptr) and exact target-equivalent sampled decode (rng != nullptr).
    int decode_mtp_round(int &tok, int &last_h_row, std::vector<int> &out, int limit, int &accepted,
                         std::mt19937 *rng = nullptr, float temperature = 1.f, float top_p = 0.95f,
                         int top_k = 64, float min_p = 0.f) {
        int draft = 0;
        {
            ScopedDevice d2(2);
            draft = mtp->propose(parts[2]->get_stream(), parts[2]->get_scratch(), *head, tok, last_h_row, mtp_pos++);
        }
        const int pair[2] = {tok, draft};
        forward_tile(pair, 2);
        int t0 = 0, t1 = 0;
        if (!rng) {
            ScopedDevice d2(2);
            auto res = head->project_argmax_2(parts[2]->get_stream(), parts[2]->get_scratch().streams);
            t0 = res.first;
            t1 = res.second;
        } else {
            const int k = std::clamp(top_k > 0 ? top_k : 64, 1, 64);
            Pick p0[64], p1[64];
            {
                ScopedDevice d2(2);
                head->project_top_k_2(parts[2]->get_stream(), parts[2]->get_scratch().streams, k, p0, p1);
            }
            t0 = sample_from_picks(p0, k, *rng, temperature, top_p, min_p);
            if (t0 == draft && int(out.size()) + 1 < limit && t0 != 2) {
                t1 = sample_from_picks(p1, k, *rng, temperature, top_p, min_p);
            }
        }
        out.push_back(t0);
        if (t0 == draft && int(out.size()) < limit && t0 != 2) {
            ++accepted;
            out.push_back(t1);
            tok = t1;
            last_h_row = 1;
            // Catch up MTP KV for the accepted draft token (uses head->norm_x[0] + draft)
            if (tok != 2) {
                ScopedDevice d2(2);
                (void)mtp->propose(parts[2]->get_stream(), parts[2]->get_scratch(), *head,
                                   t0, 0, mtp_pos++, false);
            }
            return 2;
        }
        // Draft rejected: roll back SSM state to after token 0, rewind pos by 1
        for (int i = 0; i < 3; ++i) parts[i]->rollback_to(0);
        pos -= 1;
        tok = t0;
        last_h_row = 0;
        return 1;
    }

    // Speculative 2-step MTP round (MTP-2): drafts [d1, d2], verifies [tok0, d1, d2] in 1 batched N=3 pass.
    // Exact for both greedy (rng == nullptr) and sampled (rng != nullptr) decoding.
    int decode_mtp2_round(int &tok, int &last_h_row, std::vector<int> &out, int limit, int &accepted,
                          std::mt19937 *rng = nullptr, float temperature = 1.f, float top_p = 0.95f,
                          int top_k = 64, float min_p = 0.f) {
        const int p0 = mtp_pos;
        int d1 = 0, d2 = 0;
        {
            ScopedDevice d2dev(2);
            mtp->propose_pair(parts[2]->get_stream(), parts[2]->get_scratch(), *head, tok, last_h_row, p0, d1, d2);
        }
        const int triple[3] = {tok, d1, d2};
        forward_tile(triple, 3);
        int t0 = 0, t1 = 0, t2 = 0;
        if (!rng) {
            ScopedDevice d2dev(2);
            std::tie(t0, t1, t2) = head->project_argmax_3(parts[2]->get_stream(), parts[2]->get_scratch().streams);
        } else {
            const int k = std::clamp(top_k > 0 ? top_k : 64, 1, 64);
            Pick pk0[64], pk1[64], pk2[64];
            {
                ScopedDevice d2dev(2);
                head->project_top_k_3(parts[2]->get_stream(), parts[2]->get_scratch().streams, k, pk0, pk1, pk2);
            }
            t0 = sample_from_picks(pk0, k, *rng, temperature, top_p, min_p);
            if (t0 == d1 && int(out.size()) + 1 < limit && t0 != 2) {
                t1 = sample_from_picks(pk1, k, *rng, temperature, top_p, min_p);
                if (t1 == d2 && int(out.size()) + 2 < limit && t1 != 2) {
                    t2 = sample_from_picks(pk2, k, *rng, temperature, top_p, min_p);
                }
            }
        }
        out.push_back(t0);
        if (t0 != d1 || int(out.size()) >= limit || t0 == 2) {
            // 0 drafts accepted: roll back SSM to after tok0 (slot 0), rewind pos by 2, mtp_pos = p0 + 1
            for (int i = 0; i < 3; ++i) parts[i]->rollback_to(0);
            pos -= 2;
            mtp_pos = p0 + 1;
            tok = t0;
            last_h_row = 0;
            return 1;
        }
        ++accepted;
        out.push_back(t1);
        if (t1 != d2 || int(out.size()) >= limit || t1 == 2) {
            // 1 draft accepted: roll back SSM to after d1 (slot 1), rewind pos by 1
            for (int i = 0; i < 3; ++i) parts[i]->rollback_to(1);
            pos -= 1;
            if (t1 != 2) {
                ScopedDevice d2dev(2);
                (void)mtp->propose(parts[2]->get_stream(), parts[2]->get_scratch(), *head, d1, 0, p0 + 1, false);
            }
            mtp_pos = p0 + 2;
            tok = t1;
            last_h_row = 1;
            return 2;
        }
        // 2 drafts accepted: keep live SSM, catch up MTP KV for d1 (target_h[0]) and d2 (target_h[1])
        ++accepted;
        out.push_back(t2);
        if (t2 != 2) {
            ScopedDevice d2dev(2);
            (void)mtp->propose(parts[2]->get_stream(), parts[2]->get_scratch(), *head, d1, 0, p0 + 1, false);
            (void)mtp->propose(parts[2]->get_stream(), parts[2]->get_scratch(), *head, d2, 1, p0 + 2, false);
        }
        mtp_pos = p0 + 3;
        tok = t2;
        last_h_row = 2;
        return 3;
    }

    void read_logits(std::vector<float> &out) const {
        ScopedDevice d2(2);
        head->read_logits(parts[2]->get_stream(), out);
    }
};

} // namespace engine::nemochonk::hip
