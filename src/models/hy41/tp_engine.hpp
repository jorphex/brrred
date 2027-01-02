#pragma once

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "models/hy41/kernels.cuh"
#include "models/hy41/safetensors.hpp"

namespace engine::hy41 {

inline void hip_check(hipError_t err, const char *ctx = "HIP") {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(ctx) + ": " + hipGetErrorString(err));
    }
}

template <typename T>
struct DevBuf {
    T *ptr = nullptr;
    size_t count = 0;
    int dev = 0;
    bool owned = true;

    DevBuf() = default;
    DevBuf(int device, size_t n) : count(n), dev(device), owned(true) {
        if (n > 0) {
            hip_check(hipSetDevice(dev), "hipSetDevice");
            hip_check(hipMalloc(&ptr, n * sizeof(T)), "hipMalloc");
        }
    }
    static DevBuf view(int device, T *p, size_t n) {
        DevBuf b;
        b.ptr = p; b.count = n; b.dev = device; b.owned = false;
        return b;
    }
    DevBuf(DevBuf &&o) noexcept : ptr(o.ptr), count(o.count), dev(o.dev), owned(o.owned) {
        o.ptr = nullptr; o.count = 0; o.owned = false;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr; count = o.count; dev = o.dev; owned = o.owned;
            o.ptr = nullptr; o.count = 0; o.owned = false;
        }
        return *this;
    }
    void reset() {
        if (ptr) {
            if (owned) {
                (void)hipSetDevice(dev);
                (void)hipFree(ptr);
            }
            ptr = nullptr;
            count = 0;
            owned = false;
        }
    }
    ~DevBuf() { reset(); }
    T *data() const { return ptr; }
};

// Per-GPU slab arena: consolidates ~1,850 small/medium hipMalloc calls into 64 MiB slabs,
// reclaiming ROCm VMM page-rounding fragmentation and eliminating KFD lock contention on load.
struct DevArena {
    static constexpr size_t kSlabBytes = 32ULL << 20;
    static constexpr size_t kMaxSuballoc = 8ULL << 20;
    int dev = 0;
    std::vector<uint8_t *> slabs;
    size_t off = kSlabBytes;

    DevArena() = default;
    DevArena(const DevArena &) = delete;
    DevArena &operator=(const DevArena &) = delete;
    void reset() {
        if (!slabs.empty()) {
            (void)hipSetDevice(dev);
            for (uint8_t *s : slabs) (void)hipFree(s);
            slabs.clear();
        }
        off = kSlabBytes;
    }
    ~DevArena() { reset(); }

    template <typename T>
    DevBuf<T> alloc(size_t n) {
        if (n == 0) return DevBuf<T>();
        const size_t bytes = n * sizeof(T);
        if (bytes > kMaxSuballoc) return DevBuf<T>(dev, n);
        const size_t aligned = (bytes + 255ULL) & ~255ULL;
        if (slabs.empty() || off + aligned > kSlabBytes) {
            hip_check(hipSetDevice(dev), "DevArena setDevice");
            uint8_t *slab = nullptr;
            hip_check(hipMalloc(&slab, kSlabBytes), "DevArena hipMalloc");
            slabs.push_back(slab);
            off = 0;
        }
        T *p = reinterpret_cast<T *>(slabs.back() + off);
        off += aligned;
        return DevBuf<T>::view(dev, p, n);
    }
};

template <typename T>
struct DevView {
    T *ptr = nullptr;
    T *data() const { return ptr; }
};

template <typename T>
struct PinnedBuf {
    T *h_ptr = nullptr;
    T *d_ptr = nullptr;
    size_t count = 0;
    int dev = 0;

    PinnedBuf() = default;
    PinnedBuf(int device, size_t n, unsigned flags = hipHostMallocMapped | hipHostMallocPortable)
        : count(n), dev(device) {
        if (n > 0) {
            hip_check(hipSetDevice(dev), "PinnedBuf setDevice");
            hip_check(hipHostMalloc(&h_ptr, n * sizeof(T), flags), "PinnedBuf hipHostMalloc");
            hip_check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d_ptr), h_ptr, 0), "PinnedBuf getDevPtr");
        }
    }
    PinnedBuf(PinnedBuf &&o) noexcept : h_ptr(o.h_ptr), d_ptr(o.d_ptr), count(o.count), dev(o.dev) {
        o.h_ptr = nullptr; o.d_ptr = nullptr; o.count = 0;
    }
    PinnedBuf &operator=(PinnedBuf &&o) noexcept {
        if (this != &o) {
            reset();
            h_ptr = o.h_ptr; d_ptr = o.d_ptr; count = o.count; dev = o.dev;
            o.h_ptr = nullptr; o.d_ptr = nullptr; o.count = 0;
        }
        return *this;
    }
    void reset() {
        if (h_ptr) {
            (void)hipSetDevice(dev);
            (void)hipHostFree(h_ptr);
            h_ptr = nullptr; d_ptr = nullptr; count = 0;
        }
    }
    ~PinnedBuf() { reset(); }
    T *host() const { return h_ptr; }
    T *data() const { return d_ptr; }
};

} // namespace engine::hy41

#include "models/hy41/vision.hpp"
#include "models/hy41/prefix_cache.hpp"
#include "models/hy41/abliteration.hpp"

namespace engine::hy41 {

struct ImageInput {
    int offset = 0; // token offset of first image_token_id in full prompt
    int gh = 0;     // patch grid height (H / 16)
    int gw = 0;     // patch grid width  (W / 16)
    std::vector<float> embeds; // [(gh/2)*(gw/2 + 1), 3072] F32
};

struct SamplingParams {
    float temperature = 0.0f;        // <= 0 -> greedy argmax
    float top_p = 1.0f;              // (0, 1]
    int top_k = 0;                   // <= 0 -> disabled
    float min_p = 0.0f;              // [0, 1]
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    uint64_t seed = 0;
    bool has_seed = false;
    int n_logprobs = 0; // 0 = disabled, 1 + top_logprobs when enabled

    bool is_greedy_nopenalty() const {
        return temperature <= 0.0f && presence_penalty == 0.0f &&
               frequency_penalty == 0.0f && repetition_penalty == 1.0f &&
               n_logprobs <= 0;
    }
};

class Hy41Engine {
public:
    static constexpr int kLayers = 42;
    static constexpr int kHidden = 3072;
    static constexpr int kHc = 4;
    static constexpr int kVocab = 120832;
    static constexpr int kMaxTile = 1024;
    static constexpr int kSwaWindow = 512;
    static constexpr int kSwaCacheCap = kSwaWindow + kMaxTile; // 1536: disjoint slots for full window + full prefill tile!
    static constexpr int kSwaCkptStep = 2048;                  // periodic 8.5 MiB SWA checkpoints for cross-chat >=2K reuse
    static constexpr float kRmsEps = 1e-5f;
    static constexpr float kHcEps = 1e-6f;
    static constexpr float kHcMag = 2.0f;
    static constexpr float kSwigluLimit = 10.0f;
    static constexpr float kRoutedScale = 3.998f;

    static constexpr int kSwaPattern[42] = {
        0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1,
        0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0
    };
    static constexpr int kExpBegin[3] = {0, 170, 341};
    static constexpr int kExpEnd[3]   = {170, 341, 512};
    static constexpr int kMlaHBegin[3] = {0, 10, 21};
    static constexpr int kMlaHCount[3] = {10, 11, 11};
    static constexpr int kSwaHBegin[3] = {0, 22, 43};
    static constexpr int kSwaHCount[3] = {22, 21, 21};
    static constexpr int kVocabBegin[3] = {0, 40288, 80576};
    static constexpr int kVocabCount[3] = {40288, 40288, 40256};

    static constexpr int kDflyLayers = 5;
    static constexpr int kDflyBlock = 8; // 1 anchor + 7 draft tokens
    static constexpr int kDflyK = 7;
    static constexpr int kDflyMaskId = 120009;
    static constexpr int kDflyTargetKv[5] = {25, 29, 33, 37, 41};

    struct DflyLayerGpu {
        int local_NH = 0;
        DevBuf<uint16_t> in_ln, post_attn_ln, q_a_w, q_a_ln, kv_a_w, kv_a_ln, w_ukT, w_uv, post_proj_ln;
        DevBuf<float> sinks;
        DevBuf<uint8_t> q_b_w, q_b_s, gate_w, gate_s, o_w, o_s;
        DevBuf<uint8_t> mlp_g_w, mlp_g_s, mlp_u_w, mlp_u_s, mlp_d_w, mlp_d_s;
    };

    struct EngramGpu {
        DevBuf<uint16_t> ln_w;
        DevBuf<uint16_t> kv_w;
        DevBuf<uint16_t> kv_b;
        DevBuf<uint16_t> norm_k;
        DevBuf<uint16_t> norm_q;
        DevBuf<uint16_t> hc_scales;
        DevBuf<uint16_t> pre_gamma;
    };

    struct LayerGpu {
        bool is_swa = false;
        bool attn_bf16 = false;
        int local_NH = 0;

        DevBuf<uint16_t> hc_attn_fn, hc_mlp_fn; // converted to BF16 at load (halves bandwidth!)
        DevBuf<float> hc_attn_sc, hc_attn_b, hc_mlp_sc, hc_mlp_b;
        DevBuf<uint16_t> in_ln, post_attn_ln;

        DevBuf<uint16_t> q_a_ln, kv_a_ln, w_ukT, w_uv, post_proj_ln;
        DevBuf<uint8_t> q_a_w, q_a_s, kv_a_w, kv_a_s;
        DevBuf<float> sinks;
        DevBuf<uint16_t> q_b_bf16, gate_bf16, o_bf16;
        DevBuf<uint8_t> q_b_w, q_b_s, gate_w, gate_s, o_w, o_s;

        // FP8 E4M3 KV cache + per-token [c_kv, k_pe] scales
        DevBuf<uint8_t> kv_cache;
        DevBuf<float> kv_scales;
        int cache_cap = 0;

        // DSA Compressed Indexer (12 MLA layers only, kp=4, NH=16, D=128, topk=2048)
        DevBuf<uint16_t> idx_q_w, idx_tkp_w, idx_tkn_w, idx_hw_w;
        DevBuf<float> idx_kv_w, idx_kg_w, idx_ape, idx_kn_w;
        DevBuf<float> idx_iv_ring, idx_ig_ring; // [16, 128] rollback-safe ring
        DevBuf<_Float16> idx_pool_k;            // [max_ctx/4, 128] FP16

        DevBuf<uint16_t> d_gate_w, d_up_w, d_down_w, post_fc2_ln;

        DevBuf<uint16_t> router_w, combine_ln;
        DevBuf<uint8_t> r_down_w, r_down_s, r_up_w, r_up_s;
        DevBuf<float> router_b;
        DevBuf<uint8_t> exp_gu_p, exp_gu_s, exp_dn_p, exp_dn_s;
        DevBuf<uint8_t> sh_gate_w, sh_gate_s, sh_up_w, sh_up_s, sh_down_w, sh_down_s;
    };

    struct Rank {
        DevArena arena; // declared first -> destroyed last after all non-owned DevBuf views
        int dev = 0;
        hipStream_t stream = nullptr;
        static constexpr int kArEvents = 128; // >= 101 syncs per prefill_tile (no in-flight event reuse)
        hipEvent_t ar_done[kArEvents] = {};
        hipGraphExec_t decode_exec = nullptr;
        hipGraphExec_t verify_exec[kDflyBlock + 1] = {}; // indexed by T_ver = 2..8
        hipGraphExec_t batch_exec[kDflyBlock + 1] = {};  // batched multi-slot verify, T_tot = 2..8
        hipGraphExec_t dfly_exec[kDflyK + 1] = {};
        hipGraphExec_t dfly_batch_exec[kDflyK + 1][5][kDflyK + 1] = {}; // [B_tot][n_spec][k_max]

        PinnedBuf<uint16_t> embed_w;
        DevBuf<float> hc_head_fn, hc_head_sc, hc_head_b;
        DevBuf<uint16_t> final_norm;
        DevBuf<uint8_t> lm_head, lm_head_s;

        // DFly 2.1 weights (TP=3 sharded across GPUs -> ~450 MiB/GPU!)
        std::array<DflyLayerGpu, kDflyLayers> dfly_layers;
        DevBuf<uint16_t> dfly_enorm, dfly_hnorm, dfly_eh_w, dfly_g0, dfly_g1, dfly_g2; // GPU 0
        DevBuf<uint16_t> dfly_final_norm;
        DevBuf<uint8_t> dfly_lm_w, dfly_lm_s; // sharded [kVocabCount[r], 3072] MXFP8
        DevBuf<uint16_t> dfly_lc_hnorm, dfly_lc_enorm, dfly_lc_slot_sc; // GPU 0
        DevBuf<uint16_t> dfly_conf_w, dfly_conf_b; // GPU 0: [3200], [1]
        DevBuf<uint8_t> dfly_lc_g_p, dfly_lc_g_s, dfly_lc_u_p, dfly_lc_u_s, dfly_lc_d_p, dfly_lc_d_s; // GPU 0
        DevBuf<uint8_t> dfly_lc_o_p, dfly_lc_o_s; // sharded [kVocabCount[r], 128] MXFP4

        // DFly 2.1 & T=2..8 verify scratch
        DevBuf<float> h_prev;         // [3072] saved h_final of anchor-1 (GPU 0)
        DevBuf<float> dfly_H, dfly_Hf; // [7, 3072]
        DevBuf<float> dfly_hcin, dfly_g, dfly_lc_part, dfly_lc, dfly_conf;
        DevBuf<int32_t> dfly_chain; // [8]
        DevBuf<float> dfly_base_logits; // [7, kVocabCount[r]]
        DevBuf<float> dfly_slot_logits; // [4 * 4096] (per-slot 2048 blk_v + 2048 blk_i)
        DevBuf<float> dfly_arg_val;     // [4]
        DevBuf<int32_t> dfly_arg_idx;   // [4]
        DevBuf<int32_t> dfly_top_g;     // [kDflyLayers * 511] target DSA top_g snapshot for O(1) DFly long-ctx!
        DevBuf<int32_t> dfly_top_g_ver; // [kDflyLayers * kDflyBlock * 511] per-verify-token snapshot

        // DSA Compressed Indexer scratch (~15 MB/GPU)
        DevBuf<float> idx_ikp;    // [kMaxTile, 128]
        DevBuf<float> idx_iv_tile;// [kMaxTile, 128]
        DevBuf<float> idx_ig_tile;// [kMaxTile, 128]
        DevBuf<float> idx_iq;     // [kMaxTile, 2048]
        DevBuf<float> idx_hw;     // [kMaxTile, 16]
        DevBuf<float> idx_scores; // [64, max_ctx/4]
        DevBuf<int32_t> idx_top_g;// [kMaxTile, 511]
        int32_t h_cp_arr[16] = {};
        DevBuf<float> top_ch_val;    // [kDflyBlock * 16 * 32] GPU top-K chunk values
        DevBuf<int32_t> top_ch_idx;  // [kDflyBlock * 16 * 32] GPU top-K chunk indices
        DevBuf<int32_t> ver_best_id; // [kDflyBlock] in-graph 3-rank greedy argmax winners (GPU 0)

        std::array<EngramGpu, 4> engram;
        std::array<LayerGpu, kLayers> layers;

        DevBuf<int32_t> d_tok_ids;
        DevBuf<int32_t> d_pos;
        DevBuf<int32_t> d_rope_delta;
        DevBuf<int32_t> d_mla_base;
        DevBuf<int32_t> d_swa_base;
        DevBuf<int32_t> d_slot_idx;
        DevBuf<int32_t> d_blk_tbl;      // [4 * kMaxKvBlocks] paged MLA KV block tables (4 KiB)
        DevBuf<float> slot_h_prev;      // [vram_slots_ * kHidden] (GPU 0)
        DevBuf<int32_t> slot_dfly_top_g;// [vram_slots_ * kDflyLayers * 511]
        DevBuf<int32_t> d_pos3; // [3 * kMaxTile] 3D M-RoPE positions for vision prefill
        DevBuf<float> x, cur, pre, post, qa, qr, q, kva, attn_gate, o_part, sub;
        DevBuf<float> r_logits, top_w, z, h_mid_dec, zout_sum;
        DevBuf<uint8_t> scratch_pool; // 92 MiB aliased arena for disjoint Attention/MLP prefill buffers
        DevView<float> q_abs, lat_out, attn_out, mlp_g, mlp_u;
        DevView<_Float16> h_mid;
        DevBuf<int32_t> top_idx, e_off, e_tok, e_active_ids, e_num_active;
        DevBuf<float> attn_part_acc, attn_part_m, attn_part_l; // Split-KV decode scratch

        // Ping-pong P2P buffers: FP16 for T=1 decode, Q8_0 (1.0625 B/elem) for prefill, + bcast staging!
        DevBuf<_Float16> p2p_buf[2];
        DevBuf<int8_t> p2p_q8[2];
        DevBuf<_Float16> p2p_sc[2];
        DevBuf<uint8_t> p2p_bcast;

        // Engram scratch (GPU 0 only: 4 slots for upfront decode upload, or slot 0 for prefill)
        DevBuf<uint16_t> eng_raw; // [4 * kMaxTile * 16 * 96] (for decode: 4 * 16 * 96)
        DevBuf<uint8_t> eng_val;  // [4 * kMaxTile]
        DevBuf<float> eng_r;      // [kMaxTile * 1536]
        DevBuf<float> eng_kv;     // [kMaxTile * 5 * 3072]

        DevBuf<float> logits;
        DevBuf<float> arg_val;
        DevBuf<int32_t> arg_idx;
    };

    std::array<Rank, 3> ranks_;
    volatile uint32_t *p2p_flags_ = nullptr; // uncached BAR memory on GPU 0
    uint32_t bar_seq_ = 0;
    EngramHost engram_host_;
    std::vector<int32_t> history_;
    static constexpr int kKvBlockShift = 10;
    static constexpr int kKvBlockToks = 1024;
    static constexpr int kKvPoolBlockShift = 8;
    static constexpr int kKvPoolBlockPools = 256;
    static constexpr int kMaxKvBlocks = 256;

    int max_ctx_ = 131072;
    int vram_slots_ = 1;
    int slice_cap_ = 131072;
    int active_vram_slot_ = 0;
    int total_blocks_ = 128;
    std::vector<uint8_t> blk_used_;
    std::array<std::vector<int32_t>, 4> slot_blks_;

    size_t swa_off(int s) const { return size_t(s) * kSwaCacheCap; }
    size_t ring_off(int s) const { return size_t(s) * 16 * 128; }
    int pos_ = 0;
    int swa_valid_from_ = 0;
    int idx_ring_valid_from_ = 0;
    int rope_delta_ = 0;
    std::vector<ImageSpan> img_spans_;
    std::vector<int32_t> init_dfly_top_g_;
    double engram_ms_ = 0.0;
    AbliterationPlan ablit_;
    std::unique_ptr<Hy41VisionEncoder> vision_;

    void sync_rope_delta() {
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipMemcpyAsync(ranks_[r].d_rope_delta.data(), &rope_delta_, 4, hipMemcpyHostToDevice, ranks_[r].stream));
        }
    }

    void reset_slot_dfly_top_g(int s) {
        if (!has_dfly_ || init_dfly_top_g_.empty()) return;
        const size_t tg_n = size_t(kDflyLayers) * 511;
        for (int r = 0; r < 3; ++r) {
            auto &rk = ranks_[r];
            hip_check(hipSetDevice(r));
            int32_t *dst = (s == active_vram_slot_)
                               ? rk.dfly_top_g.data()
                               : (rk.slot_dfly_top_g.data() + size_t(s) * tg_n);
            hip_check(hipMemcpyAsync(dst, init_dfly_top_g_.data(), tg_n * sizeof(int32_t),
                                     hipMemcpyHostToDevice, rk.stream));
        }
    }

    // Double-buffered pinned-host uploader: eliminates per-tensor malloc, bounce copy, and hipStreamSynchronize!
    struct PinnedUploader {
        static constexpr size_t kCap = 64ULL << 20; // 64 MiB x 2 per rank (temporary during load)
        int dev = 0;
        hipStream_t st = nullptr;
        uint8_t *buf[2] = {nullptr, nullptr};
        hipEvent_t ev[2] = {nullptr, nullptr};
        bool pending[2] = {false, false};
        int cur = 0;
        size_t pos = 0;
        std::vector<uint8_t> scratch;

        PinnedUploader(int device, hipStream_t stream) : dev(device), st(stream) {
            hip_check(hipSetDevice(dev), "PinnedUploader setDevice");
            for (int i = 0; i < 2; ++i) {
                hip_check(hipHostMalloc(&buf[i], kCap, hipHostMallocDefault), "PinnedUploader hipHostMalloc");
                hip_check(hipEventCreateWithFlags(&ev[i], hipEventDisableTiming), "PinnedUploader hipEventCreate");
            }
        }
        ~PinnedUploader() {
            (void)hipSetDevice(dev);
            if (st) (void)hipStreamSynchronize(st);
            for (int i = 0; i < 2; ++i) {
                if (ev[i]) (void)hipEventDestroy(ev[i]);
                if (buf[i]) (void)hipHostFree(buf[i]);
            }
        }
        PinnedUploader(const PinnedUploader &) = delete;
        PinnedUploader &operator=(const PinnedUploader &) = delete;

        void flush_slot() {
            if (pos == 0) return;
            hip_check(hipEventRecord(ev[cur], st), "PinnedUploader record");
            pending[cur] = true;
            cur ^= 1;
            pos = 0;
            if (pending[cur]) {
                hip_check(hipEventSynchronize(ev[cur]), "PinnedUploader wait");
                pending[cur] = false;
            }
        }

        uint8_t *acquire(size_t nbytes) {
            const size_t aligned = (nbytes + 255ULL) & ~255ULL;
            detail::require(aligned <= kCap, "PinnedUploader acquire exceeds buffer capacity");
            if (pos + aligned > kCap) flush_slot();
            uint8_t *p = buf[cur] + pos;
            pos += aligned;
            return p;
        }

        void upload_host(const void *src, void *dst, size_t nbytes) {
            const uint8_t *sp = reinterpret_cast<const uint8_t *>(src);
            uint8_t *dp = reinterpret_cast<uint8_t *>(dst);
            while (nbytes > 0) {
                if (nbytes <= kCap) {
                    uint8_t *p = acquire(nbytes);
                    std::memcpy(p, sp, nbytes);
                    hip_check(hipMemcpyAsync(dp, p, nbytes, hipMemcpyHostToDevice, st), "PinnedUploader H2D");
                    return;
                }
                flush_slot();
                const size_t chunk = kCap;
                std::memcpy(buf[cur], sp, chunk);
                hip_check(hipMemcpyAsync(dp, buf[cur], chunk, hipMemcpyHostToDevice, st), "PinnedUploader H2D chunk");
                pos = kCap;
                sp += chunk; dp += chunk; nbytes -= chunk;
            }
        }

        void upload_slice(const SafetensorsModel &sf, const std::string &name,
                          size_t byte_off, size_t nbytes, void *dst) {
            uint8_t *dp = reinterpret_cast<uint8_t *>(dst);
            while (nbytes > 0) {
                if (nbytes <= kCap) {
                    uint8_t *p = acquire(nbytes);
                    sf.read_slice(name, byte_off, nbytes, p);
                    hip_check(hipMemcpyAsync(dp, p, nbytes, hipMemcpyHostToDevice, st), "PinnedUploader slice");
                    return;
                }
                flush_slot();
                const size_t chunk = kCap;
                sf.read_slice(name, byte_off, chunk, buf[cur]);
                hip_check(hipMemcpyAsync(dp, buf[cur], chunk, hipMemcpyHostToDevice, st), "PinnedUploader slice chunk");
                pos = kCap;
                byte_off += chunk; dp += chunk; nbytes -= chunk;
            }
        }

        void upload_full(const SafetensorsModel &sf, const std::string &name, void *dst, size_t nbytes) {
            upload_slice(sf, name, 0, nbytes, dst);
        }

        void upload_col_slice(const SafetensorsModel &sf, const std::string &name,
                              size_t rows, size_t total_cols, size_t col_begin, size_t col_count,
                              size_t elem_bytes, void *dst) {
            const size_t full_bytes = rows * total_cols * elem_bytes;
            if (scratch.size() < full_bytes) scratch.resize(full_bytes);
            // Keep shared full tensors in page cache so all 3 rank threads don't re-read from NVMe.
            sf.read_all(name, scratch.data(), full_bytes, /*evict=*/false);
            const size_t src_stride = total_cols * elem_bytes;
            const size_t dst_stride = col_count * elem_bytes;
            const size_t off = col_begin * elem_bytes;
            const size_t sub_bytes = rows * dst_stride;
            if (sub_bytes <= kCap) {
                uint8_t *p = acquire(sub_bytes);
                for (size_t row = 0; row < rows; ++row)
                    std::memcpy(p + row * dst_stride, scratch.data() + row * src_stride + off, dst_stride);
                hip_check(hipMemcpyAsync(dst, p, sub_bytes, hipMemcpyHostToDevice, st), "PinnedUploader col_slice");
            } else {
                uint8_t *dp = reinterpret_cast<uint8_t *>(dst);
                const size_t max_rows = std::max<size_t>(1, kCap / dst_stride);
                for (size_t r0 = 0; r0 < rows; r0 += max_rows) {
                    const size_t rc = std::min(max_rows, rows - r0);
                    const size_t nb = rc * dst_stride;
                    uint8_t *p = acquire(nb);
                    for (size_t row = 0; row < rc; ++row)
                        std::memcpy(p + row * dst_stride, scratch.data() + (r0 + row) * src_stride + off, dst_stride);
                    hip_check(hipMemcpyAsync(dp + r0 * dst_stride, p, nb, hipMemcpyHostToDevice, st), "PinnedUploader col_slice chunk");
                }
            }
        }

        void finish() {
            hip_check(hipStreamSynchronize(st), "PinnedUploader finish");
        }
    };

    bool has_dfly_ = false;
    uint32_t verify_bar_steps_[kDflyBlock + 1] = {};
    uint32_t dfly_bar_steps_[kDflyK + 1] = {};
    uint32_t dfly_batch_bar_steps_[kDflyK + 1][5][kDflyK + 1] = {};
    int64_t spec_steps_ = 0;
    int64_t spec_accepted_ = 0;
    int64_t spec_emitted_ = 0;
    int64_t spec_verified_toks_ = 0;
    std::array<int64_t, kDflyK> spec_slot_acc_{};
    double draft_ms_ = 0.0;
    double verify_ms_ = 0.0;

    SamplingParams sampling_;
    std::mt19937_64 rng_{42};
    std::unordered_map<int32_t, int> gen_counts_;
    PinnedBuf<float> h_logits_; // pinned [kDflyBlock * kVocab] D2H buffer
    static constexpr int kTopChunks = 16;
    static constexpr int kTopMaxK = 32;
    struct StepHostIO {
        int32_t h_bids[kDflyK];
        int32_t anchor_tok;
        int32_t pos_a;
        uint32_t d_base;
        uint32_t v_base;
        int32_t chain[kDflyBlock];
        float conf[kDflyK];
        float rv[3][kDflyBlock];
        int32_t ri[3][kDflyBlock];
        int32_t ver_best[kDflyBlock];
        int32_t slot_mla_base[4];
        int32_t slot_swa_base[4];
        int32_t slot_idx[4];
        int32_t slot_rope_delta[4];
        int32_t bt_tok_ids[kDflyBlock];
        int32_t bt_pos[kDflyBlock];
        int32_t bt_mla_base[kDflyBlock];
        int32_t bt_swa_base[kDflyBlock];
        int32_t bt_slot_idx[kDflyBlock];
        int32_t bt_rope_delta[kDflyBlock];
        int32_t bt_slot_off[4];
        int32_t bt_slot_cnt[4];
        uint16_t h_eng_anchor[4 * 16 * 96];
        uint8_t h_eng_anchor_val[4];
        uint16_t h_eng_anchor_s[4][4 * 16 * 96];
        uint8_t h_eng_anchor_val_s[4][4];
        float h_top_val[3][kDflyBlock * kTopChunks * kTopMaxK];
        int32_t h_top_idx[3][kDflyBlock * kTopChunks * kTopMaxK];
    };
    struct VerifyEngramIO {
        uint32_t ready[4];
        int32_t dfly_pos;
        uint32_t dfly_bar_base;
        int32_t dfly_bids[kDflyBlock];
        int32_t ver_pos;
        uint32_t ver_bar_base;
        int32_t ver_tok_ids[kDflyBlock];
        uint32_t bt_bar_base;
        int32_t bt_tok_ids[kDflyBlock];
        int32_t bt_pos[kDflyBlock];
        int32_t bt_mla_base[kDflyBlock];
        int32_t bt_swa_base[kDflyBlock];
        int32_t bt_slot_idx[kDflyBlock];
        int32_t bt_rope_delta[kDflyBlock];
        int32_t bt_slot_off[4];
        int32_t bt_slot_cnt[4];
        // Batched Phase A DFly inputs (M in 1..4, B_tot <= kDflyK)
        uint32_t dfb_bar_base;
        int32_t dfb_slot_off[4];
        int32_t dfb_slot_k[4];
        int32_t dfb_slot_vs[4];
        int32_t dfb_bids[kDflyK];
        int32_t dfb_pos[kDflyK];
        int32_t dfb_anchor_pos[kDflyK];
        int32_t dfb_mla_base[kDflyK];
        int32_t dfb_rope_delta[kDflyK];
        int32_t dfb_tok_vs[kDflyK];
        // Batched Phase C commit descriptors (S <= 4)
        int32_t bt_commit_vs[4];
        int32_t bt_commit_tok[4];
        int32_t bt_commit_tg[4];
        // Coherent host-visible GPU 0 outputs + monotonic completion flags (0 D2H hipMemcpyAsync / interrupt sync!)
        int32_t out_dfly_chain[kDflyBlock];
        float out_dfly_conf[kDflyK];
        int32_t out_ver_best[kDflyBlock];
        uint32_t dfly_req_seq;
        uint32_t dfly_done_seq;
        uint32_t ver_req_seq;
        uint32_t ver_done_seq;
        uint16_t raw[4 * kDflyBlock * 16 * 96];
        uint8_t val[4 * kDflyBlock];
    };
    uint32_t dfly_done_seq_ = 0;
    uint32_t ver_done_seq_ = 0;

    void wait_coherent_seq(uint32_t *flag, uint32_t target, const char *ctx) {
        int spins = 0;
        while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != target) {
            __builtin_ia32_pause();
            if (++spins >= 200000) {
                spins = 0;
                hip_check(hipSetDevice(0));
                hipError_t e = hipStreamQuery(ranks_[0].stream);
                if (e == hipSuccess) {
                    if (__atomic_load_n(flag, __ATOMIC_ACQUIRE) == target) break;
                    throw std::runtime_error(std::string(ctx) + ": stream idle before coherent completion flag");
                }
                if (e != hipErrorNotReady) hip_check(e, ctx);
            }
        }
    }
    PinnedBuf<StepHostIO> h_step_;
    PinnedBuf<VerifyEngramIO> h_ver_eng_;
    std::vector<std::pair<int32_t, float>> last_logprobs_;

    // 16 MiB double-buffered pinned host staging for zero-bounce KV slot & LRU restores (0 MiB VRAM).
    static constexpr size_t kKvStageBytes = 8ULL << 20;
    uint8_t *kv_stage_[2] = {nullptr, nullptr};
    hipEvent_t kv_stage_ev_[2] = {nullptr, nullptr};
    bool kv_stage_used_[2] = {false, false};
    int kv_stage_cur_ = 0;

    void ensure_kv_stage() {
        if (kv_stage_[0] && kv_stage_[1] && kv_stage_ev_[0] && kv_stage_ev_[1]) return;
        hip_check(hipSetDevice(0));
        for (int i = 0; i < 2; ++i) {
            if (!kv_stage_[i]) hip_check(hipHostMalloc(&kv_stage_[i], kKvStageBytes, hipHostMallocDefault), "kv_stage hipHostMalloc");
            if (!kv_stage_ev_[i]) hip_check(hipEventCreateWithFlags(&kv_stage_ev_[i], hipEventDisableTiming), "kv_stage event");
        }
    }

    void staged_h2d(void *dst_gpu0, const void *src_host, size_t nbytes, hipStream_t st) {
        if (nbytes == 0) return;
        ensure_kv_stage();
        const uint8_t *sp = static_cast<const uint8_t *>(src_host);
        uint8_t *dp = static_cast<uint8_t *>(dst_gpu0);
        while (nbytes > 0) {
            const size_t chunk = std::min(nbytes, kKvStageBytes);
            const int cur = kv_stage_cur_;
            if (kv_stage_used_[cur]) {
                hip_check(hipEventSynchronize(kv_stage_ev_[cur]));
                kv_stage_used_[cur] = false;
            }
            std::memcpy(kv_stage_[cur], sp, chunk);
            hip_check(hipMemcpyAsync(dp, kv_stage_[cur], chunk, hipMemcpyHostToDevice, st));
            hip_check(hipEventRecord(kv_stage_ev_[cur], st));
            kv_stage_used_[cur] = true;
            kv_stage_cur_ ^= 1;
            sp += chunk;
            dp += chunk;
            nbytes -= chunk;
        }
    }

    bool can_use_gpu_topk() const {
        return sampling_.temperature > 0.0f && sampling_.top_k > 0 && sampling_.top_k <= kTopMaxK &&
               sampling_.presence_penalty == 0.0f && sampling_.frequency_penalty == 0.0f &&
               sampling_.repetition_penalty == 1.0f && sampling_.n_logprobs == 0;
    }

    void copy_logits_to_host(int rows) {
        if (h_logits_.count < size_t(rows) * kVocab) h_logits_ = PinnedBuf<float>(0, size_t(kDflyBlock) * kVocab);
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            const int vcnt = kVocabCount[r];
            const int vbeg = kVocabBegin[r];
            if (rows == 1) {
                hip_check(hipMemcpyAsync(h_logits_.host() + vbeg, ranks_[r].logits.data(),
                                         size_t(vcnt) * 4, hipMemcpyDeviceToHost, ranks_[r].stream));
            } else {
                hip_check(hipMemcpy2DAsync(
                    h_logits_.host() + vbeg, size_t(kVocab) * 4,
                    ranks_[r].logits.data(), size_t(vcnt) * 4,
                    size_t(vcnt) * 4, size_t(rows),
                    hipMemcpyDeviceToHost, ranks_[r].stream));
            }
        }
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipStreamSynchronize(ranks_[r].stream));
        }
    }

    void extract_gpu_topk_to_host(int rows, int K) {
        const size_t n_elems = size_t(rows) * kTopChunks * K;
        auto *io = h_step_.host();
        for (int r = 0; r < 3; ++r) {
            auto &rk = ranks_[r];
            hip_check(hipSetDevice(r));
            hy41_logits_top_chunks<<<dim3(kTopChunks, rows), 256, 0, rk.stream>>>(
                rk.logits.data(), kVocabCount[r], kVocabBegin[r], K,
                rk.top_ch_val.data(), rk.top_ch_idx.data());
            hip_check(hipMemcpyAsync(io->h_top_val[r], rk.top_ch_val.data(), n_elems * 4, hipMemcpyDeviceToHost, rk.stream));
            hip_check(hipMemcpyAsync(io->h_top_idx[r], rk.top_ch_idx.data(), n_elems * 4, hipMemcpyDeviceToHost, rk.stream));
        }
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipStreamSynchronize(ranks_[r].stream));
        }
    }

    void build_dist_from_topk(int row, int K, std::vector<std::pair<int32_t, float>> &cands) const {
        const auto *io = h_step_.host();
        const size_t row_off = size_t(row) * kTopChunks * K;
        cands.clear();
        cands.reserve(size_t(3) * kTopChunks * K);
        float max_l = -1e30f;
        int32_t best_id = 0;
        for (int r = 0; r < 3; ++r) {
            const float *vs = io->h_top_val[r] + row_off;
            const int32_t *is = io->h_top_idx[r] + row_off;
            for (int i = 0; i < kTopChunks * K; ++i) {
                const float v = vs[i];
                const int32_t id = is[i];
                if (id < 0) continue;
                cands.push_back({id, v});
                if (v > max_l || (v == max_l && id < best_id)) { max_l = v; best_id = id; }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const auto &a, const auto &b) {
            return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
        });
        const int keep_k = (sampling_.top_k > 0 && sampling_.top_k < K) ? sampling_.top_k : K;
        if (int(cands.size()) > keep_k) cands.resize(size_t(keep_k));
        const float inv_t = 1.0f / sampling_.temperature;
        float sum_p = 0.0f;
        for (auto &c : cands) {
            c.second = std::exp((c.second - max_l) * inv_t);
            sum_p += c.second;
        }
        if (cands.empty() || sum_p <= 0.0f) {
            cands.clear();
            cands.push_back({best_id, 1.0f});
            return;
        }
        if (sampling_.min_p > 0.0f) {
            const float thresh = cands[0].second * sampling_.min_p;
            size_t keep = 1;
            while (keep < cands.size() && cands[keep].second >= thresh) ++keep;
            cands.resize(keep);
        }
        if (sampling_.top_p < 1.0f) {
            float s = 0.0f;
            for (const auto &c : cands) s += c.second;
            const float target = s * sampling_.top_p;
            float acc = 0.0f;
            size_t keep = 0;
            while (keep < cands.size()) {
                acc += cands[keep].second;
                ++keep;
                if (acc >= target) break;
            }
            cands.resize(keep);
        }
        sum_p = 0.0f;
        for (const auto &c : cands) sum_p += c.second;
        const float inv_s = 1.0f / sum_p;
        for (auto &c : cands) c.second *= inv_s;
    }

    void apply_penalties(float *row) const {
        if (gen_counts_.empty()) return;
        const float pp = sampling_.presence_penalty;
        const float fp = sampling_.frequency_penalty;
        const float rp = (sampling_.repetition_penalty > 0.0f && std::isfinite(sampling_.repetition_penalty))
                             ? sampling_.repetition_penalty : 1.0f;
        if (pp == 0.0f && fp == 0.0f && rp == 1.0f) return;
        for (const auto &kv : gen_counts_) {
            const int32_t id = kv.first;
            if (id < 0 || id >= kVocab) continue;
            float v = row[id];
            if (rp != 1.0f) v = (v > 0.0f) ? (v / rp) : (v * rp);
            v -= pp + fp * float(kv.second);
            row[id] = v;
        }
    }

    // Build filtered target distribution over candidate tokens (normalized to sum=1).
    // If temperature <= 0, returns single argmax token with prob 1.0.
    void build_dist(float *row, std::vector<std::pair<int32_t, float>> &cands) const {
        apply_penalties(row);
        float max_l = -INFINITY;
        int32_t best_id = 0;
        for (int i = 0; i < kVocab; ++i) {
            if (row[i] > max_l) { max_l = row[i]; best_id = i; }
        }
        cands.clear();
        if (sampling_.temperature <= 0.0f || !std::isfinite(sampling_.temperature)) {
            cands.push_back({best_id, 1.0f});
            return;
        }
        const float inv_t = 1.0f / sampling_.temperature;
        const float cutoff = max_l - 20.0f * sampling_.temperature;
        float sum_p = 0.0f;
        for (int i = 0; i < kVocab; ++i) {
            if (row[i] >= cutoff) {
                const float p = std::exp((row[i] - max_l) * inv_t);
                cands.push_back({i, p});
                sum_p += p;
            }
        }
        if (cands.empty() || sum_p <= 0.0f) {
            cands.clear();
            cands.push_back({best_id, 1.0f});
            return;
        }
        if (sampling_.min_p > 0.0f || sampling_.top_p < 1.0f || (sampling_.top_k > 0 && int(cands.size()) > sampling_.top_k)) {
            std::sort(cands.begin(), cands.end(), [](const auto &a, const auto &b) {
                return a.second != b.second ? a.second > b.second : a.first < b.first;
            });
            if (sampling_.top_k > 0 && int(cands.size()) > sampling_.top_k) {
                cands.resize(size_t(sampling_.top_k));
            }
            if (sampling_.min_p > 0.0f) {
                const float thresh = cands[0].second * sampling_.min_p;
                size_t keep = 1;
                while (keep < cands.size() && cands[keep].second >= thresh) ++keep;
                cands.resize(keep);
            }
            if (sampling_.top_p < 1.0f) {
                float s = 0.0f;
                for (const auto &c : cands) s += c.second;
                const float target = s * sampling_.top_p;
                float acc = 0.0f;
                size_t keep = 0;
                while (keep < cands.size()) {
                    acc += cands[keep].second;
                    ++keep;
                    if (acc >= target) break;
                }
                cands.resize(keep);
            }
            sum_p = 0.0f;
            for (const auto &c : cands) sum_p += c.second;
        }
        const float inv_s = 1.0f / sum_p;
        for (auto &c : cands) c.second *= inv_s;
    }

    int32_t sample_from_dist(const std::vector<std::pair<int32_t, float>> &cands, int32_t exclude_id = -1) {
        double total = 0.0;
        for (const auto &c : cands) if (c.first != exclude_id) total += c.second;
        if (total <= 0.0) return cands[0].first;
        std::uniform_real_distribution<double> u01(0.0, total);
        double r = u01(rng_);
        int32_t last = cands[0].first;
        for (const auto &c : cands) {
            if (c.first == exclude_id) continue;
            last = c.first;
            r -= c.second;
            if (r <= 0.0) return c.first;
        }
        return last;
    }

    int32_t sample_row(float *row) {
        std::vector<std::pair<int32_t, float>> saved_raw;
        if (sampling_.n_logprobs > 0 && !gen_counts_.empty() &&
            (sampling_.presence_penalty != 0.0f || sampling_.frequency_penalty != 0.0f ||
             sampling_.repetition_penalty != 1.0f)) {
            saved_raw.reserve(gen_counts_.size());
            for (const auto &kv : gen_counts_) {
                if (kv.first >= 0 && kv.first < kVocab) saved_raw.push_back({kv.first, row[kv.first]});
            }
        }
        std::vector<std::pair<int32_t, float>> cands;
        build_dist(row, cands);
        const int32_t tok = sample_from_dist(cands);
        ++gen_counts_[tok];
        if (sampling_.n_logprobs > 0) {
            // Restore unpenalized raw logits so reported logprobs reflect the true model distribution.
            for (const auto &sv : saved_raw) row[sv.first] = sv.second;
            last_logprobs_.clear();
            float max_l = -INFINITY;
            for (int i = 0; i < kVocab; ++i) if (row[i] > max_l) max_l = row[i];
            double sum_e = 0.0;
            for (int i = 0; i < kVocab; ++i) sum_e += std::exp(double(row[i] - max_l));
            const float log_z = max_l + float(std::log(sum_e));
            last_logprobs_.push_back({tok, row[tok] - log_z});
            const int top_k = sampling_.n_logprobs - 1;
            if (top_k > 0) {
                std::vector<std::pair<int32_t, float>> all(kVocab);
                for (int i = 0; i < kVocab; ++i) all[i] = {i, row[i]};
                const int k_clamped = std::min(top_k, kVocab);
                std::partial_sort(all.begin(), all.begin() + k_clamped, all.end(),
                                  [](const auto &a, const auto &b) {
                                      return a.second != b.second ? a.second > b.second : a.first < b.first;
                                  });
                for (int i = 0; i < k_clamped; ++i)
                    last_logprobs_.push_back({all[i].first, all[i].second - log_z});
            }
        }
        return tok;
    }

    // Periodic 4K SWA checkpoint (30 SWA layers x 512 rows = ~8.55 MiB in host RAM)
    struct SwaCheckpoint {
        int pos = 0; // exact multiple of kSwaCkptStep
        std::array<std::vector<uint8_t>, kLayers> kv_cache;
        std::array<std::vector<float>, kLayers> kv_scales;
        size_t bytes = 0;
    };
    std::vector<SwaCheckpoint> live_swa_ckpts_;

    void capture_swa_checkpoint(int ckpt_pos) {
        if (ckpt_pos < kSwaWindow) return;
        for (const auto &ck : live_swa_ckpts_) if (ck.pos == ckpt_pos) return;
        SwaCheckpoint ck;
        ck.pos = ckpt_pos;
        size_t total_b = 0;
        auto &r0 = ranks_[0];
        hip_check(hipSetDevice(0));
        const size_t sb = swa_off(active_vram_slot_);
        const int start_slot = (ckpt_pos - kSwaWindow) % kSwaCacheCap;
        const int n1 = std::min(kSwaWindow, kSwaCacheCap - start_slot);
        const int n2 = kSwaWindow - n1;
        for (int il = 0; il < kLayers; ++il) {
            auto &L = r0.layers[il];
            if (!L.is_swa) continue;
            ck.kv_cache[il].resize(size_t(kSwaWindow) * 576);
            ck.kv_scales[il].resize(size_t(kSwaWindow) * 2);
            hip_check(hipMemcpyAsync(ck.kv_cache[il].data(), L.kv_cache.data() + (sb + size_t(start_slot)) * 576, size_t(n1) * 576, hipMemcpyDeviceToHost, r0.stream));
            hip_check(hipMemcpyAsync(ck.kv_scales[il].data(), L.kv_scales.data() + (sb + size_t(start_slot)) * 2, size_t(n1) * 8, hipMemcpyDeviceToHost, r0.stream));
            if (n2 > 0) {
                hip_check(hipMemcpyAsync(ck.kv_cache[il].data() + size_t(n1) * 576, L.kv_cache.data() + sb * 576, size_t(n2) * 576, hipMemcpyDeviceToHost, r0.stream));
                hip_check(hipMemcpyAsync(ck.kv_scales[il].data() + size_t(n1) * 2, L.kv_scales.data() + sb * 2, size_t(n2) * 8, hipMemcpyDeviceToHost, r0.stream));
            }
            total_b += ck.kv_cache[il].size() + ck.kv_scales[il].size() * 4;
        }
        hip_check(hipStreamSynchronize(r0.stream));
        ck.bytes = total_b;
        live_swa_ckpts_.push_back(std::move(ck));
    }

    void restore_swa_checkpoint(const SwaCheckpoint &ck) {
        const size_t sb = swa_off(active_vram_slot_);
        const int start_slot = (ck.pos - kSwaWindow) % kSwaCacheCap;
        const int n1 = std::min(kSwaWindow, kSwaCacheCap - start_slot);
        const int n2 = kSwaWindow - n1;
        for (int r = 0; r < 3; ++r) {
            auto &rk = ranks_[r];
            hip_check(hipSetDevice(r));
            for (int il = 0; il < kLayers; ++il) {
                auto &L = rk.layers[il];
                if (!L.is_swa) continue;
                hip_check(hipMemcpyAsync(L.kv_cache.data() + (sb + size_t(start_slot)) * 576, ck.kv_cache[il].data(), size_t(n1) * 576, hipMemcpyHostToDevice, rk.stream));
                hip_check(hipMemcpyAsync(L.kv_scales.data() + (sb + size_t(start_slot)) * 2, ck.kv_scales[il].data(), size_t(n1) * 8, hipMemcpyHostToDevice, rk.stream));
                if (n2 > 0) {
                    hip_check(hipMemcpyAsync(L.kv_cache.data() + sb * 576, ck.kv_cache[il].data() + size_t(n1) * 576, size_t(n2) * 576, hipMemcpyHostToDevice, rk.stream));
                    hip_check(hipMemcpyAsync(L.kv_scales.data() + sb * 2, ck.kv_scales[il].data() + size_t(n1) * 2, size_t(n2) * 8, hipMemcpyHostToDevice, rk.stream));
                }
            }
        }
        sync_all();
    }

    struct VramSlotMeta {
        int pos = 0;
        int swa_valid_from = 0;
        int idx_ring_valid_from = 0;
        int rope_delta = 0;
        std::vector<ImageSpan> img_spans;
        std::vector<int32_t> history;
        std::vector<SwaCheckpoint> swa_ckpts;
        SamplingParams sampling;
        std::mt19937_64 rng{42};
        std::unordered_map<int32_t, int> gen_counts;
    };
    std::vector<VramSlotMeta> vram_meta_;

    // Host-RAM multi-session LRU KV prefix cache (KV + DSA pools are identical across all 3 GPUs -> 1 copy!)
    struct KvSnapshot {
        std::vector<int32_t> tokens;
        int pos = 0;
        int saved_pos = 0; // high-water mark already saved in host kv_cache/idx_pool_k for delta-only saves!
        int swa_valid_from = 0;
        int idx_ring_valid_from = 0;
        int rope_delta = 0;
        std::vector<ImageSpan> img_spans;
        std::array<std::vector<uint8_t>, kLayers> kv_cache;
        std::array<std::vector<float>, kLayers> kv_scales;
        std::array<std::vector<uint16_t>, kLayers> idx_pool_k; // raw _Float16 bytes for MLA layers
        std::array<std::vector<float>, kLayers> idx_iv_ring;
        std::array<std::vector<float>, kLayers> idx_ig_ring;
        std::vector<SwaCheckpoint> swa_ckpts;
        size_t bytes = 0;
        uint64_t lru = 0;
    };
    std::vector<KvSnapshot> kv_pool_;
    size_t kv_pool_bytes_ = 0;
    size_t kv_pool_limit_bytes_ = 4ULL << 30; // 4 GiB default host-RAM LRU budget (~30x 16K chats!)
    uint64_t kv_pool_tick_ = 0;

    static void launch_bf16_swiglu(hipStream_t st, const float *X, const uint16_t *Wg, const uint16_t *Wu,
                                   float *Y, int M, int N, int K) {
        if (M == 1) hy41_gemv_bf16_swiglu_m<1><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Wu, Y, N, K);
        else if (M == 2) hy41_gemv_bf16_swiglu_m<2><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Wu, Y, N, K);
        else if (M == 3) hy41_gemv_bf16_swiglu_m<3><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Wu, Y, N, K);
        else if (M == 4) hy41_gemv_bf16_swiglu_m<4><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Wu, Y, N, K);
        else if (M == 5) hy41_gemv_bf16_swiglu_m<5><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Wu, Y, N, K);
        else if (M == 6) hy41_gemv_bf16_swiglu_m<6><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Wu, Y, N, K);
        else if (M == 7) hy41_gemv_bf16_swiglu_m<7><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Wu, Y, N, K);
        else hy41_gemv_bf16_swiglu_m<8><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Wu, Y, N, K);
    }

    static void launch_mxfp8_swiglu(hipStream_t st, const float *X,
                                    const uint8_t *Wg, const uint8_t *Sg,
                                    const uint8_t *Wu, const uint8_t *Su,
                                    float *Y, int M, int N, int K) {
        if (M == 1) hy41_gemv_mxfp8_swiglu_m<1><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Sg, Wu, Su, Y, N, K);
        else if (M == 2) hy41_gemv_mxfp8_swiglu_m<2><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Sg, Wu, Su, Y, N, K);
        else if (M == 3) hy41_gemv_mxfp8_swiglu_m<3><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Sg, Wu, Su, Y, N, K);
        else if (M == 4) hy41_gemv_mxfp8_swiglu_m<4><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Sg, Wu, Su, Y, N, K);
        else if (M == 5) hy41_gemv_mxfp8_swiglu_m<5><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Sg, Wu, Su, Y, N, K);
        else if (M == 6) hy41_gemv_mxfp8_swiglu_m<6><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Sg, Wu, Su, Y, N, K);
        else if (M == 7) hy41_gemv_mxfp8_swiglu_m<7><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Sg, Wu, Su, Y, N, K);
        else hy41_gemv_mxfp8_swiglu_m<8><<<(N + 3) / 4, 128, 0, st>>>(X, Wg, Sg, Wu, Su, Y, N, K);
    }

    static void launch_bf16(hipStream_t st, const float *X, const uint16_t *W, const uint16_t *bias,
                            float *Y, int M, int N, int K, bool add_out,
                            const int32_t *d_pos_gate = nullptr, int min_pos = 0) {
        if (M == 1) {
            hy41_gemv_bf16<<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, add_out, d_pos_gate, min_pos);
        } else if (M == 2) {
            hy41_gemv_bf16_m<2><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, add_out, d_pos_gate, min_pos);
        } else if (M == 3) {
            hy41_gemv_bf16_m<3><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, add_out, d_pos_gate, min_pos);
        } else if (M == 4) {
            hy41_gemv_bf16_m<4><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, add_out, d_pos_gate, min_pos);
        } else if (M == 5) {
            hy41_gemv_bf16_m<5><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, add_out, d_pos_gate, min_pos);
        } else if (M == 6) {
            hy41_gemv_bf16_m<6><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, add_out, d_pos_gate, min_pos);
        } else if (M == 7) {
            hy41_gemv_bf16_m<7><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, add_out, d_pos_gate, min_pos);
        } else if (M == 8) {
            hy41_gemv_bf16_m<8><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, add_out, d_pos_gate, min_pos);
        } else if (M <= 16) {
            hy41_gemm_bf16_wmma_m16<<<(N + 63) / 64, 128, 0, st>>>(X, W, bias, Y, M, N, K, add_out);
        } else {
            hy41_gemm_bf16_wmma<<<dim3((N + 63) / 64, (M + 63) / 64), 128, 0, st>>>(X, W, bias, Y, M, N, K, add_out);
        }
    }

    static void launch_bf16_f16(hipStream_t st, const float *X, const uint16_t *W, const uint16_t *bias,
                                _Float16 *Y, int M, int N, int K) {
        if (M == 1)      hy41_gemv_bf16<_Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, false);
        else if (M == 2) hy41_gemv_bf16_m<2, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, false);
        else if (M == 3) hy41_gemv_bf16_m<3, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, false);
        else if (M == 4) hy41_gemv_bf16_m<4, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, false);
        else if (M == 5) hy41_gemv_bf16_m<5, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, false);
        else if (M == 6) hy41_gemv_bf16_m<6, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, false);
        else if (M == 7) hy41_gemv_bf16_m<7, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, false);
        else             hy41_gemv_bf16_m<8, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, bias, Y, N, K, false);
    }

    static void launch_mxfp8_f16(hipStream_t st, const float *X, const uint8_t *W, const uint8_t *S,
                                 _Float16 *Y, int M, int N, int K, int K_stride = 0) {
        if (K == 512 && M <= 8) {
            const int blks = (N + 7) / 8;
            if (M == 1)      hy41_gemv_mxfp8_k512<_Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, false, K_stride);
            else if (M == 2) hy41_gemv_mxfp8_m_k512<2, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, false, K_stride);
            else if (M == 3) hy41_gemv_mxfp8_m_k512<3, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, false, K_stride);
            else if (M == 4) hy41_gemv_mxfp8_m_k512<4, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, false, K_stride);
            else if (M == 5) hy41_gemv_mxfp8_m_k512<5, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, false, K_stride);
            else if (M == 6) hy41_gemv_mxfp8_m_k512<6, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, false, K_stride);
            else if (M == 7) hy41_gemv_mxfp8_m_k512<7, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, false, K_stride);
            else             hy41_gemv_mxfp8_m_k512<8, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, false, K_stride);
            return;
        }
        if (M <= 8 && K > 512) {
            const int blks = (N + 7) / 8;
            if (M == 1)      hy41_gemv_mxfp8_hw16<_Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
            else if (M == 2) hy41_gemv_mxfp8_m_hw16<2, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
            else if (M == 3) hy41_gemv_mxfp8_m_hw16<3, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
            else if (M == 4) hy41_gemv_mxfp8_m_hw16<4, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
            else if (M == 5) hy41_gemv_mxfp8_m_hw16<5, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
            else if (M == 6) hy41_gemv_mxfp8_m_hw16<6, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
            else if (M == 7) hy41_gemv_mxfp8_m_hw16<7, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
            else             hy41_gemv_mxfp8_m_hw16<8, _Float16><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
            return;
        }
        if (M == 1)      hy41_gemv_mxfp8<_Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
        else if (M == 2) hy41_gemv_mxfp8_m<2, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
        else if (M == 3) hy41_gemv_mxfp8_m<3, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
        else if (M == 4) hy41_gemv_mxfp8_m<4, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
        else if (M == 5) hy41_gemv_mxfp8_m<5, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
        else if (M == 6) hy41_gemv_mxfp8_m<6, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
        else if (M == 7) hy41_gemv_mxfp8_m<7, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
        else             hy41_gemv_mxfp8_m<8, _Float16><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, false, K_stride);
    }

    static void launch_bf16_qk(hipStream_t st, const float *X,
                               const uint16_t *W0, float *Y0, int N0,
                               const uint16_t *W1, float *Y1, int N1,
                               int M, int K) {
        const int blks = (N0 + N1 + 3) / 4;
        if (M == 1)      hy41_gemv_bf16_qk_m<1><<<blks, 128, 0, st>>>(X, W0, Y0, N0, W1, Y1, N1, K);
        else if (M == 2) hy41_gemv_bf16_qk_m<2><<<blks, 128, 0, st>>>(X, W0, Y0, N0, W1, Y1, N1, K);
        else if (M == 3) hy41_gemv_bf16_qk_m<3><<<blks, 128, 0, st>>>(X, W0, Y0, N0, W1, Y1, N1, K);
        else if (M == 4) hy41_gemv_bf16_qk_m<4><<<blks, 128, 0, st>>>(X, W0, Y0, N0, W1, Y1, N1, K);
        else if (M == 5) hy41_gemv_bf16_qk_m<5><<<blks, 128, 0, st>>>(X, W0, Y0, N0, W1, Y1, N1, K);
        else if (M == 6) hy41_gemv_bf16_qk_m<6><<<blks, 128, 0, st>>>(X, W0, Y0, N0, W1, Y1, N1, K);
        else if (M == 7) hy41_gemv_bf16_qk_m<7><<<blks, 128, 0, st>>>(X, W0, Y0, N0, W1, Y1, N1, K);
        else             hy41_gemv_bf16_qk_m<8><<<blks, 128, 0, st>>>(X, W0, Y0, N0, W1, Y1, N1, K);
    }

    static void launch_mxfp8_rdown_shgu(hipStream_t st, const float *X,
                                        const uint8_t *Wr, const uint8_t *Sr, float *Yr, int N0,
                                        const uint8_t *Wg, const uint8_t *Sg,
                                        const uint8_t *Wu, const uint8_t *Su, float *Ys, int N1,
                                        int M, int K) {
        const int blks = (N0 + 7) / 8 + (N1 + 3) / 4;
        if (M == 1)      hy41_gemv_mxfp8_rdown_shgu_m<1><<<blks, 128, 0, st>>>(X, Wr, Sr, Yr, N0, Wg, Sg, Wu, Su, Ys, N1, K);
        else if (M == 2) hy41_gemv_mxfp8_rdown_shgu_m<2><<<blks, 128, 0, st>>>(X, Wr, Sr, Yr, N0, Wg, Sg, Wu, Su, Ys, N1, K);
        else if (M == 3) hy41_gemv_mxfp8_rdown_shgu_m<3><<<blks, 128, 0, st>>>(X, Wr, Sr, Yr, N0, Wg, Sg, Wu, Su, Ys, N1, K);
        else if (M == 4) hy41_gemv_mxfp8_rdown_shgu_m<4><<<blks, 128, 0, st>>>(X, Wr, Sr, Yr, N0, Wg, Sg, Wu, Su, Ys, N1, K);
        else if (M == 5) hy41_gemv_mxfp8_rdown_shgu_m<5><<<blks, 128, 0, st>>>(X, Wr, Sr, Yr, N0, Wg, Sg, Wu, Su, Ys, N1, K);
        else if (M == 6) hy41_gemv_mxfp8_rdown_shgu_m<6><<<blks, 128, 0, st>>>(X, Wr, Sr, Yr, N0, Wg, Sg, Wu, Su, Ys, N1, K);
        else if (M == 7) hy41_gemv_mxfp8_rdown_shgu_m<7><<<blks, 128, 0, st>>>(X, Wr, Sr, Yr, N0, Wg, Sg, Wu, Su, Ys, N1, K);
        else             hy41_gemv_mxfp8_rdown_shgu_m<8><<<blks, 128, 0, st>>>(X, Wr, Sr, Yr, N0, Wg, Sg, Wu, Su, Ys, N1, K);
    }

    static void launch_mxfp8_qkg(hipStream_t st, const float *X,
                                 const uint8_t *W0, const uint8_t *S0, float *Y0, int N0,
                                 const uint8_t *W1, const uint8_t *S1, float *Y1, int N1,
                                 const uint8_t *W2, const uint8_t *S2, float *Y2, int N2,
                                 int M, int K) {
        const int blks = (N0 + N1 + N2 + 3) / 4;
        if (M == 1)      hy41_gemv_mxfp8_qkg<<<blks, 128, 0, st>>>(X, W0, S0, Y0, N0, W1, S1, Y1, N1, W2, S2, Y2, N2, K);
        else if (M == 2) hy41_gemv_mxfp8_qkg_m<2><<<blks, 128, 0, st>>>(X, W0, S0, Y0, N0, W1, S1, Y1, N1, W2, S2, Y2, N2, K);
        else if (M == 3) hy41_gemv_mxfp8_qkg_m<3><<<blks, 128, 0, st>>>(X, W0, S0, Y0, N0, W1, S1, Y1, N1, W2, S2, Y2, N2, K);
        else if (M == 4) hy41_gemv_mxfp8_qkg_m<4><<<blks, 128, 0, st>>>(X, W0, S0, Y0, N0, W1, S1, Y1, N1, W2, S2, Y2, N2, K);
        else if (M == 5) hy41_gemv_mxfp8_qkg_m<5><<<blks, 128, 0, st>>>(X, W0, S0, Y0, N0, W1, S1, Y1, N1, W2, S2, Y2, N2, K);
        else if (M == 6) hy41_gemv_mxfp8_qkg_m<6><<<blks, 128, 0, st>>>(X, W0, S0, Y0, N0, W1, S1, Y1, N1, W2, S2, Y2, N2, K);
        else if (M == 7) hy41_gemv_mxfp8_qkg_m<7><<<blks, 128, 0, st>>>(X, W0, S0, Y0, N0, W1, S1, Y1, N1, W2, S2, Y2, N2, K);
        else             hy41_gemv_mxfp8_qkg_m<8><<<blks, 128, 0, st>>>(X, W0, S0, Y0, N0, W1, S1, Y1, N1, W2, S2, Y2, N2, K);
    }

    static void launch_mxfp8(hipStream_t st, const float *X, const uint8_t *W, const uint8_t *S,
                             float *Y, int M, int N, int K, bool add_out, int K_stride = 0) {
        if (K == 512 && M <= 8) {
            const int blks = (N + 7) / 8;
            if (M == 1) hy41_gemv_mxfp8_k512<<<blks, 128, 0, st>>>(X, W, S, Y, N, add_out, K_stride);
            else if (M == 2) hy41_gemv_mxfp8_m_k512<2><<<blks, 128, 0, st>>>(X, W, S, Y, N, add_out, K_stride);
            else if (M == 3) hy41_gemv_mxfp8_m_k512<3><<<blks, 128, 0, st>>>(X, W, S, Y, N, add_out, K_stride);
            else if (M == 4) hy41_gemv_mxfp8_m_k512<4><<<blks, 128, 0, st>>>(X, W, S, Y, N, add_out, K_stride);
            else if (M == 5) hy41_gemv_mxfp8_m_k512<5><<<blks, 128, 0, st>>>(X, W, S, Y, N, add_out, K_stride);
            else if (M == 6) hy41_gemv_mxfp8_m_k512<6><<<blks, 128, 0, st>>>(X, W, S, Y, N, add_out, K_stride);
            else if (M == 7) hy41_gemv_mxfp8_m_k512<7><<<blks, 128, 0, st>>>(X, W, S, Y, N, add_out, K_stride);
            else             hy41_gemv_mxfp8_m_k512<8><<<blks, 128, 0, st>>>(X, W, S, Y, N, add_out, K_stride);
            return;
        }
        if (M <= 8 && K > 512) {
            const int blks = (N + 7) / 8;
            if (M == 1)      hy41_gemv_mxfp8_hw16<<<blks, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
            else if (M == 2) hy41_gemv_mxfp8_m_hw16<2><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
            else if (M == 3) hy41_gemv_mxfp8_m_hw16<3><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
            else if (M == 4) hy41_gemv_mxfp8_m_hw16<4><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
            else if (M == 5) hy41_gemv_mxfp8_m_hw16<5><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
            else if (M == 6) hy41_gemv_mxfp8_m_hw16<6><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
            else if (M == 7) hy41_gemv_mxfp8_m_hw16<7><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
            else             hy41_gemv_mxfp8_m_hw16<8><<<blks, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
            return;
        }
        if (M == 1) {
            hy41_gemv_mxfp8<<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
        } else if (M == 2) {
            hy41_gemv_mxfp8_m<2><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
        } else if (M == 3) {
            hy41_gemv_mxfp8_m<3><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
        } else if (M == 4) {
            hy41_gemv_mxfp8_m<4><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
        } else if (M == 5) {
            hy41_gemv_mxfp8_m<5><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
        } else if (M == 6) {
            hy41_gemv_mxfp8_m<6><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
        } else if (M == 7) {
            hy41_gemv_mxfp8_m<7><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
        } else if (M == 8) {
            hy41_gemv_mxfp8_m<8><<<(N + 3) / 4, 128, 0, st>>>(X, W, S, Y, N, K, add_out, K_stride);
        } else if (M <= 16) {
            hy41_gemm_mxfp8_wmma_m16<<<(N + 63) / 64, 128, 0, st>>>(X, W, S, Y, M, N, K, add_out);
        } else {
            hy41_gemm_mxfp8_wmma<<<dim3((N + 127) / 128, (M + 63) / 64), 128, 0, st>>>(X, W, S, Y, M, N, K, add_out);
        }
    }

    void sync_all() {
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipStreamSynchronize(ranks_[r].stream));
        }
    }

    // Record T-token (T=1 decode, T=2..8 verify, or T=2..8 batched multi-slot verify) full 42-layer graph for rank r!
    uint32_t emit_target_graph_rank(int r, int T, bool batched = false) {
        auto &rk = ranks_[r];
        auto st = rk.stream;
        uint32_t k = 0;
        const int32_t *pos_p    = batched ? h_ver_eng_.data()->bt_pos        : &h_ver_eng_.data()->ver_pos;
        const uint32_t *bar_p   = batched ? &h_ver_eng_.data()->bt_bar_base  : &h_ver_eng_.data()->ver_bar_base;
        const int32_t *tok_p    = batched ? h_ver_eng_.data()->bt_tok_ids    : h_ver_eng_.data()->ver_tok_ids;
        const int32_t *rdelta_p = batched ? h_ver_eng_.data()->bt_rope_delta : rk.d_rope_delta.data();
        const int32_t *mla_p    = batched ? h_ver_eng_.data()->bt_mla_base   : rk.d_mla_base.data();
        const int32_t *swa_p    = batched ? h_ver_eng_.data()->bt_swa_base   : rk.d_swa_base.data();
        const int32_t *slot_p   = batched ? h_ver_eng_.data()->bt_slot_idx   : rk.d_slot_idx.data();

        // 1. Direct portable pinned embed_w lookup on all 3 GPUs (eliminates 1 P2P barrier + 768 KB peer copy!)
        hy41_embed_init<<<dim3(T, 12), 256, 0, st>>>(ranks_[0].embed_w.data(), tok_p, rk.x.data(), T);

        // 2. 42 Layers
        bool hc_pre_done = false;
        for (int il = 0; il < kLayers; ++il) {
            int mod = -1;
            for (int m = 0; m < 4; ++m) if (EngramHost::kLayers[m] == il) mod = m;
            if (mod >= 0) {
                hc_pre_done = false;
                // 3-way sharded Engram (R0: keys 0-1, R1: keys 2-3, R2: value) — 2.5x faster & 0 extra barriers!
                auto &eg = rk.engram[mod];
                hy41_wait_host_flag<<<1, 1, 0, st>>>(&h_ver_eng_.data()->ready[mod]);
                const uint16_t *raw = h_ver_eng_.data()->raw + size_t(mod) * T * 16 * 96;
                const uint8_t *val = h_ver_eng_.data()->val + size_t(mod) * T;
                hy41_engram_head_norm<<<dim3(T, 16), 32, 0, st>>>(raw, eg.ln_w.data(), val, rk.eng_r.data());
                const int n_proj = (r < 2) ? 2 : 1;
                launch_bf16(st, rk.eng_r.data(), eg.kv_w.data(), eg.kv_b.data(), rk.eng_kv.data(), T, n_proj * kHidden, 1536, false);
                if (r < 2) {
                    hy41_engram_compute_gates2<<<T, 256, 0, st>>>(
                        rk.x.data(), rk.eng_kv.data(), eg.norm_k.data(), eg.norm_q.data(),
                        val, reinterpret_cast<float *>(rk.p2p_bcast.data()), r * 2);
                } else {
                    hy41_engram_compute_basev<<<T, 256, 0, st>>>(
                        rk.eng_kv.data(), eg.pre_gamma.data(), val,
                        nullptr, reinterpret_cast<float *>(rk.p2p_bcast.data()));
                }
                hy41_p2p_barrier<<<1, 1, 0, st>>>(p2p_flags_, r, bar_p, ++k);
                hy41_engram_apply_sharded_f32<<<dim3(T, 12), 256, 0, st>>>(
                    rk.x.data(),
                    reinterpret_cast<const float *>(ranks_[2].p2p_bcast.data()),
                    reinterpret_cast<const float *>(ranks_[0].p2p_bcast.data()),
                    reinterpret_cast<const float *>(ranks_[1].p2p_bcast.data()),
                    eg.hc_scales.data(), T);
            }

            auto &L = rk.layers[il];
            const int NH = L.local_NH;
            const int QD = NH * 256;

            // Attention
            if (!hc_pre_done) {
                hy41_hc_pre_mix<<<dim3(8, T), 256, 0, st>>>(
                    rk.x.data(), L.hc_attn_fn.data(), L.hc_attn_sc.data(), L.hc_attn_b.data(),
                    rk.pre.data(), rk.post.data(), kRmsEps, kHcEps, kHcMag);
                hy41_hc_pre_apply<<<T, 256, 0, st>>>(rk.x.data(), rk.pre.data(), L.in_ln.data(), rk.cur.data(), kRmsEps);
            }
            if (L.attn_bf16) {
                launch_mxfp8_qkg(st, rk.cur.data(),
                                 L.q_a_w.data(), L.q_a_s.data(), rk.qa.data(), 1024,
                                 L.kv_a_w.data(), L.kv_a_s.data(), rk.kva.data(), 576,
                                 nullptr, nullptr, nullptr, 0, T, kHidden);
                hy41_rms_norm_bf16<<<T, 256, 0, st>>>(rk.qa.data(), L.q_a_ln.data(), rk.qr.data(), 1024, kRmsEps);
                launch_bf16(st, rk.qr.data(), L.q_b_bf16.data(), nullptr, rk.q.data(), T, QD, 1024, false);
                launch_bf16(st, rk.cur.data(), L.gate_bf16.data(), nullptr, rk.attn_gate.data(), T, QD, kHidden, false);
            } else {
                launch_mxfp8_qkg(st, rk.cur.data(),
                                 L.q_a_w.data(), L.q_a_s.data(), rk.qa.data(), 1024,
                                 L.kv_a_w.data(), L.kv_a_s.data(), rk.kva.data(), 576,
                                 L.gate_w.data(), L.gate_s.data(), rk.attn_gate.data(), QD, T, kHidden);
                hy41_rms_norm_bf16<<<T, 256, 0, st>>>(rk.qa.data(), L.q_a_ln.data(), rk.qr.data(), 1024, kRmsEps);
                launch_mxfp8(st, rk.qr.data(), L.q_b_w.data(), L.q_b_s.data(), rk.q.data(), T, QD, 1024, false);
            }
            hy41_q_rope_dpos<<<dim3(T, NH), 32, 0, st>>>(rk.q.data(), NH, pos_p, L.is_swa, rdelta_p, nullptr, 0, batched);
            const int32_t *d_kv_base = L.is_swa ? swa_p : mla_p;
            const int32_t *blk_p = L.is_swa ? nullptr : rk.d_blk_tbl.data();
            hy41_kv_split_norm_rope_fp8<<<T, 256, 0, st>>>(
                rk.kva.data(), L.kv_a_ln.data(), L.kv_cache.data(), L.kv_scales.data(),
                pos_p, L.cache_cap, L.is_swa, kRmsEps, rdelta_p, nullptr, 0, d_kv_base, batched, blk_p);
            int32_t *top_g_layer = nullptr;
            if (!L.is_swa) {
                const int max_pools = max_ctx_ >> 2;
                launch_bf16(st, rk.cur.data(), L.idx_tkp_w.data(), nullptr, rk.idx_ikp.data(), T, 128, kHidden, false);
                hy41_idx_update_pools<<<1, 128, 0, st>>>(
                    rk.idx_ikp.data(), L.idx_tkn_w.data(), L.idx_kv_w.data(), L.idx_kg_w.data(),
                    L.idx_ape.data(), L.idx_kn_w.data(), L.idx_iv_ring.data(), L.idx_ig_ring.data(),
                    L.idx_pool_k.data(), pos_p, T, kRmsEps, mla_p, slot_p, batched, rk.d_blk_tbl.data(),
                    rdelta_p);
                launch_bf16(st, rk.qr.data(), L.idx_q_w.data(), nullptr, rk.idx_iq.data(), T, 2048, 1024, false, batched ? nullptr : pos_p, 2048);
                hy41_idx_q_rope<<<dim3(T, 16), 32, 0, st>>>(rk.idx_iq.data(), pos_p, rdelta_p, nullptr, 0, batched);
                launch_bf16(st, rk.cur.data(), L.idx_hw_w.data(), nullptr, rk.idx_hw.data(), T, 16, kHidden, false, batched ? nullptr : pos_p, 2048);
                if (T == 1) {
                    hy41_idx_score_pools<<<std::min((max_pools + 3) / 4, 256), 128, 0, st>>>(
                        rk.idx_iq.data(), rk.idx_hw.data(), L.idx_pool_k.data(), rk.idx_scores.data(), max_pools, pos_p, T, mla_p, 0, rk.d_blk_tbl.data());
                } else if (batched) {
                    hy41_idx_score_pools_wmma<<<dim3(256, 1, 4), 64, 0, st>>>(
                        rk.idx_iq.data(), rk.idx_hw.data(), L.idx_pool_k.data(), rk.idx_scores.data(),
                        T, 0, max_pools, pos_p, mla_p, h_ver_eng_.data()->bt_slot_off, h_ver_eng_.data()->bt_slot_cnt, 0, rk.d_blk_tbl.data());
                } else {
                    hy41_idx_score_pools_wmma<<<dim3(256, 1), 64, 0, st>>>(
                        rk.idx_iq.data(), rk.idx_hw.data(), L.idx_pool_k.data(), rk.idx_scores.data(), T, 0, max_pools, pos_p, mla_p, nullptr, nullptr, 0, rk.d_blk_tbl.data());
                }
                int32_t *top_g_out = rk.idx_top_g.data();
                if (has_dfly_) {
                    for (int d = 0; d < kDflyLayers; ++d) {
                        if (kDflyTargetKv[d] == il) {
                            top_g_out = rk.dfly_top_g_ver.data() + size_t(d) * kDflyBlock * 511;
                            break;
                        }
                    }
                }
                hy41_idx_top511<<<T, 256, 0, st>>>(rk.idx_scores.data(), top_g_out, max_pools, pos_p, batched);
                top_g_layer = top_g_out;
            }
            if (T == 1) {
                hy41_mla_absorb_q_coal<<<dim3(512 / 4, NH, 1), 128, 0, st>>>(rk.q.data(), L.w_ukT.data(), rk.q_abs.data(), NH);
            } else {
                hy41_mla_absorb_q_wmma<<<dim3(512 / 32, (T + 15) / 16, NH), 64, 0, st>>>(rk.q.data(), L.w_ukT.data(), rk.q_abs.data(), T, NH);
            }
            if (T == 1) {
                hy41_mla_attn_fp8_split<<<dim3(16, NH, T), 32, 0, st>>>(
                    rk.q_abs.data(), rk.q.data(), L.kv_cache.data(), L.kv_scales.data(),
                    rk.attn_part_acc.data(), rk.attn_part_m.data(), rk.attn_part_l.data(),
                    NH, pos_p, L.cache_cap, L.is_swa, kSwaWindow,
                    L.is_swa ? nullptr : top_g_layer, false, d_kv_base, blk_p);
                hy41_mla_attn_combine<<<dim3(NH, T), 128, 0, st>>>(
                    rk.attn_part_acc.data(), rk.attn_part_m.data(), rk.attn_part_l.data(),
                    L.sinks.data(), rk.lat_out.data(), NH, 16);
            } else {
                hy41_mla_attn_fp8_split_wmma<<<dim3(16, (NH + 15) / 16, T), 128, 0, st>>>(
                    rk.q_abs.data(), rk.q.data(), L.kv_cache.data(), L.kv_scales.data(),
                    rk.attn_part_acc.data(), rk.attn_part_m.data(), rk.attn_part_l.data(),
                    NH, pos_p, L.cache_cap, L.is_swa, kSwaWindow,
                    L.is_swa ? nullptr : top_g_layer, false, d_kv_base, batched, blk_p);
                hy41_mla_attn_combine<<<dim3(NH, T), 128, 0, st>>>(
                    rk.attn_part_acc.data(), rk.attn_part_m.data(), rk.attn_part_l.data(),
                    L.sinks.data(), rk.lat_out.data(), NH, 16);
            }
            if (T == 1) {
                hy41_mla_v_gate<<<dim3(256 / 4, NH, 1), 128, 0, st>>>(
                    rk.lat_out.data(), L.w_uv.data(), rk.attn_gate.data(), rk.attn_out.data(), NH);
            } else {
                hy41_mla_v_gate_wmma<<<dim3(256 / 16, (T + 15) / 16, NH), 32, 0, st>>>(
                    rk.lat_out.data(), L.w_uv.data(), rk.attn_gate.data(), rk.attn_out.data(), T, NH);
            }
            // Direct _Float16 output into p2p_buf[0] (eliminates 42 f32_to_f16 launches + FP32 o_part round-trips!)
            if (L.attn_bf16) {
                launch_bf16_f16(st, rk.attn_out.data(), L.o_bf16.data(), nullptr, rk.p2p_buf[0].data(), T, kHidden, QD);
            } else {
                launch_mxfp8_f16(st, rk.attn_out.data(), L.o_w.data(), L.o_s.data(), rk.p2p_buf[0].data(), T, kHidden, QD);
            }

            // Attention P2P All-Reduce via p2p_buf[0] (P2P barrier folded directly into consumer kernel!)
            if (T >= 2) {
                hy41_p2p_sum3_f16_rms_hc_post_pre_fused<<<T, 256, 0, st>>>(
                    ranks_[0].p2p_buf[0].data(), ranks_[1].p2p_buf[0].data(), ranks_[2].p2p_buf[0].data(),
                    L.post_proj_ln.data(), rk.post.data(), rk.x.data(),
                    L.hc_mlp_fn.data(), L.hc_mlp_sc.data(), L.hc_mlp_b.data(),
                    L.post_attn_ln.data(), rk.cur.data(), kRmsEps, kHcEps, kHcMag,
                    p2p_flags_, r, bar_p, ++k);
            } else {
                hy41_p2p_sum3_f16_rms_hc_post<<<T, 256, 0, st>>>(
                    ranks_[0].p2p_buf[0].data(), ranks_[1].p2p_buf[0].data(), ranks_[2].p2p_buf[0].data(),
                    L.post_proj_ln.data(), rk.post.data(), rk.x.data(), kRmsEps,
                    p2p_flags_, r, bar_p, ++k);
                hy41_hc_pre_mix<<<dim3(8, T), 256, 0, st>>>(
                    rk.x.data(), L.hc_mlp_fn.data(), L.hc_mlp_sc.data(), L.hc_mlp_b.data(),
                    rk.pre.data(), rk.post.data(), kRmsEps, kHcEps, kHcMag);
                hy41_hc_pre_apply<<<T, 256, 0, st>>>(rk.x.data(), rk.pre.data(), L.post_attn_ln.data(), rk.cur.data(), kRmsEps);
            }
            // MLP
            if (il == 0) {
                launch_bf16_swiglu(st, rk.cur.data(), L.d_gate_w.data(), L.d_up_w.data(), rk.mlp_g.data(), T, 4608, kHidden);
                launch_bf16_f16(st, rk.mlp_g.data(), L.d_down_w.data(), nullptr, rk.p2p_buf[1].data(), T, kHidden, 4608);
                hy41_p2p_sum3_f16_rms_hc_post<<<T, 256, 0, st>>>(
                    ranks_[0].p2p_buf[1].data(), ranks_[1].p2p_buf[1].data(), ranks_[2].p2p_buf[1].data(),
                    L.post_fc2_ln.data(), rk.post.data(), rk.x.data(), kRmsEps,
                    p2p_flags_, r, bar_p, ++k);
                hc_pre_done = false;
            } else {
                launch_bf16(st, rk.cur.data(), L.router_w.data(), nullptr, rk.r_logits.data(), T, 512, kHidden, false);
                hy41_moe_router<<<T, 32, 0, st>>>(rk.r_logits.data(), L.router_b.data(), rk.top_idx.data(), rk.top_w.data(), kRoutedScale);
                const size_t sh_w_off = size_t(r) * 512ULL * kHidden;
                const size_t sh_s_off = size_t(r) * 512ULL * (kHidden / 32);
                launch_mxfp8_rdown_shgu(st, rk.cur.data(),
                                        L.r_down_w.data(), L.r_down_s.data(), rk.z.data(), 1536,
                                        L.sh_gate_w.data() + sh_w_off, L.sh_gate_s.data() + sh_s_off,
                                        L.sh_up_w.data() + sh_w_off,   L.sh_up_s.data() + sh_s_off,
                                        rk.mlp_u.data(), 512, T, kHidden);
                if (T == 1) {
                    hy41_moe_mxfp4_gate_up_v4<<<dim3(1536 / 8, 16, 1), 128, 0, st>>>(
                        rk.z.data(), rk.top_idx.data(), L.exp_gu_p.data(), L.exp_gu_s.data(),
                        rk.h_mid_dec.data(), kExpBegin[r], kExpEnd[r], kSwigluLimit);
                    hy41_moe_mxfp4_down_accum_v4<_Float16><<<dim3(1536 / 8, 1), 128, 0, st>>>(
                        rk.h_mid_dec.data(), rk.top_idx.data(), rk.top_w.data(), L.exp_dn_p.data(), L.exp_dn_s.data(),
                        rk.p2p_buf[1].data(), kExpBegin[r], kExpEnd[r]);
                } else {
                    const int max_act = std::min(kExpEnd[r] - kExpBegin[r], T * 16);
                    const int grid_act = std::min(max_act, 32);
                    hy41_moe_group_local<<<1, 256, 0, st>>>(
                        rk.top_idx.data(), T, kExpBegin[r], kExpEnd[r],
                        rk.e_off.data(), rk.e_tok.data(), rk.e_active_ids.data(), rk.e_num_active.data());
                    hy41_moe_mxfp4_gate_up_ver<<<dim3(1536 / 8, grid_act), 128, 0, st>>>(
                        rk.z.data(), rk.e_off.data(), rk.e_tok.data(), rk.e_active_ids.data(), rk.e_num_active.data(),
                        L.exp_gu_p.data(), L.exp_gu_s.data(), rk.h_mid_dec.data(), kSwigluLimit);
                    hy41_moe_mxfp4_down_ver<<<dim3(1536 / 8, grid_act), 128, 0, st>>>(
                        rk.h_mid_dec.data(), rk.top_w.data(), rk.e_off.data(), rk.e_tok.data(),
                        rk.e_active_ids.data(), rk.e_num_active.data(),
                        L.exp_dn_p.data(), L.exp_dn_s.data(), rk.mlp_g.data());
                    hy41_moe_reduce_slots<_Float16><<<dim3(1536 / 256, T), 256, 0, st>>>(
                        rk.mlp_g.data(), rk.top_idx.data(), kExpBegin[r], kExpEnd[r], rk.p2p_buf[1].data());
                }
                // Decode/verify: sh_down reads rk.mlp_u (computed alongside r_down above) and writes _Float16 directly to p2p_buf[1]!
                launch_mxfp8_f16(st, rk.mlp_u.data(),
                                 L.sh_down_w.data() + size_t(r) * 512, L.sh_down_s.data() + size_t(r) * 16,
                                 rk.p2p_buf[1].data() + size_t(T) * 1536, T, kHidden, 512, 1536);

                hy41_p2p_sum3_unpack2_f16<<<(((T * 4608) >> 3) + 255) / 256, 256, 0, st>>>(
                    ranks_[0].p2p_buf[1].data(), ranks_[1].p2p_buf[1].data(), ranks_[2].p2p_buf[1].data(),
                    rk.zout_sum.data(), T * 1536, rk.sub.data(), T * kHidden,
                    p2p_flags_, r, bar_p, ++k);
                launch_mxfp8(st, rk.zout_sum.data(), L.r_up_w.data(), L.r_up_s.data(), rk.sub.data(), T, kHidden, 1536, true);
                bool next_engram = (il + 1 >= kLayers);
                if (!next_engram) {
                    for (int m = 0; m < 4; ++m) if (EngramHost::kLayers[m] == il + 1) next_engram = true;
                }
                if (T >= 2 && !next_engram) {
                    auto &Ln = rk.layers[il + 1];
                    hy41_rms_norm_bf16_hc_post_pre_fused<<<T, 256, 0, st>>>(
                        rk.x.data(), rk.sub.data(), L.combine_ln.data(), rk.post.data(),
                        Ln.hc_attn_fn.data(), Ln.hc_attn_sc.data(), Ln.hc_attn_b.data(),
                        Ln.in_ln.data(), rk.cur.data(), kRmsEps, kHcEps, kHcMag);
                    hc_pre_done = true;
                } else {
                    hy41_rms_norm_bf16_hc_post<<<T, 256, 0, st>>>(rk.x.data(), rk.sub.data(), L.combine_ln.data(), rk.post.data(), kRmsEps);
                    hc_pre_done = false;
                }
            }
        }

        // 3. Final head (rk.cur holds h_final[T, 3072]!) + sharded lm_head + local argmax + in-graph 3-rank reduce on GPU 0
        hy41_hc_head_norm<<<T, 256, 0, st>>>(
            rk.x.data(), rk.hc_head_fn.data(), rk.hc_head_sc.data(), rk.hc_head_b.data(),
            rk.final_norm.data(), rk.cur.data(), kRmsEps, kHcEps);
        launch_mxfp8(st, rk.cur.data(), rk.lm_head.data(), rk.lm_head_s.data(), rk.logits.data(), T, kVocabCount[r], kHidden, false);
        hy41_argmax_local<<<T, 256, 0, st>>>(rk.logits.data(), kVocabCount[r], kVocabBegin[r], rk.arg_val.data(), rk.arg_idx.data());
        if (!batched && T == 1 && has_dfly_) {
            // Run before final P2P barrier so all 3 ranks finish reading coherent pos_p before rank 0 wakes host.
            hy41_spec_commit_state<<<(r == 0 ? kDflyLayers + 1 : kDflyLayers), 256, 0, st>>>(
                rk.cur.data(), rk.h_prev.data(),
                rk.dfly_top_g_ver.data(), rk.dfly_top_g.data(),
                0, kDflyLayers, kDflyBlock, r == 0, false, pos_p);
        }
        hy41_p2p_barrier<<<1, 1, 0, st>>>(p2p_flags_, r, bar_p, ++k);
        if (r == 0) {
            hy41_verify_argmax3<<<1, 32, 0, st>>>(
                ranks_[0].arg_val.data(), ranks_[0].arg_idx.data(),
                ranks_[1].arg_val.data(), ranks_[1].arg_idx.data(),
                ranks_[2].arg_val.data(), ranks_[2].arg_idx.data(),
                h_ver_eng_.data()->out_ver_best, T,
                &h_ver_eng_.data()->ver_done_seq, &h_ver_eng_.data()->ver_req_seq);
        }
        return k;
    }

    // Record 1-shot DFly 2.1 (B=K backbone + K autoregressive logit-correction slots) graph for rank r!
    uint32_t emit_dfly_graph_rank(int r, int K_draft) {
        auto &rk = ranks_[r];
        auto st = rk.stream;
        uint32_t k = 0;
        const int B = K_draft; // sample_from_anchor = true!
        const int32_t *d_pos = &h_ver_eng_.data()->dfly_pos;
        const uint32_t *d_bar = &h_ver_eng_.data()->dfly_bar_base;
        const int32_t *d_bids = h_ver_eng_.data()->dfly_bids;

        // 1. Embed [x_a, MASK x 6] + MTP Fuse012 on GPU 0 -> broadcast dfly_H[7, 3072]
        if (r == 0) {
            hy41_dfly_embed_rows<<<dim3(B, 12), 256, 0, st>>>(rk.embed_w.data(), d_bids, rk.dfly_H.data(), B);
            hy41_dfly_cat2_norm<<<1, 256, 0, st>>>(
                rk.dfly_H.data(), rk.dfly_enorm.data(), rk.h_prev.data(), rk.dfly_hnorm.data(), rk.dfly_hcin.data(), kRmsEps);
            launch_bf16(st, rk.dfly_hcin.data(), rk.dfly_eh_w.data(), nullptr, rk.dfly_g.data(), 1, kHidden, 2 * kHidden, false);
            hy41_dfly_fuse012<<<12, 256, 0, st>>>(rk.dfly_H.data(), rk.dfly_g0.data(), rk.dfly_g1.data(), rk.dfly_g2.data(), rk.dfly_g.data(), B);
        }
        hy41_p2p_barrier<<<1, 1, 0, st>>>(p2p_flags_, r, d_bar, ++k);
        if (r != 0) {
            hy41_copy_f32_peer<<<((B * kHidden) / 4 + 255) / 256, 256, 0, st>>>(ranks_[0].dfly_H.data(), rk.dfly_H.data(), B * kHidden);
        }

        // 2. 5 DFly 2.1 layers (TP=3 sharded MLA + dense SwiGLU MLP, reading target KV at {25,29,33,37,41}!)
        hy41_rms_norm_bf16<<<B, 256, 0, st>>>(rk.dfly_H.data(), rk.dfly_layers[0].in_ln.data(), rk.cur.data(), kHidden, kRmsEps);
        for (int d = 0; d < kDflyLayers; ++d) {
            auto &DL = rk.dfly_layers[d];
            auto &TL = rk.layers[kDflyTargetKv[d]];
            const int NH = DL.local_NH;
            const int QD = NH * 256;

            launch_bf16_qk(st, rk.cur.data(), DL.q_a_w.data(), rk.qa.data(), 1024, DL.kv_a_w.data(), rk.kva.data(), 576, B, kHidden);
            hy41_rms_norm_bf16<<<B, 256, 0, st>>>(rk.qa.data(), DL.q_a_ln.data(), rk.qr.data(), 1024, kRmsEps);
            launch_mxfp8(st, rk.qr.data(), DL.q_b_w.data(), DL.q_b_s.data(), rk.q.data(), B, QD, 1024, false);
            launch_mxfp8(st, rk.cur.data(), DL.gate_w.data(), DL.gate_s.data(), rk.attn_gate.data(), B, QD, kHidden, false);
            hy41_q_rope_dpos<<<dim3(B, NH), 32, 0, st>>>(rk.q.data(), NH, d_pos, false, rk.d_rope_delta.data());
            hy41_kv_split_norm_rope_fp8<<<B, 256, 0, st>>>(
                rk.kva.data(), DL.kv_a_ln.data(), TL.kv_cache.data(), TL.kv_scales.data(),
                d_pos, TL.cache_cap, false, kRmsEps, rk.d_rope_delta.data(), nullptr, 0, rk.d_mla_base.data(), false, rk.d_blk_tbl.data());
            hy41_mla_absorb_q_wmma<<<dim3(512 / 32, 1, NH), 64, 0, st>>>(rk.q.data(), DL.w_ukT.data(), rk.q_abs.data(), B, NH);
            hy41_mla_attn_fp8_split_wmma<<<dim3(16, (NH + 15) / 16, B), 128, 0, st>>>(
                rk.q_abs.data(), rk.q.data(), TL.kv_cache.data(), TL.kv_scales.data(),
                rk.attn_part_acc.data(), rk.attn_part_m.data(), rk.attn_part_l.data(),
                NH, d_pos, TL.cache_cap, false, kSwaWindow,
                rk.dfly_top_g.data() + size_t(d) * 511, true, rk.d_mla_base.data(), false, rk.d_blk_tbl.data());
            hy41_mla_attn_combine<<<dim3(NH, B), 128, 0, st>>>(
                rk.attn_part_acc.data(), rk.attn_part_m.data(), rk.attn_part_l.data(),
                DL.sinks.data(), rk.lat_out.data(), NH, 16);
            hy41_mla_v_gate_wmma<<<dim3(256 / 16, 1, NH), 32, 0, st>>>(
                rk.lat_out.data(), DL.w_uv.data(), rk.attn_gate.data(), rk.attn_out.data(), B, NH);
            launch_mxfp8_f16(st, rk.attn_out.data(), DL.o_w.data(), DL.o_s.data(), rk.p2p_buf[0].data(), B, kHidden, QD);

            hy41_p2p_sum3_f16_dfly_rms_resid_norm<<<B, 256, 0, st>>>(
                ranks_[0].p2p_buf[0].data(), ranks_[1].p2p_buf[0].data(), ranks_[2].p2p_buf[0].data(),
                DL.post_proj_ln.data(), DL.post_attn_ln.data(), rk.dfly_H.data(), rk.cur.data(), kRmsEps,
                p2p_flags_, r, d_bar, ++k);

            // Dense SwiGLU MLP (3072 intermediate/GPU = 9216/3)
            launch_mxfp8_swiglu(st, rk.cur.data(), DL.mlp_g_w.data(), DL.mlp_g_s.data(), DL.mlp_u_w.data(), DL.mlp_u_s.data(), rk.mlp_g.data(), B, 3072, kHidden);
            launch_mxfp8_f16(st, rk.mlp_g.data(), DL.mlp_d_w.data(), DL.mlp_d_s.data(), rk.p2p_buf[1].data(), B, kHidden, 3072);

            const uint16_t *next_ln = (d + 1 < kDflyLayers) ? rk.dfly_layers[d + 1].in_ln.data() : rk.dfly_final_norm.data();
            float *norm_dst = (d + 1 < kDflyLayers) ? rk.cur.data() : rk.dfly_Hf.data();
            hy41_p2p_sum3_f16_add_rms_norm<<<B, 256, 0, st>>>(
                ranks_[0].p2p_buf[1].data(), ranks_[1].p2p_buf[1].data(), ranks_[2].p2p_buf[1].data(),
                next_ln, rk.dfly_H.data(), norm_dst, kRmsEps,
                p2p_flags_, r, d_bar, ++k);
        }

        // 3. Sharded DFly MXFP8 lm_head for all B=7 rows (final_norm fused into layer 4 post-AR)!
        launch_mxfp8(st, rk.dfly_Hf.data(), rk.dfly_lm_w.data(), rk.dfly_lm_s.data(), rk.dfly_base_logits.data(), B, kVocabCount[r], kHidden, false);

        // 4. K_draft-slot Autoregressive Logit Correction Chain (TP=3 sharded across all 3 GPUs, fused embed+cat2_norm + SwiGLU + block-argmax!)
        const int lc_blks = (kVocabCount[r] + 31) / 32;
        for (int j = 0; j < K_draft; ++j) {
            const int32_t *tok_in = (j == 0) ? d_bids : (rk.dfly_chain.data() + j);
            hy41_dfly_cat2_norm_embed<<<1, 256, 0, st>>>(
                rk.dfly_Hf.data() + size_t(j) * kHidden, rk.dfly_lc_hnorm.data(),
                ranks_[0].embed_w.data(), tok_in,
                rk.dfly_lc_enorm.data(), rk.dfly_hcin.data(), kRmsEps);
            hy41_gemv_mxfp4_swiglu<<<(kHidden / 3) / 4, 128, 0, st>>>(
                rk.dfly_hcin.data(), rk.dfly_lc_g_p.data(), rk.dfly_lc_g_s.data(),
                rk.dfly_lc_u_p.data(), rk.dfly_lc_u_s.data(), rk.dfly_g.data(), kHidden / 3, 2 * kHidden);
            hy41_gemv_mxfp4<<<128 / 4, 128, 0, st>>>(rk.dfly_g.data(), rk.dfly_lc_d_p.data(), rk.dfly_lc_d_s.data(), rk.dfly_lc_part.data(), 128, kHidden / 3, false);
            hy41_dfly_sum3_scale_lc_conf<<<1, 256, 0, st>>>(
                ranks_[0].dfly_lc_part.data(), ranks_[1].dfly_lc_part.data(), ranks_[2].dfly_lc_part.data(),
                rk.dfly_lc.data(), rk.dfly_lc_slot_sc.data(),
                rk.dfly_Hf.data() + size_t(j) * kHidden,
                (r == 0) ? rk.dfly_conf_w.data() : nullptr,
                (r == 0) ? rk.dfly_conf_b.data() : nullptr,
                (r == 0) ? h_ver_eng_.data()->out_dfly_conf : nullptr, j,
                p2p_flags_, r, d_bar, ++k);
            float *blk_v = rk.dfly_slot_logits.data();
            int32_t *blk_i = reinterpret_cast<int32_t *>(rk.dfly_slot_logits.data() + 2048);
            hy41_gemv_mxfp4_k128_add_argmax<<<lc_blks, 128, 0, st>>>(
                rk.dfly_lc.data(), rk.dfly_lc_o_p.data(), rk.dfly_lc_o_s.data(),
                rk.dfly_base_logits.data() + size_t(j) * kVocabCount[r], kVocabCount[r], kVocabBegin[r], blk_v, blk_i);
            hy41_argmax_pairs<<<1, 256, 0, st>>>(blk_v, blk_i, lc_blks, rk.dfly_arg_val.data(), rk.dfly_arg_idx.data());
            const bool is_last = (r == 0 && j + 1 == K_draft);
            hy41_dfly_argmax3_write<<<1, 1, 0, st>>>(
                ranks_[0].dfly_arg_val.data(), ranks_[0].dfly_arg_idx.data(),
                ranks_[1].dfly_arg_val.data(), ranks_[1].dfly_arg_idx.data(),
                ranks_[2].dfly_arg_val.data(), ranks_[2].dfly_arg_idx.data(),
                rk.dfly_chain.data() + j + 1,
                p2p_flags_, r, d_bar, ++k,
                (r == 0) ? (h_ver_eng_.data()->out_dfly_chain + j + 1) : nullptr,
                is_last ? &h_ver_eng_.data()->dfly_done_seq : nullptr,
                is_last ? &h_ver_eng_.data()->dfly_req_seq : nullptr);
        }
        return k;
    }

    uint32_t decode_bar_steps_ = 0;

    void ensure_ver_eng_io() {
        if (!h_ver_eng_.host()) {
            h_ver_eng_ = PinnedBuf<VerifyEngramIO>(0, 1, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent);
            for (int m = 0; m < 4; ++m) h_ver_eng_.host()->ready[m] = 1u;
            h_ver_eng_.host()->dfly_req_seq = 0u;
            h_ver_eng_.host()->dfly_done_seq = 0u;
            h_ver_eng_.host()->ver_req_seq = 0u;
            h_ver_eng_.host()->ver_done_seq = 0u;
        }
    }

    void ensure_decode_graphs() {
        if (ranks_[0].decode_exec) return;
        ensure_ver_eng_io();
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipStreamSynchronize(ranks_[r].stream));
            hipGraph_t raw = nullptr;
            hip_check(hipStreamBeginCapture(ranks_[r].stream, hipStreamCaptureModeThreadLocal), "BeginCapture");
            uint32_t k = emit_target_graph_rank(r, 1);
            hip_check(hipStreamEndCapture(ranks_[r].stream, &raw), "EndCapture");
            hip_check(hipGraphInstantiate(&ranks_[r].decode_exec, raw, nullptr, nullptr, 0), "GraphInstantiate");
            hip_check(hipGraphDestroy(raw), "GraphDestroy");
            if (r == 0) decode_bar_steps_ = k;
        }
    }

    void ensure_verify_graph(int T_ver) {
        if (ranks_[0].verify_exec[T_ver]) return;
        ensure_ver_eng_io();
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipStreamSynchronize(ranks_[r].stream));
            hipGraph_t rv = nullptr;
            hip_check(hipStreamBeginCapture(ranks_[r].stream, hipStreamCaptureModeThreadLocal), "BeginCaptureVerify");
            uint32_t kv = emit_target_graph_rank(r, T_ver);
            hip_check(hipStreamEndCapture(ranks_[r].stream, &rv), "EndCaptureVerify");
            hip_check(hipGraphInstantiate(&ranks_[r].verify_exec[T_ver], rv, nullptr, nullptr, 0), "GraphInstantiateVerify");
            hip_check(hipGraphDestroy(rv), "GraphDestroyVerify");
            if (r == 0) verify_bar_steps_[T_ver] = kv;
        }
    }

    uint32_t batch_bar_steps_[kDflyBlock + 1] = {};

    void ensure_batch_graph(int T_tot) {
        if (ranks_[0].batch_exec[T_tot]) return;
        ensure_ver_eng_io();
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipStreamSynchronize(ranks_[r].stream));
            hipGraph_t rv = nullptr;
            hip_check(hipStreamBeginCapture(ranks_[r].stream, hipStreamCaptureModeThreadLocal), "BeginCaptureBatch");
            uint32_t kv = emit_target_graph_rank(r, T_tot, true);
            hip_check(hipStreamEndCapture(ranks_[r].stream, &rv), "EndCaptureBatch");
            hip_check(hipGraphInstantiate(&ranks_[r].batch_exec[T_tot], rv, nullptr, nullptr, 0), "GraphInstantiateBatch");
            hip_check(hipGraphDestroy(rv), "GraphDestroyBatch");
            if (r == 0) batch_bar_steps_[T_tot] = kv;
        }
    }

    void ensure_dfly_graph(int K_draft) {
        if (ranks_[0].dfly_exec[K_draft]) return;
        ensure_ver_eng_io();
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipStreamSynchronize(ranks_[r].stream));
            hipGraph_t rd = nullptr;
            hip_check(hipStreamBeginCapture(ranks_[r].stream, hipStreamCaptureModeThreadLocal), "BeginCaptureDfly");
            uint32_t kd = emit_dfly_graph_rank(r, K_draft);
            hip_check(hipStreamEndCapture(ranks_[r].stream, &rd), "EndCaptureDfly");
            hip_check(hipGraphInstantiate(&ranks_[r].dfly_exec[K_draft], rd, nullptr, nullptr, 0), "GraphInstantiateDfly");
            hip_check(hipGraphDestroy(rd), "GraphDestroyDfly");
            if (r == 0) dfly_bar_steps_[K_draft] = kd;
        }
    }

    void ensure_spec_graphs(int K_draft) {
        ensure_verify_graph(K_draft + 1);
        ensure_dfly_graph(K_draft);
    }

    // Record 1-shot batched multi-slot DFly 2.1 graph for M in 1..4 slots, B_tot in 1..kDflyK, k_max in 1..kDflyK!
    uint32_t emit_dfly_batch_graph_rank(int r, int B_tot, int M, int k_max) {
        auto &rk = ranks_[r];
        auto st = rk.stream;
        uint32_t k = 0;
        const auto *ve = h_ver_eng_.data();
        const uint32_t *d_bar = &ve->dfb_bar_base;
        const int32_t *d_slot_off = ve->dfb_slot_off;
        const int32_t *d_slot_k = ve->dfb_slot_k;
        const int32_t *d_slot_vs = ve->dfb_slot_vs;
        const int32_t *d_bids = ve->dfb_bids;
        const int32_t *d_pos = ve->dfb_pos;
        const int32_t *d_anchor_pos = ve->dfb_anchor_pos;
        const int32_t *d_mla_base = ve->dfb_mla_base;
        const int32_t *d_rdelta = ve->dfb_rope_delta;
        const int32_t *d_tok_vs = ve->dfb_tok_vs;

        // 1. Embed all B_tot rows + Batched MTP Fuse012 for M slots on GPU 0 -> broadcast dfly_H[B_tot, 3072]
        if (r == 0) {
            hy41_dfly_embed_rows<<<dim3(B_tot, 12), 256, 0, st>>>(rk.embed_w.data(), d_bids, rk.dfly_H.data(), B_tot);
            hy41_dfly_cat2_norm_batch<<<M, 256, 0, st>>>(
                rk.dfly_H.data(), rk.dfly_enorm.data(), rk.slot_h_prev.data(), rk.dfly_hnorm.data(),
                rk.dfly_hcin.data(), d_slot_off, d_slot_vs, M, kRmsEps);
            launch_bf16(st, rk.dfly_hcin.data(), rk.dfly_eh_w.data(), nullptr, rk.dfly_g.data(), M, kHidden, 2 * kHidden, false);
            hy41_dfly_fuse012_batch<<<dim3(12, M), 256, 0, st>>>(
                rk.dfly_H.data(), rk.dfly_g0.data(), rk.dfly_g1.data(), rk.dfly_g2.data(),
                rk.dfly_g.data(), d_slot_off, d_slot_k, M);
        }
        hy41_p2p_barrier<<<1, 1, 0, st>>>(p2p_flags_, r, d_bar, ++k);
        if (r != 0) {
            hy41_copy_f32_peer<<<((B_tot * kHidden) / 4 + 255) / 256, 256, 0, st>>>(
                ranks_[0].dfly_H.data(), rk.dfly_H.data(), B_tot * kHidden);
        }

        // 2. 5 DFly 2.1 layers (per-token slot KV + per-token slot_dfly_top_g!)
        hy41_rms_norm_bf16<<<B_tot, 256, 0, st>>>(rk.dfly_H.data(), rk.dfly_layers[0].in_ln.data(), rk.cur.data(), kHidden, kRmsEps);
        for (int d = 0; d < kDflyLayers; ++d) {
            auto &DL = rk.dfly_layers[d];
            auto &TL = rk.layers[kDflyTargetKv[d]];
            const int NH = DL.local_NH;
            const int QD = NH * 256;

            launch_bf16_qk(st, rk.cur.data(), DL.q_a_w.data(), rk.qa.data(), 1024, DL.kv_a_w.data(), rk.kva.data(), 576, B_tot, kHidden);
            hy41_rms_norm_bf16<<<B_tot, 256, 0, st>>>(rk.qa.data(), DL.q_a_ln.data(), rk.qr.data(), 1024, kRmsEps);
            launch_mxfp8(st, rk.qr.data(), DL.q_b_w.data(), DL.q_b_s.data(), rk.q.data(), B_tot, QD, 1024, false);
            launch_mxfp8(st, rk.cur.data(), DL.gate_w.data(), DL.gate_s.data(), rk.attn_gate.data(), B_tot, QD, kHidden, false);
            hy41_q_rope_dpos<<<dim3(B_tot, NH), 32, 0, st>>>(rk.q.data(), NH, d_pos, false, d_rdelta, nullptr, 0, true);
            hy41_kv_split_norm_rope_fp8<<<B_tot, 256, 0, st>>>(
                rk.kva.data(), DL.kv_a_ln.data(), TL.kv_cache.data(), TL.kv_scales.data(),
                d_pos, TL.cache_cap, false, kRmsEps, d_rdelta, nullptr, 0, d_mla_base, true, rk.d_blk_tbl.data());
            hy41_mla_absorb_q_wmma<<<dim3(512 / 32, 1, NH), 64, 0, st>>>(rk.q.data(), DL.w_ukT.data(), rk.q_abs.data(), B_tot, NH);
            hy41_mla_attn_fp8_split_wmma<<<dim3(16, (NH + 15) / 16, B_tot), 128, 0, st>>>(
                rk.q_abs.data(), rk.q.data(), TL.kv_cache.data(), TL.kv_scales.data(),
                rk.attn_part_acc.data(), rk.attn_part_m.data(), rk.attn_part_l.data(),
                NH, d_pos, TL.cache_cap, false, kSwaWindow,
                rk.slot_dfly_top_g.data() + size_t(d) * 511, true, d_mla_base, true, rk.d_blk_tbl.data(),
                d_anchor_pos, d_tok_vs, kDflyLayers * 511);
            hy41_mla_attn_combine<<<dim3(NH, B_tot), 128, 0, st>>>(
                rk.attn_part_acc.data(), rk.attn_part_m.data(), rk.attn_part_l.data(),
                DL.sinks.data(), rk.lat_out.data(), NH, 16);
            hy41_mla_v_gate_wmma<<<dim3(256 / 16, 1, NH), 32, 0, st>>>(
                rk.lat_out.data(), DL.w_uv.data(), rk.attn_gate.data(), rk.attn_out.data(), B_tot, NH);
            launch_mxfp8_f16(st, rk.attn_out.data(), DL.o_w.data(), DL.o_s.data(), rk.p2p_buf[0].data(), B_tot, kHidden, QD);

            hy41_p2p_sum3_f16_dfly_rms_resid_norm<<<B_tot, 256, 0, st>>>(
                ranks_[0].p2p_buf[0].data(), ranks_[1].p2p_buf[0].data(), ranks_[2].p2p_buf[0].data(),
                DL.post_proj_ln.data(), DL.post_attn_ln.data(), rk.dfly_H.data(), rk.cur.data(), kRmsEps,
                p2p_flags_, r, d_bar, ++k);

            launch_mxfp8_swiglu(st, rk.cur.data(), DL.mlp_g_w.data(), DL.mlp_g_s.data(), DL.mlp_u_w.data(), DL.mlp_u_s.data(), rk.mlp_g.data(), B_tot, 3072, kHidden);
            launch_mxfp8_f16(st, rk.mlp_g.data(), DL.mlp_d_w.data(), DL.mlp_d_s.data(), rk.p2p_buf[1].data(), B_tot, kHidden, 3072);

            const uint16_t *next_ln = (d + 1 < kDflyLayers) ? rk.dfly_layers[d + 1].in_ln.data() : rk.dfly_final_norm.data();
            float *norm_dst = (d + 1 < kDflyLayers) ? rk.cur.data() : rk.dfly_Hf.data();
            hy41_p2p_sum3_f16_add_rms_norm<<<B_tot, 256, 0, st>>>(
                ranks_[0].p2p_buf[1].data(), ranks_[1].p2p_buf[1].data(), ranks_[2].p2p_buf[1].data(),
                next_ln, rk.dfly_H.data(), norm_dst, kRmsEps,
                p2p_flags_, r, d_bar, ++k);
        }

        // 3. Sharded DFly MXFP8 lm_head for all B_tot rows
        launch_mxfp8(st, rk.dfly_Hf.data(), rk.dfly_lm_w.data(), rk.dfly_lm_s.data(), rk.dfly_base_logits.data(), B_tot, kVocabCount[r], kHidden, false);

        // 4. Batched k_max-step Autoregressive Logit Correction Chain across all M slots simultaneously!
        const int lc_blks = (kVocabCount[r] + 31) / 32;
        for (int j = 0; j < k_max; ++j) {
            hy41_dfly_cat2_norm_embed_batch<<<M, 256, 0, st>>>(
                rk.dfly_Hf.data(), rk.dfly_lc_hnorm.data(),
                ranks_[0].embed_w.data(), d_bids, rk.dfly_chain.data(),
                rk.dfly_lc_enorm.data(), rk.dfly_hcin.data(), d_slot_off, d_slot_k, M, j, kRmsEps);
            if (M == 1) {
                hy41_gemv_mxfp4_swiglu_m<1><<<(kHidden / 3) / 4, 128, 0, st>>>(
                    rk.dfly_hcin.data(), rk.dfly_lc_g_p.data(), rk.dfly_lc_g_s.data(),
                    rk.dfly_lc_u_p.data(), rk.dfly_lc_u_s.data(), rk.dfly_g.data(), kHidden / 3, 2 * kHidden);
                hy41_gemv_mxfp4_m<1><<<128 / 4, 128, 0, st>>>(
                    rk.dfly_g.data(), rk.dfly_lc_d_p.data(), rk.dfly_lc_d_s.data(), rk.dfly_lc_part.data(), 128, kHidden / 3);
            } else if (M == 2) {
                hy41_gemv_mxfp4_swiglu_m<2><<<(kHidden / 3) / 4, 128, 0, st>>>(
                    rk.dfly_hcin.data(), rk.dfly_lc_g_p.data(), rk.dfly_lc_g_s.data(),
                    rk.dfly_lc_u_p.data(), rk.dfly_lc_u_s.data(), rk.dfly_g.data(), kHidden / 3, 2 * kHidden);
                hy41_gemv_mxfp4_m<2><<<128 / 4, 128, 0, st>>>(
                    rk.dfly_g.data(), rk.dfly_lc_d_p.data(), rk.dfly_lc_d_s.data(), rk.dfly_lc_part.data(), 128, kHidden / 3);
            } else if (M == 3) {
                hy41_gemv_mxfp4_swiglu_m<3><<<(kHidden / 3) / 4, 128, 0, st>>>(
                    rk.dfly_hcin.data(), rk.dfly_lc_g_p.data(), rk.dfly_lc_g_s.data(),
                    rk.dfly_lc_u_p.data(), rk.dfly_lc_u_s.data(), rk.dfly_g.data(), kHidden / 3, 2 * kHidden);
                hy41_gemv_mxfp4_m<3><<<128 / 4, 128, 0, st>>>(
                    rk.dfly_g.data(), rk.dfly_lc_d_p.data(), rk.dfly_lc_d_s.data(), rk.dfly_lc_part.data(), 128, kHidden / 3);
            } else {
                hy41_gemv_mxfp4_swiglu_m<4><<<(kHidden / 3) / 4, 128, 0, st>>>(
                    rk.dfly_hcin.data(), rk.dfly_lc_g_p.data(), rk.dfly_lc_g_s.data(),
                    rk.dfly_lc_u_p.data(), rk.dfly_lc_u_s.data(), rk.dfly_g.data(), kHidden / 3, 2 * kHidden);
                hy41_gemv_mxfp4_m<4><<<128 / 4, 128, 0, st>>>(
                    rk.dfly_g.data(), rk.dfly_lc_d_p.data(), rk.dfly_lc_d_s.data(), rk.dfly_lc_part.data(), 128, kHidden / 3);
            }
            hy41_dfly_sum3_scale_lc_conf_batch<<<M, 256, 0, st>>>(
                ranks_[0].dfly_lc_part.data(), ranks_[1].dfly_lc_part.data(), ranks_[2].dfly_lc_part.data(),
                rk.dfly_lc.data(), rk.dfly_lc_slot_sc.data(), rk.dfly_Hf.data(),
                (r == 0) ? rk.dfly_conf_w.data() : nullptr,
                (r == 0) ? rk.dfly_conf_b.data() : nullptr,
                (r == 0) ? h_ver_eng_.data()->out_dfly_conf : nullptr,
                d_slot_off, d_slot_k, M, j,
                p2p_flags_, r, d_bar, ++k);
            if (M == 1) {
                hy41_gemv_mxfp4_k128_add_argmax_m<1><<<lc_blks, 128, 0, st>>>(
                    rk.dfly_lc.data(), rk.dfly_lc_o_p.data(), rk.dfly_lc_o_s.data(),
                    rk.dfly_base_logits.data(), d_slot_off, d_slot_k, j, kVocabCount[r], kVocabBegin[r], rk.dfly_slot_logits.data());
            } else if (M == 2) {
                hy41_gemv_mxfp4_k128_add_argmax_m<2><<<lc_blks, 128, 0, st>>>(
                    rk.dfly_lc.data(), rk.dfly_lc_o_p.data(), rk.dfly_lc_o_s.data(),
                    rk.dfly_base_logits.data(), d_slot_off, d_slot_k, j, kVocabCount[r], kVocabBegin[r], rk.dfly_slot_logits.data());
            } else if (M == 3) {
                hy41_gemv_mxfp4_k128_add_argmax_m<3><<<lc_blks, 128, 0, st>>>(
                    rk.dfly_lc.data(), rk.dfly_lc_o_p.data(), rk.dfly_lc_o_s.data(),
                    rk.dfly_base_logits.data(), d_slot_off, d_slot_k, j, kVocabCount[r], kVocabBegin[r], rk.dfly_slot_logits.data());
            } else {
                hy41_gemv_mxfp4_k128_add_argmax_m<4><<<lc_blks, 128, 0, st>>>(
                    rk.dfly_lc.data(), rk.dfly_lc_o_p.data(), rk.dfly_lc_o_s.data(),
                    rk.dfly_base_logits.data(), d_slot_off, d_slot_k, j, kVocabCount[r], kVocabBegin[r], rk.dfly_slot_logits.data());
            }
            hy41_argmax_pairs_batch<<<M, 256, 0, st>>>(rk.dfly_slot_logits.data(), lc_blks, rk.dfly_arg_val.data(), rk.dfly_arg_idx.data());
            const bool is_last = (r == 0 && j + 1 == k_max);
            hy41_dfly_argmax3_write_batch<<<1, 32, 0, st>>>(
                ranks_[0].dfly_arg_val.data(), ranks_[0].dfly_arg_idx.data(),
                ranks_[1].dfly_arg_val.data(), ranks_[1].dfly_arg_idx.data(),
                ranks_[2].dfly_arg_val.data(), ranks_[2].dfly_arg_idx.data(),
                d_slot_off, d_slot_k, M, j, rk.dfly_chain.data(),
                p2p_flags_, r, d_bar, ++k,
                (r == 0) ? h_ver_eng_.data()->out_dfly_chain : nullptr,
                is_last ? &h_ver_eng_.data()->dfly_done_seq : nullptr,
                is_last ? &h_ver_eng_.data()->dfly_req_seq : nullptr);
        }
        return k;
    }

    void ensure_dfly_batch_graph(int B_tot, int M, int k_max) {
        if (ranks_[0].dfly_batch_exec[B_tot][M][k_max]) return;
        ensure_ver_eng_io();
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipStreamSynchronize(ranks_[r].stream));
            hipGraph_t rd = nullptr;
            hip_check(hipStreamBeginCapture(ranks_[r].stream, hipStreamCaptureModeThreadLocal), "BeginCaptureDflyBatch");
            uint32_t kd = emit_dfly_batch_graph_rank(r, B_tot, M, k_max);
            hip_check(hipStreamEndCapture(ranks_[r].stream, &rd), "EndCaptureDflyBatch");
            hip_check(hipGraphInstantiate(&ranks_[r].dfly_batch_exec[B_tot][M][k_max], rd, nullptr, nullptr, 0), "GraphInstantiateDflyBatch");
            hip_check(hipGraphDestroy(rd), "GraphDestroyDflyBatch");
            if (r == 0) dfly_batch_bar_steps_[B_tot][M][k_max] = kd;
        }
    }

public:
    Hy41Engine(const std::string &model_dir, int max_ctx = 131072, int vram_slots = 1,
               const AbliterationConfig &ablit_cfg = {})
        : max_ctx_(max_ctx),
          vram_slots_(std::max(1, std::min(4, vram_slots))),
          slice_cap_(max_ctx),
          total_blocks_(max_ctx >> kKvBlockShift),
          blk_used_(total_blocks_, 0),
          vram_meta_(vram_slots_) {
        ablit_ = AbliterationPlan::load(ablit_cfg);
        if (ablit_.enabled) {
            std::fprintf(stderr, "abliteration active: L%d..%d strength=%.2f (%d layers, %d tensors)\n",
                         ablit_.layer_min, ablit_.layer_max, ablit_.strength,
                         ablit_.active_layers, ablit_.active_layers * 3);
        }
        detail::require(total_blocks_ <= kMaxKvBlocks, "max_ctx exceeds paged KV block table capacity (262144)");
        int ndev = 0;
        hip_check(hipGetDeviceCount(&ndev), "hipGetDeviceCount");
        detail::require(ndev >= 3, "Hy41Engine requires 3 GPUs");

        for (int a = 0; a < 3; ++a) {
            hip_check(hipSetDevice(a));
            for (int b = 0; b < 3; ++b) {
                if (a == b) continue;
                int can = 0;
                hip_check(hipDeviceCanAccessPeer(&can, a, b));
                detail::require(can != 0, "Hy41Engine requires P2P between all 3 GPUs");
                hipError_t e = hipDeviceEnablePeerAccess(b, 0);
                if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) hip_check(e, "PeerAccess");
            }
            ranks_[a].dev = a;
            init_constant_luts(a);
            hip_check(hipStreamCreate(&ranks_[a].stream));
            for (int e = 0; e < Rank::kArEvents; ++e)
                hip_check(hipEventCreateWithFlags(&ranks_[a].ar_done[e], hipEventDisableTiming));
        }

        // Uncached P2P barrier flags on GPU 0
        hip_check(hipSetDevice(0));
        void *fp = nullptr;
        hip_check(hipExtMallocWithFlags(&fp, 64, hipDeviceMallocUncached), "p2p_flags alloc");
        hip_check(hipMemset(fp, 0, 64), "p2p_flags zero");
        p2p_flags_ = static_cast<volatile uint32_t *>(fp);

        SafetensorsModel sf(model_dir);
        has_dfly_ = sf.has("model.dfly_layers.0.self_attn.q_a_proj.weight");
        vision_ = std::make_unique<Hy41VisionEncoder>(model_dir);
        engram_host_.load(sf, model_dir);

        std::array<std::thread, 3> loaders;
        std::array<std::exception_ptr, 3> errs{};
        for (int r = 0; r < 3; ++r) {
            loaders[r] = std::thread([&, r]() {
                try { load_rank(sf, r); } catch (...) { errs[r] = std::current_exception(); }
            });
        }
        for (int r = 0; r < 3; ++r) loaders[r].join();
        for (int r = 0; r < 3; ++r) if (errs[r]) std::rethrow_exception(errs[r]);
        sync_all();
    }

    ~Hy41Engine() {
        for (int r = 0; r < 3; ++r) {
            (void)hipSetDevice(r);
            if (ranks_[r].stream) (void)hipStreamSynchronize(ranks_[r].stream);
        }
        for (int r = 0; r < 3; ++r) {
            (void)hipSetDevice(r);
            if (ranks_[r].decode_exec) (void)hipGraphExecDestroy(ranks_[r].decode_exec);
            for (int t = 0; t <= kDflyBlock; ++t) {
                if (ranks_[r].verify_exec[t]) (void)hipGraphExecDestroy(ranks_[r].verify_exec[t]);
                if (ranks_[r].batch_exec[t]) (void)hipGraphExecDestroy(ranks_[r].batch_exec[t]);
            }
            for (int k = 0; k <= kDflyK; ++k) {
                if (ranks_[r].dfly_exec[k]) (void)hipGraphExecDestroy(ranks_[r].dfly_exec[k]);
                for (int m = 0; m <= 4; ++m)
                    for (int km = 0; km <= kDflyK; ++km)
                        if (ranks_[r].dfly_batch_exec[k][m][km])
                            (void)hipGraphExecDestroy(ranks_[r].dfly_batch_exec[k][m][km]);
            }
            for (int e = 0; e < Rank::kArEvents; ++e)
                if (ranks_[r].ar_done[e]) (void)hipEventDestroy(ranks_[r].ar_done[e]);
            if (ranks_[r].stream) {
                (void)hipStreamDestroy(ranks_[r].stream);
                ranks_[r].stream = nullptr;
            }
        }
        if (p2p_flags_) {
            (void)hipSetDevice(0);
            (void)hipFree(const_cast<uint32_t *>(p2p_flags_));
        }
        (void)hipSetDevice(0);
        for (int i = 0; i < 2; ++i) {
            if (kv_stage_ev_[i]) (void)hipEventDestroy(kv_stage_ev_[i]);
            if (kv_stage_[i]) (void)hipHostFree(kv_stage_[i]);
        }
    }

    void set_sampling(const SamplingParams &sp) {
        sampling_ = sp;
        gen_counts_.clear();
        rng_.seed((sp.has_seed || sp.seed) ? sp.seed : std::random_device{}());
    }
    void reset_gen_counts() { gen_counts_.clear(); }

    void reset() {
        pos_ = 0;
        swa_valid_from_ = 0;
        idx_ring_valid_from_ = 0;
        rope_delta_ = 0;
        img_spans_.clear();
        history_.clear();
        live_swa_ckpts_.clear();
        release_slot_blocks(active_vram_slot_, 0);
        reset_slot_dfly_top_g(active_vram_slot_);
        sync_rope_delta();
    }

    const std::vector<std::pair<int32_t, float>> &last_logprobs() const { return last_logprobs_; }

    bool has_vision() const { return vision_ && vision_->available(); }
    std::vector<float> encode_image(const uint8_t *rgb, int gh, int gw) {
        detail::require(vision_ != nullptr, "vision encoder not initialized");
        return vision_->encode(rgb, gh, gw);
    }

    void set_kv_pool_limit_gb(size_t gb) { kv_pool_limit_bytes_ = gb << 30; }

    // Complete GPU+CPU snapshot of an active concurrent slot (for multi-slot round-robin scheduling).
    struct SlotKvState {
        std::vector<int32_t> history;
        int pos = 0;
        int saved_pos = 0; // high-water mark already saved in host kv_cache/idx_pool_k for delta-only saves!
        int swa_valid_from = 0;
        int idx_ring_valid_from = 0;
        int rope_delta = 0;
        std::vector<ImageSpan> img_spans;
        std::array<std::vector<uint8_t>, kLayers> kv_cache;
        std::array<std::vector<float>, kLayers> kv_scales;
        std::array<std::vector<uint16_t>, kLayers> idx_pool_k;
        std::array<std::vector<float>, kLayers> idx_iv_ring;
        std::array<std::vector<float>, kLayers> idx_ig_ring;
        std::vector<SwaCheckpoint> swa_ckpts;
        std::vector<float> h_prev;        // [kHidden]
        std::vector<int32_t> dfly_top_g;  // [kDflyLayers * 511]
        SamplingParams sampling;
        std::unordered_map<int32_t, int> gen_counts;
        std::mt19937_64 rng{42};
        bool valid = false;
    };

    StepHostIO *ensure_step_io() {
        if (!h_step_.host()) {
            h_step_ = PinnedBuf<StepHostIO>(0, 1);
            auto *io = h_step_.host();
            for (int s = 0; s < 4; ++s) {
                io->slot_mla_base[s] = s * kMaxKvBlocks;
                io->slot_swa_base[s] = s * kSwaCacheCap;
                io->slot_idx[s] = s;
                io->slot_rope_delta[s] = 0;
            }
        }
        return h_step_.host();
    }

    int free_blocks() const {
        int used = 0;
        for (int s = 0; s < vram_slots_; ++s) used += int(slot_blks_[s].size());
        return total_blocks_ - used;
    }

    int slot_blocks(int s) const {
        return (s >= 0 && s < vram_slots_) ? int(slot_blks_[s].size()) : 0;
    }

    // Check if slot `s` can hold `need_toks` using its own blocks + free blocks + reclaimable idle slots' blocks.
    bool can_fit_vram_slot(int s, int need_toks, uint8_t active_mask = 0) const {
        if (need_toks > max_ctx_) return false;
        const int need_blks = (need_toks + kKvBlockToks - 1) >> kKvBlockShift;
        if (need_blks <= int(slot_blks_[s].size())) return true;
        int avail = free_blocks();
        for (int os = 0; os < vram_slots_; ++os) {
            if (os != s && !(active_mask & (1u << os))) avail += int(slot_blks_[os].size());
        }
        return (need_blks - int(slot_blks_[s].size())) <= avail;
    }

    // Ensure slot `s` has enough physical 1024-tok MLA blocks for `need_toks`.
    // Reclaims idle (not in active_mask) VRAM slots into the host-RAM LRU pool before failing.
    bool ensure_slot_blocks(int s, int need_toks, uint8_t active_mask = 0) {
        if (need_toks <= 0) return true;
        if (need_toks > max_ctx_) return false;
        const int need_blks = (need_toks + kKvBlockToks - 1) >> kKvBlockShift;
        auto &sb = slot_blks_[s];
        if (need_blks <= int(sb.size())) return true;
        const int extra = need_blks - int(sb.size());
        if (free_blocks() < extra) {
            const int saved_active = active_vram_slot_;
            for (int os = 0; os < vram_slots_ && free_blocks() < extra; ++os) {
                if (os == s || (active_mask & (1u << os)) || slot_blks_[os].empty()) continue;
                select_vram_slot(os);
                if (pos_ >= 128) save_kv_snapshot(img_spans_);
                reset();
            }
            if (active_vram_slot_ != saved_active) select_vram_slot(saved_active);
            if (free_blocks() < extra) return false;
        }
        const int old_sz = int(sb.size());
        for (int b = 0; b < total_blocks_ && int(sb.size()) < need_blks; ++b) {
            if (!blk_used_[b]) {
                blk_used_[b] = 1;
                sb.push_back(b);
            }
        }
        detail::require(int(sb.size()) == need_blks, "paged KV block allocator underflow");
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipMemcpyAsync(
                ranks_[r].d_blk_tbl.data() + size_t(s) * kMaxKvBlocks + old_sz,
                sb.data() + old_sz, size_t(need_blks - old_sz) * sizeof(int32_t),
                hipMemcpyHostToDevice, ranks_[r].stream));
        }
        return true;
    }

    void release_slot_blocks(int s, int keep_toks = 0) {
        if (s < 0 || s >= vram_slots_) return;
        const int keep_blks = (keep_toks > 0) ? ((keep_toks + kKvBlockToks - 1) >> kKvBlockShift) : 0;
        auto &sb = slot_blks_[s];
        while (int(sb.size()) > keep_blks) {
            const int b = sb.back();
            sb.pop_back();
            if (b >= 0 && b < total_blocks_) blk_used_[b] = 0;
        }
    }

    void copy_mla_d2h(int slot, const LayerGpu &L, uint8_t *dst_kv, float *dst_sc, uint16_t *dst_pk,
                      int tok_start, int tok_cnt, int pool_start, int pool_cnt, hipStream_t st) const {
        const auto &sb = slot_blks_[slot];
        int rem = tok_cnt, cur = tok_start;
        while (rem > 0) {
            const int lb = cur >> kKvBlockShift;
            const int lo = cur & (kKvBlockToks - 1);
            const int c = std::min(rem, kKvBlockToks - lo);
            const size_t phys = (size_t(sb[lb]) << kKvBlockShift) + lo;
            hip_check(hipMemcpyAsync(dst_kv + size_t(cur) * 576, L.kv_cache.data() + phys * 576, size_t(c) * 576, hipMemcpyDeviceToHost, st));
            hip_check(hipMemcpyAsync(dst_sc + size_t(cur) * 2, L.kv_scales.data() + phys * 2, size_t(c) * 8, hipMemcpyDeviceToHost, st));
            cur += c; rem -= c;
        }
        int prem = pool_cnt, pcur = pool_start;
        while (prem > 0) {
            const int lb = pcur >> kKvPoolBlockShift;
            const int lo = pcur & (kKvPoolBlockPools - 1);
            const int c = std::min(prem, kKvPoolBlockPools - lo);
            const size_t phys = (size_t(sb[lb]) << kKvPoolBlockShift) + lo;
            hip_check(hipMemcpyAsync(dst_pk + size_t(pcur) * 128, L.idx_pool_k.data() + phys * 128, size_t(c) * 256, hipMemcpyDeviceToHost, st));
            pcur += c; prem -= c;
        }
    }

    void copy_mla_h2d_p2p(int slot, int il, const uint8_t *src_kv, const float *src_sc, const uint16_t *src_pk,
                          int tok_start, int tok_cnt, int pool_start, int pool_cnt,
                          const float *src_iv, const float *src_ig, size_t rb) {
        const auto &sb = slot_blks_[slot];
        auto &r0 = ranks_[0]; auto &r1 = ranks_[1]; auto &r2 = ranks_[2];
        auto &L0 = r0.layers[il]; auto &L1 = r1.layers[il]; auto &L2 = r2.layers[il];
        hip_check(hipSetDevice(0));
        for (int cur = tok_start, rem = tok_cnt; rem > 0; ) {
            const int lb = cur >> kKvBlockShift, lo = cur & (kKvBlockToks - 1);
            const int c = std::min(rem, kKvBlockToks - lo);
            const size_t phys = (size_t(sb[lb]) << kKvBlockShift) + lo;
            staged_h2d(L0.kv_cache.data() + phys * 576, src_kv + size_t(cur) * 576, size_t(c) * 576, r0.stream);
            staged_h2d(L0.kv_scales.data() + phys * 2, src_sc + size_t(cur) * 2, size_t(c) * 8, r0.stream);
            cur += c; rem -= c;
        }
        for (int cur = pool_start, rem = pool_cnt; rem > 0; ) {
            const int lb = cur >> kKvPoolBlockShift, lo = cur & (kKvPoolBlockPools - 1);
            const int c = std::min(rem, kKvPoolBlockPools - lo);
            const size_t phys = (size_t(sb[lb]) << kKvPoolBlockShift) + lo;
            staged_h2d(L0.idx_pool_k.data() + phys * 128, src_pk + size_t(cur) * 128, size_t(c) * 256, r0.stream);
            cur += c; rem -= c;
        }
        staged_h2d(L0.idx_iv_ring.data() + rb, src_iv, 16 * 128 * 4, r0.stream);
        staged_h2d(L0.idx_ig_ring.data() + rb, src_ig, 16 * 128 * 4, r0.stream);
        hip_check(hipEventRecord(r0.ar_done[il], r0.stream));

        auto p2p_copy = [&](int dst_dev, int src_dev, Rank &drk, LayerGpu &dL, const LayerGpu &sL, hipEvent_t wait_ev, bool rec) {
            hip_check(hipSetDevice(dst_dev));
            hip_check(hipStreamWaitEvent(drk.stream, wait_ev, 0));
            for (int cur = tok_start, rem = tok_cnt; rem > 0; ) {
                const int lb = cur >> kKvBlockShift, lo = cur & (kKvBlockToks - 1);
                const int c = std::min(rem, kKvBlockToks - lo);
                const size_t phys = (size_t(sb[lb]) << kKvBlockShift) + lo;
                hip_check(hipMemcpyPeerAsync(dL.kv_cache.data() + phys * 576, dst_dev, sL.kv_cache.data() + phys * 576, src_dev, size_t(c) * 576, drk.stream));
                hip_check(hipMemcpyPeerAsync(dL.kv_scales.data() + phys * 2, dst_dev, sL.kv_scales.data() + phys * 2, src_dev, size_t(c) * 8, drk.stream));
                cur += c; rem -= c;
            }
            for (int cur = pool_start, rem = pool_cnt; rem > 0; ) {
                const int lb = cur >> kKvPoolBlockShift, lo = cur & (kKvPoolBlockPools - 1);
                const int c = std::min(rem, kKvPoolBlockPools - lo);
                const size_t phys = (size_t(sb[lb]) << kKvPoolBlockShift) + lo;
                hip_check(hipMemcpyPeerAsync(dL.idx_pool_k.data() + phys * 128, dst_dev, sL.idx_pool_k.data() + phys * 128, src_dev, size_t(c) * 256, drk.stream));
                cur += c; rem -= c;
            }
            hip_check(hipMemcpyPeerAsync(dL.idx_iv_ring.data() + rb, dst_dev, sL.idx_iv_ring.data() + rb, src_dev, 16 * 128 * 4, drk.stream));
            hip_check(hipMemcpyPeerAsync(dL.idx_ig_ring.data() + rb, dst_dev, sL.idx_ig_ring.data() + rb, src_dev, 16 * 128 * 4, drk.stream));
            if (rec) hip_check(hipEventRecord(drk.ar_done[il], drk.stream));
        };
        p2p_copy(1, 0, r1, L1, L0, r0.ar_done[il], true);
        p2p_copy(2, 1, r2, L2, L1, r1.ar_done[il], false);
    }

    void copy_mla_d2d(int dst_slot, int src_slot, int il, int n_toks, int n_pools, size_t dst_rb, size_t src_rb) {
        const auto &db = slot_blks_[dst_slot];
        const auto &sb = slot_blks_[src_slot];
        for (int r = 0; r < 3; ++r) {
            auto &rk = ranks_[r];
            auto &L = rk.layers[il];
            hip_check(hipSetDevice(r));
            for (int cur = 0, rem = n_toks; rem > 0; ) {
                const int lb = cur >> kKvBlockShift;
                const int c = std::min(rem, kKvBlockToks);
                const size_t dp = size_t(db[lb]) << kKvBlockShift;
                const size_t sp = size_t(sb[lb]) << kKvBlockShift;
                hip_check(hipMemcpyAsync(L.kv_cache.data() + dp * 576, L.kv_cache.data() + sp * 576, size_t(c) * 576, hipMemcpyDeviceToDevice, rk.stream));
                hip_check(hipMemcpyAsync(L.kv_scales.data() + dp * 2, L.kv_scales.data() + sp * 2, size_t(c) * 8, hipMemcpyDeviceToDevice, rk.stream));
                cur += c; rem -= c;
            }
            for (int cur = 0, rem = n_pools; rem > 0; ) {
                const int lb = cur >> kKvPoolBlockShift;
                const int c = std::min(rem, kKvPoolBlockPools);
                const size_t dp = size_t(db[lb]) << kKvPoolBlockShift;
                const size_t sp = size_t(sb[lb]) << kKvPoolBlockShift;
                hip_check(hipMemcpyAsync(L.idx_pool_k.data() + dp * 128, L.idx_pool_k.data() + sp * 128, size_t(c) * 256, hipMemcpyDeviceToDevice, rk.stream));
                cur += c; rem -= c;
            }
            hip_check(hipMemcpyAsync(L.idx_iv_ring.data() + dst_rb, L.idx_iv_ring.data() + src_rb, 16 * 128 * 4, hipMemcpyDeviceToDevice, rk.stream));
            hip_check(hipMemcpyAsync(L.idx_ig_ring.data() + dst_rb, L.idx_ig_ring.data() + src_rb, 16 * 128 * 4, hipMemcpyDeviceToDevice, rk.stream));
        }
    }

    int vram_slots() const { return vram_slots_; }
    int slice_cap() const { return slice_cap_; }
    int active_vram_slot() const { return active_vram_slot_; }
    int slot_pos(int s) const {
        if (s < 0 || s >= vram_slots_) return pos_;
        return (s == active_vram_slot_) ? pos_ : vram_meta_[s].pos;
    }

    // Pure-host metadata swap (0 GPU calls); caller must restore original active_vram_slot_ before any non-batched GPU work.
    void swap_host_slot_meta(int s) {
        if (s < 0 || s >= vram_slots_ || s == active_vram_slot_) return;
        const int old = active_vram_slot_;
        auto &mo = vram_meta_[old];
        mo.pos = pos_;
        mo.swa_valid_from = swa_valid_from_;
        mo.idx_ring_valid_from = idx_ring_valid_from_;
        mo.rope_delta = rope_delta_;
        mo.img_spans = std::move(img_spans_);
        mo.history = std::move(history_);
        mo.swa_ckpts = std::move(live_swa_ckpts_);
        mo.sampling = sampling_;
        mo.rng = rng_;
        mo.gen_counts = std::move(gen_counts_);

        auto &mn = vram_meta_[s];
        pos_ = mn.pos;
        swa_valid_from_ = mn.swa_valid_from;
        idx_ring_valid_from_ = mn.idx_ring_valid_from;
        rope_delta_ = mn.rope_delta;
        img_spans_ = std::move(mn.img_spans);
        history_ = std::move(mn.history);
        live_swa_ckpts_ = std::move(mn.swa_ckpts);
        sampling_ = mn.sampling;
        rng_ = mn.rng;
        gen_counts_ = std::move(mn.gen_counts);
        active_vram_slot_ = s;
    }

    // 0.01 ms VRAM slot switch: saves/restores tiny host scalars + 22 KB D2D DFly state + 16 B slot bases!
    void select_vram_slot(int s) {
        if (s < 0 || s >= vram_slots_ || s == active_vram_slot_) return;
        const int old = active_vram_slot_;
        swap_host_slot_meta(s);

        auto *io = ensure_step_io();
        io->slot_rope_delta[s] = rope_delta_;
        for (int r = 0; r < 3; ++r) {
            auto &rk = ranks_[r];
            hip_check(hipSetDevice(r));
            if (has_dfly_) {
                if (r == 0) {
                    hip_check(hipMemcpyAsync(rk.slot_h_prev.data() + size_t(old) * kHidden, rk.h_prev.data(), kHidden * sizeof(float), hipMemcpyDeviceToDevice, rk.stream));
                    hip_check(hipMemcpyAsync(rk.h_prev.data(), rk.slot_h_prev.data() + size_t(s) * kHidden, kHidden * sizeof(float), hipMemcpyDeviceToDevice, rk.stream));
                }
                const size_t tg_n = size_t(kDflyLayers) * 511;
                hip_check(hipMemcpyAsync(rk.slot_dfly_top_g.data() + size_t(old) * tg_n, rk.dfly_top_g.data(), tg_n * 4, hipMemcpyDeviceToDevice, rk.stream));
                hip_check(hipMemcpyAsync(rk.dfly_top_g.data(), rk.slot_dfly_top_g.data() + size_t(s) * tg_n, tg_n * 4, hipMemcpyDeviceToDevice, rk.stream));
            }
            hip_check(hipMemcpyAsync(rk.d_mla_base.data(), &io->slot_mla_base[s], 4, hipMemcpyHostToDevice, rk.stream));
            hip_check(hipMemcpyAsync(rk.d_swa_base.data(), &io->slot_swa_base[s], 4, hipMemcpyHostToDevice, rk.stream));
            hip_check(hipMemcpyAsync(rk.d_slot_idx.data(), &io->slot_idx[s], 4, hipMemcpyHostToDevice, rk.stream));
            hip_check(hipMemcpyAsync(rk.d_rope_delta.data(), &io->slot_rope_delta[s], 4, hipMemcpyHostToDevice, rk.stream));
        }
    }

    void invalidate_vram_slot(int s) {
        if (s < 0 || s >= vram_slots_) return;
        if (s == active_vram_slot_) {
            reset();
        } else {
            auto &m = vram_meta_[s];
            m.pos = 0; m.swa_valid_from = 0; m.idx_ring_valid_from = 0; m.rope_delta = 0;
            m.img_spans.clear();
            m.history.clear(); m.swa_ckpts.clear(); m.gen_counts.clear();
            release_slot_blocks(s, 0);
            reset_slot_dfly_top_g(s);
        }
    }

    void save_slot_state(SlotKvState &st) {
        const size_t sb = swa_off(active_vram_slot_);
        const size_t rb = ring_off(active_vram_slot_);
        const int prev_saved = st.valid ? st.saved_pos : 0;
        const bool is_delta = st.valid && prev_saved > 0 && prev_saved <= pos_ &&
                              images_match_prefix(st.img_spans, img_spans_, prev_saved) &&
                              st.history.size() >= size_t(prev_saved) &&
                              std::equal(st.history.begin(), st.history.begin() + prev_saved, history_.begin());
        st.history = history_;
        st.pos = pos_;
        st.swa_valid_from = (pos_ > kSwaCacheCap) ? std::max(swa_valid_from_, pos_ - kSwaWindow) : swa_valid_from_;
        st.idx_ring_valid_from = idx_ring_valid_from_;
        st.rope_delta = rope_delta_;
        st.img_spans = img_spans_;
        st.swa_ckpts = live_swa_ckpts_;
        st.sampling = sampling_;
        st.gen_counts = gen_counts_;
        st.rng = rng_;
        auto &r0 = ranks_[0];
        hip_check(hipSetDevice(0));
        const int prev_pools = is_delta ? (prev_saved >> 2) : 0;
        const int n_pools = pos_ >> 2;
        for (int il = 0; il < kLayers; ++il) {
            auto &L = r0.layers[il];
            if (L.is_swa) {
                const int rows = std::min(pos_, L.cache_cap);
                st.kv_cache[il].resize(size_t(rows) * 576);
                st.kv_scales[il].resize(size_t(rows) * 2);
                if (rows > 0) {
                    if (pos_ <= L.cache_cap) {
                        const int r0_off = is_delta ? prev_saved : 0;
                        const int cnt = rows - r0_off;
                        if (cnt > 0) {
                            hip_check(hipMemcpyAsync(st.kv_cache[il].data() + size_t(r0_off) * 576,
                                                     L.kv_cache.data() + (sb + size_t(r0_off)) * 576, size_t(cnt) * 576, hipMemcpyDeviceToHost, r0.stream));
                            hip_check(hipMemcpyAsync(st.kv_scales[il].data() + size_t(r0_off) * 2,
                                                     L.kv_scales.data() + (sb + size_t(r0_off)) * 2, size_t(cnt) * 2 * 4, hipMemcpyDeviceToHost, r0.stream));
                        }
                    } else {
                        // Ring wrapped: on delta save copy only newly written rows (< 512); else copy active 512-row window!
                        const int n_copy = (is_delta && (pos_ - prev_saved) < kSwaWindow) ? (pos_ - prev_saved) : kSwaWindow;
                        if (n_copy > 0) {
                            const int win_start = (pos_ - n_copy) % L.cache_cap;
                            const int first = std::min(n_copy, L.cache_cap - win_start);
                            const int second = n_copy - first;
                            hip_check(hipMemcpyAsync(st.kv_cache[il].data() + size_t(win_start) * 576,
                                                     L.kv_cache.data() + (sb + size_t(win_start)) * 576, size_t(first) * 576, hipMemcpyDeviceToHost, r0.stream));
                            hip_check(hipMemcpyAsync(st.kv_scales[il].data() + size_t(win_start) * 2,
                                                     L.kv_scales.data() + (sb + size_t(win_start)) * 2, size_t(first) * 2 * 4, hipMemcpyDeviceToHost, r0.stream));
                            if (second > 0) {
                                hip_check(hipMemcpyAsync(st.kv_cache[il].data(), L.kv_cache.data() + sb * 576, size_t(second) * 576, hipMemcpyDeviceToHost, r0.stream));
                                hip_check(hipMemcpyAsync(st.kv_scales[il].data(), L.kv_scales.data() + sb * 2, size_t(second) * 2 * 4, hipMemcpyDeviceToHost, r0.stream));
                            }
                        }
                    }
                }
            } else {
                const int r0_off = is_delta ? prev_saved : 0;
                const int cnt = pos_ - r0_off;
                st.kv_cache[il].resize(size_t(pos_) * 576);
                st.kv_scales[il].resize(size_t(pos_) * 2);
                st.idx_pool_k[il].resize(size_t(n_pools) * 128);
                st.idx_iv_ring[il].resize(16 * 128);
                st.idx_ig_ring[il].resize(16 * 128);
                copy_mla_d2h(active_vram_slot_, L, st.kv_cache[il].data(), st.kv_scales[il].data(),
                             st.idx_pool_k[il].data(), r0_off, cnt, prev_pools, n_pools - prev_pools, r0.stream);
                hip_check(hipMemcpyAsync(st.idx_iv_ring[il].data(), L.idx_iv_ring.data() + rb, 16 * 128 * 4, hipMemcpyDeviceToHost, r0.stream));
                hip_check(hipMemcpyAsync(st.idx_ig_ring[il].data(), L.idx_ig_ring.data() + rb, 16 * 128 * 4, hipMemcpyDeviceToHost, r0.stream));
            }
        }
        if (has_dfly_) {
            st.h_prev.resize(kHidden);
            st.dfly_top_g.resize(size_t(kDflyLayers) * 511);
            hip_check(hipMemcpyAsync(st.h_prev.data(), r0.h_prev.data(), kHidden * sizeof(float), hipMemcpyDeviceToHost, r0.stream));
            hip_check(hipMemcpyAsync(st.dfly_top_g.data(), r0.dfly_top_g.data(), st.dfly_top_g.size() * 4, hipMemcpyDeviceToHost, r0.stream));
        }
        hip_check(hipStreamSynchronize(r0.stream));
        st.saved_pos = pos_;
        st.valid = true;
    }

    void restore_slot_state(const SlotKvState &st) {
        // Compute shared prefix already resident in VRAM across all 3 GPUs (skips identical MLA KV & pools!).
        int common = 0;
        const int lim = std::min(pos_, st.pos);
        while (common < lim && history_[common] == st.history[common]) ++common;
        common = clamp_prefix_for_images(common, img_spans_, st.img_spans);
        const int prev_pos = pos_;
        const int prev_swa_valid_from = swa_valid_from_;
        history_ = st.history;
        pos_ = st.pos;
        swa_valid_from_ = st.swa_valid_from;
        idx_ring_valid_from_ = st.idx_ring_valid_from;
        rope_delta_ = st.rope_delta;
        img_spans_ = st.img_spans;
        live_swa_ckpts_ = st.swa_ckpts;
        sampling_ = st.sampling;
        gen_counts_ = st.gen_counts;
        rng_ = st.rng;

        if (common == 0) release_slot_blocks(active_vram_slot_, 0);
        else if (pos_ < prev_pos) release_slot_blocks(active_vram_slot_, pos_);
        detail::require(ensure_slot_blocks(active_vram_slot_, pos_), "paged KV OOM in restore_slot_state");

        const size_t sb = swa_off(active_vram_slot_);
        const size_t rb = ring_off(active_vram_slot_);
        const int mla_off_i = common;
        const int mla_cnt = pos_ - mla_off_i;
        const int pool_off_i = common >> 2;
        const int n_pools = pos_ >> 2;
        const int pool_cnt = n_pools - pool_off_i;

        auto &r0 = ranks_[0];
        auto &r1 = ranks_[1];
        auto &r2 = ranks_[2];
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipMemcpyAsync(ranks_[r].d_rope_delta.data(), &rope_delta_, 4, hipMemcpyHostToDevice, ranks_[r].stream));
        }

        // Per-layer pipelined pinned H2D (Host -> GPU 0) + daisy-chain P2P SDMA (GPU 0 -> GPU 1 -> GPU 2)!
        // All 3 PCIe links run concurrently at 1x bytes each; SWA copies only active 512-row window when wrapped.
        for (int il = 0; il < kLayers; ++il) {
            auto &L0 = r0.layers[il];
            auto &L1 = r1.layers[il];
            auto &L2 = r2.layers[il];
            if (L0.is_swa) {
                if (pos_ <= 0 || st.kv_cache[il].empty()) continue;
                int off1 = 0, cnt1 = 0, cnt2 = 0;
                if (pos_ <= L0.cache_cap) {
                    off1 = (prev_swa_valid_from == 0 && prev_pos <= L0.cache_cap && common > 0) ? common : 0;
                    cnt1 = pos_ - off1;
                } else {
                    off1 = (pos_ - kSwaWindow) % L0.cache_cap;
                    cnt1 = std::min(kSwaWindow, L0.cache_cap - off1);
                    cnt2 = kSwaWindow - cnt1;
                }
                if (cnt1 == 0 && cnt2 == 0) continue;

                hip_check(hipSetDevice(0));
                if (cnt1 > 0) {
                    staged_h2d(L0.kv_cache.data() + (sb + size_t(off1)) * 576, st.kv_cache[il].data() + size_t(off1) * 576, size_t(cnt1) * 576, r0.stream);
                    staged_h2d(L0.kv_scales.data() + (sb + size_t(off1)) * 2, st.kv_scales[il].data() + size_t(off1) * 2, size_t(cnt1) * 8, r0.stream);
                }
                if (cnt2 > 0) {
                    staged_h2d(L0.kv_cache.data() + sb * 576, st.kv_cache[il].data(), size_t(cnt2) * 576, r0.stream);
                    staged_h2d(L0.kv_scales.data() + sb * 2, st.kv_scales[il].data(), size_t(cnt2) * 8, r0.stream);
                }
                hip_check(hipEventRecord(r0.ar_done[il], r0.stream));

                hip_check(hipSetDevice(1));
                hip_check(hipStreamWaitEvent(r1.stream, r0.ar_done[il], 0));
                if (cnt1 > 0) {
                    hip_check(hipMemcpyPeerAsync(L1.kv_cache.data() + (sb + size_t(off1)) * 576, 1, L0.kv_cache.data() + (sb + size_t(off1)) * 576, 0, size_t(cnt1) * 576, r1.stream));
                    hip_check(hipMemcpyPeerAsync(L1.kv_scales.data() + (sb + size_t(off1)) * 2, 1, L0.kv_scales.data() + (sb + size_t(off1)) * 2, 0, size_t(cnt1) * 8, r1.stream));
                }
                if (cnt2 > 0) {
                    hip_check(hipMemcpyPeerAsync(L1.kv_cache.data() + sb * 576, 1, L0.kv_cache.data() + sb * 576, 0, size_t(cnt2) * 576, r1.stream));
                    hip_check(hipMemcpyPeerAsync(L1.kv_scales.data() + sb * 2, 1, L0.kv_scales.data() + sb * 2, 0, size_t(cnt2) * 8, r1.stream));
                }
                hip_check(hipEventRecord(r1.ar_done[il], r1.stream));

                hip_check(hipSetDevice(2));
                hip_check(hipStreamWaitEvent(r2.stream, r1.ar_done[il], 0));
                if (cnt1 > 0) {
                    hip_check(hipMemcpyPeerAsync(L2.kv_cache.data() + (sb + size_t(off1)) * 576, 2, L1.kv_cache.data() + (sb + size_t(off1)) * 576, 1, size_t(cnt1) * 576, r2.stream));
                    hip_check(hipMemcpyPeerAsync(L2.kv_scales.data() + (sb + size_t(off1)) * 2, 2, L1.kv_scales.data() + (sb + size_t(off1)) * 2, 1, size_t(cnt1) * 8, r2.stream));
                }
                if (cnt2 > 0) {
                    hip_check(hipMemcpyPeerAsync(L2.kv_cache.data() + sb * 576, 2, L1.kv_cache.data() + sb * 576, 1, size_t(cnt2) * 576, r2.stream));
                    hip_check(hipMemcpyPeerAsync(L2.kv_scales.data() + sb * 2, 2, L1.kv_scales.data() + sb * 2, 1, size_t(cnt2) * 8, r2.stream));
                }
            } else {
                copy_mla_h2d_p2p(active_vram_slot_, il,
                                 st.kv_cache[il].data(), st.kv_scales[il].data(), st.idx_pool_k[il].data(),
                                 mla_off_i, st.kv_cache[il].empty() ? 0 : mla_cnt, pool_off_i, pool_cnt,
                                 st.idx_iv_ring[il].data(), st.idx_ig_ring[il].data(), rb);
            }
        }
        if (has_dfly_) {
            hip_check(hipSetDevice(0));
            if (!st.h_prev.empty()) staged_h2d(r0.h_prev.data(), st.h_prev.data(), kHidden * sizeof(float), r0.stream);
            if (!st.dfly_top_g.empty()) staged_h2d(r0.dfly_top_g.data(), st.dfly_top_g.data(), st.dfly_top_g.size() * 4, r0.stream);
            hip_check(hipEventRecord(r0.ar_done[kLayers], r0.stream));
            if (!st.dfly_top_g.empty()) {
                hip_check(hipSetDevice(1));
                hip_check(hipStreamWaitEvent(r1.stream, r0.ar_done[kLayers], 0));
                hip_check(hipMemcpyPeerAsync(r1.dfly_top_g.data(), 1, r0.dfly_top_g.data(), 0, st.dfly_top_g.size() * 4, r1.stream));
                hip_check(hipEventRecord(r1.ar_done[kLayers], r1.stream));
                hip_check(hipSetDevice(2));
                hip_check(hipStreamWaitEvent(r2.stream, r1.ar_done[kLayers], 0));
                hip_check(hipMemcpyPeerAsync(r2.dfly_top_g.data(), 2, r1.dfly_top_g.data(), 1, st.dfly_top_g.size() * 4, r2.stream));
            }
        }
        sync_all();
    }

    static std::pair<int, int> eval_prefix_match(int snap_pos, int swa_valid_from, int idx_ring_valid_from,
                                                 int raw_c, const std::vector<SwaCheckpoint> &ckpts,
                                                 const std::vector<ImageSpan> &src_imgs = {}) {
        // Returns (usable_pos, ckpt_index) where ckpt_index == -1 means direct SWA ring hit!
        if (raw_c <= 0) return {0, -1};
        int direct = raw_c;
        // Tighten DSA ring guard: require both <=4 rewind AND intact partial-pool entries in 16-slot ring.
        if ((snap_pos - direct) > 4 || (direct & ~3) < idx_ring_valid_from) direct &= ~3;
        if (direct > 0 && pos_inside_image_span(src_imgs, direct)) {
            direct = clamp_prefix_for_images(direct, src_imgs, src_imgs, true);
        }
        // Direct hit requires every SWA key in [max(0, direct - kSwaWindow + 1) .. direct - 1] to be intact.
        if (direct > 0 && std::max(0, direct - kSwaWindow + 1) < swa_valid_from) direct = 0;

        int best_ck_pos = 0, best_ck_idx = -1;
        for (int i = 0; i < int(ckpts.size()); ++i) {
            if (ckpts[i].pos <= raw_c && ckpts[i].pos > best_ck_pos &&
                !pos_inside_image_span(src_imgs, ckpts[i].pos)) {
                best_ck_pos = ckpts[i].pos;
                best_ck_idx = i;
            }
        }
        if (direct >= best_ck_pos) return {direct, -1};
        return {best_ck_pos, best_ck_idx};
    }

    // Pick the best free VRAM slot for an incoming request:
    // 1) Prefer a non-destructive direct continuation (discards <= 1024 tail tokens of an idle slot -> 0 ms hit).
    // 2) Otherwise prefer an empty / smallest free slot so we don't clobber a large idle conversation
    //    (reuse_prefix will D2D-clone any shared prefix in <1 ms while preserving the larger slot).
    int pick_best_vram_slot(const int32_t *prompt, int n_p,
                            const std::vector<ImageSpan> &req_imgs,
                            uint8_t active_mask) const {
        int best_cont = -1, best_cont_match = 0, best_cont_blks = INT32_MAX;
        int best_fallback = -1, best_fallback_blks = INT32_MAX;
        for (int vs = 0; vs < vram_slots_; ++vs) {
            if (active_mask & (1u << vs)) continue;
            const int blks = slot_blocks(vs);
            if (blks < best_fallback_blks) {
                best_fallback_blks = blks;
                best_fallback = vs;
            }
            const bool is_cur = (vs == active_vram_slot_);
            const auto &hist = is_cur ? history_ : vram_meta_[vs].history;
            const int spos = is_cur ? pos_ : vram_meta_[vs].pos;
            const int swa_vf = is_cur ? swa_valid_from_ : vram_meta_[vs].swa_valid_from;
            const int idx_vf = is_cur ? idx_ring_valid_from_ : vram_meta_[vs].idx_ring_valid_from;
            const auto &ispans = is_cur ? img_spans_ : vram_meta_[vs].img_spans;
            const auto &ckpts = is_cur ? live_swa_ckpts_ : vram_meta_[vs].swa_ckpts;
            if (hist.empty() || spos <= 0 || n_p <= 1) continue;
            int raw_c = 0;
            const int lim = std::min({int(hist.size()), spos, n_p - 1});
            while (raw_c < lim && hist[raw_c] == prompt[raw_c]) ++raw_c;
            raw_c = clamp_prefix_for_images(raw_c, ispans, req_imgs, !req_imgs.empty());
            auto [p, ck] = eval_prefix_match(spos, swa_vf, idx_vf, raw_c, ckpts, ispans);
            (void)ck;
            if (p > 0 && (spos - p) <= 1024) {
                if (p > best_cont_match || (p == best_cont_match && blks < best_cont_blks)) {
                    best_cont = vs;
                    best_cont_match = p;
                    best_cont_blks = blks;
                }
            }
        }
        return (best_cont >= 0) ? best_cont : best_fallback;
    }

    // Save current GPU-0 KV + DSA pools into host-RAM LRU cache (identical across all 3 GPUs!).
    // Replaces any existing snapshot that is a strict prefix of this conversation (prevents self-eviction across tool rounds!).
    void save_kv_snapshot() { save_kv_snapshot(img_spans_); }
    void save_kv_snapshot(const std::vector<ImageSpan> &img_spans) {
        if (pos_inside_image_span(img_spans, pos_)) return; // never persist mid-image KV
        img_spans_ = prefix_image_spans(img_spans, pos_);
        if (pos_ < 128 || kv_pool_limit_bytes_ == 0) return;
        // Pre-check byte budget before D2H copy and eviction so an oversized snapshot never wipes kv_pool_.
        {
            const int n_pools_est = pos_ >> 2;
            size_t est_b = 0;
            for (int il = 0; il < kLayers; ++il) {
                if (ranks_[0].layers[il].is_swa) {
                    const int rows = std::min(pos_, ranks_[0].layers[il].cache_cap);
                    est_b += size_t(rows) * (576 + 8);
                } else {
                    est_b += size_t(pos_) * (576 + 8) + size_t(n_pools_est) * 256 + 16 * 128 * 8;
                }
            }
            for (const auto &ck : live_swa_ckpts_) est_b += ck.bytes;
            if (est_b > kv_pool_limit_bytes_) return;
        }
        // Skip if an identical snapshot already covers this exact history+images; replace strict ancestor prefixes.
        int replace_idx = -1;
        for (int i = 0; i < int(kv_pool_.size()); ++i) {
            auto &s = kv_pool_[i];
            if (s.tokens == history_ && s.img_spans == img_spans_) { s.lru = ++kv_pool_tick_; return; }
            if (s.tokens.size() < history_.size() &&
                std::equal(s.tokens.begin(), s.tokens.end(), history_.begin()) &&
                images_match_prefix(s.img_spans, img_spans_, int(s.tokens.size()))) {
                // Keep replacing the longest ancestor prefix of the same conversation (even when new images were appended!)
                if (replace_idx < 0 || s.tokens.size() > kv_pool_[replace_idx].tokens.size())
                    replace_idx = i;
            }
        }
        KvSnapshot snap;
        snap.tokens = history_;
        snap.pos = pos_;
        snap.swa_valid_from = swa_valid_from_;
        snap.idx_ring_valid_from = idx_ring_valid_from_;
        snap.rope_delta = rope_delta_;
        snap.img_spans = img_spans_;
        snap.lru = ++kv_pool_tick_;
        size_t total_b = 0;
        const size_t sb = swa_off(active_vram_slot_);
        const size_t rb = ring_off(active_vram_slot_);
        auto &r0 = ranks_[0];
        hip_check(hipSetDevice(0));
        const int n_pools = pos_ >> 2;
        for (int il = 0; il < kLayers; ++il) {
            auto &L = r0.layers[il];
            if (L.is_swa) {
                const int rows = std::min(pos_, L.cache_cap);
                snap.kv_cache[il].resize(size_t(rows) * 576);
                snap.kv_scales[il].resize(size_t(rows) * 2);
                hip_check(hipMemcpyAsync(snap.kv_cache[il].data(), L.kv_cache.data() + sb * 576, snap.kv_cache[il].size(), hipMemcpyDeviceToHost, r0.stream));
                hip_check(hipMemcpyAsync(snap.kv_scales[il].data(), L.kv_scales.data() + sb * 2, snap.kv_scales[il].size() * 4, hipMemcpyDeviceToHost, r0.stream));
                total_b += snap.kv_cache[il].size() + snap.kv_scales[il].size() * 4;
            } else {
                snap.kv_cache[il].resize(size_t(pos_) * 576);
                snap.kv_scales[il].resize(size_t(pos_) * 2);
                snap.idx_pool_k[il].resize(size_t(n_pools) * 128);
                snap.idx_iv_ring[il].resize(16 * 128);
                snap.idx_ig_ring[il].resize(16 * 128);
                copy_mla_d2h(active_vram_slot_, L, snap.kv_cache[il].data(), snap.kv_scales[il].data(),
                             snap.idx_pool_k[il].data(), 0, pos_, 0, n_pools, r0.stream);
                hip_check(hipMemcpyAsync(snap.idx_iv_ring[il].data(), L.idx_iv_ring.data() + rb, 16 * 128 * 4, hipMemcpyDeviceToHost, r0.stream));
                hip_check(hipMemcpyAsync(snap.idx_ig_ring[il].data(), L.idx_ig_ring.data() + rb, 16 * 128 * 4, hipMemcpyDeviceToHost, r0.stream));
                total_b += snap.kv_cache[il].size() + snap.kv_scales[il].size() * 4 + size_t(n_pools) * 256 + 16 * 128 * 8;
            }
        }
        hip_check(hipStreamSynchronize(r0.stream));
        snap.swa_ckpts = live_swa_ckpts_;
        for (const auto &ck : snap.swa_ckpts) total_b += ck.bytes;
        snap.bytes = total_b;
        if (total_b > kv_pool_limit_bytes_) return;
        if (replace_idx >= 0) {
            kv_pool_bytes_ -= kv_pool_[replace_idx].bytes;
            kv_pool_.erase(kv_pool_.begin() + replace_idx);
        }
        while (!kv_pool_.empty() && (kv_pool_bytes_ + total_b > kv_pool_limit_bytes_ || kv_pool_.size() >= 32)) {
            auto it = std::min_element(kv_pool_.begin(), kv_pool_.end(), [](const KvSnapshot &a, const KvSnapshot &b) { return a.lru < b.lru; });
            kv_pool_bytes_ -= it->bytes;
            kv_pool_.erase(it);
        }
        kv_pool_bytes_ += total_b;
        kv_pool_.push_back(std::move(snap));
    }

    // Exact multi-turn + multi-session KV prefix reuse (checks active GPU KV + 2K SWA checkpoints + host-RAM LRU pool!).
    // Uses prefix-aware ImageSpan matching so appending a new image reuses the entire preceding conversation prefix.
    int reuse_prefix(const int32_t *prompt, int n_p,
                     const std::vector<ImageSpan> &req_imgs = {},
                     uint8_t active_mask = 0) {
        if (n_p <= 1) { reset(); return 0; }

        // 1. Check live GPU KV cache in current slot (direct ring or 2K SWA checkpoint)
        int best_src = -1; // -1 = live current slot, -2..-5 = other VRAM slot -(best_src + 2), >=0 = kv_pool_[best_src]
        int best_pos = 0;
        int best_ck = -1;
        if (!history_.empty() && pos_ > 0) {
            int raw_c = 0;
            const int lim = std::min({int(history_.size()), pos_, n_p - 1});
            while (raw_c < lim && history_[raw_c] == prompt[raw_c]) ++raw_c;
            raw_c = clamp_prefix_for_images(raw_c, img_spans_, req_imgs, !req_imgs.empty());
            auto [p, ck] = eval_prefix_match(pos_, swa_valid_from_, idx_ring_valid_from_, raw_c, live_swa_ckpts_, img_spans_);
            if (p > best_pos) { best_pos = p; best_ck = ck; best_src = -1; }
        }
        // 1b. Check other resident VRAM slices (0.3 ms GPU D2D clone, zero PCIe/host traffic!)
        for (int os = 0; os < vram_slots_; ++os) {
            if (os == active_vram_slot_) continue;
            const auto &m = vram_meta_[os];
            if (m.history.empty() || m.pos <= 0) continue;
            int raw_c = 0;
            const int lim = std::min({int(m.history.size()), m.pos, n_p - 1});
            while (raw_c < lim && m.history[raw_c] == prompt[raw_c]) ++raw_c;
            raw_c = clamp_prefix_for_images(raw_c, m.img_spans, req_imgs, !req_imgs.empty());
            auto [p, ck] = eval_prefix_match(m.pos, m.swa_valid_from, m.idx_ring_valid_from, raw_c, m.swa_ckpts, m.img_spans);
            if (p > best_pos && can_fit_vram_slot(active_vram_slot_, p, uint8_t(active_mask | (1u << active_vram_slot_) | (1u << os)))) {
                best_pos = p; best_ck = ck; best_src = -(os + 2);
            }
        }
        // 2. Check host-RAM LRU pool for a longer match (e.g. switching between conversations!)
        for (int i = 0; i < int(kv_pool_.size()); ++i) {
            const auto &s = kv_pool_[i];
            if (s.pos <= 0) continue;
            int raw_c = 0;
            const int lim = std::min({int(s.tokens.size()), s.pos, n_p - 1});
            while (raw_c < lim && s.tokens[raw_c] == prompt[raw_c]) ++raw_c;
            raw_c = clamp_prefix_for_images(raw_c, s.img_spans, req_imgs, !req_imgs.empty());
            auto [p, ck] = eval_prefix_match(s.pos, s.swa_valid_from, s.idx_ring_valid_from, raw_c, s.swa_ckpts, s.img_spans);
            if (p > best_pos && can_fit_vram_slot(active_vram_slot_, p, uint8_t(active_mask | (1u << active_vram_slot_)))) {
                best_pos = p; best_ck = ck; best_src = i;
            }
        }
        if (best_pos <= 0) { reset(); return 0; }

        if (best_src <= -2) {
            // Fast D2D clone from another live VRAM slice on all 3 GPUs in parallel!
            const int os = -(best_src + 2);
            const auto &m = vram_meta_[os];
            release_slot_blocks(active_vram_slot_, 0);
            detail::require(ensure_slot_blocks(active_vram_slot_, best_pos, uint8_t(active_mask | (1u << active_vram_slot_) | (1u << os))),
                            "paged KV OOM in D2D prefix clone");
            const size_t dst_sb = swa_off(active_vram_slot_);
            const size_t src_sb = swa_off(os);
            const size_t dst_rb = ring_off(active_vram_slot_);
            const size_t src_rb = ring_off(os);
            const int n_pools = best_pos >> 2;
            const int swa_rows = std::min(m.pos, kSwaCacheCap);
            for (int il = 0; il < kLayers; ++il) {
                if (ranks_[0].layers[il].is_swa) {
                    if (best_ck >= 0 || swa_rows <= 0) continue;
                    for (int r = 0; r < 3; ++r) {
                        auto &rk = ranks_[r];
                        auto &L = rk.layers[il];
                        hip_check(hipSetDevice(r));
                        hip_check(hipMemcpyAsync(L.kv_cache.data() + dst_sb * 576, L.kv_cache.data() + src_sb * 576, size_t(swa_rows) * 576, hipMemcpyDeviceToDevice, rk.stream));
                        hip_check(hipMemcpyAsync(L.kv_scales.data() + dst_sb * 2, L.kv_scales.data() + src_sb * 2, size_t(swa_rows) * 8, hipMemcpyDeviceToDevice, rk.stream));
                    }
                } else {
                    copy_mla_d2d(active_vram_slot_, os, il, best_pos, n_pools, dst_rb, src_rb);
                }
            }
            sync_all();
            if (best_ck >= 0) {
                restore_swa_checkpoint(m.swa_ckpts[best_ck]);
                swa_valid_from_ = std::max(0, m.swa_ckpts[best_ck].pos - kSwaWindow);
                idx_ring_valid_from_ = best_pos;
            } else {
                swa_valid_from_ = m.swa_valid_from;
                idx_ring_valid_from_ = ((m.pos - best_pos) > 4 || (best_pos & ~3) < m.idx_ring_valid_from)
                                           ? best_pos : m.idx_ring_valid_from;
            }
            live_swa_ckpts_.clear();
            for (const auto &ck : m.swa_ckpts) if (ck.pos <= best_pos) live_swa_ckpts_.push_back(ck);
            pos_ = best_pos;
            if (best_pos < 2048) reset_slot_dfly_top_g(active_vram_slot_);
            img_spans_ = prefix_image_spans(m.img_spans, best_pos);
            rope_delta_ = compute_rope_delta(img_spans_);
            sync_rope_delta();
            history_.assign(m.history.begin(), m.history.begin() + best_pos);
            return best_pos;
        }

        if (best_src >= 0) {
            // Move snap out of kv_pool_ before ensure_slot_blocks: reclaiming an idle VRAM slot
            // may call save_kv_snapshot and mutate/reallocate kv_pool_.
            KvSnapshot snap = std::move(kv_pool_[best_src]);
            kv_pool_bytes_ -= snap.bytes;
            kv_pool_.erase(kv_pool_.begin() + best_src);
            snap.lru = ++kv_pool_tick_;
            const int n_pools = best_pos >> 2;
            release_slot_blocks(active_vram_slot_, 0);
            detail::require(ensure_slot_blocks(active_vram_slot_, best_pos, uint8_t(active_mask | (1u << active_vram_slot_))),
                            "paged KV OOM in host snapshot restore");
            const size_t sb = swa_off(active_vram_slot_);
            const size_t rb = ring_off(active_vram_slot_);
            auto &r0 = ranks_[0];
            auto &r1 = ranks_[1];
            auto &r2 = ranks_[2];
            // Pinned H2D (Host -> GPU 0) + daisy-chain P2P SDMA (GPU 0 -> GPU 1 -> GPU 2) instead of 3x pageable H2D!
            for (int il = 0; il < kLayers; ++il) {
                auto &L0 = r0.layers[il];
                auto &L1 = r1.layers[il];
                auto &L2 = r2.layers[il];
                if (L0.is_swa) {
                    if (best_ck >= 0 || snap.kv_cache[il].empty()) continue;
                    const size_t kvb = snap.kv_cache[il].size();
                    const size_t scb = snap.kv_scales[il].size() * 4;
                    hip_check(hipSetDevice(0));
                    staged_h2d(L0.kv_cache.data() + sb * 576, snap.kv_cache[il].data(), kvb, r0.stream);
                    staged_h2d(L0.kv_scales.data() + sb * 2, snap.kv_scales[il].data(), scb, r0.stream);
                    hip_check(hipEventRecord(r0.ar_done[il], r0.stream));

                    hip_check(hipSetDevice(1));
                    hip_check(hipStreamWaitEvent(r1.stream, r0.ar_done[il], 0));
                    hip_check(hipMemcpyPeerAsync(L1.kv_cache.data() + sb * 576, 1, L0.kv_cache.data() + sb * 576, 0, kvb, r1.stream));
                    hip_check(hipMemcpyPeerAsync(L1.kv_scales.data() + sb * 2, 1, L0.kv_scales.data() + sb * 2, 0, scb, r1.stream));
                    hip_check(hipEventRecord(r1.ar_done[il], r1.stream));

                    hip_check(hipSetDevice(2));
                    hip_check(hipStreamWaitEvent(r2.stream, r1.ar_done[il], 0));
                    hip_check(hipMemcpyPeerAsync(L2.kv_cache.data() + sb * 576, 2, L1.kv_cache.data() + sb * 576, 1, kvb, r2.stream));
                    hip_check(hipMemcpyPeerAsync(L2.kv_scales.data() + sb * 2, 2, L1.kv_scales.data() + sb * 2, 1, scb, r2.stream));
                } else {
                    copy_mla_h2d_p2p(active_vram_slot_, il,
                                     snap.kv_cache[il].data(), snap.kv_scales[il].data(), snap.idx_pool_k[il].data(),
                                     0, best_pos, 0, n_pools,
                                     snap.idx_iv_ring[il].data(), snap.idx_ig_ring[il].data(), rb);
                }
            }
            sync_all();
            if (best_ck >= 0) {
                restore_swa_checkpoint(snap.swa_ckpts[best_ck]);
                swa_valid_from_ = std::max(0, snap.swa_ckpts[best_ck].pos - kSwaWindow);
                idx_ring_valid_from_ = best_pos;
            } else {
                swa_valid_from_ = snap.swa_valid_from;
                idx_ring_valid_from_ = ((snap.pos - best_pos) > 4 || (best_pos & ~3) < snap.idx_ring_valid_from)
                                           ? best_pos : snap.idx_ring_valid_from;
            }
            live_swa_ckpts_.clear();
            for (const auto &ck : snap.swa_ckpts) if (ck.pos <= best_pos) live_swa_ckpts_.push_back(ck);
            pos_ = best_pos;
            if (best_pos < 2048) reset_slot_dfly_top_g(active_vram_slot_);
            img_spans_ = prefix_image_spans(snap.img_spans, best_pos);
            rope_delta_ = compute_rope_delta(img_spans_);
            sync_rope_delta();
            history_.assign(snap.tokens.begin(), snap.tokens.begin() + best_pos);
            // Re-insert snap into kv_pool_ unless an identical/longer snapshot was just saved during reclaim.
            bool covered = false;
            for (const auto &ex : kv_pool_) {
                if (ex.tokens.size() >= snap.tokens.size() &&
                    std::equal(snap.tokens.begin(), snap.tokens.end(), ex.tokens.begin()) &&
                    images_match_prefix(snap.img_spans, ex.img_spans, int(snap.tokens.size()))) {
                    covered = true;
                    break;
                }
            }
            if (!covered && snap.bytes <= kv_pool_limit_bytes_) {
                while (!kv_pool_.empty() && (kv_pool_bytes_ + snap.bytes > kv_pool_limit_bytes_ || kv_pool_.size() >= 32)) {
                    auto lru_it = std::min_element(kv_pool_.begin(), kv_pool_.end(),
                                                   [](const KvSnapshot &a, const KvSnapshot &b) { return a.lru < b.lru; });
                    kv_pool_bytes_ -= lru_it->bytes;
                    kv_pool_.erase(lru_it);
                }
                kv_pool_bytes_ += snap.bytes;
                kv_pool_.push_back(std::move(snap));
            }
            return best_pos;
        }
        const int old_pos = pos_;
        if (best_ck >= 0) {
            restore_swa_checkpoint(live_swa_ckpts_[best_ck]);
            swa_valid_from_ = std::max(0, live_swa_ckpts_[best_ck].pos - kSwaWindow);
            idx_ring_valid_from_ = best_pos;
        } else if ((old_pos - best_pos) > 4 || (best_pos & ~3) < idx_ring_valid_from_) {
            idx_ring_valid_from_ = best_pos;
        }
        live_swa_ckpts_.erase(
            std::remove_if(live_swa_ckpts_.begin(), live_swa_ckpts_.end(), [&](const SwaCheckpoint &ck) { return ck.pos > best_pos; }),
            live_swa_ckpts_.end());
        pos_ = best_pos;
        if (best_pos < 2048) reset_slot_dfly_top_g(active_vram_slot_);
        release_slot_blocks(active_vram_slot_, best_pos);
        img_spans_ = prefix_image_spans(img_spans_, best_pos);
        const int new_rd = compute_rope_delta(img_spans_);
        if (new_rd != rope_delta_) { rope_delta_ = new_rd; sync_rope_delta(); }
        history_.resize(size_t(best_pos));
        return best_pos;
    }

    int pos() const { return pos_; }
    bool has_dfly() const { return has_dfly_; }
    double engram_ms() const { return engram_ms_; }
    double draft_ms() const { return draft_ms_; }
    double verify_ms() const { return verify_ms_; }
    int64_t spec_steps() const { return spec_steps_; }
    int64_t spec_accepted() const { return spec_accepted_; }
    int64_t spec_emitted() const { return spec_emitted_; }
    int64_t spec_verified_toks() const { return spec_verified_toks_; }
    const std::array<int64_t, kDflyK> &spec_slot_acc() const { return spec_slot_acc_; }
    void reset_stats() {
        engram_ms_ = 0.0; draft_ms_ = 0.0; verify_ms_ = 0.0;
        spec_steps_ = 0; spec_accepted_ = 0; spec_emitted_ = 0; spec_verified_toks_ = 0;
        spec_slot_acc_.fill(0);
    }
    void reset_engram_ms() { reset_stats(); }

    // 1-shot HIP-graphed DFly 2.1 (K=4..7) + Confidence-Gated Dynamic Target Verify (T=2..K+1)!
    // 100% lossless exact greedy verification: skips verifying low-confidence tail drafts!
    int32_t speculative_step(int32_t anchor_tok, std::vector<int32_t> &out_tokens, int K_draft = 7, float conf_thresh = 0.50f) {
        if (K_draft < 4) K_draft = 4;
        if (K_draft > kDflyK) K_draft = kDflyK;
        if (!has_dfly_ || pos_ + K_draft + 1 > max_ctx_) {
            int32_t nxt = decode_step(anchor_tok);
            out_tokens.push_back(nxt);
            return nxt;
        }
        detail::require(ensure_slot_blocks(active_vram_slot_, pos_ + K_draft + 1, 0x0Fu),
                        "paged KV OOM in speculative_step");
        ensure_spec_graphs(K_draft);
        const int a = pos_;

        // Phase A: 1-shot HIP-graphed DFly 2.1 draft (0 H2D hipMemcpyAsync via coherent mapped VerifyEngramIO!)
        const auto td0 = std::chrono::steady_clock::now();
        auto *io = ensure_step_io();
        auto *ve = h_ver_eng_.host();
        ve->dfly_bids[0] = anchor_tok;
        for (int i = 1; i < K_draft; ++i) ve->dfly_bids[i] = kDflyMaskId;
        ve->dfly_pos = a;
        ve->dfly_bar_base = bar_seq_;
        bar_seq_ += dfly_bar_steps_[K_draft];
        const uint32_t d_seq = ++dfly_done_seq_;
        ve->dfly_req_seq = d_seq;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipGraphLaunch(ranks_[r].dfly_exec[K_draft], ranks_[r].stream));
        }
        // Overlap anchor (t=0) Engram NVMe fetch on CPU while GPUs execute DFly 2.1!
        history_.push_back(anchor_tok);
        engram_host_.fetch_all4_decode(history_.data(), a, io->h_eng_anchor, io->h_eng_anchor_val);

        io->chain[0] = anchor_tok;
        wait_coherent_seq(&ve->dfly_done_seq, d_seq, "dfly_sync");
        for (int i = 1; i <= K_draft; ++i) io->chain[i] = ve->out_dfly_chain[i];
        for (int i = 0; i < K_draft; ++i) io->conf[i] = ve->out_dfly_conf[i];
        draft_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        // Confidence-gated dynamic K_use in [1, K_draft] -> verify T = K_use + 1 tokens!
        int K_use = K_draft;
        if (conf_thresh > 0.0f) {
            K_use = 0;
            while (K_use < K_draft && io->conf[K_use] >= conf_thresh) ++K_use;
            if (K_use < 1) K_use = 1;
        }
        const int B_ver = K_use + 1;
        ensure_verify_graph(B_ver);

        // Phase B: Overlapped 1-shot HIP-graphed T=B_ver Target Verify (0 H2D hipMemcpyAsync!) + per-module tail Engram NVMe fetch!
        const auto tv0 = std::chrono::steady_clock::now();
        for (int i = 1; i < B_ver; ++i) history_.push_back(io->chain[i]);
        for (int mod = 0; mod < 4; ++mod) {
            std::memcpy(ve->raw + size_t(mod) * B_ver * 16 * 96, io->h_eng_anchor + size_t(mod) * 16 * 96, 16 * 96 * 2);
            ve->val[mod * B_ver] = io->h_eng_anchor_val[mod];
            __atomic_store_n(&ve->ready[mod], 0u, __ATOMIC_RELAXED);
        }
        // RAII guard ensures all 4 coherent ready flags are released even on exception (prevents GPU spin-hang).
        struct EngramReleaseGuard {
            uint32_t *ready;
            ~EngramReleaseGuard() {
                for (int m = 0; m < 4; ++m)
                    __atomic_store_n(&ready[m], 1u, __ATOMIC_RELEASE);
            }
        } eng_guard{ve->ready};

        for (int i = 0; i < B_ver; ++i) ve->ver_tok_ids[i] = io->chain[i];
        ve->ver_pos = a;
        ve->ver_bar_base = bar_seq_;
        bar_seq_ += verify_bar_steps_[B_ver];
        const uint32_t v_seq = ++ver_done_seq_;
        ve->ver_req_seq = v_seq;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipGraphLaunch(ranks_[r].verify_exec[B_ver], ranks_[r].stream));
        }
        // Fetch tail Engram modules 0..3 while GPUs execute Layer 0, 1..10, 11..20, 21..30!
        const auto te0 = std::chrono::steady_clock::now();
        for (int mod = 0; mod < 4; ++mod) {
            engram_host_.fetch_mod_batch_range(mod, history_.data(), a, 1, B_ver, B_ver, ve->raw, ve->val);
            __atomic_store_n(&ve->ready[mod], 1u, __ATOMIC_RELEASE);
        }
        engram_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();

        int n_acc = 0;
        int32_t bonus = 0;
        if (sampling_.is_greedy_nopenalty()) {
            wait_coherent_seq(&ve->ver_done_seq, v_seq, "verify_sync");
            for (int i = 0; i < B_ver; ++i) io->ver_best[i] = ve->out_ver_best[i];
            verify_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            while (n_acc < K_use && io->ver_best[n_acc] == io->chain[n_acc + 1]) {
                out_tokens.push_back(io->chain[n_acc + 1]);
                ++spec_slot_acc_[n_acc];
                ++n_acc;
            }
            bonus = io->ver_best[n_acc];
            out_tokens.push_back(bonus);
        } else if (can_use_gpu_topk()) {
            // Exact lossless speculative rejection sampling using GPU per-chunk top-K (63x smaller D2H, 125x less CPU!)
            const int K_top = sampling_.top_k;
            extract_gpu_topk_to_host(B_ver, K_top);
            verify_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            std::vector<std::pair<int32_t, float>> cands;
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            bool rejected = false;
            for (int j = 0; j < K_use; ++j) {
                build_dist_from_topk(j, K_top, cands);
                const int32_t draft_tok = io->chain[j + 1];
                float p_draft = 0.0f;
                for (const auto &c : cands) {
                    if (c.first == draft_tok) { p_draft = c.second; break; }
                }
                if (p_draft >= 1.0f || u01(rng_) < double(p_draft)) {
                    out_tokens.push_back(draft_tok);
                    ++gen_counts_[draft_tok];
                    ++spec_slot_acc_[j];
                    ++n_acc;
                } else {
                    bonus = sample_from_dist(cands, draft_tok);
                    ++gen_counts_[bonus];
                    out_tokens.push_back(bonus);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                build_dist_from_topk(K_use, K_top, cands);
                bonus = sample_from_dist(cands);
                ++gen_counts_[bonus];
                out_tokens.push_back(bonus);
            }
        } else {
            // Exact lossless speculative rejection sampling (Leviathan et al. 2023) via pinned full logits.
            copy_logits_to_host(B_ver);
            verify_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            std::vector<std::pair<int32_t, float>> cands;
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            bool rejected = false;
            for (int j = 0; j < K_use; ++j) {
                float *row = h_logits_.host() + size_t(j) * kVocab;
                build_dist(row, cands);
                const int32_t draft_tok = io->chain[j + 1];
                float p_draft = 0.0f;
                for (const auto &c : cands) {
                    if (c.first == draft_tok) { p_draft = c.second; break; }
                }
                if (p_draft >= 1.0f || u01(rng_) < double(p_draft)) {
                    out_tokens.push_back(draft_tok);
                    ++gen_counts_[draft_tok];
                    ++spec_slot_acc_[j];
                    ++n_acc;
                } else {
                    bonus = sample_from_dist(cands, draft_tok);
                    ++gen_counts_[bonus];
                    out_tokens.push_back(bonus);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = sample_row(h_logits_.host() + size_t(K_use) * kVocab);
                out_tokens.push_back(bonus);
            }
        }

        pos_ = a + n_acc + 1;
        swa_valid_from_ = std::max(swa_valid_from_, (a + B_ver) - kSwaCacheCap);
        idx_ring_valid_from_ = std::max(idx_ring_valid_from_, (a + B_ver) - 16);
        history_.resize(size_t(pos_));
        if ((a / kSwaCkptStep) < (pos_ / kSwaCkptStep)) {
            const int ck_p = (pos_ / kSwaCkptStep) * kSwaCkptStep;
            if (ck_p - kSwaWindow >= swa_valid_from_) capture_swa_checkpoint(ck_p);
        }
        const bool copy_tg = ((a + n_acc) >= 2048);
        for (int r = 0; r < 3; ++r) {
            if (!copy_tg && r != 0) continue;
            hip_check(hipSetDevice(r));
            hy41_spec_commit_state<<<(r == 0 ? kDflyLayers + 1 : kDflyLayers), 256, 0, ranks_[r].stream>>>(
                ranks_[r].cur.data(), ranks_[r].h_prev.data(),
                ranks_[r].dfly_top_g_ver.data(), ranks_[r].dfly_top_g.data(),
                n_acc, kDflyLayers, kDflyBlock, r == 0, copy_tg);
        }

        ++spec_steps_;
        spec_accepted_ += n_acc;
        spec_emitted_ += (n_acc + 1);
        spec_verified_toks_ += B_ver;
        return bonus;
    }

    struct BatchSlotReq {
        int vram_slot = 0;
        int32_t anchor_tok = 0;
        int eff_k = 0; // 0 = non-speculative (1 token), >0 = DFly speculative
        std::vector<int32_t> out_tokens;
        std::vector<std::pair<int32_t, float>> logprobs;
        int32_t next_tok = 0;
    };

    // True batched multi-slot decode & speculative verify (S=2..4 resident VRAM slices, T_tot <= 8, 0 MiB extra VRAM)!
    // Amortizes BOTH the 5-layer DFly draft (~450 MiB/GPU) AND 42-layer target verify (~5.6 GB/GPU) in ONE pass each!
    void batched_step(std::vector<BatchSlotReq> &reqs, float conf_thresh = 0.50f) {
        const int S = int(reqs.size());
        detail::require(S >= 2 && S <= 4, "batched_step requires 2..4 slots");
        ensure_ver_eng_io();
        auto *io = ensure_step_io();
        auto *ve = h_ver_eng_.host();
        const int orig_active = active_vram_slot_;
        struct HostSlotRestoreGuard {
            Hy41Engine *self;
            int orig;
            ~HostSlotRestoreGuard() { self->swap_host_slot_meta(orig); }
        } host_slot_guard{this, orig_active};

        int32_t chains[4][kDflyBlock] = {};
        float confs[4][kDflyK] = {};
        int k_draft[4] = {};
        int k_cap[4] = {};
        int k_want[4] = {};
        int pos_a[4] = {};
        int rdelta[4] = {};
        bool slot_greedy[4] = {};
        bool all_greedy = true;
        bool all_can_topk = true;
        int max_top_k = 0;

        // Gather per-slot metadata without any select_vram_slot GPU swaps!
        const int32_t *anchor_hist_ptr[4] = {};
        int n_spec = 0;
        for (int si = 0; si < S; ++si) {
            auto &req = reqs[si];
            req.out_tokens.clear();
            req.logprobs.clear();
            const int vs = req.vram_slot;
            const bool is_act = (vs == active_vram_slot_);
            pos_a[si] = is_act ? pos_ : vram_meta_[vs].pos;
            rdelta[si] = is_act ? rope_delta_ : vram_meta_[vs].rope_delta;
            const auto &sp = is_act ? sampling_ : vram_meta_[vs].sampling;
            slot_greedy[si] = sp.is_greedy_nopenalty();
            if (!slot_greedy[si]) {
                all_greedy = false;
                const bool can_tk = (!sp.is_greedy_nopenalty() && sp.temperature > 0.0f && sp.top_k > 0
                                     && sp.top_k <= kTopMaxK && sp.repetition_penalty == 1.0f
                                     && sp.presence_penalty == 0.0f && sp.frequency_penalty == 0.0f
                                     && sp.n_logprobs == 0);
                if (can_tk) max_top_k = std::max(max_top_k, sp.top_k);
                else all_can_topk = false;
            }
            chains[si][0] = req.anchor_tok;
            auto &hvec = is_act ? history_ : vram_meta_[vs].history;
            hvec.push_back(req.anchor_tok);
            anchor_hist_ptr[si] = hvec.data();
            if (req.eff_k > 0 && has_dfly_ && pos_a[si] + 2 <= max_ctx_) {
                k_cap[si] = std::min({kDflyK, req.eff_k, max_ctx_ - pos_a[si] - 1});
                ++n_spec;
            }
        }

        // Distribute the exact kDflyBlock - S draft budget round-robin (avoids wasted 6th draft token at S=3!).
        int B_tot_dfly = 0;
        {
            const int budget = kDflyBlock - S;
            while (B_tot_dfly < budget) {
                bool added = false;
                for (int si = 0; si < S && B_tot_dfly < budget; ++si) {
                    if (k_draft[si] < k_cap[si]) {
                        ++k_draft[si];
                        ++B_tot_dfly;
                        added = true;
                    }
                }
                if (!added) break;
            }
        }

        for (int si = 0; si < S; ++si) {
            const int need_pos = (k_draft[si] > 0) ? (pos_a[si] + k_draft[si] + 1)
                                                   : std::min(max_ctx_, pos_a[si] + 1);
            detail::require(ensure_slot_blocks(reqs[si].vram_slot, need_pos, 0x0Fu),
                            "paged KV OOM in batched_step");
        }

        // Phase A: Single batched DFly 2.1 draft across all speculative slots + coalesced anchor Engram fetch!
        if (n_spec > 0 && B_tot_dfly > 0) {
            // Sync active_vram_slot_'s live DFly state into slot_*[orig_active] once so all slots read uniformly from slot_*[vs].
            for (int r = 0; r < 3; ++r) {
                auto &rk = ranks_[r];
                hip_check(hipSetDevice(r));
                if (r == 0) {
                    hip_check(hipMemcpyAsync(rk.slot_h_prev.data() + size_t(orig_active) * kHidden,
                                             rk.h_prev.data(), kHidden * sizeof(float), hipMemcpyDeviceToDevice, rk.stream));
                }
                const size_t tg_n = size_t(kDflyLayers) * 511;
                hip_check(hipMemcpyAsync(rk.slot_dfly_top_g.data() + size_t(orig_active) * tg_n,
                                         rk.dfly_top_g.data(), tg_n * sizeof(int32_t), hipMemcpyDeviceToDevice, rk.stream));
            }
            int spec_map[4] = {};
            int M = 0, k_max = 0, d_off = 0;
            for (int si = 0; si < S; ++si) {
                if (k_draft[si] <= 0) continue;
                const int vs = reqs[si].vram_slot;
                const int ks = k_draft[si];
                spec_map[M] = si;
                ve->dfb_slot_off[M] = d_off;
                ve->dfb_slot_k[M] = ks;
                ve->dfb_slot_vs[M] = vs;
                const int mb = vs * kMaxKvBlocks;
                for (int j = 0; j < ks; ++j) {
                    const int t = d_off + j;
                    ve->dfb_bids[t] = (j == 0) ? reqs[si].anchor_tok : kDflyMaskId;
                    ve->dfb_pos[t] = pos_a[si] + j;
                    ve->dfb_anchor_pos[t] = pos_a[si];
                    ve->dfb_mla_base[t] = mb;
                    ve->dfb_rope_delta[t] = rdelta[si];
                    ve->dfb_tok_vs[t] = vs;
                }
                k_max = std::max(k_max, ks);
                d_off += ks;
                ++M;
            }
            ensure_dfly_batch_graph(B_tot_dfly, M, k_max);
            const auto td0 = std::chrono::steady_clock::now();
            ve->dfb_bar_base = bar_seq_;
            bar_seq_ += dfly_batch_bar_steps_[B_tot_dfly][M][k_max];
            const uint32_t d_seq = ++dfly_done_seq_;
            ve->dfly_req_seq = d_seq;
            __atomic_thread_fence(__ATOMIC_RELEASE);
            for (int r = 0; r < 3; ++r) {
                hip_check(hipSetDevice(r));
                hip_check(hipGraphLaunch(ranks_[r].dfly_batch_exec[B_tot_dfly][M][k_max], ranks_[r].stream));
            }
            // Overlap ALL S slots' anchor Engram NVMe fetches in ONE pool_->run() while GPUs run batched DFly!
            engram_host_.fetch_all4_decode_multi(S, anchor_hist_ptr, pos_a, io->h_eng_anchor_s, io->h_eng_anchor_val_s);
            wait_coherent_seq(&ve->dfly_done_seq, d_seq, "dfly_batch_sync");
            for (int i = 0; i < B_tot_dfly; ++i) {
                io->chain[i] = ve->out_dfly_chain[i];
                io->conf[i] = ve->out_dfly_conf[i];
            }
            draft_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

            for (int m = 0; m < M; ++m) {
                const int si = spec_map[m];
                const int off_m = ve->dfb_slot_off[m];
                const int ks = ve->dfb_slot_k[m];
                for (int j = 0; j < ks; ++j) {
                    chains[si][j + 1] = io->chain[off_m + j];
                    confs[si][j] = io->conf[off_m + j];
                }
                int ku = ks;
                if (conf_thresh > 0.0f) {
                    ku = 0;
                    while (ku < ks && confs[si][ku] >= conf_thresh) ++ku;
                    if (ku < 1) ku = 1;
                }
                k_want[si] = std::min(ku, max_ctx_ - pos_a[si] - 1);
            }
        } else {
            engram_host_.fetch_all4_decode_multi(S, anchor_hist_ptr, pos_a, io->h_eng_anchor_s, io->h_eng_anchor_val_s);
        }

        // Fairly distribute T_tot <= kDflyBlock (8) across all S slots!
        int k_use[4] = {};
        int T_tot = S;
        while (T_tot < kDflyBlock) {
            bool added = false;
            for (int si = 0; si < S && T_tot < kDflyBlock; ++si) {
                if (k_use[si] < k_want[si]) {
                    ++k_use[si];
                    ++T_tot;
                    added = true;
                }
            }
            if (!added) break;
        }
        int B_ver[4] = {};
        int slot_off[4] = {};
        int off = 0;
        for (int si = 0; si < 4; ++si) {
            if (si < S) {
                B_ver[si] = k_use[si] + 1;
                slot_off[si] = off;
                io->bt_slot_off[si] = off;
                io->bt_slot_cnt[si] = B_ver[si];
                off += B_ver[si];
            } else {
                io->bt_slot_off[si] = 0;
                io->bt_slot_cnt[si] = 0;
            }
        }

        // Phase B: Single 42-layer batched target pass across all T_tot tokens with coalesced overlapped tail Engram!
        ensure_batch_graph(T_tot);
        const auto tv0 = std::chrono::steady_clock::now();
        for (int si = 0; si < 4; ++si) {
            ve->bt_slot_off[si] = io->bt_slot_off[si];
            ve->bt_slot_cnt[si] = io->bt_slot_cnt[si];
        }
        const int32_t *hist_ptr[4] = {};
        for (int si = 0; si < S; ++si) {
            const int vs = reqs[si].vram_slot;
            auto &hvec = (vs == active_vram_slot_) ? history_ : vram_meta_[vs].history;
            for (int j = 1; j < B_ver[si]; ++j) hvec.push_back(chains[si][j]);
            hist_ptr[si] = hvec.data();
            const int mb = vs * kMaxKvBlocks;
            const int sb = vs * kSwaCacheCap;
            for (int j = 0; j < B_ver[si]; ++j) {
                const int t = slot_off[si] + j;
                ve->bt_tok_ids[t] = chains[si][j];
                ve->bt_pos[t] = pos_a[si] + j;
                ve->bt_mla_base[t] = mb;
                ve->bt_swa_base[t] = sb;
                ve->bt_slot_idx[t] = vs;
                ve->bt_rope_delta[t] = rdelta[si];
            }
        }

        for (int mod = 0; mod < 4; ++mod) {
            for (int si = 0; si < S; ++si) {
                std::memcpy(ve->raw + (size_t(mod) * T_tot + slot_off[si]) * 16 * 96,
                            io->h_eng_anchor_s[si] + size_t(mod) * 16 * 96, 16 * 96 * 2);
                ve->val[mod * T_tot + slot_off[si]] = io->h_eng_anchor_val_s[si][mod];
            }
            __atomic_store_n(&ve->ready[mod], 0u, __ATOMIC_RELAXED);
        }
        struct EngramReleaseGuard {
            uint32_t *ready;
            ~EngramReleaseGuard() {
                for (int m = 0; m < 4; ++m) __atomic_store_n(&ready[m], 1u, __ATOMIC_RELEASE);
            }
        } eng_guard{ve->ready};

        ve->bt_bar_base = bar_seq_;
        bar_seq_ += batch_bar_steps_[T_tot];
        const uint32_t v_seq = ++ver_done_seq_;
        ve->ver_req_seq = v_seq;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipGraphLaunch(ranks_[r].batch_exec[T_tot], ranks_[r].stream));
        }
        const auto te0 = std::chrono::steady_clock::now();
        for (int mod = 0; mod < 4; ++mod) {
            engram_host_.fetch_mod_batch_multi(mod, S, hist_ptr, pos_a, B_ver, slot_off, T_tot, ve->raw, ve->val);
            __atomic_store_n(&ve->ready[mod], 1u, __ATOMIC_RELEASE);
        }
        engram_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();

        // Phase C: Readback, verify/sample, and 1-shot multi-slot commit (0 select_vram_slot swaps!)
        const bool use_gpu_topk = (!all_greedy && all_can_topk && max_top_k > 0);
        if (all_greedy) {
            wait_coherent_seq(&ve->ver_done_seq, v_seq, "batch_verify_sync");
            for (int i = 0; i < T_tot; ++i) io->ver_best[i] = ve->out_ver_best[i];
        } else if (use_gpu_topk) {
            extract_gpu_topk_to_host(T_tot, max_top_k);
            for (int i = 0; i < T_tot; ++i) io->ver_best[i] = ve->out_ver_best[i];
        } else {
            copy_logits_to_host(T_tot);
            for (int i = 0; i < T_tot; ++i) io->ver_best[i] = ve->out_ver_best[i];
        }
        verify_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

        int n_acc[4] = {};
        bool any_copy_tg = false;
        for (int si = 0; si < S; ++si) {
            auto &req = reqs[si];
            const int toff = slot_off[si];
            swap_host_slot_meta(req.vram_slot);
            if (slot_greedy[si]) {
                int na = 0;
                while (na < k_use[si] && io->ver_best[toff + na] == chains[si][na + 1]) {
                    req.out_tokens.push_back(chains[si][na + 1]);
                    ++spec_slot_acc_[na];
                    ++na;
                }
                req.next_tok = io->ver_best[toff + na];
                req.out_tokens.push_back(req.next_tok);
                n_acc[si] = na;
            } else if (k_use[si] == 0) {
                if (use_gpu_topk) {
                    std::vector<std::pair<int32_t, float>> cands;
                    build_dist_from_topk(toff, max_top_k, cands);
                    req.next_tok = sample_from_dist(cands);
                    ++gen_counts_[req.next_tok];
                } else {
                    req.next_tok = sample_row(h_logits_.host() + size_t(toff) * kVocab);
                }
                req.out_tokens.push_back(req.next_tok);
                if (sampling_.n_logprobs > 0) req.logprobs = last_logprobs_;
                n_acc[si] = 0;
            } else {
                std::vector<std::pair<int32_t, float>> cands;
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                int na = 0;
                bool rejected = false;
                for (int j = 0; j < k_use[si]; ++j) {
                    if (use_gpu_topk) build_dist_from_topk(toff + j, max_top_k, cands);
                    else build_dist(h_logits_.host() + size_t(toff + j) * kVocab, cands);
                    const int32_t draft_tok = chains[si][j + 1];
                    float p_draft = 0.0f;
                    for (const auto &c : cands) { if (c.first == draft_tok) { p_draft = c.second; break; } }
                    if (p_draft >= 1.0f || u01(rng_) < double(p_draft)) {
                        req.out_tokens.push_back(draft_tok);
                        ++gen_counts_[draft_tok];
                        ++spec_slot_acc_[j];
                        ++na;
                    } else {
                        req.next_tok = sample_from_dist(cands, draft_tok);
                        ++gen_counts_[req.next_tok];
                        req.out_tokens.push_back(req.next_tok);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    if (use_gpu_topk) {
                        build_dist_from_topk(toff + k_use[si], max_top_k, cands);
                        req.next_tok = sample_from_dist(cands);
                        ++gen_counts_[req.next_tok];
                    } else {
                        req.next_tok = sample_row(h_logits_.host() + size_t(toff + k_use[si]) * kVocab);
                    }
                    req.out_tokens.push_back(req.next_tok);
                }
                n_acc[si] = na;
            }

            pos_ = pos_a[si] + n_acc[si] + 1;
            swa_valid_from_ = std::max(swa_valid_from_, (pos_a[si] + B_ver[si]) - kSwaCacheCap);
            idx_ring_valid_from_ = std::max(idx_ring_valid_from_, (pos_a[si] + B_ver[si]) - 16);
            history_.resize(size_t(pos_));
            if ((pos_a[si] / kSwaCkptStep) < (pos_ / kSwaCkptStep)) {
                const int ck_p = (pos_ / kSwaCkptStep) * kSwaCkptStep;
                if (ck_p - kSwaWindow >= swa_valid_from_) capture_swa_checkpoint(ck_p);
            }
            ve->bt_commit_vs[si] = req.vram_slot;
            ve->bt_commit_tok[si] = toff + n_acc[si];
            const bool copy_tg = ((pos_a[si] + n_acc[si]) >= 2048);
            ve->bt_commit_tg[si] = copy_tg ? 1 : 0;
            if (copy_tg) any_copy_tg = true;
            ++spec_steps_;
            spec_accepted_ += n_acc[si];
            spec_emitted_ += (n_acc[si] + 1);
            spec_verified_toks_ += B_ver[si];
        }
        if (has_dfly_) {
            __atomic_thread_fence(__ATOMIC_RELEASE);
            for (int r = 0; r < 3; ++r) {
                if (!any_copy_tg && r != 0) continue;
                hip_check(hipSetDevice(r));
                hy41_batch_commit_state<<<dim3(r == 0 ? kDflyLayers + 1 : kDflyLayers, S), 256, 0, ranks_[r].stream>>>(
                    ranks_[r].cur.data(),
                    ranks_[r].slot_h_prev.data(), ranks_[r].h_prev.data(),
                    ranks_[r].dfly_top_g_ver.data(),
                    ranks_[r].slot_dfly_top_g.data(), ranks_[r].dfly_top_g.data(),
                    h_ver_eng_.data()->bt_commit_vs,
                    h_ver_eng_.data()->bt_commit_tok,
                    h_ver_eng_.data()->bt_commit_tg,
                    orig_active, kDflyLayers, kDflyBlock, r == 0);
            }
        }
    }

    // Fast 1-shot HIP-graphed decode for T=1 with coherent mapped IO (0 H2D copies!) + overlapped Engram NVMe fetch!
    int32_t decode_step(int32_t tok_id) {
        detail::require(pos_ + 1 <= max_ctx_, "context window exceeded");
        detail::require(ensure_slot_blocks(active_vram_slot_, pos_ + 1, 0x0Fu),
                        "paged KV OOM in decode_step");
        ensure_decode_graphs();
        const int pos0 = pos_;
        history_.push_back(tok_id);

        auto *ve = h_ver_eng_.host();
        for (int mod = 0; mod < 4; ++mod) __atomic_store_n(&ve->ready[mod], 0u, __ATOMIC_RELAXED);
        struct EngramReleaseGuard {
            uint32_t *ready;
            ~EngramReleaseGuard() {
                for (int m = 0; m < 4; ++m) __atomic_store_n(&ready[m], 1u, __ATOMIC_RELEASE);
            }
        } eng_guard{ve->ready};

        ve->ver_tok_ids[0] = tok_id;
        ve->ver_pos = pos0;
        ve->ver_bar_base = bar_seq_;
        bar_seq_ += decode_bar_steps_;
        const uint32_t v_seq = ++ver_done_seq_;
        ve->ver_req_seq = v_seq;
        __atomic_thread_fence(__ATOMIC_RELEASE);

        // Launch all 3 GPU graphs immediately (0 H2D hipMemcpyAsync via coherent VerifyEngramIO!)
        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipGraphLaunch(ranks_[r].decode_exec, ranks_[r].stream));
        }
        // Overlap all 4 Engram NVMe fetches behind Layers 0, 1..10, 11..20, 21..30!
        const auto te0 = std::chrono::steady_clock::now();
        for (int mod = 0; mod < 4; ++mod) {
            engram_host_.fetch_mod_batch_range(mod, history_.data(), pos0, 0, 1, 1, ve->raw, ve->val);
            __atomic_store_n(&ve->ready[mod], 1u, __ATOMIC_RELEASE);
        }
        engram_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();

        int32_t best_id = 0;
        if (sampling_.is_greedy_nopenalty()) {
            wait_coherent_seq(&ve->ver_done_seq, v_seq, "decode_sync");
            best_id = ve->out_ver_best[0];
        } else {
            copy_logits_to_host(1);
            best_id = sample_row(h_logits_.host());
        }
        pos_ += 1;
        swa_valid_from_ = std::max(swa_valid_from_, pos_ - kSwaCacheCap);
        idx_ring_valid_from_ = std::max(idx_ring_valid_from_, pos_ - 16);
        if (pos_ >= kSwaCkptStep && (pos_ % kSwaCkptStep) == 0) capture_swa_checkpoint(pos_);
        return best_id;
    }

    // Multi-tile prefill with small first tile (T=64) to cut cold Engram stall + T=1024 body tiles!
    int32_t prefill(const int32_t *tok_ids, int n_p, bool want_next_token) {
        const int next_ck0 = ((pos_ / kSwaCkptStep) + 1) * kSwaCkptStep;
        if (n_p <= 64 && pos_ + n_p < next_ck0) return forward_tile(tok_ids, n_p, want_next_token);
        detail::require(pos_ + n_p <= max_ctx_, "context window exceeded");
        const int base_pos = pos_;
        std::vector<int32_t> full_hist = history_;
        full_hist.insert(full_hist.end(), tok_ids, tok_ids + n_p);

        // Tile schedule: small first tile (T=64) to cut cold Engram stall, then full kMaxTile tiles aligned to kSwaCkptStep (4096)!
        std::vector<std::pair<int, int>> tiles;
        {
            int off = 0;
            bool first = true;
            while (off < n_p) {
                int t = std::min(first ? 64 : kMaxTile, n_p - off);
                first = false;
                const int cur_p = base_pos + off;
                const int next_ck = ((cur_p / kSwaCkptStep) + 1) * kSwaCkptStep;
                if (cur_p + t > next_ck) t = next_ck - cur_p;
                tiles.push_back({off, t});
                off += t;
            }
        }
        const int n_tiles = static_cast<int>(tiles.size());
        struct TileEngram {
            std::array<std::vector<uint16_t>, 4> raw;
            std::array<std::vector<uint8_t>, 4> val;
        };
        std::vector<TileEngram> prefetched(n_tiles);
        std::vector<std::array<std::promise<void>, 4>> ready_prom(n_tiles);
        std::vector<std::array<std::future<void>, 4>> ready_fut(n_tiles);
        for (int ti = 0; ti < n_tiles; ++ti)
            for (int m = 0; m < 4; ++m) ready_fut[ti][m] = ready_prom[ti][m].get_future();

        // Single background producer fetches (tile, mod) sequentially and signals EACH module as soon as ready!
        std::thread producer([&]() {
            for (int ti = 0; ti < n_tiles; ++ti) {
                const int off = tiles[ti].first;
                const int T = tiles[ti].second;
                for (int m = 0; m < 4; ++m) {
                    prefetched[ti].raw[m].resize(size_t(T) * 16 * 96);
                    prefetched[ti].val[m].resize(T);
                    engram_host_.fetch(m, full_hist.data(), base_pos + off, T,
                                       prefetched[ti].raw[m].data(), prefetched[ti].val[m].data());
                    ready_prom[ti][m].set_value();
                }
            }
        });
        struct JoinGuard {
            std::thread &t;
            ~JoinGuard() { if (t.joinable()) t.join(); }
        } producer_guard{producer};

        int32_t next_tok = -1;
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int off = tiles[ti].first;
            const int T = tiles[ti].second;
            const bool last = (ti + 1 == n_tiles);
            next_tok = forward_tile_with_engram(tok_ids + off, T, last && want_next_token,
                                                prefetched[ti].raw, prefetched[ti].val, &ready_fut[ti]);
            if (pos_ >= kSwaCkptStep && (pos_ % kSwaCkptStep) == 0) capture_swa_checkpoint(pos_);
        }
        producer.join();
        return next_tok;
    }

    // Single-tile overlapped prefill chunk (T <= kMaxTile) for interleaved multi-slot scheduling.
    int32_t prefill_chunk(const int32_t *tok_ids, int T, bool want_next_token) {
        if (T == 1 && want_next_token) return decode_step(tok_ids[0]);
        detail::require(T >= 1 && T <= kMaxTile, "chunk tile size out of bounds");
        detail::require(pos_ + T <= max_ctx_, "context window exceeded");
        const int base_pos = pos_;
        std::vector<int32_t> full_hist = history_;
        full_hist.insert(full_hist.end(), tok_ids, tok_ids + T);
        std::array<std::vector<uint16_t>, 4> raw;
        std::array<std::vector<uint8_t>, 4> val;
        std::array<std::promise<void>, 4> ready_prom;
        std::array<std::future<void>, 4> ready_fut;
        for (int m = 0; m < 4; ++m) ready_fut[m] = ready_prom[m].get_future();
        std::thread producer([&]() {
            int m = 0;
            try {
                for (; m < 4; ++m) {
                    raw[m].resize(size_t(T) * 16 * 96);
                    val[m].resize(T);
                    engram_host_.fetch(m, full_hist.data(), base_pos, T, raw[m].data(), val[m].data());
                    ready_prom[m].set_value();
                }
            } catch (...) {
                auto ep = std::current_exception();
                for (; m < 4; ++m) ready_prom[m].set_exception(ep);
            }
        });
        struct JoinGuard {
            std::thread &t;
            ~JoinGuard() { if (t.joinable()) t.join(); }
        } producer_guard{producer};
        int32_t next_tok = forward_tile_with_engram(tok_ids, T, want_next_token, raw, val, &ready_fut);
        producer.join();
        if (pos_ >= kSwaCkptStep && (pos_ % kSwaCkptStep) == 0) capture_swa_checkpoint(pos_);
        return next_tok;
    }

    int32_t forward_tile(const int32_t *tok_ids, int T, bool want_next_token) {
        if (T == 1 && want_next_token) return decode_step(tok_ids[0]);
        detail::require(T >= 1 && T <= kMaxTile, "tile size out of bounds");
        detail::require(pos_ + T <= max_ctx_, "context window exceeded");
        std::vector<int32_t> full_hist = history_;
        full_hist.insert(full_hist.end(), tok_ids, tok_ids + T);
        std::array<std::vector<uint16_t>, 4> raw;
        std::array<std::vector<uint8_t>, 4> val;
        const auto te0 = std::chrono::steady_clock::now();
        for (int m = 0; m < 4; ++m) {
            raw[m].resize(size_t(T) * 16 * 96);
            val[m].resize(T);
            engram_host_.fetch(m, full_hist.data(), pos_, T, raw[m].data(), val[m].data());
        }
        engram_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
        return forward_tile_with_engram(tok_ids, T, want_next_token, raw, val, nullptr);
    }

    // Prepare M-RoPE positions, rope_delta_, and img_spans_ for a multimodal prompt before chunked or full prefill.
    void prepare_image_prefill(int n_p, int cached,
                               const std::vector<ImageInput> &images,
                               const std::vector<ImageSpan> &img_spans,
                               std::vector<int32_t> &pos3_full) {
        std::vector<ImageSpan> spans = img_spans;
        if (spans.empty() && !images.empty()) {
            spans.reserve(images.size());
            for (const auto &img : images) {
                const int rows = img.gh >> 1;
                const int cols = (img.gw >> 1) + 1;
                spans.push_back(ImageSpan{img.offset, rows * cols, img.gh, img.gw, 1ULL});
            }
        }
        detail::require(spans.size() == images.size(), "image span count mismatch");
        for (size_t i = 0; i < images.size(); ++i) {
            const auto &img = images[i];
            const int count = (img.gh >> 1) * ((img.gw >> 1) + 1);
            if (img.offset + count > cached) {
                detail::require(int(img.embeds.size()) == count * kHidden, "image embedding size mismatch");
            }
        }
        rope_delta_ = build_mrope_positions(n_p, spans, pos3_full);
        img_spans_ = spans;
        sync_rope_delta();
    }

    // Single-tile overlapped multimodal prefill chunk (T <= kMaxTile) for interleaved multi-slot scheduling.
    int32_t prefill_image_chunk(const int32_t *full_ids, int abs0, int T, bool want_next_token,
                                const std::vector<int32_t> &pos3_full, int n_p,
                                const std::vector<ImageInput> &images) {
        detail::require(T >= 1 && T <= kMaxTile, "chunk tile size out of bounds");
        detail::require(pos_ + T <= max_ctx_, "context window exceeded");
        const int base_pos = pos_;
        std::vector<int32_t> full_hist = history_;
        full_hist.insert(full_hist.end(), full_ids + abs0, full_ids + abs0 + T);
        std::array<std::vector<uint16_t>, 4> raw;
        std::array<std::vector<uint8_t>, 4> val;
        std::array<std::promise<void>, 4> ready_prom;
        std::array<std::future<void>, 4> ready_fut;
        for (int m = 0; m < 4; ++m) ready_fut[m] = ready_prom[m].get_future();
        std::thread producer([&]() {
            int m = 0;
            try {
                for (; m < 4; ++m) {
                    raw[m].resize(size_t(T) * 16 * 96);
                    val[m].resize(T);
                    engram_host_.fetch(m, full_hist.data(), base_pos, T, raw[m].data(), val[m].data());
                    ready_prom[m].set_value();
                }
            } catch (...) {
                auto ep = std::current_exception();
                for (; m < 4; ++m) ready_prom[m].set_exception(ep);
            }
        });
        struct JoinGuard {
            std::thread &t;
            ~JoinGuard() { if (t.joinable()) t.join(); }
        } producer_guard{producer};

        std::vector<int32_t> pos3_tile(size_t(3) * T);
        for (int a = 0; a < 3; ++a)
            std::memcpy(pos3_tile.data() + size_t(a) * T, pos3_full.data() + size_t(a) * n_p + abs0, size_t(T) * 4);

        std::vector<float> vis_tile;
        std::vector<int32_t> vis_t;
        for (const auto &img : images) {
            const int count = (img.gh >> 1) * ((img.gw >> 1) + 1);
            const int lo = std::max(abs0, img.offset);
            const int hi = std::min(abs0 + T, img.offset + count);
            if (lo < hi) {
                const size_t old_n = vis_t.size();
                vis_t.resize(old_n + size_t(hi - lo));
                vis_tile.resize((old_n + size_t(hi - lo)) * kHidden);
                for (int p = lo; p < hi; ++p) vis_t[old_n + (p - lo)] = p - abs0;
                std::memcpy(vis_tile.data() + old_n * kHidden,
                            img.embeds.data() + size_t(lo - img.offset) * kHidden,
                            size_t(hi - lo) * kHidden * sizeof(float));
            }
        }
        int32_t next_tok = forward_tile_with_engram(
            full_ids + abs0, T, want_next_token, raw, val, &ready_fut,
            pos3_tile.data(), vis_t.empty() ? nullptr : &vis_tile, vis_t.empty() ? nullptr : &vis_t);
        producer.join();
        if (pos_ >= kSwaCkptStep && (pos_ % kSwaCkptStep) == 0) capture_swa_checkpoint(pos_);
        return next_tok;
    }

    // Prefill with optional multimodal images (injects visual embeddings + exact interleaved 3D M-RoPE).
    int32_t prefill_with_images(const int32_t *full_ids, int n_p, int cached,
                                const std::vector<ImageInput> &images, bool want_next_token,
                                const std::vector<ImageSpan> &img_spans = {}) {
        if (images.empty()) return prefill(full_ids + cached, n_p - cached, want_next_token);
        const int n_rem = n_p - cached;
        detail::require(n_rem >= 1 && pos_ + n_rem <= max_ctx_, "context window exceeded");

        std::vector<int32_t> pos3_full;
        prepare_image_prefill(n_p, cached, images, img_spans, pos3_full);

        const int base_pos = pos_;
        std::vector<int32_t> full_hist = history_;
        full_hist.insert(full_hist.end(), full_ids + cached, full_ids + n_p);

        std::vector<std::pair<int, int>> tiles;
        {
            int off = 0;
            bool first = true;
            while (off < n_rem) {
                int t = std::min(first ? 64 : kMaxTile, n_rem - off);
                first = false;
                const int cur_p = base_pos + off;
                const int next_ck = ((cur_p / kSwaCkptStep) + 1) * kSwaCkptStep;
                if (cur_p + t > next_ck) t = next_ck - cur_p;
                tiles.push_back({off, t});
                off += t;
            }
        }
        const int n_tiles = static_cast<int>(tiles.size());
        struct TileEngram {
            std::array<std::vector<uint16_t>, 4> raw;
            std::array<std::vector<uint8_t>, 4> val;
        };
        std::vector<TileEngram> prefetched(n_tiles);
        std::vector<std::array<std::promise<void>, 4>> ready_prom(n_tiles);
        std::vector<std::array<std::future<void>, 4>> ready_fut(n_tiles);
        for (int ti = 0; ti < n_tiles; ++ti)
            for (int m = 0; m < 4; ++m) ready_fut[ti][m] = ready_prom[ti][m].get_future();

        std::thread producer([&]() {
            for (int ti = 0; ti < n_tiles; ++ti) {
                const int off = tiles[ti].first;
                const int T = tiles[ti].second;
                for (int m = 0; m < 4; ++m) {
                    prefetched[ti].raw[m].resize(size_t(T) * 16 * 96);
                    prefetched[ti].val[m].resize(T);
                    engram_host_.fetch(m, full_hist.data(), base_pos + off, T,
                                       prefetched[ti].raw[m].data(), prefetched[ti].val[m].data());
                    ready_prom[ti][m].set_value();
                }
            }
        });
        struct JoinGuard {
            std::thread &t;
            ~JoinGuard() { if (t.joinable()) t.join(); }
        } producer_guard{producer};

        int32_t next_tok = -1;
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int off = tiles[ti].first;
            const int T = tiles[ti].second;
            const int abs0 = cached + off;
            const bool last = (ti + 1 == n_tiles);

            std::vector<int32_t> pos3_tile(size_t(3) * T);
            for (int a = 0; a < 3; ++a)
                std::memcpy(pos3_tile.data() + size_t(a) * T, pos3_full.data() + size_t(a) * n_p + abs0, size_t(T) * 4);

            std::vector<float> vis_tile;
            std::vector<int32_t> vis_t;
            for (const auto &img : images) {
                const int count = (img.gh >> 1) * ((img.gw >> 1) + 1);
                const int lo = std::max(abs0, img.offset);
                const int hi = std::min(abs0 + T, img.offset + count);
                if (lo < hi) {
                    const size_t old_n = vis_t.size();
                    vis_t.resize(old_n + size_t(hi - lo));
                    vis_tile.resize((old_n + size_t(hi - lo)) * kHidden);
                    for (int p = lo; p < hi; ++p) vis_t[old_n + (p - lo)] = p - abs0;
                    std::memcpy(vis_tile.data() + old_n * kHidden,
                                img.embeds.data() + size_t(lo - img.offset) * kHidden,
                                size_t(hi - lo) * kHidden * sizeof(float));
                }
            }
            next_tok = forward_tile_with_engram(
                full_ids + abs0, T, last && want_next_token,
                prefetched[ti].raw, prefetched[ti].val, &ready_fut[ti],
                pos3_tile.data(), vis_t.empty() ? nullptr : &vis_tile, vis_t.empty() ? nullptr : &vis_t);
            if (pos_ >= kSwaCkptStep && (pos_ % kSwaCkptStep) == 0) capture_swa_checkpoint(pos_);
        }
        producer.join();
        return next_tok;
    }

    int32_t forward_tile_with_engram(const int32_t *tok_ids, int T, bool want_next_token,
                                     const std::array<std::vector<uint16_t>, 4> &h_eng_raw,
                                     const std::array<std::vector<uint8_t>, 4> &h_eng_val,
                                     std::array<std::future<void>, 4> *eng_futs,
                                     const int32_t *pos3_tile = nullptr,
                                     const std::vector<float> *vis_tile = nullptr,
                                     const std::vector<int32_t> *vis_t = nullptr) {
        detail::require(T >= 1 && T <= kMaxTile, "tile size out of bounds");
        detail::require(pos_ + T <= max_ctx_, "context window exceeded");
        detail::require(ensure_slot_blocks(active_vram_slot_, pos_ + T, 0x0Fu),
                        "paged KV OOM in prefill");
        const int pos0 = pos_;
        for (int i = 0; i < T; ++i) history_.push_back(tok_ids[i]);

        for (int r = 0; r < 3; ++r) {
            hip_check(hipSetDevice(r));
            hip_check(hipMemcpyAsync(ranks_[r].d_pos.data(), &pos0, 4, hipMemcpyHostToDevice, ranks_[r].stream));
            if (pos3_tile) {
                hip_check(hipMemcpyAsync(ranks_[r].d_pos3.data(), pos3_tile, size_t(3) * T * 4, hipMemcpyHostToDevice, ranks_[r].stream));
            }
        }

        // 1. Embed on GPU 0 (+ optional visual embedding injection) -> 8x smaller BF16 [T, 3072] P2P broadcast!
        int ar_seq = 0;
        {
            auto &r0 = ranks_[0];
            hip_check(hipSetDevice(0));
            hip_check(hipMemcpyAsync(r0.d_tok_ids.data(), tok_ids, T * sizeof(int32_t), hipMemcpyHostToDevice, r0.stream));
            hy41_embed_init<<<dim3(T, 12), 256, 0, r0.stream>>>(r0.embed_w.data(), r0.d_tok_ids.data(), r0.x.data(), T);
            if (vis_tile && vis_t && !vis_t->empty()) {
                DevBuf<float> d_vis(0, vis_tile->size());
                DevBuf<int32_t> d_vt(0, vis_t->size());
                hip_check(hipMemcpyAsync(d_vis.data(), vis_tile->data(), vis_tile->size() * 4, hipMemcpyHostToDevice, r0.stream));
                hip_check(hipMemcpyAsync(d_vt.data(), vis_t->data(), vis_t->size() * 4, hipMemcpyHostToDevice, r0.stream));
                hy41_inject_vis_hc<<<int(vis_t->size()), 256, 0, r0.stream>>>(r0.x.data(), d_vis.data(), d_vt.data());
                hip_check(hipStreamSynchronize(r0.stream));
            }
            const int ev0 = ar_seq++;
            uint16_t *r0_bf16 = reinterpret_cast<uint16_t *>(r0.p2p_bcast.data());
            hy41_x4_to_bf16<<<dim3(T, 12), 256, 0, r0.stream>>>(r0.x.data(), r0_bf16, T);
            const size_t bbytes = size_t(T) * kHidden * sizeof(uint16_t);
            hip_check(hipEventRecord(r0.ar_done[ev0], r0.stream));
            for (int r = 1; r < 3; ++r) {
                hip_check(hipSetDevice(r));
                hip_check(hipStreamWaitEvent(ranks_[r].stream, r0.ar_done[ev0], 0));
                uint16_t *rk_bf16 = reinterpret_cast<uint16_t *>(ranks_[r].p2p_bcast.data());
                hip_check(hipMemcpyPeerAsync(rk_bf16, r, r0_bf16, 0, bbytes, ranks_[r].stream));
                hy41_bf16_to_x4<<<dim3(T, 12), 256, 0, ranks_[r].stream>>>(rk_bf16, ranks_[r].x.data(), T);
            }
        }

        auto p2p_sync = [&](int buf_idx, int n, auto on_read) {
            const int ev = ar_seq++;
            for (int r = 0; r < 3; ++r) {
                hip_check(hipSetDevice(r));
                hip_check(hipEventRecord(ranks_[r].ar_done[ev], ranks_[r].stream));
            }
            const int8_t *qptrs[3] = {
                ranks_[0].p2p_q8[buf_idx].data(),
                ranks_[1].p2p_q8[buf_idx].data(),
                ranks_[2].p2p_q8[buf_idx].data(),
            };
            const _Float16 *sptrs[3] = {
                ranks_[0].p2p_sc[buf_idx].data(),
                ranks_[1].p2p_sc[buf_idx].data(),
                ranks_[2].p2p_sc[buf_idx].data(),
            };
            for (int r = 0; r < 3; ++r) {
                hip_check(hipSetDevice(r));
                for (int p = 0; p < 3; ++p)
                    if (p != r) hip_check(hipStreamWaitEvent(ranks_[r].stream, ranks_[p].ar_done[ev], 0));
                on_read(r, buf_idx, n, qptrs, sptrs);
            }
        };

        auto is_engram_layer = [](int layer_idx) {
            for (int m = 0; m < 4; ++m) if (EngramHost::kLayers[m] == layer_idx) return true;
            return false;
        };
        bool attn_pre_done = false;
        for (int il = 0; il < kLayers; ++il) {
            int mod = -1;
            for (int m = 0; m < 4; ++m) if (EngramHost::kLayers[m] == il) mod = m;
            if (mod >= 0) {
                if (eng_futs) {
                    const auto te0 = std::chrono::steady_clock::now();
                    (*eng_futs)[mod].get();
                    engram_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
                }
                auto &r0 = ranks_[0];
                hip_check(hipSetDevice(0));
                staged_h2d(r0.eng_raw.data(), h_eng_raw[mod].data(), h_eng_raw[mod].size() * 2, r0.stream);
                staged_h2d(r0.eng_val.data(), h_eng_val[mod].data(), T, r0.stream);
                const int ev_in = ar_seq++;
                hip_check(hipEventRecord(r0.ar_done[ev_in], r0.stream));
                const int ev_out = ar_seq++;
                for (int r = 0; r < 3; ++r) {
                    auto &rk = ranks_[r];
                    auto &eg = rk.engram[mod];
                    hip_check(hipSetDevice(r));
                    if (r != 0) hip_check(hipStreamWaitEvent(rk.stream, r0.ar_done[ev_in], 0));
                    hy41_engram_head_norm<<<dim3(T, 16), 32, 0, rk.stream>>>(r0.eng_raw.data(), eg.ln_w.data(), r0.eng_val.data(), rk.eng_r.data());
                    const int n_proj = (r < 2) ? 2 : 1;
                    launch_bf16(rk.stream, rk.eng_r.data(), eg.kv_w.data(), eg.kv_b.data(), rk.eng_kv.data(), T, n_proj * kHidden, 1536, false);
                    if (r < 2) {
                        hy41_engram_compute_gates2<<<T, 256, 0, rk.stream>>>(
                            rk.x.data(), rk.eng_kv.data(), eg.norm_k.data(), eg.norm_q.data(),
                            r0.eng_val.data(), reinterpret_cast<float *>(rk.p2p_bcast.data()), r * 2);
                    } else {
                        hy41_engram_compute_basev<<<T, 256, 0, rk.stream>>>(
                            rk.eng_kv.data(), eg.pre_gamma.data(), r0.eng_val.data(),
                            reinterpret_cast<uint16_t *>(rk.p2p_bcast.data()), nullptr);
                    }
                    hip_check(hipEventRecord(rk.ar_done[ev_out], rk.stream));
                }
                for (int r = 0; r < 3; ++r) {
                    auto &rk = ranks_[r];
                    hip_check(hipSetDevice(r));
                    for (int peer = 0; peer < 3; ++peer) {
                        if (peer != r) hip_check(hipStreamWaitEvent(rk.stream, ranks_[peer].ar_done[ev_out], 0));
                    }
                    hy41_engram_apply_sharded_bf16<<<dim3(T, 12), 256, 0, rk.stream>>>(
                        rk.x.data(),
                        reinterpret_cast<const uint16_t *>(ranks_[2].p2p_bcast.data()),
                        reinterpret_cast<const float *>(ranks_[0].p2p_bcast.data()),
                        reinterpret_cast<const float *>(ranks_[1].p2p_bcast.data()),
                        rk.engram[mod].hc_scales.data(), T);
                }
            }

            // Attention
            for (int r = 0; r < 3; ++r) {
                auto &rk = ranks_[r];
                auto &L = rk.layers[il];
                const int NH = L.local_NH, QD = NH * 256;
                hip_check(hipSetDevice(r));
                if (!attn_pre_done) {
                    if (T >= 32) {
                        hy41_hc_pre_fused<<<T, 256, 0, rk.stream>>>(
                            rk.x.data(), L.hc_attn_fn.data(), L.hc_attn_sc.data(), L.hc_attn_b.data(),
                            L.in_ln.data(), rk.post.data(), rk.cur.data(), kRmsEps, kHcEps, kHcMag);
                    } else {
                        hy41_hc_pre_mix<<<dim3(8, T), 256, 0, rk.stream>>>(
                            rk.x.data(), L.hc_attn_fn.data(), L.hc_attn_sc.data(), L.hc_attn_b.data(),
                            rk.pre.data(), rk.post.data(), kRmsEps, kHcEps, kHcMag);
                        hy41_hc_pre_apply<<<T, 256, 0, rk.stream>>>(rk.x.data(), rk.pre.data(), L.in_ln.data(), rk.cur.data(), kRmsEps);
                    }
                }
                launch_mxfp8(rk.stream, rk.cur.data(), L.q_a_w.data(), L.q_a_s.data(), rk.qa.data(), T, 1024, kHidden, false);
                hy41_rms_norm_bf16<<<T, 256, 0, rk.stream>>>(rk.qa.data(), L.q_a_ln.data(), rk.qr.data(), 1024, kRmsEps);
                if (L.attn_bf16) {
                    launch_bf16(rk.stream, rk.qr.data(), L.q_b_bf16.data(), nullptr, rk.q.data(), T, QD, 1024, false);
                    launch_bf16(rk.stream, rk.cur.data(), L.gate_bf16.data(), nullptr, rk.attn_gate.data(), T, QD, kHidden, false);
                } else {
                    launch_mxfp8(rk.stream, rk.qr.data(), L.q_b_w.data(), L.q_b_s.data(), rk.q.data(), T, QD, 1024, false);
                    launch_mxfp8(rk.stream, rk.cur.data(), L.gate_w.data(), L.gate_s.data(), rk.attn_gate.data(), T, QD, kHidden, false);
                }
                const int32_t *p3 = pos3_tile ? rk.d_pos3.data() : nullptr;
                const int32_t *slot_bt = rk.d_blk_tbl.data() + size_t(active_vram_slot_) * kMaxKvBlocks;
                uint8_t *kv_p = L.is_swa ? (L.kv_cache.data() + swa_off(active_vram_slot_) * 576) : L.kv_cache.data();
                float *kvs_p = L.is_swa ? (L.kv_scales.data() + swa_off(active_vram_slot_) * 2) : L.kv_scales.data();
                const int32_t *mla_bt = L.is_swa ? nullptr : slot_bt;
                hy41_q_rope_dpos<<<dim3(T, NH), 32, 0, rk.stream>>>(rk.q.data(), NH, rk.d_pos.data(), L.is_swa, rk.d_rope_delta.data(), p3, T);
                launch_mxfp8(rk.stream, rk.cur.data(), L.kv_a_w.data(), L.kv_a_s.data(), rk.kva.data(), T, 576, kHidden, false);
                hy41_kv_split_norm_rope_fp8<<<T, 256, 0, rk.stream>>>(
                    rk.kva.data(), L.kv_a_ln.data(), kv_p, kvs_p,
                    rk.d_pos.data(), L.cache_cap, L.is_swa, kRmsEps, rk.d_rope_delta.data(), p3, T, nullptr, false, mla_bt);
                const bool use_dsa = (!L.is_swa && (pos0 + T > 2048));
                if (!L.is_swa) {
                    const size_t rb = ring_off(active_vram_slot_);
                    float *iv_p = L.idx_iv_ring.data() + rb;
                    float *ig_p = L.idx_ig_ring.data() + rb;
                    _Float16 *pk_p = L.idx_pool_k.data();
                    launch_bf16(rk.stream, rk.cur.data(), L.idx_tkp_w.data(), nullptr, rk.idx_ikp.data(), T, 128, kHidden, false);
                    if (T <= 16) {
                        hy41_idx_update_pools<<<1, 128, 0, rk.stream>>>(
                            rk.idx_ikp.data(), L.idx_tkn_w.data(), L.idx_kv_w.data(), L.idx_kg_w.data(),
                            L.idx_ape.data(), L.idx_kn_w.data(), iv_p, ig_p,
                            pk_p, rk.d_pos.data(), T, kRmsEps, nullptr, nullptr, false, slot_bt,
                            rk.d_rope_delta.data(), p3, T);
                    } else {
                        hy41_idx_prefill_iv_ig<<<T, 128, 0, rk.stream>>>(
                            rk.idx_ikp.data(), L.idx_tkn_w.data(), L.idx_kv_w.data(), L.idx_kg_w.data(),
                            rk.idx_iv_tile.data(), rk.idx_ig_tile.data(), kRmsEps);
                        const int g_start = pos0 >> 2;
                        const int g_end = (pos0 + T) >> 2;
                        if (g_end > g_start) {
                            hy41_idx_prefill_pools<<<g_end - g_start, 128, 0, rk.stream>>>(
                                rk.idx_iv_tile.data(), rk.idx_ig_tile.data(), iv_p, ig_p,
                                L.idx_ape.data(), L.idx_kn_w.data(), pk_p, pos0, g_start, kRmsEps, slot_bt,
                                rk.d_rope_delta.data(), p3, T);
                        }
                        hy41_idx_ring_commit<<<std::min(16, T), 128, 0, rk.stream>>>(
                            rk.idx_iv_tile.data(), rk.idx_ig_tile.data(), iv_p, ig_p, pos0, T);
                    }
                    if (use_dsa) {
                        const int max_pools = max_ctx_ >> 2;
                        const int active_pools = (pos0 + T) >> 2;
                        const int score_stride = std::min(max_pools, std::max(64, (active_pools + 15) & ~15));
                        const int dsa_chunk = std::min(256, std::max(64, int((size_t(64) * max_pools) / size_t(score_stride)) & ~15));
                        launch_bf16(rk.stream, rk.qr.data(), L.idx_q_w.data(), nullptr, rk.idx_iq.data(), T, 2048, 1024, false);
                        hy41_idx_q_rope<<<dim3(T, 16), 32, 0, rk.stream>>>(rk.idx_iq.data(), rk.d_pos.data(), rk.d_rope_delta.data(), p3, T);
                        launch_bf16(rk.stream, rk.cur.data(), L.idx_hw_w.data(), nullptr, rk.idx_hw.data(), T, 16, kHidden, false);
                        for (int c0 = 0; c0 < T; c0 += dsa_chunk) {
                            const int cc = std::min(dsa_chunk, T - c0);
                            const int cp = pos0 + c0;
                            if (cp + cc <= 2048) continue;
                            if (cc >= 8) {
                                hy41_idx_score_pools_wmma<<<dim3(std::min((active_pools + 31) / 32, 256), (cc + 15) / 16), 64, 0, rk.stream>>>(
                                    rk.idx_iq.data() + size_t(c0) * 2048, rk.idx_hw.data() + size_t(c0) * 16,
                                    pk_p, rk.idx_scores.data(), cc, active_pools, score_stride, rk.d_pos.data(), nullptr, nullptr, nullptr, c0, slot_bt);
                            } else {
                                hy41_idx_score_pools<<<std::min((active_pools + 3) / 4, 256), 128, 0, rk.stream>>>(
                                    rk.idx_iq.data() + size_t(c0) * 2048, rk.idx_hw.data() + size_t(c0) * 16,
                                    pk_p, rk.idx_scores.data(), score_stride, rk.d_pos.data(), cc, nullptr, c0, slot_bt);
                            }
                            hy41_idx_top511<<<cc, 256, 0, rk.stream>>>(
                                rk.idx_scores.data(), rk.idx_top_g.data() + size_t(c0) * 511, score_stride, rk.d_pos.data(), false, c0);
                        }
                        if (has_dfly_) {
                            for (int d = 0; d < kDflyLayers; ++d) {
                                if (kDflyTargetKv[d] == il) {
                                    hip_check(hipMemcpyAsync(
                                        rk.dfly_top_g.data() + size_t(d) * 511,
                                        rk.idx_top_g.data() + size_t(T - 1) * 511,
                                        511 * 4, hipMemcpyDeviceToDevice, rk.stream));
                                    break;
                                }
                            }
                        }
                    }
                }
                if (T >= 32) {
                    hy41_mla_absorb_q_wmma_t64<<<dim3(512 / 64, (T + 63) / 64, NH), 128, 0, rk.stream>>>(
                        rk.q.data(), L.w_ukT.data(), rk.q_abs.data(), T, NH);
                } else {
                    hy41_mla_absorb_q_wmma<<<dim3(512 / 32, (T + 15) / 16, NH), 64, 0, rk.stream>>>(
                        rk.q.data(), L.w_ukT.data(), rk.q_abs.data(), T, NH);
                }
                if (use_dsa) {
                    hy41_mla_attn_fp8_sparse_wmma<<<T, 128, 0, rk.stream>>>(
                        rk.q_abs.data(), rk.q.data(), kv_p, kvs_p, L.sinks.data(),
                        rk.idx_top_g.data(), rk.lat_out.data(), NH, rk.d_pos.data(), slot_bt);
                } else if (T >= 8) {
                    hy41_mla_attn_fp8_wmma<<<dim3((T + 15) / 16, NH), 128, 0, rk.stream>>>(
                        rk.q_abs.data(), rk.q.data(), kv_p, kvs_p, L.sinks.data(),
                        rk.lat_out.data(), T, NH, rk.d_pos.data(), L.cache_cap, L.is_swa, kSwaWindow, mla_bt);
                } else {
                    hy41_mla_attn_fp8<<<dim3(T, NH), 32, 0, rk.stream>>>(
                        rk.q_abs.data(), rk.q.data(), kv_p, kvs_p, L.sinks.data(),
                        rk.lat_out.data(), NH, rk.d_pos.data(), L.cache_cap, L.is_swa, kSwaWindow, mla_bt);
                }
                if (T >= 32) {
                    hy41_mla_v_gate_wmma_t64<<<dim3(256 / 64, (T + 63) / 64, NH), 128, 0, rk.stream>>>(
                        rk.lat_out.data(), L.w_uv.data(), rk.attn_gate.data(), rk.attn_out.data(), T, NH);
                } else {
                    hy41_mla_v_gate_wmma<<<dim3(256 / 16, (T + 15) / 16, NH), 32, 0, rk.stream>>>(
                        rk.lat_out.data(), L.w_uv.data(), rk.attn_gate.data(), rk.attn_out.data(), T, NH);
                }
                if (L.attn_bf16) {
                    launch_bf16(rk.stream, rk.attn_out.data(), L.o_bf16.data(), nullptr, rk.o_part.data(), T, kHidden, QD, false);
                    hy41_f32_to_q8<<<(((T * kHidden) >> 5) + 7) / 8, 256, 0, rk.stream>>>(
                        rk.o_part.data(), rk.p2p_q8[0].data(), rk.p2p_sc[0].data(), T * kHidden);
                } else if (T > 16) {
                    hy41_gemm_mxfp8_wmma<1><<<dim3(kHidden / 128, (T + 63) / 64), 128, 0, rk.stream>>>(
                        rk.attn_out.data(), L.o_w.data(), L.o_s.data(), nullptr, T, kHidden, QD, false,
                        rk.p2p_q8[0].data(), rk.p2p_sc[0].data());
                } else {
                    launch_mxfp8(rk.stream, rk.attn_out.data(), L.o_w.data(), L.o_s.data(), rk.o_part.data(), T, kHidden, QD, false);
                    hy41_f32_to_q8<<<(((T * kHidden) >> 5) + 7) / 8, 256, 0, rk.stream>>>(
                        rk.o_part.data(), rk.p2p_q8[0].data(), rk.p2p_sc[0].data(), T * kHidden);
                }
            }
            p2p_sync(0, T * kHidden, [&](int r, int /*b*/, int /*n*/, const int8_t *qptrs[3], const _Float16 *sptrs[3]) {
                auto &rk = ranks_[r];
                auto &L = rk.layers[il];
                if (T >= 32) {
                    hy41_p2p_sum3_q8_rms_hc_post_pre_fused<<<T, 256, 0, rk.stream>>>(
                        qptrs[0], sptrs[0], qptrs[1], sptrs[1], qptrs[2], sptrs[2],
                        rk.x.data(), L.post_proj_ln.data(), rk.post.data(),
                        L.hc_mlp_fn.data(), L.hc_mlp_sc.data(), L.hc_mlp_b.data(),
                        L.post_attn_ln.data(), rk.cur.data(), kRmsEps, kHcEps, kHcMag);
                } else {
                    hy41_p2p_sum3_q8_rms_hc_post<<<T, 256, 0, rk.stream>>>(
                        qptrs[0], sptrs[0], qptrs[1], sptrs[1], qptrs[2], sptrs[2],
                        rk.x.data(), L.post_proj_ln.data(), rk.post.data(), kRmsEps);
                }
            });

            // MLP
            const bool fuse_next_attn = (T >= 32) && (il + 1 < kLayers) && !is_engram_layer(il + 1);
            if (il == 0) {
                for (int r = 0; r < 3; ++r) {
                    auto &rk = ranks_[r];
                    auto &L = rk.layers[0];
                    hip_check(hipSetDevice(r));
                    if (T < 32) {
                        hy41_hc_pre_mix<<<dim3(8, T), 256, 0, rk.stream>>>(
                            rk.x.data(), L.hc_mlp_fn.data(), L.hc_mlp_sc.data(), L.hc_mlp_b.data(),
                            rk.pre.data(), rk.post.data(), kRmsEps, kHcEps, kHcMag);
                        hy41_hc_pre_apply<<<T, 256, 0, rk.stream>>>(rk.x.data(), rk.pre.data(), L.post_attn_ln.data(), rk.cur.data(), kRmsEps);
                    }
                    launch_bf16(rk.stream, rk.cur.data(), L.d_gate_w.data(), nullptr, rk.mlp_g.data(), T, 4608, kHidden, false);
                    launch_bf16(rk.stream, rk.cur.data(), L.d_up_w.data(), nullptr, rk.mlp_u.data(), T, 4608, kHidden, false);
                    hy41_swiglu_mul<<<((T * 4608 + 3) / 4 + 255) / 256, 256, 0, rk.stream>>>(rk.mlp_g.data(), rk.mlp_u.data(), T * 4608);
                    launch_bf16(rk.stream, rk.mlp_g.data(), L.d_down_w.data(), nullptr, rk.o_part.data(), T, kHidden, 4608, false);
                    hy41_f32_to_q8<<<(((T * kHidden) >> 5) + 7) / 8, 256, 0, rk.stream>>>(
                        rk.o_part.data(), rk.p2p_q8[1].data(), rk.p2p_sc[1].data(), T * kHidden);
                }
                p2p_sync(1, T * kHidden, [&](int r, int /*b*/, int /*n*/, const int8_t *qptrs[3], const _Float16 *sptrs[3]) {
                    auto &rk = ranks_[r];
                    auto &L = rk.layers[0];
                    if (fuse_next_attn) {
                        auto &Ln = rk.layers[1];
                        hy41_p2p_sum3_q8_rms_hc_post_pre_fused<<<T, 256, 0, rk.stream>>>(
                            qptrs[0], sptrs[0], qptrs[1], sptrs[1], qptrs[2], sptrs[2],
                            rk.x.data(), L.post_fc2_ln.data(), rk.post.data(),
                            Ln.hc_attn_fn.data(), Ln.hc_attn_sc.data(), Ln.hc_attn_b.data(),
                            Ln.in_ln.data(), rk.cur.data(), kRmsEps, kHcEps, kHcMag);
                    } else {
                        hy41_p2p_sum3_q8_rms_hc_post<<<T, 256, 0, rk.stream>>>(
                            qptrs[0], sptrs[0], qptrs[1], sptrs[1], qptrs[2], sptrs[2],
                            rk.x.data(), L.post_fc2_ln.data(), rk.post.data(), kRmsEps);
                    }
                });
            } else {
                const int ev_moe = ar_seq++;
                for (int r = 0; r < 3; ++r) {
                    auto &rk = ranks_[r];
                    auto &L = rk.layers[il];
                    hip_check(hipSetDevice(r));
                    if (T < 32) {
                        hy41_hc_pre_mix<<<dim3(8, T), 256, 0, rk.stream>>>(
                            rk.x.data(), L.hc_mlp_fn.data(), L.hc_mlp_sc.data(), L.hc_mlp_b.data(),
                            rk.pre.data(), rk.post.data(), kRmsEps, kHcEps, kHcMag);
                        hy41_hc_pre_apply<<<T, 256, 0, rk.stream>>>(rk.x.data(), rk.pre.data(), L.post_attn_ln.data(), rk.cur.data(), kRmsEps);
                    }
                    launch_bf16(rk.stream, rk.cur.data(), L.router_w.data(), nullptr, rk.r_logits.data(), T, 512, kHidden, false);
                    hy41_moe_router<<<T, 32, 0, rk.stream>>>(rk.r_logits.data(), L.router_b.data(), rk.top_idx.data(), rk.top_w.data(), kRoutedScale);
                    if (T > 16) {
                        hy41_gemm_mxfp8_wmma<2><<<dim3(1536 / 128, (T + 63) / 64), 128, 0, rk.stream>>>(
                            rk.cur.data(), L.r_down_w.data(), L.r_down_s.data(), rk.z.data(), T, 1536, kHidden, false);
                    } else {
                        launch_mxfp8(rk.stream, rk.cur.data(), L.r_down_w.data(), L.r_down_s.data(), rk.z.data(), T, 1536, kHidden, false);
                    }
                    hy41_moe_group_local<<<1, 256, 0, rk.stream>>>(
                        rk.top_idx.data(), T, kExpBegin[r], kExpEnd[r],
                        rk.e_off.data(), rk.e_tok.data(), rk.e_active_ids.data(), rk.e_num_active.data(), true);
                    if (T > 16) {
                        hy41_moe_mxfp4_gate_up_grouped<true><<<dim3(1536 / 64, 256), 128, 0, rk.stream>>>(
                            rk.z.data(), rk.e_off.data(), rk.e_tok.data(), rk.e_active_ids.data(), rk.e_num_active.data(),
                            L.exp_gu_p.data(), L.exp_gu_s.data(), rk.h_mid.data(), kSwigluLimit);
                    } else {
                        hy41_moe_mxfp4_gate_up_grouped<false><<<dim3(1536 / 64, 256), 128, 0, rk.stream>>>(
                            rk.z.data(), rk.e_off.data(), rk.e_tok.data(), rk.e_active_ids.data(), rk.e_num_active.data(),
                            L.exp_gu_p.data(), L.exp_gu_s.data(), rk.h_mid.data(), kSwigluLimit);
                    }
                    hy41_moe_mxfp4_down_grouped<<<dim3(1536 / 64, 256), 128, 0, rk.stream>>>(
                        rk.h_mid.data(), rk.top_w.data(), rk.e_off.data(), rk.e_tok.data(), rk.e_active_ids.data(), rk.e_num_active.data(),
                        L.exp_dn_p.data(), L.exp_dn_s.data(), rk.mlp_g.data());
                    // Publish MoE Q8 partials BEFORE local replicated shared expert to hide inter-rank MoE skew!
                    hy41_moe_reduce_slots_q8<<<dim3(1536 / 256, T), 256, 0, rk.stream>>>(
                        rk.mlp_g.data(), rk.top_idx.data(), kExpBegin[r], kExpEnd[r],
                        rk.p2p_q8[1].data(), rk.p2p_sc[1].data());
                    hip_check(hipEventRecord(rk.ar_done[ev_moe], rk.stream));
                    if (T > 16) {
                        hy41_gemm_mxfp8_wmma_swiglu<<<dim3(1536 / 64, (T + 63) / 64), 128, 0, rk.stream>>>(
                            rk.cur.data(), L.sh_gate_w.data(), L.sh_gate_s.data(),
                            L.sh_up_w.data(), L.sh_up_s.data(), rk.mlp_g.data(), T, 1536, kHidden);
                    } else {
                        launch_mxfp8(rk.stream, rk.cur.data(), L.sh_gate_w.data(), L.sh_gate_s.data(), rk.mlp_g.data(), T, 1536, kHidden, false);
                        launch_mxfp8(rk.stream, rk.cur.data(), L.sh_up_w.data(), L.sh_up_s.data(), rk.mlp_u.data(), T, 1536, kHidden, false);
                        hy41_swiglu_mul<<<((T * 1536 + 3) / 4 + 255) / 256, 256, 0, rk.stream>>>(rk.mlp_g.data(), rk.mlp_u.data(), T * 1536);
                    }
                    launch_mxfp8(rk.stream, rk.mlp_g.data(), L.sh_down_w.data(), L.sh_down_s.data(), rk.sub.data(), T, kHidden, 1536, false);
                }
                {
                    const int8_t *qptrs[3] = {ranks_[0].p2p_q8[1].data(), ranks_[1].p2p_q8[1].data(), ranks_[2].p2p_q8[1].data()};
                    const _Float16 *sptrs[3] = {ranks_[0].p2p_sc[1].data(), ranks_[1].p2p_sc[1].data(), ranks_[2].p2p_sc[1].data()};
                    const int n = T * 1536;
                    for (int r = 0; r < 3; ++r) {
                        auto &rk = ranks_[r];
                        auto &L = rk.layers[il];
                        hip_check(hipSetDevice(r));
                        for (int p = 0; p < 3; ++p)
                            if (p != r) hip_check(hipStreamWaitEvent(rk.stream, ranks_[p].ar_done[ev_moe], 0));
                        hy41_p2p_sum3_q8<<<((n >> 4) + 255) / 256, 256, 0, rk.stream>>>(
                            qptrs[0], sptrs[0], qptrs[1], sptrs[1], qptrs[2], sptrs[2], rk.zout_sum.data(), n);
                        launch_mxfp8(rk.stream, rk.zout_sum.data(), L.r_up_w.data(), L.r_up_s.data(), rk.sub.data(), T, kHidden, 1536, true);
                        if (fuse_next_attn) {
                            auto &Ln = rk.layers[il + 1];
                            hy41_rms_norm_bf16_hc_post_pre_fused<<<T, 256, 0, rk.stream>>>(
                                rk.x.data(), rk.sub.data(), L.combine_ln.data(), rk.post.data(),
                                Ln.hc_attn_fn.data(), Ln.hc_attn_sc.data(), Ln.hc_attn_b.data(),
                                Ln.in_ln.data(), rk.cur.data(), kRmsEps, kHcEps, kHcMag);
                        } else {
                            hy41_rms_norm_bf16_hc_post<<<T, 256, 0, rk.stream>>>(rk.x.data(), rk.sub.data(), L.combine_ln.data(), rk.post.data(), kRmsEps);
                        }
                    }
                }
            }
            attn_pre_done = fuse_next_attn;
        }

        pos_ += T;
        swa_valid_from_ = std::max(swa_valid_from_, pos_ - kSwaCacheCap);
        idx_ring_valid_from_ = std::max(idx_ring_valid_from_, pos_ - 16);
        if (!want_next_token) {
            for (int r = 0; r < 3; ++r) {
                hip_check(hipSetDevice(r));
                hip_check(hipStreamSynchronize(ranks_[r].stream));
            }
            return -1;
        }

        for (int r = 0; r < 3; ++r) {
            auto &rk = ranks_[r];
            hip_check(hipSetDevice(r));
            const float *x_last = rk.x.data() + size_t(T - 1) * 12288;
            hy41_hc_head_norm<<<1, 256, 0, rk.stream>>>(
                x_last, rk.hc_head_fn.data(), rk.hc_head_sc.data(), rk.hc_head_b.data(),
                rk.final_norm.data(), rk.cur.data(), kRmsEps, kHcEps);
            launch_mxfp8(rk.stream, rk.cur.data(), rk.lm_head.data(), rk.lm_head_s.data(), rk.logits.data(), 1, kVocabCount[r], kHidden, false);
            hy41_argmax_local<<<1, 256, 0, rk.stream>>>(rk.logits.data(), kVocabCount[r], kVocabBegin[r], rk.arg_val.data(), rk.arg_idx.data());
        }
        int32_t best_id = 0;
        if (sampling_.is_greedy_nopenalty()) {
            auto *io = ensure_step_io();
            for (int r = 0; r < 3; ++r) {
                hip_check(hipSetDevice(r));
                hip_check(hipMemcpyAsync(&io->rv[r][0], ranks_[r].arg_val.data(), 4, hipMemcpyDeviceToHost, ranks_[r].stream));
                hip_check(hipMemcpyAsync(&io->ri[r][0], ranks_[r].arg_idx.data(), 4, hipMemcpyDeviceToHost, ranks_[r].stream));
            }
            float best_v = -INFINITY;
            int32_t best_r_idx = INT32_MAX;
            for (int r = 0; r < 3; ++r) {
                hip_check(hipSetDevice(r));
                hip_check(hipStreamSynchronize(ranks_[r].stream));
                const float v = io->rv[r][0];
                const int32_t idx = io->ri[r][0];
                if (v > best_v || (v == best_v && idx < best_r_idx)) { best_v = v; best_r_idx = idx; }
            }
            best_id = (best_r_idx == INT32_MAX) ? 0 : best_r_idx;
        } else {
            copy_logits_to_host(1);
            best_id = sample_row(h_logits_.host());
        }
        if (has_dfly_) {
            hip_check(hipSetDevice(0));
            hip_check(hipMemcpyAsync(ranks_[0].h_prev.data(), ranks_[0].cur.data(),
                                     kHidden * sizeof(float), hipMemcpyDeviceToDevice, ranks_[0].stream));
        }
        return best_id;
    }

private:
    void load_rank(const SafetensorsModel &sf, int r) {
        hip_check(hipSetDevice(r));
        auto &rk = ranks_[r];
        rk.arena.dev = r;
        auto st = rk.stream;
        DevBuf<float> d_ablit_r;
        DevBuf<uint16_t> q_stage(r, 4096ULL * kHidden); // 24 MiB temp BF16 staging for load-time MXFP8 quant
        PinnedUploader up(r, st); // destroyed first -> syncs `st` before q_stage / d_ablit_r free
        if (ablit_.enabled) {
            d_ablit_r = DevBuf<float>(r, size_t(kLayers) * kHidden);
            hip_check(hipMemcpy(d_ablit_r.data(), ablit_.dirs.data(),
                                size_t(kLayers) * kHidden * sizeof(float),
                                hipMemcpyHostToDevice));
        }

        auto alloc_mxfp8 = [&](const std::string &name, size_t rows, size_t cols, size_t row_begin,
                               DevBuf<uint8_t> &dst_w, DevBuf<uint8_t> &dst_s,
                               const float *ablit_r = nullptr, float ablit_alpha = 0.0f) {
            dst_w = rk.arena.alloc<uint8_t>(rows * cols);
            dst_s = rk.arena.alloc<uint8_t>(rows * (cols / 32));
            const size_t max_rows = (4096ULL * kHidden) / cols;
            if (ablit_r && ablit_alpha > 0.0f) {
                detail::require(rows <= max_rows && row_begin == 0, "abliteration requires full [3072, cols] matrix in q_stage");
                up.upload_slice(sf, name, 0, rows * cols * 2, q_stage.data());
                hy41_abliterate_bf16_cols<<<(int(cols) + 255) / 256, 256, 0, st>>>(
                    q_stage.data(), int(rows), int(cols), ablit_r, ablit_alpha);
                const size_t n_blk = rows * (cols / 32);
                hy41_quant_bf16_to_mxfp8<<<(n_blk + 7) / 8, 256, 0, st>>>(
                    q_stage.data(), dst_w.data(), dst_s.data(), n_blk);
                return;
            }
            for (size_t r0 = 0; r0 < rows; r0 += max_rows) {
                const size_t rc = std::min(max_rows, rows - r0);
                up.upload_slice(sf, name, (row_begin + r0) * cols * 2, rc * cols * 2, q_stage.data());
                const size_t n_blk = rc * (cols / 32);
                hy41_quant_bf16_to_mxfp8<<<(n_blk + 7) / 8, 256, 0, st>>>(
                    q_stage.data(), dst_w.data() + r0 * cols, dst_s.data() + r0 * (cols / 32), n_blk);
            }
        };

        auto alloc_f32 = [&](const std::string &name, size_t n) {
            auto b = rk.arena.alloc<float>(n);
            up.upload_full(sf, name, b.data(), n * 4);
            return b;
        };
        auto alloc_bf16 = [&](const std::string &name, size_t n) {
            auto b = rk.arena.alloc<uint16_t>(n);
            up.upload_full(sf, name, b.data(), n * 2);
            return b;
        };
        auto alloc_f32_as_bf16 = [&](const std::string &name, size_t n) {
            if (up.scratch.size() < n * 4) up.scratch.resize(n * 4);
            sf.read_all(name, up.scratch.data(), n * 4);
            const float *src = reinterpret_cast<const float *>(up.scratch.data());
            auto b = rk.arena.alloc<uint16_t>(n);
            uint16_t *dst_p = reinterpret_cast<uint16_t *>(up.acquire(n * 2));
            for (size_t i = 0; i < n; ++i) {
                uint32_t u;
                std::memcpy(&u, &src[i], 4);
                dst_p[i] = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            }
            hip_check(hipMemcpyAsync(b.data(), dst_p, n * 2, hipMemcpyHostToDevice, st));
            return b;
        };

        for (int m = 0; m < 4; ++m) {
            const std::string p = "model.layers." + std::to_string(EngramHost::kLayers[m]) + ".engram_layer.";
            auto &eg = rk.engram[m];
            eg.hc_scales = rk.arena.alloc<uint16_t>(4 * kHidden);
            for (int j = 0; j < 4; ++j) {
                up.upload_full(sf, p + "unified_per_hc_scales." + std::to_string(j), eg.hc_scales.data() + j * kHidden, kHidden * 2);
            }
            eg.ln_w = rk.arena.alloc<uint16_t>(16 * 96);
            uint16_t *ln_tmp = reinterpret_cast<uint16_t *>(up.acquire(16 * 96 * 2));
            for (int ch = 0; ch < 16; ++ch)
                sf.read_all(p + "lookup_per_head_norms." + std::to_string(ch) + ".weight", ln_tmp + ch * 96, 96 * 2);
            hip_check(hipMemcpyAsync(eg.ln_w.data(), ln_tmp, 16 * 96 * 2, hipMemcpyHostToDevice, st));

            // 3-way shard the 5 BF16 Engram projections: R0: keys 0-1, R1: keys 2-3, R2: value (frees 108 MiB on GPU 0!)
            const int j_beg = (r == 0) ? 0 : ((r == 1) ? 2 : 4);
            const int n_proj = (r < 2) ? 2 : 1;
            eg.kv_w = rk.arena.alloc<uint16_t>(size_t(n_proj) * kHidden * 1536);
            eg.kv_b = rk.arena.alloc<uint16_t>(size_t(n_proj) * kHidden);
            for (int jl = 0; jl < n_proj; ++jl) {
                const int j = j_beg + jl;
                const std::string wn = (j < 4) ? (p + "key_projs." + std::to_string(j) + ".weight") : (p + "value_proj.weight");
                const std::string bn = (j < 4) ? (p + "key_projs." + std::to_string(j) + ".bias") : (p + "value_proj.bias");
                up.upload_full(sf, wn, eg.kv_w.data() + size_t(jl) * kHidden * 1536, size_t(kHidden) * 1536 * 2);
                up.upload_full(sf, bn, eg.kv_b.data() + size_t(jl) * kHidden, size_t(kHidden) * 2);
            }
            if (r < 2) {
                eg.norm_k = rk.arena.alloc<uint16_t>(2 * kHidden);
                eg.norm_q = rk.arena.alloc<uint16_t>(2 * kHidden);
                for (int jl = 0; jl < 2; ++jl) {
                    const int j = j_beg + jl;
                    up.upload_full(sf, p + "norm_key." + std::to_string(j) + ".weight", eg.norm_k.data() + jl * kHidden, kHidden * 2);
                    up.upload_full(sf, p + "norm_query." + std::to_string(j) + ".weight", eg.norm_q.data() + jl * kHidden, kHidden * 2);
                }
            } else {
                eg.pre_gamma = alloc_bf16(p + "unified_pre_gamma", kHidden);
            }
        }
        if (r == 0) {
            rk.embed_w = PinnedBuf<uint16_t>(r, size_t(kVocab) * kHidden);
            sf.read_all("model.embed_tokens.weight", rk.embed_w.host(), size_t(kVocab) * kHidden * 2);
        }

        rk.hc_head_fn = alloc_f32("model.hc_head.hc_head_fn", 4 * 12288);
        rk.hc_head_sc = alloc_f32("model.hc_head.hc_head_scale", 1);
        rk.hc_head_b  = alloc_f32("model.hc_head.hc_head_base", 4);
        rk.final_norm = alloc_bf16("model.norm.weight", kHidden);
        alloc_mxfp8("lm_head.weight", size_t(kVocabCount[r]), kHidden, size_t(kVocabBegin[r]), rk.lm_head, rk.lm_head_s);

        for (int il = 0; il < kLayers; ++il) {
            const std::string p = "model.layers." + std::to_string(il) + ".";
            auto &L = rk.layers[il];
            L.is_swa = (kSwaPattern[il] != 0);
            L.attn_bf16 = (il == 0);
            const int tot_NH = L.is_swa ? 64 : 32;
            const int h_beg = L.is_swa ? kSwaHBegin[r] : kMlaHBegin[r];
            const int NH = L.is_swa ? kSwaHCount[r] : kMlaHCount[r];
            L.local_NH = NH;
            const int QD = NH * 256;

            L.hc_attn_fn = alloc_f32_as_bf16(p + "hc_attn_layer.hc_pre.hc_fn", 8 * 12288);
            L.hc_attn_sc = alloc_f32(p + "hc_attn_layer.hc_pre.hc_scale", 2);
            L.hc_attn_b  = alloc_f32(p + "hc_attn_layer.hc_pre.hc_base", 8);
            L.hc_mlp_fn  = alloc_f32_as_bf16(p + "hc_mlp_layer.hc_pre.hc_fn", 8 * 12288);
            L.hc_mlp_sc  = alloc_f32(p + "hc_mlp_layer.hc_pre.hc_scale", 2);
            L.hc_mlp_b   = alloc_f32(p + "hc_mlp_layer.hc_pre.hc_base", 8);
            L.in_ln        = alloc_bf16(p + "input_layernorm.weight", kHidden);
            L.post_attn_ln = alloc_bf16(p + "post_attention_layernorm.weight", kHidden);

            alloc_mxfp8(p + "self_attn.q_a_proj.weight", 1024, kHidden, 0, L.q_a_w, L.q_a_s);
            L.q_a_ln       = alloc_bf16(p + "self_attn.q_a_layernorm.weight", 1024);
            alloc_mxfp8(p + "self_attn.kv_a_proj_with_mqa.weight", 576, kHidden, 0, L.kv_a_w, L.kv_a_s);
            L.kv_a_ln      = alloc_bf16(p + "self_attn.kv_a_layernorm.weight", 512);
            L.post_proj_ln = alloc_bf16(p + "self_attn.post_proj_norm.weight", kHidden);

            // Split kv_b_proj [NH, 448, 512] into coalesced transposed w_ukT [NH, 512, 192] + w_uv [NH, 256, 512]
            {
                const size_t raw_bytes = size_t(NH) * 448 * 512 * 2;
                if (up.scratch.size() < raw_bytes) up.scratch.resize(raw_bytes);
                sf.read_slice(p + "self_attn.kv_b_proj.weight", size_t(h_beg) * 448 * 512 * 2,
                              raw_bytes, up.scratch.data());
                const uint16_t *raw = reinterpret_cast<const uint16_t *>(up.scratch.data());
                const size_t uk_n = size_t(NH) * 512 * 192;
                const size_t uv_n = size_t(NH) * 256 * 512;
                L.w_ukT = rk.arena.alloc<uint16_t>(uk_n);
                L.w_uv  = rk.arena.alloc<uint16_t>(uv_n);
                {
                    uint16_t *ukT = reinterpret_cast<uint16_t *>(up.acquire(uk_n * 2));
                    for (int h = 0; h < NH; ++h) {
                        const uint16_t *src = raw + size_t(h) * 448 * 512;
                        uint16_t *dk = ukT + size_t(h) * 512 * 192;
                        for (int c = 0; c < 512; ++c)
                            for (int k = 0; k < 192; ++k) dk[size_t(c) * 192 + k] = src[size_t(k) * 512 + c];
                    }
                    hip_check(hipMemcpyAsync(L.w_ukT.data(), ukT, uk_n * 2, hipMemcpyHostToDevice, st));
                }
                {
                    uint16_t *uv = reinterpret_cast<uint16_t *>(up.acquire(uv_n * 2));
                    for (int h = 0; h < NH; ++h) {
                        const uint16_t *src = raw + size_t(h) * 448 * 512;
                        std::memcpy(uv + size_t(h) * 256 * 512, src + 192 * 512, 256 * 512 * 2);
                    }
                    hip_check(hipMemcpyAsync(L.w_uv.data(), uv, uv_n * 2, hipMemcpyHostToDevice, st));
                }
            }
            L.sinks = rk.arena.alloc<float>(NH);
            up.upload_slice(sf, p + "self_attn.learnable_sink_param", size_t(h_beg) * 4,
                            size_t(NH) * 4, L.sinks.data());

            if (L.attn_bf16) {
                L.q_b_bf16 = rk.arena.alloc<uint16_t>(size_t(QD) * 1024);
                up.upload_slice(sf, p + "self_attn.q_b_proj.weight", size_t(h_beg) * 256 * 1024 * 2,
                                size_t(QD) * 1024 * 2, L.q_b_bf16.data());
                L.gate_bf16 = rk.arena.alloc<uint16_t>(size_t(QD) * kHidden);
                up.upload_slice(sf, p + "self_attn.linear_gate.weight", size_t(h_beg) * 256 * kHidden * 2,
                                size_t(QD) * kHidden * 2, L.gate_bf16.data());
                L.o_bf16 = rk.arena.alloc<uint16_t>(size_t(kHidden) * QD);
                up.upload_col_slice(sf, p + "self_attn.o_proj.weight", kHidden, tot_NH * 256,
                                    h_beg * 256, QD, 2, L.o_bf16.data());
            } else {
                L.q_b_w = rk.arena.alloc<uint8_t>(size_t(QD) * 1024);
                L.q_b_s = rk.arena.alloc<uint8_t>(size_t(QD) * 32);
                up.upload_slice(sf, p + "self_attn.q_b_proj.weight", size_t(h_beg) * 256 * 1024,
                                size_t(QD) * 1024, L.q_b_w.data());
                up.upload_slice(sf, p + "self_attn.q_b_proj.weight_scale", size_t(h_beg) * 256 * 32,
                                size_t(QD) * 32, L.q_b_s.data());

                L.gate_w = rk.arena.alloc<uint8_t>(size_t(QD) * kHidden);
                L.gate_s = rk.arena.alloc<uint8_t>(size_t(QD) * 96);
                up.upload_slice(sf, p + "self_attn.linear_gate.weight", size_t(h_beg) * 256 * kHidden,
                                size_t(QD) * kHidden, L.gate_w.data());
                up.upload_slice(sf, p + "self_attn.linear_gate.weight_scale", size_t(h_beg) * 256 * 96,
                                size_t(QD) * 96, L.gate_s.data());

                L.o_w = rk.arena.alloc<uint8_t>(size_t(kHidden) * QD);
                L.o_s = rk.arena.alloc<uint8_t>(size_t(kHidden) * (QD / 32));
                up.upload_col_slice(sf, p + "self_attn.o_proj.weight", kHidden, tot_NH * 256,
                                    h_beg * 256, QD, 1, L.o_w.data());
                up.upload_col_slice(sf, p + "self_attn.o_proj.weight_scale", kHidden, (tot_NH * 256) / 32,
                                    (h_beg * 256) / 32, QD / 32, 1, L.o_s.data());
                if (ablit_.enabled && ablit_.alpha[il] > 0.0f) {
                    hy41_abliterate_mxfp8_cols<<<QD / 32, 32, 0, st>>>(
                        L.o_w.data(), L.o_s.data(), kHidden, QD,
                        d_ablit_r.data() + size_t(il) * kHidden, ablit_.alpha[il]);
                }
            }

            L.cache_cap = L.is_swa ? kSwaCacheCap : max_ctx_;
            const size_t kv_rows = L.is_swa ? (size_t(vram_slots_) * L.cache_cap) : size_t(L.cache_cap);
            L.kv_cache = rk.arena.alloc<uint8_t>(kv_rows * 576);
            L.kv_scales = rk.arena.alloc<float>(kv_rows * 2);

            if (!L.is_swa) {
                const std::string ip = p + "self_attn.compressed_indexer.";
                L.idx_q_w   = alloc_bf16(ip + "query_projection.weight", 2048 * 1024);
                L.idx_tkp_w = alloc_bf16(ip + "token_key_projection.weight", 128 * kHidden);
                L.idx_tkn_w = alloc_bf16(ip + "token_key_norm.weight", 128);
                L.idx_hw_w  = alloc_bf16(ip + "head_weight_projection.weight", 16 * kHidden);
                L.idx_kv_w  = alloc_f32(ip + "key_value_projection.weight", 128 * 128);
                L.idx_kg_w  = alloc_f32(ip + "key_gate_projection.weight", 128 * 128);
                L.idx_ape   = alloc_f32(ip + "intra_group_ape", 4 * 128);
                L.idx_kn_w  = alloc_f32(ip + "key_norm.weight", 128);
                L.idx_iv_ring = rk.arena.alloc<float>(size_t(vram_slots_) * 16 * 128);
                L.idx_ig_ring = rk.arena.alloc<float>(size_t(vram_slots_) * 16 * 128);
                L.idx_pool_k  = rk.arena.alloc<_Float16>(size_t(max_ctx_ >> 2) * 128);
            }

            if (il == 0) {
                const size_t f_beg = size_t(r) * 4608;
                L.d_gate_w = rk.arena.alloc<uint16_t>(size_t(4608) * kHidden);
                L.d_up_w   = rk.arena.alloc<uint16_t>(size_t(4608) * kHidden);
                L.d_down_w = rk.arena.alloc<uint16_t>(size_t(kHidden) * 4608);
                up.upload_slice(sf, p + "mlp.gate_proj.weight", f_beg * kHidden * 2, 4608ULL * kHidden * 2, L.d_gate_w.data());
                up.upload_slice(sf, p + "mlp.up_proj.weight",   f_beg * kHidden * 2, 4608ULL * kHidden * 2, L.d_up_w.data());
                up.upload_col_slice(sf, p + "mlp.down_proj.weight", kHidden, 13824, f_beg, 4608, 2, L.d_down_w.data());
                L.post_fc2_ln = alloc_bf16(p + "mlp.post_fc2_norm.weight", kHidden);
            } else {
                L.router_w   = alloc_bf16(p + "mlp.gate.weight", 512 * kHidden);
                L.router_b   = alloc_f32(p + "mlp.gate.e_score_correction_bias", 512);
                const float *ab_r = (ablit_.enabled && ablit_.alpha[il] > 0.0f)
                                        ? (d_ablit_r.data() + size_t(il) * kHidden) : nullptr;
                const float ab_a = ablit_.enabled ? ablit_.alpha[il] : 0.0f;
                alloc_mxfp8(p + "mlp.routed_expert_down_proj.weight", 1536, kHidden, 0, L.r_down_w, L.r_down_s);
                alloc_mxfp8(p + "mlp.routed_expert_up_proj.weight", kHidden, 1536, 0, L.r_up_w, L.r_up_s, ab_r, ab_a);
                L.combine_ln = alloc_bf16(p + "mlp.combine_output_norm.weight", kHidden);

                const size_t eb = kExpBegin[r], en = kExpEnd[r] - kExpBegin[r];
                L.exp_gu_p = rk.arena.alloc<uint8_t>(en * 3072ULL * 768);
                L.exp_gu_s = rk.arena.alloc<uint8_t>(en * 3072ULL * 48);
                L.exp_dn_p = rk.arena.alloc<uint8_t>(en * 1536ULL * 768);
                L.exp_dn_s = rk.arena.alloc<uint8_t>(en * 1536ULL * 48);
                up.upload_slice(sf, p + "mlp.experts.gate_up_proj.weight_packed", eb * 3072ULL * 768, en * 3072ULL * 768, L.exp_gu_p.data());
                up.upload_slice(sf, p + "mlp.experts.gate_up_proj.weight_scale",  eb * 3072ULL * 48,  en * 3072ULL * 48,  L.exp_gu_s.data());
                up.upload_slice(sf, p + "mlp.experts.down_proj.weight_packed",    eb * 1536ULL * 768, en * 1536ULL * 768, L.exp_dn_p.data());
                up.upload_slice(sf, p + "mlp.experts.down_proj.weight_scale",     eb * 1536ULL * 48,  en * 1536ULL * 48,  L.exp_dn_s.data());

                alloc_mxfp8(p + "mlp.shared_experts.gate_proj.weight", 1536, kHidden, 0, L.sh_gate_w, L.sh_gate_s);
                alloc_mxfp8(p + "mlp.shared_experts.up_proj.weight",   1536, kHidden, 0, L.sh_up_w,   L.sh_up_s);
                alloc_mxfp8(p + "mlp.shared_experts.down_proj.weight", kHidden, 1536, 0, L.sh_down_w, L.sh_down_s, ab_r, ab_a);
            }
        }

        rk.d_tok_ids    = rk.arena.alloc<int32_t>(kMaxTile);
        rk.d_pos        = rk.arena.alloc<int32_t>(1);
        rk.d_rope_delta = rk.arena.alloc<int32_t>(1);
        rk.d_mla_base   = rk.arena.alloc<int32_t>(1);
        rk.d_swa_base   = rk.arena.alloc<int32_t>(1);
        rk.d_slot_idx   = rk.arena.alloc<int32_t>(1);
        rk.d_blk_tbl    = rk.arena.alloc<int32_t>(4 * kMaxKvBlocks);
        rk.d_pos3       = rk.arena.alloc<int32_t>(size_t(3) * kMaxTile);
        hip_check(hipMemsetAsync(rk.d_rope_delta.data(), 0, 4, st));
        hip_check(hipMemsetAsync(rk.d_mla_base.data(), 0, 4, st));
        hip_check(hipMemsetAsync(rk.d_swa_base.data(), 0, 4, st));
        hip_check(hipMemsetAsync(rk.d_slot_idx.data(), 0, 4, st));
        hip_check(hipMemsetAsync(rk.d_blk_tbl.data(), 0, 4 * kMaxKvBlocks * sizeof(int32_t), st));
        rk.x          = rk.arena.alloc<float>(size_t(kMaxTile) * 12288);
        rk.cur        = rk.arena.alloc<float>(size_t(kMaxTile) * kHidden);
        rk.pre        = rk.arena.alloc<float>(size_t(kMaxTile) * 4);
        rk.post       = rk.arena.alloc<float>(size_t(kMaxTile) * 4);
        rk.sub        = rk.arena.alloc<float>(size_t(kMaxTile) * kHidden);
        rk.r_logits   = rk.arena.alloc<float>(size_t(kMaxTile) * 512);
        rk.top_idx       = rk.arena.alloc<int32_t>(size_t(kMaxTile) * 16);
        rk.e_off         = rk.arena.alloc<int32_t>(180);
        rk.e_tok         = rk.arena.alloc<int32_t>(size_t(kMaxTile) * 16);
        rk.e_active_ids  = rk.arena.alloc<int32_t>(512);
        rk.e_num_active  = rk.arena.alloc<int32_t>(1);
        rk.top_w      = rk.arena.alloc<float>(size_t(kMaxTile) * 16);
        rk.z          = rk.arena.alloc<float>(size_t(kMaxTile) * 1536);
        // 144 MiB aliased scratch arena (Engram, Attention, and MLP/MoE phases are strictly disjoint!)
        {
            const size_t q_abs_b = size_t(kMaxTile) * 22 * 512 * sizeof(float);       // 44 MiB (22 MiB on MLA)
            const size_t lat_b   = size_t(kMaxTile) * 22 * 512 * sizeof(float);       // 44 MiB (22 MiB on MLA)
            const size_t q_b     = size_t(kMaxTile) * 22 * 256 * sizeof(float);       // 22 MiB
            const size_t gate_b  = size_t(kMaxTile) * 22 * 256 * sizeof(float);       // 22 MiB
            const size_t qa_b    = size_t(kMaxTile) * 1024 * sizeof(float);           //  4 MiB
            const size_t qr_b    = size_t(kMaxTile) * 1024 * sizeof(float);           //  4 MiB
            const size_t kva_b   = size_t(kMaxTile) * 576 * sizeof(float);            // 2.25 MiB
            const size_t hmid_b  = size_t(kMaxTile) * 16 * 1536 * sizeof(_Float16);   // 48 MiB
            const size_t mlpg_b  = size_t(kMaxTile) * 4608 * sizeof(float);           // 18 MiB
            const size_t slot_b  = size_t(kMaxTile) * 16 * 1536 * sizeof(float);      // 96 MiB (all T*16 slots)
            const size_t mlp_off = (hmid_b + 4095) & ~size_t(4095);
            const size_t attn_tail_b = q_abs_b + lat_b + q_b + gate_b + qa_b + qr_b + kva_b; // 142.25 MiB
            const size_t pool_b  = std::max<size_t>(attn_tail_b, mlp_off + std::max<size_t>(2 * mlpg_b, slot_b));
            rk.scratch_pool = rk.arena.alloc<uint8_t>(pool_b);
            uint8_t *base = rk.scratch_pool.data();
            // Attention primary (0..88 MiB) & tail (88..142.25 MiB)
            rk.q_abs.ptr    = reinterpret_cast<float *>(base);
            rk.lat_out.ptr  = reinterpret_cast<float *>(base + q_abs_b);
            size_t tail = q_abs_b + lat_b;
            rk.q          = DevBuf<float>::view(r, reinterpret_cast<float *>(base + tail), size_t(kMaxTile) * 22 * 256); tail += q_b;
            rk.attn_gate  = DevBuf<float>::view(r, reinterpret_cast<float *>(base + tail), size_t(kMaxTile) * 22 * 256); tail += gate_b;
            rk.qa         = DevBuf<float>::view(r, reinterpret_cast<float *>(base + tail), size_t(kMaxTile) * 1024);     tail += qa_b;
            rk.qr         = DevBuf<float>::view(r, reinterpret_cast<float *>(base + tail), size_t(kMaxTile) * 1024);     tail += qr_b;
            rk.kva        = DevBuf<float>::view(r, reinterpret_cast<float *>(base + tail), size_t(kMaxTile) * 576);
            rk.attn_out.ptr = rk.q.data(); // q is dead after mla_attn, before mla_v_gate!
            // Post-v_gate o_part (12 MiB) aliases q_abs (dead after mla_attn)
            rk.o_part     = DevBuf<float>::view(r, reinterpret_cast<float *>(base), size_t(kMaxTile) * kHidden);
            // Decode/verify split-KV accumulator (5.5 MiB, T<=6 only) aliases unused SWA lat_out tail (80..85.5 MiB)
            rk.attn_part_acc = DevBuf<float>::view(r, reinterpret_cast<float *>(base + (80ULL << 20)), size_t(kDflyBlock) * 22 * 16 * 512);
            // MLA indexer buffers (strictly MLA-only where lat_out uses 44..66 MiB; idx_scores/iq dead before mla_attn!)
            const size_t idx_scores_n = size_t(64) * (max_ctx_ >> 2);
            if (idx_scores_n * sizeof(float) <= (16ULL << 20)) {
                rk.idx_scores = DevBuf<float>::view(r, reinterpret_cast<float *>(base + (44ULL << 20)), idx_scores_n);
            } else {
                rk.idx_scores = rk.arena.alloc<float>(idx_scores_n);
            }
            rk.idx_iq     = DevBuf<float>::view(r, reinterpret_cast<float *>(base + (68ULL << 20)), size_t(kMaxTile) * 2048);
            rk.idx_top_g  = DevBuf<int32_t>::view(r, reinterpret_cast<int32_t *>(base + (76ULL << 20)), size_t(kMaxTile) * 511);
            // Engram scratch views on all 3 ranks (24 + 6 = 30 MiB, strictly before Attention, 0 MiB extra VRAM!)
            rk.eng_kv = DevBuf<float>::view(r, reinterpret_cast<float *>(base), size_t(kMaxTile) * 2 * kHidden);
            rk.eng_r  = DevBuf<float>::view(r, reinterpret_cast<float *>(base + (24ULL << 20)), size_t(kMaxTile) * 1536);
            // MLP / MoE views (0..48 MiB h_mid, 48..144 MiB slot_out / mlp_g+u)
            rk.h_mid.ptr    = reinterpret_cast<_Float16 *>(base);
            rk.mlp_g.ptr    = reinterpret_cast<float *>(base + mlp_off);
            rk.mlp_u.ptr    = reinterpret_cast<float *>(base + mlp_off + mlpg_b);
        }
        rk.h_mid_dec     = rk.arena.alloc<float>(size_t(kDflyBlock) * 16 * 1536);
        rk.zout_sum      = rk.arena.alloc<float>(size_t(kMaxTile) * 1536);
        rk.attn_part_m   = rk.arena.alloc<float>(size_t(kDflyBlock) * 22 * 16);
        rk.attn_part_l   = rk.arena.alloc<float>(size_t(kDflyBlock) * 22 * 16);
        rk.p2p_buf[0]    = rk.arena.alloc<_Float16>(size_t(kDflyBlock) * kHidden);
        rk.p2p_buf[1]    = rk.arena.alloc<_Float16>(size_t(kDflyBlock) * 4608);
        rk.p2p_q8[0]     = rk.arena.alloc<int8_t>(size_t(kMaxTile) * kHidden);
        rk.p2p_sc[0]     = rk.arena.alloc<_Float16>(size_t(kMaxTile) * (kHidden / 32));
        rk.p2p_q8[1]       = rk.arena.alloc<int8_t>(size_t(kMaxTile) * kHidden);
        rk.p2p_sc[1]       = rk.arena.alloc<_Float16>(size_t(kMaxTile) * (kHidden / 32));
        rk.p2p_bcast       = rk.arena.alloc<uint8_t>(size_t(kMaxTile) * (kHidden * sizeof(uint16_t) + 4 * sizeof(float)));
        if (r == 0) {
            rk.eng_raw = rk.arena.alloc<uint16_t>(size_t(std::max(4 * kDflyBlock, kMaxTile)) * 16 * 96);
            rk.eng_val = rk.arena.alloc<uint8_t>(std::max(4 * kDflyBlock, kMaxTile));
        }
        rk.logits     = rk.arena.alloc<float>(size_t(kDflyBlock) * kVocabCount[r]);
        rk.arg_val    = rk.arena.alloc<float>(kDflyBlock);
        rk.arg_idx    = rk.arena.alloc<int32_t>(kDflyBlock);
        rk.top_ch_val  = rk.arena.alloc<float>(size_t(kDflyBlock) * kTopChunks * kTopMaxK);
        rk.top_ch_idx  = rk.arena.alloc<int32_t>(size_t(kDflyBlock) * kTopChunks * kTopMaxK);
        rk.ver_best_id = rk.arena.alloc<int32_t>(kDflyBlock);
        rk.idx_ikp       = rk.arena.alloc<float>(size_t(kMaxTile) * 128);
        rk.idx_iv_tile   = rk.arena.alloc<float>(size_t(kMaxTile) * 128);
        rk.idx_ig_tile   = rk.arena.alloc<float>(size_t(kMaxTile) * 128);
        rk.idx_hw        = rk.arena.alloc<float>(size_t(kMaxTile) * 16);

        // Load TP=3 sharded DFly 2.1 weights (~450 MiB/GPU!) if present in safetensors
        if (has_dfly_) {
            const std::string pf = "model.dfly_layers.";
            if (r == 0) {
                rk.dfly_enorm = alloc_bf16(pf + "mtp_fusion.enorm.weight", kHidden);
                rk.dfly_hnorm = alloc_bf16(pf + "mtp_fusion.hnorm.weight", kHidden);
                rk.dfly_eh_w  = alloc_bf16(pf + "mtp_fusion.eh_proj.weight", size_t(kHidden) * 2 * kHidden);
                rk.dfly_g0    = alloc_bf16(pf + "mtp_fusion.gate", kHidden);
                rk.dfly_g1    = alloc_bf16(pf + "mtp_fusion.gate1", kHidden);
                rk.dfly_g2    = alloc_bf16(pf + "mtp_fusion.gate2", kHidden);
                rk.dfly_conf_w = alloc_bf16(pf + "confidence_head.proj.weight", kHidden + 128);
                rk.dfly_conf_b = alloc_bf16(pf + "confidence_head.proj.bias", 1);
                rk.h_prev      = rk.arena.alloc<float>(kHidden);
                rk.slot_h_prev = rk.arena.alloc<float>(size_t(vram_slots_) * kHidden);
                hip_check(hipMemsetAsync(rk.slot_h_prev.data(), 0, size_t(vram_slots_) * kHidden * sizeof(float), st));
                rk.dfly_conf   = rk.arena.alloc<float>(kDflyK);
            }
            // TP=3 sharded logit_correction.{gate,up,down}_proj (1024 hidden/GPU) -> eliminates GPU 0 serial stall!
            rk.dfly_lc_hnorm   = alloc_bf16(pf + "logit_correction.hidden_norm.weight", kHidden);
            rk.dfly_lc_enorm   = alloc_bf16(pf + "logit_correction.embed_norm.weight", kHidden);
            rk.dfly_lc_slot_sc = alloc_bf16(pf + "logit_correction.slot_scale", kDflyK);
            {
                const size_t lc_rows = kHidden / 3; // 1024
                const size_t lc_beg = size_t(r) * lc_rows;
                rk.dfly_lc_g_p = rk.arena.alloc<uint8_t>(lc_rows * kHidden);
                rk.dfly_lc_g_s = rk.arena.alloc<uint8_t>(lc_rows * 192);
                rk.dfly_lc_u_p = rk.arena.alloc<uint8_t>(lc_rows * kHidden);
                rk.dfly_lc_u_s = rk.arena.alloc<uint8_t>(lc_rows * 192);
                up.upload_slice(sf, pf + "logit_correction.gate_proj.weight_packed", lc_beg * kHidden, lc_rows * kHidden, rk.dfly_lc_g_p.data());
                up.upload_slice(sf, pf + "logit_correction.gate_proj.weight_scale",  lc_beg * 192,     lc_rows * 192,     rk.dfly_lc_g_s.data());
                up.upload_slice(sf, pf + "logit_correction.up_proj.weight_packed",   lc_beg * kHidden, lc_rows * kHidden, rk.dfly_lc_u_p.data());
                up.upload_slice(sf, pf + "logit_correction.up_proj.weight_scale",    lc_beg * 192,     lc_rows * 192,     rk.dfly_lc_u_s.data());

                rk.dfly_lc_d_p = rk.arena.alloc<uint8_t>(size_t(128) * (lc_rows / 2));
                rk.dfly_lc_d_s = rk.arena.alloc<uint8_t>(size_t(128) * (lc_rows / 32));
                up.upload_col_slice(sf, pf + "logit_correction.down_proj.weight_packed", 128, 1536, lc_beg / 2,  lc_rows / 2,  1, rk.dfly_lc_d_p.data());
                up.upload_col_slice(sf, pf + "logit_correction.down_proj.weight_scale",  128, 96,   lc_beg / 32, lc_rows / 32, 1, rk.dfly_lc_d_s.data());
            }
            rk.dfly_hcin    = rk.arena.alloc<float>(4 * 2 * kHidden);
            rk.dfly_g       = rk.arena.alloc<float>(4 * kHidden); // GPU 0 uses 4*3072 for batched mtp_fusion, all GPUs use 4*1024 for LC
            rk.dfly_lc_part = rk.arena.alloc<float>(4 * 128);
            rk.dfly_lc      = rk.arena.alloc<float>(4 * 128);
            rk.dfly_chain   = rk.arena.alloc<int32_t>(kDflyBlock);
            rk.dfly_final_norm = alloc_bf16(pf + "final_norm.weight", kHidden);
            rk.dfly_lm_w = rk.arena.alloc<uint8_t>(size_t(kVocabCount[r]) * kHidden);
            rk.dfly_lm_s = rk.arena.alloc<uint8_t>(size_t(kVocabCount[r]) * (kHidden / 32));
            up.upload_slice(sf, pf + "lm_head.weight", size_t(kVocabBegin[r]) * kHidden,
                            size_t(kVocabCount[r]) * kHidden, rk.dfly_lm_w.data());
            up.upload_slice(sf, pf + "lm_head.weight_scale", size_t(kVocabBegin[r]) * (kHidden / 32),
                            size_t(kVocabCount[r]) * (kHidden / 32), rk.dfly_lm_s.data());

            rk.dfly_lc_o_p = rk.arena.alloc<uint8_t>(size_t(kVocabCount[r]) * 64);
            rk.dfly_lc_o_s = rk.arena.alloc<uint8_t>(size_t(kVocabCount[r]) * 4);
            up.upload_slice(sf, pf + "logit_correction.out_proj.weight_packed", size_t(kVocabBegin[r]) * 64,
                            size_t(kVocabCount[r]) * 64, rk.dfly_lc_o_p.data());
            up.upload_slice(sf, pf + "logit_correction.out_proj.weight_scale", size_t(kVocabBegin[r]) * 4,
                            size_t(kVocabCount[r]) * 4, rk.dfly_lc_o_s.data());

            for (int d = 0; d < kDflyLayers; ++d) {
                const std::string p = pf + std::to_string(d) + ".";
                auto &DL = rk.dfly_layers[d];
                const int h_beg = kMlaHBegin[r], NH = kMlaHCount[r], QD = NH * 256;
                DL.local_NH = NH;
                DL.in_ln        = alloc_bf16(p + "input_layernorm.weight", kHidden);
                DL.post_attn_ln = alloc_bf16(p + "post_attention_layernorm.weight", kHidden);
                DL.q_a_w        = alloc_bf16(p + "self_attn.q_a_proj.weight", 1024 * kHidden);
                DL.q_a_ln       = alloc_bf16(p + "self_attn.q_a_layernorm.weight", 1024);
                DL.kv_a_w       = alloc_bf16(p + "self_attn.kv_a_proj_with_mqa.weight", 576 * kHidden);
                DL.kv_a_ln      = alloc_bf16(p + "self_attn.kv_a_layernorm.weight", 512);
                DL.post_proj_ln = alloc_bf16(p + "self_attn.post_proj_norm.weight", kHidden);

                {
                    const size_t raw_bytes = size_t(NH) * 448 * 512 * 2;
                    if (up.scratch.size() < raw_bytes) up.scratch.resize(raw_bytes);
                    sf.read_slice(p + "self_attn.kv_b_proj.weight", size_t(h_beg) * 448 * 512 * 2, raw_bytes, up.scratch.data());
                    const uint16_t *raw = reinterpret_cast<const uint16_t *>(up.scratch.data());
                    const size_t uk_n = size_t(NH) * 512 * 192;
                    const size_t uv_n = size_t(NH) * 256 * 512;
                    DL.w_ukT = rk.arena.alloc<uint16_t>(uk_n);
                    DL.w_uv  = rk.arena.alloc<uint16_t>(uv_n);
                    {
                        uint16_t *ukT = reinterpret_cast<uint16_t *>(up.acquire(uk_n * 2));
                        for (int h = 0; h < NH; ++h) {
                            const uint16_t *src = raw + size_t(h) * 448 * 512;
                            uint16_t *dk = ukT + size_t(h) * 512 * 192;
                            for (int k = 0; k < 192; ++k)
                                for (int c = 0; c < 512; ++c) dk[size_t(c) * 192 + k] = src[size_t(k) * 512 + c];
                        }
                        hip_check(hipMemcpyAsync(DL.w_ukT.data(), ukT, uk_n * 2, hipMemcpyHostToDevice, st));
                    }
                    {
                        uint16_t *uv = reinterpret_cast<uint16_t *>(up.acquire(uv_n * 2));
                        for (int h = 0; h < NH; ++h) {
                            const uint16_t *src = raw + size_t(h) * 448 * 512;
                            std::memcpy(uv + size_t(h) * 256 * 512, src + 192 * 512, 256 * 512 * 2);
                        }
                        hip_check(hipMemcpyAsync(DL.w_uv.data(), uv, uv_n * 2, hipMemcpyHostToDevice, st));
                    }
                }
                {
                    uint16_t sb[32];
                    sf.read_slice(p + "self_attn.learnable_sink_param", size_t(h_beg) * 2, size_t(NH) * 2, sb);
                    float *sf32 = reinterpret_cast<float *>(up.acquire(size_t(NH) * 4));
                    for (int h = 0; h < NH; ++h) {
                        uint32_t u = uint32_t(sb[h]) << 16;
                        std::memcpy(&sf32[h], &u, 4);
                    }
                    DL.sinks = rk.arena.alloc<float>(NH);
                    hip_check(hipMemcpyAsync(DL.sinks.data(), sf32, size_t(NH) * 4, hipMemcpyHostToDevice, st));
                }

                DL.q_b_w = rk.arena.alloc<uint8_t>(size_t(QD) * 1024);
                DL.q_b_s = rk.arena.alloc<uint8_t>(size_t(QD) * 32);
                up.upload_slice(sf, p + "self_attn.q_b_proj.weight", size_t(h_beg) * 256 * 1024, size_t(QD) * 1024, DL.q_b_w.data());
                up.upload_slice(sf, p + "self_attn.q_b_proj.weight_scale", size_t(h_beg) * 256 * 32, size_t(QD) * 32, DL.q_b_s.data());

                DL.gate_w = rk.arena.alloc<uint8_t>(size_t(QD) * kHidden);
                DL.gate_s = rk.arena.alloc<uint8_t>(size_t(QD) * 96);
                up.upload_slice(sf, p + "self_attn.linear_gate.weight", size_t(h_beg) * 256 * kHidden, size_t(QD) * kHidden, DL.gate_w.data());
                up.upload_slice(sf, p + "self_attn.linear_gate.weight_scale", size_t(h_beg) * 256 * 96, size_t(QD) * 96, DL.gate_s.data());

                DL.o_w = rk.arena.alloc<uint8_t>(size_t(kHidden) * QD);
                DL.o_s = rk.arena.alloc<uint8_t>(size_t(kHidden) * (QD / 32));
                up.upload_col_slice(sf, p + "self_attn.o_proj.weight", kHidden, 8192, h_beg * 256, QD, 1, DL.o_w.data());
                up.upload_col_slice(sf, p + "self_attn.o_proj.weight_scale", kHidden, 256, (h_beg * 256) / 32, QD / 32, 1, DL.o_s.data());

                const size_t mb = size_t(r) * 3072;
                DL.mlp_g_w = rk.arena.alloc<uint8_t>(3072ULL * kHidden);
                DL.mlp_g_s = rk.arena.alloc<uint8_t>(3072ULL * 96);
                up.upload_slice(sf, p + "mlp.gate_proj.weight", mb * kHidden, 3072ULL * kHidden, DL.mlp_g_w.data());
                up.upload_slice(sf, p + "mlp.gate_proj.weight_scale", mb * 96, 3072ULL * 96, DL.mlp_g_s.data());

                DL.mlp_u_w = rk.arena.alloc<uint8_t>(3072ULL * kHidden);
                DL.mlp_u_s = rk.arena.alloc<uint8_t>(3072ULL * 96);
                up.upload_slice(sf, p + "mlp.up_proj.weight", mb * kHidden, 3072ULL * kHidden, DL.mlp_u_w.data());
                up.upload_slice(sf, p + "mlp.up_proj.weight_scale", mb * 96, 3072ULL * 96, DL.mlp_u_s.data());

                DL.mlp_d_w = rk.arena.alloc<uint8_t>(size_t(kHidden) * 3072);
                DL.mlp_d_s = rk.arena.alloc<uint8_t>(size_t(kHidden) * 96);
                up.upload_col_slice(sf, p + "mlp.down_proj.weight", kHidden, 9216, mb, 3072, 1, DL.mlp_d_w.data());
                up.upload_col_slice(sf, p + "mlp.down_proj.weight_scale", kHidden, 288, mb / 32, 96, 1, DL.mlp_d_s.data());
            }

            rk.dfly_H           = rk.arena.alloc<float>(size_t(kDflyK) * kHidden);
            rk.dfly_Hf          = rk.arena.alloc<float>(size_t(kDflyK) * kHidden);
            rk.dfly_base_logits = rk.arena.alloc<float>(size_t(kDflyK) * kVocabCount[r]);
            rk.dfly_slot_logits = rk.arena.alloc<float>(4 * 4096);
            rk.dfly_arg_val     = rk.arena.alloc<float>(4);
            rk.dfly_arg_idx     = rk.arena.alloc<int32_t>(4);
            rk.dfly_top_g       = rk.arena.alloc<int32_t>(size_t(kDflyLayers) * 511);
            rk.slot_dfly_top_g  = rk.arena.alloc<int32_t>(size_t(vram_slots_) * kDflyLayers * 511);
            rk.dfly_top_g_ver   = rk.arena.alloc<int32_t>(size_t(kDflyLayers) * kDflyBlock * 511);
            {
                std::vector<int32_t> init_tg(size_t(kDflyLayers) * 511);
                for (int d = 0; d < kDflyLayers; ++d)
                    for (int i = 0; i < 511; ++i) init_tg[size_t(d) * 511 + i] = i;
                if (r == 0) init_dfly_top_g_ = init_tg;
                up.upload_host(init_tg.data(), rk.dfly_top_g.data(), init_tg.size() * 4);
                for (int s = 0; s < vram_slots_; ++s) {
                    up.upload_host(init_tg.data(), rk.slot_dfly_top_g.data() + size_t(s) * kDflyLayers * 511, init_tg.size() * 4);
                }
            }
        }
        up.finish();
    }
};

} // namespace engine::hy41
