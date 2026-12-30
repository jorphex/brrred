#pragma once

#include "weights.hpp"

#include <cmath>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::nemochonk::hip {

constexpr int max_lora_rank = 128;

struct LoraPair {
    int in_dim = 0, out_dim = 0, rank = 0;
    float scale = 1.f;
    bool think_only = false;
    engine::hip::Buffer<float> a; // [rank, in_dim]
    engine::hip::Buffer<float> b; // [out_dim, rank]

    LoraPair(int in_d, int out_d, int r, float sc, bool to = false)
        : in_dim(in_d), out_dim(out_d), rank(r), scale(sc), think_only(to),
          a(size_t(r) * in_d), b(size_t(out_d) * r) {}
};

using LoraStack = std::vector<std::unique_ptr<LoraPair>>;

struct LoraSpec {
    std::string path;
    float scale = 1.f;
};

static inline std::vector<LoraSpec> parse_lora_specs(const std::string &paths_csv, float default_scale = 1.f,
                                                     const std::string &scales_csv = "") {
    std::vector<std::string> paths, scales;
    auto split_csv = [](const std::string &s, std::vector<std::string> &out) {
        size_t pos = 0;
        while (pos < s.size()) {
            size_t comma = s.find(',', pos);
            std::string part = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
            if (!part.empty()) out.push_back(std::move(part));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    };
    split_csv(paths_csv, paths);
    split_csv(scales_csv, scales);
    std::vector<LoraSpec> out;
    out.reserve(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        float sc = default_scale;
        if (i < scales.size()) sc = std::stof(scales[i]);
        else if (!scales.empty()) sc = std::stof(scales[0]);
        out.push_back({paths[i], sc});
    }
    return out;
}

// GGUF v3 LoRA adapter loader (supports F16 and F32 lora_a / lora_b pairs).
class LoraAdapter {
    Weights w;
    float alpha = -1.f;
    float user_scale = 1.f;
    bool think_only = false;
    std::set<std::string> matched;

public:
    LoraAdapter(const std::string &path, float scale = 1.f) : w(path), user_scale(scale) {
        if (!std::isfinite(user_scale)) throw std::runtime_error("Invalid LoRA scale");
        const std::string gtype = w.get_str("general.type");
        const std::string atype = w.get_str("adapter.type");
        if (!gtype.empty() && gtype != "adapter")
            throw std::runtime_error("Expected GGUF general.type=adapter, got: " + gtype);
        if (!atype.empty() && atype != "lora")
            throw std::runtime_error("Expected GGUF adapter.type=lora, got: " + atype);
        const std::string arch = w.get_str("general.architecture");
        if (!arch.empty() && arch != "nemochonk")
            throw std::runtime_error("LoRA architecture mismatch (expected nemochonk): " + arch);
        alpha = w.get_f32("adapter.lora.alpha", -1.f);
        think_only = w.get_bool("adapter.lora.think_only", false);
    }

    bool is_think_only() const { return think_only; }

    // Load and optionally slice a (lora_a, lora_b) pair for base tensor `base` (e.g. "blk.8.attn_output.weight").
    // GGUF dims: lora_a = [in_full, rank], lora_b = [rank, out_full] -> row-major A[rank, in_full], B[out_full, rank].
    std::unique_ptr<LoraPair> load_pair(const engine::hip::Stream &s, const std::string &base,
                                        int in_full, int out_full,
                                        int in_off = 0, int in_len = 0,
                                        int out_off = 0, int out_len = 0) {
        const std::string na = base + ".lora_a";
        const std::string nb = base + ".lora_b";
        const bool has_a = w.has(na), has_b = w.has(nb);
        if (!has_a && !has_b) return nullptr;
        if (has_a != has_b) throw std::runtime_error("Incomplete LoRA pair for " + base);

        if (in_len == 0) in_len = in_full;
        if (out_len == 0) out_len = out_full;

        std::vector<float> fa, fb;
        std::vector<uint64_t> da, db;
        w.read_f32_tensor(na, fa, da);
        w.read_f32_tensor(nb, fb, db);
        if (da.size() < 2 || db.size() < 2)
            throw std::runtime_error("Invalid LoRA tensor rank for " + base);
        const int a_in = int(da[0]), rank = int(da[1]);
        const int b_r = int(db[0]), b_out = int(db[1]);
        if (a_in != in_full || b_out != out_full || b_r != rank || rank < 1 || rank > max_lora_rank)
            throw std::runtime_error("LoRA shape mismatch for " + base);

        std::vector<float> sa(size_t(rank) * in_len);
        for (int r = 0; r < rank; ++r) {
            std::memcpy(sa.data() + size_t(r) * in_len,
                        fa.data() + size_t(r) * in_full + in_off,
                        size_t(in_len) * sizeof(float));
        }
        std::vector<float> sb(size_t(out_len) * rank);
        std::memcpy(sb.data(), fb.data() + size_t(out_off) * rank, size_t(out_len) * rank * sizeof(float));

        const float eff_alpha = alpha > 0.f ? alpha : float(rank);
        const float sc = (eff_alpha / float(rank)) * user_scale;
        auto pair = std::make_unique<LoraPair>(in_len, out_len, rank, sc, think_only);
        pair->a.upload(s, sa.data(), sa.size());
        pair->b.upload(s, sb.data(), sb.size());
        s.sync();
        matched.insert(base);
        return pair;
    }

    int site_count() const { return int(matched.size()); }
    const std::set<std::string> &matched_names() const { return matched; }

    void verify_matched_set(const std::set<std::string> &all_matched) const {
        for (const auto &name : w.tensor_names()) {
            const std::string suf = ".lora_a";
            if (name.size() > suf.size() && name.compare(name.size() - suf.size(), suf.size(), suf) == 0) {
                const std::string base = name.substr(0, name.size() - suf.size());
                if (!all_matched.count(base))
                    throw std::runtime_error("Unsupported LoRA target tensor: " + base);
            }
        }
    }
};

static inline void apply_lora(hipStream_t s, const LoraPair *lora, const Activation *x_q,
                              float *mid, float *out, int n, const float *gate = nullptr) {
    if (!lora) return;
    const float *g = lora->think_only ? gate : nullptr;
    lora_a_q8<<<dim3(lora->rank, n), 256, 0, s>>>(x_q, lora->a.data(), mid, lora->in_dim, lora->rank);
    engine::hip::check(hipGetLastError());
    lora_b_add<<<dim3((lora->out_dim + 255) / 256, n), 256, 0, s>>>(
        mid, lora->b.data(), out, lora->out_dim, lora->rank, lora->scale, g);
    engine::hip::check(hipGetLastError());
}

class LoraSet {
    std::vector<std::unique_ptr<LoraAdapter>> adapters_;
    bool any_think_only_ = false;

public:
    explicit LoraSet(const std::vector<LoraSpec> &specs) {
        adapters_.reserve(specs.size());
        for (const auto &sp : specs) {
            auto a = std::make_unique<LoraAdapter>(sp.path, sp.scale);
            any_think_only_ |= a->is_think_only();
            adapters_.push_back(std::move(a));
        }
    }

    bool empty() const { return adapters_.empty(); }
    size_t size() const { return adapters_.size(); }
    bool any_think_only() const { return any_think_only_; }

    LoraStack load_stack(const engine::hip::Stream &s, const std::string &base,
                         int in_full, int out_full,
                         int in_off = 0, int in_len = 0,
                         int out_off = 0, int out_len = 0) {
        LoraStack st;
        for (auto &a : adapters_) {
            if (auto p = a->load_pair(s, base, in_full, out_full, in_off, in_len, out_off, out_len)) {
                st.push_back(std::move(p));
            }
        }
        return st;
    }

    std::vector<std::set<std::string>> matched_per_adapter() const {
        std::vector<std::set<std::string>> out;
        out.reserve(adapters_.size());
        for (const auto &a : adapters_) out.push_back(a->matched_names());
        return out;
    }

    void verify_matched_sets(const std::vector<std::set<std::string>> &all_matched) const {
        for (size_t i = 0; i < adapters_.size(); ++i) {
            adapters_[i]->verify_matched_set(all_matched[i]);
        }
    }
};

static inline void apply_lora_stack(hipStream_t s, const LoraStack &stack, const Activation *x_q,
                                    float *mid, float *out, int n, const float *gate = nullptr) {
    for (const auto &p : stack) apply_lora(s, p.get(), x_q, mid, out, n, gate);
}

} // namespace engine::nemochonk::hip
