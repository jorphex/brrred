#pragma once

#include "q4.hpp"
#include "hip/runtime.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::glimmer {

constexpr int max_lora_rank = 128;
constexpr int fused_lora_max_rank = 16;

struct LoraPair {
    int in_dim = 0, out_dim = 0, rank = 0;
    float scale = 1.f;
    hip::Buffer<float> a; // [rank, in_dim] (or [vocab, rank] for token_embd)
    hip::Buffer<float> b; // [rank, out_dim] (transposed for coalesced reads)

    LoraPair(int in_d, int out_d, int r, float sc)
        : in_dim(in_d), out_dim(out_d), rank(r), scale(sc),
          a(size_t(r) * in_d), b(size_t(out_d) * r) {}
};

// Self-contained GGUF v3 LoRA adapter reader (supports F32, F16, and BF16 lora_a / lora_b pairs).
class LoraAdapter {
    struct Entry {
        std::vector<uint64_t> dims;
        uint32_t kind = 0;
        uint64_t offset = 0;
    };
    std::string path_;
    uint64_t data_base_ = 0;
    float alpha_ = -1.f;
    float user_scale_ = 1.f;
    std::map<std::string, Entry> entries_;
    std::set<std::string> matched_;

    static float f16_to_f32(uint16_t h) {
        const uint32_t s = uint32_t(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1fu;
        uint32_t m = h & 0x3ffu;
        uint32_t u = 0;
        if (e == 0) {
            if (m == 0) {
                u = s;
            } else {
                e = 127 - 14;
                while ((m & 0x400u) == 0) { m <<= 1; --e; }
                m &= 0x3ffu;
                u = s | (e << 23) | (m << 13);
            }
        } else if (e == 31) {
            u = s | 0x7f800000u | (m << 13);
        } else {
            u = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
        float out = 0.f;
        std::memcpy(&out, &u, sizeof(out));
        return out;
    }

    static float bf16_to_f32(uint16_t b) {
        const uint32_t u = uint32_t(b) << 16;
        float out = 0.f;
        std::memcpy(&out, &u, sizeof(out));
        return out;
    }

    static void read_exact(std::ifstream &f, void *dst, size_t n) {
        f.read(reinterpret_cast<char *>(dst), std::streamsize(n));
        if (!f) throw std::runtime_error("Truncated Glimmer LoRA GGUF");
    }

    static uint32_t read_u32(std::ifstream &f) { uint32_t v = 0; read_exact(f, &v, 4); return v; }
    static uint64_t read_u64(std::ifstream &f) { uint64_t v = 0; read_exact(f, &v, 8); return v; }
    static float read_f32(std::ifstream &f) { float v = 0.f; read_exact(f, &v, 4); return v; }
    static std::string read_str(std::ifstream &f) {
        const uint64_t n = read_u64(f);
        if (n > (1u << 20)) throw std::runtime_error("Oversized GGUF string in Glimmer LoRA");
        std::string s(size_t(n), '\0');
        if (n) read_exact(f, s.data(), size_t(n));
        return s;
    }

    static void skip_val(std::ifstream &f, uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: f.seekg(1, std::ios::cur); break;
            case 2: case 3: f.seekg(2, std::ios::cur); break;
            case 4: case 5: case 6: f.seekg(4, std::ios::cur); break;
            case 8: (void)read_str(f); break;
            case 9: {
                const uint32_t et = read_u32(f);
                const uint64_t cnt = read_u64(f);
                for (uint64_t i = 0; i < cnt; ++i) skip_val(f, et);
                break;
            }
            case 10: case 11: case 12: f.seekg(8, std::ios::cur); break;
            default: throw std::runtime_error("Unsupported GGUF metadata type in Glimmer LoRA");
        }
        if (!f) throw std::runtime_error("Truncated GGUF metadata in Glimmer LoRA");
    }

    void read_f32_tensor(const std::string &name, std::vector<float> &out, std::vector<uint64_t> &dims) const {
        const auto it = entries_.find(name);
        if (it == entries_.end()) throw std::runtime_error("Missing LoRA tensor: " + name);
        const Entry &e = it->second;
        dims = e.dims;
        size_t count = 1;
        for (uint64_t d : dims) count *= size_t(d);
        out.resize(count);
        std::ifstream f(path_, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open Glimmer LoRA: " + path_);
        f.seekg(std::streamoff(data_base_ + e.offset));
        if (e.kind == 0) {
            read_exact(f, out.data(), count * sizeof(float));
        } else if (e.kind == 1 || e.kind == 30) {
            std::vector<uint16_t> raw(count);
            read_exact(f, raw.data(), count * sizeof(uint16_t));
            if (e.kind == 1) {
                for (size_t i = 0; i < count; ++i) out[i] = f16_to_f32(raw[i]);
            } else {
                for (size_t i = 0; i < count; ++i) out[i] = bf16_to_f32(raw[i]);
            }
        } else {
            throw std::runtime_error("Unsupported Glimmer LoRA tensor type (expected F32/F16/BF16): " + name);
        }
    }

public:
    LoraAdapter(const std::string &path, float scale = 1.f) : path_(path), user_scale_(scale) {
        if (!std::isfinite(user_scale_)) throw std::runtime_error("Invalid Glimmer LoRA scale");
        std::ifstream f(path_, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open Glimmer LoRA: " + path_);
        char magic[4]{};
        read_exact(f, magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Expected GGUF LoRA file");
        const uint32_t ver = read_u32(f);
        if (ver < 2 || ver > 3) throw std::runtime_error("Unsupported GGUF version in Glimmer LoRA");
        const uint64_t n_tensors = read_u64(f);
        const uint64_t n_kv = read_u64(f);
        uint64_t alignment = 32;
        std::string gtype, atype, arch;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = read_str(f);
            const uint32_t t = read_u32(f);
            if (key == "general.alignment" && t == 4) alignment = read_u32(f);
            else if (key == "general.type" && t == 8) gtype = read_str(f);
            else if (key == "adapter.type" && t == 8) atype = read_str(f);
            else if (key == "general.architecture" && t == 8) arch = read_str(f);
            else if ((key == "adapter.lora.alpha" || key == "adapter.lora_alpha") && t == 6) alpha_ = read_f32(f);
            else skip_val(f, t);
        }
        if (!gtype.empty() && gtype != "adapter")
            throw std::runtime_error("Expected GGUF general.type=adapter, got: " + gtype);
        if (!atype.empty() && atype != "lora")
            throw std::runtime_error("Expected GGUF adapter.type=lora, got: " + atype);
        if (!arch.empty() && arch != "muse-glimmer" && arch != "glimmer")
            throw std::runtime_error("Glimmer LoRA architecture mismatch: " + arch);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            const std::string name = read_str(f);
            const uint32_t nd = read_u32(f);
            Entry e;
            e.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) e.dims[d] = read_u64(f);
            e.kind = read_u32(f);
            e.offset = read_u64(f);
            entries_.emplace(name, std::move(e));
        }
        const uint64_t pos = uint64_t(f.tellg());
        data_base_ = (pos + alignment - 1) / alignment * alignment;
    }

    struct HostPair {
        int rank = 0;
        float scale = 1.f;
        std::vector<float> a;
        std::vector<float> b;
    };

    bool load_pair_host(const std::string &base, int in_full, int out_full,
                        int in_off, int in_len, int out_off, int out_len, HostPair &out) {
        const std::string na = base + ".lora_a";
        const std::string nb = base + ".lora_b";
        const bool has_a = entries_.count(na) > 0, has_b = entries_.count(nb) > 0;
        if (!has_a && !has_b) return false;
        if (has_a != has_b) throw std::runtime_error("Incomplete Glimmer LoRA pair for " + base);
        if (in_len == 0) in_len = in_full;
        if (out_len == 0) out_len = out_full;

        std::vector<float> fa, fb;
        std::vector<uint64_t> da, db;
        read_f32_tensor(na, fa, da);
        read_f32_tensor(nb, fb, db);
        if (da.size() < 2 || db.size() < 2)
            throw std::runtime_error("Invalid Glimmer LoRA tensor rank for " + base);
        const int a_in = int(da[0]), rank = int(da[1]);
        const int b_r = int(db[0]), b_out = int(db[1]);
        if (a_in != in_full || b_out != out_full || b_r != rank || rank < 1 || rank > max_lora_rank)
            throw std::runtime_error("Glimmer LoRA shape mismatch for " + base);

        out.rank = rank;
        const float eff_alpha = alpha_ > 0.f ? alpha_ : float(rank);
        out.scale = (eff_alpha / float(rank)) * user_scale_;
        out.a.resize(size_t(rank) * in_len);
        for (int r = 0; r < rank; ++r) {
            std::memcpy(out.a.data() + size_t(r) * in_len,
                        fa.data() + size_t(r) * in_full + in_off,
                        size_t(in_len) * sizeof(float));
        }
        // Transpose GGUF B[out_len, rank] -> [rank, out_len] for coalesced GPU loads.
        out.b.resize(size_t(rank) * out_len);
        for (int o = 0; o < out_len; ++o)
            for (int r = 0; r < rank; ++r)
                out.b[size_t(r) * out_len + o] = fb[size_t(out_off + o) * rank + r];
        matched_.insert(base);
        return true;
    }

    // Load and optionally slice a standard linear (lora_a, lora_b) pair.
    // GGUF dims: lora_a = [in_full, rank], lora_b = [rank, out_full] -> row-major A[rank, in_full], B[out_full, rank].
    std::unique_ptr<LoraPair> load_pair(hipStream_t s, const std::string &base,
                                        int in_full, int out_full,
                                        int in_off = 0, int in_len = 0,
                                        int out_off = 0, int out_len = 0) {
        if (in_len == 0) in_len = in_full;
        if (out_len == 0) out_len = out_full;
        HostPair hp;
        if (!load_pair_host(base, in_full, out_full, in_off, in_len, out_off, out_len, hp)) return nullptr;
        auto pair = std::make_unique<LoraPair>(in_len, out_len, hp.rank, hp.scale);
        hip::check(hipMemcpyAsync(pair->a.data(), hp.a.data(), hp.a.size() * sizeof(float), hipMemcpyHostToDevice, s));
        hip::check(hipMemcpyAsync(pair->b.data(), hp.b.data(), hp.b.size() * sizeof(float), hipMemcpyHostToDevice, s));
        hip::check(hipStreamSynchronize(s));
        return pair;
    }

    bool load_embed_host(const std::string &base, int vocab_sz, int hidden_sz, HostPair &out) {
        const std::string na = base + ".lora_a";
        const std::string nb = base + ".lora_b";
        const bool has_a = entries_.count(na) > 0, has_b = entries_.count(nb) > 0;
        if (!has_a && !has_b) return false;
        if (has_a != has_b) throw std::runtime_error("Incomplete Glimmer embed LoRA pair for " + base);

        std::vector<float> fa, fb;
        std::vector<uint64_t> da, db;
        read_f32_tensor(na, fa, da);
        read_f32_tensor(nb, fb, db);
        if (da.size() < 2 || db.size() < 2)
            throw std::runtime_error("Invalid Glimmer embed LoRA rank for " + base);
        const int rank = int(da[0]), a_vocab = int(da[1]);
        const int b_r = int(db[0]), b_hid = int(db[1]);
        if (a_vocab != vocab_sz || b_hid != hidden_sz || b_r != rank || rank < 1 || rank > max_lora_rank)
            throw std::runtime_error("Glimmer embed LoRA shape mismatch for " + base);

        out.rank = rank;
        const float eff_alpha = alpha_ > 0.f ? alpha_ : float(rank);
        out.scale = (eff_alpha / float(rank)) * user_scale_;
        out.a = std::move(fa);
        // Transpose GGUF B[hidden, rank] -> [rank, hidden] for coalesced GPU loads.
        out.b.resize(size_t(rank) * hidden_sz);
        for (int h = 0; h < hidden_sz; ++h)
            for (int r = 0; r < rank; ++r)
                out.b[size_t(r) * hidden_sz + h] = fb[size_t(h) * rank + r];
        matched_.insert(base);
        return true;
    }

    // Load embedding LoRA pair (token_embd.weight).
    // GGUF dims: lora_a = [rank, vocab], lora_b = [rank, hidden] -> row-major A[vocab, rank], B[hidden, rank].
    std::unique_ptr<LoraPair> load_embed(hipStream_t s, const std::string &base, int vocab_sz, int hidden_sz) {
        HostPair hp;
        if (!load_embed_host(base, vocab_sz, hidden_sz, hp)) return nullptr;
        auto pair = std::make_unique<LoraPair>(vocab_sz, hidden_sz, hp.rank, hp.scale);
        hip::check(hipMemcpyAsync(pair->a.data(), hp.a.data(), hp.a.size() * sizeof(float), hipMemcpyHostToDevice, s));
        hip::check(hipMemcpyAsync(pair->b.data(), hp.b.data(), hp.b.size() * sizeof(float), hipMemcpyHostToDevice, s));
        hip::check(hipStreamSynchronize(s));
        return pair;
    }

    void verify_all_matched() const {
        const std::string suf = ".lora_a";
        for (const auto &kv : entries_) {
            const auto &name = kv.first;
            if (name.size() > suf.size() && name.compare(name.size() - suf.size(), suf.size(), suf) == 0) {
                const std::string base = name.substr(0, name.size() - suf.size());
                if (!matched_.count(base))
                    throw std::runtime_error("Unsupported Glimmer LoRA target tensor: " + base);
            }
        }
    }
};

// Multi-LoRA stack: loads comma-separated GGUF LoRAs and rank-concatenates overlapping targets
// into a single LoraPair (zero extra kernel launches or graph changes).
class LoraStack {
    std::vector<std::unique_ptr<LoraAdapter>> adapters_;

    static std::vector<std::string> split_csv(const std::string &s) {
        std::vector<std::string> out;
        size_t i = 0;
        while (i <= s.size()) {
            size_t j = s.find(',', i);
            if (j == std::string::npos) j = s.size();
            std::string tok = s.substr(i, j - i);
            while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
            while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
            if (!tok.empty()) out.push_back(std::move(tok));
            if (j == s.size()) break;
            i = j + 1;
        }
        return out;
    }

public:
    LoraStack(const std::string &paths_csv, const std::string &scales_csv = "1.0") {
        const auto paths = split_csv(paths_csv);
        const auto scale_strs = split_csv(scales_csv);
        if (paths.empty()) return;
        std::vector<float> scales(paths.size(), 1.f);
        if (scale_strs.size() == 1) {
            const float sc = std::stof(scale_strs[0]);
            for (float &v : scales) v = sc;
        } else if (scale_strs.size() == paths.size()) {
            for (size_t i = 0; i < paths.size(); ++i) scales[i] = std::stof(scale_strs[i]);
        } else if (!scale_strs.empty()) {
            throw std::runtime_error("Glimmer --lora-scale count must be 1 or match --lora count");
        }
        for (size_t i = 0; i < paths.size(); ++i) {
            adapters_.push_back(std::make_unique<LoraAdapter>(paths[i], scales[i]));
        }
    }

    std::unique_ptr<LoraPair> load_pair(hipStream_t s, const std::string &base,
                                        int in_full, int out_full,
                                        int in_off = 0, int in_len = 0,
                                        int out_off = 0, int out_len = 0) {
        if (in_len == 0) in_len = in_full;
        if (out_len == 0) out_len = out_full;
        std::vector<LoraAdapter::HostPair> parts;
        int r_tot = 0;
        for (auto &ad : adapters_) {
            LoraAdapter::HostPair hp;
            if (ad->load_pair_host(base, in_full, out_full, in_off, in_len, out_off, out_len, hp)) {
                r_tot += hp.rank;
                parts.push_back(std::move(hp));
            }
        }
        if (parts.empty()) return nullptr;
        if (r_tot > max_lora_rank)
            throw std::runtime_error("Combined Glimmer LoRA rank exceeds max_lora_rank for " + base);
        if (parts.size() == 1) {
            auto &hp = parts[0];
            auto pair = std::make_unique<LoraPair>(in_len, out_len, hp.rank, hp.scale);
            hip::check(hipMemcpyAsync(pair->a.data(), hp.a.data(), hp.a.size() * sizeof(float), hipMemcpyHostToDevice, s));
            hip::check(hipMemcpyAsync(pair->b.data(), hp.b.data(), hp.b.size() * sizeof(float), hipMemcpyHostToDevice, s));
            hip::check(hipStreamSynchronize(s));
            return pair;
        }
        // Concatenate A[r_tot, in_len] and sc_i * B_i[r_i, out_len] vertically (scale=1.0).
        std::vector<float> ca(size_t(r_tot) * in_len);
        std::vector<float> cb(size_t(r_tot) * out_len);
        int r_off = 0;
        for (const auto &hp : parts) {
            std::memcpy(ca.data() + size_t(r_off) * in_len, hp.a.data(), hp.a.size() * sizeof(float));
            const size_t b_base = size_t(r_off) * out_len;
            for (size_t idx = 0; idx < hp.b.size(); ++idx) cb[b_base + idx] = hp.scale * hp.b[idx];
            r_off += hp.rank;
        }
        auto pair = std::make_unique<LoraPair>(in_len, out_len, r_tot, 1.f);
        hip::check(hipMemcpyAsync(pair->a.data(), ca.data(), ca.size() * sizeof(float), hipMemcpyHostToDevice, s));
        hip::check(hipMemcpyAsync(pair->b.data(), cb.data(), cb.size() * sizeof(float), hipMemcpyHostToDevice, s));
        hip::check(hipStreamSynchronize(s));
        return pair;
    }

    std::unique_ptr<LoraPair> load_embed(hipStream_t s, const std::string &base, int vocab_sz, int hidden_sz) {
        std::vector<LoraAdapter::HostPair> parts;
        int r_tot = 0;
        for (auto &ad : adapters_) {
            LoraAdapter::HostPair hp;
            if (ad->load_embed_host(base, vocab_sz, hidden_sz, hp)) {
                r_tot += hp.rank;
                parts.push_back(std::move(hp));
            }
        }
        if (parts.empty()) return nullptr;
        if (r_tot > max_lora_rank)
            throw std::runtime_error("Combined Glimmer embed LoRA rank exceeds max_lora_rank for " + base);
        if (parts.size() == 1) {
            auto &hp = parts[0];
            auto pair = std::make_unique<LoraPair>(vocab_sz, hidden_sz, hp.rank, hp.scale);
            hip::check(hipMemcpyAsync(pair->a.data(), hp.a.data(), hp.a.size() * sizeof(float), hipMemcpyHostToDevice, s));
            hip::check(hipMemcpyAsync(pair->b.data(), hp.b.data(), hp.b.size() * sizeof(float), hipMemcpyHostToDevice, s));
            hip::check(hipStreamSynchronize(s));
            return pair;
        }
        std::vector<float> ca(size_t(vocab_sz) * r_tot);
        std::vector<float> cb(size_t(r_tot) * hidden_sz);
        int r_off = 0;
        for (const auto &hp : parts) {
            for (int v = 0; v < vocab_sz; ++v)
                std::memcpy(&ca[size_t(v) * r_tot + r_off], &hp.a[size_t(v) * hp.rank], size_t(hp.rank) * sizeof(float));
            const size_t b_base = size_t(r_off) * hidden_sz;
            for (size_t idx = 0; idx < hp.b.size(); ++idx) cb[b_base + idx] = hp.scale * hp.b[idx];
            r_off += hp.rank;
        }
        auto pair = std::make_unique<LoraPair>(vocab_sz, hidden_sz, r_tot, 1.f);
        hip::check(hipMemcpyAsync(pair->a.data(), ca.data(), ca.size() * sizeof(float), hipMemcpyHostToDevice, s));
        hip::check(hipMemcpyAsync(pair->b.data(), cb.data(), cb.size() * sizeof(float), hipMemcpyHostToDevice, s));
        hip::check(hipStreamSynchronize(s));
        return pair;
    }

    void verify_all_matched() const {
        for (const auto &ad : adapters_) ad->verify_all_matched();
    }
};

} // namespace engine::glimmer
