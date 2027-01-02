#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::hy41 {

struct AbliterationConfig {
    std::string npz_path;
    float strength = 1.0f;
    int layer_min = 16;
    int layer_max = 39;
    float snr_gate = 0.35f;
};

struct AbliterationPlan {
    static constexpr int kLayers = 42;
    static constexpr int kHidden = 3072;

    bool enabled = false;
    int active_layers = 0;
    int layer_min = 16;
    int layer_max = 39;
    float strength = 0.0f;
    std::array<float, kLayers> alpha{};
    std::array<std::array<float, kHidden>, kLayers> dirs{};

    static uint16_t rd_u16(const uint8_t *p) {
        uint16_t v;
        std::memcpy(&v, p, 2);
        return v;
    }
    static uint32_t rd_u32(const uint8_t *p) {
        uint32_t v;
        std::memcpy(&v, p, 4);
        return v;
    }

    // Parse uncompressed ZIP (.npz) and return raw bytes of member `target_name`.
    static bool extract_zip_stored(const std::vector<uint8_t> &buf,
                                   const std::string &target_name,
                                   const uint8_t *&out_ptr,
                                   size_t &out_len) {
        if (buf.size() < 22) return false;
        // Locate End of Central Directory record (PK\x05\x06) within last 64 KiB + 22 bytes.
        const size_t min_pos = (buf.size() > 65557) ? (buf.size() - 65557) : 0;
        size_t eocd = std::string::npos;
        for (size_t i = buf.size() - 22;; --i) {
            if (buf[i] == 0x50 && buf[i + 1] == 0x4B && buf[i + 2] == 0x05 && buf[i + 3] == 0x06) {
                eocd = i;
                break;
            }
            if (i == min_pos) break;
        }
        if (eocd == std::string::npos) return false;
        const uint16_t n_entries = rd_u16(buf.data() + eocd + 10);
        const uint32_t cd_size = rd_u32(buf.data() + eocd + 12);
        const uint32_t cd_off = rd_u32(buf.data() + eocd + 16);
        if (size_t(cd_off) + size_t(cd_size) > buf.size()) return false;

        size_t cur = cd_off;
        for (uint16_t ei = 0; ei < n_entries; ++ei) {
            if (cur + 46 > buf.size()) return false;
            if (rd_u32(buf.data() + cur) != 0x02014B50u) return false;
            const uint16_t method = rd_u16(buf.data() + cur + 10);
            const uint32_t comp_sz = rd_u32(buf.data() + cur + 20);
            const uint32_t uncomp_sz = rd_u32(buf.data() + cur + 24);
            const uint16_t name_len = rd_u16(buf.data() + cur + 28);
            const uint16_t extra_len = rd_u16(buf.data() + cur + 30);
            const uint16_t comm_len = rd_u16(buf.data() + cur + 32);
            const uint32_t lfh_off = rd_u32(buf.data() + cur + 42);
            if (cur + 46 + name_len + extra_len + comm_len > buf.size()) return false;
            std::string name(reinterpret_cast<const char *>(buf.data() + cur + 46), name_len);
            cur += 46 + name_len + extra_len + comm_len;
            if (name != target_name) continue;
            if (method != 0 || comp_sz != uncomp_sz)
                throw std::runtime_error("abliteration .npz member must be uncompressed (ZIP_STORED): " + target_name);
            if (size_t(lfh_off) + 30 > buf.size() || rd_u32(buf.data() + lfh_off) != 0x04034B50u)
                throw std::runtime_error("corrupt .npz local header for: " + target_name);
            const uint16_t l_name = rd_u16(buf.data() + lfh_off + 26);
            const uint16_t l_extra = rd_u16(buf.data() + lfh_off + 28);
            const size_t data_off = size_t(lfh_off) + 30 + l_name + l_extra;
            if (data_off + uncomp_sz > buf.size())
                throw std::runtime_error("truncated .npz payload for: " + target_name);
            out_ptr = buf.data() + data_off;
            out_len = uncomp_sz;
            return true;
        }
        return false;
    }

    // Parse NumPy .npy (v1.0/v2.0, little-endian float32, C-order) and verify exact element count & shape.
    static void parse_npy_f32(const uint8_t *data, size_t len,
                              const std::string &expected_shape,
                              float *dst, size_t expected_elems) {
        if (len < 10 || std::memcmp(data, "\x93NUMPY", 6) != 0)
            throw std::runtime_error("invalid .npy magic");
        const uint8_t maj = data[6];
        size_t hdr_len = 0, hdr_off = 0;
        if (maj == 1) {
            hdr_len = rd_u16(data + 8);
            hdr_off = 10;
        } else if (maj == 2 || maj == 3) {
            if (len < 12) throw std::runtime_error("truncated .npy v2 header");
            hdr_len = rd_u32(data + 8);
            hdr_off = 12;
        } else {
            throw std::runtime_error("unsupported .npy version");
        }
        if (hdr_off + hdr_len > len) throw std::runtime_error("truncated .npy header");
        std::string hdr(reinterpret_cast<const char *>(data + hdr_off), hdr_len);
        if (hdr.find("'<f4'") == std::string::npos && hdr.find("\"<f4\"") == std::string::npos)
            throw std::runtime_error("abliteration .npy must be float32 (<f4)");
        if (hdr.find("'fortran_order': False") == std::string::npos &&
            hdr.find("\"fortran_order\": False") == std::string::npos)
            throw std::runtime_error("abliteration .npy must be C-contiguous");
        if (hdr.find(expected_shape) == std::string::npos)
            throw std::runtime_error("abliteration .npy shape mismatch; expected " + expected_shape);
        const size_t payload_off = hdr_off + hdr_len;
        const size_t need = expected_elems * sizeof(float);
        if (len - payload_off != need)
            throw std::runtime_error("abliteration .npy byte size mismatch");
        std::memcpy(dst, data + payload_off, need);
        for (size_t i = 0; i < expected_elems; ++i) {
            if (!std::isfinite(dst[i])) throw std::runtime_error("non-finite value in abliteration .npy");
        }
    }

    static AbliterationPlan load(const AbliterationConfig &cfg) {
        AbliterationPlan plan;
        if (cfg.npz_path.empty()) return plan;
        if (!std::isfinite(cfg.strength) || cfg.strength < 0.0f || cfg.strength > 2.0f)
            throw std::runtime_error("abliterate strength must be finite and in [0.0, 2.0]");
        if (cfg.strength == 0.0f) return plan;
        if (cfg.layer_min < 1 || cfg.layer_max >= kLayers || cfg.layer_min > cfg.layer_max)
            throw std::runtime_error("abliterate layer range must satisfy 1 <= layer_min <= layer_max <= 41");

        std::ifstream ifs(cfg.npz_path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("failed to open abliteration file: " + cfg.npz_path);
        const std::streamsize fsz = ifs.tellg();
        if (fsz <= 0 || fsz > (64LL << 20))
            throw std::runtime_error("abliteration file size out of range: " + cfg.npz_path);
        ifs.seekg(0);
        std::vector<uint8_t> buf(static_cast<size_t>(fsz));
        if (!ifs.read(reinterpret_cast<char *>(buf.data()), fsz))
            throw std::runtime_error("failed to read abliteration file: " + cfg.npz_path);

        const uint8_t *r_ptr = nullptr, *s_ptr = nullptr;
        size_t r_len = 0, s_len = 0;
        if (!extract_zip_stored(buf, "r_biproj.npy", r_ptr, r_len))
            throw std::runtime_error("missing r_biproj.npy in " + cfg.npz_path);
        if (!extract_zip_stored(buf, "snr.npy", s_ptr, s_len))
            throw std::runtime_error("missing snr.npy in " + cfg.npz_path);

        std::vector<float> r_raw(size_t(kLayers) * kHidden);
        std::array<float, kLayers> snr{};
        parse_npy_f32(r_ptr, r_len, "(42, 3072)", r_raw.data(), r_raw.size());
        parse_npy_f32(s_ptr, s_len, "(42,)", snr.data(), snr.size());

        float peak_snr = 0.0f;
        for (int l = cfg.layer_min; l <= cfg.layer_max; ++l) {
            if (snr[l] > peak_snr) peak_snr = snr[l];
        }
        if (peak_snr <= 0.0f) throw std::runtime_error("invalid non-positive peak SNR in abliteration file");

        const float gate = std::max(cfg.snr_gate, 1e-6f);
        for (int l = 0; l < kLayers; ++l) {
            if (l < cfg.layer_min || l > cfg.layer_max) {
                plan.alpha[l] = 0.0f;
                continue;
            }
            const float rel_snr = std::max(0.0f, snr[l] / peak_snr);
            const float edge_l = std::min(1.0f, float(l - cfg.layer_min + 1) / 3.0f);
            const float edge_r = std::min(1.0f, float(cfg.layer_max - l + 1) / 3.0f);
            plan.alpha[l] = (rel_snr >= cfg.snr_gate)
                                ? (cfg.strength * std::min(edge_l, edge_r))
                                : (cfg.strength * (rel_snr / gate));
            if (plan.alpha[l] > 0.0f) {
                double nsq = 0.0;
                const float *src = r_raw.data() + size_t(l) * kHidden;
                for (int i = 0; i < kHidden; ++i) nsq += double(src[i]) * double(src[i]);
                const double norm = std::sqrt(nsq);
                if (norm <= 1e-8) throw std::runtime_error("zero-norm refusal vector at layer " + std::to_string(l));
                const float inv = float(1.0 / norm);
                for (int i = 0; i < kHidden; ++i) plan.dirs[l][i] = src[i] * inv;
                ++plan.active_layers;
            }
        }
        plan.enabled = (plan.active_layers > 0);
        plan.layer_min = cfg.layer_min;
        plan.layer_max = cfg.layer_max;
        plan.strength = cfg.strength;
        return plan;
    }
};

// Pure-CPU reference norm-preserving rank-1 column orthogonalization (row-major [rows, cols]).
// Exact same math as GPU kernels hy41_abliterate_bf16_cols / hy41_abliterate_mxfp8_cols.
inline void apply_col_orth_f32(float *W, int rows, int cols, const float *r_unit, float alpha) {
    if (alpha <= 0.0f) return;
    for (int j = 0; j < cols; ++j) {
        float proj = 0.0f;
        float orig_sq = 0.0f;
        for (int i = 0; i < rows; ++i) {
            const float w = W[size_t(i) * cols + j];
            proj += r_unit[i] * w;
            orig_sq += w * w;
        }
        const float new_sq = std::max(0.0f, orig_sq - alpha * (2.0f - alpha) * proj * proj);
        const float col_scale = (orig_sq > 0.0f) ? (std::sqrt(orig_sq) / (std::sqrt(new_sq) + 1e-8f)) : 1.0f;
        for (int i = 0; i < rows; ++i) {
            const float w = W[size_t(i) * cols + j];
            W[size_t(i) * cols + j] = (w - alpha * r_unit[i] * proj) * col_scale;
        }
    }
}

} // namespace engine::hy41
