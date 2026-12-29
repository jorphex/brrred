#pragma once

#include "hip/runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace engine::nemochonk::hip {

// Minimal GGUF v3 tensor directory + pread streaming loader for NemoChonk MXFP4.
class Weights {
public:
    struct Entry {
        uint64_t offset, bytes;
        uint32_t kind;
        std::vector<uint64_t> dims;
    };

private:
    int fd = -1;
    uint64_t file_size = 0;
    std::map<std::string, Entry> entries;
    std::map<std::string, float> meta_f32;
    std::map<std::string, bool> meta_bool;
    std::map<std::string, std::string> meta_str;
    std::vector<char> staging;

    static void read_exact(int f, uint64_t off, void *dst, size_t n) {
        auto *p = static_cast<char *>(dst);
        while (n) {
            const ssize_t got = pread(f, p, n, off);
            if (got <= 0) throw std::runtime_error("NemoChonk GGUF read failed");
            p += got;
            off += size_t(got);
            n -= size_t(got);
        }
    }

    static size_t tensor_bytes(uint32_t kind, uint64_t elems) {
        switch (kind) {
            case 0: return size_t(elems) * 4;              // F32
            case 1: return size_t(elems) * 2;              // F16
            case 8: return size_t(elems / 32) * 34;        // Q8_0
            case 30: return size_t(elems) * 2;             // BF16
            case 39: return size_t(elems / 32) * 17;       // MXFP4
            default: throw std::runtime_error("Unsupported NemoChonk GGUF tensor type " + std::to_string(kind));
        }
    }

    struct Cursor {
        const uint8_t *p, *end;
        template<class T> T read() {
            if (size_t(end - p) < sizeof(T)) throw std::runtime_error("GGUF header EOF");
            T v;
            std::memcpy(&v, p, sizeof(T));
            p += sizeof(T);
            return v;
        }
        std::string str() {
            const uint64_t len = read<uint64_t>();
            if (size_t(end - p) < len) throw std::runtime_error("GGUF string EOF");
            std::string s(reinterpret_cast<const char *>(p), size_t(len));
            p += len;
            return s;
        }
        void skip_value(uint32_t type) {
            switch (type) {
                case 0: case 1: case 7: p += 1; break;
                case 2: case 3: p += 2; break;
                case 4: case 5: case 6: p += 4; break;
                case 10: case 11: case 12: p += 8; break;
                case 8: (void)str(); break;
                case 9: {
                    const uint32_t elem_type = read<uint32_t>();
                    const uint64_t count = read<uint64_t>();
                    if (elem_type == 8) {
                        for (uint64_t i = 0; i < count; ++i) (void)str();
                    } else if (elem_type == 9) {
                        for (uint64_t i = 0; i < count; ++i) skip_value(9);
                    } else {
                        static constexpr size_t sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                        if (elem_type >= 13 || !sz[elem_type]) throw std::runtime_error("GGUF array type");
                        const uint64_t bytes = count * sz[elem_type];
                        if (size_t(end - p) < bytes) throw std::runtime_error("GGUF array EOF");
                        p += bytes;
                    }
                    break;
                }
                default: throw std::runtime_error("Unknown GGUF metadata type");
            }
            if (p > end) throw std::runtime_error("GGUF metadata overflow");
        }
    };

public:
    Weights(const Weights &) = delete;
    Weights &operator=(const Weights &) = delete;

    explicit Weights(const std::string &path) {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("Cannot open NemoChonk GGUF: " + path);
        const off_t sz = lseek(fd, 0, SEEK_END);
        if (sz <= 0) {
            close(fd);
            throw std::runtime_error("Invalid NemoChonk GGUF size");
        }
        file_size = uint64_t(sz);

        // Read header (NemoChonk header is ~19.3 MB due to 262K vocab + 532K merges).
        const size_t head_cap = size_t(std::min<uint64_t>(file_size, 32u << 20));
        std::vector<uint8_t> buf(head_cap);
        read_exact(fd, 0, buf.data(), head_cap);

        Cursor c{buf.data(), buf.data() + buf.size()};
        if (c.read<uint32_t>() != 0x46554747u) throw std::runtime_error("Invalid GGUF magic");
        const uint32_t version = c.read<uint32_t>();
        if (version != 3) throw std::runtime_error("Expected GGUF v3");
        const uint64_t n_tensors = c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();

        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = c.str();
            const uint32_t type = c.read<uint32_t>();
            if (key == "general.alignment" && type == 4) {
                alignment = c.read<uint32_t>();
            } else if (type == 6 && key == "adapter.lora.alpha") {
                meta_f32[key] = c.read<float>();
            } else if (type == 7 && key == "adapter.lora.think_only") {
                meta_bool[key] = (c.read<uint8_t>() != 0);
            } else if (type == 8 && (key == "general.type" || key == "general.architecture" || key == "adapter.type")) {
                meta_str[key] = c.str();
            } else {
                c.skip_value(type);
            }
        }
        struct Raw { std::string name; Entry e; };
        std::vector<Raw> raw;
        raw.reserve(size_t(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            std::string name = c.str();
            const uint32_t nd = c.read<uint32_t>();
            Entry e{};
            e.dims.resize(nd);
            uint64_t elems = 1;
            for (uint32_t d = 0; d < nd; ++d) {
                e.dims[d] = c.read<uint64_t>();
                elems *= e.dims[d];
            }
            e.kind = c.read<uint32_t>();
            e.offset = c.read<uint64_t>();
            e.bytes = tensor_bytes(e.kind, elems);
            raw.push_back({std::move(name), std::move(e)});
        }
        const uint64_t header_end = uint64_t(c.p - buf.data());
        const uint64_t data_base = (header_end + alignment - 1) / alignment * alignment;
        for (auto &r : raw) {
            r.e.offset += data_base;
            if (r.e.offset > file_size || r.e.bytes > file_size - r.e.offset)
                throw std::runtime_error("GGUF tensor out of bounds: " + r.name);
            entries.emplace(std::move(r.name), std::move(r.e));
        }
    }

    ~Weights() {
        if (fd >= 0) close(fd);
    }

    bool has(const std::string &name) const { return entries.count(name) != 0; }

    std::string get_str(const std::string &key, const std::string &fallback = "") const {
        const auto it = meta_str.find(key);
        return it == meta_str.end() ? fallback : it->second;
    }

    float get_f32(const std::string &key, float fallback) const {
        const auto it = meta_f32.find(key);
        return it == meta_f32.end() ? fallback : it->second;
    }

    bool get_bool(const std::string &key, bool fallback = false) const {
        const auto it = meta_bool.find(key);
        return it == meta_bool.end() ? fallback : it->second;
    }

    std::vector<std::string> tensor_names() const {
        std::vector<std::string> names;
        names.reserve(entries.size());
        for (const auto &kv : entries) names.push_back(kv.first);
        return names;
    }

    void read_f32_tensor(const std::string &name, std::vector<float> &out, std::vector<uint64_t> &dims) const {
        const auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("Missing GGUF tensor: " + name);
        const auto &e = it->second;
        dims = e.dims;
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        out.resize(size_t(elems));
        if (e.kind == 0) {
            read_exact(fd, e.offset, out.data(), size_t(elems) * sizeof(float));
        } else if (e.kind == 1) {
            std::vector<_Float16> tmp(static_cast<size_t>(elems));
            read_exact(fd, e.offset, tmp.data(), static_cast<size_t>(elems) * sizeof(_Float16));
            for (size_t i = 0; i < static_cast<size_t>(elems); ++i) out[i] = float(tmp[i]);
        } else {
            throw std::runtime_error("LoRA tensor must be F32 or F16: " + name);
        }
    }

    template<class T>
    void upload(const engine::hip::Stream &s, engine::hip::Buffer<T> &dst,
                const std::string &name, uint32_t expected_kind) {
        const auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("Missing NemoChonk tensor: " + name);
        const auto &e = it->second;
        const size_t bytes = dst.size() * sizeof(T);
        if (e.kind != expected_kind || e.bytes != bytes)
            throw std::runtime_error("Shape/kind mismatch for " + name);
        constexpr size_t chunk = 32u << 20;
        if (staging.empty()) staging.resize(chunk);
        auto *base = reinterpret_cast<char *>(dst.data());
        for (size_t pos = 0; pos < bytes; pos += chunk) {
            const size_t n = std::min(chunk, bytes - pos);
            read_exact(fd, e.offset + pos, staging.data(), n);
            engine::hip::check(hipMemcpyAsync(base + pos, staging.data(), n, hipMemcpyHostToDevice, s.get()));
            s.sync();
        }
    }

    // Upload a contiguous byte subrange [src_off, src_off + bytes) into dst[dst_off ..].
    template<class T>
    void upload_range(const engine::hip::Stream &s, engine::hip::Buffer<T> &dst,
                      const std::string &name, uint32_t expected_kind,
                      size_t src_off, size_t bytes, size_t dst_off = 0) {
        const auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("Missing NemoChonk tensor: " + name);
        const auto &e = it->second;
        if (e.kind != expected_kind || src_off + bytes > e.bytes || dst_off + bytes > dst.size() * sizeof(T))
            throw std::runtime_error("Range/kind mismatch for " + name);
        constexpr size_t chunk = 32u << 20;
        if (staging.size() < chunk) staging.resize(chunk);
        auto *base = reinterpret_cast<char *>(dst.data()) + dst_off;
        for (size_t pos = 0; pos < bytes; pos += chunk) {
            const size_t n = std::min(chunk, bytes - pos);
            read_exact(fd, e.offset + src_off + pos, staging.data(), n);
            engine::hip::check(hipMemcpyAsync(base + pos, staging.data(), n, hipMemcpyHostToDevice, s.get()));
            s.sync();
        }
    }

    // Upload n_outer strided slices: for each i in 0..n_outer-1, reads inner_bytes at
    // src_base + i * outer_stride + inner_off and packs contiguously into dst[dst_off ..].
    template<class T>
    void upload_strided(const engine::hip::Stream &s, engine::hip::Buffer<T> &dst,
                        const std::string &name, uint32_t expected_kind,
                        size_t n_outer, size_t outer_stride, size_t inner_off, size_t inner_bytes,
                        size_t src_base = 0, size_t dst_off = 0) {
        const auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("Missing NemoChonk tensor: " + name);
        const auto &e = it->second;
        const size_t total = n_outer * inner_bytes;
        if (e.kind != expected_kind || src_base + n_outer * outer_stride > e.bytes ||
            dst_off + total > dst.size() * sizeof(T))
            throw std::runtime_error("Strided range/kind mismatch for " + name);
        std::vector<char> packed(total);
        for (size_t i = 0; i < n_outer; ++i) {
            read_exact(fd, e.offset + src_base + i * outer_stride + inner_off,
                       packed.data() + i * inner_bytes, inner_bytes);
        }
        engine::hip::check(hipMemcpyAsync(reinterpret_cast<char *>(dst.data()) + dst_off,
                                          packed.data(), total, hipMemcpyHostToDevice, s.get()));
        s.sync();
    }
};

} // namespace engine::nemochonk::hip
