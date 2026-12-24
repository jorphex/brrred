#pragma once

#include "ple.hpp"
#include <fcntl.h>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace engine::swift {

// The launcher authenticates the two GGUFs and the index produced by swift.py.
// The table borrows its descriptor from Weights. Only transfer uses mutable staging.
class Weights {
    struct Entry { int shard; uint64_t offset, bytes; int kind; };
    struct Shard {
        int fd;
        explicit Shard(const std::string &path) : fd(open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
            if (fd < 0) throw std::runtime_error("Swift shard open");
        }
        Shard(const Shard &) = delete;
        Shard &operator=(const Shard &) = delete;
        ~Shard() { close(fd); }
    };
    Shard files[2];
    std::map<std::string, Entry> entries;
    std::vector<char> staging;
    int eos;
    std::array<uint64_t, 3> factors;
    std::array<uint64_t, 16> offsets, sizes;

    const Entry &get(const std::string &name, int kind, size_t bytes) const {
        const auto &e = entries.at(name);
        if (kind != e.kind || e.bytes != bytes) throw std::invalid_argument("Swift size or type " + name);
        return e;
    }

public:
    Weights(const Weights &) = delete;
    Weights &operator=(const Weights &) = delete;

    Weights(std::istream &index, const std::string &first, const std::string &second, bool indexed=false)
        : files{Shard(first), Shard(second)} {
        const off_t lengths[] = {lseek(files[0].fd, 0, SEEK_END), lseek(files[1].fd, 0, SEEK_END)};
        if (lengths[0] <= 0 || lengths[1] <= 0) throw std::runtime_error("Swift shard open");
        index >> eos;
        for (auto &x : factors) index >> x;
        for (auto &x : offsets) index >> x;
        for (auto &x : sizes) index >> x;
        for (int i = 0; i < (indexed ? 882 : 842); ++i) {
            std::string name;
            Entry e{};
            if (!(index >> name >> e.shard >> e.offset >> e.bytes >> e.kind) ||
                e.shard != int(name == "per_layer_token_embd.weight") || !e.bytes ||
                e.offset > uint64_t(lengths[e.shard]) || e.bytes > uint64_t(lengths[e.shard])-e.offset ||
                !entries.emplace(name, e).second)
                throw std::invalid_argument("Swift weight index " + name);
        }
        index >> std::ws;
        if (!index.eof()) throw std::invalid_argument("Swift trailing entries");
    }

    PleTable table() const {
        const auto &e = get("per_layer_token_embd.weight", 8, 160003584ull*4*sizeof(Weight));
        return {files[1].fd, e.offset, 160003584, eos, factors, offsets, sizes};
    }

    void embedding(int token, float (&out)[8192]) const {
        if (token < 0 || token >= vocab) throw std::invalid_argument("Swift embedding token");
        Weight row[hidden/32];
        const auto &e = get("token_embd.weight", 8, vocab*sizeof(row));
        read_at(files[0].fd, e.offset + token*sizeof(row), row, sizeof(row));
        for (int j = 0; j < hidden; ++j) {
            const float v = float(row[j/32].d)*row[j/32].qs[j%32];
            if (!std::isfinite(v)) throw std::invalid_argument("Swift embedding scale");
            for (int i = 0; i < 4; ++i) out[i*hidden+j] = v;
        }
    }

    // The consumer must finish reading each chunk before returning.
    template<class Copy>
    void transfer(const std::string &name, int kind, size_t bytes, Copy copy) {
        const auto &e = get(name, kind, bytes);
        constexpr size_t chunk_bytes = 32u << 20;
        if (staging.empty()) staging.resize(chunk_bytes);
        for (size_t pos = 0; pos < bytes; pos += chunk_bytes) {
            size_t n = std::min(chunk_bytes, bytes-pos);
            read_at(files[e.shard].fd, e.offset + pos, staging.data(), n);
            copy(pos, staging.data(), n);
        }
    }
};
} // namespace engine::swift
