#pragma once

#include "moe.hpp"
#include "selection.hpp"

#include <array>
#include <cerrno>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unistd.h>

namespace engine::swift {

inline void read_at(int fd, uint64_t offset, void *out, size_t bytes) {
    auto *dst = static_cast<char *>(out);
    while (bytes) {
        const ssize_t n = pread(fd, dst, bytes, offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("Swift shard read");
        dst += n;
        offset += n;
        bytes -= n;
    }
}

// The Swift embedding table stays on the host. Only sixteen Q8_0 rows
// per position cross the file boundary.
class PleTable {
    static constexpr int row_bytes = 4*sizeof(Weight);
    int fd;
    uint64_t base;
    int eos;
    std::array<uint64_t, 3> multiplier;
    std::array<uint64_t, 16> offset, size;

public:
    PleTable(int source, uint64_t start, uint64_t rows, int end,
             std::array<uint64_t, 3> factors, std::array<uint64_t, 16> offsets,
             std::array<uint64_t, 16> sizes)
        : fd(source), base(start), eos(end), multiplier(factors), offset(offsets), size(sizes) {
        if (eos < 0 || eos >= vocab || rows > UINT32_MAX ||
            base > uint64_t(std::numeric_limits<off_t>::max()) - rows*row_bytes)
            throw std::invalid_argument("Swift PLE table");
        uint64_t used = 0;
        for (int h = 0; h < 16; ++h) {
            if (!size[h] || offset[h] != used || size[h] > rows-used)
                throw std::invalid_argument("Swift PLE head");
            used += size[h];
        }
    }

    // Previous tokens are newest first, with -1 for missing context.
    // An EOS cuts older history only when it occurs in a predecessor.
    std::array<float, hidden> lookup(int token, int prev = -1, int older = -1) const {
        if (token < 0 || token >= vocab || prev < -1 || prev >= vocab || older < -1 || older >= vocab)
            throw std::invalid_argument("Swift PLE token");
        if (prev == -1) prev = eos;
        if (prev == eos || older == -1) older = eos;
        uint64_t hash = token*multiplier[0] ^ prev*multiplier[1];
        std::array<float, hidden> result;
        for (int h = 0; h < 16; ++h) {
            if (h == 8) hash ^= older*multiplier[2];
            const uint64_t row = offset[h] + hash%size[h];
            Weight blocks[4];
            read_at(fd, base + row*row_bytes, blocks, row_bytes);
            for (int b = 0; b < 4; ++b) {
                const float scale = blocks[b].d;
                if (!std::isfinite(scale)) throw std::invalid_argument("Swift PLE scale");
                for (int i = 0; i < 32; ++i)
                    result[h*128 + b*32 + i] = scale*blocks[b].qs[i];
            }
        }
        return result;
    }
};
} // namespace engine::swift
