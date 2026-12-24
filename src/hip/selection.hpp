#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace engine::swift {
constexpr int max_rows = 7, tiles = 970, chunk = 256, vocab = tiles * chunk;
constexpr int kept = 3, top_k = 20;
struct Pick { uint32_t bits; int id; unsigned flags; };
struct Tile { Pick rank[kept + 1]; };
struct Shortlist { int ids[top_k]; float logits[top_k]; };
static_assert(sizeof(Pick) == 12 && sizeof(Tile) == 48 && vocab == 248320);

#ifdef __HIP__
#define SWIFT_HD __host__ __device__ __forceinline__
#else
#define SWIFT_HD inline
#endif
SWIFT_HD unsigned order_key(uint32_t bits) {
    if (!(bits & 0x7fffffffu)) bits = 0;
    return bits >> 31 ? ~bits : bits ^ 0x80000000u;
}

SWIFT_HD Pick score(uint32_t bits, int id) {
    return {bits, id, (bits & 0x7fffffffu) >= 0x7f800000u ? 2u : 0u};
}

SWIFT_HD Pick merge_pick(Pick a, Pick b) {
    const unsigned x = order_key(a.bits), y = order_key(b.bits);
    Pick result = (x > y || (x == y && a.id < b.id)) ? a : b;
    result.flags |= ((a.flags | b.flags) & 2u) | unsigned(x == y && a.id != b.id);
    return result;
}
#undef SWIFT_HD

enum class Fallback { none, nonfinite, bound, tie, suppressed };

inline Fallback greedy(Pick best, const std::vector<int> &mask) {
    if (best.flags & 2) return Fallback::nonfinite;
    if (best.flags & 1) return Fallback::tie;
    return std::find(mask.begin(), mask.end(), best.id) != mask.end()
        ? Fallback::suppressed : Fallback::none;
}

// The largest fourth-place score bounds every omitted value. Preserve CPU
// partial_sort tie handling by falling back on any tie through the cutoff.
inline Fallback shortlist(const Tile *row, const std::vector<int> &mask, Shortlist &out) {
    unsigned bound = 0;
    for (int i = 0; i < tiles; ++i) {
        if (row[i].rank[0].flags & 2) return Fallback::nonfinite;
        bound = std::max(bound, order_key(row[i].rank[kept].bits));
    }
    Pick candidates[tiles * kept];
    int n = 0;
    for (int i = 0; i < tiles; ++i) {
        for (int j = 0; j < kept; ++j) {
            const auto &p = row[i].rank[j];
            if (order_key(p.bits) <= bound) break;
            candidates[n++] = p;
        }
    }
    if (n < top_k) return Fallback::bound;
    std::partial_sort(candidates, candidates + std::min(n, top_k + 1), candidates + n,
        [](Pick a, Pick b) { return order_key(a.bits) > order_key(b.bits); });
    for (int j = 0; j < top_k; ++j) {
        const auto &p = candidates[j];
        if (j + 1 < n && order_key(p.bits) == order_key(candidates[j+1].bits)) return Fallback::tie;
        if (std::find(mask.begin(), mask.end(), p.id) != mask.end()) return Fallback::suppressed;
        out.ids[j] = p.id;
        std::memcpy(&out.logits[j], &p.bits, 4);
    }
    return Fallback::none;
}
} // namespace engine::swift

#ifdef __HIP__
#include "runtime.hpp"
namespace engine::swift {
struct Selection {
    hip::Buffer<Pick> picks{max_rows * 257};
    hip::Buffer<Tile> groups{max_rows * tiles};
    void run(const hip::Stream &s, const hip::Buffer<float> &x, int rows, bool seeded, int first=0);
};
} // namespace engine::swift
#endif
