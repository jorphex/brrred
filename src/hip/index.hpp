#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace engine::swift {
using IndexQuery = std::array<float, 4*128>;
using IndexKey = std::array<_Float16, 128>;
constexpr int pool_size = 4, pool_limit = 512;

constexpr bool needs_selection(int end) {
    return end / pool_size > pool_limit;
}

// Match the wave32 reduction used for Swift decode and verification batches.
inline float index_score(const IndexQuery &q, const IndexKey &key) {
    float score = 0;
    for (int head = 0; head < 4; ++head) {
        float lane[32]{};
        for (int i = 0; i < 128; ++i)
            lane[i/4] = std::fma(q[head*128+i], float(key[i]), lane[i/4]);
        for (int step = 1; step < 32; step *= 2)
            for (int i = 0; i < 32; i += 2*step) lane[i] += lane[i+step];
        if (!std::isfinite(lane[0])) throw std::invalid_argument("nonfinite index dot");
        score = std::fma(std::max(lane[0], 0.f), 0x1.6a09e6p-4f, score);
    }
    return score;
}

// Pooled keys are in sequence order. Future pools are never candidates.
inline std::vector<_Float16> index_mask(const IndexQuery &q, const std::vector<IndexKey> &keys,
                                        int visible, int capacity) {
    if (visible < 1 || capacity < visible || capacity > 262144 || size_t(visible/pool_size) > keys.size())
        throw std::invalid_argument("Swift index extent");
    std::vector<_Float16> mask(capacity, _Float16(-INFINITY));
    const int count = visible/pool_size;
    if (count <= pool_limit) {
        std::fill_n(mask.begin(), visible, 0);
        return mask;
    }
    struct Pool { float score; int id; };
    std::vector<Pool> order(count);
    for (int i = 0; i < count; ++i) order[i] = {index_score(q, keys[i]), i};
    std::partial_sort(order.begin(), order.begin()+pool_limit+1, order.end(),
                      [](Pool a, Pool b) { return a.score > b.score; });
    // The reference tie order depends on its top-k dispatch.
    if (order[pool_limit-1].score == order[pool_limit].score)
        throw std::invalid_argument("ambiguous Swift index cutoff");
    for (int i = 0; i < pool_limit; ++i)
        std::fill_n(mask.begin()+order[i].id*pool_size, pool_size, 0);
    std::fill(mask.begin()+count*pool_size, mask.begin()+visible, 0);
    return mask;
}
} // namespace engine::swift
