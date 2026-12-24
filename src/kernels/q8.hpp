#pragma once

#include <cstddef>

namespace engine {

struct Q8Block {
    _Float16 scale;
    signed char values[32];
};
static_assert(sizeof(Q8Block) == 34);

// One wave computes a row for Batch input vectors. Each lane owns one
// element per Q8_0 block. The same code runs in the CPU indexing test.
template<unsigned Batch>
#ifdef __HIP__
__device__
#endif
inline void project_lane(const Q8Block *weights, const float *input, unsigned blocks,
                         unsigned rows, unsigned expert, unsigned row, unsigned lane,
                         float (&sums)[Batch]) {
    const auto *start = weights + (std::size_t(expert) * rows + row) * blocks;
    for (unsigned b = 0; b < blocks; ++b) {
        float w = float(start[b].scale) * start[b].values[lane];
        for (unsigned j = 0; j < Batch; ++j) {
            sums[j] += w * input[(std::size_t(j) * blocks + b) * 32 + lane];
        }
    }
}

} // namespace engine
