#include "q8.hpp"

#include <cstdio>
#include <initializer_list>

using engine::Q8Block;

template<unsigned Batch>
static bool compare() {
    constexpr unsigned rows = 5, experts = 3, blocks = 3, width = blocks * 32;
    Q8Block w[experts * rows * blocks];
    float x[Batch * width];
    for (unsigned i = 0; i < experts * rows * blocks; ++i) {
        w[i].scale = static_cast<_Float16>((int(i % 7) - 3) * 0.125f);
        for (unsigned j = 0; j < 32; ++j) w[i].values[j] = int((73*i + 5*j) % 256) - 128;
    }
    for (unsigned i = 0; i < Batch * width; ++i) x[i] = float(int(i % 11) - 5);

    // Dyadic scales and small integer inputs make both sum orders exact in F32.
    for (unsigned expert : {2u, 0u, 1u}) {
        for (unsigned row = 0; row < rows; ++row) {
            float sums[32][Batch] = {};
            for (unsigned lane = 0; lane < 32; ++lane)
                engine::project_lane(w, x, blocks, rows, expert, row, lane, sums[lane]);
            for (unsigned j = 0; j < Batch; ++j) {
                for (unsigned step = 16; step; step /= 2)
                    for (unsigned lane = 0; lane < step; ++lane)
                        sums[lane][j] += sums[lane + step][j];
                float reference = 0;
                for (unsigned k = 0; k < width; ++k) {
                    const auto &block = w[expert * rows * blocks + row * blocks + k / 32];
                    reference += float(block.scale) * block.values[k % 32] * x[j * width + k];
                }
                if (sums[0][j] != reference) {
                    std::fprintf(stderr, "Mismatch batch %u expert %u row %u vector %u\n",
                                 Batch, expert, row, j);
                    return false;
                }
            }
        }
    }
    return true;
}

int main() {
    return compare<1>() && compare<7>() && compare<8>() ? 0 : 1;
}
