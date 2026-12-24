#pragma once

#include "kernels/q8.hpp"

#include <bit>
#include <cstdint>

namespace engine::nemochonk {

struct MXFP4 {
    std::uint8_t exponent;
    std::uint8_t pairs[16];
};
static_assert(sizeof(MXFP4) == 17);

// E2M1 values doubled to keep the dot product integral. Fold the half
// into the E8M0 scale, including the two subnormal FP32 encodings.
inline float dot(const MXFP4 *weights, const Q8Block *input, unsigned blocks) {
    constexpr int twice[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    float sum = 0;
    for (unsigned b = 0; b < blocks; ++b) {
        const auto &x = weights[b];
        const auto &y = input[b];
        const std::uint32_t e = x.exponent;
        const auto half = std::bit_cast<float>(e < 2 ? 0x200000u << e : (e - 1) << 23);
        int acc = 0;
        for (int j = 0; j < 16; ++j) {
            acc += twice[x.pairs[j] & 15] * y.values[j];
            acc += twice[x.pairs[j] >> 4] * y.values[j + 16];
        }
        sum += (half * float(y.scale)) * acc;
    }
    return sum;
}

} // namespace engine::nemochonk
