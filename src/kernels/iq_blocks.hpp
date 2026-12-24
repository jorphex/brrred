#pragma once

#include <cstdint>

namespace engine::iq {

struct Q8K {
    float scale;
    int8_t values[256];
    int16_t sums[16];
};
static_assert(sizeof(Q8K) == 292);

struct IQ1S {
    _Float16 scale;
    uint8_t low[32];
    uint16_t high[8];
};
static_assert(sizeof(IQ1S) == 50);

struct IQ2XXS {
    _Float16 scale;
    uint16_t words[8][4];
};
static_assert(sizeof(IQ2XXS) == 66);

struct Q6K {
    uint8_t low[128], high[64];
    int8_t scales[16];
    _Float16 scale;
};
static_assert(sizeof(Q6K) == 210);

} // namespace engine::iq
