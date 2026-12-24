#include "q8_verify.hpp"
#include "q8_prefill.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct Weight {
    _Float16 d;
    int8_t qs[32];
};
struct Input {
    struct { _Float16 d, s; } data;
    int8_t qs[32];
};

static float reference(const Weight *w, const Input *x, int blocks, int waves) {
    float lanes[256] = {};
    for (int b = 0; b < blocks; ++b) {
        for (int q = 0; q < 32; q += 8) {
            int dot = 0;
            for (int i = q; i < q + 8; ++i) dot += w[b].qs[i] * x[b].qs[i];
            auto &acc = lanes[(4 * b + q / 8) % (32 * waves)];
            acc = std::fma(float(w[b].d) * float(x[b].data.d), float(dot), acc);
        }
    }
    for (int i = 32; i < 32 * waves; ++i) lanes[i % 32] += lanes[i];
    for (int s = 1; s < 32; s *= 2)
        for (int i = 0; i < 32; i += 2 * s) lanes[i] += lanes[i + s];
    return lanes[0];
}

template<int Columns, bool Prefill = false>
static bool check() {
    int detected = 0;
    for (int blocks : {8, 16, 64, 128, 256}) {
        const int stride = blocks + 11;
        std::vector<Weight> w(blocks);
        std::vector<Input> x((Columns - 1) * stride + blocks);
        for (int b = 0; b < blocks; ++b) {
            w[b].d = static_cast<_Float16>((b % 2 ? -1.f : 1.f) * (b % 13 + 1) / 117.f);
            for (int i = 0; i < 32; ++i) w[b].qs[i] = (b * 11 + i * 37) % 256 - 128;
            for (int j = 0; j < Columns; ++j) {
                auto &a = x[j * stride + b];
                a.data.d = static_cast<_Float16>((3 * j + b % 7 + 1) / 131.f);
                for (int i = 0; i < 32; ++i) a.qs[i] = 127 - (b * 7 + i * 19 + j * 23) % 256;
            }
        }
        float lanes[32][Columns] = {};
        for (int l = 0; l < 32; ++l) {
            if constexpr (Prefill)
                engine::prefill_q8_lane<Columns>(w.data(), x.data(), blocks, stride, l, lanes[l]);
            else if (blocks > 64)
                engine::verify_q8_lane<Columns, true>(w.data(), x.data(), blocks, stride, l, lanes[l]);
            else
                engine::verify_q8_lane<Columns, false>(w.data(), x.data(), blocks, stride, l, lanes[l]);
        }
        if constexpr (Columns == 5) {
            if (blocks == 16 || blocks == 64) {
                const int offsets[] = {stride, 4 * stride, 2 * stride};
                for (int l = 0; l < 32; ++l) {
                    float gathered[3] = {};
                    if constexpr (Prefill)
                        engine::prefill_q8_lane<3>(w.data(), x.data(), blocks, offsets, l, gathered);
                    else
                        engine::verify_q8_lane<3, false>(w.data(), x.data(), blocks, offsets, l, gathered);
                    const float expected[] = {lanes[l][1], lanes[l][4], lanes[l][2]};
                    if (std::memcmp(gathered, expected, sizeof(expected))) return false;
                }
            }
        }
        for (int j = 0; j < Columns; ++j) {
            for (int s = 1; s < 32; s *= 2)
                for (int l = 0; l < 32; l += 2 * s) lanes[l][j] += lanes[l + s][j];
            const auto *col = x.data() + j * stride;
            const float gold = reference(w.data(), col, blocks, Prefill ? 1 : 8);
            if (std::memcmp(&gold, &lanes[0][j], sizeof(float))) {
                std::fprintf(stderr, "columns %d blocks %d column %d\n", Columns, blocks, j);
                return false;
            }
            detected += gold != reference(w.data(), col, blocks, Prefill ? 8 : 1);
        }
    }
    return detected > 0;
}

int main() {
    return check<1>() && check<2>() && check<3>() && check<4>() && check<5>() && check<6>() && check<7>() && check<14>() && check<28>()
        && check<1,true>() && check<5,true>() && check<7,true>() ? 0 : 1;
}
