#include "kernels/iq.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <type_traits>

using namespace engine;
using namespace engine::iq;

template<class F>
static void reject(F run) {
    try { run(); } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("accepted invalid IQ input");
}

template<class Block>
static void signed_extremes() {
    Block weights[15]{};
    Q8K x[3]{};
    for (unsigned i = 0; i < std::size(weights); ++i) {
        weights[i].scale = _Float16((int(i)-4)/7.f);
        if constexpr (std::is_same_v<Block, IQ1S>) {
            for (unsigned j = 0; j < 32; ++j) weights[i].low[j] = 17*j+i;
            for (unsigned g = 0; g < 8; ++g) weights[i].high[g] = ((g+8*(i%2))<<12) | (i*431+g);
        } else if constexpr (std::is_same_v<Block, IQ2XXS>) {
            for (auto &group : weights[i].words)
                for (auto &word : group) word = 0xffff-i*6137;
        } else {
            for (unsigned j = 0; j < 128; ++j) weights[i].low[j] = 255-17*j+i;
            for (unsigned j = 0; j < 64; ++j) weights[i].high[j] = 255-23*j-i;
            for (unsigned j = 0; j < 16; ++j) weights[i].scales[j] = (i+j)%2 ? 127 : -128;
        }
    }
    // Keep both active blocks subnormal so a flushed scale changes the row.
    weights[9].scale = _Float16(0x1p-24f);
    weights[11].scale = _Float16(-0x1p-24f);
    weights[14].scale = _Float16(65504.f);
    for (unsigned b : {0u, 2u}) {
        x[b].scale = b ? -0.31f : 0.17f;
        for (unsigned j = 0; j < 256; ++j) {
            x[b].values[j] = (j+b)%3 ? -128 : 127;
            x[b].sums[j/16] += x[b].values[j];
        }
    }
    float actual[5], scalar[5];
    project(weights, x, actual);
    project_scalar(weights, x, scalar);
    for (unsigned i = 0; i < std::size(actual); ++i)
        require(std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(scalar[i]), "signed projection extremes");
    reject([&] { project(weights, {}, actual); });
    x[1].scale = INFINITY;
    reject([&] { project(weights, x, actual); });
}

int main() {
    signed_extremes<IQ1S>();
    signed_extremes<IQ2XXS>();
    signed_extremes<Q6K>();
    float x[256] = {127, -127, 0.5f, 1.5f, -2.5f};
    Q8K q[1];
    quantize(x, q);
    require(q->scale == -1 && q->values[0] == -127 && q->values[1] == 127 &&
            q->values[2] == 0 && q->values[3] == -2 && q->values[4] == 2, "Q8_K rounding");
    x[16] = -17;
    quantize(x, q);
    require(q->sums[0] == 0 && q->sums[1] == 17, "Q8_K sums");
    float zeros[256]{};
    quantize(zeros, q);
    require(q->scale == 0, "zero scale");
    for (auto value : q->values) require(!value, "zero value");
    for (auto sum : q->sums) require(!sum, "zero sum");

    IQ1S w[2]{};
    w[0].scale = 1;
    w[1].scale = 2;
    w[1].high[0] = 0xf000;
    float decoded[256], result[2];
    unpack(w[1], decoded);
    require(decoded[0] == -33.75f && decoded[32] == -1.75f, "IQ1_S scale or delta");
    x[0] = 127;
    for (unsigned i = 1; i < 256; ++i) x[i] = 0;
    quantize(x, q);
    project(w, q, result);
    require(result[0] == -0.875f*127 && result[1] == decoded[0]*127, "IQ1_S projection");

    IQ2XXS down[2]{};
    down[0].scale = 1;
    down[1].scale = 2;
    down[1].words[0][0] = 1;
    down[1].words[0][2] = 1;
    down[1].words[0][3] = 0xf000;
    unpack(down[1], decoded);
    require(decoded[0] == -333.25f && decoded[1] == 62 && decoded[7] == -62 &&
            decoded[32] == 2, "IQ2_XXS grid, parity or scale");
    project(down, q, result);
    require(result[0] == 127 && result[1] == decoded[0]*127, "IQ2_XXS projection");

    Q6K dense[1]{};
    dense->scale = _Float16(0.5f);
    dense->scales[0] = -128;
    dense->scales[15] = 127;
    dense->low[127] = 0xf0;
    dense->high[63] = 0xc0;
    unpack(*dense, decoded);
    require(decoded[0] == 2048 && decoded[255] == 1968.5f, "Q6_K scale or code");
    project(dense, q, Vec(result, 1));
    require(result[0] == 2048*127, "Q6_K correction");
    // Isolate each signed scale with distinct codes in the four packed groups.
    for (auto &v : dense->low) v = 0xf1;
    for (auto &v : dense->high) v = 0xe4;
    for (int j = 0; j < 16; ++j) dense->scales[j] = 17*j-128;
    unpack(*dense, decoded);
    for (unsigned j = 0; j < 16; ++j) {
        Q8K unit[1]{};
        unit->scale = 1;
        unit->values[16*j] = 1;
        unit->sums[j] = 1;
        project(dense, unit, Vec(result, 1));
        require(result[0] == decoded[16*j], "Q6_K scale position");
    }
    dense->scale = NAN;
    reject([&] { unpack(*dense, decoded); });
    reject([&] { project(dense, q, Vec(result, 1)); });
    reject([&] { quantize(Input(x, 255), q); });
    reject([&] { project(w, q, Vec(result, 1)); });
    for (float &v : x) {
        v = NAN;
        reject([&] { quantize(x, q); });
        v = 0;
    }
    x[0] = std::numeric_limits<float>::denorm_min();
    reject([&] { quantize(x, q); });
    x[0] = std::numeric_limits<float>::infinity();
    reject([&] { quantize(x, q); });
    down[0].scale = INFINITY;
    reject([&] { unpack(down[0], decoded); });
    reject([&] { project(down, q, result); });
    w[0].scale = NAN;
    reject([&] { unpack(w[0], decoded); });
    reject([&] { project(w, q, result); });
}
