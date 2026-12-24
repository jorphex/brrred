// Optional differential checks against the pinned CPU-only GGML library.
#include "kernels/iq.hpp"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <type_traits>

using namespace engine;
using namespace engine::iq;

static void equal(const void *a, const void *b, size_t bytes, const char *label) {
    for (size_t i = 0; i < bytes; ++i) {
        if (static_cast<const uint8_t *>(a)[i] != static_cast<const uint8_t *>(b)[i])
            throw std::runtime_error(std::string(label)+" mismatch at byte "+std::to_string(i));
    }
}

static void q8k_peaks() {
    const auto *q8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    alignas(32) float storage[257];
    float *x = storage+1;
    Q8K actual[1], reference[1];
    // Move the first peak through every lane, including ties across vector boundaries.
    for (int i = 0; i < 256; ++i) {
        for (int j = 0; j < 256; ++j) x[j] = (j%252)-125.5f;
        x[i] = i%2 ? -127.f : 127.f;
        if (i < 255) x[i+1] = -x[i];
        quantize(Input(x, 256), actual);
        q8k->from_float(x, reference, 256);
        equal(actual, reference, sizeof(actual), "Q8_K signed peak");
    }
}

static void shared_dots() {
    std::mt19937 rng(173);
    const auto f32 = ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    const auto *q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    require(ggml_type_size(GGML_TYPE_Q8_0) == sizeof(Q8Block), "Q8_0 layout");
    for (unsigned width : {32, 64, 96, 256, 2048, 5120}) {
        std::vector<float> a(width+1), b(width+1);
        std::vector<Q8Block> w(width/32), x(width/32), reference(width/32);
        for (int trial = 0; trial < 16; ++trial) {
            for (auto &v : a) v = float(int(rng()%20001)-10000)/997.f;
            for (auto &v : b) v = float(int(rng()%20001)-10000)/997.f;
            // Offset both spans and cover every tail before and after full FMA groups.
            const auto left = Input(a).subspan(1), right = Input(b).subspan(1);
            float ref;
            for (unsigned n = width-31; n <= width; ++n) {
                f32(n, &ref, 0, left.data(), 0, right.data(), 0, 1);
                const float actual = dot(left.first(n), right.first(n));
                equal(&actual, &ref, sizeof(ref), "F32 dot");
            }
            quantize(left, w);
            quantize(right, x);
            q8->from_float(right.data(), reference.data(), width);
            equal(x.data(), reference.data(), x.size()*sizeof(Q8Block), "Q8_0 activation");
            q8->vec_dot(width, &ref, 0, w.data(), 0, x.data(), 0, 1);
            const float actual = dot(w, x);
            equal(&actual, &ref, sizeof(ref), "Q8_0 dot");
        }
    }
    // A nonzero expert offset, one four-row group and three leftover rows.
    Tensor matrix;
    matrix.kind = 8;
    matrix.dims = {96, 7, 2};
    matrix.blocks.resize(2*7*3);
    for (auto &block : matrix.blocks) {
        block.scale = _Float16((int(rng()%2001)-1000)/997.f);
        for (auto &v : block.values) v = int(rng()%256)-128;
    }
    float input[96], projected[7];
    for (auto &v : input) v = float(int(rng()%20001)-10000)/997.f;
    Q8Block packed[3], expected[3];
    q8->from_float(input, expected, 96);
    project(matrix, input, projected, packed, 1);
    equal(packed, expected, sizeof(packed), "Q8_0 projection activation");
    for (size_t i = 0; i < 7; ++i) {
        float ref;
        q8->vec_dot(96, &ref, 0, matrix.blocks.data()+(7+i)*3, 0, expected, 0, 1);
        equal(projected+i, &ref, sizeof(ref), "Q8_0 expert projection");
    }

    float ties[64] = {127, -127, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f};
    Q8Block actual[2], reference[2];
    quantize(ties, actual);
    q8->from_float(ties, reference, 64);
    equal(actual, reference, sizeof(actual), "Q8_0 ties and zeros");
    std::puts("F32 and Q8_0 dots and Q8_0 activation bytes bitwise match");
}

template<class Block>
static std::vector<float> compare(std::span<const Block> w, Input input) {
    constexpr auto type = std::is_same_v<Block, IQ1S> ? GGML_TYPE_IQ1_S :
                          std::is_same_v<Block, IQ2XXS> ? GGML_TYPE_IQ2_XXS : GGML_TYPE_Q6_K;
    const auto *cpu = ggml_get_type_traits_cpu(type);
    require(cpu->vec_dot_type == GGML_TYPE_Q8_K && ggml_type_size(type) == sizeof(w[0]), "IQ layout");
    std::vector<Q8K> x(input.size()/256), ref(x.size());
    quantize(input, x);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(input.data(), ref.data(), input.size());
    equal(x.data(), ref.data(), x.size()*sizeof(Q8K), "Q8_K");
    std::vector<float> actual(w.size()/x.size()), expected(actual.size());
    project(w, x, actual);
    for (size_t i = 0; i < expected.size(); ++i)
        cpu->vec_dot(input.size(), &expected[i], 0, w.data()+i*x.size(), 0, ref.data(), 0, 1);
    equal(actual.data(), expected.data(), actual.size()*sizeof(float), "projection");
    std::vector<float> scalar(actual.size());
    project_scalar(w, x, scalar);
    equal(scalar.data(), expected.data(), scalar.size()*sizeof(float), "scalar projection");
    for (const auto &block : w) {
        float decoded[256], reference[256];
        unpack(block, decoded);
        ggml_get_type_traits(type)->to_float(&block, reference, 256);
        equal(decoded, reference, sizeof(decoded), "unpack");
    }
    return actual;
}

template<class Block>
static std::vector<Block> weights(size_t count, std::mt19937 &rng) {
    std::vector<Block> result(count);
    for (auto &w : result) {
        w.scale = _Float16(float(int(rng()%2049)-1024)/997.f);
        if constexpr (!std::is_same_v<Block, IQ2XXS>) {
            if constexpr (std::is_same_v<Block, Q6K>) for (auto &v : w.scales) v = int(rng()%256)-128;
            for (auto &v : w.low) v = rng();
            for (auto &v : w.high) v = rng();
        } else {
            for (auto &group : w.words) for (auto &v : group) v = rng();
        }
    }
    return result;
}

template<class Block>
static void random_rows(const char *name) {
    std::mt19937 rng(42);
    for (unsigned n : {256, 2304, 5120}) {
        std::vector<float> input(n);
        for (int trial = 0; trial < 8; ++trial) {
            for (auto &v : input) v = float(int(rng()%20001)-10000)/997.f;
            if (trial == 0) std::fill_n(input.begin(), 256, 0.f);
            compare<Block>(weights<Block>(64*(n/256), rng), input);
        }
        std::printf("%s %u columns, 512 projections bitwise match\n", name, n);
    }
}

static void expert() {
    std::mt19937 rng(73);
    float input[512];
    for (auto &v : input) v = float(int(rng()%201)-100)/1000.f;
    auto gate = compare<IQ1S>(weights<IQ1S>(256*2, rng), input);
    auto up = compare<IQ1S>(weights<IQ1S>(256*2, rng), input);
    // Apply the reduced model's clamp and SiLU to the verified intermediate
    // values. Both down projections see exactly this same FP32 input.
    for (size_t j = 0; j < gate.size(); ++j) {
        float a = std::min(gate[j], 10.f);
        gate[j] = a/(1.f+std::exp(-a))*std::clamp(up[j], -10.f, 10.f);
    }
    compare<IQ1S>(weights<IQ1S>(512, rng), gate);
    compare<IQ2XXS>(weights<IQ2XXS>(512, rng), gate);
    std::puts("Expert 512 x 256, gate, up and both down projections bitwise match");
}

int main() {
    require(!std::strncmp(ggml_commit(), "f78cebf", 7), "wrong GGML commit");
    ggml_cpu_init();
    shared_dots();
    require(ggml_type_size(GGML_TYPE_Q8_K) == sizeof(Q8K), "Q8_K layout");
    q8k_peaks();
    IQ1S grid[64]{};
    for (unsigned b = 0; b < 64; ++b) {
        grid[b].scale = 1;
        for (unsigned j = 0; j < 32; ++j) {
            const unsigned index = 32*b+j;
            grid[b].low[j] = index&255;
            grid[b].high[j/4] |= (index >> 8) << (3*(j%4));
        }
        for (unsigned g = 0; g < 8; ++g) grid[b].high[g] |= (g+8*(b%2)) << 12;
    }
    float ties[256] = {127, -127, 0.5f, 1.5f, -2.5f};
    compare<IQ1S>(grid, ties);
    float dense[256];
    for (int j = 0; j < 256; ++j) dense[j] = j%127+1;
    compare<IQ1S>(grid, dense);
    // Cross all 256 magnitude patterns with all 128 sign masks.
    std::vector<IQ2XXS> pairs(128*8);
    for (unsigned b = 0; b < pairs.size(); ++b) {
        pairs[b].scale = 1;
        for (unsigned g = 0; g < 8; ++g) {
            auto &w = pairs[b].words[g];
            const unsigned index = 32*(b%8)+4*g;
            w[0] = index | ((index+1) << 8);
            w[1] = (index+2) | ((index+3) << 8);
            const uint32_t mask = b/8;
            const uint32_t meta = mask | (mask << 7) | (mask << 14) | (mask << 21) | ((b%16) << 28);
            w[2] = meta & 65535;
            w[3] = meta >> 16;
        }
    }
    compare<IQ2XXS>(pairs, ties);
    compare<IQ2XXS>(pairs, dense);
    // Vary the mask by position so permuting groups cannot hide behind a shared mask.
    for (auto &block : pairs) {
        for (unsigned g = 0; g < 8; ++g) {
            uint32_t delta = 0;
            for (unsigned k = 0; k < 4; ++k) delta |= (4*g+k) << (7*k);
            block.words[g][2] ^= delta & 65535;
            block.words[g][3] ^= delta >> 16;
        }
    }
    compare<IQ2XXS>(pairs, dense);
    // Exercise every six-bit code in every packed position.
    Q6K codes[64]{};
    for (unsigned i = 0; i < 64; ++i) {
        codes[i].scale = 1;
        for (auto &v : codes[i].low) v = (i&15)*0x11;
        for (auto &v : codes[i].high) v = (i >> 4)*0x55;
        for (unsigned j = 0; j < 16; ++j) codes[i].scales[j] = j%2 ? 127 : -128;
    }
    compare<Q6K>(codes, dense);
    random_rows<IQ1S>("IQ1_S");
    random_rows<IQ2XXS>("IQ2_XXS");
    random_rows<Q6K>("Q6_K");
    expert();
}
