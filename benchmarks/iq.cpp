// Single-vector CPU projections with seeded weights and one untimed warmup.
#include "kernels/iq.hpp"

#include <bit>
#include <chrono>
#include <cstdio>
#include <random>
#include <string_view>
#include <type_traits>

using namespace engine::iq;

static void measure(unsigned columns, unsigned repeats, engine::Input output, auto project_row) {
    project_row();
    const auto start = std::chrono::steady_clock::now();
    for (unsigned i = 0; i < repeats; ++i) project_row();
    const auto elapsed = std::chrono::steady_clock::now()-start;
    uint32_t hash = 2166136261u;
    for (float value : output) hash = (hash ^ std::bit_cast<uint32_t>(value))*16777619u;
    std::printf("%u,%u,%.0f,%08x\n", unsigned(output.size()), columns,
                std::chrono::duration<double, std::nano>(elapsed).count()/repeats, hash);
}

static void shared(bool q8) {
    std::puts("rows,columns,ns_per_projection,output_hash");
    for (unsigned columns : {32, 256, 2048}) {
        std::mt19937 rng(72);
        auto value = [&] { return float(int(rng()%20001)-10000)/997.f; };
        std::vector<float> input(columns), output(256);
        for (auto &v : input) v = value();
        engine::Tensor weights;
        weights.dims = {columns, output.size()};
        if (q8) {
            weights.kind = 8;
            weights.blocks.resize(columns*output.size()/32);
            for (auto &block : weights.blocks) {
                block.scale = _Float16(value()/127.f);
                for (auto &v : block.values) v = int(rng()%256)-128;
            }
        } else {
            weights.values.resize(columns*output.size());
            for (auto &v : weights.values) v = value();
        }
        std::vector<engine::Q8Block> scratch(columns/32);
        measure(columns, 4096/columns, output, [&] { engine::project(weights, input, output, scratch); });
    }
}

template<class Block>
static void run(unsigned rows, unsigned columns, unsigned repeats) {
    std::mt19937 rng(42);
    std::vector<float> input(columns), output(rows);
    for (auto &v : input) v = float(int(rng()%20001)-10000)/997.f;
    std::vector<Q8K> x(columns/256);
    quantize(input, x);
    std::vector<Block> weights(rows*x.size());
    for (auto &w : weights) {
        w.scale = _Float16(float(int(rng()%2049)-1024)/997.f);
        if constexpr (std::is_same_v<Block, IQ2XXS>) {
            for (auto &group : w.words) for (auto &v : group) v = rng();
        } else {
            if constexpr (std::is_same_v<Block, Q6K>) for (auto &v : w.scales) v = int(rng()%256)-128;
            for (auto &v : w.low) v = rng();
            for (auto &v : w.high) v = rng();
        }
    }

    measure(columns, repeats, output, [&] { project(weights, x, output); });
}

template<class Block>
static void bench() {
    std::puts("rows,columns,ns_per_projection,output_hash");
    run<Block>(256, 256, 64);
    run<Block>(2304, 5120, 1);
    run<Block>(5120, 2304, 1);
}

int main(int argc, char **argv) {
    const std::string_view format = argc == 2 ? argv[1] : "";
    if (format == "f32" || format == "q8") shared(format == "q8");
    else if (format == "iq1") bench<IQ1S>();
    else if (format == "iq2") bench<IQ2XXS>();
    else if (format == "q6") bench<Q6K>();
    else {
        std::fputs("usage: bench-iq f32|q8|iq1|iq2|q6\n", stderr);
        return 1;
    }
}
