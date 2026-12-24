#pragma once

#include "core/cpu.hpp"

#include <array>
#include <ostream>

namespace engine::deepseek {

// Fixed synthetic graph. GGUF dimensions must agree before allocating session state.
constexpr size_t head_dim = 32, streams = 4, heads = 2, window = 8, padded = 256;
constexpr float eps = 1e-6f, base = 10000.f, comp_base = 160000.f;
constexpr std::array<size_t, 5> ratios{0, 2, 2, 1, 1};
constexpr std::array<size_t, 6> sizes{17, 19, 23, 29, 31, 37};
constexpr std::array<size_t, 6> offsets{0, 17, 36, 59, 88, 119};

struct Mixer {
    const Tensor *fn, *scale, *bias, *norm;
};

struct FeedForward {
    const Tensor *gate, *up, *down;
};

struct Layer {
    Mixer attention, ffn;
    const Tensor *sinks, *qa, *qa_norm, *qb, *kv, *kv_norm, *oa, *ob;
    const Tensor *compress, *gate, *comp_norm, *index_k, *index_norm, *index_q, *index_proj;
    const Tensor *router, *bias;
    FeedForward routed, shared;
};

struct Model {
    static constexpr size_t context = 64, vocab = 263;
    explicit Model(File &&source);
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;
    const File file;
    const size_t width;
    const Tensor *embedding, *table, *engram_kv, *engram_gate, *output_norm, *output;
    std::array<Layer, ratios.size()> layers{};
};

class Session {
public:
    explicit Session(const Model &model, std::ostream *sink = nullptr) : m(model), trace(sink) {}
    Session(const Model &&, std::ostream * = nullptr) = delete;
    Session snapshot() const;
    void prefill(std::span<const int> ids);
    Input logits() const;
    size_t position() const { return used; }

private:
    using Row = std::array<float, head_dim>;
    using Pair = std::array<size_t, 2>;
    struct Cache {
        std::array<Row, Model::context> values, index;
    };

    const Model &m;
    std::ostream *trace;
    size_t used = 0;
    bool valid = true;
    std::array<int, Model::context> history{};
    std::array<float, Model::vocab> scores{};
    std::array<std::array<Row, Model::context>, ratios.size()> raw{};
    Cache pairs{}, singles{};
    Row latent{}, gate{};

    template<size_t width> void step(int token);
    template<size_t width> void engram(Vec x, int token);
    void compress(const Layer &l, Input x, Cache &cache, size_t ratio);
    Pair select(size_t i, Input x, Input qr, const Cache &cache, Pair &blocks);
    void attention(size_t i, Input x, Pair &selected, Pair &blocks, Vec result);
    template<size_t width> void experts(size_t i, Input x, Vec result);
    template<class T> void record(const char *name, const T &values, int layer = -1) const;
};

} // namespace engine::deepseek
