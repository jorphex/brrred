#pragma once

#include "core/cpu.hpp"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <ostream>

namespace engine::qwen4 {

struct Mixer {
    const Tensor *norm, *down, *up, *inject;
};

struct Layer {
    Mixer attention, ffn;
    const Tensor *router, *gate_up, *down, *shared_router, *shared_gate, *shared_up, *shared_down;
};

// The validated two-block text graph. All tensor addresses belong to this model.
struct Model {
    explicit Model(const std::filesystem::path &path) : Model(File(path)) {}
    explicit Model(File &&source);
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;
    const File file;
    size_t vocab, context, d, streams, wide, rank, experts, top, ff, shared;
    size_t heads, kv, head, groups, state, inner, conv, ngram, per_gram, part, kernel, eos;
    size_t ratio = 0, index_heads, index_top, pool_count;
    const Tensor *index_q, *index_k, *index_q_norm, *index_k_norm;
    float epsilon, base;
    Numbers multipliers, offsets, sizes;
    size_t workspace;
    const Tensor *embedding, *output, *ple_table, *ple_key, *ple_value, *ple_conv;
    const Tensor *ple_norm_k, *ple_norm_q, *ple_norm_c;
    const Tensor *qkv, *gate, *alpha, *beta, *dt, *decay, *filter, *ssm_norm, *ssm_out;
    const Tensor *query, *key, *value, *q_norm, *k_norm, *attn_out;
    Layer layers[2];
    Mixer final;
};

class Draft;

class Session {
public:
    explicit Session(const Model &model, std::ostream *trace = nullptr);
    Session(const Model &&, std::ostream * = nullptr) = delete;
    explicit Session(const Draft &draft, std::ostream *trace = nullptr);
    Session(const Draft &&, std::ostream * = nullptr) = delete;
    std::vector<int> propose(int anchor, size_t depth) const;
    // A branch shares the model only. Tracing and sampling are caller-owned.
    Session snapshot() const;
    void prefill(std::span<const int> ids);
    Input logits() const {
        require(valid && position(), "no valid logits");
        return scores;
    }
    size_t position() const { return history.size(); }

private:
    const Model &m;
    struct DraftCache {
        explicit DraftCache(const Draft &model) : model(model) {}
        const Draft &model;
        std::mutex mutex;
        size_t end = 0;
        std::vector<float> encoded;
        struct KV { size_t end = 0; std::vector<float> keys, values; };
        std::vector<KV> layers;
    };
    std::unique_ptr<DraftCache> draft;
    std::vector<float> features;
    bool valid = true;
    std::ostream *trace;
    std::unique_ptr<float, decltype(&std::free)> storage;
    std::vector<Q8Block> quant;
    std::vector<int> history;
    std::vector<size_t> order, pool_order;
    struct Position { uint32_t cache, slot; };
    std::vector<Position> selected;
    std::vector<float> pools;
    std::vector<float> scores, ple_history, conv_history, delta, keys, values;

    void step(int token);
    void mix(const Mixer &op, Input x, Vec z, Vec gain, Vec scratch);
    void ple(int token, Vec x, Vec scratch);
    void recurrent(Input x, Vec out, Vec scratch);
    size_t select(Input x, Vec scratch);
    void attention(Input x, Vec out, Vec scratch);
    void experts(size_t i, Input x, Vec out, Vec scratch);
    void record(std::string_view name, Input x) const;
};

} // namespace engine::qwen4
