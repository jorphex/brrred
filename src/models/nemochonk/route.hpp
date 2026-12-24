#pragma once

#include "expert.hpp"

#include <numeric>

namespace engine::nemochonk {

constexpr int embedding = 3072, experts = 512, active = 10;

struct Choice {
    int id;
    float weight;
};
using Route = std::array<Choice, active>;

// The gate reads the pre-attention shortcut, before projection to latent width.
inline std::array<float, experts> router_logits(std::span<const float, experts * embedding> gate,
                                               std::span<const float, embedding> routed) {
    std::array<float, experts> logits;
    for (int i = 0; i < experts; ++i) {
        double sum = 0;
        for (int j = 0; j < embedding; ++j)
            sum += gate[i * embedding + j] * routed[j];
        logits[i] = float(sum);
    }
    return logits;
}

inline Route route(std::span<const float, experts> logits, std::span<const float, experts> bias) {
    std::array<float, experts> probs, scores;
    for (int i = 0; i < experts; ++i) {
        if (!std::isfinite(logits[i]) || !std::isfinite(bias[i]))
            throw std::domain_error("nonfinite NemoChonk router input");
        probs[i] = 1.f / (1.f + std::exp(-logits[i]));
        scores[i] = probs[i] + bias[i];
    }
    // Match GGML CPU argsort, including the standard library's ordering of ties.
    std::array<int, experts> ids;
    std::iota(ids.begin(), ids.end(), 0);
    std::sort(ids.begin(), ids.end(), [&](int a, int b) { return scores[a] > scores[b]; });

    double sum = 0;
    for (int i = 0; i < active; ++i) sum += probs[ids[i]];
    float denom = std::max(float(sum), 0x1p-14f);
    Route result;
    for (int i = 0; i < active; ++i)
        result[i] = {ids[i], (probs[ids[i]] / denom) * 3.16f};
    return result;
}

// Outputs are in route order. GGML adds the weighted vectors left to right.
inline std::array<float, latent> combine(const Route &selected,
                                        std::span<const std::array<float, latent>, active> outputs) {
    std::array<float, latent> result;
    for (int j = 0; j < latent; ++j) {
        result[j] = outputs[0][j] * selected[0].weight;
        for (int i = 1; i < active; ++i)
            result[j] += outputs[i][j] * selected[i].weight;
    }
    return result;
}

} // namespace engine::nemochonk
