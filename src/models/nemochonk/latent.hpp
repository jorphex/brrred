#pragma once

#include "route.hpp"

namespace engine::nemochonk {

// GGML's scalar Q8_0 dot scales one integer sum per block. The general CPU
// dot uses eight separate FMA lanes with a different rounding order.
template<int In, int Out>
inline std::array<float, Out> project_latent(std::span<const Q8Block, In * Out / 32> weights,
                                             std::span<const float, In> x) {
    static_assert(In % 32 == 0);
    constexpr int blocks = In / 32;
    std::array<Q8Block, blocks> input;
    for (int i = 0; i < blocks; ++i) input[i] = pack(x.subspan(i * 32).template first<32>());
    std::array<float, Out> result{};
    for (int row = 0; row < Out; ++row) {
        for (int i = 0; i < blocks; ++i) {
            const auto &w = weights[row * blocks + i];
            int sum = 0;
            for (int j = 0; j < 32; ++j) sum += w.values[j] * input[i].values[j];
            result[row] += sum * (float(w.scale) * float(input[i].scale));
        }
    }
    return result;
}

inline std::array<float, latent> routed_norm(std::span<const float, latent> merged,
                                             std::span<const float, latent> weights) {
    double sum = 0;
    for (float v : merged) sum += v * v;
    float scale = 1.f / std::sqrt(float(sum / latent) + 1e-5f);
    std::array<float, latent> output;
    for (int i = 0; i < latent; ++i) output[i] = merged[i] * scale * weights[i];
    return output;
}

// The shared FFN reads the post-attention input, separate from the routed shortcut.
inline std::array<float, embedding> finish_moe(
        std::span<const Q8Block, inner * embedding / 32> up,
        std::span<const Q8Block, embedding * inner / 32> down,
        std::span<const float, embedding> shared_input,
        std::span<const float, embedding> projected_routed) {
    auto hidden = project_latent<embedding, inner>(up, shared_input);
    for (float &v : hidden) v = activate(v);
    auto result = project_latent<inner, embedding>(down, hidden);
    for (int i = 0; i < embedding; ++i) result[i] += projected_routed[i];
    return result;
}

} // namespace engine::nemochonk
