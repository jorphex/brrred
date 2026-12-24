#pragma once

#include "mxfp4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>

namespace engine::nemochonk {

// GGML's scalar Q8_0 reference rounds ties away from zero and uses a
// reciprocal of the FP32 scale. The general engine CPU packer rounds to even.
inline Q8Block pack(std::span<const float, 32> x) {
    float peak = 0;
    for (float v : x) {
        if (!std::isfinite(v)) throw std::domain_error("nonfinite NemoChonk activation");
        peak = std::max(peak, std::abs(v));
    }
    float d = peak / 127.f;
    if (d >= 65520.f) throw std::domain_error("NemoChonk activation scale overflow");
    if (d <= 0x1p-128f) return {};
    Q8Block q{_Float16(d), {}};
    float inverse = 1.f / d;
    for (int i = 0; i < 32; ++i) q.values[i] = std::round(x[i] * inverse);
    return q;
}

inline float activate(float x) {
    float r = std::max(16.f * std::tanh(x * (1.f / 16.f)), 0.f);
    return r * r;
}

constexpr int latent = 768, inner = 4096;
inline std::array<float, latent> expert(std::span<const MXFP4, inner * latent / 32> up,
                                        std::span<const MXFP4, latent * inner / 32> down,
                                        std::span<const float, latent> x) {
    std::array<Q8Block, latent / 32> input;
    for (int i = 0; i < latent; i += 32) input[i / 32] = pack(x.subspan(i).first<32>());
    std::array<Q8Block, inner / 32> hidden;
    for (int i = 0; i < inner; i += 32) {
        float values[32];
        for (int j = 0; j < 32; ++j)
            values[j] = activate(dot(up.data() + (i + j) * input.size(), input.data(), input.size()));
        hidden[i / 32] = pack(values);
    }
    std::array<float, latent> result;
    for (int i = 0; i < latent; ++i)
        result[i] = dot(down.data() + i * hidden.size(), hidden.data(), hidden.size());
    return result;
}

} // namespace engine::nemochonk
