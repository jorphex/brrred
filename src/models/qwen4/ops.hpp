#pragma once

#include "core/cpu.hpp"

#include <limits>

namespace engine::qwen4 {

float silu(float x);
void normalize(Input x, Vec y, Input gamma, float eps);
void rotate(Vec row, const Tensor &norm, size_t pos, float eps, float base);
void softmax(Vec scores, float sink = -std::numeric_limits<float>::infinity());

} // namespace engine::qwen4
