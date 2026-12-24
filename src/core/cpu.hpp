#pragma once

#include "gguf.hpp"

#include <span>

namespace engine {

using Vec = std::span<float>;
using Input = std::span<const float>;

void quantize(Input x, std::span<Q8Block> output);
float dot(std::span<const Q8Block> w, std::span<const Q8Block> x);
float dot(Input w, Input x);
void project_batch(const Tensor &t, std::span<const Q8Block> inputs, Vec out);
void dot_rows(Input query, Input rows, Vec out);
void gather(const Tensor &weights, size_t row, Vec out);
void project(const Tensor &weights, Input x, Vec out, std::span<Q8Block> scratch, size_t expert = 0);

} // namespace engine
