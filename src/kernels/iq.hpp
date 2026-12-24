#pragma once

#include "core/cpu.hpp"

namespace engine::iq {

void unpack(const Q6K &block, std::span<float, 256> out);
void project(std::span<const Q6K> weights, std::span<const Q8K> x, Vec out);
void project_scalar(std::span<const Q6K> weights, std::span<const Q8K> x, Vec out);
void quantize(Input x, std::span<Q8K> blocks);
void unpack(const IQ1S &block, std::span<float, 256> out);
void unpack(const IQ2XXS &block, std::span<float, 256> out);
void project(std::span<const IQ1S> weights, std::span<const Q8K> x, Vec out);
void project_scalar(std::span<const IQ1S> weights, std::span<const Q8K> x, Vec out);
void project(std::span<const IQ2XXS> weights, std::span<const Q8K> x, Vec out);
void project_scalar(std::span<const IQ2XXS> weights, std::span<const Q8K> x, Vec out);

} // namespace engine::iq
