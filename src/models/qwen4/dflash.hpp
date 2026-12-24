#pragma once

#include "cpu.hpp"

namespace engine::qwen4 {

// The draft borrows the target's embedding and output head. Both models
// must outlive all assisted sessions and their snapshots.
class Draft {
public:
    static constexpr size_t block = 8;
    Draft(const Model &target, const std::filesystem::path &path);
    Draft(const Model &&, const std::filesystem::path &) = delete;
    Draft(const Draft &) = delete;
    Draft &operator=(const Draft &) = delete;

private:
    friend class Session;
    struct Stage {
        const Tensor *norm, *base, *coeff;
    };
    struct Block {
        Stage attn, ffn;
        const Tensor *q, *k, *v, *q_norm, *k_norm, *out, *gate, *up, *down;
        std::vector<float> attention(Input x, Input prefix_k, Input prefix_v, size_t pos) const;
    };

    const Model &target;
    const File file;
    size_t mask;
    const Tensor *fc, *enc_norm, *out_norm, *prev, *next, *selector;
    Block layers[5];
};

} // namespace engine::qwen4
