#pragma once

#include <cstdint>

namespace engine::swift {
constexpr int tokens = 7, hidden = 2048, inner = 512, experts = 256, ranks = 8;
constexpr int paired_rows = 2 * tokens, prompt_rows = 4 * tokens, fast_rows = 64 * tokens;
constexpr bool wide_prompt(int n) { return n == paired_rows || n == prompt_rows || n == fast_rows; }
constexpr int slots = tokens * ranks, matrix_blocks = hidden * inner / 32;
struct Weight { _Float16 d; int8_t qs[32]; };
// Symmetric Q8_0 needs only the scale. Keep the codes aligned for dot4.
struct Activation { struct { _Float16 d, padding; } data; int8_t qs[32]; };
static_assert(sizeof(Weight) == 34 && sizeof(Activation) == 36);

#ifdef __HIP__
__host__ __device__
#endif
inline float activation_scale(float peak) {
    const float scale = peak / 127.f;
    if (scale >= 65520.f || !__builtin_isfinite(scale)) return __builtin_nanf("");
    // Only canonicalize when the FP32 reciprocal would overflow. The FP16
    // multiplier is already zero, so every symmetric Q8_0 dot contributes zero.
    return scale <= 0x1p-128f ? 0.f : scale;
}

#ifdef __HIP__
__host__ __device__
#endif
inline int group(uint64_t matches, int slot, int (&members)[tokens]) {
    // Each token routes to an expert at most once. Only the first match writes.
    if (!matches || __builtin_ctzll(matches) != slot) return 0;
    int n = 0;
    while (matches && n < tokens) {
        members[n++] = __builtin_ctzll(matches);
        matches &= matches - 1;
    }
    return n;
}
} // namespace engine::swift

#ifdef __HIP__
#include "runtime.hpp"
#include <memory>
namespace engine::swift {
// Swift verification and aligned prompt batches. All device buffers are private to
// one in-flight batch, with route IDs produced internally by the router.
struct ExpertWeights {
    explicit ExpertWeights(int n) : up(n * matrix_blocks), gate(n * matrix_blocks), down(n * matrix_blocks) {}
    hip::Buffer<Weight> up, gate, down;
};

struct Group { int expert, n, members[tokens]; };
struct MoeScratch {
    hip::Buffer<Group> groups{prompt_rows*ranks+prompt_rows/tokens};
    std::unique_ptr<hip::Buffer<int>> expert_counts, expert_members;
    hip::Buffer<Activation> xq, midq;
    hip::Buffer<int> ids;
    hip::Buffer<float> input, logits, scores, weights, mid, down, mixed, gated, output;
    explicit MoeScratch(int capacity)
        : xq(size_t(capacity) * hidden/32), midq(size_t(capacity)*(ranks + 1)*inner/32),
          ids(size_t(capacity)*ranks), input(size_t(capacity)*hidden),
          logits(size_t(capacity)*experts), scores(capacity), weights(size_t(capacity)*ranks),
          mid(size_t(capacity)*(ranks + 1)*inner), down(size_t(capacity)*(ranks + 1)*hidden),
          mixed(size_t(capacity)*hidden), gated(size_t(capacity)*hidden), output(size_t(capacity)*hidden) {
        if (capacity == fast_rows) {
            expert_counts = std::make_unique<hip::Buffer<int>>(experts + 8);
            expert_members = std::make_unique<hip::Buffer<int>>((experts + 8) * fast_rows);
        }
    }
};

class Moe {
    std::unique_ptr<MoeScratch> owned_scratch;
    MoeScratch &sc;
    hip::Buffer<Group> &groups;
    std::unique_ptr<hip::Buffer<int>> &expert_counts, &expert_members;
    hip::Buffer<Activation> &xq, &midq;
    hip::Buffer<int> &ids;
public:
    explicit Moe(int capacity = prompt_rows, MoeScratch *shared_sc = nullptr)
        : owned_scratch(shared_sc ? nullptr : std::make_unique<MoeScratch>(capacity)),
          sc(shared_sc ? *shared_sc : *owned_scratch),
          groups(sc.groups), expert_counts(sc.expert_counts), expert_members(sc.expert_members),
          xq(sc.xq), midq(sc.midq), ids(sc.ids),
          input(sc.input), logits(sc.logits), scores(sc.scores), weights(sc.weights),
          mid(sc.mid), down(sc.down), mixed(sc.mixed), gated(sc.gated), output(sc.output) {}
    ExpertWeights routed{experts}, shared{1};
    hip::Buffer<float> router{experts*hidden}, shared_gate{hidden};
    hip::Buffer<float> &input, &logits, &scores, &weights, &mid, &down, &mixed, &gated, &output;

    template<bool Prefill = false>
    void run(const hip::Stream &s, int count, hip::Event (*events)[5] = nullptr,
             const hip::Buffer<Activation> *packed = nullptr);
private:
    void route(const hip::Stream &s, int count);
    void combine(const hip::Stream &s, int count);
};

void split_dense(const hip::Stream &s, const hip::Buffer<Weight> &w,
                 const hip::Buffer<float> &x, hip::Buffer<Activation> &scratch, hip::Buffer<float> &out);
} // namespace engine::swift
#endif
