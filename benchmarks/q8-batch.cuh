#pragma once

#include "../src/kernels/q8_verify.hpp"

// Private gfx1201 comparison against q8-verify.patch, on the submission thread.
static thread_local bool batch_q8 = true;
static thread_local int dense_calls, routed_calls;
extern "C" void engine_batch_q8(bool enable, int *dense, int *routed) {
    *dense = dense_calls;
    *routed = routed_calls;
    dense_calls = routed_calls = 0;
    batch_q8 = enable;
}

template<int Columns, bool Long>
static __global__ void engine_dense_q8(const block_q8_0 *w, const block_q8_1 *x, float *out,
                                     int rows, int blocks, int sw, int sx, int64_t so) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    float sums[Columns] = {};
    engine::verify_q8_lane<Columns, Long>(w + row * sw, x, blocks, sx, threadIdx.x, sums);
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
        const float value = warp_reduce_sum<32, true>(sums[j]);
        if (threadIdx.x == 0) out[j * so + row] = value;
    }
}

static thread_local bool grouped_routed_q8;
static thread_local int grouped_calls;
extern "C" int engine_grouped_routed_q8(bool enable) {
    const int previous = grouped_calls;
    grouped_calls = 0;
    grouped_routed_q8 = enable;
    return previous;
}

// One wave owns a row. Two ballots cover up to seven tokens with eight ranks each.
static __device__ __forceinline__ uint64_t engine_matches(const int32_t *ids, int64_t si, int id) {
    const int lane = threadIdx.x & 31;
    const int token = lane / 8;
    const int rank = lane % 8;
    const int n = gridDim.z;
    const uint32_t lo = ggml_cuda_ballot(token < n && ids[token * si + rank] == id);
    const uint32_t hi = ggml_cuda_ballot(token + 4 < n && ids[(token + 4) * si + rank] == id);
    return lo | (uint64_t(hi) << 32);
}

// Only every third occurrence writes, covering itself and up to two followers.
static __device__ __forceinline__ int engine_group(uint64_t matches, int slot, int (&slots)[3]) {
    const uint64_t bit = uint64_t(1) << slot;
    if (__builtin_popcountll(matches & (bit - 1)) % 3) return 0;
    slots[0] = slot;
    uint64_t next = matches & ~(bit | (bit - 1));
    if (!next) return 1;
    slots[1] = __builtin_ctzll(next);
    next &= next - 1;
    if (!next) return 2;
    slots[2] = __builtin_ctzll(next);
    return 3;
}

template<int N, bool Gate>
static __device__ __forceinline__ void engine_group_rows(const int (&slots)[3], int row,
        const block_q8_0 *w, const block_q8_1 *x, float *out, const void *gate, int64_t offset,
        int blocks, int sx, int64_t so, int input_stride, int64_t output_stride) {
    int inputs[N];
#pragma unroll
    for (int i = 0; i < N; ++i) inputs[i] = (slots[i] / 8) * sx + (slots[i] % 8) * input_stride;
    float up[N] = {}, gates[N] = {};
    engine::verify_q8_lane<N, false>(w + offset, x, blocks, inputs, threadIdx.x, up);
    if constexpr (Gate) {
        const auto *g = static_cast<const block_q8_0 *>(gate);
        engine::verify_q8_lane<N, false>(g + offset, x, blocks, inputs, threadIdx.x, gates);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float value = warp_reduce_sum<32, true>(up[i]);
        if constexpr (Gate) {
            value = (value + 0.0f) * ggml_cuda_op_silu_single(warp_reduce_sum<32, true>(gates[i]) + 0.0f);
        }
        if (threadIdx.x == 0) out[(slots[i] / 8) * so + (slots[i] % 8) * output_stride + row] = value;
    }
}

template<bool Gate, bool Grouped = false>
static __global__ void engine_routed_q8(const block_q8_0 *w, const block_q8_1 *x, float *out,
                                      const int32_t *ids, ggml_cuda_mm_fusion_args_device f,
                                      int rows, int blocks, int sw, int sx, int64_t so, int64_t si,
                                      int64_t expert_stride, int input_stride, int64_t output_stride) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const int token = blockIdx.z;
    const bool shared = Gate && f.shared_up && blockIdx.y == gridDim.y - 1;
    const int ch = shared ? 0 : blockIdx.y;
    const int id = shared ? 0 : ids[token * si + ch];
    float *dst = shared ? f.shared_dst + token * f.shared_stride_col_dst : out + token * so + ch * output_stride;
    if (id < 0) {
        if (threadIdx.x == 0) dst[row] = 0.0f;
        return;
    }
    const int64_t offset = id * expert_stride + row * sw;
    if constexpr (Grouped) {
        if (!shared) {
            int slots[3];
            const int count = engine_group(engine_matches(ids, si, id), token * 8 + ch, slots);
            if (!count) return;
            if (count == 3) {
                engine_group_rows<3, Gate>(slots, row, w, x, out, f.gate, offset, blocks, sx, so, input_stride, output_stride);
                return;
            }
            if (count == 2) {
                engine_group_rows<2, Gate>(slots, row, w, x, out, f.gate, offset, blocks, sx, so, input_stride, output_stride);
                return;
            }
        }
    }
    x += token * sx + ch * input_stride;
    if (shared) w = static_cast<const block_q8_0 *>(f.shared_up);
    float up[1] = {};
    engine::verify_q8_lane<1, false>(w + offset, x, blocks, sx, threadIdx.x, up);
    float value = warp_reduce_sum<32, true>(up[0]);
    if constexpr (Gate) {
        const auto *g = static_cast<const block_q8_0 *>(shared ? f.shared_gate : f.gate);
        float gate[1] = {};
        engine::verify_q8_lane<1, false>(g + offset, x, blocks, sx, threadIdx.x, gate);
        value = (value + 0.0f) * ggml_cuda_op_silu_single(warp_reduce_sum<32, true>(gate[0]) + 0.0f);
    }
    if (threadIdx.x == 0) dst[row] = value;
}
