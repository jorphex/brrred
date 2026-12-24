#include "runtime.hpp"
#include "selection.hpp"

namespace engine::swift {

static __device__ __forceinline__ Pick reduce(Pick p) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        Pick q{__shfl_xor(p.bits, offset), __shfl_xor(p.id, offset), __shfl_xor(p.flags, offset)};
        p = merge_pick(p, q);
    }
    return p;
}

template<bool Last>
static __global__ void select_rows(const float *logits, Pick *workspace) {
    const int row = blockIdx.y, tid = threadIdx.x;
    __shared__ Pick waves[8];
    Pick p;
    if constexpr (Last) {
        p = workspace[row * 256 + tid];
    } else {
        const float *x = logits + row * vocab;
        const int start = blockIdx.x * 256 + tid;
        p = score(__float_as_uint(x[start]), start);
        for (int i = start + 65536; i < vocab; i += 65536)
            p = merge_pick(p, score(__float_as_uint(x[i]), i));
    }
    p = reduce(p);
    if (tid % 32 == 0) waves[tid / 32] = p;
    __syncthreads();
    if (tid < 32) {
        p = reduce(waves[tid % 8]);
        if (!tid) workspace[Last ? max_rows * 256 + row : row * 256 + blockIdx.x] = p;
    }
}

// Striding IDs across tiles spreads adjacent high-ranking vocabulary entries.
static __global__ void select_tiles(const float *x, Tile *out) {
    const int tile = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (tile >= tiles) return;
    const int row = blockIdx.y;
    Pick v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int id = tile + tiles * (32*i + lane);
        v[i] = score(__float_as_uint(x[row * vocab + id]), id);
    }
#pragma unroll
    for (int r = 0; r <= kept; ++r) {
        Pick p = v[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) p = merge_pick(p, v[i]);
        p = reduce(p);
        if (!lane) out[row * tiles + tile].rank[r] = p;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (v[i].id == p.id) v[i].bits = 0xff800000u;
    }
}

void Selection::run(const hip::Stream &s, const hip::Buffer<float> &x, int rows, bool seeded, int first) {
    if (rows < 1 || rows > max_rows || first < 0 || first > max_rows-rows || x.size() < size_t((first+rows)*vocab))
        throw std::invalid_argument("invalid score rows");
    const auto *scores=x.data()+first*vocab;
    if (seeded) {
        select_tiles<<<dim3((tiles+3)/4, rows), 128, 0, s.get()>>>(scores, groups.data());
    } else {
        select_rows<false><<<dim3(256, rows), 256, 0, s.get()>>>(scores, picks.data());
        hip::check(hipGetLastError());
        select_rows<true><<<dim3(1, rows), 256, 0, s.get()>>>(scores, picks.data());
    }
    hip::check(hipGetLastError());
}
} // namespace engine::swift
