#include <hip/hip_runtime.h>
#include "q8.hpp"

using engine::Q8Block;

// Offline candidates only. Grid (rows, selected experts), exactly 32 threads.
// Inputs [batch, blocks*32], output [selection, batch, rows].
template<unsigned Batch>
__device__ void project(const Q8Block *weights, const float *input, const unsigned *ids,
                        unsigned blocks, float *output) {
    unsigned lane = threadIdx.x;
    unsigned row = blockIdx.x;
    unsigned pick = blockIdx.y;
    unsigned rows = gridDim.x;
    float sums[Batch] = {};
    engine::project_lane(weights, input, blocks, rows, ids ? ids[pick] : 0, row, lane, sums);
    for (unsigned j = 0; j < Batch; ++j) {
        for (unsigned stride = 16; stride; stride >>= 1) {
            sums[j] += __shfl_down(sums[j], stride, 32);
        }
        if (!lane) output[(std::size_t(pick) * Batch + j)*rows + row] = sums[j];
    }
}

extern "C" __global__ void q8_vector(const Q8Block *w, const float *x, unsigned blocks, float *y) {
    project<1>(w, x, nullptr, blocks, y);
}

extern "C" __global__ void q8_experts(const Q8Block *w, const float *x, const unsigned *ids,
                                      unsigned blocks, float *y) {
    project<1>(w, x, ids, blocks, y);
}

extern "C" __global__ void q8_seven(const Q8Block *w, const float *x, unsigned blocks, float *y) {
    project<7>(w, x, nullptr, blocks, y);
}

extern "C" __global__ void q8_eight(const Q8Block *w, const float *x, unsigned blocks, float *y) {
    project<8>(w, x, nullptr, blocks, y);
}

// Native wave32 fragments, one 16x16x16 operation. No matrix packing assumed.
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));

extern "C" __global__ void wmma_fragment(const Half8 *a, const Half8 *b, Float8 *acc) {
    unsigned lane = threadIdx.x;
    acc[lane] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[lane], b[lane], acc[lane]);
}
