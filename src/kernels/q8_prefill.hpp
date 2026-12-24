#pragma once

#include <type_traits>

namespace engine {

// Stock multi-token Q8_0 keeps a single FMA chain per lane. A wave
// consumes eight blocks per iteration, including for routed experts.
template<int Columns, class Weight, class Input, class Stride>
#ifdef __HIP__
__host__ __device__ __forceinline__
#else
inline
#endif
void prefill_q8_lane(const Weight *weights, const Input *inputs, int blocks, Stride stride,
                     int lane, float (&sums)[Columns]) {
    static_assert(sizeof(Weight) == 34 && sizeof(Input) == 36);
    const int offset = (lane % 4) * 8;
    for (int b = lane / 4; b < blocks; b += 8) {
        const auto &w = weights[b];
#ifdef __HIP_DEVICE_COMPILE__
        int v[2];
        __builtin_memcpy(v, w.qs + offset, sizeof(v));
#endif
#ifdef __HIP__
#pragma unroll
#endif
        for (int j = 0; j < Columns; ++j) {
            auto index = b;
            if constexpr (std::is_pointer_v<Stride>) index += stride[j];
            else index += j * stride;
            const auto &x = inputs[index];
            int dot = 0;
#ifdef __HIP_DEVICE_COMPILE__
            int u[2];
            __builtin_memcpy(u, x.qs + offset, sizeof(u));
            dot = __builtin_amdgcn_sudot4(true, v[0], true, u[0], dot, false);
            dot = __builtin_amdgcn_sudot4(true, v[1], true, u[1], dot, false);
#else
            for (int i = offset; i < offset + 8; ++i) dot += int(w.qs[i]) * int(x.qs[i]);
#endif
            const float scale = float(w.d) * float(x.data.d);
            sums[j] = __builtin_fmaf(scale, float(dot), sums[j]);
        }
    }
}

} // namespace engine
