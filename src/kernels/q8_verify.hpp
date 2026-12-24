#pragma once

#include <type_traits>

namespace engine {

// One wave owns a row. Each lane emulates the same lane of eight successive
// reference waves. Finish each strided FMA chain before adding its partial sum.
template<int Columns, bool Long, bool SingleGroup = false, class Weight, class Input, class Stride>
#ifdef __HIP__
__host__ __device__ __forceinline__
#else
inline
#endif
void verify_q8_lane(const Weight *weights, const Input *inputs, int blocks, Stride stride,
                    int lane, float (&sums)[Columns]) {
    static_assert(sizeof(Weight) == 34 && sizeof(Input) == 36);
    const int offset = (lane % 4) * 8;
    for (int group = 0; group < (Long ? 64 : blocks); group += 8) {
        float part[Columns] = {};
        for (int b = group + lane / 4; b < blocks; b += 64) {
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
                part[j] = __builtin_fmaf(scale, float(dot), part[j]);
            }
            if constexpr (!Long) break;
        }
        if constexpr (SingleGroup) {
            static_assert(Long);
            for (int j = 0; j < Columns; ++j) sums[j] = part[j];
            return;
        }
        for (int j = 0; j < Columns; ++j) sums[j] += part[j];
    }
}

} // namespace engine
