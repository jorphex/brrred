#pragma once

#include "moe.hpp"
#include "kernels/q8_verify.hpp"
#include "kernels/q8_prefill.hpp"

namespace engine::swift {
// gfx1201 DPP row_xmask selects the same XOR partner within each 16-lane row.
template<int Step>
static __device__ __forceinline__ float add_xor(float x) {
    const int bits = __builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x160 + Step, 15, 15, true);
    return x + __int_as_float(bits);
}

static __device__ __forceinline__ float sum8(float x) {
    return add_xor<4>(add_xor<2>(add_xor<1>(x)));
}

static __device__ __forceinline__ float sum32(float x) {
    x = add_xor<8>(sum8(x));
    // Identity selectors in the opposite row give lane XOR 16.
    const int bits = __builtin_amdgcn_permlanex16(0, __float_as_int(x), 0x76543210, 0xfedcba98, false, true);
    return x + __int_as_float(bits);
}

static __device__ void pack(float value, Activation *blocks, int i) {
    const int lane=threadIdx.x%32;
    float peak=isfinite(value)?fabsf(value):INFINITY;
#pragma unroll
    for(int step=1;step<32;step*=2) peak=fmaxf(peak,__shfl_xor(peak,step,32));
    float scale=activation_scale(peak);
    int q=scale>0.f?int(roundf(value/scale)):0;
    blocks[i/32].qs[lane]=int8_t(q);
    if(!lane) blocks[i/32].data={_Float16(scale),0};
}

static __global__ void encode(const float *x, Activation *blocks) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    pack(x[i], blocks, i);
}
} // namespace engine::swift
