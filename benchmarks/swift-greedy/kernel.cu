#include <hip/hip_runtime.h>
#include "pick.h"
static __device__ __forceinline__ Pick reduce(Pick p) {
#pragma unroll
    for(int offset=16;offset;offset>>=1) {
        Pick q{__shfl_xor(p.bits,offset,32),__shfl_xor(p.id,offset,32),__shfl_xor(p.flags,offset,32)};
        p=merge_pick(p,q);
    }
    return p;
}
template<bool last>
static __global__ void select_rows(const float *logits, Pick *workspace) {
    const int row=blockIdx.y, tid=threadIdx.x;
    __shared__ Pick waves[8];
    Pick p;
    if constexpr(last) {
        p=workspace[row*256+tid];
    } else {
        const float *x=logits+row*248320;
        const int start=blockIdx.x*256+tid;
        p=score(__float_as_uint(x[start]),start);
        for(int i=start+65536;i<248320;i+=65536)
            p=merge_pick(p,score(__float_as_uint(x[i]),i));
    }
    p=reduce(p);
    if(tid%32==0) waves[tid/32]=p;
    __syncthreads();
    if(tid<32) {
        p=reduce(waves[tid%8]);
        if(!tid) workspace[last?7*256+row:row*256+blockIdx.x]=p;
    }
}
extern "C" hipError_t select_logits(const float *logits, int rows, Pick *workspace, hipStream_t stream) {
    if(rows<1 || rows>7) return hipErrorInvalidValue;
    select_rows<false><<<dim3(256,rows),256,0,stream>>>(logits,workspace);
    auto e=hipGetLastError();
    if(e!=hipSuccess) return e;
    select_rows<true><<<dim3(1,rows),256,0,stream>>>(logits,workspace);
    return hipGetLastError();
}
