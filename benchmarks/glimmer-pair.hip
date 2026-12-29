#include <hip/hip_runtime.h>
#include "models/glimmer/draft.hpp"
#include "models/glimmer/packed.hpp"

namespace engine::glimmer {
#include "models/glimmer/muse_tile.cuh"

namespace muse {
template<int Tiles>
static __global__ __launch_bounds__(256) void project_tiles(const Tile *__restrict__ weights,
                                                           const Activation *__restrict__ input,
                                                           float *__restrict__ output,int count) {
    const int lane=threadIdx.x,wave=threadIdx.y,r=lane%16,half=lane/16;
    float sums[Tiles][8]{},offset[Tiles][8]{};
#pragma unroll 1
    for(int block=0;block<count;++block) {
        const auto &w=weights[blockIdx.x*count+block];
        const Quad header=w.header[r],q=w.data[r][wave];
        Quad pairs[Tiles];
        float scales[Tiles];
#pragma unroll
        for(int t=0;t<Tiles;++t) {
            const auto *x=input+strips*(t*count+block);
            pairs[t]=strip(x,2*wave+half,r);
            scales[t]=__builtin_bit_cast(float,scale_bits(x,r));
        }
        Quad corrections[Tiles];
        if(wave==0) {
#pragma unroll
            for(int t=0;t<Tiles;++t) {
                const auto *x=input+strips*(t*count+block);
                corrections[t]=strip(x,16,r);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        const auto f=factors(header);
        const Split b[2]={weight<true>(q,f,0,half),weight<true>(q,f,1,half)};
#pragma unroll
        for(int t=0;t<Tiles;++t) {
            const Quad pair=pairs[t];
            const float scale=scales[t];
            Vec lo{},hi{};
#pragma unroll
            for(int k=0;k<2;++k) {
                const auto a=activation(pair,k);
                lo=mma(a,b[k].lo,lo);
                hi=mma(a,b[k].hi,hi);
            }
            float d[8];
#pragma unroll
            for(int i=0;i<8;++i) {
                d[i]=__shfl(scale,token(lane,i),32);
                sums[t][i]+=f.d*d[i]*float(lo[i]+16*hi[i]);
            }
            if(wave==0) {
                const Bytes m=half ? Bytes{} : f.minima;
                const auto corr=corrections[t];
                const Vec low=mma<false>({corr.word[0],corr.word[1]},m);
                const Vec high=mma({corr.word[2],corr.word[3]},m);
#pragma unroll
                for(int i=0;i<8;++i) offset[t][i]-=f.m*d[i]*float(low[i]+256*high[i]);
            }
        }
    }
    __shared__ Shared shared[Tiles];
#pragma unroll
    for(int t=0;t<Tiles;++t)
#pragma unroll
        for(int i=0;i<8;++i)
            shared[t].sums[wave][i][lane]=wave==0 ? offset[t][i]+sums[t][i] : sums[t][i];
    __syncthreads();
#pragma unroll
    for(int t=0;t<Tiles;++t)
        output[t*gridDim.x*256+address(blockIdx.x,gridDim.x,lane,wave)]=shared[t].reduce(lane,wave);
}

void project_pair(hipStream_t stream,int groups,const Tile *w,const Activation *x,float *y,int blocks) {
    project_tiles<2><<<groups,dim3(32,8),0,stream>>>(w,x,y,blocks);
}
#ifdef ENGINE_GLIMMER_LONG
using Half2=_Float16 __attribute__((ext_vector_type(2)));
using Half8=_Float16 __attribute__((ext_vector_type(8)));
using Float8=float __attribute__((ext_vector_type(8)));

// One 512-byte span per WMMA input, in [chunk][block][wave][p][tile][lane] order.
static __device__ __forceinline__ int half_index(int chunk,int blocks,int block,int wave,int p,int tile,int lane) {
    return (((((chunk*blocks+block)*4+wave)*4+p)*4+tile)*32+lane)*8;
}

static __global__ void pack_half_kernel(const float *__restrict__ input,_Float16 *__restrict__ packed,int *error) {
    const int slice=threadIdx.x,r=threadIdx.y,block=blockIdx.x,blocks=gridDim.x;
    const int tile=blockIdx.y%4,chunk=blockIdx.y/4,lane=16*(slice%2)+r;
    const float *x=input+((blockIdx.y*16+r)*blocks+block)*256+slice;
    bool invalid=false;
#pragma unroll
    for(int p=0;p<4;++p) {
        Half8 a;
#pragma unroll
        for(int g=0;g<2;++g)
#pragma unroll
            for(int j=0;j<4;++j) {
                const _Float16 v=_Float16(x[(2*p+g)*32+8*j]);
                invalid|=!isfinite(float(v));
                // The two halves of a masked word hold bytes j and j+2.
                a[4*g+2*(j%2)+j/2]=v;
            }
        const int at=half_index(chunk,blocks,block,slice/2,p,tile,lane);
        __builtin_memcpy(__builtin_assume_aligned(packed+at,16),&a,sizeof(a));
    }
    if(invalid) atomicExch(error,1);
}

static __global__ void activate_pack_half_kernel(const float *__restrict__ gate,const float *__restrict__ up,
                                                 _Float16 *__restrict__ packed,int *error) {
    const int slice=threadIdx.x,r=threadIdx.y,block=blockIdx.x,blocks=gridDim.x;
    const int tile=blockIdx.y%4,chunk=blockIdx.y/4,lane=16*(slice%2)+r;
    const size_t base=(size_t(blockIdx.y*16+r)*blocks+block)*256+slice;
    const float *gp=gate+base,*up_p=up+base;
    bool invalid=false;
#pragma unroll
    for(int p=0;p<4;++p) {
        Half8 a;
#pragma unroll
        for(int g=0;g<2;++g)
#pragma unroll
            for(int j=0;j<4;++j) {
                const int idx=(2*p+g)*32+8*j;
                const float gv=gp[idx];
                const float act=__fdiv_rn(gv,1.f+vector_exp(-gv))*up_p[idx];
                const _Float16 v=_Float16(act);
                invalid|=!isfinite(float(v));
                a[4*g+2*(j%2)+j/2]=v;
            }
        const int at=half_index(chunk,blocks,block,slice/2,p,tile,lane);
        __builtin_memcpy(__builtin_assume_aligned(packed+at,16),&a,sizeof(a));
    }
    if(invalid) atomicExch(error,1);
}

static __global__ void apply_gate_pack_half_kernel(const float *__restrict__ ctx,const float *__restrict__ gate,
                                                   const double *__restrict__ powers,_Float16 *__restrict__ packed,int *error) {
    const int slice=threadIdx.x,r=threadIdx.y,block=blockIdx.x,blocks=gridDim.x;
    const int tile=blockIdx.y%4,chunk=blockIdx.y/4,lane=16*(slice%2)+r;
    const size_t base=(size_t(blockIdx.y*16+r)*blocks+block)*256+slice;
    const float *cp=ctx+base,*gp=gate+base;
    bool invalid=false;
#pragma unroll
    for(int p=0;p<4;++p) {
        Half8 a;
#pragma unroll
        for(int g=0;g<2;++g)
#pragma unroll
            for(int j=0;j<4;++j) {
                const int idx=(2*p+g)*32+8*j;
                const float val=cp[idx]*__fdiv_rn(1.f,1.f+gate_exp(-gp[idx],powers));
                const _Float16 v=_Float16(val);
                invalid|=!isfinite(float(v));
                a[4*g+2*(j%2)+j/2]=v;
            }
        const int at=half_index(chunk,blocks,block,slice/2,p,tile,lane);
        __builtin_memcpy(__builtin_assume_aligned(packed+at,16),&a,sizeof(a));
    }
    if(invalid) atomicExch(error,1);
}

void pack_half(hipStream_t stream,const float *input,_Float16 *packed,int blocks,int width,int *error) {
    require(width==16 || width==32 || width==64 || width==128,"Glimmer half pack");
    pack_half_kernel<<<dim3(blocks,width/16),dim3(8,16),0,stream>>>(input,packed,error);
}

void activate_pack_half(hipStream_t stream,const float *gate,const float *up,_Float16 *packed,int blocks,int width,int *error) {
    require(width==16 || width==32 || width==64 || width==128,"Glimmer half activate pack");
    activate_pack_half_kernel<<<dim3(blocks,width/16),dim3(8,16),0,stream>>>(gate,up,packed,error);
}

void apply_gate_pack_half(hipStream_t stream,const float *ctx,const float *gate,const double *powers,_Float16 *packed,int blocks,int width,int *error) {
    require(width==16 || width==32 || width==64 || width==128,"Glimmer half gate pack");
    apply_gate_pack_half_kernel<<<dim3(blocks,width/16),dim3(8,16),0,stream>>>(ctx,gate,powers,packed,error);
}

// At 1024 the FP16 spacing is exactly one. Insert two unsigned integers
// in the mantissas, then remove the bias before applying either Q4_K scale.
static __device__ __forceinline__ Half2 half_digits(uint32_t bits) {
    return __builtin_bit_cast(Half2,0x64006400u|bits)-_Float16(1024);
}

static __device__ __forceinline__ Half2 half_coeffs(uint32_t bytes) {
    return half_digits((bytes&63u)|((bytes<<8)&0x003f0000u));
}

static __device__ __forceinline__ Half8 half_weight(uint32_t word,Half2 d,Half2 m) {
    const Half2 a=half_digits(word&0x000f000fu);
    const Half2 b=half_digits((word>>8)&0x000f000fu);
    const Half2 c=half_digits((word>>4)&0x000f000fu);
    const Half2 e=half_digits((word>>12)&0x000f000fu);
    const Half2 v0=__builtin_elementwise_fma(a,d.xx,-m.xx);
    const Half2 v1=__builtin_elementwise_fma(b,d.xx,-m.xx);
    const Half2 v2=__builtin_elementwise_fma(c,d.yy,-m.yy);
    const Half2 v3=__builtin_elementwise_fma(e,d.yy,-m.yy);
    return Half8{v0[0],v0[1],v1[0],v1[1],v2[0],v2[1],v3[0],v3[1]};
}

// Shared device body for one workgroup decoding `cols` weight tiles for 16 * Tiles input rows.
template<int Tiles, int Cols = (Tiles == 8 ? 2 : 1)>
static __device__ __forceinline__ void project_half_body(const Tile *__restrict__ weights,
                                                         const _Float16 *__restrict__ packed,
                                                         float *__restrict__ out, int blocks,
                                                         int group, int groups) {
    const int lane=threadIdx.x,wave=threadIdx.y,r=lane%16,slice=2*wave+lane/16;
    constexpr int cols=Cols;
    Float8 acc[cols][Tiles]{};
#pragma unroll 1
    for(int block=0;block<blocks;++block) {
        Quad q[cols];
        Factors scale[cols];
        Half2 pair[cols];
#pragma unroll
        for(int c=0;c<cols;++c) {
            const auto &w=weights[(group+c)*blocks+block];
            const Quad header=w.header[r];
            q[c]=w.data[r][slice];
            scale[c]=factors(header);
            pair[c]=__builtin_bit_cast(Half2,header.word[0]);
        }
        Half8 next[4];
        const auto *first=packed+size_t(block)*16384+wave*4096+lane*8;
        if constexpr(Tiles==8) {
#pragma unroll
            for(int t=0;t<4;++t)
                __builtin_memcpy(&next[t],__builtin_assume_aligned(first+t*256,16),sizeof(Half8));
        }
#pragma unroll
        for(int p=0;p<4;++p) {
            Half8 a[Tiles];
#pragma unroll
            for(int t=0;t<Tiles;++t) {
                if constexpr(Tiles==8) {
                    if(t<4) {
                        a[t]=next[t];
                    } else {
                        const auto *src=first+size_t(blocks)*16384+p*1024+(t-4)*256;
                        __builtin_memcpy(&a[t],__builtin_assume_aligned(src,16),sizeof(Half8));
                    }
                } else {
                    const int at=half_index(t/4,blocks,block,wave,p,t%4,lane);
                    __builtin_memcpy(&a[t],__builtin_assume_aligned(packed+at,16),sizeof(Half8));
                }
            }
            if constexpr(Tiles==8) {
                // Fetch the next 64-row chunk before decoding this pair of weights.
                if(p<3) {
#pragma unroll
                    for(int t=0;t<4;++t) {
                        const auto *src=first+(p+1)*1024+t*256;
                        __builtin_memcpy(&next[t],__builtin_assume_aligned(src,16),sizeof(Half8));
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for(int c=0;c<cols;++c) {
                const auto f=scale[c];
                const Half2 dm=pair[c];
                const int shift=16*(p%2);
                const Half2 d=dm.xx*half_coeffs(f.scales[p/2]>>shift);
                const Half2 m=dm.yy*half_coeffs((p<2 ? f.minima.x : f.minima.y)>>shift);
                const Half8 b=half_weight(q[c].word[p],d,m);
#pragma unroll
                for(int t=0;t<Tiles;++t)
                    acc[c][t]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[t],b,acc[c][t]);
            }
        }
    }
    // Reuse the same 16 KiB of LDS after all waves finish reading the first chunk.
    constexpr int step=Tiles<4 ? Tiles : 4;
    __shared__ float partial[4][4][8][32];
#pragma unroll
    for(int chunk=0;chunk<cols*Tiles;chunk+=step) {
        const int c=chunk/Tiles,first=chunk%Tiles;
        if(chunk) __syncthreads();
#pragma unroll
        for(int t=0;t<step;++t)
#pragma unroll
            for(int i=0;i<8;++i) partial[t][wave][i][lane]=acc[c][first+t][i];
        __syncthreads();
#pragma unroll
        for(int t=0;t<step;++t)
#pragma unroll
            for(int k=0;k<2;++k) {
                const int i=wave+4*k;
                float value=partial[t][0][i][lane];
#pragma unroll
                for(int j=1;j<4;++j) value+=partial[t][j][i][lane];
                out[(first+t)*groups*256+address(group+c,groups,lane,i)]=value;
            }
    }
}

template<int Tiles, int Cols = (Tiles == 8 ? 2 : 1)>
static __global__ __launch_bounds__(128) void project_half_kernel(const Tile *__restrict__ weights,
                                                                 const _Float16 *__restrict__ packed,
                                                                 float *__restrict__ out,int blocks) {
    constexpr int cols=Cols;
    project_half_body<Tiles, Cols>(weights,packed,out,blocks,cols*int(blockIdx.x),cols*int(gridDim.x));
}

template<int Tiles>
static __global__ __launch_bounds__(128) void project_half_pair_kernel(
    const Tile *__restrict__ w0,float *__restrict__ o0,int g0,
    const Tile *__restrict__ w1,float *__restrict__ o1,int g1,
    const _Float16 *__restrict__ packed,int blocks) {
    constexpr int cols=Tiles==8 ? 2 : 1;
    const int n0=g0/cols, idx=int(blockIdx.x);
    if(idx<n0) project_half_body<Tiles>(w0,packed,o0,blocks,cols*idx,g0);
    else project_half_body<Tiles>(w1,packed,o1,blocks,cols*(idx-n0),g1);
}

template<int Tiles>
static __global__ __launch_bounds__(128) void project_half_qkvg_kernel(
    const Tile *__restrict__ wq,float *__restrict__ oq,int gq,
    const Tile *__restrict__ wk,float *__restrict__ ok,int gk,
    const Tile *__restrict__ wv,float *__restrict__ ov,int gv,
    const Tile *__restrict__ wg,float *__restrict__ og,int gg,
    const _Float16 *__restrict__ packed,int blocks) {
    constexpr int cols=Tiles==8 ? 2 : 1;
    const int nq=gq/cols, nk=gk/cols, nv=gv/cols;
    int idx=int(blockIdx.x);
    if(idx<nq) { project_half_body<Tiles>(wq,packed,oq,blocks,cols*idx,gq); return; }
    idx-=nq;
    if(idx<nk) { project_half_body<Tiles>(wk,packed,ok,blocks,cols*idx,gk); return; }
    idx-=nk;
    if(idx<nv) { project_half_body<Tiles>(wv,packed,ov,blocks,cols*idx,gv); return; }
    idx-=nv;
    project_half_body<Tiles>(wg,packed,og,blocks,cols*idx,gg);
}

void project_half(hipStream_t stream,int groups,const Tile *w,const _Float16 *packed,float *out,int blocks,int width) {
    require(width==16 || width==32 || width==64 || width==128,"Glimmer half projection");
    require(width!=128 || groups%2==0,"Glimmer paired output groups");
    if(width==128) {
        if(groups<=512) project_half_kernel<8,1><<<groups,dim3(32,4),0,stream>>>(w,packed,out,blocks);
        else project_half_kernel<8,2><<<groups/2,dim3(32,4),0,stream>>>(w,packed,out,blocks);
    }
    else if(width==64) project_half_kernel<4><<<groups,dim3(32,4),0,stream>>>(w,packed,out,blocks);
    else if(width==32) project_half_kernel<2><<<groups,dim3(32,4),0,stream>>>(w,packed,out,blocks);
    else project_half_kernel<1><<<groups,dim3(32,4),0,stream>>>(w,packed,out,blocks);
}

void project_half_pair(hipStream_t stream,const Tile *w0,float *o0,int g0,
                       const Tile *w1,float *o1,int g1,const _Float16 *packed,int blocks,int width) {
    require(width==16 || width==32 || width==64 || width==128,"Glimmer half pair projection");
    if(width==128) project_half_pair_kernel<8><<<(g0+g1)/2,dim3(32,4),0,stream>>>(w0,o0,g0,w1,o1,g1,packed,blocks);
    else if(width==64) project_half_pair_kernel<4><<<g0+g1,dim3(32,4),0,stream>>>(w0,o0,g0,w1,o1,g1,packed,blocks);
    else if(width==32) project_half_pair_kernel<2><<<g0+g1,dim3(32,4),0,stream>>>(w0,o0,g0,w1,o1,g1,packed,blocks);
    else project_half_pair_kernel<1><<<g0+g1,dim3(32,4),0,stream>>>(w0,o0,g0,w1,o1,g1,packed,blocks);
}

void project_half_qkvg(hipStream_t stream,const Tile *wq,float *oq,int gq,
                       const Tile *wk,float *ok,int gk,const Tile *wv,float *ov,int gv,
                       const Tile *wg,float *og,int gg,const _Float16 *packed,int blocks,int width) {
    require(width==16 || width==32 || width==64 || width==128,"Glimmer half qkvg projection");
    if(width==128) project_half_qkvg_kernel<8><<<(gq+gk+gv+gg)/2,dim3(32,4),0,stream>>>(wq,oq,gq,wk,ok,gk,wv,ov,gv,wg,og,gg,packed,blocks);
    else if(width==64) project_half_qkvg_kernel<4><<<gq+gk+gv+gg,dim3(32,4),0,stream>>>(wq,oq,gq,wk,ok,gk,wv,ov,gv,wg,og,gg,packed,blocks);
    else if(width==32) project_half_qkvg_kernel<2><<<gq+gk+gv+gg,dim3(32,4),0,stream>>>(wq,oq,gq,wk,ok,gk,wv,ov,gv,wg,og,gg,packed,blocks);
    else project_half_qkvg_kernel<1><<<gq+gk+gv+gg,dim3(32,4),0,stream>>>(wq,oq,gq,wk,ok,gk,wv,ov,gv,wg,og,gg,packed,blocks);
}
#endif
} // namespace muse
} // namespace engine::glimmer
