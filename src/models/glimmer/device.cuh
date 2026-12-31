#pragma once
#include "hip/runtime.hpp"
#include "draft.hpp"
#include <memory>
#include <thread>
#include "packed.hpp"

namespace engine::glimmer {
using engine::hip::Buffer;
using engine::hip::check;
#include "muse_tile.cuh"

// A group of eight lanes preserves the eight ordered FP32 sums of the generic dot.
static __device__ inline int dot4(uint32_t a,uint32_t b) {
    return __builtin_amdgcn_sudot4(false,a,true,b,0,false);
}
struct Slice {Quad pair[2]; uint32_t lo[2],hi[2]; float d;};
template<int N, typename OutT = float>
static __device__ __forceinline__ void dot_rows(const Tile *weights,const Activation *input,OutT *out,int blocks,int width,unsigned group,unsigned stride) {
    const int row=group*16+threadIdx.x/8, r16=row%16, lane=threadIdx.x%8;
    float sum[N]{}, result[N]{};
    for(int i=0;i<blocks;++i) {
        const Tile &w=weights[group*blocks+i];
        // Hoist weight header/data load & scale/minima unpack ONCE across all N tokens!
        const Quad header=w.header[r16], q=w.data[r16][lane];
        const uint32_t a=header.word[1], b=header.word[2], c=header.word[3];
        const uint32_t scales[2]={a&0x3f3f3f3fu,(c&0x0f0f0f0fu)|((a>>2)&0x30303030u)};
        const uint32_t m0=b&0x3f3f3f3fu, m1=((c>>4)&0x0f0f0f0fu)|((b>>2)&0x30303030u);
        _Float16 d[2];
        __builtin_memcpy(d,header.word,4);
        const float d0=float(d[0]), d1=float(d[1]);

        Quad pair[N][2];
        float xd[N];
        #pragma unroll
        for(int j=0;j<N;++j) {
            const int t=min(int(N==8?blockIdx.x:blockIdx.y)*N+j,width-1);
            const auto &x=input[t*blocks+i];
            pair[j][0]=x.lane[lane][0];
            pair[j][1]=x.lane[lane][1];
            xd[j]=x.d;
        }
        // Keep the wide loads together. Interleaving each row with its dot serializes them.
        if constexpr(N>=7) __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for(int j=0;j<N;++j) {
            int total=0;
            #pragma unroll
            for(int k=0;k<4;++k) {
                const uint32_t s=scales[k/2]>>(16*(k%2));
                const auto &v=pair[j][k/2].word;
                total+=__mul24(int(s&63),dot4(q.word[k]&0x0f0f0f0fu,v[2*(k%2)]));
                total+=__mul24(int((s>>8)&63),dot4((q.word[k]>>4)&0x0f0f0f0fu,v[2*(k%2)+1]));
            }
            sum[j]+=d0*xd[j]*total;
        }
        // Only lane 0 uses result[j], so only lane 0 loads lo/hi and computes correction (-32 VGPRs at N=8)!
        if(!lane) {
            #pragma unroll
            for(int j=0;j<N;++j) {
                const int t=min(int(N==8?blockIdx.x:blockIdx.y)*N+j,width-1);
                const auto &x=input[t*blocks+i];
                const int correction=dot4(x.lo[0],m0)+dot4(x.lo[1],m1)+256*(dot4(m0,x.hi[0])+dot4(m1,x.hi[1]));
                result[j]-=d1*xd[j]*correction;
            }
        }
    }
    #pragma unroll
    for(int j=0;j<N;++j) {
        #pragma unroll
        for(int i=0;i<8;++i) result[j]+=__shfl(sum[j],i,8);
        const int t=(N==8?blockIdx.x:blockIdx.y)*N+j;
        if(!lane && t<width) out[t*stride+row]=OutT(result[j]);
    }
}

template<int N, typename OutT = float>
__global__ void glimmer_dot(const Tile *weights,const Activation *input,OutT *out,int blocks,int width) {
    dot_rows<N, OutT>(weights,input,out,blocks,width,blockIdx.x,gridDim.x*16);
}

template<int N, typename OutT = float>
__global__ void glimmer_dot(const Tile *weights,const Activation *input,OutT *out,int blocks,int width,unsigned stride) {
    static_assert(N==8);
    dot_rows<N, OutT>(weights,input,out,blocks,width,blockIdx.y,stride);
}

struct ProjectionPair { const Tile *weight; float *out; };
static constexpr int query_tiles=heads*dim/16, kv_tiles=kv/16;

template<int N>
static __global__ void qkvg(ProjectionPair q,ProjectionPair k,ProjectionPair v,ProjectionPair gate,
                            const Activation *input) {
    static_assert(N==1 || N==5 || N==8);
    int tile=N==8 ? blockIdx.y : blockIdx.x;
    unsigned stride=heads*dim;
    ProjectionPair p=q;
    if(tile>=query_tiles+2*kv_tiles) {
        p=gate;
        tile-=query_tiles+2*kv_tiles;
    } else if(tile>=query_tiles+kv_tiles) {
        p=v;
        stride=kv;
        tile-=query_tiles+kv_tiles;
    } else if(tile>=query_tiles) {
        p=k;
        stride=kv;
        tile-=query_tiles;
    }
    dot_rows<N>(p.weight,input,p.out,hidden/256,N,tile,N==1?0:stride);
}

#ifdef ENGINE_GLIMMER_LONG
static constexpr int ff_tiles=ff/16;
template<int N>
static __global__ void ff_gate_up_dot(ProjectionPair gate,ProjectionPair up,const Activation *input) {
    static_assert(N==1 || N==5 || N==8);
    int tile=N==8 ? blockIdx.y : blockIdx.x;
    ProjectionPair p=gate;
    if(tile>=ff_tiles) {
        p=up;
        tile-=ff_tiles;
    }
    dot_rows<N>(p.weight,input,p.out,hidden/256,N,tile,N==1?0:ff);
}
#endif

struct Attention {
    int pos,width,stride,groups;
    bool sliding,causal;
    __device__ int end(int t) const {return pos+(causal?t+1:width);}
    __device__ int length(int t) const {return visible(pos+t+1,sliding)+(causal?0:width-1-t);}
    __device__ int offset(int t,int h,int row) const {
        return (cache_slot(end(t)-length(t)+row,sliding)*groups+h/(heads/groups))*dim;
    }
};

#ifdef ENGINE_GLIMMER_F16
#include "flash.cuh"

static __host__ __device__ int cache_half(int slot,int j,bool value,int count=2) {
    const int col=j%dim;
    const int base=(slot/16*count+j/dim)*16*dim;
    return base+(value ? col*16+slot%16 : col/8*128+slot%16*8+col%8);
}

#ifdef ENGINE_GLIMMER_LONG
template<int Groups=2>
#endif
static __global__ void store_kv(_Float16 *keys,_Float16 *vals,const float *k,const float *v,
                                int pos,bool sliding,int *error) {
#ifndef ENGINE_GLIMMER_LONG
    constexpr int Groups=2;
#endif
    int j=threadIdx.x,i=blockIdx.x*Groups*dim+j;
    int slot=cache_slot(pos+blockIdx.x,sliding);
    _Float16 key=k[i],value=v[i];
    if(!isfinite(float(key)) || !isfinite(float(value))) atomicExch(error,1);
    keys[cache_half(slot,j,false,Groups)]=key;
    vals[cache_half(slot,j,true,Groups)]=value;
}
#else
static __global__ void store_keys(float *dst,const float *src,int pos,bool sliding) {
    int j=4*threadIdx.x,slot=cache_slot(pos+blockIdx.x,sliding);
    __builtin_memcpy(dst+key_offset(slot,j),src+blockIdx.x*kv+j,4*sizeof(float));
}
#endif

#ifndef ENGINE_GLIMMER_LONG
template<bool tiled>
static __device__ inline float score(const float *query,const float *key) {
    // TwoSum preserves each addition's residual. Bound its FP32 accumulation
    // and the reference FP64 sum separately before the final cast.
    static_assert(dim==128);
    float sum=0,low=0,errors=0,absolute=0;
    #pragma unroll 8
    for(int i=0;i<dim;++i) {
        float term=query[i]*key[tiled ? key_offset(0,i) : i];
        float next=sum+term,part=next-sum;
        float residue=(sum-(next-part))+(term-part);
        low+=residue;
        errors+=fabsf(residue);
        absolute+=fabsf(term);
        sum=next;
    }
    double result=double(sum)+low;
    double bound=double(errors)*0x1p-16+double(absolute)*0x1p-44;
    if(float(result-bound)==float(result+bound)) return float(result);
    result=0;
    for(int i=0;i<dim;++i) result+=query[i]*key[tiled ? key_offset(0,i) : i];
    return float(result);
}

static __global__ void scores(const float *query,const float *keys,float *out,Attention a) {
    const int t=blockIdx.z,h=blockIdx.y, row=blockIdx.x*blockDim.x+threadIdx.x;
    if (row>=a.length(t)) return;
    // Only the causal target uses tiled keys. Draft keys stay row-major.
    const int k=a.offset(t,h,row);
    query+=(t*heads+h)*dim;
    out[(t*heads+h)*a.stride+row]=a.causal ? score<true>(query,keys+key_offset(k/kv,k%kv))
                                           : score<false>(query,keys+k);
}

static __device__ inline void value_tile(const float *tile,const float *weights,double &sum,float &absolute) {
    float high[16],low[16]{},mass[16];
    #pragma unroll
    for(int k=0;k<16;++k) {
        high[k]=tile[k]*weights[k];
        mass[k]=fabsf(high[k]);
    }
    // Four levels of TwoSum, with at most six additions per residual path.
    #pragma unroll
    for(int step=1;step<16;step*=2) {
        #pragma unroll
        for(int k=0;k<16;k+=2*step) {
            float x=high[k],y=high[k+step];
            float next=x+y,part=next-x;
            float residue=(x-(next-part))+(y-part);
            high[k]=next;
            low[k]=(low[k]+low[k+step])+residue;
            mass[k]+=mass[k+step];
        }
    }
    sum+=high[0];
    sum+=low[0];
    absolute+=mass[0];
}

template<int Rows>
static __global__ void values(float *weights,const float *cache,float *out,Attention a) {
    const int t=blockIdx.y,h=blockIdx.x,j=threadIdx.x;
    const int lane=j;
    const int n=a.length(t), offset=(a.end(t)-n)%4;
    const int count=(n+offset+3)/4;
    // Wide rows would exhaust shared memory. Normalize its score buffer
    // in place, with one workgroup per disjoint query/head pair.
    constexpr bool wide=Rows>8192;
    __shared__ float local[wide?1:Rows], maxima[4], peak_all, scale;
    __shared__ double sums[4];
    float *scores=weights+(t*heads+h)*a.stride;
    float *row=wide?scores:local;
    // One thread keeps ownership of a four-key group until normalization.
    float peak=-INFINITY;
    for(int i=lane;i<count;i+=dim) {
        #pragma unroll
        for(int j=0;j<4;++j) {
            int k=4*i-offset+j;
            if(k>=0 && k<n) {
                row[k]=scores[k]*0x1.6a09e6p-4f;
                peak=fmaxf(peak,row[k]);
            }
        }
    }
    for(int step=16;step;step/=2) peak=fmaxf(peak,__shfl_xor(peak,step));
    static_assert(dim==128 && ring_size<=Rows && Rows%4==0);
    if(lane%32==0) maxima[lane/32]=peak;
    __syncthreads();
    if(!lane) peak_all=fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3]));
    __syncthreads();
    __shared__ float partial[wide?1:Rows/4];
    double sum=0;
    for(int i=lane;i<count;i+=dim) {
        float group=softmax_group(row,n,4*i-offset,peak_all);
        if constexpr(!wide) partial[i]=group;
        sum+=group;
    }
    for(int step=16;step;step/=2) sum+=__shfl_xor(sum,step);
    if(lane%32==0) sums[lane/32]=sum;
    __syncthreads();
    if(!lane) {
        sum=(sums[0]+sums[1])+(sums[2]+sums[3]);
        // The relative gap between chronological and wave FP64 sums
        // is below half the radius for up to Rows/4 nonnegative FP32 groups.
        // Recompute in stock order only near an FP32 reciprocal midpoint.
        scale=float(1.0/sum);
        constexpr double radius=Rows==32768?0x1p-38:Rows==16384?0x1p-39:0x1p-40;
        if(float(1.0/(sum*(1.-radius)))!=float(1.0/(sum*(1.+radius)))) {
            sum=0;
            for(int i=0;i<count;++i) {
                if constexpr(wide) {
                    // The row still holds the exact FP32 exponentials. Rebuild
                    // groups only on replay, saving up to 32 KiB of shared memory.
                    float terms[4]{};
                    for(int j=0;j<4;++j) {
                        int k=4*i-offset+j;
                        if(k>=0 && k<n) terms[j]=row[k];
                    }
                    sum+=(terms[0]+terms[1])+(terms[2]+terms[3]);
                } else sum+=partial[i];
            }
            scale=float(1.0/sum);
        }
    }
    __syncthreads();
    for(int i=lane;i<n;i+=dim) row[i]*=scale;
    __syncthreads();
    const int start=cache_slot(a.end(t)-n,a.sliding);
    const int first=contiguous_rows(start,n,a.sliding);
    const int stride=a.groups*dim;
    cache+=(h/(heads/a.groups))*dim+j;
    weights=row;
    sum=0;
    if(stride==kv && first>=16) {
        static_assert(Rows<=32768 && window==2048 && ring_size%16==0);
        float absolute=0;
        // Tile both physical ranges, keeping weights in chronological order.
        #pragma unroll 1
        for(int begin=0;begin<n;begin=begin ? n : first) {
            const float *base=cache+(begin ? 0 : start*kv);
            const int length=begin ? n-first : first;
            int i=0;
            if(length>=16) {
                float current[16];
                #pragma unroll
                for(int k=0;k<16;++k) current[k]=base[k*kv];
                for(;i+32<=length;i+=16) {
                    float next[16];
                    #pragma unroll
                    for(int k=0;k<16;++k) next[k]=base[(i+16+k)*kv];
                    __builtin_amdgcn_sched_barrier(0);
                    value_tile(current,weights+begin+i,sum,absolute);
                    #pragma unroll
                    for(int k=0;k<16;++k) current[k]=next[k];
                }
                value_tile(current,weights+begin+i,sum,absolute);
                i+=16;
            }
            for(;i<length;++i) {
                float term=base[i*kv]*weights[begin+i];
                sum+=term;
                absolute+=fabsf(term);
            }
        }
        // Per unit of absolute mass, lost residuals cost < 8.6e-14 and
        // both FP64 orders plus endpoint rounding cost < 6.83e-13
        // through 4096 rows, < 1.14e-12 through 8192, < 2.06e-12 through
        // 16384 and < 4.10e-12 through 32768.
        // Leave room for FP32 mass rounding, replay zeros and overflow.
        double bound=double(absolute)*(Rows==4096 ? 0x1p-40 : Rows==8192 ? 0x1p-39 : Rows==16384 ? 0x1p-38 : 0x1p-37);
        float lower=float(sum-bound),upper=float(sum+bound);
        if(absolute<0x1p124f && lower==upper && lower!=0 && isfinite(lower)) {
            out[(t*heads+h)*dim+j]=lower;
            return;
        }
        sum=0;
    }
    // Keep the chronological sum across the ring split, issuing several reads together.
    #pragma unroll 16
    for(int i=0;i<first;++i) sum+=cache[(start+i)*stride]*weights[i];
    for(int i=first;i<n;++i) sum+=cache[(i-first)*stride]*weights[i];
    out[(t*heads+h)*dim+j]=float(sum);
}

#endif

// Compare magnitudes, then earliest index, including the sign of the winning lane.
static __global__ void quantize(const float *input,Activation *packed,int *error) {
    const int lane=threadIdx.x;
    const int b=blockIdx.x;
    input+=256*b;
    float x[8];
    float peak=0;
    int first=256;
    #pragma unroll
    for(int i=0;i<8;++i) {
        const int j=32*i+lane;
        x[i]=input[j];
        if(!isfinite(x[i])) atomicExch(error,1);
        if(fabsf(x[i])>fabsf(peak)) {peak=x[i];first=j;}
    }
    for(int i=16;i;i/=2) {
        float p=__shfl_xor(peak,i);
        int j=__shfl_xor(first,i);
        if(fabsf(p)>fabsf(peak) || (fabsf(p)==fabsf(peak) && j<first)) {peak=p;first=j;}
    }
    float factor=peak==0 ? 0 : __fdiv_rn(-127.f,peak);
    if(!isfinite(factor)) {atomicExch(error,1);factor=0;}
    if(!lane) packed[b].d=factor==0 ? 0 : __fdiv_rn(1.f,factor);
    __shared__ int s[8][32];
    #pragma unroll
    for(int i=0;i<8;++i)
        s[i][lane]=isfinite(x[i]) ? __float2int_rn(x[i]*factor) : 0;
    __syncthreads();
    for(int g=lane/8;g<8;g+=4) {
        uint32_t word=0;
        for(int i=0;i<4;++i) word|=uint32_t(uint8_t(s[g][lane%8+8*i]))<<(8*i);
        packed[b].lane[lane%8][g/4].word[g%4]=word;
    }
    int sum=0;
    for(int i=0;i<8;++i)sum+=s[lane/4][lane%4+i*4];
    sum+=__shfl_xor(sum,2);
    sum+=__shfl_xor(sum,1);
    uint32_t bytes=uint16_t(sum);
    bytes|=__shfl_xor(bytes,4)<<16;
    uint32_t lo=(bytes&255)|((bytes>>8)&0xff00);
    uint32_t hi=((bytes>>8)&255)|((bytes>>16)&0xff00);
    lo|=__shfl_xor(lo,8)<<16;
    hi|=__shfl_xor(hi,8)<<16;
    if(!(lane%16)) {
        packed[b].lo[lane/16]=lo;
        packed[b].hi[lane/16]=hi;
    }
}

// Sharing this body via an inlined device function changed the decode ISA.
static __global__ void quantize_ff(const float *input,Activation *packed,int *error) {
    const int lane=threadIdx.x;
    const int token=blockIdx.y;
    const int b=token*gridDim.x+blockIdx.x;
    packed+=muse::strips*blockIdx.x;
    input+=256*b;
    float x[8];
    float peak=0;
    int first=256;
    #pragma unroll
    for(int i=0;i<8;++i) {
        const int j=32*i+lane;
        x[i]=input[j];
        if(!isfinite(x[i])) atomicExch(error,1);
        if(fabsf(x[i])>fabsf(peak)) {peak=x[i];first=j;}
    }
    for(int i=16;i;i/=2) {
        float p=__shfl_xor(peak,i);
        int j=__shfl_xor(first,i);
        if(fabsf(p)>fabsf(peak) || (fabsf(p)==fabsf(peak) && j<first)) {peak=p;first=j;}
    }
    float factor=peak==0 ? 0 : __fdiv_rn(-127.f,peak);
    if(!isfinite(factor)) {atomicExch(error,1);factor=0;}
    if(!lane) {
        const float d=factor==0 ? 0 : __fdiv_rn(1.f,factor);
        muse::scale_bits(packed,token)=__builtin_bit_cast(uint32_t,d);
    }
    __shared__ int s[8][32];
    #pragma unroll
    for(int i=0;i<8;++i)
        s[i][lane]=isfinite(x[i]) ? __float2int_rn(x[i]*factor) : 0;
    __syncthreads();
    for(int g=lane/8;g<8;g+=4) {
        uint32_t word=0;
        for(int i=0;i<4;++i) word|=uint32_t(uint8_t(s[g][lane%8+8*i]))<<(8*i);
        muse::payload(packed,lane%8,token,g)=word;
    }
    int sum=0;
    for(int i=0;i<8;++i)sum+=s[lane/4][lane%4+i*4];
    sum+=__shfl_xor(sum,2);
    sum+=__shfl_xor(sum,1);
    uint32_t bytes=uint16_t(sum);
    bytes|=__shfl_xor(bytes,4)<<16;
    uint32_t lo=(bytes&255)|((bytes>>8)&0xff00);
    uint32_t hi=((bytes>>8)&255)|((bytes>>16)&0xff00);
    lo|=__shfl_xor(lo,8)<<16;
    hi|=__shfl_xor(hi,8)<<16;
    if(!(lane%16)) {
        Quad &corr=muse::strip(packed,16,token);
        corr.word[lane/16]=lo;
        corr.word[2+lane/16]=hi;
    }
}

// Both summations have relative error below 2^-39 for at most 6656
// nonnegative FP32 squares added in FP64. Fall back to the ordered sum
// whenever their enclosing interval could straddle an FP32 midpoint.
static __global__ void norm_rows(const float *x,const float *gamma,float *out,int n,float eps,bool residual) {
    x+=blockIdx.x*n;
    out+=blockIdx.x*n;
    __shared__ double parts[8];
    __shared__ float scale;
    int tid=threadIdx.x;
    double sum=0;
    #pragma unroll 8
    for(int i=tid;i<n;i+=256) sum+=x[i]*x[i];
    for(int i=16;i;i/=2) sum+=__shfl_xor(sum,i);
    if(!(tid%32))parts[tid/32]=sum;
    __syncthreads();
    if(!tid) {
        sum=0;
        for(int i=0;i<8;++i)sum+=parts[i];
        double mean=sum/n;
        if(float(mean*(1.-0x1p-37))!=float(mean*(1.+0x1p-37))) {
            sum=0;
            for(int i=0;i<n;++i)sum+=x[i]*x[i];
            mean=sum/n;
        }
        scale=__fdiv_rn(1.f,float(__dsqrt_rn(double(float(mean)+eps))));
    }
    __syncthreads();
    #pragma unroll 8
    for(int i=tid;i<n;i+=256) {
        const float y=(x[i]*scale)*(gamma?gamma[i]:1.f);
        out[i]=residual ? out[i]+y : y;
    }
}

static __global__ void add_branch(float *x,const float *branch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    x[i]+=branch[i];
}

static __global__ void apply_rope(float *q,float *k,const float *table,int groups) {
    q+=blockIdx.y*heads*dim;
    k+=blockIdx.y*groups*dim;
    table+=blockIdx.y*dim;
    int i=2*threadIdx.x;
    float *p=(blockIdx.x<heads ? q+blockIdx.x*dim : k+(blockIdx.x-heads)*dim)+i;
    float c=table[i],s=table[i+1];
    float a=p[0],b=p[1];
    p[0]=a*c-b*s;
    p[1]=a*s+b*c;
}
static __global__ void apply_gate(float *x,const float *gate,const double *powers) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    x[i]*=__fdiv_rn(1.f,1.f+gate_exp(-gate[i],powers));
}
static __global__ void activate(float *g,const float *up) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    g[i]=__fdiv_rn(g[i],1.f+vector_exp(-g[i]))*up[i];
}

#ifdef ENGINE_GLIMMER_LONG
// Fused RMS-norm (Q and K) + optional RoPE + F16 KV cache store.
// Grid: dim3(heads + 2, width), block: 128 threads.
static __global__ void qk_norm_rope_store_kv(float *__restrict__ q,const float *__restrict__ k_in,
                                              const float *__restrict__ v_in,const float *__restrict__ qnorm,
                                              const float *__restrict__ knorm,const float *__restrict__ table,
                                              _Float16 *__restrict__ keys,_Float16 *__restrict__ vals,
                                              int pos,bool sliding,int *error) {
    const int tid=threadIdx.x, tok=blockIdx.y, blk=blockIdx.x;
    const bool is_q=blk<heads;
    const int g=blk-heads;
    float *q_row=is_q ? q+(tok*heads+blk)*dim : nullptr;
    const float *src=is_q ? q_row : k_in+(tok*2+g)*dim;
    const float *gamma=is_q ? qnorm : knorm;
    const float val=src[tid];
    __shared__ double parts[4];
    __shared__ float scale, sh[dim];
    double sum=val*val;
    for(int i=16;i;i/=2) sum+=__shfl_xor(sum,i);
    if(!(tid%32)) parts[tid/32]=sum;
    __syncthreads();
    if(!tid) {
        sum=(parts[0]+parts[1])+(parts[2]+parts[3]);
        double mean=sum/dim;
        if(float(mean*(1.-0x1p-37))!=float(mean*(1.+0x1p-37))) {
            sum=0;
            for(int i=0;i<dim;++i) sum+=src[i]*src[i];
            mean=sum/dim;
        }
        scale=__fdiv_rn(1.f,float(__dsqrt_rn(double(float(mean)+1e-5f))));
    }
    __syncthreads();
    sh[tid]=(val*scale)*gamma[tid];
    __syncthreads();
    float out_v=sh[tid];
    if(sliding) {
        const int pair=tid&~1;
        const float c=table[tok*dim+pair], s=table[tok*dim+pair+1];
        const float a=sh[pair], b=sh[pair+1];
        out_v=(tid&1) ? (a*s+b*c) : (a*c-b*s);
    }
    if(is_q) {
        q_row[tid]=out_v;
    } else {
        const int slot=cache_slot(pos+tok,sliding);
        const int j=g*dim+tid;
        const _Float16 kv_k=_Float16(out_v);
        const _Float16 kv_v=_Float16(v_in[tok*kv+j]);
        if(!isfinite(float(kv_k)) || !isfinite(float(kv_v))) atomicExch(error,1);
        keys[cache_half(slot,j,false,2)]=kv_k;
        vals[cache_half(slot,j,true,2)]=kv_v;
    }
}

static __device__ __forceinline__ void wave_pack_q8(const float (&x)[8],Activation &dst,int *error,int (&s)[8][32]) {
    const int lane=threadIdx.x&31;
    float peak=0;
    int first=256;
    #pragma unroll
    for(int i=0;i<8;++i) {
        const int j=32*i+lane;
        if(!isfinite(x[i])) atomicExch(error,1);
        if(fabsf(x[i])>fabsf(peak)) {peak=x[i];first=j;}
    }
    for(int i=16;i;i/=2) {
        float p=__shfl_xor(peak,i);
        int j=__shfl_xor(first,i);
        if(fabsf(p)>fabsf(peak) || (fabsf(p)==fabsf(peak) && j<first)) {peak=p;first=j;}
    }
    float factor=peak==0 ? 0 : __fdiv_rn(-127.f,peak);
    if(!isfinite(factor)) {atomicExch(error,1);factor=0;}
    if(!lane) dst.d=factor==0 ? 0 : __fdiv_rn(1.f,factor);
    #pragma unroll
    for(int i=0;i<8;++i) s[i][lane]=isfinite(x[i]) ? __float2int_rn(x[i]*factor) : 0;
    __builtin_amdgcn_wave_barrier();
    for(int g=lane/8;g<8;g+=4) {
        uint32_t word=0;
        for(int i=0;i<4;++i) word|=uint32_t(uint8_t(s[g][lane%8+8*i]))<<(8*i);
        dst.lane[lane%8][g/4].word[g%4]=word;
    }
    int sum=0;
    for(int i=0;i<8;++i) sum+=s[lane/4][lane%4+i*4];
    sum+=__shfl_xor(sum,2);
    sum+=__shfl_xor(sum,1);
    uint32_t bytes=uint16_t(sum);
    bytes|=__shfl_xor(bytes,4)<<16;
    uint32_t lo=(bytes&255)|((bytes>>8)&0xff00);
    uint32_t hi=((bytes>>8)&255)|((bytes>>16)&0xff00);
    lo|=__shfl_xor(lo,8)<<16;
    hi|=__shfl_xor(hi,8)<<16;
    if(!(lane%16)) {
        dst.lo[lane/16]=lo;
        dst.hi[lane/16]=hi;
    }
}

static __global__ void apply_gate_quantize(const float *__restrict__ ctx,const float *__restrict__ gate,
                                           const double *__restrict__ powers,Activation *__restrict__ packed,int *error,
                                           const float *__restrict__ lora_a=nullptr,float *__restrict__ lora_part=nullptr,
                                           int lora_rank=0,int n_blks=0) {
    const int lane=threadIdx.x, b=blockIdx.x;
    ctx+=256*b; gate+=256*b;
    float x[8];
    #pragma unroll
    for(int i=0;i<8;++i) {
        const int j=32*i+lane;
        x[i]=ctx[j]*__fdiv_rn(1.f,1.f+gate_exp(-gate[j],powers));
    }
    if (lora_rank > 0) {
        const int tok = b / n_blks, blk = b % n_blks;
        const size_t stride = size_t(n_blks) * 256;
        for (int r = 0; r < lora_rank; ++r) {
            const float *ar = lora_a + size_t(r) * stride + size_t(blk) * 256;
            float acc = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc += x[i] * ar[32 * i + lane];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
            if (lane == 0) lora_part[(size_t(tok) * lora_rank + r) * n_blks + blk] = acc;
        }
    }
    __shared__ int s[8][32];
    wave_pack_q8(x,packed[b],error,s);
}

static __global__ void activate_quantize(const float *__restrict__ g,const float *__restrict__ up,
                                         Activation *__restrict__ packed,int *error,
                                         const float *__restrict__ lora_a=nullptr,float *__restrict__ lora_part=nullptr,
                                         int lora_rank=0,int n_blks=0) {
    const int lane=threadIdx.x, b=blockIdx.x;
    g+=256*b; up+=256*b;
    float x[8];
    #pragma unroll
    for(int i=0;i<8;++i) {
        const int j=32*i+lane;
        const float gv=g[j];
        x[i]=__fdiv_rn(gv,1.f+vector_exp(-gv))*up[j];
    }
    if (lora_rank > 0) {
        const int tok = b / n_blks, blk = b % n_blks;
        const size_t stride = size_t(n_blks) * 256;
        for (int r = 0; r < lora_rank; ++r) {
            const float *ar = lora_a + size_t(r) * stride + size_t(blk) * 256;
            float acc = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc += x[i] * ar[32 * i + lane];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
            if (lane == 0) lora_part[(size_t(tok) * lora_rank + r) * n_blks + blk] = acc;
        }
    }
    __shared__ int s[8][32];
    wave_pack_q8(x,packed[b],error,s);
}

// Fused RMS-norm + Q8 pack for decode (hidden=6656, 26 blocks of 256).
// When post != nullptr: first computes x += rms_norm(branch, 1e-8) * post, then packs rms_norm(x, 1e-5) * pre.
static __global__ void norm_pack_hidden(float *__restrict__ x,const float *__restrict__ branch,
                                        const float *__restrict__ post,const float *__restrict__ pre,
                                        Activation *__restrict__ packed,int *error) {
    const int tid=threadIdx.x, wave=tid/32, lane=tid%32, tok=blockIdx.x;
    x+=tok*hidden;
    packed+=tok*(hidden/256);
    __shared__ double parts[8];
    __shared__ float s1, s2;
    __shared__ float sh_x[hidden];
    __shared__ int qbuf[8][8][32];
    if(post) {
        branch+=tok*hidden;
        double sum=0;
        #pragma unroll 8
        for(int i=tid;i<hidden;i+=256) sum+=branch[i]*branch[i];
        for(int i=16;i;i/=2) sum+=__shfl_xor(sum,i);
        if(!lane) parts[wave]=sum;
        __syncthreads();
        if(!tid) {
            sum=0;
            for(int i=0;i<8;++i) sum+=parts[i];
            double mean=sum/hidden;
            if(float(mean*(1.-0x1p-37))!=float(mean*(1.+0x1p-37))) {
                sum=0;
                for(int i=0;i<hidden;++i) sum+=branch[i]*branch[i];
                mean=sum/hidden;
            }
            s1=__fdiv_rn(1.f,float(__dsqrt_rn(double(float(mean)+1e-8f))));
        }
        __syncthreads();
        double sum2=0;
        #pragma unroll 8
        for(int i=tid;i<hidden;i+=256) {
            const float xj=x[i]+(branch[i]*s1)*post[i];
            x[i]=xj;
            sh_x[i]=xj;
            sum2+=xj*xj;
        }
        for(int i=16;i;i/=2) sum2+=__shfl_xor(sum2,i);
        if(!lane) parts[wave]=sum2;
        __syncthreads();
    } else {
        double sum2=0;
        #pragma unroll 8
        for(int i=tid;i<hidden;i+=256) {
            const float xj=x[i];
            sh_x[i]=xj;
            sum2+=xj*xj;
        }
        for(int i=16;i;i/=2) sum2+=__shfl_xor(sum2,i);
        if(!lane) parts[wave]=sum2;
        __syncthreads();
    }
    if(!tid) {
        double sum=0;
        for(int i=0;i<8;++i) sum+=parts[i];
        double mean=sum/hidden;
        if(float(mean*(1.-0x1p-37))!=float(mean*(1.+0x1p-37))) {
            sum=0;
            for(int i=0;i<hidden;++i) sum+=sh_x[i]*sh_x[i];
            mean=sum/hidden;
        }
        s2=__fdiv_rn(1.f,float(__dsqrt_rn(double(float(mean)+1e-5f))));
    }
    __syncthreads();
    const float sc=s2;
    for(int blk=wave;blk<hidden/256;blk+=8) {
        float v[8];
        #pragma unroll
        for(int i=0;i<8;++i) {
            const int j=blk*256+32*i+lane;
            v[i]=(sh_x[j]*sc)*pre[j];
        }
        wave_pack_q8(v,packed[blk],error,qbuf[wave]);
    }
}
#endif

#ifdef ENGINE_GLIMMER_LONG
static __global__ void leader_tiles(const float *raw,float *records,int *error) {
    const int row=blockIdx.y, tile=blockIdx.x;
    float hi=-INFINITY,lo=-INFINITY;
    int id=-1;
#pragma unroll
    for(int i=0;i<leader_tile;i+=32) {
        int j=tile*leader_tile+i+threadIdx.x;
        if(j<vocab) {
            float x=raw[row*vocab+j];
            if(!isfinite(x)) {atomicExch(error,1);x=0;}
            if(x>hi) {lo=hi;hi=x;id=j;}
            else lo=fmaxf(lo,x);
        }
    }
    for(int d=16;d;d/=2) {
        const float a=__shfl_xor(hi,d,32),b=__shfl_xor(lo,d,32);
        const int k=__shfl_xor(id,d,32);
        lo=fmaxf(fmaxf(lo,b),fminf(hi,a));
        if(a>hi) {hi=a;id=k;}
    }
    if(threadIdx.x==0) {
        const int j=3*(row*leader_count+tile);
        records[j]=hi;records[j+1]=lo;records[j+2]=id;
    }
}

static __global__ void sample_tiles(const float *raw,float *records,int *error) {
    constexpr int count=leader_tile/32;
    const int lane=threadIdx.x,row=blockIdx.y,tile=blockIdx.x;
    // Interleave neighboring vocabulary IDs to spread related tokens across tiles.
    const int first=tile+lane*leader_count;
    records+=row*sample_stride+7*tile;
    float values[count];
    bool bad=false;
#pragma unroll
    for(int i=0;i<count;++i) {
        const int id=first+i*32*leader_count;
        const float x=id<vocab ? raw[row*vocab+id] : -INFINITY;
        const bool invalid=id<vocab && !isfinite(x);
        bad|=invalid;
        values[i]=invalid ? 0.f : x;
    }
    if(bad) atomicExch(error,1);
#pragma unroll
    for(int k=0;k<4;++k) {
        int slot=0;
        float best=values[0];
#pragma unroll
        for(int i=1;i<count;++i)
            if(values[i]>best) {best=values[i];slot=i;}
        float peak=best;
        for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
        if(k==3) {
            if(!lane) records[6]=peak;
            break;
        }
        // Remove one ID only. Equal values must survive to detect ties.
        const int winner=__builtin_ctz(unsigned(__ballot(best==peak)));
        if(lane==winner) {
            records[2*k]=best;
            records[2*k+1]=first+slot*32*leader_count;
        }
#pragma unroll
        for(int i=0;i<count;++i)
            if(lane==winner && i==slot) values[i]=-INFINITY;
    }
}

struct TokenRows { int id[prefill_rows]; };
static __global__ void lookup_rows(const Q4 *table,float *x,TokenRows ids) {
    constexpr int blocks=hidden/256;
    const int row=blockIdx.y, col=blockIdx.x;
    const Q4 &q=table[ids.id[row]*blocks+col];
    const int g=threadIdx.x/32,j=threadIdx.x%32;
    x[(row*blocks+col)*256+threadIdx.x]=float(q.d)*scale(q,g)*code(q,g,j)-float(q.minimum)*minimum(q,g);
}
#endif

class Device {
    friend class Target<Device>;
    friend class Draft;
    friend class Pipeline;
    hip::Stream stream;
    const int count;
    const bool peer;
public:
    using Matrix=std::unique_ptr<Buffer<Tile>>;
    using Gamma=std::unique_ptr<Buffer<float>>;
    const int capacity;
    using Vector=Buffer<float>;
private:
#ifdef ENGINE_GLIMMER_F16
    using CacheElement=_Float16;
#else
    using CacheElement=float;
#endif
    Buffer<CacheElement> keys,vals;
    static constexpr int B=prefill_rows;
    int attention_stride() const {
#ifdef ENGINE_GLIMMER_LONG
        return flash_stride(capacity,width);
#else
        return capacity;
#endif
    }
    int width=0;
    Vector x{B*hidden},work{B*hidden},branch{B*hidden},q{B*heads*dim},k{B*kv},v{B*kv},gate{B*heads*dim};
    Vector context{B*heads*dim},attention,g{B*ff},up{B*ff},output{output_rows*vocab};
#ifdef ENGINE_GLIMMER_LONG
    Vector rotation{size_t(capacity)*dim};
    std::unique_ptr<Buffer<Q4>> lookup;
#else
    Vector rotation{B*dim};
#endif
    Vector taps{B*tap_count*hidden};
    struct FreeHost {
        void operator()(float *ptr) const { hip::cleanup(hipHostFree(ptr)); }
    };
    std::unique_ptr<float,FreeHost> staging;
    // Logits overwrite these inputs only later on the same stream.
    static_assert(B*(2*dim+hidden)<=output_rows*vocab);
    bool inputs_pending=false;
#ifdef ENGINE_GLIMMER_LONG
    Buffer<_Float16> half_strips{B*ff};
#endif
    Buffer<Activation> packed{B*features/256};
    Buffer<int> error{1};
    Buffer<double> powers{32};

    template<class T> static void send(Buffer<T> &dst,const T *src,size_t n,size_t at=0) {
        require(at<=dst.size() && n<=dst.size()-at,"Glimmer upload");
        check(hipMemcpy(dst.data()+at,src,n*sizeof(T),hipMemcpyHostToDevice));
    }
    Row read(const Vector &buf,size_t n,size_t at=0) {
        check(hipGetLastError());
        if(&buf==&output) {
            buf.read(stream,staging.get(),n,at);
            return Row(staging.get(),staging.get()+n);
        }
        Row y(n);
        buf.read(stream,y.data(),n,at);
        return y;
    }
    enum class Kernel { dot, attention, ffn };
    template<Kernel K=Kernel::dot> void pack_row(const Vector &src,int first=0) {
        require(first>=0 && first<=B-width && src.size()%(B*256)==0 && src.size()<=B*features,
                "Glimmer activation");
        if constexpr(K==Kernel::ffn) {
            if(width==block_size || wide_prompt(width)) {
                const size_t blocks=src.size()/B/256;
#ifdef ENGINE_GLIMMER_LONG
                if(width==4*block_size || width==B) {
                    require(!first && src.size()<=half_strips.size(),"half projection capacity");
                    muse::pack_half(stream.get(),src.data(),half_strips.data(),blocks,width,error.data());
                    return;
                }
#endif
                const size_t tile=block_size*blocks*256, stride=blocks*muse::strips;
                require(first==0 && stride*(width/block_size)<=packed.size(),"Glimmer activation strips");
                for(int t=0;t<width/block_size;++t)
                    quantize_ff<<<dim3(blocks,block_size),32,0,stream.get()>>>(
                        src.data()+t*tile,packed.data()+t*stride,error.data());
                return;
            }
        }
        quantize<<<width*src.size()/B/256,32,0,stream.get()>>>(src.data()+first*(src.size()/B),packed.data(),error.data());
    }
    int projection_rows(const Vector &dest) const {
        return &dest==&output ? output_rows : B;
    }
    template<int N> void project(const Matrix &w,Vector &dest,int blocks) {
        dim3 grid(dest.size()/projection_rows(dest)/16,(width+N-1)/N);
        // Visit both halves of a 16-token batch consecutively for the same weight tile.
        if constexpr(N==8) {
            dim3 adjacent(grid.y,grid.x);
            glimmer_dot<N><<<adjacent,128,0,stream.get()>>>(w->data(),packed.data(),dest.data(),blocks,width,grid.x*16);
        } else glimmer_dot<N><<<grid,128,0,stream.get()>>>(w->data(),packed.data(),dest.data(),blocks,width);
    }
    int projection_blocks(const Matrix &w,const Vector &dest,int cols) const {
        const int blocks=cols/256, rows=projection_rows(dest);
        require(cols>0 && cols%256==0 && cols<=features && 16*w->size()==dest.size()/rows*blocks && dest.size()%(16*rows)==0,
                "Glimmer projection");
        return blocks;
    }
    template<int N,class Layer> void project_qkvg(const Layer &l) {
        projection_blocks(l.q,q,hidden);
        projection_blocks(l.k,k,hidden);
        projection_blocks(l.v,v,hidden);
        projection_blocks(l.gate,gate,hidden);
        // dot_rows<8> indexes token batches on X, leaving Y for weight tiles.
        constexpr int tiles=2*(query_tiles+kv_tiles);
        const dim3 grid=N==8 ? dim3(1,tiles) : dim3(tiles);
        qkvg<N><<<grid,128,0,stream.get()>>>(
            {l.q->data(),q.data()},{l.k->data(),k.data()},
            {l.v->data(),v.data()},{l.gate->data(),gate.data()},packed.data());
    }
#ifdef ENGINE_GLIMMER_LONG
    template<int N,class Layer> void project_ff_gate_up(const Layer &l) {
        projection_blocks(l.ff_gate,g,hidden);
        projection_blocks(l.up,up,hidden);
        constexpr int tiles=2*ff_tiles;
        const dim3 grid=N==8 ? dim3(1,tiles) : dim3(tiles);
        ff_gate_up_dot<N><<<grid,128,0,stream.get()>>>(
            {l.ff_gate->data(),g.data()},{l.up->data(),up.data()},packed.data());
    }
#endif
    template<Kernel K=Kernel::dot> void mul(const Matrix &w,Vector &dest,int cols) {
        const int blocks=projection_blocks(w,dest,cols);
        if constexpr(K!=Kernel::dot) {
            if(width==block_size || wide_prompt(width)) {
                const int groups=dest.size()/projection_rows(dest)/16;
                if constexpr(K==Kernel::ffn) {
                    if(wide_prompt(width)) {
#ifdef ENGINE_GLIMMER_LONG
                        if(width==4*block_size || width==B) {
                            muse::project_half(stream.get(),groups,w->data(),half_strips.data(),dest.data(),blocks,width);
                            return;
                        }
#endif
                        muse::project_pair(stream.get(),groups,w->data(),packed.data(),dest.data(),blocks);
                        return;
                    }
                }
                for(int t=0;t<width/block_size;++t)
                    muse::project<K==Kernel::ffn><<<groups,dim3(32,8),0,stream.get()>>>(
                        w->data(),packed.data()+t*block_size*blocks,dest.data()+t*block_size*groups*16,blocks);
                return;
            }
        }
        if(width==1) project<1>(w,dest,blocks);
        else if(width==2) project<2>(w,dest,blocks);
        else if(width<=4) project<4>(w,dest,blocks);
        else if(width==5) project<5>(w,dest,blocks);
        else if(width==9) project<9>(w,dest,blocks);
        else project<8>(w,dest,blocks);
    }
    void norm(const Vector &src,Vector &dest,const Vector *weight,float eps=1e-5f,bool residual=false) {
        const size_t n=weight?weight->size():hidden;
        require(n && n<=hidden && src.size()==dest.size() && src.size()%(B*n)==0,"Glimmer norm");
        norm_rows<<<width*src.size()/B/n,256,0,stream.get()>>>(src.data(),weight?weight->data():nullptr,dest.data(),n,eps,residual);
    }
#ifdef ENGINE_GLIMMER_LONG
    void gather(const std::vector<int> &tokens) {
        require(lookup && int(tokens.size())==width && width>0 && width<=B,"Glimmer lookup");
        TokenRows batch{};
        for(int i=0;i<width;++i) {
            require(tokens[i]>=0 && tokens[i]<vocab,"Glimmer token");
            batch.id[i]=tokens[i];
        }
        lookup_rows<<<dim3(hidden/256,width),256,0,stream.get()>>>(lookup->data(),x.data(),batch);
    }
    const float *rope(int pos) const {return rotation.data()+pos*dim;}
    void init_rope() {
        // Keep the original host rounding once at load. All consumers index by absolute position.
        Row table(rotation.size());
        for(int t=0;t<capacity;++t) {
            float theta=float(t);
            for(int j=0;j<dim;j+=2) {
                table[t*dim+j]=std::cos(theta);
                table[t*dim+j+1]=std::sin(theta);
                theta*=std::pow(500000.f,-2.f/dim);
            }
        }
        send(rotation,table.data(),table.size());
    }
#else
    const float *rope(int) const {return rotation.data();}
    void prepare_rope(int pos,bool proposal=false) {
        // A proposal follows inject without a host wait. Any other pending
        // batch ended exceptionally before its final error read.
        if(!proposal && inputs_pending) stream.sync();
        inputs_pending=true;
        float *table=staging.get()+(proposal?B*dim:0);
        for(int t=0;t<width;++t) {
            float theta=float(pos+t);
            for(int j=0;j<dim;j+=2) {
                table[t*dim+j]=std::cos(theta);
                table[t*dim+j+1]=std::sin(theta);
                theta*=std::pow(500000.f,-2.f/dim);
            }
        }
        rotation.upload(stream,table,width*dim);
    }
#endif
    void send_embedding(const Row &embedding) {
        float *data=staging.get()+2*B*dim;
        std::memcpy(data,embedding.data(),embedding.size()*sizeof(float));
        x.upload(stream,data,embedding.size());
    }
    int read_error() {
        int failed;
        error.read(stream,&failed,1);
        inputs_pending=false;
        return failed;
    }
#ifndef ENGINE_GLIMMER_LONG
    void store_cache(float *dst,const Vector &src,int pos,bool sliding,int cols) {
        require(pos>=0 && pos<=capacity-width,"Glimmer cache store");
        const int slot=cache_slot(pos,sliding);
        const int first=contiguous_rows(slot,width,sliding);
        check(hipMemcpyAsync(dst+slot*cols,src.data(),first*cols*4,hipMemcpyDeviceToDevice,stream.get()));
        if(first<width)
            check(hipMemcpyAsync(dst,src.data()+first*cols,(width-first)*cols*4,hipMemcpyDeviceToDevice,stream.get()));
    }
#endif
    void attend(int layer,int pos,bool sliding) {
        const int base=cache_rows(layer,capacity)*kv;
#ifdef ENGINE_GLIMMER_F16
        auto stream_id=stream.get();
        auto key=keys.data()+base,value=vals.data()+base;
        store_kv<<<width,kv,0,stream_id>>>(key,value,k.data(),v.data(),pos,sliding,error.data());
#ifdef ENGINE_GLIMMER_LONG
        const int rows=flash_rows(width,capacity);
        for(int at=0;at<width;at+=rows) {
            const int offset=at*heads*dim;
            flash_attention(q.data()+offset,key,value,attention.data(),context.data()+offset,
                            {pos+at,rows,attention_stride(),2,sliding,true},stream_id);
        }
#else
        flash_attention(q.data(),key,value,attention.data(),context.data(),
                        {pos,width,attention_stride(),2,sliding,true},stream_id);
#endif
#else
        store_keys<<<width,kv/4,0,stream.get()>>>(keys.data()+base,k.data(),pos,sliding);
        store_cache(vals.data()+base,v,pos,sliding,kv);
        Attention a{pos,width,capacity,2,sliding,true};
        attention_rows(keys.data()+base,vals.data()+base,a);
#endif
    }
#ifndef ENGINE_GLIMMER_LONG
    void attention_rows(const float *key,const float *value,Attention a) {
        auto s=stream.get();
        scores<<<dim3((a.pos+width+63)/64,heads,width),64,0,s>>>(q.data(),key,attention.data(),a);
        // Sliding windows and short prefixes keep the smaller shared workspace.
        if(a.sliding || a.pos+width<=4096)
            values<4096><<<dim3(heads,width),dim,0,s>>>(attention.data(),value,context.data(),a);
        else if(a.pos+width<=8192)
            values<8192><<<dim3(heads,width),dim,0,s>>>(attention.data(),value,context.data(),a);
        else if(a.pos+width<=16384)
            values<16384><<<dim3(heads,width),dim,0,s>>>(attention.data(),value,context.data(),a);
        else
            values<target_capacity><<<dim3(heads,width),dim,0,s>>>(attention.data(),value,context.data(),a);
    }
#endif
public:
    Row cache(int layer,int n,bool value) {
        require(layer>=0 && layer<count && n>0 && n<=capacity && (layer%4==3 || n<=ring_size),"Glimmer KV range");
        const int base=cache_rows(layer,capacity)*kv;
#ifdef ENGINE_GLIMMER_F16
        const int rows=(n+15)/16*16;
        std::vector<_Float16> tile(rows*kv);
        (value?vals:keys).read(stream,tile.data(),tile.size(),base);
        Row out(n*kv);
        for(int i=0;i<n;++i) for(int j=0;j<kv;++j)
            out[i*kv+j]=float(tile[cache_half(i,j,value)]);
#else
        if(value) return read(vals,n*kv,base);
        stream.sync();
        Row out(n*kv);
        Row tile(16*kv);
        for(int i=0;i<n;i+=16) {
            const int rows=std::min(n-i,16);
            check(hipMemcpy2D(tile.data(),64*sizeof(float),keys.data()+base+i*kv,64*sizeof(float),
                              rows*4*sizeof(float),kv/4,hipMemcpyDeviceToHost));
            for(int r=0;r<rows;++r) for(int j=0;j<kv;++j)
                out[(i+r)*kv+j]=tile[key_offset(r,j)];
        }
#endif
        return out;
    }
    Row read_taps() {return read(taps,width*tap_count*hidden);}
    explicit Device(int n,bool compact=false,int ordinal=0): stream(ordinal),count(n),peer(ordinal!=0),capacity(compact?draft_capacity:target_capacity),
        keys(cache_rows(n,capacity)*kv),vals(cache_rows(n,capacity)*kv),attention(attention_size(capacity)) {
#ifdef ENGINE_GLIMMER_F16
        // A masked WMMA tile still reads every physical slot.
        for(auto *buffer:{&keys,&vals})
            check(hipMemsetAsync(buffer->data(),0,buffer->size()*sizeof(_Float16),stream.get()));
        stream.sync();
#endif
        float *host=nullptr;
        check(hipHostMalloc(&host,output.size()*sizeof(float),ordinal?hipHostMallocPortable:0));
        staging.reset(host);
        double table[32];
        for(int i=0;i<32;++i) table[i]=std::exp2(double(i)/32);
        send(powers,table,32);
#ifdef ENGINE_GLIMMER_LONG
        init_rope();
#endif
    }
    ~Device() {
        if(inputs_pending) hip::cleanup(hipStreamSynchronize(stream.get()));
    }
    template<class T> auto upload(const std::vector<T> &w) {
        auto m=std::make_unique<Buffer<T>>(w.size());
        send(*m,w.data(),w.size());
        return m;
    }
    Matrix upload(const std::vector<Q4> &w,int cols) {
        const size_t blocks=cols/256;
        require(blocks && blocks<=features/256 && cols%256==0 && w.size()%(16*blocks)==0,"Glimmer tile");
        const size_t groups=w.size()/(16*blocks);
        auto m=std::make_unique<Buffer<Tile>>(blocks*groups);
        constexpr size_t chunk=128;
        Tile *pinned=nullptr;
        check(hipHostMalloc(&pinned,chunk*blocks*sizeof(Tile),hipHostMallocPortable));
        struct Unpin { Tile *p; ~Unpin() { if(p) hip::cleanup(hipHostFree(p)); } } unpin{pinned};
        const size_t nthreads=groups>=32 ? 8 : 1;
        for(size_t i=0;i<groups;i+=chunk) {
            const size_t n=std::min(chunk,groups-i);
            auto work=[&](size_t g0,size_t g1) {
                for(size_t j=g0;j<g1;++j) for(int row=0;row<16;++row) for(size_t b=0;b<blocks;++b) {
                    const Weight weight=transpose(w[((i+j)*16+row)*blocks+b]);
                    auto &tile=pinned[j*blocks+b];
                    tile.header[row]=weight.header;
                    std::memcpy(tile.data[row],weight.lane,sizeof(weight.lane));
                }
            };
            if(nthreads>1 && n>=nthreads) {
                std::vector<std::thread> workers;
                workers.reserve(nthreads-1);
                for(size_t t=0;t<nthreads-1;++t)
                    workers.emplace_back(work,n*t/nthreads,n*(t+1)/nthreads);
                work(n*(nthreads-1)/nthreads,n);
                for(auto &th:workers) th.join();
            } else {
                work(0,n);
            }
            check(hipMemcpyAsync(m->data()+i*blocks,pinned,n*blocks*sizeof(Tile),hipMemcpyHostToDevice,stream.get()));
            stream.sync();
        }
        return m;
    }
#ifdef ENGINE_GLIMMER_LONG
    template<class Layers,class Inspect,class Input>
    Row forward(Input &embedding,const Layers &layers,const Gamma &last,const Matrix &head,
#else
    template<class Layers,class Inspect>
    Row forward(Row &embedding,const Layers &layers,const Gamma &last,const Matrix &head,
#endif
                int pos,Inspect inspect,Projection projection,int first=0) {
        constexpr bool ids=std::is_same_v<decltype(embedding),const std::vector<int>&>;
        constexpr int columns=ids?1:hidden;
        width=embedding.size()/columns;
        require(width>=1 && width<=B && embedding.size()==size_t(width*columns) &&
                pos>=0 && pos<=capacity-width && int(layers.size())==count &&
                (first==0 || (first==18 && count==36) || ((first==26 || first==36) && count==52)),"Glimmer cache bounds");
#ifdef ENGINE_GLIMMER_LONG
        require(forward_shape(width,capacity,projection,count),"Glimmer forward width");
#endif
        auto s=stream.get();
        auto trace=[&](const char *name,int i,const Vector &buf){
            if(count==4) inspect(name,i,read(buf,width*buf.size()/B));
        };
#ifdef ENGINE_GLIMMER_LONG
        if(inputs_pending) stream.sync();
        inputs_pending=true;
        if constexpr(ids) gather(embedding);
        else send_embedding(embedding);
#else
        prepare_rope(pos);
        send_embedding(embedding);
#endif
        check(hipMemsetAsync(error.data(),0,sizeof(int),s));
        if(!first) {
            norm(x,x,nullptr);
            trace("embd_norm",-1,x);
        }
        for(int i=first;i<count;++i) {
            const auto &l=layers[i];
            if(count==52 || peer) for(int j=0;j<tap_count;++j) if(i==tap_layers[j])
                check(hipMemcpy2DAsync(taps.data()+j*hidden,tap_count*hidden*4,x.data(),hidden*4,
                                       hidden*4,width,hipMemcpyDeviceToDevice,s));
#ifdef ENGINE_GLIMMER_LONG
            const bool fused_decode=count!=4 && !wide_prompt(width) && width<block_size;
            const bool half_prefill=count!=4 && (width==4*block_size || width==B);
            if(fused_decode) {
                norm_pack_hidden<<<width,256,0,s>>>(x.data(),nullptr,nullptr,l.pre->data(),packed.data(),error.data());
                if(width==1) project_qkvg<1>(l);
                else if(width==5) project_qkvg<5>(l);
                else if(width==8) project_qkvg<8>(l);
                else {
                    mul(l.q,q,hidden);
                    mul(l.k,k,hidden);
                    mul(l.v,v,hidden);
                    mul(l.gate,gate,hidden);
                }
                const bool sliding=i%4!=3;
                const int base=cache_rows(i,capacity)*kv;
                qk_norm_rope_store_kv<<<dim3(heads+2,width),dim,0,s>>>(
                    q.data(),k.data(),v.data(),l.qnorm->data(),l.knorm->data(),rope(pos),
                    keys.data()+base,vals.data()+base,pos,sliding,error.data());
                const int rows=flash_rows(width,capacity);
                for(int at=0;at<width;at+=rows) {
                    const int offset=at*heads*dim;
                    flash_attention(q.data()+offset,keys.data()+base,vals.data()+base,attention.data(),context.data()+offset,
                                    {pos+at,rows,attention_stride(),2,sliding,true},s);
                }
                apply_gate_quantize<<<width*(heads*dim/256),32,0,s>>>(context.data(),gate.data(),powers.data(),packed.data(),error.data());
                mul(l.o,branch,heads*dim);
                norm_pack_hidden<<<width,256,0,s>>>(x.data(),branch.data(),l.post->data(),l.pre_ff->data(),packed.data(),error.data());
                if(width==1) project_ff_gate_up<1>(l);
                else if(width==5) project_ff_gate_up<5>(l);
                else if(width==8) project_ff_gate_up<8>(l);
                else {
                    mul(l.ff_gate,g,hidden);
                    mul(l.up,up,hidden);
                }
                activate_quantize<<<width*(ff/256),32,0,s>>>(g.data(),up.data(),packed.data(),error.data());
                mul(l.down,branch,ff);
                norm(branch,x,l.post_ff.get(),1e-8f,true);
                continue;
            }
            if(half_prefill) {
                norm(x,work,l.pre.get());
                pack_row<Kernel::ffn>(work);
                mul<Kernel::ffn>(l.q,q,hidden);
                mul<Kernel::ffn>(l.k,k,hidden);
                mul<Kernel::ffn>(l.v,v,hidden);
                mul<Kernel::ffn>(l.gate,gate,hidden);
                const bool sliding=i%4!=3;
                const int base=cache_rows(i,capacity)*kv;
                qk_norm_rope_store_kv<<<dim3(heads+2,width),dim,0,s>>>(
                    q.data(),k.data(),v.data(),l.qnorm->data(),l.knorm->data(),rope(pos),
                    keys.data()+base,vals.data()+base,pos,sliding,error.data());
                const int rows=flash_rows(width,capacity);
                for(int at=0;at<width;at+=rows) {
                    const int offset=at*heads*dim;
                    flash_attention(q.data()+offset,keys.data()+base,vals.data()+base,attention.data(),context.data()+offset,
                                    {pos+at,rows,attention_stride(),2,sliding,true},s);
                }
                muse::apply_gate_pack_half(s,context.data(),gate.data(),powers.data(),half_strips.data(),heads*dim/256,width,error.data());
                mul<Kernel::ffn>(l.o,branch,heads*dim);
                norm(branch,x,l.post.get(),1e-8f,true);
                norm(x,work,l.pre_ff.get());
                pack_row<Kernel::ffn>(work);
                mul<Kernel::ffn>(l.ff_gate,g,hidden);
                mul<Kernel::ffn>(l.up,up,hidden);
                muse::activate_pack_half(s,g.data(),up.data(),half_strips.data(),ff/256,width,error.data());
                mul<Kernel::ffn>(l.down,branch,ff);
                norm(branch,x,l.post_ff.get(),1e-8f,true);
                continue;
            }
#endif
            norm(x,work,l.pre.get());
            trace("attn_norm",i,work);
            pack_row(work);
            if(width==1) project_qkvg<1>(l);
            else if(width==5) project_qkvg<5>(l);
#ifdef ENGINE_GLIMMER_LONG
            else if(width==8) project_qkvg<8>(l);
#endif
            else if(wide_prompt(width)) {
                mul(l.k,k,hidden);
                mul(l.v,v,hidden);
                // K and V consume the plain rows before the paired projections reuse packed.
                pack_row<Kernel::ffn>(work);
                mul<Kernel::ffn>(l.q,q,hidden);
                mul<Kernel::ffn>(l.gate,gate,hidden);
            }
            else {
                mul<Kernel::attention>(l.q,q,hidden);
                mul(l.k,k,hidden);
                mul(l.v,v,hidden);
                mul<Kernel::attention>(l.gate,gate,hidden);
            }
            trace("Qcur",i,q);
            norm(q,q,l.qnorm.get());
            norm(k,k,l.knorm.get());
            const bool sliding=i%4!=3;
            if(sliding) apply_rope<<<dim3(heads+2,width),dim/2,0,s>>>(q.data(),k.data(),rope(pos),2);
            trace("Qcur_rope",i,q);
            trace("Kcur_rope",i,k);
            attend(i,pos,sliding);
            trace("attn_out",i,context);
            apply_gate<<<width*heads,dim,0,s>>>(context.data(),gate.data(),powers.data());
            trace("attn_gated",i,context);
            if(wide_prompt(width)) {
                pack_row<Kernel::ffn>(context);
                mul<Kernel::ffn>(l.o,branch,heads*dim);
            } else {
                pack_row(context);
                mul<Kernel::attention>(l.o,branch,heads*dim);
            }
            norm(branch,x,l.post.get(),1e-8f,true);
            trace("ffn_inp",i,x);
            norm(x,work,l.pre_ff.get());
            pack_row<Kernel::ffn>(work);
            mul<Kernel::ffn>(l.ff_gate,g,hidden);
            mul<Kernel::ffn>(l.up,up,hidden);
            activate<<<width*ff/256,256,0,s>>>(g.data(),up.data());
            trace("ffn_swiglu",i,g);
            pack_row<Kernel::ffn>(g);
            mul<Kernel::ffn>(l.down,branch,ff);
            norm(branch,x,l.post_ff.get(),1e-8f,true);
            trace("l_out",i,x);
        }
        Row y;
        if(projection!=Projection::none) {
            norm(x,work,last.get());
            trace("result_norm",-1,work);
            const int rows=width;
            if(projection==Projection::last) width=1;
#ifdef ENGINE_GLIMMER_LONG
            if(width>output_rows) {
                // Only full-prompt audits consume every row of a wide head.
                y.reserve(rows*vocab);
                for(int at=0;at<rows;at+=output_rows) {
                    width=std::min(output_rows,rows-at);
                    pack_row(work,at);
                    mul(head,output,hidden);
                    check(hipGetLastError());
                    output.read(stream,staging.get(),width*vocab);
                    y.insert(y.end(),staging.get(),staging.get()+width*vocab);
                }
            } else
#endif
            {
                pack_row(work,rows-width);
                mul(head,output,hidden);
#ifdef ENGINE_GLIMMER_LONG
                if(projection==Projection::leaders || projection==Projection::shortlist) {
                    // The head is the last consumer of work on this stream.
                    const bool sampled=projection==Projection::shortlist;
                    if(sampled)
                        sample_tiles<<<dim3(leader_count,width),32,0,s>>>(output.data(),work.data(),error.data());
                    else
                        leader_tiles<<<dim3(leader_count,width),32,0,s>>>(output.data(),work.data(),error.data());
                    check(hipGetLastError());
                    const int n=width*(sampled?sample_stride:leader_count*3);
                    int failed=0;
                    check(hipMemcpyAsync(staging.get(),work.data(),n*sizeof(float),hipMemcpyDeviceToHost,s));
                    if(!peer) check(hipMemcpyAsync(&failed,error.data(),sizeof(int),hipMemcpyDeviceToHost,s));
                    stream.sync();
                    inputs_pending=false;
                    if(!peer) require(!failed,"nonfinite Glimmer activation or scale");
                    y.assign(staging.get(),staging.get()+n);
                    width=rows;
                    return y;
                } else
#endif
                    y=read(output,width*vocab);
            }
            width=rows;
        } else {
            check(hipGetLastError());
        }
        if(!peer) require(!read_error(),"nonfinite Glimmer activation or scale");
        return y;
    }
};

template<> class Target<Device> : public Parameters<Device,Device::Gamma> {
    friend class Draft;
    friend class Pipeline;
    Prefix prefix;
public:
#ifdef ENGINE_GLIMMER_LONG
    Target(Device &backend,Source &src):Parameters(backend,src) {
        op.lookup=op.upload(embeddings);
    }
#else
    using Parameters::Parameters;
#endif
    void reset() {prefix.reset();}
    void rewind(int n) {prefix.rewind(n);}
    int size() const {return prefix.size();}
    void commit(int n) {prefix.commit(n);}
    Row embed(const std::vector<int> &tokens) const {
        require(tokens.size()<=block_size || wide_prompt(tokens.size()),"Glimmer width");
        Row x(tokens.size()*hidden);
        for(size_t t=0;t<tokens.size();++t) {
            int id=tokens[t];
            require(id>=0 && id<vocab,"Glimmer token");
            for(int i=0;i<hidden/256;++i)
                unpack(embeddings[id*(hidden/256)+i],x.data()+t*hidden+i*256);
        }
        return x;
    }
    template<class Inspect> Row project(const std::vector<int> &tokens,Inspect inspect,Projection projection=Projection::all) {
#ifdef ENGINE_GLIMMER_LONG
        return stage(tokens,0,inspect,projection);
#else
        Row x=embed(tokens);
        return stage(x,0,inspect,projection);
#endif
    }
private:
#ifdef ENGINE_GLIMMER_LONG
    template<class Inspect,class Input> Row stage(Input &x,int first,Inspect inspect,Projection projection) {
        constexpr int columns=std::is_same_v<Input,const std::vector<int>> ? 1 : hidden;
        prefix.begin(x.size()/columns,op.capacity);
#else
    template<class Inspect> Row stage(Row &x,int first,Inspect inspect,Projection projection) {
        prefix.begin(x.size()/hidden,op.capacity);
#endif
        Row logits=op.forward(x,layers,final_norm,output,prefix.size(),inspect,projection,first);
        require(std::all_of(logits.begin(),logits.end(),[](float y){return std::isfinite(y);}),
                "nonfinite Glimmer projection");
        return logits;
    }
public:
#ifdef ENGINE_GLIMMER_LONG
    int sample_row(const Row &records,int i,std::mt19937 &rng,swift::Sampling settings,int k) {
        require(i>=0 && i<op.width && records.size()==size_t(op.width*sample_stride),"Glimmer sample row");
        const float *tiles=records.data()+i*sample_stride;
        int token;
        if(sample_candidates(tiles,rng,settings,k,token)) return token;
        // Replay only this accepted row while the head output is still intact.
        Row row=op.read(op.output,vocab,i*vocab);
        require(std::all_of(row.begin(),row.end(),[](float x){return std::isfinite(x);}),
                "nonfinite Glimmer projection");
        cap(row.data());
        return draw(row.data(),&rng,settings,k);
    }
    template<class Inspect> std::vector<int> greedy(const std::vector<int> &input,Inspect inspect) {
        auto records=project(input,inspect,Projection::leaders);
        std::vector<int> ids;
        if(greedy_winners(records.data(),input.size(),ids)) return ids;
        // The head output stays intact until the next forward pass.
        Row scores=op.read(op.output,input.size()*vocab);
        for(size_t i=0;i<input.size();++i) {
            float *row=scores.data()+i*vocab;
            cap(row);
            ids.push_back(draw(row,nullptr));
        }
        return ids;
    }
#endif
    template<class Inspect> Row verify(const std::vector<int> &tokens,Inspect inspect) {
        Row logits=project(tokens,inspect);
        for(size_t i=0;i<tokens.size();++i) cap(logits.data()+i*vocab);
        return logits;
    }
    template<class Inspect> Row step(int token,Inspect inspect) {
        auto scores=verify({token},inspect);
        commit(1);
        return scores;
    }
};
}
