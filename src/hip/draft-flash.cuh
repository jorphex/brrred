#pragma once

// Single-pass split-K FlashAttention for 256K DFlash2 draft layers (head_dim=128, 2 KV heads, 16 Q heads, 2048 sliding window).
constexpr int draft_flash_window=2048, draft_flash_chunk=256, draft_flash_record=132;
constexpr int draft_flash_max_splits=(draft_flash_window+tokens+15+draft_flash_chunk-1)/draft_flash_chunk;
static_assert(draft_flash_chunk%16==0 && draft_flash_max_splits<=16 && draft_flash_record>=130);

static __device__ __host__ inline int draft_flash_base(int start) {
    return (start+1>draft_flash_window ? start+1-draft_flash_window : 0)/16*16;
}

static __global__ void draft_flash_tiles(const float *__restrict__ query,const _Float16 *__restrict__ keys,
                                         const _Float16 *__restrict__ values,float *__restrict__ scratch,
                                         int start,int width,int stride) {
    using Half8=_Float16 __attribute__((ext_vector_type(8)));
    using Float8=float __attribute__((ext_vector_type(8)));
    const int r=threadIdx.x%16, half=threadIdx.x/16*8;
    const int kv=blockIdx.z, split=blockIdx.y;
    const int t=2*blockIdx.x+r/8, head=kv*8+r%8;
    const int base=draft_flash_base(start);
    const int begin=base+split*draft_flash_chunk;
    const int total=start+width;
    if (begin>=total) return;
    keys+=kv*stride*128;
    values+=kv*stride*128;

    Half8 q[8];
    const float qscale=1.f/sqrtf(128.f);
#pragma unroll
    for (int k=0;k<8;++k) {
        if (t<width) {
            Float8 x;
            __builtin_memcpy(&x,query+(t*16+head)*128+k*16+half,sizeof(x));
            q[k]=__builtin_convertvector(x*qscale,Half8);
        } else {
            q[k]=Half8{};
        }
    }

    Float8 acc[8]{};
    float peak=-INFINITY, sum=0;
    const int limit=min(total,begin+draft_flash_chunk);
    const int causal_end=start+min(t,width-1);
    const int win_first=max(0,causal_end+1-draft_flash_window);
#pragma unroll 1
    for (int tile=begin;tile<limit;tile+=16) {
        const int pos=min(tile+r,total-1);
        Float8 scores{};
#pragma unroll
        for (int k=0;k<8;++k) {
            Half8 key;
            __builtin_memcpy(&key,keys+pos*128+k*16+half,sizeof(key));
            scores=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key,q[k],scores);
        }
        float next=peak;
#pragma unroll
        for (int i=0;i<8;++i) {
            const int p=tile+half+i;
            if (p<win_first || p>causal_end) scores[i]=-INFINITY;
            next=fmaxf(next,scores[i]);
        }
        next=fmaxf(next,__shfl_xor(next,16,32));
        const float scale=isfinite(next) ? __expf(peak-next) : 0.f;
        peak=next;
        sum*=scale;
        Half8 weights;
        int offsets[8];
#pragma unroll
        for (int i=0;i<8;++i) {
            const float w=isfinite(peak) ? __expf(scores[i]-peak) : 0.f;
            sum+=w;
            weights[i]=_Float16(w);
            offsets[i]=min(tile+half+i,total-1)*128+r;
        }
#pragma unroll
        for (int k=0;k<8;++k) {
            Half8 v;
#pragma unroll
            for (int i=0;i<8;++i) v[i]=values[offsets[i]+k*16];
            acc[k]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v,weights,acc[k]*scale);
        }
    }
    sum+=__shfl_xor(sum,16,32);
    if (t>=width) return;
    const int out_head=t*16+head;
    float *record=scratch+(out_head*draft_flash_max_splits+split)*draft_flash_record;
#pragma unroll
    for (int k=0;k<8;++k) __builtin_memcpy(record+k*16+half,&acc[k],sizeof(Float8));
    if (!half) {
        record[128]=peak;
        record[129]=sum;
    }
}

static __global__ void draft_flash_merge(const float *__restrict__ scratch,float *__restrict__ out,int start) {
    const int head=blockIdx.x, t=head/16, j=threadIdx.x;
    const int base=draft_flash_base(start);
    const int count=(start+t+1-base+draft_flash_chunk-1)/draft_flash_chunk;
    const float *record=scratch+head*draft_flash_max_splits*draft_flash_record;
    __shared__ float factors[draft_flash_max_splits], den;
    if (j<32) {
        const float local=j<count ? record[j*draft_flash_record+128] : -INFINITY;
        float peak=local;
#pragma unroll
        for (int i=16;i;i/=2) peak=fmaxf(peak,__shfl_xor(peak,i,32));
        const float scale=(j<count && isfinite(local)) ? __expf(local-peak) : 0.f;
        if (j<count) factors[j]=scale;
        const float sum=sum32(j<count ? record[j*draft_flash_record+129]*scale : 0.f);
        if (!j) den=sum;
    }
    __syncthreads();
    float value=0;
    for (int i=0;i<count;++i) value=fmaf(record[i*draft_flash_record+j],factors[i],value);
    out[head*128+j]=value/den;
}
