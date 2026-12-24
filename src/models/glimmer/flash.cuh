#pragma once

static_assert(heads==32 && dim==128 && kv==2*dim && ring_size%16==0);
#ifdef ENGINE_GLIMMER_LONG
static constexpr int flash_threads=2*dim, flash_chunks=4*flash_threads;
static_assert(flash_record>=dim+2 && flash_record%4==0);
static_assert(target_capacity<=flash_chunks*flash_chunk && window+15<=dim*flash_chunk);
static_assert(1LL*prefill_rows*heads*flash_stride(flash_chunks*flash_chunk,block_size)<=0x7fffffff);
#else
static_assert(target_capacity==dim*flash_chunk && flash_record<=flash_chunk);
#endif

static __device__ __forceinline__ int record_stride(Attention a) {
#ifdef ENGINE_GLIMMER_LONG
    return a.stride;
#else
    return max(a.stride,flash_record);
#endif
}

#ifdef ENGINE_GLIMMER_LONG
template<int Groups=2>
#endif
static __global__ void flash_tiles(const float *__restrict__ query,const _Float16 *__restrict__ keys,
                                   const _Float16 *__restrict__ vals,float *__restrict__ scratch,Attention a) {
    using Half8=_Float16 __attribute__((ext_vector_type(8)));
    using Float8=float __attribute__((ext_vector_type(8)));
#ifndef ENGINE_GLIMMER_LONG
    constexpr int Groups=2;
#endif
    constexpr int per_group=heads/Groups,rows=16/per_group;
    const int group=blockIdx.z,r=threadIdx.x%16,half=threadIdx.x/16*8;
    // Four draft rows share a KV tile. Align pos+t+1 to groups of four
    // so their first visible keys always round down to the same tile.
    static_assert(window%16==0 && (Groups==2 || Groups==8));
    const int row=int(blockIdx.x)*rows+r/per_group-(a.pos+1)%rows;
    const int t=rows==1 ? row : min(max(row,0),a.width-1);
    const int end=a.end(t),first=end-a.length(t),begin=first/16*16+blockIdx.y*flash_chunk;
    if(begin>=end) return;
    const int head=t*heads+group*per_group+r%per_group;
    Half8 q[8];
#pragma unroll
    for(int k=0;k<8;++k) {
        Float8 x;
        __builtin_memcpy(&x,query+head*dim+k*16+half,sizeof(x));
        q[k]=__builtin_convertvector(x,Half8);
    }
    Float8 acc[8]{};
    float peak=-INFINITY,sum=0;
#pragma unroll 1
    for(int tile=begin;tile<min(end,begin+flash_chunk);tile+=16) {
        const int base=(cache_slot(tile,a.sliding)/16*Groups+group)*16*dim;
        Float8 scores{};
#pragma unroll
        for(int k=0;k<8;++k) {
            Half8 key;
            __builtin_memcpy(&key,keys+base+k*256+half*16+r*8,sizeof(key));
            scores=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key,q[k],scores);
        }
        // A pair of lanes owns the 16 scores for one head. Every tile intersects the mask.
        float next=peak;
#pragma unroll
        for(int i=0;i<8;++i) {
            const int pos=tile+half+i;
            scores[i]=pos>=first && pos<end ? scores[i]*0x1.6a09e6p-4f : -INFINITY;
            next=fmaxf(next,scores[i]);
        }
        next=fmaxf(next,__shfl_xor(next,16,32));
        const float scale=__expf(peak-next);
        peak=next;
        sum*=scale;
        Half8 weights;
#pragma unroll
        for(int i=0;i<8;++i) {
            const float w=__expf(scores[i]-peak);
            sum+=w;
            weights[i]=_Float16(w);
        }
#pragma unroll
        for(int k=0;k<8;++k) {
            Half8 v;
            __builtin_memcpy(&v,vals+base+(k*16+r)*16+half,sizeof(v));
            acc[k]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v,weights,acc[k]*scale);
        }
    }
    sum+=__shfl_xor(sum,16,32);
    if(row!=t) return;
    float *record=scratch+head*record_stride(a)+blockIdx.y*flash_record;
#pragma unroll
    for(int k=0;k<8;++k) __builtin_memcpy(record+k*16+half,&acc[k],sizeof(Float8));
    if(!half) {
        record[dim]=peak;
        record[dim+1]=sum;
    }
}

static __global__ void flash_merge(const float *__restrict__ scratch,float *__restrict__ out,Attention a) {
    const int t=blockIdx.y,head=t*heads+blockIdx.x,j=threadIdx.x;
    const int end=a.end(t),begin=(end-a.length(t))/16*16;
    const int count=(end-begin+flash_chunk-1)/flash_chunk;
    const float *record=scratch+head*record_stride(a);
    __shared__ float peaks[4],sums[4],weights[dim];
    const float local=j<count ? record[j*flash_record+dim] : -INFINITY;
    float peak=local;
    for(int i=16;i;i/=2) peak=fmaxf(peak,__shfl_xor(peak,i,32));
    if(j%32==0) peaks[j/32]=peak;
    __syncthreads();
    peak=fmaxf(fmaxf(peaks[0],peaks[1]),fmaxf(peaks[2],peaks[3]));
    const float scale=__expf(local-peak);
    weights[j]=scale;
    float sum=j<count ? record[j*flash_record+dim+1]*scale : 0.f;
    for(int i=16;i;i/=2) sum+=__shfl_xor(sum,i,32);
    if(j%32==0) sums[j/32]=sum;
    __syncthreads();
    float result=0;
#pragma unroll 8
    for(int i=0;i<count;++i) result=fmaf(record[i*flash_record+j],weights[i],result);
    out[head*dim+j]=result/((sums[0]+sums[1])+(sums[2]+sums[3]));
}

#ifdef ENGINE_GLIMMER_LONG
// Only full attention can exceed 128 chunks. Four records per lane cover 256K tokens.
static __global__ void flash_merge_long(const float *__restrict__ scratch,float *__restrict__ out,
                                        Attention a,int first) {
    const int t=first+blockIdx.y,head=t*heads+blockIdx.x,j=threadIdx.x;
    const int count=(a.end(t)+flash_chunk-1)/flash_chunk;
    const float *record=scratch+head*a.stride;
    __shared__ float peaks[8],sums[8],weights[flash_chunks],odd[dim];
    float local[4],peak=-INFINITY;
#pragma unroll
    for(int k=0;k<4;++k) {
        const int i=j+k*flash_threads;
        local[k]=i<count ? record[i*flash_record+dim] : -INFINITY;
        peak=fmaxf(peak,local[k]);
    }
    for(int i=16;i;i/=2) peak=fmaxf(peak,__shfl_xor(peak,i,32));
    if(j%32==0) peaks[j/32]=peak;
    __syncthreads();
    peak=peaks[j%8];
    for(int i=4;i;i/=2) peak=fmaxf(peak,__shfl_xor(peak,i,8));
    float sum=0;
#pragma unroll
    for(int k=0;k<4;++k) {
        const int i=j+k*flash_threads;
        if(i<count) {
            const float scale=__expf(local[k]-peak);
            weights[i]=scale;
            sum=fmaf(record[i*flash_record+dim+1],scale,sum);
        }
    }
    for(int i=16;i;i/=2) sum+=__shfl_xor(sum,i,32);
    if(j%32==0) sums[j/32]=sum;
    __syncthreads();

    // Two lanes per channel, each with four independent chains of at most 128 FMAs.
    float acc[4]{};
    for(int i=j/dim;i<count;i+=8) {
#pragma unroll
        for(int k=0;k<4;++k) {
            const int row=i+2*k;
            if(row<count) acc[k]=fmaf(record[row*flash_record+j%dim],weights[row],acc[k]);
        }
    }
    const float result=(acc[0]+acc[1])+(acc[2]+acc[3]);
    if(j>=dim) odd[j-dim]=result;
    __syncthreads();
    if(j<dim) {
        sum=sums[j%8];
        for(int i=4;i;i/=2) sum+=__shfl_xor(sum,i,8);
        out[head*dim+j]=(result+odd[j])/sum;
    }
}

static constexpr int full_queries=8;
// Keep the full-tile recurrence inline. Sharing helpers with flash_tiles changes
// scheduling and register lifetimes on gfx1201. Recheck both kernels together.
static __global__ void flash_global128(const float *__restrict__ query,const _Float16 *__restrict__ keys,
                                       const _Float16 *__restrict__ vals,float *__restrict__ scratch,Attention a) {
    using Half8=_Float16 __attribute__((ext_vector_type(8)));
    using Float8=float __attribute__((ext_vector_type(8)));
    const int wave=threadIdx.x/32,lane=threadIdx.x%32;
    const int t=blockIdx.x*full_queries+wave,group=blockIdx.z,r=lane%16,half=lane/16*8;
    const int head=t*heads+group*16+r;
    Half8 q[8];
#pragma unroll
    for(int k=0;k<8;++k) {
        Float8 x;
        __builtin_memcpy(&x,query+head*dim+k*16+half,sizeof(x));
        q[k]=__builtin_convertvector(x,Half8);
    }
    Float8 acc[8]{};
    float peak=-INFINITY,sum=0;
    static_assert(prefill_rows==128 && flash_chunk==256 && full_queries==8);
    constexpr int steps=full_keys/16;
    const int base=blockIdx.y*full_keys*kv+group*16*dim;
    // Each query wave fetches one of the eight fragments for all query waves.
    keys+=base+wave*256+half*16+r*8;
    vals+=base+wave*256+r*16+half;
    __shared__ Half8 tile_k[2][8][32],tile_v[2][8][32];
    Half8 next_k,next_v;
    __builtin_memcpy(&next_k,keys,sizeof(Half8));
    __builtin_memcpy(&next_v,vals,sizeof(Half8));
#pragma unroll 1
    for(int step=0;step<steps;++step) {
        const int slot=step&1;
        tile_k[slot][wave][lane]=next_k;
        tile_v[slot][wave][lane]=next_v;
        // The previous barrier completed all reads of this slot two steps back.
        __syncthreads();
        if(step+1<steps) {
            __builtin_memcpy(&next_k,keys+(step+1)*16*kv,sizeof(Half8));
            __builtin_memcpy(&next_v,vals+(step+1)*16*kv,sizeof(Half8));
        }
        __builtin_amdgcn_sched_barrier(0);
        Float8 scores{};
#pragma unroll
        for(int k=0;k<8;++k)
            scores=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tile_k[slot][k][lane],q[k],scores);
        float next=peak;
#pragma unroll
        for(int i=0;i<8;++i) {
            scores[i]*=0x1.6a09e6p-4f;
            next=fmaxf(next,scores[i]);
        }
        next=fmaxf(next,__shfl_xor(next,16,32));
        const float scale=__expf(peak-next);
        peak=next;
        sum*=scale;
        Half8 weights;
#pragma unroll
        for(int i=0;i<8;++i) {
            const float w=__expf(scores[i]-peak);
            sum+=w;
            weights[i]=_Float16(w);
        }
#pragma unroll
        for(int k=0;k<8;++k) {
            acc[k]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tile_v[slot][k][lane],weights,acc[k]*scale);
        }
    }
    sum+=__shfl_xor(sum,16,32);
    float *record=scratch+head*record_stride(a)+blockIdx.y*flash_record;
#pragma unroll
    for(int k=0;k<8;++k) __builtin_memcpy(record+k*16+half,&acc[k],sizeof(Float8));
    if(!half) {
        record[dim]=peak;
        record[dim+1]=sum;
    }
}
#endif

inline void flash_attention(const float *query,const _Float16 *keys,const _Float16 *vals,
                            float *scratch,float *out,Attention a,hipStream_t s) {
    const int span=std::min(a.pos+a.width,a.sliding ? window+15 : target_capacity);
    int chunks=(span+flash_chunk-1)/flash_chunk;
#ifdef ENGINE_GLIMMER_LONG
    if(!a.sliding && a.causal && a.width==prefill_rows && a.pos>=full_keys) {
        const int full=a.pos/full_keys;
        flash_global128<<<dim3(a.width/full_queries,full,2),32*full_queries,0,s>>>(query,keys,vals,scratch,a);
        // Rebase the masked suffix by whole records, keeping per-head stride and merge indices.
        Attention tail=a;
        tail.pos-=full*full_keys;
        const int offset=full*full_keys*kv;
        const int suffix=(tail.pos+a.width+flash_chunk-1)/flash_chunk;
        flash_tiles<<<dim3(a.width,suffix,2),32,0,s>>>(
            query,keys+offset,vals+offset,scratch+full*flash_record,tail);
        // The merge counts each prefix record as one 256-key chunk.
        a.pos=full*flash_chunk+tail.pos;
        chunks=full+suffix;
    } else
#endif
        flash_tiles<<<dim3(a.width,chunks,2),32,0,s>>>(query,keys,vals,scratch,a);
#ifdef ENGINE_GLIMMER_LONG
    // Use the short merge through 128 records per row.
    const int prefix=chunks<=dim ? a.width : std::max(0,dim*flash_chunk-a.pos);
    if(prefix) flash_merge<<<dim3(heads,prefix),dim,0,s>>>(scratch,out,a);
    if(prefix<a.width)
        flash_merge_long<<<dim3(heads,a.width-prefix),flash_threads,0,s>>>(scratch,out,a,prefix);
#else
    flash_merge<<<dim3(heads,a.width),dim,0,s>>>(scratch,out,a);
#endif
}
