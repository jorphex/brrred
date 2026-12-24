#pragma once

// One wave per 144-key split and KV head. After selection the index scores
// are dead on this stream, leaving 65536 floats per query for partial results.
constexpr int swift_keys=144, swift_record=264;
constexpr int swift_splits=(Context::dense+pool_size-1+swift_keys-1)/swift_keys;
static_assert(pool_size==4 && Context::dense==pool_limit*pool_size);
static_assert(swift_keys%16==0 && swift_splits<=32 && swift_record>=258);
static_assert(16*swift_splits*swift_record<=Context::fast/pool_size);

static __device__ __forceinline__ int swift_length(int visible) {
    return visible/pool_size>pool_limit ? Context::dense+visible%pool_size : visible;
}

static __global__ __launch_bounds__(32,1) void swift_flash_tiles(const float *__restrict__ query,const _Float16 *__restrict__ keys,
                                         const _Float16 *__restrict__ values,const int *__restrict__ groups,
                                         const Position *pos,float *__restrict__ scratch) {
    using Half8=_Float16 __attribute__((ext_vector_type(8)));
    using Float8=float __attribute__((ext_vector_type(8)));
    const int t=blockIdx.z,kv=blockIdx.y,begin=blockIdx.x*swift_keys;
    const int visible=pos->start+t+1,length=swift_length(visible);
    if (begin>=length) return;
    // A sparse list belongs to one query. Replicate its eight GQA columns
    // across the WMMA tile and store only the first copy.
    const int r=threadIdx.x%16,half=threadIdx.x/16*8;
    const int head=t*16+kv*8+r%8;
    keys+=kv*Context::fast*256;
    values+=kv*Context::fast*256;
    __shared__ Half8 q[16][32];
#pragma unroll
    for (int k=0;k<16;++k) {
        Float8 x;
        __builtin_memcpy(&x,query+head*256+k*16+half,sizeof(x));
        q[k][threadIdx.x]=__builtin_convertvector(x*0.0625f,Half8);
    }

    __syncthreads();
    Float8 acc[16]{};
    float peak=-INFINITY,sum=0;
#pragma unroll 1
    for (int tile=begin;tile<min(length,begin+swift_keys);tile+=16) {
        const int logical=tile+r;
        // Only the direct suffix or the incomplete pool needs padding.
        // Repeat its last visible row rather than reading rejected draft KV.
        int row=min(logical,visible-1);
        if (visible/pool_size>pool_limit) {
            if (logical<Context::dense)
                row=groups[t*pool_limit+logical/pool_size]*pool_size+logical%pool_size;
            else row=min(visible-length+logical,visible-1);
        }
        Float8 scores{};
#pragma unroll
        for (int k=0;k<16;++k) {
            Half8 key;
            __builtin_memcpy(&key,keys+row*256+k*16+half,sizeof(key));
            scores=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key,q[k][threadIdx.x],scores);
        }
        float next=peak;
#pragma unroll
        for (int i=0;i<8;++i) {
            if (tile+half+i>=length) scores[i]=-INFINITY;
            next=fmaxf(next,scores[i]);
        }
        next=fmaxf(next,__shfl_xor(next,16,32));
        const float scale=__expf(peak-next);
        peak=next;
        sum*=scale;
        Half8 weights;
        int offsets[8];
#pragma unroll
        for (int i=0;i<8;++i) {
            const float w=__expf(scores[i]-peak);
            sum+=w;
            weights[i]=_Float16(w);
            offsets[i]=__shfl(row,half+i,32)*256+r;
        }
#pragma unroll
        for (int k=0;k<16;++k) {
            Half8 v;
#pragma unroll
            for (int i=0;i<8;++i) v[i]=values[offsets[i]+k*16];
            acc[k]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v,weights,acc[k]*scale);
        }
    }
    sum+=__shfl_xor(sum,16,32);
    if (r>=8) return;
    float *record=scratch+(head*swift_splits+blockIdx.x)*swift_record;
#pragma unroll
    for (int k=0;k<16;++k) __builtin_memcpy(record+k*16+half,&acc[k],sizeof(Float8));
    if (!half) {
        record[256]=peak;
        record[257]=sum;
    }
}

static __global__ void swift_flash_merge(const float *__restrict__ scratch,const _Float16 *__restrict__ mask,
                                         const Position *pos,float *__restrict__ out) {
    const int head=blockIdx.x,t=head/16,j=threadIdx.x,visible=pos->start+t+1;
    // Direct rows in mixed batches have neither a mask nor a group list.
    if (visible/pool_size>pool_limit && mask[t]!=0) {
        out[head*256+j]=__builtin_nanf("");
        return;
    }
    const int count=(swift_length(visible)+swift_keys-1)/swift_keys;
    const float *record=scratch+head*swift_splits*swift_record;
    __shared__ float factors[swift_splits],den;
    if (j<32) {
        const float local=j<count ? record[j*swift_record+256] : -INFINITY;
        float peak=local;
#pragma unroll
        for (int i=16;i;i/=2) peak=fmaxf(peak,__shfl_xor(peak,i,32));
        const float scale=__expf(local-peak);
        if (j<count) factors[j]=scale;
        const float sum=sum32(j<count ? record[j*swift_record+257]*scale : 0.f);
        if (!j) den=sum;
    }
    __syncthreads();
    float value=0;
    for (int i=0;i<count;++i) value=fmaf(record[i*swift_record+j],factors[i],value);
    out[head*256+j]=value/den;
}
