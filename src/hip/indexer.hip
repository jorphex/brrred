#include "layers.hpp"

namespace engine::swift {
static __device__ __forceinline__ float sum32(float x) {
#pragma unroll
    for (int i = 1; i < 32; i *= 2) x += __shfl_xor(x, i, 32);
    return x;
}

// The opening seven positions use BF16 WMMA with eight independent partial sums.
static __global__ void opening_project(const uint16_t *w,const float *x,float *out) {
    using B8 = short __attribute__((ext_vector_type(8)));
    using F8 = float __attribute__((ext_vector_type(8)));
    const int tid=threadIdx.x, wave=tid/32, row=tid%16, half=(tid%32)/16*8;
    __shared__ float partial[8][7][16];
    F8 sum{};
    for (int k=wave*64;k<hidden;k+=512) {
#pragma unroll
        for (int j=0;j<64;j+=16) {
            B8 a{},b{};
#pragma unroll
            for (int i=0;i<8;++i) {
                const int col=k+j+half+i;
                a[i]=short(w[(blockIdx.x*16+row)*hidden+col]);
                if (row<7) {
                    const unsigned bits=__float_as_uint(x[row*hidden+col]);
                    b[i]=short((bits+0x7fffu+((bits>>16)&1u))>>16);
                }
            }
            sum=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a,b,sum);
        }
    }
    if (row<7) for(int i=0;i<8;++i) partial[wave][row][half+i]=sum[i];
    __syncthreads();
    if (tid<112) {
        float v=0;
        for(int i=0;i<8;++i) v+=partial[i][tid/16][row];
        out[tid/16*gridDim.x*16+blockIdx.x*16+row]=v;
    }
}

// Continue with the one-row reference reduction even when evaluating a batch.
static __global__ void aligned_project(const uint16_t *w,const float *x,float *out) {
    const int row=blockIdx.x,t=blockIdx.y,tid=threadIdx.x;
    w+=row*hidden;
    x+=t*hidden;
    float v=0;
    for(int i=tid*2;i<hidden;i+=512) {
        v=fmaf(__uint_as_float(unsigned(w[i])<<16),x[i],v);
        v=fmaf(__uint_as_float(unsigned(w[i+1])<<16),x[i+1],v);
    }
    v=sum32(v);
    __shared__ float wave[8];
    if (!(tid%32))wave[tid/32]=v;
    __syncthreads();
    if (tid<32) {
        v=sum32(tid<8?wave[tid]:0);
        if (!tid) out[t*gridDim.x+row]=v;
    }
}

static __global__ void append_index(const float *raw,_Float16 *keys,const Position *pos) {
    const int i=blockIdx.x*128+threadIdx.x;
    keys[pos->start*128+i]=_Float16(raw[i]);
}

// Normalize each 128-wide index head and rotate its first 64 columns.
template<bool Pool>
static __global__ void normalize_index(float *q,const float *gamma,const Position *pos,int count,
                                       const _Float16 *keys,_Float16 *pooled,float theta) {
    const int lane=threadIdx.x;
    const int group=pos->start/4+blockIdx.x;
    if constexpr (Pool) {
        if ((group+1)*4>pos->start+count) return;
    }
    const int position=Pool ? group*4 : pos->start+blockIdx.x/4;
    float x[4];
#pragma unroll
    for (int j=0;j<4;++j) {
        const int col=lane*4+j;
        if constexpr(Pool) {
            auto src=keys+group*512+col;
            x[j]=(((float(src[0])+float(src[128]))+float(src[256]))+float(src[384]))*.25f;
        } else x[j]=q[blockIdx.x*128+col];
    }
    float sum=sum32(fmaf(x[3],x[3],fmaf(x[2],x[2],fmaf(x[0],x[0],x[1]*x[1]))));
    const float scale=rsqrtf(fmaf(sum,1.f/128,1.e-6f));
    __shared__ float tmp[128];
    for(int j=0;j<4;++j) tmp[4*lane+j]=(x[j]*scale)*gamma[4*lane+j];
    __syncthreads();
    const float angle=position*powf(theta,float(lane));
    const float a=tmp[lane],b=tmp[lane+32],c=cosf(angle),s=sinf(angle);
    float y=fmaf(a,c,-(b*s)),z=fmaf(a,s,b*c);
    if constexpr (Pool) {
        // Stock materializes both rotations in FP32 before scattering to the half cache.
        asm("" : "+v"(y), "+v"(z));
        _Float16 *out=pooled+group*128;
        out[lane]=_Float16(y);out[lane+32]=_Float16(z);
        out[lane+64]=_Float16(tmp[lane+64]);out[lane+96]=_Float16(tmp[lane+96]);
    } else {
        float *out=q+blockIdx.x*128;
        out[lane]=y; out[lane+32]=z;
        out[lane+64]=tmp[lane+64];out[lane+96]=tmp[lane+96];
    }
}

template<int Columns>
static __device__ __forceinline__ void score_pools(const float *q,const _Float16 *pooled,const Position *pos,float *scores) {
    const int t=blockIdx.y, group=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    const int full=(pos->start+t+1)/4;
    if (full<=512) return;
    float score=-INFINITY;
    if (group<full) {
        score=0;
        for (int h=0;h<4;++h) {
            float dot=0;
            for(int i=4*lane;i<4*lane+4;++i)
                dot=fmaf(q[(4*t+h)*128+i],float(pooled[group*128+i]),dot);
            dot=sum32(dot);
            score=isfinite(dot)?fmaf(fmaxf(dot,0.f),0x1.6a09e6p-4f,score):__builtin_nanf("");
        }
    }
    if (!lane) scores[t*Columns+group]=score;
}

static __global__ void index_scores(const float *q,const _Float16 *pooled,const Position *pos,float *scores) {
    score_pools<1024>(q,pooled,pos,scores);
}

static __global__ void extended_scores(const float *q,const _Float16 *pooled,const Position *pos,float *scores) {
    score_pools<2048>(q,pooled,pos,scores);
}

template<int Columns>
static __device__ __forceinline__ void select_direct(const float *scores,const Position *pos,_Float16 *mask,int stride) {
    const int t=blockIdx.x, i=threadIdx.x;
    const int full=(pos->start+t+1)/4;
    if (full<=512) return;
    __shared__ int order[1024];
    __shared__ float value[1024];
    mask+=t*stride;
    for (int j=i;j<1024;j+=512) {
        order[j]=j;
        value[j]=scores[t*Columns+j];
        if (j<full) for (int col=0;col<4;++col) mask[4*j+col]=_Float16(-INFINITY);
    }
    const int bad=__syncthreads_or(!isfinite(value[i]) || (i+512<full && !isfinite(value[i+512])));
    if (bad) {
        if (!i) mask[0]=_Float16(__builtin_nanf(""));
        return;
    }
    // HIP uses a bitonic network through 1024 padded columns. At 1024
    // real pools the extra sentinel forces radix selection with low-ID ties.
    for (int k=2;k<=1024;k*=2) {
        for (int step=k/2;step;step/=2) {
            const int a=i*2-(i&(step-1)), b=a+step;
            const int x=order[a],y=order[b];
            const bool tie=full==1024 && value[x]==value[y];
            const bool swap=(a&k) ? (tie?x<y:value[x]>value[y]) : (tie?x>y:value[x]<value[y]);
            if (swap) { order[a]=y; order[b]=x; }
            __syncthreads();
        }
    }
    for(int col=0;col<4;++col) mask[4*order[i]+col]=0;
}

static __global__ void select_groups(const float *scores,const Position *pos,_Float16 *mask,int stride) {
    select_direct<1024>(scores,pos,mask,stride);
}

static_assert(Context::extended==2048*pool_size && pool_limit==512);
static __global__ void extended_groups(const float *scores,const Position *pos,_Float16 *mask,int *groups) {
    const int t=blockIdx.x, i=threadIdx.x, visible=pos->start+t+1;
    if (visible<=Context::direct) {
        select_direct<2048>(scores,pos,mask,Context::extended);
        return;
    }
    scores+=t*2048;
    const int full=visible/pool_size;
    mask+=t*Context::extended;
    groups+=t*pool_limit;
    __shared__ int order[2048];
    __shared__ unsigned key[2048];
    bool bad=false;
    for (int j=i;j<2048;j+=512) {
        order[j]=j;
        const float value=scores[j];
        const unsigned bits=__float_as_uint(value);
        key[j]=bits>>31?~bits:bits^0x80000000u;
        if (j<full) {
            bad |= !isfinite(value);
            for (int col=0;col<4;++col) mask[4*j+col]=_Float16(-INFINITY);
        }
    }
    if (__syncthreads_or(bad)) {
        // Keep all gathers in bounds and propagate the invalid mask entry.
        groups[i]=i;
        if (!i) mask[0]=_Float16(__builtin_nanf(""));
        return;
    }
    // The extra sentinel forces radix selection at every sparse length.
    // Only real pools can win. Match the radix key, then prefer lower IDs.
    for (int k=2;k<=2048;k*=2) {
        for (int step=k/2;step;step/=2) {
            for (int pair=i;pair<1024;pair+=512) {
                const int a=pair*2-(pair&(step-1)), b=a+step;
                const int x=order[a],y=order[b];
                const bool before=key[x]==key[y]?x<y:key[x]>key[y];
                if ((a&k)?before:!before) { order[a]=y; order[b]=x; }
            }
            __syncthreads();
        }
    }
    // Stock traverses the selected mask in ascending position order.
    for (int k=2;k<=512;k*=2) {
        for (int step=k/2;step;step/=2) {
            if (i<256) {
                const int a=i*2-(i&(step-1)), b=a+step;
                const int x=order[a],y=order[b];
                if ((a&k)?x<y:x>y) { order[a]=y; order[b]=x; }
            }
            __syncthreads();
        }
    }
    groups[i]=order[i];
    for (int col=0;col<4;++col) mask[4*order[i]+col]=0;
}

template<int Columns>
static __global__ void long_scores(const float *q,const _Float16 *pooled,const Position *pos,float *scores) {
    score_pools<Columns>(q,pooled,pos,scores);
}

static __device__ __forceinline__ unsigned scan32(unsigned x,int lane) {
#pragma unroll
    for (int step=1;step<32;step*=2) {
        const unsigned y=__shfl_up(x,step,32);
        if (lane>=step) x+=y;
    }
    return x;
}

static_assert(pool_size==4 && pool_limit==512);
template<int Columns>
static __global__ void long_groups(const float *scores,const Position *pos,_Float16 *mask,int *groups) {
    static_assert(Columns==4096 || Columns==8192);
    constexpr int stride=Columns*pool_size, per_thread=Columns/512;
    const int t=blockIdx.x, i=threadIdx.x, visible=pos->start+t+1;
    if (visible<=Context::direct) {
        select_direct<Columns>(scores,pos,mask,stride);
        return;
    }
    scores+=t*Columns;
    mask+=t*stride;
    groups+=t*pool_limit;
    const int full=visible/pool_size, wave=i/32, lane=i%32;
    unsigned key[per_thread];
    bool bad=false;
#pragma unroll
    for (int j=0;j<per_thread;++j) {
        const int id=i*per_thread+j;
        const float value=scores[id];
        const unsigned bits=__float_as_uint(value);
        key[j]=bits>>31?~bits:bits^0x80000000u;
        if (id<full) {
            bad |= !isfinite(value);
            for (int col=0;col<4;++col) mask[4*id+col]=_Float16(-INFINITY);
        }
    }
    if (__syncthreads_or(bad)) {
        groups[i]=i;
        if (!i) mask[0]=_Float16(__builtin_nanf(""));
        return;
    }

    // Find the 512th largest radix key. Each wave counts into its own
    // histogram. The first wave scans the bins from highest to lowest.
    __shared__ unsigned bins[16][32],cutoff,needed;
    unsigned prefix=0, matched=0, rank=pool_limit;
    for (int shift=30;shift>=0;shift-=5) {
        bins[wave][lane]=0;
        __syncthreads();
#pragma unroll
        for (int j=0;j<per_thread;++j)
            if ((key[j]&matched)==prefix) atomicAdd(&bins[wave][(key[j]>>shift)&31u],1u);
        __syncthreads();
        if (!wave) {
            const unsigned digit=31-lane;
            unsigned n=0;
            for (int w=0;w<16;++w) n+=bins[w][digit];
            const unsigned end=scan32(n,lane);
            if (end-n<rank && rank<=end) {
                cutoff=prefix|(digit<<shift);
                needed=rank-(end-n);
            }
        }
        __syncthreads();
        prefix=cutoff;
        rank=needed;
        matched|=31u<<shift;
    }

    // Pack the counts above and at cutoff into separate 16-bit halves.
    // Scanning both by ID gives low-ID ties and chronological gather slots.
    unsigned count=0;
#pragma unroll
    for (int j=0;j<per_thread;++j) count+=key[j]>prefix?1u:(key[j]==prefix?65536u:0u);
    const unsigned end=scan32(count,lane);
    if (lane==31) bins[0][wave]=end;
    __syncthreads();
    const unsigned total=lane<16?bins[0][lane]:0;
    const unsigned before=end-count+__shfl(scan32(total,lane)-total,wave,32);
    unsigned ties=before>>16, slot=(before&65535u)+min(ties,rank);
#pragma unroll
    for (int j=0;j<per_thread;++j) {
        if (key[j]>prefix || (key[j]==prefix && ties++<rank)) {
            const int id=i*per_thread+j;
            groups[slot++]=id;
            for (int col=0;col<4;++col) mask[4*id+col]=0;
        }
    }
}

constexpr int fast_columns=Context::fast/pool_size;
static_assert(fast_columns==65536);

// Adjacent blocks share pooled keys across queries. Each wave keeps its four
// query heads in registers for up to eight visible pools.
static __global__ void fast_scores(const float *q,const _Float16 *pooled,const Position *pos,float *scores) {
    const int t=blockIdx.x,lane=threadIdx.x%32,first=64*blockIdx.y+threadIdx.x/32;
    const int full=(pos->start+t+1)/pool_size;
    if (full<=pool_limit || first>=full) return;
    float query[4][4];
#pragma unroll
    for (int h=0;h<4;++h) __builtin_memcpy(query[h],q+(4*t+h)*128+4*lane,16);
    for (int group=first;group<first+64 && group<full;group+=8) {
        _Float16 key[4];
        __builtin_memcpy(key,pooled+group*128+4*lane,8);
        float score=0;
#pragma unroll
        for (int h=0;h<4;++h) {
            float dot=0;
#pragma unroll
            for (int i=0;i<4;++i) dot=fmaf(query[h][i],float(key[i]),dot);
            dot=sum32(dot);
            score=isfinite(dot)?fmaf(fmaxf(dot,0.f),0x1.6a09e6p-4f,score):__builtin_nanf("");
        }
        if (!lane) scores[t*fast_columns+group]=score;
    }
}

// 16 queries x 16 pools per wave using gfx1201 FP16 WMMA, reusing each pooled
// key across 16 queries and all 4 indexer heads (64x lower VRAM bandwidth).
static __global__ void fast_scores_wide(const float *__restrict__ q,const _Float16 *__restrict__ pooled,
                                        const Position *pos,float *__restrict__ scores) {
    using Half8=_Float16 __attribute__((ext_vector_type(8)));
    using Float8=float __attribute__((ext_vector_type(8)));
    const int t0=blockIdx.x*16,g0=(blockIdx.y*4+threadIdx.y)*16;
    const int max_full=(pos->start+t0+16)/pool_size;
    if (max_full<=pool_limit || g0>=max_full) return;
    const int lane=threadIdx.x,r=lane&15,half=(lane>>4)*8;
    const int g_idx=min(g0+r,max_full-1);
    Half8 key[8];
#pragma unroll
    for (int k=0;k<8;++k) __builtin_memcpy(&key[k],pooled+size_t(g_idx)*128+k*16+half,sizeof(Half8));
    float acc[8]{};
    for (int h=0;h<4;++h) {
        Float8 dot{};
#pragma unroll
        for (int k=0;k<8;++k) {
            Float8 qf;
            __builtin_memcpy(&qf,q+size_t(4*(t0+r)+h)*128+k*16+half,sizeof(Float8));
            const Half8 qh=__builtin_convertvector(qf,Half8);
            dot=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key[k],qh,dot);
        }
#pragma unroll
        for (int i=0;i<8;++i)
            acc[i]=isfinite(dot[i])?fmaf(fmaxf(dot[i],0.f),0x1.6a09e6p-4f,acc[i]):__builtin_nanf("");
    }
    const int full=(pos->start+t0+r+1)/pool_size;
    if (full>pool_limit) {
#pragma unroll
        for (int i=0;i<8;++i) {
            const int g=g0+half+i;
            if (g<full) scores[size_t(t0+r)*fast_columns+g]=acc[i];
        }
    }
}

static __device__ __forceinline__ unsigned fast_key(float value) {
    const unsigned bits=value==0.f?0u:__float_as_uint(value);
    return bits>>31?~bits:bits^0x80000000u;
}

// One block per query. Stream scores in coalesced passes so a full context
// needs neither a per-lane array of keys nor a full-width sorted permutation.
static __global__ __launch_bounds__(1024) void fast_groups(const float *scores,const Position *pos,
                                                            _Float16 *mask,int *groups) {
    const int t=blockIdx.x,i=threadIdx.x,wave=i/32,lane=i%32;
    const int full=(pos->start+t+1)/pool_size;
    if (full<=pool_limit) return;
    scores+=t*fast_columns;
    groups+=t*pool_limit;
    mask+=t;
    __shared__ unsigned bins[32][256],totals[32],cutoff,needed;
    unsigned prefix=0,matched=0,rank=pool_limit;
    for (int shift=24;shift>=0;shift-=8) {
        for (int j=lane;j<256;j+=32) bins[wave][j]=0;
        __syncthreads();
        bool bad=false;
#pragma unroll 8
        for (int id=i;id<full;id+=1024) {
            const float value=scores[id];
            bad |= !isfinite(value);
            const unsigned key=fast_key(value);
            if ((key&matched)==prefix) atomicAdd(&bins[wave][(key>>shift)&255u],1u);
        }
        if (__syncthreads_or(bad)) {
            if (i<pool_limit) groups[i]=i;
            if (!i) mask[0]=_Float16(__builtin_nanf(""));
            return;
        }
        // First eight waves scan the histogram in descending byte order.
        unsigned n=0,end=0;
        if (i<256) {
            for (int w=0;w<32;++w) n+=bins[w][255-i];
            end=scan32(n,lane);
            if (lane==31) totals[wave]=end;
        }
        __syncthreads();
        if (i<256) {
            const unsigned total=lane<8?totals[lane]:0;
            end+=__shfl(scan32(total,lane)-total,wave,32);
            if (end-n<rank && rank<=end) {
                cutoff=prefix|(unsigned(255-i)<<shift);
                needed=rank-(end-n);
            }
        }
        __syncthreads();
        prefix=cutoff;
        rank=needed;
        matched|=255u<<shift;
    }

    // Record two bits per pool, then redistribute consecutive groups of 64
    // to each lane. The zero sentinel sorts below all finite float keys.
    __shared__ unsigned above[fast_columns/32],equal[fast_columns/32];
    for (int base=wave*32;base<full;base+=1024) {
        const int id=base+lane;
        const unsigned key=id<full?fast_key(scores[id]):0;
        const unsigned gt=__ballot(key>prefix),eq=__ballot(key==prefix);
        if (!lane) {
            above[base/32]=gt;
            equal[base/32]=eq;
        }
    }
    __syncthreads();
    uint64_t gt=0,eq=0;
    for (int j=0;j<2;++j) {
        const int word=2*i+j;
        if (word*32<full) {
            gt|=uint64_t(above[word])<<(32*j);
            eq|=uint64_t(equal[word])<<(32*j);
        }
    }
    // At most 511 strictly higher scores. Allow for 65536 ties without
    // overflowing the packed inclusive scan at the last lane.
    const unsigned count=__popcll(gt)+(__popcll(eq)<<10);
    const unsigned end=scan32(count,lane);
    if (lane==31) totals[wave]=end;
    __syncthreads();
    const unsigned total=totals[lane];
    const unsigned before=end-count+__shfl(scan32(total,lane)-total,wave,32);
    unsigned ties=before>>10,slot=(before&1023u)+min(ties,rank);
    uint64_t selected=gt|(ties<rank?eq:0);
    while (selected) {
        const int bit=__builtin_ctzll(selected);
        if ((gt>>bit)&1u || ties++<rank) groups[slot++]=64*i+bit;
        selected&=selected-1;
    }
    if (!i) mask[0]=0;
}

void Indexer::run(hipStream_t s,const Buffer<float> &input,const Position *pos,int count,
                  bool opening,bool select,Buffer<_Float16> &mask,int stride) {
    const float theta=powf(10000000.f,-2.f/64.f);
    auto project=[&](const auto &w,auto &dst,int rows) {
        if (opening) opening_project<<<rows/16,256,0,s>>>(w.data(),input.data(),dst.data());
        else aligned_project<<<dim3(rows,count),256,0,s>>>(w.data(),input.data(),dst.data());
        hip::check(hipGetLastError());
    };
    project(kw,raw,128);
    if (select) project(qw,query,512);
    append_index<<<count,128,0,s>>>(raw.data(),keys.data(),pos);
    hip::check(hipGetLastError());
    normalize_index<true><<<(count+3)/4,32,0,s>>>(nullptr,kn.data(),pos,count,keys.data(),pooled.data(),theta);
    hip::check(hipGetLastError());
    if (!select) return;
    normalize_index<false><<<4*count,32,0,s>>>(query.data(),qn.data(),pos,count,nullptr,nullptr,theta);
    hip::check(hipGetLastError());
    if (stride==Context::fast) {
        if (count%16==0)
            fast_scores_wide<<<dim3(count/16,fast_columns/64),dim3(32,4),0,s>>>(query.data(),pooled.data(),pos,scores.data());
        else
            fast_scores<<<dim3(count,fast_columns/64),256,0,s>>>(query.data(),pooled.data(),pos,scores.data());
        hip::check(hipGetLastError());
        fast_groups<<<count,1024,0,s>>>(scores.data(),pos,mask.data(),groups->data());
    } else if (stride==Context::maximum) {
        constexpr int columns=Context::maximum/pool_size;
        long_scores<columns><<<dim3(columns/8,count),256,0,s>>>(query.data(),pooled.data(),pos,scores.data());
        hip::check(hipGetLastError());
        long_groups<columns><<<count,512,0,s>>>(scores.data(),pos,mask.data(),groups->data());
    } else if (stride==Context::radix) {
        constexpr int columns=Context::radix/pool_size;
        long_scores<columns><<<dim3(columns/8,count),256,0,s>>>(query.data(),pooled.data(),pos,scores.data());
        hip::check(hipGetLastError());
        long_groups<columns><<<count,512,0,s>>>(scores.data(),pos,mask.data(),groups->data());
    } else if (groups) {
        extended_scores<<<dim3(256,count),256,0,s>>>(query.data(),pooled.data(),pos,scores.data());
        hip::check(hipGetLastError());
        extended_groups<<<count,512,0,s>>>(scores.data(),pos,mask.data(),groups->data());
    } else {
        index_scores<<<dim3(128,count),256,0,s>>>(query.data(),pooled.data(),pos,scores.data());
        hip::check(hipGetLastError());
        select_groups<<<count,512,0,s>>>(scores.data(),pos,mask.data(),stride);
    }
    hip::check(hipGetLastError());
}
} // namespace engine::swift
