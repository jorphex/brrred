// One block column of 16 output rows. Each wave reads four adjacent
// headers and 32 adjacent vectors of codes.
struct Tile {
    Quad header[16];
    Quad data[16][8];
};
static_assert(sizeof(Tile)==16*sizeof(Q4));
namespace muse {
static_assert(block_size==16 && hidden==6656 && ff==19968);
#ifdef __HIPCC__
#define MUSE_FN __device__ __forceinline__
#else
#define MUSE_FN inline
#endif

struct Bytes { uint32_t x,y; };
struct Split { Bytes lo,hi; };
struct Factors {
    uint32_t scales[2];
    Bytes minima;
    float d,m;
};

MUSE_FN Factors factors(const Quad &header) {
    _Float16 dm[2];
    __builtin_memcpy(dm,header.word,4);
    const uint32_t a=header.word[1], b=header.word[2], c=header.word[3];
    return {{a&0x3f3f3f3fu,(c&0x0f0f0f0fu)|((a>>2)&0x30303030u)},
            {b&0x3f3f3f3fu,((c>>4)&0x0f0f0f0fu)|((b>>2)&0x30303030u)},
            float(dm[0]),float(dm[1])};
}

// Each K half holds two groups, each with the four j values for this wave.
// A nibble times either scale digit is <=225, so whole-word multiplication
// scales all four bytes independently without a carry into the next byte.
template<bool Pair=false>
MUSE_FN Split weight(const Quad &q,const Factors &f,int k,int half) {
    const uint32_t s=f.scales[k]>>(16*half), v=Pair ? (half ? q.word[2*k+1] : q.word[2*k]) : q.word[2*k+half];
    const uint32_t a=v&0x0f0f0f0fu, b=(v>>4)&0x0f0f0f0fu;
    return {{a*(s&15),b*((s>>8)&15)},{a*((s>>4)&3),b*((s>>12)&3)}};
}
// One typed Activation record per 16-token strip. Two more hold the
// correction words and scales. The draft tap allocation covers all strips.
constexpr int strips=18;
static_assert(strips*ff/256<=block_size*features/256);
template<class T>
MUSE_FN auto &strip(T *x,int slot,int token) {
    return x[slot].lane[token/2][token%2];
}
MUSE_FN uint32_t &payload(Activation *x,int wave,int token,int group) {
    return strip(x,2*wave+group%4/2,token).word[2*(group/4)+group%2];
}
template<class T>
MUSE_FN auto &scale_bits(T *x,int token) {
    // Slot 17 starts 32 bytes into a 64-byte line.
    return strip(x,17,2+token/4).word[token%4];
}
MUSE_FN Bytes activation(const Quad &x,int k) {
    return {x.word[2*k],x.word[2*k+1]};
}
MUSE_FN int token(int lane,int i) {return 8*(lane/16)+i;}
MUSE_FN int address(int group,int groups,int lane,int i) {
    return (token(lane,i)*groups+group)*16+lane%16;
}

struct Shared {
    float sums[8][8][32];
    MUSE_FN float reduce(int lane,int i) const {
        float value=sums[0][i][lane];
#ifdef __HIPCC__
#pragma unroll
#endif
        for(int wave=1;wave<8;++wave) value+=sums[wave][i][lane];
        return value;
    }
};
static_assert(sizeof(Shared)==8192);

#ifdef __HIPCC__
using Pair=int __attribute__((ext_vector_type(2)));
using Vec=int __attribute__((ext_vector_type(8)));

template<bool Signed=true>
MUSE_FN Vec mma(Bytes a,Bytes b,Vec acc={}) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        Signed,__builtin_bit_cast(Pair,a),false,__builtin_bit_cast(Pair,b),acc,false);
}

template<bool FF, typename OutT = float>
static __global__ __launch_bounds__(256) void project(const Tile *__restrict__ weights,
                                                       const Activation *__restrict__ input,
                                                       OutT *__restrict__ output,int blocks,int width=block_size) {
    const int lane=threadIdx.x,wave=threadIdx.y,r=lane%16,half=lane/16;
    const int tr=r<width ? r : width-1;
    float sums[8]{},offset[8]{};
#pragma unroll 1
    for(int block=0;block<blocks;++block) {
        const Tile &w=weights[blockIdx.x*blocks+block];
        const Activation *x=input+(FF ? strips*block : tr*blocks+block);
        const Quad a_pair=FF ? strip(x,2*wave+half,r) : Quad{};
        const float scale=FF ? __builtin_bit_cast(float,scale_bits(x,r)) : x->d;
        const Factors f=factors(w.header[r]);
        const Quad q=w.data[r][wave];
        Vec lo{},hi{};
#pragma unroll
        for(int k=0;k<2;++k) {
            const Split b=weight(q,f,k,half);
            const Bytes a=FF ? activation(a_pair,k) : activation(x->lane[wave][k],half);
            lo=mma(a,b.lo,lo);
            hi=mma(a,b.hi,hi);
        }
        float d[8];
#pragma unroll
        for(int i=0;i<8;++i) {
            d[i]=__shfl(scale,token(lane,i),32);
            sums[i]+=f.d*d[i]*float(lo[i]+16*hi[i]);
        }
        if(wave==0) {
            // Only eight group sums. Zero the other eight coefficients.
            const Bytes m=half ? Bytes{} : f.minima;
            const Quad corr=FF ? strip(x,16,r) : Quad{{x->lo[0],x->lo[1],x->hi[0],x->hi[1]}};
            const Vec low=mma<false>({corr.word[0],corr.word[1]},m);
            const Vec high=mma({corr.word[2],corr.word[3]},m);
#pragma unroll
            for(int i=0;i<8;++i) offset[i]-=f.m*d[i]*float(low[i]+256*high[i]);
        }
    }
    __shared__ Shared shared;
#pragma unroll
    for(int i=0;i<8;++i)
        shared.sums[wave][i][lane]=wave==0 ? offset[i]+sums[i] : sums[i];
    __syncthreads();
    if(token(lane,wave)<width)
        output[address(blockIdx.x,gridDim.x,lane,wave)]=OutT(shared.reduce(lane,wave));
}

#ifdef ENGINE_GLIMMER_LONG
void pack_half(hipStream_t,const float *,_Float16 *,int,int,int *);
void activate_pack_half(hipStream_t,const float *,const float *,_Float16 *,int,int,int *);
void apply_gate_pack_half(hipStream_t,const float *,const float *,const double *,_Float16 *,int,int,int *);
void project_half(hipStream_t,int,const Tile *,const _Float16 *,float *,int,int);
void project_half_pair(hipStream_t,const Tile *,float *,int,const Tile *,float *,int,const _Float16 *,int,int);
void project_half_qkvg(hipStream_t,const Tile *,float *,int,const Tile *,float *,int,const Tile *,float *,int,const Tile *,float *,int,const _Float16 *,int,int);
#endif
void project_pair(hipStream_t stream,int groups,const Tile *w,const Activation *x,float *y,int blocks);
#endif
#undef MUSE_FN
} // namespace muse
