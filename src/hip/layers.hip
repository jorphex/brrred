#include <numeric>
#include "layers.hpp"
#include "draft.hpp"
#include "q8.cuh"
#include <type_traits>

namespace engine::swift {
template<int N>
static __global__ void split(const Weight *w, const Activation *x, float *out) {
    const int row = blockIdx.x, lane = threadIdx.x, wave = threadIdx.y, base = wave * 8;
    float part[N]{};
    verify_q8_lane<N, true, true>(w + row * 256 + base, x + base, 256 - base, 256, lane, part);
    __shared__ float partial[N][8][32];
    for (int j = 0; j < N; ++j) partial[j][wave][lane] = part[j];
    __syncthreads();
    for (int t = wave; t < N; t += 8) {
        float v = 0;
        for (int i = 0; i < 8; ++i) v += partial[t][i][lane];
        v = sum32(v);
        if (!lane) out[t * 260 + row] = v;
    }
}

template<int Width, int Height>
static __global__ void dense_wmma_i8(const Weight *__restrict__ w, const Activation *__restrict__ x, float *__restrict__ out) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    constexpr int blocks = Width / 32;
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 16;
    if constexpr (Height % 64 != 0) {
        if (row0 >= Height) return;
    }
    const int t0 = blockIdx.y * 64;
    const int lane = threadIdx.x;
    const int r = lane & 15;
    const int half = (lane >> 4) * 8;
    const int w_idx = (Height % 16 != 0 && row0 + r >= Height) ? (Height - 1) : (row0 + r);
    const Weight *w_row = w + size_t(w_idx) * blocks;

    float acc[4][8]{};
    for (int b = 0; b < blocks; ++b) {
        const Weight &wb = w_row[b];
        Int8x8 a0, a1;
        __builtin_memcpy(&a0, wb.qs + half, 8);
        __builtin_memcpy(&a1, wb.qs + 16 + half, 8);
        const float wd = float(wb.d);
        float wds[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wds[i] = __shfl(wd, half + i, 32);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const Activation &xb = x[size_t(t0 + k * 16 + r) * blocks + b];
            Int8x8 b0, b1;
            __builtin_memcpy(&b0, xb.qs + half, 8);
            __builtin_memcpy(&b1, xb.qs + 16 + half, 8);
            Int32x8 dot{};
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, dot, false);
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, dot, false);
            const float xd = float(xb.data.d);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[k][i] = fmaf(wds[i] * xd, float(dot[i]), acc[k][i]);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if constexpr (Height % 16 != 0) {
                if (row0 + half + i >= Height) continue;
            }
            out[size_t(t0 + k * 16 + r) * Height + (row0 + half + i)] = acc[k][i];
        }
    }
}

template<int N>
static void split_active(const Stream &s, const Buffer<Weight> &w, const Buffer<float> &x,
                         Buffer<Activation> &scratch, Buffer<float> &out) {
    encode<<<N*8192/256, 256, 0, s.get()>>>(x.data(), scratch.data());
    hip::check(hipGetLastError());
    if constexpr (N == fast_rows) {
        static_assert(fast_rows % 64 == 0);
        dense_wmma_i8<8192, 260><<<dim3((260 + 63) / 64, N / 64), dim3(32, 4), 0, s.get()>>>(w.data(), scratch.data(), out.data());
    } else {
        split<N><<<260, dim3(32,8), 0, s.get()>>>(w.data(), scratch.data(), out.data());
    }
    hip::check(hipGetLastError());
}

void split_dense(const hip::Stream &s, const hip::Buffer<Weight> &w, const hip::Buffer<float> &x,
                 hip::Buffer<Activation> &scratch, hip::Buffer<float> &out) {
    if (w.size()!=260*256 || x.size()!=tokens*8192 || scratch.size()!=tokens*256 || out.size()!=tokens*260)
        throw std::invalid_argument("Swift split projection shape");
    split_active<tokens>(s, w, x, scratch, out);
}

template<bool Pack = false, int Gamma = 8192>
static __global__ void normalize(const float *x, const float *gamma, float *out, Activation *blocks = nullptr) {
    const int tid = threadIdx.x, i = blockIdx.x * hidden + tid * 4;
    const float a = x[i], b = x[i+1], c = x[i+2], d = x[i+3];
    float v = fmaf(d, d, fmaf(c, c, fmaf(a, a, b*b)));
    __shared__ float partial[16];
    v = sum32(v);
    if (!(tid % 32)) partial[tid/32] = v;
    __syncthreads();
    if (tid < 32) {
        float total = sum32(tid < 16 ? partial[tid] : 0.f);
        if (!tid) partial[0] = rsqrtf(fmaf(total, 1.f/hidden, 1.e-6f));
    }
    __syncthreads();
    const float scale = partial[0];
    if constexpr (Pack) {
        // Normalization assigns four adjacent values per thread. Packing needs one per lane.
        __shared__ float values[hidden];
        for (int k = 0; k < 4; ++k)
            values[tid*4+k] = (x[i+k] * scale) * gamma[i%Gamma+k];
        __syncthreads();
        for (int j = tid; j < hidden; j += 512) {
            const int index = blockIdx.x * hidden + j;
            out[index] = values[j];
            pack(values[j], blocks, index);
        }
    } else {
        for (int k = 0; k < 4; ++k)
            out[i+k] = (x[i+k] * scale) * gamma[i%Gamma+k];
    }
}

static __global__ void encode_low(const float *down, Activation *q) {
    int t=blockIdx.x, j=threadIdx.x;
    float z=0.25f*down[t*260+j];
    pack(z/(1.f+expf(-z)),q,t*256+j);
}

template<int N>
static __global__ void project_gate(const Weight *w, const Activation *x, float *gate) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float sums[N]{};
    verify_q8_lane<N, false>(w + row*8, x, 8, 8, lane, sums);
    for (int t = 0; t < N; ++t) {
        const float v = sum32(sums[t]);
        if (!lane) gate[t*8192+row] = v;
    }
}

static __global__ void gather(const float *norm, const float *gate, float *mixed, Activation *packed) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    float v = 0;
    for (int j = 0; j < 4; ++j) {
        const int k = (4*(i/hidden) + j)*hidden + i%hidden;
        v = fmaf(norm[k], 1.f/(1.f+expf(-gate[k])), v);
    }
    const float value = v * 0.25f;
    mixed[i] = value;
    pack(value, packed, i);
}

static __global__ void scatter(const float *down, const float *branch, const float *x, float *out) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = i/8192;
    const float z = down[t*260 + 256 + i/hidden%4] * 0.25f;
    const float scale = 2.f * (1.f/(1.f+expf(-z)));
    out[i] = fmaf(branch[t*hidden + i%hidden], scale, x[i]);
}

template<int Width, int Height, int N, bool Prefill = false>
static __global__ void dense(const Weight *w, const Activation *x, float *out) {
    constexpr int blocks = Width/32;
    constexpr int waves = Height % 8 == 0 ? 8 : 4;
    static_assert(Height % waves == 0);
    const int row = blockIdx.x*waves + threadIdx.x/32, lane = threadIdx.x%32;
    float sums[N]{};
    if constexpr (Prefill) prefill_q8_lane<N>(w+row*blocks,x,blocks,blocks,lane,sums);
    else verify_q8_lane<N,(blocks>64)>(w+row*blocks,x,blocks,blocks,lane,sums);
    for (int j=0;j<N;++j) {
        const float value = sum32(sums[j]);
        if (!lane) out[j*Height+row] = value;
    }
}

template<int Width, int Height, int N, bool Prefill = false>
static void run_dense(hipStream_t s, const Weight *w, const Activation *x, float *out) {
    constexpr int waves = Height % 8 == 0 ? 8 : 4;
    if constexpr (N == fast_rows) {
        static_assert(!Prefill && fast_rows % 64 == 0);
        dense_wmma_i8<Width, Height><<<dim3((Height + 63) / 64, N / 64), dim3(32, 4), 0, s>>>(w, x, out);
    } else {
        dense<Width, Height, N, Prefill><<<Height/waves, waves*32, 0, s>>>(w, x, out);
    }
    hip::check(hipGetLastError());
}

void Conditioner::run(const Stream &s,const DraftView &draft,const Buffer<float> &features,int width) {
    if ((width<1 || width>tokens) || features.size()<size_t(width)*5*hidden)
        throw std::invalid_argument("DFlash conditioning width");
    const auto stream=s.get();
    // Partial accepted batches use the same per-row multi-token arithmetic.
    if (width>1 && width<tokens)
        hip::check(hipMemsetAsync(packed.data()+width*5*hidden/32,0,
                   (tokens-width)*5*hidden/32*sizeof(Activation),stream));
    encode<<<width*5*hidden/256,256,0,stream>>>(features.data(),packed.data());
    hip::check(hipGetLastError());
    if (width==1)
        dense<5*hidden,hidden,1><<<hidden/8,256,0,stream>>>(draft.fc,packed.data(),projected.data());
    else
        dense<5*hidden,hidden,tokens,true><<<hidden/8,256,0,stream>>>(draft.fc,packed.data(),projected.data());
    hip::check(hipGetLastError());
    normalize<false,hidden><<<width,512,0,stream>>>(projected.data(),draft.encoder_norm,output.data());
    hip::check(hipGetLastError());
}

template<int N, bool Prefill>
void Mixer::begin(const Stream &s, const Buffer<float> &input, Buffer<float> &mixed,
                  Buffer<Activation> &packed) {
    if (input.size() != norm.size() || mixed.size() != norm.size()/4 || packed.size() < size_t(N)*hidden/32)
        throw std::invalid_argument("Swift mixer input shape");
    normalize<N==1><<<N*4,512,0,s.get()>>>(input.data(), gamma.data(), norm.data(), q.data());
    hip::check(hipGetLastError());
    if constexpr (Prefill) {
        encode<<<N*8192/256,256,0,s.get()>>>(norm.data(),q.data());
        hip::check(hipGetLastError());
        dense<8192,260,N,true><<<65,128,0,s.get()>>>(weights.data(),q.data(),down.data());
        hip::check(hipGetLastError());
    } else if constexpr (N == 1) {
        split<1><<<260, dim3(32,8), 0, s.get()>>>(weights.data(), q.data(), down.data());
        hip::check(hipGetLastError());
    } else {
        split_active<N>(s, weights, norm, q, down);
    }
    encode_low<<<N,256,0,s.get()>>>(down.data(), qlow.data());
    hip::check(hipGetLastError());
    if constexpr (N == fast_rows) {
        dense_wmma_i8<256, 8192><<<dim3(8192/64, N/64), dim3(32, 4), 0, s.get()>>>(up.data(), qlow.data(), gate.data());
    } else {
        project_gate<N><<<1024,256,0,s.get()>>>(up.data(), qlow.data(), gate.data());
    }
    hip::check(hipGetLastError());
    gather<<<N*hidden/256,256,0,s.get()>>>(norm.data(), gate.data(), mixed.data(), packed.data());
    hip::check(hipGetLastError());
}

template<int N>
void Mixer::end(const Stream &s, const Buffer<float> &input, const Buffer<float> &branch) {
    if (input.size() != out.size() || branch.size() != out.size()/4)
        throw std::invalid_argument("Swift mixer output shape");
    scatter<<<N*8192/256,256,0,s.get()>>>(down.data(), branch.data(), input.data(), out.data());
    hip::check(hipGetLastError());
}

static __device__ float inv_rms(const float *x, float eps) {
    const int j = threadIdx.x%32 * 4;
    float a=x[j], b=x[j+1], c=x[j+2], d=x[j+3];
    float v = fmaf(d,d,fmaf(c,c,fmaf(a,a,b*b)));
    return rsqrtf(fmaf(sum32(v),1.f/128.f,eps));
}

template<bool Norm>
static __global__ void pack_gate(const float *x,const float *gamma,const float *z,float *out,Activation *q) {
    int i=blockIdx.x*256+threadIdx.x;
    float val;
    if constexpr(Norm) {
        float scale=inv_rms(x+(i/128)*128,1.e-6f);
        float g=z[i/4096*12288+8192+i%4096];
        val=((x[i]*scale)*gamma[i%128])*(1.f/(1.f+expf(-g)));
    } else {
        val=x[i]*(1.f/(1.f+expf(-z[blockIdx.x*512+256+threadIdx.x])));
    }
    out[i]=val;
    pack(val,q,i);
}

static __global__ void conv_prepare(const float *x,const float *w,const float *window,
        float *history,float *conv,const float *ba,const float *dt,const float *a,
        float *q,float *k,float *v,float *gate,float *beta, const Position *pos) {
    int j=blockIdx.x*256+threadIdx.x, t=blockIdx.y;
    float inputs[4];
#pragma unroll
    for(int n=0;n<4;++n) {
        int row=t+n;
        inputs[n]=row<3?window[row*8192+j]:x[(row-3)*12288+j];
    }
    if (!pos->keep) {
        for (int n = 0; n < 3; ++n) history[n*8192+j] = inputs[n+1];
    } else {
        if (t == 0) {
            for (int n = 0; n < 3; ++n) history[n*8192+j] = inputs[n];
        }
        history[(t+3)*8192+j]=inputs[3];
    }
    float y=fmaf(inputs[3],w[4*j+3],fmaf(inputs[2],w[4*j+2],fmaf(inputs[1],w[4*j+1],inputs[0]*w[4*j])));
    float z=(y+0.f)/(1.f+expf(-y));
    conv[t*8192+j]=z;
    if(j>=4096) {
        v[t*4096+j-4096]=z;
        return;
    }
    __shared__ float tile[256];
    tile[threadIdx.x]=z;
    __syncthreads();
    float scale=inv_rms(tile+(threadIdx.x/128)*128,1.e-6f/128.f);
    (j<2048?q:k)[t*2048+j%2048]=(z*scale)*0x1.6a09e6p-4f;
    if(j<32) {
        float b=ba[t*64+32+j]+dt[j];
        gate[t*32+j]=(b>20.f?b:log1pf(expf(b)))*a[j];
        beta[t*32+j]=1.f/(1.f+expf(-ba[t*64+j]));
    }
}

// Verification commits the accepted prefix. A single decode row
// also commits its own update before returning.
template<bool Prefix, int N>
static __device__ __forceinline__ void advance(float (&state)[16], int h,int col,int lane,
        const float *q,const float *k,const float *v,const float *gate,const float *beta,float *core, int accepted) {
#pragma clang loop unroll(disable)
    for(int t=0;t<(Prefix?accepted:N);++t) {
        int key=(t*16+h%16)*128+lane,head=t*32+h,index=head*128+col;
        float decay=expf(gate[head]),score=0;
#pragma unroll
        for(int r=0;r<16;++r) score=fmaf(state[r],k[key+8*r],score);
        float delta=fmaf(-decay,sum8(score),v[index])*beta[head],y=0;
#pragma unroll
        for(int r=0;r<16;++r) {
            state[r]=fmaf(decay,state[r],k[key+8*r]*delta);
            if constexpr(!Prefix) y=fmaf(state[r],q[key+8*r],y);
        }
        if constexpr(!Prefix) {
            float sum=sum8(y);
            if(!lane) core[index]=sum*0x1.6a09e6p-4f;
        }
    }
}

template<int N>
static __global__ void two_phase(const float *before,const float *pk,const float *pv,
        const float *pg,const float *pb,const float *q,const float *k,
        const float *v,const float *gate,const float *beta,float *after,float *core,const Position *pos) {
    int h=blockIdx.y,col=blockIdx.x*16+threadIdx.x/8,lane=threadIdx.x%8;
    int base=(h*128+col)*128+lane;
    float state[16];
#pragma unroll
    for(int r=0;r<16;++r) state[r]=before[base+8*r];
    advance<true,N>(state,h,col,lane,nullptr,pk,pv,pg,pb,nullptr,pos->accepted);
    if (pos->keep) {
#pragma unroll
        for(int r=0;r<16;++r) after[base+8*r]=state[r];
    }
    advance<false,N>(state,h,col,lane,q,k,v,gate,beta,core,0);
    if (!pos->keep) {
#pragma unroll
        for(int r=0;r<16;++r) after[base+8*r]=state[r];
    }
}
template<int N, bool Prefill>
void Delta::run(hipStream_t s, const Position *pos) {
    run_dense<2048,12288,N,Prefill>(s,qkvz_w.data(),q.data(),qkvz.data());
    run_dense<2048,64,N,Prefill>(s,ba_w.data(),q.data(),ba.data());
    conv_prepare<<<dim3(32,N),256,0,s>>>(qkvz.data(),kernel.data(),window.data(),history.data(),
        conv.data(),ba.data(),dt.data(),a.data(),query.data(),k.data(),v.data(),gate.data(),beta.data(),pos);
    hip::check(hipGetLastError());
    // Each thread reads and replaces only its own 16 state elements.
    two_phase<N><<<dim3(8,32),128,0,s>>>(state.data(),prev_k.data(),prev_v.data(),prev_gate.data(),prev_beta.data(),
        query.data(),k.data(),v.data(),gate.data(),beta.data(),state.data(),core.data(),pos);
    hip::check(hipGetLastError());
    pack_gate<true><<<N*16,256,0,s>>>(core.data(),gamma.data(),qkvz.data(),projection.data(),q.data());
    hip::check(hipGetLastError());
    run_dense<4096,2048,N,Prefill>(s,out_w.data(),q.data(),output.data());
}

template<bool Prefill, bool Fast, class T>
static __device__ __forceinline__ void rotate_row(const float *x, const float *gamma, T *output, float theta,
                              const float *value_input, _Float16 *values, _Float16 *mask, const Position *position, int stride) {
    constexpr bool Key = std::is_same_v<T, _Float16>;
    constexpr int heads=Key?2:16;
    int tid=threadIdx.x, h=blockIdx.x%heads, t=blockIdx.x/heads, pos=position->start+t;
    x+=blockIdx.x*(Key?256:512);
    // Stock Q/K normalization uses 64 threads for multi-token inputs.
    constexpr int threads = Prefill ? 64 : 256;
    __shared__ float waves[threads/32];
    if (!Prefill || tid < threads) {
        float v = 0;
#pragma unroll
        for (int i = 0; i < 256; i += threads) v = fmaf(x[tid+i], x[tid+i], v);
        v = sum32(v);
        if (tid%32 == 0) waves[tid/32] = v;
    }
    __syncthreads();
    if(tid<32) {
        float sum=sum32(tid<threads/32 ? waves[tid] : 0.f);
        if(!tid) waves[0]=rsqrtf(fmaf(sum,1.f/256.f,1.e-6f));
    }
    __syncthreads();
    if constexpr (Key) {
        values[(h*stride+pos)*256+tid]=_Float16(value_input[blockIdx.x*256+tid]);
        static_assert(Context::dense == pool_limit*pool_size);
        if constexpr (!Fast) {
            if(!h) for (int row=tid;row<stride;row+=256)
                mask[t*stride+row]=row<=pos?0:-INFINITY;
        }
    }
    if(tid>=128) return;
    const int i=tid<32?tid:2*tid, j=tid<32?tid+32:2*tid+1;
    float a=(x[i]*waves[0])*gamma[i], b=(x[j]*waves[0])*gamma[j];
    if constexpr (Key) output+=(h*stride+pos)*256;
    else output+=blockIdx.x*256;
    if(tid<32) {
        float angle=pos*powf(theta,float(tid));
        float c=cosf(angle), s=sinf(angle);
        if constexpr (Key) {
            // Stock rounds the first rotated key directly to half. An FP32
            // intermediate can round to the midpoint between adjacent halves.
            unsigned bits;
            asm("v_fma_mixlo_f16 %0, %1, %2, %3" : "=v"(bits) : "v"(a),"v"(c),"v"(-(b*s)));
            output[i]=__builtin_bit_cast(_Float16,static_cast<unsigned short>(bits));
        } else {
            output[i]=fmaf(a,c,-(b*s));
        }
        output[j]=T(fmaf(a,s,b*c));
    } else {
        output[i]=T(a); output[j]=T(b);
    }
}

template<bool Prefill, class T>
static __global__ void rotate(const float *x, const float *gamma, T *output, float theta,
                              const float *value_input, _Float16 *values, _Float16 *mask, const Position *position, int stride) {
    rotate_row<Prefill,false>(x,gamma,output,theta,value_input,values,mask,position,stride);
}

template<bool Prefill>
static __global__ void swift_flash_rotate(const float *x,const float *gamma,_Float16 *output,float theta,
                                         const float *value_input,_Float16 *values,const Position *position) {
    rotate_row<Prefill,true>(x,gamma,output,theta,value_input,values,nullptr,position,Context::fast);
}

#include "swift-flash.cuh"
#include "draft-flash.cuh"

// One block per query head. Reduce each 32-row tile in a wave, then
// combine visible tiles in order. The last tile is padded by the causal mask.
template<int Capacity>
static __global__ void attend_rows(const float *query, const _Float16 *keys, const _Float16 *values,
                                   const _Float16 *mask, float *out, const Position *position, int stride) {
    const int tid=threadIdx.x,t=blockIdx.x/16,kv=blockIdx.x%16/8;
    query+=blockIdx.x*256;
    keys+=kv*stride*256; values+=kv*stride*256;
    const int count=(position->start+t+32)/32;
    // The pinned width-one tile kernel dispatches at most 96 parallel blocks.
    // Each extra tile continues its block's running softmax before final reduction.
    constexpr int parallel=96;
    static_assert(Capacity<=2*parallel*32);
    const int blocks=Capacity>parallel*32 && count>parallel ? parallel : count;
    __shared__ _Float16 scale[parallel];
    __shared__ _Float16 q[256],weights[Capacity];
    __shared__ float peaks[Capacity/32],sums[Capacity/32];
    q[tid]=_Float16(query[tid]*0.0625f);
    __syncthreads();
    auto dot=[&](int row) {
        float acc=0;
        if (mask[t*stride+row] == 0) {
#pragma unroll 4
            for(int j=0;j<256;j+=2) {
                unsigned a,b;
                __builtin_memcpy(&a,keys+row*256+j,4);
                __builtin_memcpy(&b,q+j,4);
                asm volatile("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(a),"v"(b));
            }
        }
        return acc+float(mask[t*stride+row]);
    };
    for(int row=tid;row<blocks*32;row+=256) {
        const int tile=row/32;
        const float acc=dot(row);
        float peak=fmaxf(-0x1.fffffep+126f,acc+3.f*0.6931f);
#pragma unroll
        for(int i=1;i<32;i*=2) peak=fmaxf(peak,__shfl_xor(peak,i,32));
        float score=expf(acc-peak);
        weights[row]=_Float16(score);
        if constexpr (Capacity>parallel*32) {
            if (tile+parallel<count) {
                const int next=row+parallel*32;
                const float other=dot(next);
                float updated=fmaxf(peak,other+3.f*0.6931f);
#pragma unroll
                for(int i=1;i<32;i*=2) updated=fmaxf(updated,__shfl_xor(updated,i,32));
                const float factor=expf(peak-updated);
                if(tid%32==0) scale[tile]=_Float16(factor);
                const float add=expf(other-updated);
                weights[next]=_Float16(add);
                score=fmaf(score,factor,add);
                peak=updated;
            }
        }
        const float sum=sum32(score);
        if(tid%32==0) {peaks[tile]=peak;sums[tile]=sum;}
    }
    __syncthreads();
    float peak=peaks[0];
    for(int tile=1;tile<blocks;++tile) peak=fmaxf(peak,peaks[tile]);
    float num=0,den=0;
    for(int tile=0;tile<blocks;++tile) {
        _Float16 part=0;
#pragma unroll
        for(int j=0;j<32;++j) {
            const int row=tile*32+j;
            part=__builtin_fmaf16(values[row*256+tid],weights[row],part);
        }
        if constexpr (Capacity>parallel*32) {
            if (tile+parallel<count) {
                const int first=(tile+parallel)*32;
                const _Float16 v=values[first*256+tid], w=weights[first];
                // In f78cebff8's gfx1201 tile, each lane's first half2 rounds
                // V*weight before the FMA. The other three round the rescale.
                if (tid<128 && tid%4<2) part=__builtin_fmaf16(part,scale[tile],_Float16(v*w));
                else part=__builtin_fmaf16(v,w,_Float16(part*scale[tile]));
#pragma unroll
                for(int j=1;j<32;++j) {
                    const int row=first+j;
                    part=__builtin_fmaf16(values[row*256+tid],weights[row],part);
                }
            }
        }
        const float factor=expf(peaks[tile]-peak);
        num=fmaf(float(part),factor,num);
        den=fmaf(sums[tile],factor,den);
    }
    out[blockIdx.x*256+tid]=num/den;
}

// Two adjacent heads share a KV head. Reuse each key and value load
// across the pair only on wide indexed batches. Decode needs the extra blocks.
template<int H,int stride>
static __global__ void attend_indexed(const float *query, const _Float16 *keys, const _Float16 *values,
                                    const _Float16 *mask, float *out, const Position *pos, const int *groups) {
    constexpr int parallel=96;
    static_assert(Context::direct==4096 && Context::dense+pool_size-1<=parallel*32);
    const int tid=threadIdx.x,head=H*blockIdx.x,t=head/16,kv=head%16/8;
    keys+=kv*stride*256;
    values+=kv*stride*256;
    mask+=t*stride;
    // One captured batch can straddle 4096. Only the device query knows
    // whether it should walk physical rows or the compact mask.
    const int visible=pos->start+t+1;
    const bool sparse=stride>Context::direct && visible>Context::direct;
    const int length=sparse?Context::dense+visible%pool_size:visible;
    const int count=(length+31)/32,blocks=count<parallel?count:parallel;
    auto physical=[&](int row) {
        if (!sparse) return row;
        if (row>=length) return -1;
        if (row>=Context::dense) return visible-length+row;
        return groups[t*pool_limit+row/pool_size]*pool_size+row%pool_size;
    };
    struct Scratch {
        _Float16 q[256],weights[Context::direct],scale[parallel];
        float peaks[parallel],sums[parallel];
    };
    __shared__ Scratch s[H];
#pragma unroll
    for(int h=0;h<H;++h) s[h].q[tid]=_Float16(query[(head+h)*256+tid]*0.0625f);
    __syncthreads();
    struct Dot {float x[H];};
    auto dot=[&](int logical) {
        Dot d{};
        const int row=physical(logical);
        if constexpr (stride>Context::direct) {
            if (row<0) {
                for(int h=0;h<H;++h)d.x[h]=-INFINITY;
                return d;
            }
        }
        if (mask[row]==0) {
#pragma unroll 4
            for(int j=0;j<256;j+=2) {
                unsigned a;
                __builtin_memcpy(&a,keys+row*256+j,4);
#pragma unroll
                for(int h=0;h<H;++h) {
                    unsigned b;
                    __builtin_memcpy(&b,s[h].q+j,4);
                    asm volatile("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(d.x[h]) : "v"(a),"v"(b));
                }
            }
        }
#pragma unroll
        for(int h=0;h<H;++h)d.x[h]+=float(mask[row]);
        return d;
    };
    for(int row=tid;row<blocks*32;row+=256) {
        const int tile=row/32,next=row+parallel*32;
        const bool more=tile+parallel<count;
        const Dot a=dot(row),b=more?dot(next):Dot{};
#pragma unroll
        for(int h=0;h<H;++h) {
            auto &m=s[h];
            float peak=fmaxf(-0x1.fffffep+126f,a.x[h]+3.f*0.6931f);
#pragma unroll
            for(int i=1;i<32;i*=2) peak=fmaxf(peak,__shfl_xor(peak,i,32));
            float score=expf(a.x[h]-peak);
            m.weights[row]=_Float16(score);
            if (more) {
                float update=fmaxf(peak,b.x[h]+3.f*0.6931f);
#pragma unroll
                for(int i=1;i<32;i*=2) update=fmaxf(update,__shfl_xor(update,i,32));
                const float factor=expf(peak-update),add=expf(b.x[h]-update);
                if (!(tid%32)) m.scale[tile]=_Float16(factor);
                m.weights[next]=_Float16(add);
                score=fmaf(score,factor,add);
                peak=update;
            }
            const float sum=sum32(score);
            if (!(tid%32)) {m.peaks[tile]=peak;m.sums[tile]=sum;}
        }
    }
    __syncthreads();
    float peak[H],num[H]{},den[H]{};
#pragma unroll
    for(int h=0;h<H;++h) {
        peak[h]=s[h].peaks[0];
        for(int tile=1;tile<blocks;++tile)peak[h]=fmaxf(peak[h],s[h].peaks[tile]);
    }
    for(int tile=0;tile<blocks;++tile) {
        _Float16 part[H]{};
        auto group=[&](int first,bool continuation) {
#pragma unroll
            for (int j=0;j<4;++j) {
                const int row=first+j;
                const int source=physical(row);
                const auto v=source<0?_Float16(0):values[source*256+tid];
#pragma unroll
                for(int h=0;h<H;++h) {
                    const auto w=s[h].weights[row];
                    if (!j && continuation) {
                        const auto scale=s[h].scale[tile];
                        // Match the two continuation rounding orders in attend_rows.
                        if(tid<128 && tid%4<2)part[h]=__builtin_fmaf16(part[h],scale,_Float16(v*w));
                        else part[h]=__builtin_fmaf16(v,w,_Float16(part[h]*scale));
                    } else part[h]=__builtin_fmaf16(v,w,part[h]);
                }
            }
        };
#pragma unroll
        for(int j=0;j<32;j+=4)group(tile*32+j,false);
        if(tile+parallel<count) {
#pragma unroll
            for(int j=0;j<32;j+=4)group((tile+parallel)*32+j,j==0);
        }
#pragma unroll
        for(int h=0;h<H;++h) {
            const float factor=expf(s[h].peaks[tile]-peak[h]);
            num[h]=fmaf(float(part[h]),factor,num[h]);
            den[h]=fmaf(s[h].sums[tile],factor,den[h]);
        }
    }
#pragma unroll
    for(int h=0;h<H;++h)out[(head+h)*256+tid]=num[h]/den[h];
}

// At position zero all visible keys fit in the first 16-row WMMA tile.
// One wave handles two queries for each of the eight heads sharing this KV head.
static __global__ void attend_prompt(const float *query, const _Float16 *keys,
                                     const _Float16 *values, float *out, int stride) {
    static_assert(tokens == 7);
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int row = threadIdx.x % 16, half_base = threadIdx.x / 16 * 8;
    const int kv = blockIdx.y, t = 2 * blockIdx.x + row / 8;
    const int head = kv * 8 + row % 8;
    keys += kv * stride * 256;
    values += kv * stride * 256;

    Float8 scores{};
#pragma unroll
    for (int k = 0; k < 256; k += 16) {
        Half8 a{}, b{};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = k + half_base + i;
            if (row < tokens) a[i] = keys[row*256 + col];
            if (t < tokens) b[i] = _Float16(query[(t*16 + head)*256 + col]) * _Float16(0.0625f);
        }
        scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, scores);
    }

    // Only the lower half-wave owns visible scores. Keep the stock serial
    // denominator in FP32 and round probabilities to FP16 for the value dot.
    float peak = -INFINITY;
#pragma unroll
    for (int i = 0; i < tokens; ++i)
        if (i <= t) peak = fmaxf(peak, scores[i] + 3.f*0.6931f);
    Half8 weights{};
    float sum = 0;
#pragma unroll
    for (int i = 0; i < tokens; ++i) {
        if (!half_base && i <= t) {
            const float weight = expf(scores[i] - peak);
            sum += weight;
            weights[i] = _Float16(weight);
        }
    }
    sum += __shfl_xor(sum, 16, 32);

#pragma unroll
    for (int k = 0; k < 256; k += 16) {
        Half8 v{};
#pragma unroll
        for (int i = 0; i < tokens; ++i)
            if (!half_base) v[i] = values[i*256 + k + row];
        const Half8 context = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(v, weights, Half8{});
        if (t < tokens) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                out[(t*16 + head)*256 + k + half_base + i] = float(context[i]) / sum;
        }
    }
}

template<int N, bool Prefill>
void Attention::run(hipStream_t s, const Position *pos,bool select) {
    run_dense<2048,8192,N,Prefill>(s,qw.data(),q.data(),qfull.data());
    run_dense<2048,512,N,Prefill>(s,kw.data(),q.data(),k.data());
    run_dense<2048,512,N,Prefill>(s,vw.data(),q.data(),v.data());
    const float theta=powf(10000000.f,-2.f/64.f);
    rotate<Prefill><<<N*16,256,0,s>>>(qfull.data(),qn.data(),query.data(),theta,nullptr,nullptr,nullptr,pos,stride);
    hip::check(hipGetLastError());
    if (stride==Context::fast)
        swift_flash_rotate<Prefill><<<N*2,256,0,s>>>(k.data(),kn.data(),keys.data(),theta,v.data(),values.data(),pos);
    else
        rotate<Prefill><<<N*2,256,0,s>>>(k.data(),kn.data(),keys.data(),theta,v.data(),values.data(),mask.data(),pos,stride);
    hip::check(hipGetLastError());
    if (index) index->run(s,input,pos,N,Prefill,select,mask,stride);
    if constexpr (Prefill) {
        static_assert(N == tokens);
        attend_prompt<<<dim3((N+1)/2,2),32,0,s>>>(query.data(),keys.data(),values.data(),context.data(),stride);
    } else if (stride==Context::fast) {
        auto *scratch=index->scores.data();
        swift_flash_tiles<<<dim3(swift_splits,2,N),32,0,s>>>(query.data(),keys.data(),values.data(),
                                                               index->groups->data(),pos,scratch);
        hip::check(hipGetLastError());
        swift_flash_merge<<<N*16,256,0,s>>>(scratch,mask.data(),pos,context.data());
    } else {
        if (stride>Context::direct) {
            constexpr int heads=wide_prompt(N)?2:1;
            if (stride==Context::maximum)
                attend_indexed<heads,Context::maximum><<<N*16/heads,256,0,s>>>(query.data(),keys.data(),values.data(),mask.data(),
                                                           context.data(),pos,index->groups->data());
            else if (stride==Context::radix)
                attend_indexed<heads,Context::radix><<<N*16/heads,256,0,s>>>(query.data(),keys.data(),values.data(),mask.data(),
                                                           context.data(),pos,index->groups->data());
            else
                attend_indexed<heads,Context::extended><<<N*16/heads,256,0,s>>>(query.data(),keys.data(),values.data(),mask.data(),
                                                           context.data(),pos,index->groups->data());
        } else if (index && wide_prompt(N))
            attend_indexed<2,Context::direct><<<N*8,256,0,s>>>(query.data(),keys.data(),values.data(),mask.data(),context.data(),pos,nullptr);
        else if (index)
            attend_rows<Context::direct><<<N*16,256,0,s>>>(query.data(),keys.data(),values.data(),mask.data(),context.data(),pos,stride);
        else
            attend_rows<Context::dense><<<N*16,256,0,s>>>(query.data(),keys.data(),values.data(),mask.data(),context.data(),pos,stride);
    }
    hip::check(hipGetLastError());
    pack_gate<false><<<N*16,256,0,s>>>(context.data(),nullptr,qfull.data(),gated.data(),q.data());
    hip::check(hipGetLastError());
    run_dense<4096,2048,N,Prefill>(s,ow.data(),q.data(),output.data());
}


template<class Branch>
template<int N, Pass Mode>
hipGraphExec_t Layer<Branch>::capture(bool select) {
    static_assert(N >= 1 && (N <= tokens || wide_prompt(N)));
    constexpr bool prefill = Mode != Pass::aligned;
    // Stock selects just the last output row before the final FFN.
    constexpr bool post_prefill = Mode == Pass::prefill;
    using hip::check;
    const auto &stream = batch.stream;
    hipGraph_t source{};
    check(hipStreamBeginCapture(stream.get(), hipStreamCaptureModeThreadLocal));
    try {
        pre.begin<N,prefill>(stream, input, branch.input, branch.q);
        if constexpr (std::is_same_v<Branch,Attention>)
            branch.template run<N,prefill>(stream.get(),batch.position(),select);
        else
            branch.template run<N,prefill>(stream.get(),batch.position());
        pre.end<N>(stream, input, branch.output);
        post.begin<N,post_prefill>(stream, pre.out, moe.input, post.q);
        moe.run<post_prefill>(stream, N, nullptr, &post.q);
        post.end<N>(stream, pre.out, moe.output);
    } catch (...) {
        hip::cleanup(hipStreamEndCapture(stream.get(), &source));
        if (source) hip::cleanup(hipGraphDestroy(source));
        throw;
    }
    check(hipStreamEndCapture(stream.get(), &source));
    hipGraphExec_t exec{};
    auto status = hipGraphInstantiate(&exec, source, nullptr, nullptr, 0);
    hip::cleanup(hipGraphDestroy(source));
    check(status);
    return exec;
}

template<class Branch>
void Layer<Branch>::prepare() {
    if (prepared == batch.step || (batch.previous_end && (!submitted || submitted+1 != batch.step)))
        throw std::logic_error("Swift batch sequence");
    if (batch.previous_end) {
        auto stream = batch.stream.get();
        if constexpr (std::is_same_v<Branch, Delta>) {
            // Immediate decode already shifted history to the last three columns.
            const int n = batch.pos.accepted;
            auto copy = [&](Buffer<float> &dst, const float *src, size_t size) {
                hip::check(hipMemcpyAsync(dst.data(), src, size*sizeof(float), hipMemcpyDeviceToDevice, stream));
            };
            copy(branch.window, branch.history.data()+n*8192, branch.window.size());
            if (n) {
                copy(branch.prev_k, branch.k.data(), n*2048);
                copy(branch.prev_v, branch.v.data(), n*4096);
                copy(branch.prev_gate, branch.gate.data(), n*32);
                copy(branch.prev_beta, branch.beta.data(), n*32);
            }
        } else {
            const int end = batch.pos.start + batch.width();
            if (end < batch.previous_end) {
                if (auto *idx=branch.index.get()) {
                    hip::check(hipMemsetAsync(idx->keys.data()+end*128,0,
                            (batch.previous_end-end)*128*sizeof(_Float16),stream));
                    if (end/4 < batch.previous_end/4)
                        hip::check(hipMemsetAsync(idx->pooled.data()+end/4*128,0,
                                (batch.previous_end/4-end/4)*128*sizeof(_Float16),stream));
                }
                for (auto *cache : {branch.keys.data(), branch.values.data()})
                    for (int h = 0; h < 2; ++h)
                        hip::check(hipMemsetAsync(cache+(h*branch.stride+end)*256, 0,
                            (batch.previous_end-end)*256*sizeof(_Float16), stream));
            }
        }
    }
    prepared = batch.step;
}

template<class Branch>
void Layer<Branch>::run(Pass pass) {
    if (prepared != batch.step || submitted == prepared) throw std::logic_error("Swift layer not prepared");
    const int count = batch.width();
    if (count < 1 || (count > tokens && !wide_prompt(count))) throw std::invalid_argument("Swift layer width");
    if (pass != Pass::aligned && (count != tokens || batch.pos.start != 0))
        throw std::invalid_argument("Swift initial prefill");
    const int key = pass == Pass::aligned ? count : pass == Pass::prefill ? tokens+1 : tokens+2;
    // A captured graph fixes its launches. A mixed batch needs selection
    // for its last rows even if its first rows still see every pool.
    const bool select = std::is_same_v<Branch,Attention> && batch.context.indexed() &&
                        needs_selection(batch.pos.start+count);
    const int slot = key == paired_rows ? tokens+2 : key == prompt_rows ? tokens+3 : key == fast_rows ? tokens+4 : key-1;
    auto &exec = graphs[select][slot].exec;
    if (!exec) {
        switch (key) {
            case 1: exec = capture<1>(select); break;
            case 2: exec = capture<2>(select); break;
            case 3: exec = capture<3>(select); break;
            case 4: exec = capture<4>(select); break;
            case 5: exec = capture<5>(select); break;
            case 6: exec = capture<6>(select); break;
            case 7: exec = capture<7>(select); break;
            case paired_rows: exec = capture<paired_rows>(select); break;
            case prompt_rows: exec = capture<prompt_rows>(select); break;
            case fast_rows: exec = capture<fast_rows>(select); break;
            case tokens+1: exec = capture<tokens,Pass::prefill>(select); break;
            case tokens+2: exec = capture<tokens,Pass::last_prefill>(select); break;
        }
    }
    hip::check(hipGraphLaunch(exec, batch.stream.get()));
    submitted = prepared;
}

// One row per wave, independently for each token and projection.
static __global__ void ple_project(const Weight *key, const Weight *value, const Activation *x,
                                   float *keys, float *values) {
    int row = blockIdx.x*8 + threadIdx.x/32, t = blockIdx.y, lane = threadIdx.x%32;
    bool k = row < 8192;
    if (!k) row -= 8192;
    float acc[1]{};
    verify_q8_lane<1,false>((k ? key : value)+row*64, x+t*64, 64, 64, lane, acc);
    float y = sum32(acc[0]);
    if (!lane) (k ? keys : values)[t*(k ? 8192 : hidden)+row] = y;
}

static __global__ void ple_gate(const float *key, const float *query, const float *value,
                                float *signed_mag, float *gate, float *gated) {
    const int tid = threadIdx.x, row = blockIdx.x;
    __shared__ float waves[16];
    float part = 0;
    for (int j = tid; j < hidden; j += 512) {
        int i = row*hidden+j;
        // The reference materializes each product before reducing rows.
        part += fmaf(key[i], query[i], 0.f);
    }
    part = sum32(part);
    if (tid%32 == 0) waves[tid/32] = part;
    __syncthreads();
    if (tid < 32) {
        float dot = sum32(tid < 16 ? waves[tid] : 0.f) * 0x1.6a09e6p-6f;
        if (!tid) {
            float sign = dot > 0.f ? 1.f : (dot < 0.f ? -1.f : 0.f);
            float z = sign * sqrtf(fmaxf(fabsf(dot), 1.e-6f));
            signed_mag[row] = z;
            gate[row] = waves[0] = 1.f/(1.f+expf(-z));
        }
    }
    __syncthreads();
    for (int j = tid; j < hidden; j += 512)
        gated[row*hidden+j] = value[(row/4)*hidden+j]*waves[0];
}

static __global__ void ple_conv(const _Float16 *filter, const float *history, const float *gated,
                                const float *input, float *conv, float *out) {
    int i = blockIdx.x*256+threadIdx.x;
    float tap[4];
    // MMVF accumulates one pair per lane in half before widening and reducing.
    for (int k = 0; k < 4; ++k)
        tap[k] = float(__builtin_fmaf16(filter[(i%8192)*4+k], _Float16(history[i+k*3*8192]), _Float16(0)));
    float y = (tap[0]+tap[1])+(tap[2]+tap[3]);
    float z = (y+0.f)/(1.f+expf(-y));
    conv[i] = z;
    // Keep the rounded SiLU output separate from the residual add.
    asm("" : "+v"(z));
    out[i] = input[i]+(gated[i]+z);
}

void Ple::reset(const Stream &s) {
    hip::check(hipMemsetAsync(window.data(), 0, window.size()*sizeof(float), s.get()));
    pending = 0;
}

void Ple::advance(const Stream &s, int accepted) {
    if (!pending || accepted < 0 || accepted > pending) throw std::invalid_argument("Swift PLE prefix");
    hip::check(hipMemcpyAsync(window.data(), history.data()+8192*accepted,
                           window.size()*sizeof(float), hipMemcpyDeviceToDevice, s.get()));
    pending = 0;
}

void Ple::run(const Stream &s, int n, const Buffer<float> &input, Buffer<float> &out, bool prefill) {
    if (pending || (prefill && n != tokens) || n < 1 || (n > tokens && !wide_prompt(n)) ||
        size_t(n)*8192 > input.size() || input.size() != out.size() || size_t(n)*hidden > embedding.size())
        throw std::invalid_argument("Swift PLE batch");
    auto stream = s.get();
    encode<<<n*8,256,0,stream>>>(embedding.data(), q.data());
    hip::check(hipGetLastError());
    if (prefill) {
        dense<2048,8192,tokens,true><<<1024,256,0,stream>>>(key_w.data(),q.data(),key.data());
        hip::check(hipGetLastError());
        dense<2048,2048,tokens,true><<<256,256,0,stream>>>(value_w.data(),q.data(),value.data());
    } else {
        ple_project<<<dim3(1280,n),256,0,stream>>>(key_w.data(), value_w.data(), q.data(), key.data(), value.data());
    }
    hip::check(hipGetLastError());
    normalize<<<n*4,512,0,stream>>>(key.data(), key_norm.data(), key.data());
    hip::check(hipGetLastError());
    normalize<<<n*4,512,0,stream>>>(input.data(), query_norm.data(), query.data());
    hip::check(hipGetLastError());
    ple_gate<<<n*4,512,0,stream>>>(key.data(), query.data(), value.data(), signed_mag.data(), gate.data(), gated.data());
    hip::check(hipGetLastError());
    hip::check(hipMemcpyAsync(history.data(), window.data(), window.size()*sizeof(float),
                            hipMemcpyDeviceToDevice, stream));
    normalize<<<n*4,512,0,stream>>>(gated.data(), conv_norm.data(), history.data()+window.size());
    hip::check(hipGetLastError());
    ple_conv<<<n*32,256,0,stream>>>(filter.data(), history.data(), gated.data(), input.data(), conv.data(), out.data());
    hip::check(hipGetLastError());
    pending = n;
}

// At the head the reference materializes sigmoid times norm before adding streams.
static __global__ void collapse(const float *norm, const float *gate, float *out) {
    const int i = blockIdx.x*256+threadIdx.x;
    float sum = 0;
    for (int j = 0; j < 4; ++j) {
        const int k = j*hidden+i;
        float v = norm[k]*(1.f/(1.f+expf(-gate[k])));
        asm("" : "+v"(v));
        sum = j ? sum+v : v;
    }
    out[i] = sum*0.25f;
}

void Head::mix(const Stream &s, const Buffer<float> &residual, int row) {
    if (row < 0 || size_t(row) >= residual.size()/8192) throw std::invalid_argument("Swift output residual");
    normalize<<<4,512,0,s.get()>>>(residual.data()+size_t(row)*8192, gamma.data(), norm.data());
    hip::check(hipGetLastError());
    encode<<<32,256,0,s.get()>>>(norm.data(), q.data());
    hip::check(hipGetLastError());
    split<1><<<256,dim3(32,8),0,s.get()>>>(down.data(), q.data(), low.data());
    hip::check(hipGetLastError());
    encode_low<<<1,256,0,s.get()>>>(low.data(), qlow.data());
    hip::check(hipGetLastError());
    project_gate<1><<<1024,256,0,s.get()>>>(up.data(), qlow.data(), gate.data());
    hip::check(hipGetLastError());
    collapse<<<8,256,0,s.get()>>>(norm.data(), gate.data(), mixed.data());
    hip::check(hipGetLastError());
}

void Head::project(const Stream &s, const Buffer<float> &residual, int first, int count) {
    if (count<1 || count>tokens || first<0 || size_t(first)+count>residual.size()/8192)
        throw std::invalid_argument("Swift projection extent");
    for (int i=0;i<count;++i) {
        mix(s,residual,first+i);
        encode<<<8,256,0,s.get()>>>(mixed.data(),packed.data()+i*(hidden/32));
        hip::check(hipGetLastError());
    }
    auto run=[&](auto width) {
        dense<hidden,vocab,decltype(width)::value><<<vocab/8,256,0,s.get()>>>(output.data(),packed.data(),logits.data());
    };
    switch (count) {
        case 1: run(std::integral_constant<int,1>{}); break;
        case 2: run(std::integral_constant<int,2>{}); break;
        case 3: run(std::integral_constant<int,3>{}); break;
        case 4: run(std::integral_constant<int,4>{}); break;
        case 5: run(std::integral_constant<int,5>{}); break;
        case 6: run(std::integral_constant<int,6>{}); break;
        case 7: run(std::integral_constant<int,7>{}); break;
    }
    hip::check(hipGetLastError());
}

template class Layer<Delta>;
template class Layer<Attention>;
} // namespace engine::swift

namespace engine::swift {
namespace {
template<class T>
__global__ void draft_rotate(const float *x,const float *gamma,T *out,int start,float theta,
                             int stride,const float *v=nullptr,_Float16 *values=nullptr) {
    constexpr bool key=std::is_same_v<T,_Float16>;
    constexpr int heads=key?2:16;
    const int i=threadIdx.x, j=i+64, h=blockIdx.x%heads, pos=start+blockIdx.x/heads;
    x+=blockIdx.x*128;
    __shared__ float waves[2];
    float sum=sum32(fmaf(x[j],x[j],x[i]*x[i]));
    if (!(i%32)) waves[i/32]=sum;
    __syncthreads();
    const float scale=rsqrtf(fmaf(waves[0]+waves[1],1.f/128,1.e-6f));
    const float a=(x[i]*scale)*gamma[i], b=(x[j]*scale)*gamma[j];
    const float angle=pos*powf(theta,float(i)), c=cosf(angle), s=sinf(angle);
    if constexpr (key) {
        const int offset=(h*stride+pos)*128;
        out+=offset;
        values[offset+i]=_Float16(v[blockIdx.x*128+i]);
        values[offset+j]=_Float16(v[blockIdx.x*128+j]);
        unsigned bits;
        asm("v_fma_mixlo_f16 %0, %1, %2, %3" : "=v"(bits) : "v"(a),"v"(c),"v"(-(b*s)));
        out[i]=__builtin_bit_cast(_Float16,static_cast<unsigned short>(bits));
        // Stock rounds only the second key through FP32.
        float second;
        asm("v_fma_f32 %0, %1, %2, %3" : "=v"(second) : "v"(a),"v"(s),"v"(b*c));
        out[j]=_Float16(second);
    } else {
        out+=blockIdx.x*128;
        out[i]=fmaf(a,c,-(b*s));
        out[j]=fmaf(a,s,b*c);
    }
}

// One wave handles eight grouped heads for each of two adjacent queries.
__global__ void draft_attention(const float *query,const _Float16 *keys,const _Float16 *values,
                                float *out,int start,int width,int stride) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int r=threadIdx.x%16, half_base=threadIdx.x/16*8;
    const int kv=blockIdx.y, t=2*blockIdx.x+r/8, head=kv*8+r%8;
    keys+=kv*stride*128;
    values+=kv*stride*128;
    // Recompute scores after reducing the peak to bound per-wave storage.
    auto score_tile=[&](int tile) {
        Float8 scores{};
#pragma unroll 2
        for (int k=0;k<128;k+=16) {
            Half8 a{},b{};
#pragma unroll
            for (int i=0;i<8;++i) {
                const int col=k+half_base+i, pos=tile*16+r;
                if (pos<start+width) a[i]=keys[pos*128+col];
                if (t<width) b[i]=_Float16(query[(t*16+head)*128+col])*_Float16(1.f/sqrtf(128.f));
            }
            scores=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,scores);
        }
        return scores;
    };
    float peak=-INFINITY;
    const int tiles=(start+width+15)/16;
    for (int tile=0;tile<tiles;++tile) {
        const auto scores=score_tile(tile);
#pragma unroll
        for (int i=0;i<8;++i)
            if (tile*16+half_base+i<=start+t) peak=fmaxf(peak,scores[i]+3.f*0.6931f);
    }
    peak=fmaxf(peak,__shfl_xor(peak,16,32));
    Half8 acc[8]{};
    float sum=0;
    for (int tile=0;tile<tiles;++tile) {
        const auto scores=score_tile(tile);
        Half8 weights{};
#pragma unroll
        for (int i=0;i<8;++i) {
            if (tile*16+half_base+i<=start+t) {
                const float w=expf(scores[i]-peak);
                sum+=w;
                weights[i]=_Float16(w);
            }
        }
#pragma unroll
        for (int k=0;k<128;k+=16) {
            Half8 v{};
#pragma unroll
            for (int i=0;i<8;++i) {
                const int pos=tile*16+half_base+i;
                if (pos<start+width) v[i]=values[pos*128+k+r];
            }
            acc[k/16]=__builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(v,weights,acc[k/16]);
        }
    }
    sum+=__shfl_xor(sum,16,32);
    if (t<width) {
#pragma unroll
        for (int k=0;k<128;k+=16)
#pragma unroll
            for (int i=0;i<8;++i) out[(t*16+head)*128+k+half_base+i]=float(acc[k/16][i])/sum;
    }
}

__global__ void draft_convolve(const float *x,const float *coeff,const float *base,float *out,int side) {
#pragma clang fp contract(off)
    const int i=blockIdx.x*256+threadIdx.x, t=i/hidden, c=i%hidden;
    coeff+=t*512+side*256+c/16;
    base+=side*2*hidden+c;
    // Stock materializes both products before adding the taps.
    const float a=(base[0]+coeff[0])*x[i];
    const float b=(base[hidden]+coeff[128])*(t?x[i-hidden]:0.f);
    out[i]=(a+b)+(side?out[i]:0.f);
}

__global__ void draft_swiglu(float *gate,const float *up) {
    const int i=blockIdx.x*256+threadIdx.x;
    gate[i]=(gate[i]/(1.f+expf(-gate[i])))*up[i];
}

template<int width,int height,int n>
void draft_mm(hipStream_t s,const Weight *w,const Activation *x,float *y) {
    dense<width,height,n,(n>1)><<<height/8,256,0,s>>>(w,x,y);
    hip::check(hipGetLastError());
}
} // namespace

template<int N>
void DraftBlock::append(hipStream_t s,const DraftView::Block &b,int layer,int n) {
    draft_mm<hidden,256,N>(s,b.k,packed.data(),k.data());
    draft_mm<hidden,256,N>(s,b.v,packed.data(),v.data());
    draft_rotate<<<n*2,64,0,s>>>(k.data(),b.kn,keys.data()+layer*kv_stride,prefix,
                                  powf(1.e7f,-2.f/128),capacity,v.data(),values.data()+layer*kv_stride);
    hip::check(hipGetLastError());
}

void DraftBlock::inject(const Stream &stream,const DraftView &w,const Buffer<float> &encoded,int n) {
    if ((n<1 || n>tokens) || prefix+n>capacity || encoded.size()<size_t(n)*hidden)
        throw std::invalid_argument("DFlash injection");
    ready=0;
    auto s=stream.get();
    if (n>1 && n<tokens)
        hip::check(hipMemsetAsync(packed.data()+n*hidden/32,0,(tokens-n)*hidden/32*sizeof(Activation),s));
    encode<<<n*hidden/256,256,0,s>>>(encoded.data(),packed.data());
    hip::check(hipGetLastError());
    for (int i=0;i<5;++i) {
        if (n==1) append<1>(s,w.layers[i],i,n);
        else append<tokens>(s,w.layers[i],i,n);
    }
    prefix+=n;
}

void DraftBlock::predict(const Stream &stream,const DraftView &w,const float *noise,const Buffer<Weight> &head,int width) {
    ready=0;
    switch (width) {
        case 3: predict_rows<3>(stream,w,noise,head); break;
        case 5: predict_rows<5>(stream,w,noise,head); break;
        case 7: predict_rows<7>(stream,w,noise,head); break;
        default: throw std::invalid_argument("DFlash width");
    }
    ready=width;
}

template<int N>
void DraftBlock::predict_rows(const Stream &stream,const DraftView &w,const float *noise,const Buffer<Weight> &head) {
    if (prefix+N>capacity || head.size()!=vocab*hidden/32) throw std::invalid_argument("DFlash block");
    state.upload(stream,noise,N*hidden);
    stream.sync();
    auto s=stream.get();
    auto pack_input=[&](const Buffer<float> &x) {
        encode<<<x.size()/tokens*N/256,256,0,s>>>(x.data(),packed.data());
        hip::check(hipGetLastError());
    };
    auto prepare=[&](const float *gamma,const Weight *proj,const float *base) {
        normalize<false,hidden><<<N,512,0,s>>>(state.data(),gamma,norm.data());
        hip::check(hipGetLastError());
        pack_input(norm);
        draft_mm<hidden,512,N>(s,proj,packed.data(),dynamic.data());
        draft_convolve<<<N*hidden/256,256,0,s>>>(norm.data(),dynamic.data(),base,conv.data(),0);
        hip::check(hipGetLastError());
        pack_input(conv);
    };
    auto residual=[&](const float *base) {
        draft_convolve<<<N*hidden/256,256,0,s>>>(branch.data(),dynamic.data(),base,state.data(),1);
        hip::check(hipGetLastError());
    };
    for (int i=0;i<5;++i) {
        const auto &b=w.layers[i];
        prepare(b.attn_norm,b.attn_proj,b.attn_base);
        draft_mm<hidden,hidden,N>(s,b.q,packed.data(),q.data());
        append<N>(s,b,i,N);
        draft_rotate<<<N*16,64,0,s>>>(q.data(),b.qn,query.data(),prefix,powf(1.e7f,-2.f/128),capacity);
        hip::check(hipGetLastError());
        if (capacity==Context::fast) {
            const int base=draft_flash_base(prefix);
            const int splits=(prefix+N-base+draft_flash_chunk-1)/draft_flash_chunk;
            draft_flash_tiles<<<dim3((N+1)/2,splits,2),32,0,s>>>(
                query.data(),keys.data()+i*kv_stride,values.data()+i*kv_stride,
                flash_scratch->data(),prefix,N,capacity);
            hip::check(hipGetLastError());
            draft_flash_merge<<<N*16,128,0,s>>>(flash_scratch->data(),context.data(),prefix);
        } else {
            draft_attention<<<dim3((N+1)/2,2),32,0,s>>>(query.data(),keys.data()+i*kv_stride,
                                                        values.data()+i*kv_stride,context.data(),prefix,N,capacity);
        }
        hip::check(hipGetLastError());
        pack_input(context);
        draft_mm<hidden,hidden,N>(s,b.out,packed.data(),branch.data());
        residual(b.attn_base);

        prepare(b.ffn_norm,b.ffn_proj,b.ffn_base);
        draft_mm<hidden,6144,N>(s,b.gate,packed.data(),gate.data());
        draft_mm<hidden,6144,N>(s,b.up,packed.data(),up.data());
        draft_swiglu<<<N*6144/256,256,0,s>>>(gate.data(),up.data());
        hip::check(hipGetLastError());
        pack_input(gate);
        draft_mm<6144,hidden,N>(s,b.down,packed.data(),branch.data());
        residual(b.ffn_base);
    }
    normalize<false,hidden><<<N,512,0,s>>>(state.data(),w.output_norm,norm.data());
    hip::check(hipGetLastError());
    pack_input(norm);
    draft_mm<hidden,vocab,N>(s,head.data(),packed.data(),logits.data());
    draft_mm<hidden,256,N>(s,w.selector,packed.data(),selector_gate.data());
}
} // namespace engine::swift

namespace engine::swift {
static __device__ float draft_component(const Weight *w,int token,int i) {
    const auto &b=w[token*8+i/32];
    return float(b.d)*b.qs[i%32];
}

// Each block merges the three retained ranks per tile. The highest omitted
// value must be strictly below rank 16, and rank 17 must not tie the cutoff.
using DraftKey = unsigned long long;
static __device__ DraftKey draft_max(DraftKey x) {
    __shared__ DraftKey waves[8];
    const int lane=threadIdx.x%32;
#pragma unroll
    for (int i=16;i;i/=2) {
        DraftKey y=__shfl_xor(x,i);
        if (y>x) x=y;
    }
    if (!lane) waves[threadIdx.x/32]=x;
    __syncthreads();
    x=waves[lane%8];
    __syncthreads();
#pragma unroll
    for (int i=4;i;i/=2) {
        DraftKey y=__shfl_xor(x,i);
        if (y>x) x=y;
    }
    return x;
}

static __global__ void draft_top(const Tile *tiles_in,const float *logits,DraftRow *out) {
    constexpr int group=256, count=(tiles+group-1)/group;
    const int row=blockIdx.x, tid=threadIdx.x;
    tiles_in+=(row+1)*tiles;
    DraftKey bound=0;
    int cursor[count]{};
#pragma unroll
    for (int i=0;i<count;++i) {
        int t=tid+i*group;
        if (t>=tiles) continue;
        const Tile &tile=tiles_in[t];
        unsigned key=tile.rank[0].flags&2 ? ~0u : order_key(tile.rank[kept].bits);
        if (key>bound) bound=key;
    }
    bound=draft_max(bound);
    DraftKey last=0;
    for (int r=0;r<=16;++r) {
        DraftKey best=0;
        int source=0;
#pragma unroll
        for (int i=0;i<count;++i) {
            int t=tid+i*group;
            if (t>=tiles || cursor[i]>=kept) continue;
            const Pick &p=tiles_in[t].rank[cursor[i]];
            DraftKey key=(DraftKey(order_key(p.bits))<<32) | ~unsigned(p.id);
            if (key>best) {best=key; source=i;}
        }
        const DraftKey win=draft_max(best);
        if (r==16 || (win>>32)<=bound) {
            if (!tid && (r<16 || (win>>32)==(last>>32))) out[row].ids[0]=-1;
            return;
        }
        if (best==win) ++cursor[source];
        if (!tid) {
            const int id=int(~unsigned(win));
            out[row].ids[r]=id;
            out[row].logits[r]=logits[(row+1)*vocab+id];
        }
        last=win;
    }
}

template<bool Anchor>
static __global__ void draft_pairs(const Weight *prev,const Weight *next,const float *gate,
                                    const DraftRow *rows,int anchor,float *scores) {
#pragma clang fp contract(off)
    const int lane=threadIdx.x, t=Anchor?0:1+blockIdx.x;
    const int p=Anchor?0:lane/16, j=Anchor?blockIdx.x:lane%16;
    const int a=Anchor?anchor:rows[t-1].ids[p], b=rows[t].ids[j];
    gate+=(t+1)*256;
    // The anchor is a matrix-vector product. Subsequent 16x16 products
    // use a single FP32 accumulator per predecessor/successor pair.
    float dot=0;
    const int first=Anchor?lane*2:0, last=Anchor?first+2:256;
    for (int i=first;i<last;++i) {
        const float x=draft_component(prev,a,i)*gate[i];
        dot=fmaf(x,draft_component(next,b,i),dot);
    }
    if constexpr (Anchor) {
        __shared__ float partial[4];
        dot=sum32(dot);
        if (!(lane%32)) partial[lane/32]=dot;
        __syncthreads();
        if (lane<32) dot=sum32(lane<4?partial[lane]:0.f);
        if (lane<16) scores[lane*16+j]=dot+rows[0].logits[j];
    } else {
        scores[t*256+lane]=dot+rows[t].logits[j];
    }
}

void DraftBlock::select(const Stream &s,const DraftView &w,int anchor,DraftPath &path) {
    static_assert(tokens==7 && DraftPath::choices==16);
    if (!ready || anchor<0 || anchor>=vocab) throw std::invalid_argument("DFlash anchor");
    selection.run(s,logits,ready,true);
    draft_top<<<ready-1,256,0,s.get()>>>(selection.groups.data(),logits.data(),candidates.data());
    hip::check(hipGetLastError());
    candidates.read(s,path.rows,ready-1);
    bool refill=false;
    for (int t=0;t<ready-1;++t) {
        auto &row=path.rows[t];
        if (row.ids[0]!=-1) continue;
        refill=true;
        std::vector<float> full(vocab);
        logits.read(s,full.data(),vocab,(t+1)*vocab);
        if (!std::all_of(full.begin(),full.end(),[](float v){return std::isfinite(v);}))
            throw std::runtime_error("DFlash nonfinite candidates");
        std::vector<int> ids(vocab);
        std::iota(ids.begin(),ids.end(),0);
        std::partial_sort(ids.begin(),ids.begin()+17,ids.end(),[&](int a,int b){
            return full[a]==full[b]?a<b:full[a]>full[b];
        });
        if (full[ids[15]]==full[ids[16]]) throw DraftTie("DFlash cutoff tie");
        for (int j=0;j<16;++j) {
            row.ids[j]=ids[j];
            row.logits[j]=full[ids[j]];
        }
    }
    if (refill) {
        candidates.upload(s,path.rows,ready-1);
        s.sync();
    }
    draft_pairs<true><<<16,128,0,s.get()>>>(w.predecessor,w.successor,selector_gate.data(),
                                             candidates.data(),anchor,transitions.data());
    hip::check(hipGetLastError());
    draft_pairs<false><<<ready-2,256,0,s.get()>>>(w.predecessor,w.successor,selector_gate.data(),
                                                   candidates.data(),anchor,transitions.data());
    hip::check(hipGetLastError());
    transitions.read(s,&path.scores[0][0][0],(ready-1)*256);
    for (int t=0;t<ready-1;++t) for (auto &row:path.scores[t]) for (float value:row)
        if (!std::isfinite(value)) throw std::runtime_error("DFlash nonfinite score");
    path.walk(anchor,ready);
}
} // namespace engine::swift
