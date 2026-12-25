#pragma once
#include "device.cuh"
#include <variant>

namespace engine::glimmer {

// DFlash2 uses split halves (NeoX), unlike the adjacent target pairs.
static __global__ void draft_rope(float *x,const float *table) {
    int j=threadIdx.x;
    x+=(blockIdx.y*gridDim.x+blockIdx.x)*dim+j;
    table+=blockIdx.y*dim+2*j;
    float a=x[0],b=x[dim/2];
    x[0]=a*table[0]-b*table[1];
    x[dim/2]=a*table[1]+b*table[0];
}

// For finite FP32 terms the two FP64 sums have at most 6656 and 213
// additions per path. Their combined rounding error, including rounding
// the absolute sum and interval endpoints, is below 2^-40 of that sum.
// Recompute ambiguous FP32 roundings in the reference order.
static __global__ void bf_rows(const uint32_t *w,const float *x,float *out,int *error) {
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    x+=blockIdx.y*hidden;
    double sum=0,absolute=0;
    for(int i=lane;i<hidden;i+=32) {
        float term=expand(read_bf(w,row*hidden+i))*expand(round_bf(x[i]));
        sum+=term;
        absolute+=fabsf(term);
    }
    for(int i=16;i;i/=2) {
        sum+=__shfl_xor(sum,i);
        absolute+=__shfl_xor(absolute,i);
    }
    if(!lane) {
        static_assert(hidden==6656);
        double bound=absolute*0x1p-40;
        if(float(sum-bound)!=float(sum+bound)) {
            sum=0;
            for(int i=0;i<hidden;++i)sum+=expand(read_bf(w,row*hidden+i))*expand(round_bf(x[i]));
        }
        if(!isfinite(float(sum))) atomicExch(error,1);
        out[blockIdx.y*gridDim.x*4+row]=float(sum);
    }
}

#ifdef ENGINE_GLIMMER_LONG
// One tile of 16 output channels. Split K over eight waves and zero-pad
// the unused proposal positions without extending the draft state.
static __global__ void bf_tile(const uint16_t *w,const float *x,float *out,int *error,int n) {
    using Bits=short __attribute__((ext_vector_type(8)));
    using Sums=float __attribute__((ext_vector_type(8)));
    static_assert(block_size==16 && hidden%128==0 && coefficients%16==0 && rank%16==0);
    const int lane=threadIdx.x,wave=threadIdx.y,r=lane%16,half=lane/16;
    const int row=blockIdx.x*16+r;
    Sums acc{};
#pragma unroll 2
    for(int part=0;part<hidden/128;++part) {
        const int i=part*128+wave*16+half*8;
        Bits weight,input{};
        __builtin_memcpy(&weight,w+row*hidden+i,sizeof(weight));
        if(r<n) {
#pragma unroll
            for(int k=0;k<8;++k) input[k]=__builtin_bit_cast(short,round_bf(x[r*hidden+i+k]));
        }
        acc=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(input,weight,acc);
    }
    __shared__ muse::Shared shared;
#pragma unroll
    for(int i=0;i<8;++i) shared.sums[wave][i][lane]=acc[i];
    __syncthreads();
    const int t=muse::token(lane,wave);
    if(t<n) {
        const float v=shared.reduce(lane,wave);
        if(!isfinite(v)) atomicExch(error,1);
        out[t*gridDim.x*16+row]=v;
    }
}
#else
static __global__ void bf_rows(const uint16_t *w,const float *x,float *out,int *error) {
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    x+=blockIdx.y*hidden;
    double sum=0;
    // The nonnegative FP32 sum has at most 213 additions per path. Its
    // relative error below 2^-16 still leaves the FP64 discrepancy below
    // 0.84 of the bound. Overflow forces ordered replay.
    float absolute=0;
    static_assert(hidden%256==0);
    for(int i=0;i<hidden;i+=256) {
        float terms[8];
        #pragma unroll
        for(int j=0;j<8;++j) {
            int k=i+j*32+lane;
            terms[j]=expand(w[row*hidden+k])*expand(round_bf(x[k]));
        }
        #pragma unroll
        for(float term:terms) {
            sum+=term;
            absolute+=fabsf(term);
        }
    }
    for(int i=16;i;i/=2) {
        sum+=__shfl_xor(sum,i);
        absolute+=__shfl_xor(absolute,i);
    }
    static_assert(hidden==6656);
    double bound=absolute*0x1p-40;
    if(float(sum-bound)!=float(sum+bound)) {
        // If all terms align with the spacing at twice the absolute sum,
        // every partial sum in either reduction order is exact in FP64.
        double base=double(absolute)*2;
        bool exact=isfinite(absolute);
        for(int i=lane;i<hidden;i+=32) {
            double term=fabsf(expand(w[row*hidden+i])*expand(round_bf(x[i])));
            exact&=(base+term)-base==term;
        }
        if(!__all(exact) && !lane) {
            sum=0;
            for(int i=0;i<hidden;++i)sum+=expand(w[row*hidden+i])*expand(round_bf(x[i]));
        }
    }
    if(!lane) {
        if(!isfinite(float(sum))) atomicExch(error,1);
        out[blockIdx.y*gridDim.x*4+row]=float(sum);
    }
}
#endif

static __global__ void mix(const float *x,const float *base,const float *dynamic,float *out,int side) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    out[blockIdx.y*hidden+j]=convolve(x,base,dynamic,blockIdx.y,j,side);
}

// Each wave keeps 17 ranks, so every discarded entry already trails
// 17 entries in its own partition. Keep rank 17 to detect cutoff ties.
template<int Tiles,class T>
static __global__ void draft_top(const T *input,DraftKey *output) {
    constexpr bool first=std::is_same_v<T,float>;
    constexpr int stride=Tiles*32, width=first?vocab:stride*retained;
    constexpr int count=(width+stride-1)/stride;
    static_assert(width>=Tiles*32);
    int lane=threadIdx.x, tile=blockIdx.x, row=blockIdx.y;
    DraftKey keys[count]{};
    #pragma unroll
    for(int i=0;i<count;++i) {
        int j=32*tile+lane+i*stride;
        if(j<width) {
            auto x=input[row*width+j];
            if constexpr(first) keys[i]=draft_key(x,j);
            else keys[i]=x;
        }
    }
    for(int k=0;k<retained;++k) {
        DraftKey best=0;
        #pragma unroll
        for(auto x:keys) if(x>best) best=x;
        #pragma unroll
        for(int step=16;step;step/=2) {
            auto x=__shfl_xor(best,step);
            if(x>best) best=x;
        }
        if(!lane) output[(row*Tiles+tile)*retained+k]=best;
        #pragma unroll
        for(auto &x:keys) if(x==best) x=0;
    }
}

class Draft {
    using Matrix=Device::Matrix;
    using Vector=Device::Vector;
    using Gamma=Device::Gamma;
    using BF=std::variant<std::unique_ptr<Buffer<uint32_t>>,std::unique_ptr<Buffer<uint16_t>>>;
    // Shared projection and norm helpers infer the column count from the row capacity.
    static constexpr int B=Device::B;
    struct Layer {
        Gamma pre,qn,kn,fn;
        Matrix q,k,v,o,gate,up,down;
        Gamma attn_base;
        BF attn_proj;
        Gamma ffn_base;
        BF ffn_proj;
    };
    Target<Device> &target;
    Device &d;
    BF selector_gate;
    Selector selector;
    Matrix fc;
    Gamma enc,final;
    std::vector<Layer> layers;
    const int layer_stride=std::min(d.capacity,ring_size)*draft_kv;
#ifdef ENGINE_GLIMMER_LONG
    Buffer<_Float16> keys,vals;
    std::unique_ptr<Buffer<_Float16>> checkpoint;
    int saved_rows=0;

    // Each target quartet starts with three contiguous rings, then a global layer.
    static constexpr size_t sliding_group=cache_rows(3,target_capacity)*kv;
    static constexpr size_t ring_elements=2*(13*sliding_group+5*ring_size*draft_kv);
    static_assert(ring_elements*sizeof(_Float16)==139198464); // 132.75 MiB
    struct HostCheckpoint {
        std::unique_ptr<_Float16[]> data;
        int rows=0;
    };
    static constexpr int host_slots=(target_capacity-1)/4096;
    HostCheckpoint host[host_slots];

    void copy_rings(bool restore) {
        require(checkpoint && target.size()==encoded && encoded>0 && encoded%prefill_rows==0,
                "Glimmer ring checkpoint position");
        auto *saved=checkpoint->data();
        auto copy=[&](_Float16 *live,size_t count) {
            check(hipMemcpyAsync(restore?live:saved,restore?saved:live,count*sizeof(_Float16),
                                 hipMemcpyDeviceToDevice,d.stream.get()));
            saved+=count;
        };
        for(auto *buffer:{&d.keys,&d.vals})
            for(int i=0;i<d.count;i+=4)
                copy(buffer->data()+cache_rows(i,d.capacity)*kv,sliding_group);
        for(auto *buffer:{&keys,&vals}) copy(buffer->data(),buffer->size());
    }

    size_t spill_elements(int anchor) const {
        static_assert(prefill_rows%16==0 && kv==2*dim);
        require(d.count==52 && d.capacity==target_capacity && checkpoint &&
                checkpoint->size()==ring_elements && anchor>0 && anchor<d.capacity && anchor%prefill_rows==0,
                "Glimmer spill geometry");
        return ring_elements+2*(d.count/4)*size_t(anchor)*kv;
    }
    void copy_spill(_Float16 *host_data,int anchor,bool restore) {
        auto copy=[&](_Float16 *device,size_t count) {
            check(hipMemcpyWithStream(restore?device:host_data,restore?host_data:device,count*sizeof(_Float16),
                                      restore?hipMemcpyHostToDevice:hipMemcpyDeviceToHost,d.stream.get()));
            host_data+=count;
        };
        // Decode may have wrapped the live rings since the prompt checkpoint.
        copy(checkpoint->data(),ring_elements);
        for(auto *buffer:{&d.keys,&d.vals})
            for(int i=3;i<d.count;i+=4)
                copy(buffer->data()+size_t(cache_rows(i,d.capacity))*kv,size_t(anchor)*kv);
    }
#else
    Vector keys,vals;
#endif
    Vector k{B*draft_kv},v{B*draft_kv},dyn{B*coefficients},projected{B*rank};
    Buffer<DraftKey> tiles{block_size*1024*retained},merged{block_size*32*retained};
    int encoded=0;

    void bf(const BF &w,const Vector &x,Vector &result) {
        require(result.size()%(4*B)==0 && x.size()==B*hidden,"Glimmer BF16");
        const auto elements=result.size()/B*hidden;
        std::visit([&](const auto &buf) {
            const auto count=sizeof(*buf->data())==2?elements:bf_codes+elements*bf_bits/32+1;
            require(buf->size()==count,"Glimmer BF16 weights");
#ifdef ENGINE_GLIMMER_LONG
            if constexpr(sizeof(*buf->data())==2) {
                require(result.size()%(16*B)==0 && d.width>=2 && d.width<=block_size,"Glimmer draft tile");
                bf_tile<<<result.size()/B/16,dim3(32,8),0,d.stream.get()>>>(
                    buf->data(),x.data(),result.data(),d.error.data(),d.width);
            } else
#endif
                bf_rows<<<dim3(result.size()/B/4,d.width),128,0,d.stream.get()>>>(
                    buf->data(),x.data(),result.data(),d.error.data());
        },w);
    }
    void conv(const Vector &x,const Gamma &base,Vector &result,int side) {
        mix<<<dim3(hidden/256,d.width),256,0,d.stream.get()>>>(x.data(),base->data(),dyn.data(),result.data(),side);
    }
    void store(int i,int pos) {
        const auto &l=layers[i];
        auto s=d.stream.get();
        d.mul(l.k,k,hidden);
        d.mul(l.v,v,hidden);
        d.norm(k,k,l.kn.get());
        draft_rope<<<dim3(8,d.width),dim/2,0,s>>>(k.data(),d.rope(pos));
        const int off=i*layer_stride;
#ifdef ENGINE_GLIMMER_LONG
        require(pos>=0 && pos<=d.capacity-d.width,"Glimmer cache store");
        static_assert(draft_kv==8*dim);
        store_kv<8><<<d.width,draft_kv,0,s>>>(keys.data()+off,vals.data()+off,k.data(),v.data(),
                                             pos,true,d.error.data());
#else
        d.store_cache(keys.data()+off,k,pos,true,draft_kv);
        d.store_cache(vals.data()+off,v,pos,true,draft_kv);
#endif
    }
public:
    Draft(Target<Device> &t,Source &src):target(t),d(t.op),selector(src),keys(5*layer_stride),vals(5*layer_stride) {
        require(d.count==52 && src.count==5,"Glimmer draft geometry");
#ifdef ENGINE_GLIMMER_LONG
        // Masked positions still participate in the WMMA value product.
        for(auto *buffer:{&keys,&vals})
            check(hipMemsetAsync(buffer->data(),0,buffer->size()*sizeof(_Float16),d.stream.get()));
        d.stream.sync();
#endif
        auto projection=[&](const std::string &name,int rows=coefficients) -> BF {
            auto w=src.read<uint16_t>(name,rows*hidden);
            // Short trials retain the compact 16 GiB allocation.
            if(d.capacity==draft_capacity) return d.upload(pack_bf(w));
            return d.upload(w);
        };
        selector_gate=projection("selector_hidden",rank);
        auto matrix=[&](std::string name,int rows,int cols=hidden) {
            return d.upload(src.read<Q4>(name,rows*(cols/256)),cols);
        };
        fc=matrix("fc",hidden,features);
        enc=d.upload(src.read<float>("enc.output_norm",hidden));
        for(int i=0;i<5;++i) {
            auto key="blk."+std::to_string(i)+".";
            auto gamma=[&](const char *name,int n=hidden){return d.upload(src.read<float>(key+name,n));};
            auto weight=[&](const char *name,int rows,int cols=hidden){return matrix(key+name,rows,cols);};
            layers.push_back({gamma("attn_norm"),gamma("attn_q_norm",dim),gamma("attn_k_norm",dim),
                gamma("ffn_norm"),weight("attn_q",heads*dim),weight("attn_k",draft_kv),weight("attn_v",draft_kv),
                weight("attn_output",hidden,heads*dim),weight("ffn_gate",ff),weight("ffn_up",ff),
                weight("ffn_down",hidden,ff),gamma("attn_conv_base",4*hidden),projection(key+"attn_conv_proj"),
                gamma("ffn_conv_base",4*hidden),projection(key+"ffn_conv_proj")});
        }
        final=d.upload(src.read<float>("output_norm",hidden));
        src.finish();
    }

#ifdef ENGINE_GLIMMER_LONG
    void allocate_rings() {
        require(!checkpoint && d.capacity==target_capacity,"Glimmer ring checkpoint allocation");
        checkpoint=std::make_unique<Buffer<_Float16>>(ring_elements);
    }
    void save_rings() {
        copy_rings(false);
        saved_rows=encoded;
    }
    void sync() {d.stream.sync();}
    void restore_rings() {
        require(saved_rows==encoded,"Glimmer ring checkpoint mismatch");
        copy_rings(true);
    }
    struct Spill {
        std::unique_ptr<_Float16[]> data;
        size_t elements=0;
        int rows=0;
    };
    Spill spill(int anchor) {
        require(saved_rows==anchor,"Glimmer spill checkpoint mismatch");
        Spill slot;
        slot.elements=spill_elements(anchor);
        slot.data.reset(new _Float16[slot.elements]);
        copy_spill(slot.data.get(),anchor,false);
        slot.rows=anchor;
        return slot;
    }
    void load_spill(const Spill &slot,int anchor) {
        require(slot.data && slot.rows==anchor && slot.elements==spill_elements(anchor),"Glimmer spill mismatch");
        Prefix prefix=target.prefix;
        prefix.restore(anchor);
        saved_rows=0;
        copy_spill(slot.data.get(),anchor,true);
        target.prefix=prefix;
        encoded=saved_rows=anchor;
        restore_rings();
        d.stream.sync();
    }
    void save_host(int slot) {
        require(slot>=0 && slot<host_slots,"Glimmer host checkpoint slot");
        auto &entry=host[slot];
        entry.rows=0;
        if(!entry.data) entry.data.reset(new _Float16[ring_elements]);
        saved_rows=0;
        save_rings();
        check(hipMemcpyWithStream(entry.data.get(),checkpoint->data(),ring_elements*sizeof(_Float16),
                                  hipMemcpyDeviceToHost,d.stream.get()));
        entry.rows=saved_rows;
    }
    void restore_host(int slot) {
        require(slot>=0 && slot<host_slots,"Glimmer host checkpoint slot");
        const auto &entry=host[slot];
        require(entry.rows>0 && entry.rows==encoded && target.size()==encoded,
                "Glimmer host checkpoint mismatch");
        saved_rows=0;
        check(hipMemcpyWithStream(checkpoint->data(),entry.data.get(),ring_elements*sizeof(_Float16),
                                  hipMemcpyHostToDevice,d.stream.get()));
        saved_rows=entry.rows;
        restore_rings();
    }
#endif
    void reset() {encoded=0;}
    void rewind(int n) {
        require(n>=0 && n<=encoded,"Glimmer draft rewind");
        encoded=n;
    }
    // Each tap row projects independently. Skip only rows that will already
    // have been overwritten when the first proposal reads the draft ring.
    void skip_prefill() {
        require(target.size()-encoded==d.width,"Glimmer draft prompt position");
        encoded=target.size();
    }
    void prefill() {
        inject(nullptr);
        require(!d.read_error(),"Glimmer draft prefill");
    }

private:
    static void compare(std::istream &reference,const Row &row,const char *stage) {
        Row expected(row.size());
        require(bool(reference.read((char*)expected.data(),row.size()*4)),"missing draft row");
        if(std::memcmp(row.data(),expected.data(),row.size()*4)) {
            std::ofstream("mismatch.bin",std::ios::binary).write((const char*)row.data(),row.size()*4);
            throw std::runtime_error(stage);
        }
    }
    // Inject only committed taps, overwriting the previous noise block.
    void inject(std::istream *reference) {
        const int keep=target.size()-encoded;
        require(keep>0 && keep<=d.width,"Glimmer draft prefix");
        auto s=d.stream.get();
        check(hipMemsetAsync(d.error.data(),0,4,s));
        d.width=keep;
#ifndef ENGINE_GLIMMER_LONG
        d.prepare_rope(encoded);
#endif
        d.pack_row(d.taps);
        d.mul(fc,d.work,features);
        d.norm(d.work,d.work,enc.get());
        if(reference) compare(*reference,d.read(d.work,keep*hidden),"encoder");
        d.pack_row(d.work);
        for(int i=0;i<5;++i) store(i,encoded);
        encoded=target.size();
    }

public:
    std::vector<int> propose(int anchor,int n,std::istream *reference=nullptr) {
        require(n>=2 && n<=block_size && target.size()<=d.capacity-n,"Glimmer draft width");
        inject(reference);
        auto s=d.stream.get();
        d.width=n;
#ifndef ENGINE_GLIMMER_LONG
        d.prepare_rope(encoded,true);
#endif
        std::vector<int> noise(n,mask_token);
        noise[0]=anchor;
#ifdef ENGINE_GLIMMER_LONG
        d.gather(noise);
#else
        auto x=target.embed(noise);
        d.send_embedding(x);
#endif
        for(int i=0;i<5;++i) {
            const auto &l=layers[i];
            d.norm(d.x,d.work,l.pre.get());
            bf(l.attn_proj,d.work,dyn);
            conv(d.work,l.attn_base,d.branch,0);
            d.pack_row(d.branch);
            d.mul(l.q,d.q,hidden);
            d.norm(d.q,d.q,l.qn.get());
            draft_rope<<<dim3(heads,n),dim/2,0,s>>>(d.q.data(),d.rope(encoded));
            store(i,encoded);
            int off=i*layer_stride;
#ifdef ENGINE_GLIMMER_LONG
            Attention a{encoded,n,draft_flash_stride(d.capacity),8,true,false};
            const int rows=((encoded+1)%4+n+3)/4;
            const int span=std::min(encoded+n,window+n-1+15);
            const int chunks=(span+flash_chunk-1)/flash_chunk;
            flash_tiles<8><<<dim3(rows,chunks,8),32,0,s>>>(
                d.q.data(),keys.data()+off,vals.data()+off,d.attention.data(),a);
            flash_merge<<<dim3(heads,n),dim,0,s>>>(d.attention.data(),d.context.data(),a);
#else
            d.attention_rows(keys.data()+off,vals.data()+off,{encoded,n,d.capacity,8,true,false});
#endif
            d.pack_row(d.context);
            d.mul(l.o,d.branch,heads*dim);
            conv(d.branch,l.attn_base,d.work,1);
            add_branch<<<n*hidden/256,256,0,s>>>(d.x.data(),d.work.data());
            d.norm(d.x,d.work,l.fn.get());
            bf(l.ffn_proj,d.work,dyn);
            conv(d.work,l.ffn_base,d.branch,0);
            d.pack_row(d.branch);
#ifdef ENGINE_GLIMMER_LONG
            if(n==5) ff_gate_up_dot<5><<<2*ff_tiles,128,0,s>>>({l.gate->data(),d.g.data()},{l.up->data(),d.up.data()},d.packed.data());
            else if(n==8) ff_gate_up_dot<8><<<dim3(1,2*ff_tiles),128,0,s>>>({l.gate->data(),d.g.data()},{l.up->data(),d.up.data()},d.packed.data());
            else {
                d.mul(l.gate,d.g,hidden);
                d.mul(l.up,d.up,hidden);
            }
            activate_quantize<<<n*(ff/256),32,0,s>>>(d.g.data(),d.up.data(),d.packed.data(),d.error.data());
#else
            d.mul(l.gate,d.g,hidden);
            d.mul(l.up,d.up,hidden);
            activate<<<n*ff/256,256,0,s>>>(d.g.data(),d.up.data());
            d.pack_row(d.g);
#endif
            d.mul(l.down,d.branch,ff);
            conv(d.branch,l.ffn_base,d.work,1);
            add_branch<<<n*hidden/256,256,0,s>>>(d.x.data(),d.work.data());
        }
        d.norm(d.x,d.work,final.get());
        bf(selector_gate,d.work,projected);
        d.pack_row(d.work);
        d.mul(target.output,d.output,hidden);
        DraftTop rows[block_size];
        bool compact=false;
        Row gate(n*rank);
        int failed=0;
        if(!reference) {
            draft_top<1024><<<dim3(1024,n),32,0,s>>>(d.output.data(),tiles.data());
            check(hipGetLastError());
            draft_top<32><<<dim3(32,n),32,0,s>>>(tiles.data(),merged.data());
            check(hipGetLastError());
            draft_top<1><<<dim3(1,n),32,0,s>>>(merged.data(),tiles.data());
            check(hipGetLastError());
            DraftKey keys[block_size*retained];
            check(hipMemcpyAsync(keys,tiles.data(),n*retained*sizeof(DraftKey),hipMemcpyDeviceToHost,s));
            check(hipMemcpyAsync(gate.data(),projected.data(),n*rank*sizeof(float),hipMemcpyDeviceToHost,s));
            check(hipMemcpyAsync(&failed,d.error.data(),sizeof(int),hipMemcpyDeviceToHost,s));
            d.stream.sync();
            d.inputs_pending=false;
            compact=unpack_top(keys,n,rows);
        } else {
            gate=d.read(projected,n*rank);
            failed=d.read_error();
        }
        Row logits=compact?Row{}:d.read(d.output,n*vocab);
        require(!failed && std::all_of(logits.begin(),logits.end(),[](float y){return std::isfinite(y);}),"Glimmer draft values");
        if(compact) return selector.propose(anchor,n,rows,gate);
        Row audit;
        auto input=selector.propose(anchor,logits,gate,reference?&audit:nullptr);
        if(reference) {
            compare(*reference,logits,"draft logits");
            compare(*reference,audit,"lattice");
            require(input==selector.propose(anchor,logits,gate),"Glimmer selector path");
        }
        return input;
    }
};
}
