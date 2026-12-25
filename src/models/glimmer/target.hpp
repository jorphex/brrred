#pragma once
#include "q4.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <type_traits>

namespace engine::glimmer {
using Row = std::vector<float>;
constexpr int hidden=6656, vocab=202048, heads=32, dim=128, kv=2*dim, ff=19968;

inline void require(bool pass, const char *message) {
    if (!pass) throw std::runtime_error(message);
}

// Offsets come from the verified GGUF directory. Read one matrix at a time for device upload.
class Source {
    std::ifstream file, index;
    size_t bytes=0;
public:
    int count=0;
    Source(const char *path, const char *directory,bool draft=false) :
        file(path,std::ios::binary|std::ios::ate), index(directory) {
        require((index>>count>>bytes) && (draft ? (count==5 && bytes==1883980192ULL) :
                (count==4 && bytes==2615290976ULL) ||
                (count==52 && bytes==15686273440ULL)) && file.tellg()==std::streamoff(bytes),"Glimmer model");
    }
    std::pair<size_t, size_t> locate(const std::string &key, size_t expected_bytes) {
        std::string name;
        size_t offset, size;
        require((index>>name>>offset>>size) && name==key && size==expected_bytes &&
                offset%32==0 && size<=bytes && offset<=bytes-size,"Glimmer directory");
        return {offset, size};
    }
    size_t file_bytes() const { return bytes; }
    template<class T> std::vector<T> read(const std::string &key, size_t n) {
        auto [offset, size] = locate(key, n*sizeof(T));
        std::vector<T> data(n);
        require(file.seekg(offset) && file.read(reinterpret_cast<char *>(data.data()),size),"Glimmer tensor");
        return data;
    }
    void finish() {
        index>>std::ws;
        require(index.eof() && !index.bad(),"Glimmer extra tensors");
    }
};

// f78cebff8 x86 SSE2 exponential used for SiLU and groups of four softmax terms.
// Keep all arithmetic separately rounded.
#ifdef __HIPCC__
__host__ __device__
#endif
inline float vector_exp(float x) {
    if (x < -140) return 0;
    if (x > 140) return INFINITY;
    const float n=(x*0x1.715476p0f+0x1.8p23f)-0x1.8p23f;
    const float b=(x-n*0x1.62e4p-1f)-n*0x1.7f7d1cp-20f, u=b*b;
    const float p=(0x1.0e4020p-7f*b+0x1.573e2ep-5f)*u+(0x1.555e66p-3f*b+0x1.fffdb6p-2f);
    return ldexpf((p*u+0x1.ffffecp-1f*b)+1.f,int(n));
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline float softmax_group(float *scores,int n,int i,float peak) {
    float terms[4]{};
    for(int j=0;j<4;++j) if(i+j>=0 && i+j<n)
        terms[j]=scores[i+j]=vector_exp(scores[i+j]-peak);
    return (terms[0]+terms[1])+(terms[2]+terms[3]);
}

inline void softmax(float *scores, int n, int first=0) {
    float peak=-INFINITY;
    for (int i=0;i<n;++i) {
        scores[i]*=0x1.6a09e6p-4f;
        peak=peak<scores[i] ? scores[i] : peak;
    }
    double sum=0;
    // Stock SSE2 groups four keys from position zero, including masked keys.
    for (int i=-(first%4);i<n;i+=4) sum+=softmax_group(scores,n,i,peak);
    const float scale=float(1.0/sum);
    for (int i=0;i<n;++i) scores[i]*=scale;
}


// Reproduce the pinned x86 libm expf used by the sigmoid. Reduce to the
// nearest 1/32-octave, then evaluate the residual with explicit FP64 FMAs.
#ifdef __HIPCC__
__host__ __device__
#endif
inline float gate_exp(float x,const double *powers) {
    if(x>89.f) return INFINITY;
    if(x<-105.f) return 0.f;
    if(x!=x) return x;
    constexpr double inv=0x1.71547652b82fep+5, bias=0x1.8p52;
    const double k=__builtin_fma(double(x),inv,bias)-bias;
    const double r=__builtin_fma(double(x),inv,-k);
    const double a=__builtin_fma(0x1.c6af84b912394p-20,r,0x1.ebfce50fac4f3p-13);
    const double b=__builtin_fma(0x1.62e42ff0c52d6p-6,r,1.);
    const int n=int(k), slot=unsigned(n)&31;
    return float(__builtin_fma(a,r*r,b)*ldexp(powers[slot],(n-slot)/32));
}

inline void rotate(Row &v,int pos) {
    float theta=float(pos);
    for (int j=0;j<dim;j+=2) {
        const float c=std::cos(theta), s=std::sin(theta);
        for (int i=j;i<int(v.size());i+=dim) {
            float a=v[i], b=v[i+1];
            v[i]=a*c-b*s;
            v[i+1]=a*s+b*c;
        }
        theta*=std::pow(500000.f,-2.f/dim);
    }
}

template<class Backend, class Gamma=Row> class Parameters {
protected:
    using Matrix=typename Backend::Matrix;
    struct Layer {
        Gamma pre,qnorm,knorm,post,pre_ff,post_ff;
        Matrix q,k,v,gate,o,ff_gate,up,down;
    };
    Backend &op;
    std::vector<Q4> embeddings;
    std::vector<Layer> layers;
    Gamma final_norm;
    Matrix output;
    int pos=0;
public:
    Parameters(Backend &backend,Source &src) : op(backend) {
        auto store=[&](Row row) {
            if constexpr (std::is_same_v<Gamma,Row>) return row;
            else return op.upload(row);
        };
        auto matrix=[&](const std::string &name,int rows,int cols) {
            auto w=src.read<Q4>(name,rows*(cols/256));
            if constexpr (std::is_same_v<Gamma,Row>) return op.upload(std::move(w));
            else return op.upload(w,cols);
        };
        embeddings=src.read<Q4>("token_embd",vocab*(hidden/256));
        for (int i=0;i<src.count;++i) {
            const std::string prefix="blk."+std::to_string(i)+".";
            auto norm=[&](const char *name,int n=hidden){return store(src.read<float>(prefix+name,n));};
            auto mat=[&](const char *name,int rows,int cols=hidden) {
                return matrix(prefix+name,rows,cols);
            };
            layers.push_back({norm("attn_norm"),norm("attn_q_norm",dim),norm("attn_k_norm",dim),
                              norm("post_attention_norm"),norm("ffn_norm"),norm("post_ffw_norm"),
                              mat("attn_q",heads*dim),mat("attn_k",kv),mat("attn_v",kv),
                              mat("attn_gate",heads*dim),mat("attn_output",hidden,heads*dim),
                              mat("ffn_gate",ff),mat("ffn_up",ff),mat("ffn_down",hidden,ff)});
        }
        final_norm=store(src.read<float>("output_norm",hidden));
        output=matrix("output",vocab,hidden);
        src.finish();
    }
    // Every layer overwrites the next row before reading its visible prefix.
    void reset() { pos=0; }

};

template<class Backend> class Target : public Parameters<Backend> {
    using Base=Parameters<Backend>;
    using Base::op, Base::pos, Base::embeddings, Base::layers, Base::final_norm, Base::output;
public:
    using Base::Base;
    template<class Inspect> Row step(int token,Inspect inspect) {
        require(token>=0 && token<vocab && pos<op.capacity,"Glimmer bounds");
        Row x(hidden);
        for (int i=0;i<hidden/256;++i)
            unpack(embeddings[token*(hidden/256)+i],x.data()+i*256);
        op.norm(x,Row(hidden,1));
        inspect("embd_norm",-1,x);
        for (int i=0;i<int(layers.size());++i) {
            const auto &l=layers[i];
            Row t=x;
            op.norm(t,l.pre);
            inspect("attn_norm",i,t);
            auto q=op.mul(l.q,t),k=op.mul(l.k,t),v=op.mul(l.v,t);
            inspect("Qcur",i,q);
            op.norm(q,l.qnorm);
            op.norm(k,l.knorm);
            const bool sliding=i%4!=3;
            if (sliding) {rotate(q,pos);rotate(k,pos);}
            inspect("Qcur_rope",i,q);
            inspect("Kcur_rope",i,k);
            auto context=op.attend(q,k,v,i,pos,sliding);
            inspect("attn_out",i,context);
            auto gate=op.mul(l.gate,t);
            for (size_t j=0;j<gate.size();++j) context[j]*=1.f/(1.f+std::exp(-gate[j]));
            inspect("attn_gated",i,context);
            auto branch=op.mul(l.o,context);
            op.norm(branch,l.post,1e-8f);
            for (int j=0;j<hidden;++j) x[j]+=branch[j];
            inspect("ffn_inp",i,x);
            t=x;
            op.norm(t,l.pre_ff);
            auto g=op.mul(l.ff_gate,t),up=op.mul(l.up,t);
            for (int j=0;j<ff;++j) g[j]=(g[j]/(1.f+vector_exp(-g[j])))*up[j];
            inspect("ffn_swiglu",i,g);
            branch=op.mul(l.down,g);
            op.norm(branch,l.post_ff,1e-8f);
            for (int j=0;j<hidden;++j) x[j]+=branch[j];
            inspect("l_out",i,x);
        }
        op.norm(x,final_norm);
        inspect("result_norm",-1,x);
        Row logits=op.mul(output,x);
        for (auto &y:logits) {
            y=20.f*std::tanh((y*0.1961161345243454f)*.05f);
            require(std::isfinite(y),"nonfinite Glimmer score");
        }
        ++pos;
        return logits;
    }
};
}
