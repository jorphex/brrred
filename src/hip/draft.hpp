#pragma once

#include "moe.hpp"
#include "request.hpp"
#include <fstream>
#include <map>
#include <type_traits>

namespace engine::swift {

// The companion stores its tensors contiguously. Validate the complete index
// before submitting the first copy. All draft views borrow one allocation.
struct DraftIndex {
    static constexpr size_t bytes = 420172800;
    struct Entry { size_t offset, size; int kind; };
    std::map<std::string, Entry> entries;

    DraftIndex(std::istream &index, uint64_t length) {
        if (length < bytes) throw std::invalid_argument("DFlash truncated model");
        size_t cursor = 0;
        for (int i=0; i<81; ++i) {
            std::string name;
            uint64_t pos;
            size_t n;
            int kind;
            if (!(index >> name) || !read_number(index,kind) || !read_number(index,pos) ||
                !read_number(index,n) || pos != length-bytes+cursor || n==0 || n%32 || n>bytes-cursor ||
                !entries.emplace(name,Entry{cursor,n,kind}).second)
                throw std::invalid_argument("DFlash index " + name);
            cursor+=n;
        }
        index >> std::ws;
        if (cursor!=bytes || !index.eof() || index.bad()) throw std::invalid_argument("DFlash extent");
    }

    template<class T>
    const T *view(const unsigned char *data, const std::string &name, size_t elements) const {
        const auto &e=entries.at(name);
        if (e.kind!=(std::is_same_v<T,float> ? 0 : 8) || e.size!=sizeof(T)*elements)
            throw std::invalid_argument("DFlash tensor " + name);
        return reinterpret_cast<const T *>(data+e.offset);
    }
};

struct DraftView {
    struct Block {
        const float *attn_norm, *ffn_norm, *qn, *kn, *attn_base, *ffn_base;
        const Weight *attn_proj, *ffn_proj, *q, *k, *v, *out, *gate, *up, *down;
    } layers[5];
    const Weight *fc, *selector, *predecessor, *successor;
    const float *encoder_norm, *output_norm;

    DraftView(const DraftIndex &index, const unsigned char *data) {
        auto f=[&](const std::string &name,size_t n){return index.view<float>(data,name,n);};
        auto w=[&](const std::string &name,size_t rows,size_t cols){
            return index.view<Weight>(data,name+".weight",rows*cols/32);
        };
        fc=w("fc",hidden,5*hidden);
        encoder_norm=f("enc.output_norm.weight",hidden);
        output_norm=f("output_norm.weight",hidden);
        selector=w("selector_hidden",256,hidden);
        predecessor=w("selector_predecessor",vocab,256);
        successor=w("selector_successor",vocab,256);
        for (int i=0; i<5; ++i) {
            auto &b=layers[i];
            const auto p="blk."+std::to_string(i)+".";
            b.attn_norm=f(p+"attn_norm.weight",hidden);
            b.ffn_norm=f(p+"ffn_norm.weight",hidden);
            b.qn=f(p+"attn_q_norm.weight",128);
            b.kn=f(p+"attn_k_norm.weight",128);
            b.attn_base=f(p+"attn_conv_base",4*hidden);
            b.ffn_base=f(p+"ffn_conv_base",4*hidden);
            b.attn_proj=w(p+"attn_conv_proj",512,hidden);
            b.ffn_proj=w(p+"ffn_conv_proj",512,hidden);
            b.q=w(p+"attn_q",hidden,hidden);
            b.k=w(p+"attn_k",256,hidden);
            b.v=w(p+"attn_v",256,hidden);
            b.out=w(p+"attn_output",hidden,hidden);
            b.gate=w(p+"ffn_gate",6144,hidden);
            b.up=w(p+"ffn_up",6144,hidden);
            b.down=w(p+"ffn_down",hidden,6144);
        }
    }
};

template<class Copy>
void transfer_draft(std::ifstream &file, Copy copy) {
    file.seekg(-std::streamoff(DraftIndex::bytes),std::ios::end);
    std::vector<unsigned char> chunk(8u<<20);
    for (size_t pos=0; pos<DraftIndex::bytes; pos+=chunk.size()) {
        size_t n=std::min(chunk.size(),DraftIndex::bytes-pos);
        if (!file.read(reinterpret_cast<char *>(chunk.data()),n)) throw std::runtime_error("DFlash read");
        copy(pos,chunk.data(),n);
    }
}

struct DraftTie : std::runtime_error { using std::runtime_error::runtime_error; };

struct DraftRow { int ids[16]; float logits[16]; };

struct DraftPath {
    static constexpr int choices=16;
    DraftRow rows[tokens-1]{};
    float scores[tokens-1][choices][choices]{};
    int ids[tokens]{};

    void walk(int anchor,int width) {
        if (width<2 || width>tokens) throw std::invalid_argument("DFlash path width");
        ids[0]=anchor;
        int prev=0;
        for (int t=0;t<width-1;++t) {
            const auto *row=scores[t][prev];
            int best=int(std::max_element(row,row+choices)-row);
            if (std::count(row,row+choices,row[best])!=1)
                throw DraftTie("DFlash transition tie");
            ids[t+1]=rows[t].ids[best];
            prev=best;
        }
    }
};

#ifdef __HIP__
struct Conditioner {
    hip::Buffer<Activation> packed{tokens*5*hidden/32};
    hip::Buffer<float> projected{tokens*hidden}, output{tokens*hidden};
    void run(const hip::Stream &,const DraftView &,const hip::Buffer<float> &,int);
};

// Speculative rows overwrite the free suffix and never extend it.
class DraftBlock {
    const int capacity, kv_stride;
    hip::Buffer<_Float16> keys, values;
    hip::Buffer<Activation> packed{tokens*6144/32};
    hip::Buffer<float> state{tokens*hidden}, norm{tokens*hidden}, conv{tokens*hidden};
    hip::Buffer<float> dynamic{tokens*512}, q{tokens*hidden}, k{tokens*256}, v{tokens*256};
    hip::Buffer<float> query{tokens*hidden}, context{tokens*hidden}, branch{tokens*hidden};
    hip::Buffer<float> gate{tokens*6144}, up{tokens*6144};
    Selection selection;
    hip::Buffer<DraftRow> candidates{tokens-1};
    hip::Buffer<float> selector_gate{tokens*256}, transitions{(tokens-1)*256};
    std::unique_ptr<hip::Buffer<float>> flash_scratch;
    int prefix=0, ready=0;

    template<int N>
    void predict_rows(const hip::Stream &,const DraftView &,const float *,const hip::Buffer<Weight> &);

    template<int N>
    void append(hipStream_t,const DraftView::Block &,int,int);
public:
    hip::Buffer<float> logits{tokens*vocab};
    explicit DraftBlock(Context c={}) : capacity(c.draft), kv_stride(2*capacity*128),
        keys(5*kv_stride), values(5*kv_stride) {
        if (capacity==Context::fast)
            flash_scratch=std::make_unique<hip::Buffer<float>>(size_t(tokens)*16*16*132);
    }
    void reset() { prefix=ready=0; }
    void rewind(int n) {
        if (n<0 || n>prefix) throw std::logic_error("DFlash checkpoint");
        prefix=n;
        ready=0;
    }
    void skip(int n) {
        if (n<1 || prefix+n>capacity) throw std::invalid_argument("DFlash skip");
        ready=0;
        prefix+=n;
    }
    void inject(const hip::Stream &,const DraftView &,const hip::Buffer<float> &,int);
    void select(const hip::Stream &,const DraftView &,int,DraftPath &);
    void predict(const hip::Stream &,const DraftView &,const float *,const hip::Buffer<Weight> &,int);
};

class DraftWeights {
    hip::Buffer<unsigned char> data{DraftIndex::bytes};
public:
    const DraftView weights;
    const hip::Buffer<unsigned char> &storage() const { return data; }

    DraftWeights(const hip::Stream &s, std::ifstream &file, std::istream &index)
        : weights(DraftIndex(index,file.seekg(0,std::ios::end).tellg()),data.data()) {
        int device;
        hip::check(hipGetDevice(&device));
        if (device!=1) throw std::logic_error("DFlash placement");
        transfer_draft(file,[&](size_t pos,const unsigned char *src,size_t n){
            hip::check(hipMemcpyAsync(data.data()+pos,src,n,hipMemcpyHostToDevice,s.get()));
            s.sync();
        });
    }
};
#endif
} // namespace engine::swift
