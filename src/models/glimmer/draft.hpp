#pragma once
#include "verify.hpp"

namespace engine::glimmer {
constexpr int rank=256, candidates=16, mask_token=201818, features=hidden*tap_count;
constexpr int groups=hidden/16, coefficients=4*groups, draft_kv=8*dim;

#ifdef __HIPCC__
__host__ __device__
#endif
inline float expand(uint16_t v) {
    uint32_t bits=uint32_t(v)<<16;
    float f;
    __builtin_memcpy(&f,&bits,4);
    return f;
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline uint16_t round_bf(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits,&f,4);
    return (bits+0x7fffu+((bits>>16)&1u))>>16;
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline float convolve(const float *x,const float *base,const float *dynamic,int t,int j,int side,int slot_w=0) {
    base+=side*2*hidden+j;
    dynamic+=t*coefficients+side*2*groups+j/16;
    const bool has_prev=slot_w>0 ? ((t%slot_w)!=0) : (t!=0);
    const float a=(base[0]+dynamic[0])*x[t*hidden+j];
    const float b=(base[hidden]+dynamic[groups])*(has_prev?x[(t-1)*hidden+j]:0.f);
    return a+b;
}

// The pinned projections have at most 8192 distinct BF16 bit patterns.
// Append a zero word so the final cross-word read is always in bounds.
constexpr unsigned bf_bits=13, bf_codes=1u<<bf_bits;
inline std::vector<uint32_t> pack_bf(const std::vector<uint16_t> &w) {
    require(!w.empty() && w.size()<=size_t(coefficients*hidden),"Glimmer BF16 size");
    std::vector<uint32_t> out(bf_codes+(w.size()*bf_bits+31)/32+1);
    std::vector<unsigned> code(65536,bf_codes);
    unsigned count=0;
    for(unsigned i=0;i<w.size();++i) {
        auto &id=code[w[i]];
        if(id==bf_codes) {
            require(count<bf_codes,"Glimmer BF16 alphabet");
            out[count]=w[i];
            id=count++;
        }
        const unsigned bit=i*bf_bits, j=bf_codes+bit/32;
        const uint64_t pair=uint64_t(id)<<(bit%32);
        out[j]|=uint32_t(pair);
        out[j+1]|=uint32_t(pair>>32);
    }
    return out;
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline uint16_t read_bf(const uint32_t *w,unsigned i) {
    const unsigned bit=i*bf_bits, j=bf_codes+bit/32;
    const uint64_t pair=uint64_t(w[j+1])<<32 | w[j];
    return uint16_t(w[(pair>>(bit%32))&(bf_codes-1)]);
}

using DraftKey=unsigned long long;
constexpr int retained=candidates+1;

// Preserve signed zero bits and subnormals. Nonfinite values outrank every
// finite score, forcing a full read even for an unused anchor or a low -inf.
#ifdef __HIPCC__
__host__ __device__
#endif
inline DraftKey draft_key(float score,int id) {
    uint32_t bits;
    __builtin_memcpy(&bits,&score,4);
    uint32_t key=bits>>31 ? ~bits : bits^0x80000000u;
    if((bits&0x7fffffffu)>=0x7f800000u) key=~0u;
    return (DraftKey(key)<<32)|unsigned(id);
}

struct DraftTop {
    int ids[candidates];
    float scores[candidates];
};

inline bool unpack_top(const DraftKey *keys,int n,DraftTop *rows) {
    for(int t=0;t<n;++t) {
        float last=INFINITY;
        for(int k=0;k<retained;++k) {
            DraftKey pair=keys[t*retained+k];
            uint32_t id=uint32_t(pair),key=pair>>32;
            uint32_t bits=key>>31 ? key^0x80000000u : ~key;
            float score;
            __builtin_memcpy(&score,&bits,4);
            if(id>=vocab || !std::isfinite(score) || (t && !(last>score))) return false;
            for(int j=0;j<k;++j) if(rows[t].ids[j]==int(id)) return false;
            last=score;
            if(k<candidates) {
                rows[t].ids[k]=int(id);
                rows[t].scores[k]=score;
            }
        }
    }
    return true;
}

class Selector {
    std::vector<uint16_t> prev,next;
public:
    explicit Selector(Source &src):
        prev(src.read<uint16_t>("selector_predecessor",vocab*rank)),
        next(src.read<uint16_t>("selector_successor",vocab*rank)) {}

    // Rank candidates by raw output logits. Only the chosen predecessor is
    // needed for greedy proposals. The audit additionally emits the full lattice.
    std::vector<int> propose(int anchor,const Row &scores,const Row &gate,Row *audit=nullptr) const {
        int n=scores.size()/vocab;
        require(anchor>=0 && anchor<vocab && n>=2 && n<=block_size && scores.size()==size_t(n*vocab) &&
                gate.size()==size_t(n*rank),"Glimmer selector");
        std::vector<int> ids(vocab);
        DraftTop rows[block_size];
        for(int t=1;t<n;++t) {
            const float *logits=scores.data()+t*vocab;
            std::iota(ids.begin(),ids.end(),0);
            std::partial_sort(ids.begin(),ids.begin()+candidates,ids.end(),[&](int a,int b){return logits[a]>logits[b];});
            for(int k=0;k<candidates;++k) {
                rows[t].ids[k]=ids[k];
                rows[t].scores[k]=logits[ids[k]];
            }
        }
        return propose(anchor,n,rows,gate,audit);
    }

    std::vector<int> propose(int anchor,int n,const DraftTop *rows,const Row &gate,Row *audit=nullptr) const {
        require(anchor>=0 && anchor<vocab && n>=2 && n<=block_size && gate.size()==size_t(n*rank),"Glimmer selector");
        std::vector<int> input{anchor};
        std::array<int,candidates> predecessors;
        predecessors.fill(anchor);
        int selected=0;
        for(int t=1;t<n;++t) {
            auto top=rows[t];
            auto &ids=top.ids;
            // Match the generic GGML top-k permutation, including tied transitions.
            std::swap(ids[0],ids[1]);
            std::swap(top.scores[0],top.scores[1]);
            if(audit) audit->insert(audit->end(),ids,ids+candidates);
            int best=-1;
            for(int p=0;p<candidates;++p) {
                if(!audit && p!=selected) continue;
                float cond[rank], row[candidates];
                for(int j=0;j<rank;++j)
                    cond[j]=expand(prev[predecessors[p]*rank+j])*gate[t*rank+j];
                for(int k=0;k<candidates;++k) {
                    double sum=0;
                    for(int j=0;j<rank;++j) sum+=expand(next[ids[k]*rank+j])*cond[j];
                    row[k]=float(sum)+top.scores[k];
                    require(std::isfinite(row[k]),"Glimmer transition");
                }
                if(audit) audit->insert(audit->end(),row,row+candidates);
                if(p==selected) best=std::max_element(row,row+candidates)-row;
            }
            selected=best;
            input.push_back(ids[best]);
            std::copy_n(ids,candidates,predecessors.begin());
        }
        return input;
    }
};
}
