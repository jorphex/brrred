#pragma once
#include "target.hpp"
#include <future>
#include "hip/sample.hpp"

namespace engine::glimmer {
constexpr int block_size=16, tap_count=5, draft_capacity=64;
enum class Projection { all, last, none
#ifdef ENGINE_GLIMMER_LONG
    , leaders, shortlist
#endif
};
#ifdef ENGINE_GLIMMER_LONG
constexpr int target_capacity=262144, prefill_rows=8*block_size;
#else
constexpr int target_capacity=32768, prefill_rows=2*block_size;
#endif
// Retain a window before the last prompt tile even after a full reply.
constexpr int window=2048, chat_limit=128, ring_size=window+prefill_rows+chat_limit;
constexpr bool draft_block_needed([[maybe_unused]] int remaining) {
#ifdef ENGINE_GLIMMER_LONG
    return remaining<ring_size;
#else
    return true;
#endif
}
constexpr bool wide_prompt(size_t n) {
    return n<=prefill_rows && (n==2*block_size || n==4*block_size || n==8*block_size);
}
// A record holds unnormalized context, peak and denominator, padded to 16 bytes.
constexpr int flash_chunk=256, flash_record=132;
#ifdef ENGINE_GLIMMER_LONG
constexpr int full_keys=4*flash_chunk, output_rows=block_size;
constexpr bool forward_shape(int width,int capacity,Projection projection,int layers) {
    if(width<1 || (width>block_size && !(capacity==target_capacity && wide_prompt(width)))) return false;
    if(projection==Projection::none || projection==Projection::last) return true;
    if(projection==Projection::shortlist || projection==Projection::leaders) return width<=8 && layers==52;
    return projection==Projection::all;
}
constexpr int flash_stride(int capacity,int width) {
    // Only width 128 combines complete 1024-key groups with a masked tail.
    // Allow four extra records when the masked tail straddles a group.
    if(width==prefill_rows) return flash_record*(capacity/full_keys+full_keys/flash_chunk);
    return flash_record*((capacity+flash_chunk-1)/flash_chunk);
}
constexpr int attention_size(int capacity) {
    const int rows=capacity==draft_capacity ? block_size : prefill_rows;
    return rows*heads*flash_stride(capacity,rows);
}
// A 64-row remainder still uses 256-key chunks. Reuse scratch in two
// passes instead of changing the order of the softmax reduction.
constexpr int flash_rows(int width,int capacity) {
    return width*heads*flash_stride(capacity,width)>attention_size(capacity) ? width/2 : width;
}
constexpr int draft_flash_stride(int capacity) {
    return flash_stride(std::min(capacity,ring_size),block_size);
}
static_assert(block_size*heads*draft_flash_stride(target_capacity)<=attention_size(target_capacity));
static_assert(block_size*heads*draft_flash_stride(draft_capacity)<=attention_size(draft_capacity));
#else
constexpr int output_rows=prefill_rows;
constexpr int attention_size(int capacity) {return prefill_rows*heads*capacity;}
#endif

constexpr int cache_rows(int layers,int capacity) {
    const int full=layers/4;
    return full*capacity+(layers-full)*std::min(capacity,ring_size);
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline int cache_slot(int pos,bool sliding) {
    return sliding ? pos%ring_size : pos;
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline int contiguous_rows(int slot,int n,bool sliding) {
    return sliding && slot+n>ring_size ? ring_size-slot : n;
}

// Adjacent score lanes consume adjacent four-float slices of target keys.
static_assert(target_capacity%16==0 && ring_size%16==0 && draft_capacity%16==0);
#ifdef __HIPCC__
__host__ __device__
#endif
constexpr int key_offset(int slot,int j) {
    return (slot/16)*16*kv+(j/4)*64+(slot%16)*4+j%4;
}

constexpr std::array<int,tap_count> tap_layers{2,14,26,38,50};

#ifdef __HIPCC__
__host__ __device__
#endif
inline int visible(int end,bool sliding) {
    return sliding && end>window ? window : end;
}

// An uncommitted suffix lives beyond the visible prefix. The next batch writes
// all its K/V rows before attention, so rejection needs no copies.
class Prefix {
    int committed=0, pending=0;
public:
    int size() const {return committed;}
    void begin(int n,int capacity) {
        const bool wide=capacity==target_capacity && wide_prompt(n);
        require(!pending && n>0 && (n<=block_size || wide) && committed<=capacity-n,"Glimmer batch bounds");
        pending=n;
    }
    void commit(int n) {
        require(pending && n>=0 && n<=pending,"Glimmer commit");
        committed+=n;
        pending=0;
    }
    void rewind(int n) {
        require(!pending && n>=0 && n<=committed,"Glimmer target rewind");
        committed=n;
    }
#ifdef ENGINE_GLIMMER_LONG
    void restore(int n) {
        require(!pending && n>0 && n<target_capacity && n%prefill_rows==0,"Glimmer target restore");
        committed=n;
    }
#endif
    void reset() {committed=pending=0;}
};

constexpr int max_top_k=64;
struct Candidates {
    int ids[max_top_k];
    float logits[max_top_k];
};

inline float softcap(float x) {return 20.f*std::tanh((x*0.1961161345243454f)*.05f);}

#ifdef ENGINE_GLIMMER_LONG
constexpr int leader_tile=256, leader_count=(vocab+leader_tile-1)/leader_tile;
static_assert(leader_count*3<=hidden && vocab%leader_tile>=64);

// The pinned host softcap is monotone over finite FP32 inputs. A tie
// after capping needs the full row to preserve first-token ordering.
inline bool greedy_winners(const float *records,int rows,std::vector<int> &ids) {
    ids.clear();
    for(int t=0;t<rows;++t) {
        float hi=-INFINITY,lo=-INFINITY;
        int id=-1;
        for(int j=0;j<leader_count;++j,records+=3) {
            const float a=records[0],b=records[1],index=records[2];
            require(std::isfinite(a) && std::isfinite(b) && a>=b && index>=j*leader_tile &&
                    index<std::min(vocab,(j+1)*leader_tile) && int(index)==index,"Glimmer leaders");
            if(a>hi) {lo=std::max(hi,b);hi=a;id=int(index);}
            else lo=std::max(lo,a);
        }
        if(!(softcap(hi)>softcap(lo))) {ids.clear();return false;}
        ids.push_back(id);
    }
    return true;
}

constexpr int sample_stride=7*leader_count;
static_assert(sample_stride<=hidden && leader_tile%32==0 && vocab/leader_count>=4);

inline bool sample_candidates(const float *records,std::mt19937 &rng,swift::Sampling settings,int k,int &token) {
    require(k>=1 && k<=max_top_k,"Glimmer top-k");
    struct Pick {float raw; int id;};
    Pick picks[3*leader_count];
    float bound=-INFINITY;
    for(int j=0;j<leader_count;++j,records+=7) {
        for(int i=0;i<3;++i) {
            const float x=records[2*i],id=records[2*i+1];
            require(std::isfinite(x) && x>=records[2*i+2] && id>=0 && id<vocab &&
                    int(id)==id && int(id)%leader_count==j,"Glimmer sample candidate");
            picks[3*j+i]={x,int(id)};
        }
        require(std::isfinite(records[6]) && records[1]!=records[3] && records[1]!=records[5] &&
                records[3]!=records[5],"Glimmer sample tile");
        bound=std::max(bound,records[6]);
    }
    std::partial_sort(picks,picks+k+1,picks+3*leader_count,
                      [](Pick a,Pick b){return a.raw>b.raw;});
    // The largest fourth score bounds every omitted logit. Replay the
    // original heap on any capped tie through the cutoff, before drawing.
    float next=softcap(std::max(bound,picks[k].raw));
    Candidates top;
    for(int i=k-1;i>=0;--i) {
        const float score=softcap(picks[i].raw);
        if(!(score>next)) return false;
        top.ids[i]=picks[i].id;
        top.logits[i]=score;
        next=score;
    }
    token=swift::sample_prefix(top,k,rng,settings);
    return true;
}
#endif

inline void cap(float *row) {
    auto part=[row](int j) {
        for(int i=j*vocab/4;i<(j+1)*vocab/4;++i)
            row[i]=softcap(row[i]);
    };
    std::array<std::future<void>,3> jobs;
    for(int i=0;i<3;++i) jobs[i]=std::async(std::launch::async,part,i);
    part(3);
    for(auto &job:jobs) job.get();
}

inline int draw(const float *scores,std::mt19937 *rng,swift::Sampling settings={},int k=20) {
    if(!rng) return std::max_element(scores,scores+vocab)-scores;
    require(k>=1 && k<=max_top_k,"Glimmer top-k");
    std::vector<int> ids(vocab);
    std::iota(ids.begin(),ids.end(),0);
    std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),
                      [&](int a,int b){return scores[a]>scores[b];});
    Candidates top;
    for(int i=0;i<k;++i) {
        top.ids[i]=ids[i];
        top.logits[i]=scores[ids[i]];
    }
    return swift::sample_prefix(top,k,*rng,settings);
}

// Input row zero is the anchor. Each consumed target draw commits one
// input row, including the draw that supplies a correction or a bonus.
template<class Draw,class Stop>
std::vector<int> accept(const std::vector<int> &input,int remaining,Draw next,Stop stop) {
    require(!input.empty() && input.size()<=block_size && remaining>0,"Glimmer proposals");
    std::vector<int> result;
    for(int i=0;i<int(input.size()) && i<remaining;++i) {
        int id=next(i);
        result.push_back(id);
        if(stop(id) || i+1==int(input.size()) || input[i+1]!=id) break;
    }
    return result;
}
}
