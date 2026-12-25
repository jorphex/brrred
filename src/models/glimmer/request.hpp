#pragma once
#include "verify.hpp"
#include <istream>

namespace engine::glimmer {
struct Request {
    std::vector<int> tokens;
    int limit=0;
    int64_t seed=-1;
    swift::Sampling sampling;
    int depth=0,top_k=20,n_logprobs=0;
};

constexpr int chat_prompt=target_capacity-1, chat_draws=8;
constexpr int chat_gates=(chat_prompt+block_size-1)/block_size+(chat_limit-1)/chat_draws;

inline int round_width(const Request &r,int emitted,bool chat) {
    int n=std::min(r.limit-emitted,r.depth+1);
    return chat?std::min(n,chat_draws-emitted%chat_draws):n;
}

inline bool chat_stop(int id) {return id==200001 || id==200008;}
inline bool stop_token(int id) {return chat_stop(id) || id==200007;}

inline int prompt_width(int remaining,bool paired) {
    if(paired) for(int n=prefill_rows;n>block_size;n/=2)
        if(remaining>=n) return n;
    return std::min(block_size,remaining);
}

// Only split complete cold tiles. The primary always replays the final tile for logits.
constexpr int mirror_end(int prompt,int cached) {
    return !cached && prompt>=window ? (prompt-1)/prefill_rows*prefill_rows : 0;
}

inline int reusable_prompt(const Request &previous,const Request &current,bool paired) {
    const int old=previous.tokens.size(), prompt=current.tokens.size();
    int pos=0;
    while(pos<old && pos<prompt) {
        const int n=prompt_width(old-pos,paired);
        // The draft consumes nonfinal blocks. Always replay the last block for fresh logits.
        if(pos+n>=old || pos+n>=prompt || n!=prompt_width(prompt-pos,paired)) break;
        if(!std::equal(previous.tokens.begin()+pos,previous.tokens.begin()+pos+n,current.tokens.begin()+pos)) break;
        pos+=n;
    }
    // After wrap, a shrinking history could expose rows overwritten several turns ago.
    if(old>window && (prompt<old || old-pos>prefill_rows)) return 0;
    return pos;
}

inline std::vector<Request> requests(std::istream &in,bool draft,bool chat=false,bool paired=false) {
#ifdef ENGINE_GLIMMER_LONG
    require(draft && chat && paired,"Glimmer long requires draft chat");
#endif
    if(paired) {
        std::string profile;
        require(chat && (in>>profile) && profile==(prefill_rows==128?"chat128-v1":"chat32-v1"),"Glimmer chat profile");
    }
    int n,gates;
    require((in>>n>>gates) && n>=1 && (chat ? n==1 : n<=12) &&
            gates>=n && gates<=(chat?chat_gates:12),"Glimmer batch");
    std::vector<Request> batch(n);
    for(auto &r:batch) {
        int size;
        auto &s=r.sampling;
        require((in>>size>>r.limit>>r.seed>>s.temperature>>s.top_p>>r.depth>>r.top_k) &&
                r.limit>=1 && r.limit<=(chat?chat_limit:9) && r.seed>=-1 && r.seed<UINT32_MAX &&
                s.temperature>=.01f && s.temperature<=2 && s.top_p>=.001f && s.top_p<=1 &&
                (r.top_k==20 || r.top_k==64) &&
                (r.seed>=0 || (s.temperature==1 && s.top_p==.95f && r.top_k==20)) &&
#ifdef ENGINE_GLIMMER_LONG
                (r.depth==4 || (r.seed<0 && r.depth==7)) &&
#else
                (chat ? r.depth==(draft?4:0) : r.depth==0 || (draft && (r.depth==4 || r.depth==6))) &&
#endif
                size>=1 && size<=(chat?chat_prompt:192) &&
                (chat ? size+r.limit<=target_capacity : size+r.limit-1<=(draft?draft_capacity:target_capacity)),"Glimmer request");
        r.tokens.resize(size);
        for(int &id:r.tokens) require((in>>id) && id>=0 && id<vocab,"Glimmer token ID");
        for(int left=size;left;left-=prompt_width(left,paired)) --gates;
        if(chat) gates-=(r.limit-1)/chat_draws;
    }
    require(!gates && (in>>std::ws).eof() && !in.bad(),"Glimmer release count or extra data");
    return batch;
}
}
