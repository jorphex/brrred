#pragma once
#include "core/frames.hpp"
#include "request.hpp"
#include <cstring>

namespace engine::glimmer {
namespace frame {
// The local wire format is little-endian <IIqffII after the tag.
struct Header {
    uint32_t count,limit;
    int64_t seed;
    float temperature,top_p;
    uint32_t depth,top_k;
};
static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__ && sizeof(Header)==32 &&
              sizeof(float)==4 && sizeof(int)==4);
constexpr size_t max_size=1+sizeof(Header)+4*chat_prompt;
}

inline std::string recv_frame(int fd) {
    return frames::recv_frame(fd,frame::max_size);
}

inline void send_frame(int fd,std::string_view body) {
    frames::send_frame(fd,body,frame::max_size);
}

inline Request parse_request(std::string_view body,int max_reply=16384) {
    frame::Header h;
    require(body.size()>=1+sizeof(h) && body.front()=='R',"Glimmer request header");
    std::memcpy(&h,body.data()+1,sizeof(h));
    body.remove_prefix(1+sizeof(h));
    require(max_reply>0 && max_reply<target_capacity && h.limit && h.limit<=uint32_t(max_reply) &&
            h.count && h.count<=target_capacity-h.limit && body.size()==4*h.count,"Glimmer request size");
    const uint32_t depth=h.depth&0xFFFFu, n_lp=h.depth>>16;
    const bool valid_depth=n_lp ? depth==0 : (h.seed<0 ? depth==7 : depth>=4 && depth<=7);
    require(h.seed>=-1 && h.seed<UINT32_MAX && n_lp<=21 && valid_depth &&
            h.temperature>=.01f && h.temperature<=2 && h.top_p>=.001f && h.top_p<=1 &&
            (h.seed<0 ? h.temperature==1 && h.top_p==.95f && h.top_k==20 :
                        h.top_k>=1 && h.top_k<=max_top_k),"Glimmer sampling");
    Request r;
    r.limit=h.limit;
    r.seed=h.seed;
    r.sampling={h.temperature,h.top_p};
    r.depth=int(depth);
    r.top_k=h.top_k;
    r.n_logprobs=int(n_lp);
    r.tokens.resize(h.count);
    std::memcpy(r.tokens.data(),body.data(),body.size());
    for(int id:r.tokens) require(id>=0 && id<vocab,"Glimmer token ID");
    return r;
}
}
