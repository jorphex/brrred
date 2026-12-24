#pragma once
#include "core/frames.hpp"
#include "hip/draft.hpp"
#include "hip/sample.hpp"
#include <charconv>

namespace engine::swift::production {
using frames::require;

// Local wire format after 'S': <IIqffIf, then count uint32 prompt IDs.
struct Header {
    uint32_t count,limit;
    int64_t seed;
    float temperature,top_p;
    uint32_t depth;
    float presence;
};
static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__ && sizeof(Header)==32 &&
              sizeof(float)==4 && sizeof(int)==4 && tokens==7 && top_k==20);
constexpr size_t max_size=1+sizeof(Header)+4*(Context::fast-1);

inline int reply_limit(const char *value) {
    if(!value) return 16384;
    int limit=0;
    const auto end=value+std::strlen(value);
    const auto result=std::from_chars(value,end,limit);
    require(result.ec==std::errc{} && result.ptr==end && limit>0 && limit<Context::fast,
            "Swift production reply ceiling");
    return limit;
}

inline Request parse_request(std::string_view body,int maximum) {
    Header h;
    require(body.size()>=1+sizeof(h) && body.front()=='S',"Swift request header");
    std::memcpy(&h,body.data()+1,sizeof(h));
    body.remove_prefix(1+sizeof(h));
    require(maximum>0 && maximum<Context::fast && h.limit && h.limit<=uint32_t(maximum) &&
            h.count && h.count<=Context::fast-h.limit && body.size()==4*h.count,"Swift request size");
    require(h.depth==tokens-1 && h.seed>=-1 && h.seed<=UINT32_MAX &&
            h.temperature>=.01f && h.temperature<=2 && h.top_p>=.001f && h.top_p<=1 &&
            h.presence>=0 && h.presence<=2 &&
            (h.seed>=0 || (h.temperature==1 && h.top_p==.95f && !h.presence)),"Swift sampling");
    Request r{{},int(h.limit),h.seed,{h.temperature,h.top_p,h.presence}};
    r.prompt.resize(h.count);
    std::memcpy(r.prompt.data(),body.data(),body.size());
    for(int id:r.prompt) require(id>=0 && id<vocab,"Swift prompt ID");
    return r;
}

inline std::string record(char tag,uint32_t width) {
    std::string body(1,tag);
    body.append(reinterpret_cast<const char *>(&width),sizeof(width));
    return body;
}

template<class Target,class Draft,class Check>
void serve(int fd,int maximum,Target &target,Draft &draft,Check check) {
    using Clock=std::chrono::steady_clock;
    auto quiet=[&] {
        check();
        pollfd in{fd,POLLIN,0};
        require(poll(&in,1,0)==0,"Swift premature command");
    };
    auto respond=[&](std::string_view body) {
        quiet();
        frames::send_frame(fd,body,max_size);
    };
    auto ignore=[](const auto &,const auto &,int){};
    std::vector<float> scores(vocab);
    std::vector<int> saved;
    while(true) {
        pollfd in{fd,POLLIN,0};
        int n;
        do {
            check();
            n=poll(&in,1,100);
        } while(!n);
        require(n>0 && (in.revents&POLLIN),"Swift production control");
        const auto body=frames::recv_frame(fd,max_size);
        check();
        if(body=="Q") return;
        auto r=parse_request(body,maximum);
        const int prompt=r.prompt.size();
        const int keep=saved.size()<r.prompt.size() && std::equal(saved.begin(),saved.end(),r.prompt.begin())
                       ? int(saved.size()) : 0;
        respond(record('K',keep));

        int pos=keep,boundary=keep,emitted=0,anchor=-1;
        bool active=r.limit>2,cancelled=false;
        Sampler sampler{r.sampling,{}};
        for(int id:r.prompt) sampler.accept(id);
        std::mt19937 rng(r.seed),expected(r.seed);
        while(emitted<r.limit && !end_token(anchor)) {
            const auto command=frames::recv_frame(fd,1);
            quiet();
            if(command=="C") {
                target.output_stream().sync();
                cancelled=true;
                break;
            }
            require(command=="G","Swift production release");
            const auto start=Clock::now();
            int ids[tokens],count=0;
            auto draw=[&](int row) {
                Fallback fallback;
                anchor=target.pick(r.seed<0 ? nullptr : &rng,fallback,scores,sampler,row);
                sampler.accept(anchor);
                ids[count++]=anchor;
            };
            const bool prefill=pos<prompt;
            const int remaining=r.limit-emitted;
            // End each nonfinal admission on the original 7 + 14*k prefill grid.
            const int width=prefill ? std::min(prompt-pos,pos ? 448 : 441) : std::min(tokens,remaining);
            if(prefill) {
                if(pos==keep) {
                    if(keep) {
                        target.restore_checkpoint(keep);
                        draft.block.rewind(keep);
                    } else {
                        target.reset();
                        draft.block.reset();
                    }
                }
                const int end=pos+width;
                while(pos<end) {
                    const int rows=target.context.prompt_width(pos,end-pos);
                    target.consume(r.prompt.data()+pos,rows,ignore);
                    // DFlash2 uses a 2048-token sliding window; skip earlier prompt blocks
                    // while retaining enough margin before the saved checkpoint boundary.
                    if(prompt-(pos+rows)>2560) draft.block.skip(rows);
                    else if(active || end<prompt) draft.inject(rows);
                    pos+=rows;
                }
                if(pos==prompt) {
                    target.project();
                    draw(0);
                } else if(prompt-pos<=448) {
                    target.save_checkpoint();
                    boundary=pos;
                }
            } else {
                if(active && width>1) {
                    try {
                        draft.propose(anchor,width|1);
                    } catch(const DraftTie &) {
                        active=false;
                    }
                }
                if(active && width>1) {
                    target.consume(draft.path.ids,width,ignore);
                    target.project_batch();
                    do {
                        draw(count);
                    } while(count<width && !end_token(anchor) && anchor==draft.path.ids[count]);
                    target.retain(count);
                    if(!end_token(anchor) && remaining-count>1) {
                        draft.inject(count);
                        target.output_stream().sync();
                    }
                } else {
                    target.consume(&anchor,1,ignore);
                    target.project();
                    draw(0);
                }
            }
            const uint64_t ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            if(r.seed>=0) expected.discard(2*count);
            require(rng==expected,"Swift sampler position");
            auto reply=record(prefill?'P':'D',width);
            reply.append(reinterpret_cast<const char *>(&ns),sizeof(ns));
            reply.append(reinterpret_cast<const char *>(ids),4*count);
            emitted+=count;
            respond(reply);
        }
        if(cancelled) saved.clear();
        else {
            // Only nonfinal prompt boundaries have a canonical 14-row tail.
            r.prompt.resize(boundary);
            saved=std::move(r.prompt);
        }
        respond(cancelled?"C":"F");
    }
}
}
