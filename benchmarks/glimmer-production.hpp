#pragma once
#include "models/glimmer/frames.hpp"
#include <charconv>
#include <optional>

namespace production {
using namespace engine::glimmer;

inline int reply_limit(const char *value) {
    if(!value) return 16384;
    int limit=0;
    const auto end=value+std::strlen(value);
    const auto result=std::from_chars(value,end,limit);
    require(result.ec==std::errc{} && result.ptr==end && limit>0 && limit<target_capacity,
            "Glimmer production reply ceiling");
    return limit;
}

inline int checkpoint_step(const char *value) {
    if(!value || std::string_view(value)=="0") return 0;
    if(std::string_view(value)=="4096") return 4096;
    if(std::string_view(value)=="8192") return 8192;
    throw std::runtime_error("Glimmer checkpoint interval");
}

inline int cache_slots(const char *value) {
    if(!value) return 1;
    require(value[0]>='1' && value[0]<='4' && !value[1],"Glimmer conversation slots");
    return value[0]-'0';
}

inline int max_concurrent(const char *value) {
    if(!value) return 1;
    require(value[0]>='1' && value[0]<='4' && !value[1],"Glimmer max concurrent slots");
    return value[0]-'0';
}

inline bool cache_generated(const char *value) {
    if(!value) return false;
    require(std::string_view(value)=="1","Glimmer generated cache option");
    return true;
}

inline std::string record(char tag,uint32_t width) {
    std::string body(1,tag);
    body.append(reinterpret_cast<const char *>(&width),sizeof(width));
    return body;
}

// Only complete canonical prompt tiles have the same arithmetic as a longer cold prompt.
// Keep one final segment to recompute its logits and draft taps.
inline int checkpoint(const Request &r) {
    return (int(r.tokens.size())-1)/prefill_rows*prefill_rows;
}

struct LpEntry {
    uint32_t id;
    float logprob;
};
static_assert(sizeof(LpEntry)==8);

inline void compute_logprobs(const float *capped,int chosen,int n_lp,std::vector<LpEntry> &out) {
    float max_v=-INFINITY;
    for(int i=0;i<vocab;++i) if(capped[i]>max_v) max_v=capped[i];
    double sum_exp=0.0;
    for(int i=0;i<vocab;++i) sum_exp+=std::exp(double(capped[i])-double(max_v));
    const double lse=double(max_v)+std::log(sum_exp);
    out.push_back({uint32_t(chosen),float(double(capped[chosen])-lse)});
    const int top_k=n_lp-1;
    if(top_k<=0) return;
    struct Cand { float v; int id; };
    Cand top[20];
    int cnt=0;
    auto better=[](const Cand &a,const Cand &b) {
        return a.v!=b.v ? a.v>b.v : a.id<b.id;
    };
    for(int i=0;i<vocab;++i) {
        const float v=capped[i];
        if(cnt<top_k) {
            top[cnt++]={v,i};
            if(cnt==top_k) std::sort(top,top+cnt,better);
        } else if(better({v,i},top[top_k-1])) {
            int p=top_k-1;
            while(p>0 && better({v,i},top[p-1])) { top[p]=top[p-1]; --p; }
            top[p]={v,i};
        }
    }
    if(cnt<top_k) std::sort(top,top+cnt,better);
    for(int i=0;i<cnt;++i) out.push_back({uint32_t(top[i].id),float(double(top[i].v)-lse)});
}

template<class Target,class Draft,class Check>
void serve(int fd,int max_reply,Target &target,Draft &draft,Check check,int step=0,bool cache_generated=false,int slots=1) {
    using Clock=std::chrono::steady_clock;
    auto quiet=[&] {
        check();
        pollfd in{fd,POLLIN,0};
        require(poll(&in,1,0)==0,"Glimmer premature command");
    };
    auto respond=[&](std::string_view body) {
        quiet();
        send_frame(fd,body);
    };
    struct Entry {
        std::vector<int> prefix;
        typename Draft::Spill data;
    };
    std::vector<Entry> inactive;
    // Earlier periodic checkpoints still belong to the displaced conversation.
    int floor=0;
    std::optional<Request> previous;
    std::vector<int> generated;
    size_t next=0;
    auto ignore=[](const char*,int,const Row &){};
    while(true) {
        pollfd in{fd,POLLIN,0};
        int n;
        do {
            check();
            n=poll(&in,1,100);
        } while(!n);
        require(n>0 && (in.revents&POLLIN),"Glimmer production control");
        const auto body=recv_frame(fd);
        check();
        if(body=="Q") return;
        if(body.front()=='A') {
            quiet();
            require(cache_generated && previous,"Glimmer generated cache unavailable");
            const int pos=checkpoint(*previous),end=pos+prefill_rows;
            auto &tokens=previous->tokens;
            // Retain one real ID beyond the new checkpoint for the next request's final segment.
            const size_t needed=end+1-tokens.size();
            require(body==record('A',end) && end<target_capacity && next+needed<=generated.size(),
                    "Glimmer generated cache boundary");
            const auto first=generated.begin()+next;
            std::vector<int> tile(tokens.begin()+pos,tokens.end());
            tile.insert(tile.end(),first,first+needed-1);
            target.rewind(pos);
            draft.rewind(pos);
            if(pos) draft.restore_rings();
            target.project(tile,ignore,Projection::none);
            target.commit(prefill_rows);
            draft.prefill();
            if(step && end%step==0) draft.save_host(end/step-1);
            else draft.save_rings();
            draft.sync();
            tokens.insert(tokens.end(),first,first+needed);
            next+=needed;
            respond(body);
            continue;
        }
        auto r=parse_request(body,max_reply);
        generated.clear();
        next=0;
        const int live=previous && previous->limit<=chat_limit?reusable_prompt(*previous,r,true):0;
        const int saved=previous?checkpoint(*previous):0;
        const int boundary=checkpoint(r);
        int keep=live;
        if(saved>live) {
            const auto first=previous->tokens.begin();
            const int matched=std::mismatch(first,first+std::min(saved,boundary),r.tokens.begin()).first-first;
            if(matched==saved) keep=saved;
            else if(step && matched/step*step>floor) keep=std::max(live,matched/step*step);
        }
        const bool spill=slots>1 && keep<saved;
        int hit=-1;
        for(int i=0;i<int(inactive.size());++i) {
            const auto &ids=inactive[i].prefix;
            const int n=ids.size();
            if(n>keep && n<=boundary && std::equal(ids.begin(),ids.end(),r.tokens.begin())) {
                keep=n;
                hit=i;
            }
        }
        respond(record('K',keep));

        const int prompt=r.tokens.size();
        int emitted=0,anchor=-1;
        std::mt19937 rng(r.seed),expected(r.seed);
        bool cancelled=false,first=true;
        while(emitted<r.limit && !chat_stop(anchor)) {
            const auto command=recv_frame(fd);
            quiet();
            if(command=="C") {
                cancelled=true;
                break;
            }
            require(command=="G","Glimmer production release");
            const auto start=Clock::now();
            // Only the first admitted block can change ownership of cached KV.
            if(first) {
                first=false;
                std::optional<Entry> outgoing;
                if(spill) {
                    previous->tokens.resize(saved);
                    outgoing.emplace(Entry{std::move(previous->tokens),draft.spill(saved)});
                }
                if(hit>=0) {
                    draft.load_spill(inactive[hit].data,keep);
                    inactive.erase(inactive.begin()+hit);
                    floor=keep;
                } else {
                    target.rewind(keep);
                    draft.rewind(keep);
                    floor=std::min(floor,keep);
                }
                if(outgoing) {
                    if(int(inactive.size())==slots-1) inactive.pop_back();
                    inactive.insert(inactive.begin(),std::move(*outgoing));
                }
                previous.reset();
            }
            const int pos=target.size();
            const bool prefill=pos<prompt;
            const int width=prefill?prompt_width(prompt-pos,true):round_width(r,emitted,false);
            std::vector<int> ids;
            std::vector<LpEntry> lp_out;
            if(prefill) {
                if(pos==keep && hit<0 && keep>live) {
                    if(keep==saved) draft.restore_rings();
                    else draft.restore_host(keep/step-1);
                } else if(step && pos>keep && pos%step==0) {
                    draft.save_host(pos/step-1);
                } else if(pos==boundary && pos>0 && (pos>keep || saved!=pos)) draft.save_rings();
                const int end=pos+width;
                const bool final=end==prompt;
                // A restore needs the draft window even when cold prefill would skip these taps.
                const bool saving=step && pos/step<boundary/step && pos%step>=step-window;
                auto scores=target.project({r.tokens.begin()+pos,r.tokens.begin()+end},ignore,
                                            final?Projection::last:Projection::none);
                target.commit(width);
                if(final) {
                    cap(scores.data());
                    const int tok=draw(scores.data(),r.seed<0?nullptr:&rng,r.sampling,r.top_k);
                    ids.push_back(tok);
                    if(r.n_logprobs>0) compute_logprobs(scores.data(),tok,r.n_logprobs,lp_out);
                } else if(saving || draft_block_needed(prompt-end)) draft.prefill();
                else draft.skip_prefill();
            } else {
                auto input=width==1?std::vector<int>{anchor}:draft.propose(anchor,width);
                const int remaining=r.limit-emitted;
                if(r.n_logprobs>0) {
                    require(width==1,"Glimmer logprobs requires depth 0");
                    auto scores=target.project(input,ignore,Projection::last);
                    cap(scores.data());
                    const int tok=draw(scores.data(),r.seed<0?nullptr:&rng,r.sampling,r.top_k);
                    ids.push_back(tok);
                    compute_logprobs(scores.data(),tok,r.n_logprobs,lp_out);
                } else if(r.seed<0) {
                    auto winners=target.greedy(input,ignore);
                    ids=accept(input,remaining,[&](int i){return winners[i];},chat_stop);
                } else {
                    auto scores=target.project(input,ignore,Projection::shortlist);
                    ids=accept(input,remaining,[&](int i){
                        return target.sample_row(scores,i,rng,r.sampling,r.top_k);
                    },chat_stop);
                }
                target.commit(ids.size());
            }
            // Single-device forward and draft readbacks synchronize their stream.
            const uint64_t ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            if(r.seed>=0) expected.discard(2*ids.size());
            require(rng==expected,"Glimmer sampler position");
            auto reply=record(prefill?'P':'D',width);
            reply.append(reinterpret_cast<const char *>(&ns),sizeof(ns));
            if(!ids.empty()) {
                anchor=ids.back();
                emitted+=ids.size();
                if(cache_generated) generated.insert(generated.end(),ids.begin(),ids.end());
                reply.append(reinterpret_cast<const char *>(ids.data()),4*ids.size());
                if(!lp_out.empty())
                    reply.append(reinterpret_cast<const char *>(lp_out.data()),sizeof(LpEntry)*lp_out.size());
            }
            respond(reply);
        }
        // The first draw proves that all prompt tiles committed, even on a later cancel.
        if(cancelled) generated.clear();
        if(emitted) previous=std::move(r);
        else {
            previous.reset();
            floor=0;
            target.reset();
            draft.reset();
        }
        respond(cancelled?"C":"F");
    }
}

// Multiplexed continuous-batching scheduler for TP=2 (max_concurrent = 2..4).
// Wire protocol (Host <-> Native, length-prefixed frames):
//   Host -> Native:  'R' + u32(req_id) + RequestBody  |  'C' + u32(req_id)  |  'Q'
//   Native -> Host:  'K' + u32(req_id) + u32(cached)
//                    'P'/'D' + u32(req_id) + u32(width) + u64(ns) + u32[ids] + LpEntry[lps]
//                    'F' + u32(req_id) + u8(cancelled)
template<class Target,class Draft,class Check>
void serve_concurrent(int fd,int max_reply,Target &target,Draft &draft,Check check,int n_slots) {
    using Clock=std::chrono::steady_clock;
    auto ignore=[](const char*,int,const Row &){};
    auto send_tagged=[&](char tag,uint32_t req_id,const void *extra=nullptr,size_t extra_len=0) {
        std::string body;
        body.reserve(5+extra_len);
        body.push_back(tag);
        body.append(reinterpret_cast<const char *>(&req_id),4);
        if(extra_len) body.append(reinterpret_cast<const char *>(extra),extra_len);
        send_frame(fd,body);
    };
    auto send_block=[&](char tag,uint32_t req_id,uint32_t width,uint64_t ns,
                        const std::vector<int> &ids,const std::vector<LpEntry> &lps) {
        std::string body;
        body.reserve(1+4+4+8+4*ids.size()+sizeof(LpEntry)*lps.size());
        body.push_back(tag);
        body.append(reinterpret_cast<const char *>(&req_id),4);
        body.append(reinterpret_cast<const char *>(&width),4);
        body.append(reinterpret_cast<const char *>(&ns),8);
        if(!ids.empty()) body.append(reinterpret_cast<const char *>(ids.data()),4*ids.size());
        if(!lps.empty()) body.append(reinterpret_cast<const char *>(lps.data()),sizeof(LpEntry)*lps.size());
        send_frame(fd,body);
    };

    struct Slot {
        bool active=false;
        bool prefilling=false;
        bool draft_valid=true;
        uint32_t req_id=0;
        Request r;
        int pos=0;
        int emitted=0;
        int anchor=-1;
        std::mt19937 rng;
        std::vector<int> last_tokens;
    };
    std::vector<Slot> slots(n_slots);
    int prefill_rr=0, decode_budget=0;

    auto finish_slot=[&](int idx,bool cancelled) {
        auto &sl=slots[idx];
        const uint32_t rid=sl.req_id;
        if(cancelled) {
            sl.last_tokens.clear();
            target.select_slot(idx);
            draft.select_slot(idx);
            target.reset();
            draft.reset();
        } else if(sl.emitted) {
            sl.last_tokens=sl.r.tokens;
        }
        sl.active=false;
        sl.prefilling=false;
        uint8_t flag=cancelled?1:0;
        send_tagged('F',rid,&flag,1);
    };

    auto handle_cmd=[&](const std::string &body) -> bool {
        if(body=="Q") return false;
        require(body.size()>=5,"Glimmer concurrent command size");
        const char tag=body[0];
        uint32_t rid=0;
        std::memcpy(&rid,body.data()+1,4);
        if(tag=='C') {
            for(int i=0;i<n_slots;++i) {
                if(slots[i].active && slots[i].req_id==rid) {
                    finish_slot(i,true);
                    break;
                }
            }
            return true;
        }
        require(tag=='R',"Glimmer concurrent command tag");
        Request req=parse_request(std::string_view(body).substr(5),max_reply);
        // Pick an idle slot, preferring the one with the longest safe reusable prefix (<= window).
        int best=-1, best_keep=-1;
        for(int i=0;i<n_slots;++i) {
            if(slots[i].active) continue;
            int keep=0;
            const auto &prev=slots[i].last_tokens;
            if(!prev.empty() && int(prev.size())<=window) {
                const int bound=std::min(int(prev.size()),int(req.tokens.size())-1);
                int m=0;
                while(m<bound && prev[m]==req.tokens[m]) ++m;
                keep=(m/prefill_rows)*prefill_rows;
            }
            if(keep>best_keep) { best_keep=keep; best=i; }
        }
        require(best>=0,"Glimmer concurrent no free slot");
        auto &sl=slots[best];
        target.select_slot(best);
        draft.select_slot(best);
        if(best_keep>0) {
            target.rewind(best_keep);
            draft.rewind(best_keep);
        } else {
            target.reset();
            draft.reset();
        }
        sl.active=true;
        sl.prefilling=true;
        sl.draft_valid=(req.n_logprobs==0);
        sl.req_id=rid;
        sl.r=std::move(req);
        sl.pos=best_keep;
        sl.emitted=0;
        sl.anchor=-1;
        if(sl.r.seed>=0) sl.rng.seed(uint32_t(sl.r.seed));
        uint32_t cached_u32=uint32_t(best_keep);
        send_tagged('K',rid,&cached_u32,4);
        return true;
    };

    while(true) {
        check();
        int active_cnt=0;
        for(const auto &sl:slots) active_cnt+=sl.active;
        // Drain all queued incoming commands (block up to 50ms when completely idle).
        while(true) {
            pollfd in{fd,POLLIN,0};
            const int timeout=(active_cnt==0)?50:0;
            const int n=poll(&in,1,timeout);
            check();
            if(n<=0) break;
            require(in.revents&POLLIN,"Glimmer concurrent poll");
            if(!handle_cmd(recv_frame(fd))) return;
            active_cnt=0;
            for(const auto &sl:slots) active_cnt+=sl.active;
        }
        if(active_cnt==0) continue;

        std::vector<int> pre_slots, dec_slots;
        for(int i=0;i<n_slots;++i) {
            if(!slots[i].active) continue;
            if(slots[i].prefilling) pre_slots.push_back(i);
            else dec_slots.push_back(i);
        }

        if(!pre_slots.empty() && (dec_slots.empty() || decode_budget<=0)) {
            // Run 1 prefill tile (<= 128 tokens) on the next prefilling slot.
            const int s=pre_slots[prefill_rr++ % int(pre_slots.size())];
            auto &sl=slots[s];
            const auto start=Clock::now();
            target.select_slot(s);
            draft.select_slot(s);
            const int prompt=int(sl.r.tokens.size());
            const int width=prompt_width(prompt-sl.pos,true);
            const int end=sl.pos+width;
            const bool final=(end==prompt);
            auto scores=target.project({sl.r.tokens.begin()+sl.pos,sl.r.tokens.begin()+end},ignore,
                                       final?Projection::last:Projection::none);
            target.commit(width);
            sl.pos=end;
            std::vector<int> ids;
            std::vector<LpEntry> lp_out;
            if(final) {
                cap(scores.data());
                const int tok=draw(scores.data(),sl.r.seed<0?nullptr:&sl.rng,sl.r.sampling,sl.r.top_k);
                ids.push_back(tok);
                if(sl.r.n_logprobs>0) compute_logprobs(scores.data(),tok,sl.r.n_logprobs,lp_out);
                sl.anchor=tok;
                sl.emitted+=1;
                sl.prefilling=false;
            } else if(sl.draft_valid && draft_block_needed(prompt-end)) {
                draft.prefill();
            } else {
                draft.skip_prefill();
            }
            const uint64_t ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            send_block('P',sl.req_id,uint32_t(width),ns,ids,lp_out);
            if(final && (sl.emitted>=sl.r.limit || chat_stop(sl.anchor))) finish_slot(s,false);
            decode_budget=2; // interleave 2 decode steps before next prefill chunk
        } else if(!dec_slots.empty()) {
            if(decode_budget>0) --decode_budget;
            const auto start=Clock::now();
            if(dec_slots.size()==1 && slots[dec_slots[0]].draft_valid && slots[dec_slots[0]].r.n_logprobs==0) {
                // Solo fast path: full HIP-graphed TP=2 DecodeGraph + TP=2 DFlash2 (175-186 TG)!
                const int s=dec_slots[0];
                auto &sl=slots[s];
                target.select_slot(s);
                draft.select_slot(s);
                const int width=round_width(sl.r,sl.emitted,false);
                auto input=width==1?std::vector<int>{sl.anchor}:draft.propose(sl.anchor,width);
                const int remaining=sl.r.limit-sl.emitted;
                std::vector<int> ids;
                if(sl.r.seed<0) {
                    auto winners=target.greedy(input,ignore);
                    ids=accept(input,remaining,[&](int i){return winners[i];},chat_stop);
                } else {
                    auto scores=target.project(input,ignore,Projection::shortlist);
                    ids=accept(input,remaining,[&](int i){
                        return target.sample_row(scores,i,sl.rng,sl.r.sampling,sl.r.top_k);
                    },chat_stop);
                }
                target.commit(int(ids.size()));
                sl.pos+=int(ids.size());
                sl.anchor=ids.back();
                sl.emitted+=int(ids.size());
                const uint64_t ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                send_block('D',sl.req_id,uint32_t(width),ns,ids,{});
                if(sl.emitted>=sl.r.limit || chat_stop(sl.anchor)) finish_slot(s,false);
            } else {
                // True batched multi-slot decode: 1 TP=2 forward pass for all B active decoding slots!
                std::vector<typename Target::BatchItem> items;
                items.reserve(dec_slots.size());
                for(int s:dec_slots) items.push_back({s,slots[s].pos,slots[s].anchor});
                auto logits=target.project_batch(items);
                const uint64_t ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                for(size_t bi=0;bi<dec_slots.size();++bi) {
                    const int s=dec_slots[bi];
                    auto &sl=slots[s];
                    float *row=logits.data()+bi*vocab;
                    cap(row);
                    const int tok=draw(row,sl.r.seed<0?nullptr:&sl.rng,sl.r.sampling,sl.r.top_k);
                    std::vector<int> ids{tok};
                    std::vector<LpEntry> lp_out;
                    if(sl.r.n_logprobs>0) compute_logprobs(row,tok,sl.r.n_logprobs,lp_out);
                    target.select_slot(s);
                    target.prefix.begin(1,target_capacity);
                    target.commit(1);
                    sl.pos+=1;
                    sl.anchor=tok;
                    sl.emitted+=1;
                    sl.draft_valid=false;
                    send_block('D',sl.req_id,1,ns,ids,lp_out);
                    if(sl.emitted>=sl.r.limit || chat_stop(sl.anchor)) finish_slot(s,false);
                }
            }
        }
    }
}
}
