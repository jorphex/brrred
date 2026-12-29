#pragma once
#include "models/glimmer/frames.hpp"
#include <charconv>
#include <optional>
#include <type_traits>
#include <unordered_map>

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

inline int cache_ram_gb(const char *value) {
    if(!value || !*value) return 0;
    int gb=0;
    const auto end=value+std::strlen(value);
    const auto result=std::from_chars(value,end,gb);
    require(result.ec==std::errc{} && result.ptr==end && gb>=0 && gb<=64,"Glimmer cache RAM budget");
    return gb;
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
template<class Target,class Draft,class Check,class Vision=void>
void serve_concurrent(int fd,int max_reply,Target &target,Draft &draft,Check check,int n_slots,
                      int step=0,int cache_slots_arg=1,Vision *vision=nullptr,int cache_ram_gb_arg=0) {
    using Clock=std::chrono::steady_clock;
    auto ignore=[](const char*,int,const Row &){};
    const int cp_step=step;
    // Host-RAM LRU spill pool for inactive conversations (RAM-budgeted when --cache-ram-gb > 0, else slot-capped).
    const int max_inactive=std::max(8,cache_slots_arg*2);
    const size_t ram_budget=cache_ram_gb_arg>0 ? (size_t(cache_ram_gb_arg)<<30) : 0;
    const size_t ring_bytes=Draft::spill_ring_bytes;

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

    struct VisionSig {
        int start=0, count=0;
        uint64_t hash=0;
        bool operator==(const VisionSig &o) const {
            return start==o.start && count==o.count && hash==o.hash;
        }
    };
    struct PendingImage {
        int start=0, hp=0, wp=0, count=0;
        uint64_t hash=0;
        std::vector<uint8_t> rgb;
    };
    auto fnv64=[](const uint8_t *p,size_t n) -> uint64_t {
        uint64_t h=0xcbf29ce484222325ULL;
        for(size_t i=0;i<n;++i) { h^=p[i]; h*=0x100000001b3ULL; }
        return h;
    };
    auto vision_prefix=[](const std::vector<VisionSig> &vs,int limit) {
        std::vector<VisionSig> out;
        for(const auto &v:vs) if(v.start+v.count<=limit) out.push_back(v);
        return out;
    };

    struct SpillEntry {
        std::vector<int> prefix;
        std::vector<VisionSig> vision;
        typename Draft::Spill data;
        std::vector<typename Draft::SpillCheckpoint> cps;
        size_t bytes=0;
    };
    std::vector<SpillEntry> inactive;
    size_t inactive_bytes=0;

    struct Slot {
        bool active=false;
        bool prefilling=false;
        bool draft_valid=true;
        uint32_t req_id=0;
        Request r;
        int pos=0;
        int boundary=0;
        int keep=0;
        int emitted=0;
        int anchor=-1;
        std::mt19937 rng;
        std::vector<int> cached_tokens; // tokens valid up to anchor_pos / periodic checkpoints
        std::vector<VisionSig> cached_vision;
        std::vector<VisionSig> req_vision_sigs;
        int anchor_pos=0;               // ring checkpoint saved in GPU checkpoint[idx]
        int cp_floor=0;                 // earlier periodic checkpoints below cp_floor are stale
        int cp_max=0;                   // highest periodic checkpoint saved in host[idx][*]
    };
    std::vector<Slot> slots(n_slots);
    std::unordered_map<uint32_t, std::vector<PendingImage>> pending_vision;
    int prefill_rr=0, decode_budget=0;

    auto spill_slot=[&](int idx,int keep_below=0) {
        auto &sl=slots[idx];
        if(sl.anchor_pos<prefill_rows || int(sl.cached_tokens.size())<sl.anchor_pos) return;
        target.select_slot(idx);
        draft.select_slot(idx);
        SpillEntry entry;
        entry.prefix.assign(sl.cached_tokens.begin(),sl.cached_tokens.begin()+sl.anchor_pos);
        entry.vision=vision_prefix(sl.cached_vision,sl.anchor_pos);
        entry.data=draft.spill(sl.anchor_pos);
        entry.cps=draft.take_host_checkpoints(cp_step,sl.cp_floor,sl.cp_max,sl.anchor_pos,keep_below);
        entry.bytes=entry.data.elements*sizeof(_Float16)+entry.cps.size()*ring_bytes;
        // Deduplicate: drop any older entry that is a strict prefix of this one (with matching vision).
        for(size_t i=0;i<inactive.size();) {
            const auto &old=inactive[i].prefix;
            if(old.size()<=entry.prefix.size() && std::equal(old.begin(),old.end(),entry.prefix.begin()) &&
               inactive[i].vision==vision_prefix(entry.vision,int(old.size()))) {
                inactive_bytes-=inactive[i].bytes;
                inactive.erase(inactive.begin()+i);
            } else {
                ++i;
            }
        }
        if(ram_budget>0) {
            if(entry.bytes>ram_budget) return;
            while(!inactive.empty() && inactive_bytes+entry.bytes>ram_budget) {
                inactive_bytes-=inactive.back().bytes;
                inactive.pop_back();
            }
        } else {
            while(int(inactive.size())>=max_inactive) {
                inactive_bytes-=inactive.back().bytes;
                inactive.pop_back();
            }
        }
        inactive_bytes+=entry.bytes;
        inactive.insert(inactive.begin(),std::move(entry));
    };

    auto finish_slot=[&](int idx,bool cancelled) {
        auto &sl=slots[idx];
        const uint32_t rid=sl.req_id;
        if(cancelled) {
            if(sl.anchor_pos==0) {
                sl.cached_tokens.clear();
                sl.cached_vision.clear();
                sl.cp_floor=sl.cp_max=0;
            }
            target.select_slot(idx);
            draft.select_slot(idx);
            if(sl.anchor_pos>0) {
                target.rewind(sl.anchor_pos);
                draft.rewind(sl.anchor_pos);
            } else {
                target.reset();
                draft.reset();
            }
        }
        sl.active=false;
        sl.prefilling=false;
        target.clear_vision(idx);
        uint8_t flag=cancelled?1:0;
        send_tagged('F',rid,&flag,1);
    };

    auto match_len=[](const std::vector<int> &a,const std::vector<VisionSig> &va,
                      const std::vector<int> &b,const std::vector<VisionSig> &vb,int limit) {
        const int bound=std::min({int(a.size()),int(b.size()),limit});
        int m=0;
        while(m<bound && a[m]==b[m]) ++m;
        size_t ci=0, ri=0;
        while(ci<va.size() || ri<vb.size()) {
            const bool has_c=(ci<va.size() && va[ci].start<m);
            const bool has_r=(ri<vb.size() && vb[ri].start<m);
            if(!has_c && !has_r) break;
            if(has_c && has_r && va[ci]==vb[ri]) {
                if(va[ci].start+va[ci].count>m) {
                    m=std::min(m,(va[ci].start/prefill_rows)*prefill_rows);
                    break;
                }
                ++ci; ++ri;
            } else {
                int diff=m;
                if(has_c) diff=std::min(diff,va[ci].start);
                if(has_r) diff=std::min(diff,vb[ri].start);
                m=std::min(m,(diff/prefill_rows)*prefill_rows);
                break;
            }
        }
        return m;
    };

    auto handle_cmd=[&](const std::string &body) -> bool {
        if(body=="Q") return false;
        require(body.size()>=5,"Glimmer concurrent command size");
        const char tag=body[0];
        uint32_t rid=0;
        std::memcpy(&rid,body.data()+1,4);
        if(tag=='C') {
            pending_vision.erase(rid);
            for(int i=0;i<n_slots;++i) {
                if(slots[i].active && slots[i].req_id==rid) {
                    finish_slot(i,true);
                    break;
                }
            }
            return true;
        }
        if(tag=='V') {
            if constexpr (!std::is_void_v<Vision>) {
                require(vision!=nullptr,"Glimmer vision frame without --mmproj");
                require(body.size()>=17,"Glimmer vision frame header");
                uint32_t v_off=0, hp=0, wp=0;
                std::memcpy(&v_off,body.data()+5,4);
                std::memcpy(&hp,body.data()+9,4);
                std::memcpy(&wp,body.data()+13,4);
                const size_t rgb_bytes=size_t(hp)*14*size_t(wp)*14*3;
                require(body.size()==17+rgb_bytes,"Glimmer vision frame size");
                const auto *rgb_ptr=reinterpret_cast<const uint8_t *>(body.data()+17);
                PendingImage pi;
                pi.start=int(v_off);
                pi.hp=int(hp);
                pi.wp=int(wp);
                pi.count=int((hp/2)*(wp/2));
                pi.hash=fnv64(rgb_ptr,rgb_bytes);
                pi.rgb.assign(rgb_ptr,rgb_ptr+rgb_bytes);
                pending_vision[rid].push_back(std::move(pi));
                return true;
            } else {
                require(false,"Glimmer vision unsupported in this build");
            }
        }
        require(tag=='R',"Glimmer concurrent command tag");
        Request req=parse_request(std::string_view(body).substr(5),max_reply);
        std::vector<PendingImage> req_imgs;
        std::vector<VisionSig> req_sigs;
        if(auto vit=pending_vision.find(rid); vit!=pending_vision.end()) {
            req_imgs=std::move(vit->second);
            pending_vision.erase(vit);
            std::sort(req_imgs.begin(),req_imgs.end(),
                      [](const PendingImage &a,const PendingImage &b){ return a.start<b.start; });
            req_sigs.reserve(req_imgs.size());
            for(const auto &pi:req_imgs) req_sigs.push_back({pi.start,pi.count,pi.hash});
        }
        const int boundary=checkpoint(req);
        const int cache_limit=boundary;

        // Candidate match kinds:
        // 0=cold, 1=idle own anchor, 2=idle own periodic cp, 3=GPU D2D clone from any slot, 4=host-RAM spill
        int best_dst=-1, best_keep=-1, best_kind=0, best_src=-1, best_cp=-1, best_spill=-1, best_spill_cp=-1;
        int fallback_dst=-1, min_anchor=std::numeric_limits<int>::max();
        for(int i=0;i<n_slots;++i) {
            if(slots[i].active) continue;
            if(slots[i].anchor_pos<min_anchor) { min_anchor=slots[i].anchor_pos; fallback_dst=i; }
            const auto &sl=slots[i];
            if(sl.cached_tokens.empty()) continue;
            const int m=match_len(sl.cached_tokens,sl.cached_vision,req.tokens,req_sigs,cache_limit);
            if(sl.anchor_pos>0 && m>=sl.anchor_pos && sl.anchor_pos>best_keep) {
                best_dst=i; best_keep=sl.anchor_pos; best_kind=1; best_src=i; best_cp=-1; best_spill=-1; best_spill_cp=-1;
            }
            if(cp_step && sl.cp_max>0) {
                const int cand=draft.highest_host_cp(i,std::min(m,sl.cp_max),cp_step);
                if(cand>sl.cp_floor && cand>best_keep) {
                    best_dst=i; best_keep=cand; best_kind=2; best_src=i; best_cp=cand/cp_step-1; best_spill=-1; best_spill_cp=-1;
                }
            }
        }
        require(fallback_dst>=0,"Glimmer concurrent no free slot");

        // Cross-slot GPU D2D prefix clone (checks active slots too so new chats clone shared system prompt in <1ms).
        for(int s=0;s<n_slots;++s) {
            const auto &sl=slots[s];
            if(sl.cached_tokens.empty()) continue;
            const int m=match_len(sl.cached_tokens,sl.cached_vision,req.tokens,req_sigs,cache_limit);
            if(sl.anchor_pos>0 && m>=sl.anchor_pos && sl.anchor_pos>best_keep) {
                best_dst=fallback_dst; best_keep=sl.anchor_pos; best_kind=3; best_src=s; best_cp=-1; best_spill=-1; best_spill_cp=-1;
            }
            if(cp_step && sl.cp_max>0) {
                const int cand=draft.highest_host_cp(s,std::min(m,sl.cp_max),cp_step);
                if(cand>sl.cp_floor && cand>best_keep) {
                    best_dst=fallback_dst; best_keep=cand; best_kind=3; best_src=s; best_cp=cand/cp_step-1; best_spill=-1; best_spill_cp=-1;
                }
            }
        }

        // Check host-RAM inactive spill pool (both exact full-prefix matches and periodic checkpoint prefixes).
        for(int i=0;i<int(inactive.size());++i) {
            const auto &ids=inactive[i].prefix;
            const int n=int(ids.size());
            const int m=match_len(ids,inactive[i].vision,req.tokens,req_sigs,cache_limit);
            if(n>best_keep && n<=cache_limit && m>=n) {
                best_dst=fallback_dst; best_keep=n; best_kind=4; best_src=-1; best_cp=-1; best_spill=i; best_spill_cp=-1;
            }
            for(int c=0;c<int(inactive[i].cps.size());++c) {
                const int r=inactive[i].cps[c].rows;
                if(r>best_keep && r<=m) {
                    best_dst=fallback_dst; best_keep=r; best_kind=4; best_src=-1; best_cp=-1; best_spill=i; best_spill_cp=c;
                }
            }
        }

        if(best_dst<0) { best_dst=fallback_dst; best_keep=0; best_kind=0; }

        // Extract matched spill entry before spill_slot() mutates/evicts inactive[].
        std::optional<SpillEntry> matched_spill;
        if(best_kind==4) {
            matched_spill=std::move(inactive[best_spill]);
            inactive_bytes-=matched_spill->bytes;
            inactive.erase(inactive.begin()+best_spill);
        }

        auto &sl=slots[best_dst];
        if(best_kind!=1 && sl.anchor_pos>=2048 && best_keep<sl.anchor_pos) {
            spill_slot(best_dst,best_kind==2 ? best_keep : 0);
        }

        target.select_slot(best_dst);
        draft.select_slot(best_dst);
        if(best_kind==1) {
            target.rewind(best_keep);
            draft.rewind(best_keep);
            draft.restore_rings();
            sl.cp_floor=std::min(sl.cp_floor,best_keep);
        } else if(best_kind==2) {
            target.rewind(best_keep);
            draft.rewind(best_keep);
            draft.restore_host(best_cp);
            sl.anchor_pos=best_keep;
            sl.cp_floor=std::min(sl.cp_floor,best_keep);
            sl.cp_max=best_keep;
        } else if(best_kind==3) {
            draft.clear_host();
            draft.clone_prefix_from(best_src,best_keep,best_cp);
            sl.anchor_pos=best_keep;
            if(cp_step && best_cp>=0 && best_keep%cp_step==0) {
                draft.save_host_from_host(best_keep/cp_step-1,draft.host_ring_ptr(best_src,best_cp),best_keep);
                sl.cp_floor=best_keep-cp_step;
                sl.cp_max=best_keep;
            } else {
                sl.cp_floor=best_keep;
                sl.cp_max=best_keep;
            }
        } else if(best_kind==4) {
            if(best_spill_cp>=0) {
                // Partial checkpoint hit: load prefix and re-insert full entry at MRU front.
                const auto &ring_cp=matched_spill->cps[best_spill_cp];
                draft.clear_host();
                draft.load_spill_prefix(matched_spill->data,ring_cp.data.get(),best_keep);
                sl.anchor_pos=best_keep;
                if(cp_step && best_keep%cp_step==0) {
                    draft.save_host_from_host(best_keep/cp_step-1,ring_cp.data.get(),best_keep);
                    sl.cp_floor=best_keep-cp_step;
                    sl.cp_max=best_keep;
                } else {
                    sl.cp_floor=best_keep;
                    sl.cp_max=best_keep;
                }
                if(ram_budget>0) {
                    while(!inactive.empty() && inactive_bytes+matched_spill->bytes>ram_budget) {
                        inactive_bytes-=inactive.back().bytes;
                        inactive.pop_back();
                    }
                } else {
                    while(int(inactive.size())>=max_inactive) {
                        inactive_bytes-=inactive.back().bytes;
                        inactive.pop_back();
                    }
                }
                if(ram_budget==0 || matched_spill->bytes<=ram_budget) {
                    inactive_bytes+=matched_spill->bytes;
                    inactive.insert(inactive.begin(),std::move(*matched_spill));
                }
            } else {
                // Full spill hit: move entry and its checkpoints back to the GPU slot.
                draft.load_spill(matched_spill->data,best_keep);
                int max_cp=0;
                for(const auto &cp:matched_spill->cps) if(cp.rows>max_cp) max_cp=cp.rows;
                draft.restore_host_checkpoints(cp_step,std::move(matched_spill->cps));
                sl.anchor_pos=best_keep;
                sl.cp_floor=0;
                sl.cp_max=max_cp;
            }
        } else {
            target.reset();
            draft.reset();
            draft.clear_host();
            sl.anchor_pos=0;
            sl.cp_floor=0;
            sl.cp_max=0;
        }

        // Lazy ViT encode: only encode images whose span extends past best_keep.
        std::vector<typename Target::VisionSpan> req_vision;
        if constexpr (!std::is_void_v<Vision>) {
            for(const auto &pi:req_imgs) {
                if(pi.start+pi.count<=best_keep) continue;
                typename Target::VisionSpan span;
                span.start=pi.start;
                span.count=pi.count;
                span.d_emb=vision->encode_rgb(pi.rgb.data(),pi.hp,pi.wp);
                req_vision.push_back(std::move(span));
            }
        }
        target.set_vision(best_dst,std::move(req_vision));
        sl.cached_tokens.assign(req.tokens.begin(),req.tokens.begin()+best_keep);
        sl.cached_vision=vision_prefix(req_sigs,best_keep);
        sl.req_vision_sigs=std::move(req_sigs);
        sl.active=true;
        sl.prefilling=true;
        sl.draft_valid=(req.n_logprobs==0);
        sl.req_id=rid;
        sl.r=std::move(req);
        sl.pos=best_keep;
        sl.boundary=boundary;
        sl.keep=best_keep;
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
            if(!handle_cmd(engine::frames::recv_frame(fd,16u<<20))) return;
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
            const int pos=sl.pos;
            if(cp_step && pos>sl.keep && pos%cp_step==0) {
                draft.save_host(pos/cp_step-1);
                sl.cp_max=pos;
                sl.anchor_pos=pos;
                sl.cached_tokens.assign(sl.r.tokens.begin(),sl.r.tokens.begin()+pos);
                sl.cached_vision=vision_prefix(sl.req_vision_sigs,pos);
            } else if(pos==sl.boundary && pos>0 && pos>sl.keep) {
                draft.save_rings();
                sl.anchor_pos=pos;
                sl.cached_tokens.assign(sl.r.tokens.begin(),sl.r.tokens.begin()+pos);
                sl.cached_vision=vision_prefix(sl.req_vision_sigs,pos);
            }
            const int width=prompt_width(prompt-pos,true);
            const int end=pos+width;
            const bool final=(end==prompt);
            const bool saving=cp_step && pos/cp_step<sl.boundary/cp_step && pos%cp_step>=cp_step-window;
            auto scores=target.project({sl.r.tokens.begin()+pos,sl.r.tokens.begin()+end},ignore,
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
                // Immediately inject final prompt tile taps into this slot's draft KV before another slot overwrites d.taps.
                if(sl.draft_valid) draft.prefill();
                else draft.skip_prefill();
                sl.anchor=tok;
                sl.emitted+=1;
                sl.prefilling=false;
            } else if(saving || draft_block_needed(prompt-end)) {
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
            std::vector<int> dflash_slots, plain_slots;
            for(int s:dec_slots) {
                if(slots[s].draft_valid && slots[s].r.n_logprobs==0) dflash_slots.push_back(s);
                else plain_slots.push_back(s);
            }
            if(!plain_slots.empty() && (dflash_slots.empty() || decode_budget==0)) {
                // Plain multi-slot decode (e.g., logprobs requests).
                std::vector<typename Target::BatchItem> items;
                items.reserve(plain_slots.size());
                for(int s:plain_slots) items.push_back({s,slots[s].pos,slots[s].anchor});
                auto logits=target.project_batch(items);
                const uint64_t ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                for(size_t bi=0;bi<plain_slots.size();++bi) {
                    const int s=plain_slots[bi];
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
            } else if(dflash_slots.size()==1) {
                // Solo fast path: full HIP-graphed TP=2 DecodeGraph + TP=2 DFlash2 (175-186 TG)!
                const int s=dflash_slots[0];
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
                draft.inject_batch_rows(0,int(ids.size()));
                sl.pos+=int(ids.size());
                sl.anchor=ids.back();
                sl.emitted+=int(ids.size());
                const uint64_t ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                send_block('D',sl.req_id,uint32_t(width),ns,ids,{});
                if(sl.emitted>=sl.r.limit || chat_stop(sl.anchor)) finish_slot(s,false);
            } else {
                // HIP-graphed Batched Multi-Slot DFlash2!
                // Proposes W draft tokens per slot (W <= 16/B -> 8 for B=2, 5 for B=3, 4 for B=4),
                // verifies all B*W tokens in ONE HIP-graphed TP=2 forward pass, and injects accepted taps per slot!
                // 16-token INT8 WMMA (muse::project) verifies up to N=16 in ONE weight read:
                // B=2 -> W=8 (N=16), B=3 -> W=5 (N=15), B=4 -> W=4 (N=16)!
                const int B_act=int(dflash_slots.size());
                int W=16/B_act;
                bool all_greedy=true;
                for(int s:dflash_slots) {
                    const auto &sl=slots[s];
                    const int max_s=std::min({sl.r.depth+1,sl.r.limit-sl.emitted,target_capacity-sl.pos});
                    W=std::min(W,max_s);
                    if(sl.r.seed>=0) all_greedy=false;
                }
                W=std::max(1,W);
                std::vector<std::vector<int>> props(B_act);
                if (W == 1) {
                    for (int bi = 0; bi < B_act; ++bi) props[bi] = {slots[dflash_slots[bi]].anchor};
                } else {
                    std::vector<int> anchors(B_act);
                    for (int bi = 0; bi < B_act; ++bi) anchors[bi] = slots[dflash_slots[bi]].anchor;
                    props = draft.propose_batch(dflash_slots, anchors, W);
                }
                std::vector<typename Target::BatchItem> items;
                items.reserve(B_act * W);
                for (int bi = 0; bi < B_act; ++bi) {
                    const int s = dflash_slots[bi];
                    const auto &sl = slots[s];
                    for (int j = 0; j < W; ++j) items.push_back({s, sl.pos + j, props[bi][j]});
                }
                const Projection proj=all_greedy?Projection::leaders:Projection::shortlist;
                auto scores=target.project_dflash_batch(items,proj);
                const uint64_t ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                for(int bi=0;bi<B_act;++bi) {
                    const int s=dflash_slots[bi];
                    auto &sl=slots[s];
                    const int remaining=sl.r.limit-sl.emitted;
                    const int base_row=bi*W;
                    std::vector<int> ids;
                    if(all_greedy) {
                        ids=accept(props[bi],remaining,[&](int i){
                            return target.greedy_from_leaders(scores,base_row+i);
                        },chat_stop);
                    } else if(sl.r.seed<0) {
                        ids=accept(props[bi],remaining,[&](int i){
                            return target.greedy_from_shortlist(scores,base_row+i);
                        },chat_stop);
                    } else {
                        ids=accept(props[bi],remaining,[&](int i){
                            return target.sample_row(scores,base_row+i,sl.rng,sl.r.sampling,sl.r.top_k);
                        },chat_stop);
                    }
                    target.select_slot(s);
                    draft.select_slot(s);
                    target.prefix.begin(W,target_capacity);
                    target.commit(int(ids.size()));
                    draft.inject_batch_rows(base_row,int(ids.size()));
                    sl.pos+=int(ids.size());
                    sl.anchor=ids.back();
                    sl.emitted+=int(ids.size());
                    send_block('D',sl.req_id,uint32_t(W),ns,ids,{});
                    if(sl.emitted>=sl.r.limit || chat_stop(sl.anchor)) finish_slot(s,false);
                }
            }
        }
    }
}
}
