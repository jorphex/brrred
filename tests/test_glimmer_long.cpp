#include "models/glimmer/frames.hpp"
#include "../benchmarks/glimmer-production.hpp"
#include <cstdlib>
#include <limits>
#include <sstream>
#include <unistd.h>

using namespace engine::glimmer;
using engine::swift::Sampling;

template<class F> void reject(F call) {
    try { call(); }
    catch(const std::runtime_error &) { return; }
    throw std::runtime_error("accepted invalid long Glimmer input");
}

static Request parse(const std::string &wire,bool draft=true,bool paired=true) {
    std::istringstream in(wire);
    return requests(in,draft,true,paired).front();
}

static std::string wire(int n,int limit,int gates) {
    std::ostringstream out;
    out<<"chat128-v1 1 "<<gates<<" "<<n<<" "<<limit<<" 42 1 .95 4 64";
    for(int i=0;i<n;++i) out<<" 202047";
    return out.str();
}

static std::string packet(const Request &r) {
    std::string body("R");
    auto append=[&](auto field){body.append(reinterpret_cast<const char *>(&field),sizeof(field));};
    append(uint32_t(r.tokens.size()));
    append(r.limit);
    append(r.seed);
    append(r.sampling.temperature);
    append(r.sampling.top_p);
    append(r.depth);
    append(r.top_k);
    body.append(reinterpret_cast<const char *>(r.tokens.data()),4*r.tokens.size());
    return body;
}

static void check_frames() {
    Request greedy{{0,vocab-1},16384,-1,{1,.95f},7,20};
    const auto body=packet(greedy);
    require(packet(parse_request(body))==body,"Glimmer greedy frame");
    for(size_t n=0;n<body.size();++n) reject([&]{parse_request(body.substr(0,n));});
    reject([&]{parse_request(body+"x");});
    reject([&]{parse_request("K"+body.substr(1));});
    reject([&]{parse_request(body,16383);});
    reject([&]{parse_request(body,target_capacity);});
    auto invalid=[&](size_t offset,auto value) {
        auto bad=body;
        std::memcpy(bad.data()+offset,&value,sizeof(value));
        reject([&]{parse_request(bad);});
    };
    for(int value:{-1,0,16385}) invalid(5,value);
    invalid(1,0x40000002u);
    invalid(9,int64_t(-2));
    invalid(9,int64_t(UINT32_MAX));
    invalid(17,.8f);
    invalid(21,.9f);
    invalid(25,4);
    invalid(29,64);
    invalid(33,vocab);
    invalid(37,-1);

    Request sampled{{1},target_capacity-1,UINT32_MAX-1,{.01f,.001f},4,64};
    auto parse_sample=[&]{return parse_request(packet(sampled),target_capacity-1);};
    require(packet(parse_sample())==packet(sampled),"Glimmer sampled frame");
    sampled.seed=0;
    sampled.sampling={2,1};
    require(packet(parse_sample())==packet(sampled),"Glimmer sampled bounds");
    sampled.tokens.push_back(2);
    reject(parse_sample);
    sampled.limit=1;
    for(int n:{4,5,6,7}) {
        sampled.depth=n;
        require(parse_sample().depth==n,"Glimmer sampled depth");
    }
    for(int n:{-1,0,3,8}) {
        sampled.depth=n;
        reject(parse_sample);
    }
    sampled.depth=4;
    for(int k=1;k<=64;++k) {
        sampled.top_k=k;
        require(parse_sample().top_k==k,"Glimmer sampled top-k");
    }
    for(int k:{-1,0,65}) {
        sampled.top_k=k;
        reject(parse_sample);
    }
    sampled.top_k=20;
    for(float bad:{NAN,INFINITY,-INFINITY,0.f,2.1f,.009f}) {
        sampled.sampling={bad,1};
        reject(parse_sample);
    }
    for(float bad:{NAN,INFINITY,-INFINITY,0.f,1.01f,.0009f}) {
        sampled.sampling={1,bad};
        reject(parse_sample);
    }

    int fd[2];
    require(socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0,"Glimmer socketpair");
    greedy.tokens.resize(chat_prompt,1);
    greedy.limit=1;
    const auto large=packet(greedy);
    const int buffer=4096;
    require(setsockopt(fd[0],SOL_SOCKET,SO_SNDBUF,&buffer,sizeof(buffer))==0,"Glimmer test buffer");
    reject([&]{send_frame(fd[0],"");});
    reject([&]{send_frame(fd[0],large+"x");});
    auto writer=std::async(std::launch::async,[&]{
        send_frame(fd[0],large);
        send_frame(fd[0],"Q");
    });
    require(parse_request(recv_frame(fd[1])).tokens==greedy.tokens,"Glimmer fragmented prompt");
    require(recv_frame(fd[1])=="Q","Glimmer frame boundary");
    writer.get();
    close(fd[0]);
    reject([&]{recv_frame(fd[1]);});
    reject([&]{send_frame(fd[1],"Q");});
    close(fd[1]);
    for(std::string bytes:{std::string(4,'\0'),std::string(4,'\xff'),std::string("\1\0",2),
                           std::string("\2\0\0\0R",5)}) {
        require(socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0,"Glimmer socketpair");
        require(write(fd[0],bytes.data(),bytes.size())==ssize_t(bytes.size()),"Glimmer corrupt frame");
        close(fd[0]);
        reject([&]{recv_frame(fd[1]);});
        close(fd[1]);
    }
}

struct TestTarget : Prefix {
    bool early_stop=false;
    int sampled_k=0;
    std::vector<int> tile;
    template<class Inspect> Row project(const std::vector<int> &input,Inspect,Projection projection) {
        begin(input.size(),target_capacity);
        if(projection==Projection::none) tile=input;
        else tile.clear();
        if(projection!=Projection::last) return {};
        Row scores(vocab,-10000);
        scores[1]=10000;
        return scores;
    }
    template<class Inspect> std::vector<int> greedy(const std::vector<int> &input,Inspect) {
        begin(input.size(),target_capacity);
        return input;
    }
    int sample_row(const Row &,int i,std::mt19937 &rng,Sampling,int k) {
        sampled_k=k;
        std::uniform_real_distribution<double>()(rng);
        return early_stop && i==2?200001:1;
    }
};

struct TestDraft {
    TestTarget &target;
    int encoded=0,saved=0,restores=0,last_skip=0,syncs=0;
    std::array<int,63> host{};
    using Spill=int;
    Spill spill(int n) {
        require(n==saved && n>0,"Glimmer test spill anchor");
        return saved;
    }
    void load_spill(const Spill &slot,int n) {
        target.restore(n);
        saved=slot;
        encoded=n;
        restore_rings();
    }
    void sync() {
        require(saved==encoded && target.tile.size()==prefill_rows,"Glimmer generated checkpoint");
        ++syncs;
    }
    void save_host(int i) {
        require(last_skip<=encoded-window,"missing draft checkpoint rows");
        save_rings();
        host.at(i)=encoded;
    }
    void restore_host(int i) {
        saved=host.at(i);
        restore_rings();
    }
    void save_rings() {
        require(encoded>0 && encoded==target.size() && encoded%128==0,"Glimmer snapshot position");
        saved=encoded;
    }
    void restore_rings() {
        require(saved>0 && saved==encoded && encoded==target.size(),"Glimmer restore position");
        last_skip=std::max(0,encoded-window);
        ++restores;
    }
    void prefill() {encoded=target.size();}
    void skip_prefill() {prefill();last_skip=encoded;}
    void reset() {encoded=last_skip=0;}
    void rewind(int n) {
        require(n<=encoded,"Glimmer test draft rewind");
        encoded=n;
    }
    std::vector<int> propose(int anchor,int n) {
        prefill();
        return std::vector<int>(n,anchor);
    }
};

static void check_production() {
    require(!production::cache_generated(nullptr) && production::cache_generated("1"),
            "Glimmer generated cache options");
    for(auto value:{"","0","01","true","1 "})
        reject([&]{production::cache_generated(value);});
    require(production::checkpoint_step(nullptr)==0 && production::checkpoint_step("0")==0 &&
            production::checkpoint_step("4096")==4096 && production::checkpoint_step("8192")==8192,
            "Glimmer checkpoint options");
    for(auto value:{"","-1","2048","4096x","8192 "})
        reject([&]{production::checkpoint_step(value);});
    require(production::reply_limit(nullptr)==16384 && production::reply_limit("262143")==262143,
            "Glimmer production limits");
    for(auto value:{"","0","-1","262144","1 ","1x","4294967297"})
        reject([&]{production::reply_limit(value);});
    int fd[2];
    require(socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0,"Glimmer production pair");
    auto worker=std::async(std::launch::async,[&]{
        TestTarget target;
        target.early_stop=true;
        TestDraft draft{target};
        production::serve(fd[1],16384,target,draft,[]{},4096,true);
        require(draft.restores==8 && draft.syncs==3,"Glimmer snapshot count");
        require(target.sampled_k==21,"Glimmer production top-k");
        std::vector<int> expected(125,9);
        expected.resize(128,1);
        require(target.tile==expected,"Glimmer generated prompt tile");
    });
    auto transact=[&](const std::string &body) {
        send_frame(fd[0],body);
        return recv_frame(fd[0]);
    };
    auto number=[](const std::string &body,int offset) {
        uint32_t n;
        std::memcpy(&n,body.data()+offset,4);
        return int(n);
    };
    Request r{std::vector<int>(256,1),1,-1,{1,.95f},7,20};
    auto start=[&](int limit,int cached) {
        r.limit=limit;
        auto k=transact(packet(r));
        require(k.size()==5 && k[0]=='K' && number(k,1)==cached,"Glimmer production cache");
    };
    auto release=[&](char tag,int width,int count,int last=1) {
        auto reply=transact("G");
        require(reply.size()==size_t(13+4*count) && reply[0]==tag && number(reply,1)==width,
                "Glimmer production block");
        for(int i=0;i<count;++i)
            require(number(reply,13+4*i)==(i==count-1?last:1),"Glimmer production ID");
    };
    auto finish=[&]{require(recv_frame(fd[0])=="F","Glimmer production finish");};
    auto cancel=[&]{require(transact("C")=="C","Glimmer production cancel");};
    start(1,0);
    release('P',128,0);
    release('P',128,1);
    finish();
    start(128,128);
    cancel();
    start(128,0);
    release('P',128,0);
    release('P',128,1);
    release('D',8,8);
    cancel();
    start(128,128);
    release('P',128,1);
    for(int i=0;i<15;++i) release('D',8,8);
    release('D',7,7);
    finish();
    start(ring_size+2,128);
    release('P',128,1);
    for(int i=0;i<ring_size/8;++i) release('D',8,8);
    release('D',1,1);
    finish();
    r.seed=42;
    r.depth=4;
    r.sampling.top_p=.001f;
    r.top_k=21;
    start(129,128);
    release('P',128,1);
    release('D',5,3,200001);
    finish();
    start(1,128);
    cancel();
    r.tokens.resize(257,1);
    start(1,0);
    release('P',128,0);
    release('P',128,0);
    release('P',1,1);
    finish();
    r.tokens.resize(129);
    start(129,128);
    release('P',1,1);
    release('D',5,3,200001);
    finish();
    start(1,128);
    release('P',1,1);
    finish();
    r.tokens.assign(10241,1);
    r.tokens[0]=3;
    auto edit=[&](int index,int cached) {
        ++r.tokens[index];
        start(1,cached);
        for(int i=cached;i<10240;i+=128) release('P',128,0);
        release('P',1,1);
        finish();
    };
    edit(0,0);
    edit(5000,4096);
    edit(9000,8192);
    edit(4096,4096);
    edit(1000,0);
    auto advance=[&](int end) {
        const auto command=production::record('A',end);
        require(transact(command)==command,"Glimmer generated cache acknowledgment");
    };
    // The final full prompt tile becomes a host checkpoint, then the next
    // generated tile becomes the device checkpoint. Interrupt with an edit.
    r={std::vector<int>(4096,3),257,-1,{1,.95f},7,20};
    start(257,0);
    for(int i=0;i<31;++i) release('P',128,0);
    release('P',128,1);
    for(int i=0;i<32;++i) release('D',8,8);
    finish();
    advance(4096);
    advance(4224);
    r.tokens.resize(4353,1);
    r.tokens[4111]=2;
    start(1,4096);
    release('P',128,0);
    release('P',128,0);
    release('P',1,1);
    finish();

    // The sampled stop itself supplies the required lookahead.
    r={std::vector<int>(125,9),129,42,{1,.001f},4,21};
    start(129,0);
    for(int n:{64,32,16}) release('P',n,0);
    release('P',13,1);
    release('D',5,3,200001);
    finish();
    advance(128);
    r.tokens.resize(128,1);
    r.tokens.push_back(200001);
    start(1,128);
    cancel();
    send_frame(fd[0],"Q");
    worker.get();
    close(fd[0]);
    close(fd[1]);
}

static void check_conversations() {
    require(production::cache_slots(nullptr)==1 && production::cache_slots("4")==4,"Glimmer slot count");
    for(auto value:{"","0","-1","2x","5","01"}) reject([&]{production::cache_slots(value);});
    Prefix prefix;
    for(int n:{0,127,129,target_capacity}) reject([&]{prefix.restore(n);});
    prefix.begin(1,target_capacity);
    reject([&]{prefix.restore(128);});

    int fd[2];
    require(socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0,"Glimmer conversation pair");
    auto worker=std::async(std::launch::async,[&]{
        TestTarget target;
        TestDraft draft{target};
        production::serve(fd[1],128,target,draft,[]{},4096,false,3);
    });
    auto run=[&](int id,int n,int cached,int cancel=-1,int edit=-1) {
        Request r{std::vector<int>(n+1,id),1,-1,{1,.95f},7,20};
        if(edit>=0) ++r.tokens[edit];
        send_frame(fd[0],packet(r));
        require(recv_frame(fd[0])==production::record('K',cached),"Glimmer conversation hit");
        for(int pos=cached;pos<=n;pos+=128) {
            if(pos==cancel) {
                send_frame(fd[0],"C");
                require(recv_frame(fd[0])=="C","Glimmer slot cancel");
                return;
            }
            send_frame(fd[0],"G");
            require(recv_frame(fd[0])[0]=='P',"Glimmer slot prefill");
        }
        require(recv_frame(fd[0])=="F","Glimmer slot end");
    };
    run(1,8192,0);
    run(2,6144,0);
    run(3,128,0);
    run(1,8192,8192); // Restore above current position.
    run(1,8192,0,-1,5000); // 4096 belongs to the displaced slot.
    run(2,6144,0); // LRU evicted on branch.
    run(1,8192,8192,8192); // Cancellation before transfer leaves host ownership intact.
    run(1,8448,8192,8320);
    run(1,8192,0); // Cancellation after transfer consumed the slot.
    send_frame(fd[0],"Q");
    worker.get();
    close(fd[0]);
    close(fd[1]);
}

static void check_invalid_advance() {
    auto invalid=[](const std::string &command,bool enabled=true,bool cancel=false,int prompt=128) {
        int fd[2];
        require(socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0,"Glimmer generated cache pair");
        auto worker=std::async(std::launch::async,[&]{
            TestTarget target;
            TestDraft draft{target};
            if(enabled) production::serve(fd[1],128,target,draft,[]{},0,true);
            else production::serve(fd[1],128,target,draft,[]{});
        });
        Request r{std::vector<int>(prompt,3),2,-1,{1,.95f},7,20};
        send_frame(fd[0],packet(r));
        require(recv_frame(fd[0])==production::record('K',0),"Glimmer generated cache start");
        for(int left=prompt;left;left-=prompt_width(left,true)) {
            send_frame(fd[0],"G");
            require(recv_frame(fd[0])[0]=='P',"Glimmer generated cache prefill");
        }
        send_frame(fd[0],cancel?"C":"G");
        if(!cancel) require(recv_frame(fd[0])[0]=='D',"Glimmer generated cache decode");
        require(recv_frame(fd[0])==(cancel?"C":"F"),"Glimmer generated cache finish");
        send_frame(fd[0],command);
        reject([&]{worker.get();});
        close(fd[0]);
        close(fd[1]);
    };
    const auto command=production::record('A',128);
    invalid(command,false);
    invalid(command,true,true);
    invalid(command,true,false,126);
    invalid("A");
    invalid(command+"x");
    invalid(production::record('A',127));
    invalid(production::record('A',256));
}

static void check_greedy() {
    std::vector<float> data(8*3*leader_count);
    for(int i=0;i<8;++i)
        for(int j=0;j<leader_count;++j) data[3*(i*leader_count+j)+2]=j*leader_tile;
    std::vector<int> ids;
    auto peak=data.data()+3*(leader_count-1);
    for(int t=0;t<8;++t) {
        auto p=peak+3*t*leader_count;
        p[0]=10; p[2]=vocab-1;
    }
    require(greedy_winners(data.data(),8,ids) && ids==std::vector<int>(8,vocab-1),"last vocabulary ID");
    ids.clear();
    auto end=peak+7*3*leader_count;
    end[1]=10;
    require(!greedy_winners(data.data(),8,ids)&& ids.empty(),"same tile tie");
    end[0]=20000;end[1]=10000;
    require(!greedy_winners(data.data(),8,ids)&& ids.empty(),"cap tie");
    end[0]=10;end[1]=0;data[0]=10;
    require(!greedy_winners(data.data(),8,ids)&& ids.empty(),"cross tile tie");
    for(float invalid:{NAN,INFINITY,-INFINITY}) {
        data[0]=invalid;
        reject([&]{greedy_winners(data.data(),8,ids);});
    }
    data[0]=0;
    end[2]=vocab;
    reject([&]{greedy_winners(data.data(),8,ids);});
}

template<int K> static void check_selection() {
    Row records(sample_stride);
    constexpr int last=7*((vocab-1)%leader_count),cut=7*(K-4);
    for(int j=0;j<leader_count;++j) {
        float *p=records.data()+7*j;
        for(int i=0;i<3;++i) {
            p[2*i]=-80.f-i;
            p[2*i+1]=j+((vocab-1-j)/leader_count-i)*leader_count;
        }
        p[6]=-83.f;
    }
    records[last]=-0.f;
    records[0]=-.25f;records[2]=-.5f;records[4]=-.75f;
    for(int j=1;j<=K-3;++j) records[7*j]=-(j+3)*.25f;
    Row scores(vocab,-83.f);
    for(int j=0;j<sample_stride;j+=7)
        for(int i=0;i<3;++i) scores[int(records[j+2*i+1])]=records[j+2*i];
    cap(scores.data());
    std::mt19937 rng(42),expected(42);
    int token=-1;
    for(auto settings:{Sampling{},Sampling{.7f,.9f},Sampling{2.f,1.f},Sampling{1.f,.001f}}) {
        for(int k=1;k<=K;++k) {
            auto once=rng;
            std::uniform_real_distribution<double>()(once);
            require(sample_candidates(records.data(),rng,settings,k,token),"unexpected fallback");
            require(token==draw(scores.data(),&expected,settings,k) && rng==expected && rng==once,"sample parity");
            if(k==1 || settings.top_p==.001f) require(token==vocab-1,"singleton nucleus");
        }
    }
    for(int k:{-1,0,65}) {
        reject([&]{draw(scores.data(),&rng,{},k);});
        reject([&]{sample_candidates(records.data(),rng,{},k,token);});
        require(rng==expected,"invalid top-k advanced RNG");
    }

    auto fallback=[&](Row r) {
        token=-1;
        require(!sample_candidates(r.data(),rng,{},K,token) && token==-1 && rng==expected,"unsafe draw");
    };
    auto r=records;
    r[0]=+0.f;
    fallback(r);
    r[0]=2000.f;r[last]=1000.f;
    fallback(r);
    r=records;r[2]=r[0];
    fallback(r);
    r=records;r[cut+7]=r[cut];
    fallback(r);
    r=records;r[6]=r[cut];
    fallback(r);
    r[6]=-.875f;
    fallback(r);
    // Only the omitted bound rounds to the same logit as the cutoff.
    r=records;
    r[last]-=records[cut];
    for(int i:{0,2,4}) r[i]-=records[cut];
    for(int i=7;i<=cut;i+=7) r[i]-=records[cut];
    r[6]=-std::numeric_limits<float>::denorm_min();
    fallback(r);

    auto invalid=[&](int index,float value) {
        auto bad=records;
        bad[index]=value;
        try {sample_candidates(bad.data(),rng,{},K,token);}
        catch(const std::runtime_error &) {
            require(rng==expected,"malformed tile advanced RNG");
            return;
        }
        throw std::runtime_error("malformed sample tile");
    };
    invalid(last+1,vocab);
    invalid(last+1,vocab-2);
    invalid(3,records[1]);
    invalid(5,1.5f);
    invalid(6,1.f);
    for(float x:{NAN,INFINITY,-INFINITY}) {
        invalid(last+6,x);
        invalid(last-7,x);
    }
}

static void check_scratch() {
    static_assert(output_rows==16 && attention_size(target_capacity)==128*heads*260*flash_record);
    for(int capacity:{draft_capacity,target_capacity}) for(int n=0;n<=prefill_rows+1;++n) {
        const bool small=n>=1 && n<=16;
        const bool allowed=small || (capacity==target_capacity && (n==32 || n==64 || n==128));
        require(forward_shape(n,capacity,Projection::none,52)==allowed &&
                forward_shape(n,capacity,Projection::last,52)==allowed &&
                forward_shape(n,capacity,Projection::all,52)==allowed &&
                forward_shape(n,capacity,Projection::leaders,52)==(small && n<=8) &&
                !forward_shape(n,capacity,Projection::leaders,4) &&
                forward_shape(n,capacity,Projection::shortlist,52)==(small && n<=8) &&
                !forward_shape(n,capacity,Projection::shortlist,4),"Glimmer projection bounds");
        if(!allowed) continue;
        const int stride=flash_stride(capacity,n);
        const int rows=flash_rows(n,capacity);
        require(rows>0 && n%rows==0 && rows*heads*stride<=attention_size(capacity),"Glimmer attention allocation");
        // The tail starts at the first record after the full prefix. Include
        // unaligned positions where the masked suffix crosses a group.
        for(int pos=0;pos<=capacity-n;++pos) {
            const int full=n==128 ? pos/1024 : 0;
            const int global=full+(pos-1024*full+n+255)/256;
            const int sliding=(std::min(pos+n,window+15)+255)/256;
            require(std::max(global,sliding)*flash_record<=stride,"Glimmer flash records");
        }
    }
}

int main(int argc,char **argv) {
    if(argc==2 && std::string_view(argv[1])=="--production") {
        try {
            TestTarget target;
            TestDraft draft{target};
            const int limit=production::reply_limit(std::getenv("ENGINE_GLIMMER_MAX_OUTPUT_TOKENS"));
            const int step=production::checkpoint_step(std::getenv("ENGINE_GLIMMER_CHECKPOINT_STEP"));
            const bool cache_generated=production::cache_generated(std::getenv("ENGINE_GLIMMER_CACHE_GENERATED"));
            const int slots=production::cache_slots(std::getenv("ENGINE_GLIMMER_CACHE_SLOTS"));
            production::serve(STDIN_FILENO,limit,target,draft,[]{},step,cache_generated,slots);
            return 0;
        } catch(const std::runtime_error &) {return 1;}
    }
    if(argc==2 && std::string_view(argv[1])=="--frame") {
        try {
            send_frame(0,packet(parse_request(recv_frame(0),target_capacity-1)));
            return 0;
        } catch(const std::runtime_error &) {return 1;}
    }
    check_frames();
    check_production();
    check_conversations();
    check_invalid_advance();
    check_scratch();
    check_greedy();
    check_selection<20>();
    check_selection<64>();
    static_assert(target_capacity==262144 && prefill_rows==128 && ring_size==2304);
    static_assert(cache_rows(52,target_capacity)==13*262144+39*2304);
    static_assert(cache_rows(26,target_capacity)==6*262144+20*2304);
    static_assert(mirror_end(window-1,0)==0 && mirror_end(window,0)==1920);
    static_assert(mirror_end(window+1,0)==2048 && mirror_end(window,1920)==0);
    static_assert(mirror_end(262016,0)==261888 && mirror_end(262143,0)==262016);
    static_assert(cache_rows(52,draft_capacity)==52*draft_capacity);
    for(int n=1;n<=384;++n) {
        const int gates=n/128+n%128/64+n%64/32+(n%32+15)/16+8;
        require(prompt_width(n,true)==(n>=128?128:n>=64?64:n>=32?32:std::min(n,16)),"prompt tile");
        const auto r=parse(wire(n,65,gates));
        require(int(r.tokens.size())==n && r.depth==4,"long prompt");
        reject([&]{parse(wire(n,65,gates-1));});
        reject([&]{parse(wire(n,65,gates+1));});
    }
    reject([]{parse(wire(1,1,1),false);});
    reject([]{parse(wire(1,1,1),true,false);});
    reject([]{parse("chat32-v1 1 1 1 1 42 1 .95 4 64 1");});
    reject([]{parse("1 1 1 1 42 1 .95 4 64 1");});
    reject([]{parse("chat128-v1 1 1 1 1 42 1 .95 0 64 1",false);});
    reject([]{parse("chat128-v1 1 1 1 1 42 1 .95 6 64 1");});
    reject([]{parse(wire(1,129,17));});
    reject([]{parse("chat128-v1 1 1 1 1 42 1 .95 7 64 1");});
    reject([]{parse("chat128-v1 1 1 1 1 42 1 .95 4 21 1");});
    reject([]{parse("chat128-v1 1 1 1 1 -1 1 .95 8 20 1");});
    auto greedy=parse("chat128-v1 1 3 1 17 -1 1 .95 7 20 1");
    for(int limit=1;limit<=128;++limit) {
        greedy.limit=limit;
        for(int used=1;used<limit;++used) {
            const int n=round_width(greedy,used,true);
            require(n==std::min(8-used%8,limit-used) && n>=1 && n<=8 &&
                    262016+used-1+n<target_capacity,"greedy verification gate");
        }
    }
    require(parse(wire(262143,1,2051)).tokens.size()==262143,"last prompt position");
    reject([]{parse(wire(262144,1,2048));});
    reject([]{parse(wire(262143,2,2051));});
    reject([]{parse(wire(262017,128,2063));});

    // The final tile must be replayed even when all prompt tokens match.
    auto prior=parse(wire(262016,128,2062));
    require(parse(wire(262015,128,2065)).limit==128,"long tail gates");
    auto next=parse(wire(262080,64,2055));
    const int keep=262016-128;
    require(reusable_prompt(prior,next,true)==keep,"replay final tile");
    require(!reusable_prompt(next,prior,true),"shrinking wrapped history");
    next.tokens[keep-1]=1;
    require(!reusable_prompt(prior,next,true),"overwritten window");
    std::array<int,ring_size> cache{};
    for(int i=0;i<target_capacity-1;++i) cache[cache_slot(i,true)]=i;
    for(int i=keep-window;i<keep;++i) require(cache[cache_slot(i,true)]==i,"retained window");

    // Include the last tile, which is injected when the first proposal starts.
    require(draft_block_needed(0) && draft_block_needed(ring_size-1) &&
            !draft_block_needed(ring_size),"draft ring boundary");
    for(int prompt:{window,ring_size,ring_size+127,ring_size+128,16540,60097,245633,262016,262143}) {
        cache.fill(-1);
        for(int pos=0;pos<prompt;) {
            const int end=pos+prompt_width(prompt-pos,true);
            if(draft_block_needed(prompt-end))
                for(int j=pos;j<end;++j) cache[cache_slot(j,true)]=j;
            pos=end;
        }
        for(int i=std::max(0,prompt-ring_size);i<prompt;++i)
            require(cache[cache_slot(i,true)]==i,"draft prefix coverage");
    }

    Prefix prefix;
    for(int n:{32,64,128}) {
        reject([&]{prefix.begin(n,draft_capacity);});
        prefix.begin(n,target_capacity);
        prefix.commit(0);
    }
    reject([&]{prefix.begin(96,target_capacity);});
    for(int i=0;i<target_capacity;i+=128) {
        prefix.begin(128,target_capacity);
        prefix.commit(128);
    }
    reject([&]{prefix.begin(1,target_capacity);});
    reject([]{accept(std::vector<int>(17),17,[](int){return 0;},[](int){return false;});});
}
