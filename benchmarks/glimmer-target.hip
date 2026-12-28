#include "models/glimmer/draft.cuh"
#include "glimmer-resident.hpp"
#ifdef ENGINE_GLIMMER_LONG
#include "glimmer-production.hpp"
#include "models/glimmer/tp_device.cuh"
#include "models/glimmer/vision.cuh"
#endif
#include "models/glimmer/pipeline.hpp"
#include "models/glimmer/visibility.hpp"
#include <cstdlib>
#include <functional>
#include <optional>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <thread>

namespace {
using namespace engine::glimmer;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;

void marker(const std::string &name) {
    std::ofstream file(name);
    file.close();
    require(bool(file),"marker");
}
void check_markers(int first,int end) {
    for(int i=first;i<end;++i)
        require(!fs::exists("permit"+std::to_string(i)) && !fs::exists("done"+std::to_string(i)),"stale marker");
}
void wait(int seq) {
    auto permit="permit"+std::to_string(seq);
    for(int i=0;i<150 && !fs::exists(permit) && !fs::exists("hold");++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    require(fs::exists("go") && fs::exists(permit) && !fs::exists("hold"),"release");
}
void exact(std::ifstream &ref,const Row &x,const char *name,int layer) {
    Row y(x.size());
    require(bool(ref.read(reinterpret_cast<char *>(y.data()),x.size()*4)),"missing reference");
    if (std::memcmp(x.data(),y.data(),x.size()*4)) {
        std::ofstream("mismatch.bin",std::ios::binary).write(reinterpret_cast<const char *>(x.data()),x.size()*4);
        throw std::runtime_error(std::string(name)+" layer "+std::to_string(layer));
    }
}
struct Reference {
    std::vector<int> tokens,choices;
    Row logits;
    explicit Reference(std::ifstream &file,int n,int prompt=0):tokens(n),choices(n),logits(n*vocab) {
        for(int i=0;i<n;++i) {
            require(bool(file.read((char*)&tokens[i],4).read((char*)&choices[i],4)
                             .read((char*)&logits[i*vocab],4*vocab)),"row");
            require(tokens[i]>=0 && tokens[i]<vocab && (i<(prompt?prompt:3) || tokens[i]==choices[i-1]),"continuation");
            if(prompt && i>=prompt-1 && stop_token(choices[i])) {
                tokens.resize(i+1);
                choices.resize(i+1);
                logits.resize((i+1)*vocab);
                break;
            }
        }
    }
    void compare(const Row &scores,int start,int n) const {
        require(start>=0 && n>0 && start+n<=int(tokens.size()) && scores.size()>=size_t(n*vocab),"comparison");
        if(std::memcmp(scores.data(),&logits[start*vocab],4*n*vocab)) {
            std::ofstream("mismatch.bin",std::ios::binary).write((const char*)scores.data(),scores.size()*4);
            throw std::runtime_error("Glimmer logits at "+std::to_string(start));
        }
    }
};

void blocks(Target<Device> &target,Device &device,const Reference &ref,int seq,std::ifstream &state,bool timing) {
    auto ignore=[](const char*,int,const Row &){};
    std::vector<int> widths{1,2,4,8,16};
    if(timing && seq) std::reverse(widths.begin(),widths.end());
    for(int n:widths) {
        target.reset();
        std::vector<int> input(ref.tokens.begin(),ref.tokens.begin()+n);
        std::mt19937 rng(42);
        std::vector<int> choices;
        auto start=Clock::now();
        auto scores=target.verify(input,ignore);
        target.commit(n);
        for(int i=2;i<n;++i) choices.push_back(draw(&scores[i*vocab],seq?&rng:nullptr));
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        ref.compare(scores,0,n);
        require(std::equal(choices.begin(),choices.end(),ref.choices.begin()+2),"batch choices");
        if(!timing) {
            exact(state,device.read_taps(),"taps",n);
            for(int i=0;i<52;++i) for(bool value:{false,true})
                exact(state,device.cache(i,n,value),value?"V":"K",i);
        }
        std::printf("batch %d %d %lld\n",seq,n,(long long)ns);
    }
    if(timing) return;
    target.reset();
    auto wrong=ref.tokens;
    for(int i=3;i<16;++i) wrong[i]=(wrong[i]+1)%vocab;
    auto first=target.verify(wrong,ignore);
    ref.compare(first,0,3);
    target.commit(3);
    for(int n:{3,5,5}) {
        int pos=target.size();
        auto scores=target.verify({ref.tokens.begin()+pos,ref.tokens.begin()+pos+n},ignore);
        ref.compare(scores,pos,n);
        target.commit(n);
        exact(state,device.read_taps(),"retained taps",pos);
    }
    for(int i=0;i<52;++i) for(bool value:{false,true})
        exact(state,device.cache(i,16,value),value?"retained V":"retained K",i);
    puts("rollback passed");
}

constexpr std::array<int,6> depths{1,2,4,6,8,15};
constexpr std::array<int,6> comparison{0,1,2,2,1,0}, wider{0,4,6,6,4,0};
constexpr int trials=2*depths.size();

void generate(Target<Device> &target,Draft &draft,const Reference &ref,int seq,int depth,int limit,std::ifstream *stock) {
    auto ignore=[](const char*,int,const Row &){};
    target.reset();
    draft.reset();
    std::mt19937 rng(42);
    auto next=[&](const float *row){return draw(row,seq?&rng:nullptr);};
    auto prompt=target.verify({ref.tokens.begin(),ref.tokens.begin()+3},ignore);
    target.commit(3);
    ref.compare(prompt,0,3);
    int anchor=next(prompt.data()+2*vocab);
    require(anchor==ref.choices[2],"Glimmer anchor");
    if(stock) {
        auto input=draft.propose(anchor,depth+1,stock);
        std::printf("proposal %d %d",seq,depth);
        for(int id:input) std::printf(" %d",id);
        puts("");
        return;
    }
    while(target.size()<limit && !stop_token(anchor)) {
        int pos=target.size(),remaining=limit-pos;
        const auto start=Clock::now();
        auto input=depth?draft.propose(anchor,depth+1):std::vector<int>{anchor};
        auto proposed=Clock::now();
        auto scores=target.project(input,ignore);
        auto verified=Clock::now();
        auto tokens=accept(input,remaining,[&](int i){
            float *row=scores.data()+i*vocab;
            cap(row);
            return next(row);
        },stop_token);
        target.commit(tokens.size());
        anchor=tokens.back();
        auto end=Clock::now();
        ref.compare(scores,pos,tokens.size());
        require(input.front()==ref.tokens[pos] &&
                std::equal(tokens.begin(),tokens.end(),ref.choices.begin()+pos),"Glimmer continuation");
        auto ns=[](auto dt){return (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();};
        std::printf("round %d %d %d %lld %lld %lld",seq,depth,pos,ns(proposed-start),
                    ns(verified-proposed),ns(end-verified));
        for(int id:tokens) std::printf(" %d",id);
        puts("");
    }
    require(target.size()==limit || stop_token(anchor),"Glimmer termination");
}

long long nanos(Clock::time_point begin) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count();
}

// The final prompt release includes the first draw. Chat can request more decode releases.
void stream_request(Target<Device> &target,Draft *draft,const Request &r,int seq,
                    const std::function<void()> &next_release,std::ifstream *gold,bool full,bool chat,bool paired_prompt,
                    bool reuse=false,Pipeline *pipeline=nullptr) {
    const auto stop=chat?chat_stop:stop_token;
    if(!reuse) {
        target.reset();
        if(draft) draft->reset();
    }
    std::mt19937 rng(r.seed);
    auto sample=[&](float *row){return draw(row,r.seed<0?nullptr:&rng,r.sampling,r.top_k);};
    auto ignore=[](const char*,int,const Row &){};
    const int prompt=int(r.tokens.size());
    std::unique_ptr<Reference> ref;
    if(gold) {
        ref=std::make_unique<Reference>(*gold,prompt+r.limit-1,prompt);
        require(std::equal(r.tokens.begin(),r.tokens.end(),ref->tokens.begin()),"Glimmer prompt IDs");
    }
    int emitted=0,anchor=-1;
    auto emit=[&](int id) {
        if(ref) require(ref->choices.at(prompt-1+emitted)==id,"Glimmer stream choice");
        std::printf("token %d %d %d\n",seq,emitted++,id);
        anchor=id;
    };
    auto check_draws=[&] {
        if(!ref && !reuse) return;
        std::mt19937 expected(r.seed);
        // Each uniform double consumes two mt19937 outputs in the pinned sampler.
        if(r.seed>=0) expected.discard(2*emitted);
        require(rng==expected,"Glimmer sampler position");
    };
    long long prefill=0;
#ifdef ENGINE_GLIMMER_LONG
    const int end=pipeline?mirror_end(prompt,target.size()):0;
#else
    constexpr int tile=2*block_size;
    const int end=pipeline && !target.size() && prompt>=window ? (prompt-1)/tile*tile : 0;
#endif
    if(end) {
        next_release();
        auto start=Clock::now();
        pipeline->prime(r.tokens);
        prefill=nanos(start);
        if(pipeline->three()) {
            next_release();
            start=Clock::now();
            pipeline->fill(r.tokens);
            prefill+=nanos(start);
        }
    }
    for(int pos=target.size();pos<prompt;) {
        next_release();
        const int n=prompt_width(prompt-pos,paired_prompt);
        auto start=Clock::now();
        const bool final=pos+n==prompt;
        const auto projection=full?Projection::all:(final || ref?Projection::last:Projection::none);
        Row scores=pos<end ? pipeline->project(r.tokens,end,ignore,projection) :
            target.project({r.tokens.begin()+pos,r.tokens.begin()+pos+n},ignore,projection);
        target.commit(n);
        for(size_t i=0;i<scores.size();i+=vocab) cap(scores.data()+i);
        if(!final && r.depth) {
            if(draft_block_needed(prompt-pos-n)) draft->prefill();
            else draft->skip_prefill();
        }
        int id=final?sample(scores.data()+scores.size()-vocab):-1;
        prefill+=nanos(start);
        if(ref) ref->compare(scores,full?pos:pos+n-1,full?n:1);
        pos+=n;
        if(id>=0) emit(id);
        check_draws();
    }
    std::printf("prefill %d %d %lld\n",seq,prompt,prefill);
    while(emitted<r.limit && !stop(anchor)) {
        if(chat && emitted%chat_draws==0) next_release();
        const int pos=target.size(),remaining=r.limit-emitted;
        const int width=round_width(r,emitted,chat);
        auto start=Clock::now();
        // A single row at a gate overwrites the taps without calling propose().
        if(r.depth && width==1 && remaining>1) draft->prefill();
        auto input=width==1?std::vector<int>{anchor}:draft->propose(anchor,width);
#ifdef ENGINE_GLIMMER_LONG
        std::vector<int> winners;
        Row scores;
        const bool sampled=chat && !ref && r.seed>=0;
        if(chat && !ref && r.seed<0) winners=target.greedy(input,ignore);
        else scores=target.project(input,ignore,sampled?Projection::shortlist:Projection::all);
#else
        auto scores=target.project(input,ignore);
#endif
        auto tokens=accept(input,remaining,[&](int i){
#ifdef ENGINE_GLIMMER_LONG
            if(!winners.empty()) return winners[i];
            if(sampled) return target.sample_row(scores,i,rng,r.sampling,r.top_k);
#endif
            float *row=scores.data()+i*vocab;
            cap(row);
            return sample(row);
        },stop);
        target.commit(tokens.size());
        auto ns=nanos(start);
        if(ref) ref->compare(scores,pos,tokens.size());
        for(int id:tokens) emit(id);
        check_draws();
        std::printf("step %d %d %d %zu %lld\n",seq,pos,width,tokens.size(),ns);
    }
    require(!ref || prompt+emitted-1==int(ref->choices.size()),"Glimmer early stop");
    std::printf("finish %d %d %s\n",seq,emitted,stop(anchor)?"stop":"limit");
}

void verify_devices(const Visibility &visibility) {
    int devices=0;
    engine::hip::check(hipGetDeviceCount(&devices));
    visibility.verify(devices,[](int ordinal) {
        char bdf[32]{};
        engine::hip::check(hipDeviceGetPCIBusId(bdf,sizeof(bdf),ordinal));
        return std::string(bdf);
    });
}

void check_memory(size_t reserve) {
    size_t available,total;
    engine::hip::check(hipMemGetInfo(&available,&total));
    require((available>>20)>reserve && available<=total,"memory");
}

#ifdef ENGINE_GLIMMER_LONG
// Match the supervisor's additional KV and workspace reservation in MiB.
constexpr size_t long_reserve=14520-3712-1145;

void run_production(const char *path,const char *draft_path) {
    const auto bdfs=std::getenv("ENGINE_GLIMMER_BDFS");
    require(bdfs,"Glimmer production requires an explicit BDF");
    const bool tp2=std::string_view(bdfs).find(',')!=std::string_view::npos;
    const Visibility visibility(bdfs,true,tp2,false);
    const int limit=production::reply_limit(std::getenv("ENGINE_GLIMMER_MAX_OUTPUT_TOKENS"));
    const int step=production::checkpoint_step(std::getenv("ENGINE_GLIMMER_CHECKPOINT_STEP"));
    const int slots=production::cache_slots(std::getenv("ENGINE_GLIMMER_CACHE_SLOTS"));
    const int cache_ram_gb=production::cache_ram_gb(std::getenv("ENGINE_GLIMMER_CACHE_RAM_GB"));
    const int conc=production::max_concurrent(std::getenv("ENGINE_GLIMMER_MAX_CONCURRENT"));
    const bool cache_generated=production::cache_generated(std::getenv("ENGINE_GLIMMER_CACHE_GENERATED"));
    resident::start_production();
    Source src(path,"layout.txt"),weights(draft_path,"draft.txt",true);
    require(src.count==52,"Glimmer production model");
    verify_devices(visibility);
    if(tp2) {
        std::string lora_path;
        float lora_scale=1.f;
        if(const char *lp=std::getenv("ENGINE_GLIMMER_LORA"); lp && *lp) {
            lora_path=lp;
            if(const char *ls=std::getenv("ENGINE_GLIMMER_LORA_SCALE"); ls && *ls) {
                lora_scale=std::stof(ls);
            }
        }
        TpTarget target(path,src,conc,lora_path,lora_scale);
        TpDraft draft(target,draft_path,weights);
        draft.allocate_rings();
        std::unique_ptr<GlimmerVision> vision;
        if(const char *mmproj=std::getenv("ENGINE_GLIMMER_MMPROJ"); mmproj && *mmproj) {
            vision=std::make_unique<GlimmerVision>(mmproj,target.r[0]->stream.get());
        }
        resident::synchronize();
        resident::quiet();
        resident::publish("ready");
        resident::admit_production();
        auto check_fn=[]{
            require(resident::regular("ready") && resident::regular("go") && !resident::present("hold"),
                    "Glimmer production release");
            engine::hip::check(engine::hip::cleanup_status);
        };
        if(conc>1) production::serve_concurrent(STDIN_FILENO,limit,target,draft,check_fn,conc,step,slots,vision.get(),cache_ram_gb);
        else production::serve(STDIN_FILENO,limit,target,draft,check_fn,step,cache_generated,slots);
        return;
    }
    Device device(src.count,false,0);
    Target<Device> target(device,src);
    Draft draft(target,weights);
    draft.allocate_rings();
    check_memory(long_reserve);
    resident::synchronize();
    resident::quiet();
    resident::publish("ready");
    resident::admit_production();
    production::serve(STDIN_FILENO,limit,target,draft,[]{
        require(resident::regular("ready") && resident::regular("go") && !resident::present("hold"),
                "Glimmer production release");
        engine::hip::check(engine::hip::cleanup_status);
    },step,cache_generated,slots);
}
#endif

std::optional<int> run(const char *path,const char *draft_path,bool paired_prompt,bool service,bool mirror,bool triple) {
    const Visibility visibility(std::getenv("ENGINE_GLIMMER_BDFS"),service,mirror,triple);
    Source src(path,"layout.txt");
    const bool control=src.count==4;
    std::ifstream gold("gold.bin",std::ios::binary),traces;
    std::string mode;
    if(fs::exists("trial.txt")) {
        std::ifstream trial("trial.txt");
        require(!control && (trial>>mode) && (trial>>std::ws).eof() && !trial.bad(),"trial");
    }
    const bool paired=mode=="paired" || mode=="wide";
    const auto &order=mode=="wide"?wider:comparison;
#ifdef ENGINE_GLIMMER_LONG
    require(mode==(mirror?"resident32-cache-mirror-v1":"resident128-cache-v1"),"Glimmer long service profile");
    const bool reuse=true,session=true;
#else
    require(triple==(mode=="resident32-cache-three-v1") &&
            mirror==(triple || mode=="resident32-cache-mirror-v1") && (!mirror || draft_path),"Glimmer mirror profile");
    const bool reuse=mirror || mode=="resident-cache-v1" || mode=="resident32-cache-v1";
    const bool session=reuse || mode=="resident" || mode=="resident32-v1";
    require(!service || session,"Glimmer service profile");
    require(paired_prompt==(mirror || mode=="chat32-v1" || mode=="resident32-v1" || mode=="resident32-cache-v1"),"Glimmer chat profile");
#endif
    if(session) resident::start(service);
    const bool chat=session || mode=="chat" || paired_prompt, live=mode=="request" || chat;
    const bool serving=live || mode=="audit" || mode=="last";
    if(chat) check_markers(trials,chat_gates);
    std::vector<Request> batch;
    if(serving && !session) {
        std::ifstream input("requests.txt");
        batch=requests(input,draft_path!=nullptr,chat,paired_prompt);
    }
    const bool spec=paired || mode=="draft" || mode=="sweep" || mode=="reverse" || (serving && draft_path);
    require(spec || serving || mode.empty() || mode=="batch" || mode=="timing","Glimmer mode");
    require(spec==(draft_path!=nullptr),"Glimmer trial");
    if(mode=="draft") traces.open("stock.bin",std::ios::binary);
    if(mode=="batch") traces.open("state.bin",std::ios::binary);
    if(control) traces.open("traces.bin",std::ios::binary);
    require((gold || live) && (!(control || mode=="batch" || mode=="draft") || traces),"references");
    verify_devices(visibility);
    Device device(src.count,spec && !chat,0);
    Target<Device> target(device,src);
    std::unique_ptr<Draft> draft;
    if(spec) {
        Source weights(draft_path,"draft.txt",true);
        draft=std::make_unique<Draft>(target,weights);
    }
#ifdef ENGINE_GLIMMER_LONG
    check_memory(long_reserve);
#else
    check_memory(control?28000:spec && !chat?15000:14520);
#endif
    if(session) {
        std::unique_ptr<Pipeline> pipeline;
        if(mirror) pipeline=std::make_unique<Pipeline>(target,triple);
        resident::synchronize();
        resident::quiet();
        resident::publish("ready");
        std::optional<Request> previous;
        for(int seq=0;resident::next_request(service);++seq) {
            resident::Exchange exchange(seq,service);
            auto request=exchange.read_request(bool(draft),paired_prompt);
            if(reuse) {
                const int keep=previous?reusable_prompt(*previous,request,paired_prompt):0;
                target.rewind(keep);
                if(draft) draft->rewind(keep);
                std::printf("Glimmer cached %d %d\n",seq,keep);
                resident::flush();
            }
            exchange.ready();
            stream_request(target,draft.get(),request,0,[&]{exchange.next_release();},nullptr,false,true,paired_prompt,reuse,pipeline.get());
            exchange.done();
            if(reuse) previous=std::move(request);
            resident::quiet();
            std::printf("Glimmer idle %d\n",seq);
            resident::flush();
        }
        return std::nullopt;
    }
    marker("ready");
    if(serving) {
        int release=0;
        auto next_release=[&] {
            if(release) marker("done"+std::to_string(release-1));
            wait(release++);
        };
        for(size_t i=0;i<batch.size();++i)
            stream_request(target,draft.get(),batch[i],i,next_release,live?nullptr:&gold,mode=="audit",chat,paired_prompt);
        require(live || gold.peek()==EOF,"extra stream reference");
        return release-1;
    }
    int gates=spec?trials:2;
    for(int trial=0;trial<gates;++trial) {
        wait(trial);
        int seq=trial%2;
        if(spec && trial>0 && seq==0) gold.seekg(0);
        target.reset();
        Reference ref(gold,mode.empty()?5:16);
        if(spec) {
            int index=(mode=="reverse"?trials-1-trial:trial)/2;
            generate(target,*draft,ref,seq,paired?order[index]:depths[index],
                     paired?16:9,mode=="draft"?&traces:nullptr);
        } else if(!mode.empty()) blocks(target,device,ref,seq,traces,mode=="timing");
        else {
            std::mt19937 rng(42);
            for(int pos=0;pos<5;++pos) {
                int n=0;
                const auto start=Clock::now();
                auto scores=target.step(ref.tokens[pos],[&](const char *name,int layer,const Row &x){
                    if(control) { exact(traces,x,name,layer);++n; }
                });
                int choice=pos<2 ? -1 : draw(scores.data(),seq?&rng:nullptr);
                auto dt=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                ref.compare(scores,pos,1);
                require(choice==ref.choices[pos],"choice");
                std::printf("verified %d %d %d %d %d %lld\n",seq,pos,ref.tokens[pos],choice,n,(long long)dt);
            }
        }
        if(trial+1<gates) marker("done"+std::to_string(trial));
    }
    require(gold.peek()==EOF && (!traces.is_open() || traces.peek()==EOF),"extra reference");
    return gates-1;
}
}
int main(int argc,char **argv) try {
    require(!std::setvbuf(stdout,nullptr,_IOLBF,0),"stdout");
    require(argc==3 || argc==4,"guard");
    const std::string flag=argv[1];
    std::optional<int> last;
#ifdef ENGINE_GLIMMER_LONG
    const bool production=flag=="--serve-production";
    const bool mirror=flag=="--guarded-serve128-mirror-v1";
    require((production || mirror || flag=="--guarded-serve128-v1") && argc==4,"Glimmer long requires resident128 with draft");
    constexpr bool triple=false,service=true,paired_prompt=true;
    if(production) run_production(argv[2],argv[3]);
    else
#else
#ifdef ENGINE_GLIMMER_F16
    require(flag=="--guarded-serve32-v1" && argc==4,"Glimmer F16 requires single-card resident32 with draft");
#endif
    const bool triple=flag=="--guarded-serve32-three-v1";
    const bool mirror=triple || flag=="--guarded-serve32-mirror-v1";
    const bool service=mirror || flag=="--guarded-serve-v1" || flag=="--guarded-serve32-v1";
    const bool paired_prompt=mirror || flag=="--guarded-chat32-v1" || flag=="--guarded-serve32-v1";
    require(service || paired_prompt || flag=="--guarded","guard");
#endif
    {
        for(auto name:{"ready","go","hold"}) require(!fs::exists(name),"stale marker");
        check_markers(0,trials);
        last=run(argv[2],argc==4?argv[3]:nullptr,paired_prompt,service,mirror,triple);
    }
    engine::hip::check(engine::hip::cleanup_status);
    if(last) marker("done"+std::to_string(*last));
    else resident::publish("closed");
    puts("Glimmer passed");
    if(!last) resident::flush();
    return 0;
} catch(const std::exception &e) {std::fprintf(stderr,"Glimmer failed %s\n",e.what());return 1;}
