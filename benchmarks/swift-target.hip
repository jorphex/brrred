#include "hip/decode.hpp"
#include "hip/draft.hpp"
#include "swift-io.hpp"
#include "swift-production.hpp"
#include "models/glimmer/visibility.hpp"
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

namespace {
namespace control=engine::frames;
using namespace engine::swift;
using engine::hip::Buffer;
using engine::hip::Stream;
using engine::hip::check;

void exact(const Stream &stream, const Buffer<float> &buf, size_t n, std::ifstream &gold, const char *tag) {
    std::vector<float> actual(n), expected(n);
    buf.read(stream, actual.data(), n);
    if (!gold.read(reinterpret_cast<char *>(expected.data()), n*sizeof(float))) throw std::runtime_error(tag);
    if (std::memcmp(actual.data(), expected.data(), n*sizeof(float))) {
        std::ofstream("mismatch.bin",std::ios::binary).write(reinterpret_cast<char *>(actual.data()),n*sizeof(float));
        throw std::runtime_error(tag);
    }
    std::printf("%s %zu bitwise exact\n", tag, n);
}

void bridge(Weights &weights, const Stream &first) {
    std::ifstream ids("ids.txt"), gold("bridge.bin", std::ios::binary);
    auto table = weights.table();
    Buffer<float> input(tokens*8192), ple(tokens*hidden);
    Device second(1);
    Stream last(1);
    Buffer<float> incoming(tokens*8192);
    Bridge link;
    for (int n : {7,7,7,4,1}) {
        float x[tokens][8192], y[tokens*hidden];
        for (int j = 0; j < n; ++j) {
            int token, prev, older;
            if (!(ids >> token >> prev >> older)) throw std::runtime_error("Swift input");
            weights.embedding(token, x[j]);
            auto row = table.lookup(token, prev, older);
            std::copy(row.begin(), row.end(), y+j*hidden);
        }
        {
            Device source(0);
            input.upload(first, &x[0][0], n*8192);
            ple.upload(first, y, n*hidden);
            exact(first, input, n*8192, gold, "hc_init");
            exact(first, ple, n*hidden, gold, "ple");
        }
        check(hipMemsetAsync(incoming.data(), 255, incoming.size()*sizeof(float), last.get()));
        link.send(first, input, last, incoming, n);
        exact(last, incoming, n*8192, gold, "transfer");
        if (n < tokens) {
            std::vector<float> tail((tokens-n)*8192);
            incoming.read(last, tail.data(), tail.size(), n*8192);
            const auto *raw = reinterpret_cast<const unsigned char *>(tail.data());
            if (!std::all_of(raw,raw+tail.size()*sizeof(float),[](unsigned char b){return b==255;}))
                throw std::runtime_error("Swift transfer tail");
        }
    }
    ids >> std::ws;
    if (!ids.eof() || gold.peek()!=EOF || gold.bad()) throw std::runtime_error("Swift extra rows");
}

void free_space(int device, const char *phase, size_t minimum) {
    Device card(device);
    size_t available,total;
    check(hipMemGetInfo(&available,&total));
    if (phase) std::printf("device %d %s %zu MiB free\n",device,phase,available>>20);
    if ((available>>20)<minimum || available>total) throw std::runtime_error("Swift memory budget");
}

void release() {
    marker("ready");
    for (int i=0; i<150 && !present("permit0") && !present("hold"); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (!present("go") || !present("permit0") || present("hold")) throw std::runtime_error("missing release");
}

struct Proposer {
    Decode &target;
    const Weights &weights;
    const DraftView &draft;
    Buffer<float> &taps;
    Conditioner &condition;
    DraftBlock &block;
    std::vector<float> &noise;
    DraftPath path{};

    void inject(int count) {
        const auto &s=target.output_stream();
        for (int i=0;i<count;i+=tokens) {
            int n=std::min(tokens,count-i);
            target.taps(taps,i);
            condition.run(s,draft,taps,n);
            block.inject(s,draft,condition.output,n);
        }
    }

    void propose(int anchor,int width) {
        float embedding[8192];
        weights.embedding(anchor,embedding);
        std::copy_n(embedding,hidden,noise.begin());
        const auto &s=target.output_stream();
        block.predict(s,draft,noise.data(),target.output_weights(),width);
        block.select(s,draft,anchor,path);
    }
};

void generate(Decode &target, const std::vector<Request> &batch, bool verify,Proposer *draft=nullptr,int depth=0) {
    if ((depth!=0 && depth!=2 && depth!=4 && depth!=6) || (depth && !draft)) throw std::invalid_argument("DFlash depth");
    std::ifstream ids, gold;
    if (verify) {
        ids.open(draft?"choices.txt":"expected.txt");
        gold.open("generation.bin",std::ios::binary);
    }
    std::vector<float> scores(vocab), expected(vocab);
    int index = 0;
    for (const Request &req : batch) {
        target.reset();
        if (depth && req.prompt.size()+req.limit>size_t(target.context.draft)) throw std::invalid_argument("DFlash short request");
        bool active=depth && req.limit>2;
        if (active) draft->block.reset();
        auto ignore = [](const Stream &,const Buffer<float> &,int) {};
        const int length=req.prompt.size();
        int width=0;
        for (int i=0; i<length; i+=width) {
            width=target.context.prompt_width(i,length-i);
            target.consume(req.prompt.data()+i,width,ignore);
            if (active) draft->inject(width);
        }
        Sampler sampler{req.sampling,{}};
        for (int id:req.prompt) sampler.accept(id);
        std::mt19937 rng(req.seed), control(rng);
        int row=-1;
        for (int j=0; j<req.limit; ++j) {
            if (row<0) target.project();
            else if (!row) target.project_batch();
            const int score_row=std::max(row,0);
            Fallback fallback;
            int next=target.pick(req.seed<0 ? nullptr : &rng,fallback,scores,sampler,score_row);
            if (verify) {
                if (fallback==Fallback::none) target.read(scores,score_row);
                int want;
                if (!read_number(ids,want) || !gold.read(reinterpret_cast<char *>(expected.data()),vocab*sizeof(float)) ||
                    std::memcmp(scores.data(),expected.data(),vocab*sizeof(float)) || next!=want ||
                    next!=sample(scores,req.seed<0 ? nullptr : &control,sampler) || rng!=control)
                    throw std::runtime_error("Swift generation mismatch at request " +
                                             std::to_string(index) + " row " + std::to_string(j));
            }
            // Only committed target choices enter history, even on draft rejection.
            sampler.accept(next);
            if (std::printf("token %d %d %d\n",index,j,next)<0)
                throw std::runtime_error("Swift output");
            if (end_token(next) || j+1==req.limit) break;
            if (row>=0) {
                if (row+1<width && next==draft->path.ids[row+1]) {
                    ++row;
                    continue;
                }
                target.retain(row+1);
                if (req.limit-j>2) draft->inject(row+1);
            }
            if (active && req.limit-j>2) {
                width=std::min(depth+1,req.limit-j-1);
                try {
                    draft->propose(next,width|1);
                } catch (const DraftTie &) {
                    if (verify) throw;
                    active=false;
                }
                if (active) {
                    if (verify) {
                        std::printf("round %d %d %d",index,j,width);
                        for (int i=0;i<width;++i) std::printf(" %d",draft->path.ids[i]);
                        std::puts("");
                    }
                    target.consume(draft->path.ids,width,ignore);
                    row=0;
                    continue;
                }
            }
            target.consume(&next,1,ignore);
            row=-1;
        }
        ++index;
    }
    if (verify) {
        ids>>std::ws;
        if (!ids.eof() || ids.bad() || gold.peek()!=EOF || gold.bad())
            throw std::runtime_error("Swift trailing generation reference");
    }
}

void replay(Decode &target, bool prompt) {
    std::ifstream layers("layers.bin",std::ios::binary), ids("expected.txt");
    std::ofstream timings("steps.txt"), selections("selection.txt");
    std::vector<float> logits(vocab), expected(vocab);
    for (int c=0; c<4; ++c) {
        std::ifstream gold(c<2?"greedy.bin":"seed.bin",std::ios::binary);
        std::mt19937 rng(42), control(42);
        constexpr int prompts[2][tokens]={{3710,369,220,22,10,20,30},{727,4752,1201,7621,19490,1590,198}};
        int token=727;
        target.reset();
        for (int pos=0; pos<8; ++pos) {
            const int width=prompt && pos==0 ? tokens : 1;
            const bool trace=!prompt && c==0 && pos==0;
            int want;
            if (!read_number(ids,want) || !gold.read(reinterpret_cast<char *>(expected.data()),vocab*4))
                throw std::runtime_error("Swift reference");
            const auto begin=std::chrono::steady_clock::now();
            const int *input = width==1 ? &token : prompts[c/2];
            target.consume(input,width,[&](const Stream &s,const Buffer<float> &buf,int index) {
                if (trace) exact(s,buf,8192,layers,("residual "+std::to_string(index)).c_str());
            });
            token=input[width-1];
            target.project();
            if (trace) {
                exact(target.output_stream(),target.mixed(),hidden,layers,"head");
                if (layers.peek()!=EOF || layers.bad()) throw std::runtime_error("Swift trailing reference");
            }
            const bool seeded=c>=2;
            Fallback fallback;
            int next=target.pick(seeded?&rng:nullptr,fallback,logits);
            const auto elapsed=std::chrono::steady_clock::now()-begin;
            // The harness still compares every logit, including compact successes.
            if (fallback==Fallback::none) target.read(logits);
            const auto read_elapsed=std::chrono::steady_clock::now()-begin;
            selections << c << ' ' << pos << ' ' << int(fallback) << ' '
                       << std::chrono::duration_cast<std::chrono::nanoseconds>(read_elapsed).count() << '\n';
            if (next!=sample(logits,seeded?&control:nullptr) || rng!=control)
                throw std::runtime_error("Swift selection mismatch");
            if (std::memcmp(logits.data(),expected.data(),vocab*4)) {
                std::ofstream("mismatch.bin",std::ios::binary).write(reinterpret_cast<char *>(logits.data()),vocab*4);
                throw std::runtime_error("Swift logits");
            }
            if (next!=want) throw std::runtime_error("Swift token");
            const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
            timings << c << ' ' << pos << ' ' << token << ' ' << next << ' ' << (trace?0:ns) << '\n';
            std::printf("step %d %d %d %d logits and id exact\n",c,pos,token,next);
            token=next;
        }
        if (gold.peek()!=EOF || gold.bad()) throw std::runtime_error("Swift extra logits");
    }
    selections.close();
    if (!selections) throw std::runtime_error("Swift selection log");
    timings.close();
    if (!timings) throw std::runtime_error("Swift timings");
    ids>>std::ws;
    if (!ids.eof()) throw std::runtime_error("Swift extra ids");
}

int start_production() {
    control::start_production("weights.txt");
    const auto bdfs=std::getenv("ENGINE_GLIMMER_BDFS");
    control::require(bdfs,"Swift production requires two BDFs");
    const engine::glimmer::Visibility visibility(bdfs,true,true,false);
    int devices;
    check(hipGetDeviceCount(&devices));
    visibility.verify(devices,[](int ordinal) {
        char bdf[32]{};
        check(hipDeviceGetPCIBusId(bdf,sizeof(bdf),ordinal));
        return std::string(bdf);
    });
    return production::reply_limit(std::getenv("ENGINE_SWIFT_MAX_OUTPUT_TOKENS"));
}

void serve_production(int maximum,Decode &target,Proposer &draft) {
    check(hipDeviceSynchronize());
    check(engine::hip::cleanup_status);
    control::quiet();
    control::publish("ready");
    control::admit_production();
    production::serve(STDIN_FILENO,maximum,target,draft,[]{
        control::require(control::regular("ready") && control::regular("go") && !control::present("hold"),
                         "Swift production release");
        check(engine::hip::cleanup_status);
    });
}

void run_draft(Decode &target,const Weights &weights,const char *path,
               const std::vector<Request> &batch,int depth,int maximum) {
    const auto &stream=target.output_stream();
    std::ifstream file(path,std::ios::binary),index("draft.txt");
    DraftWeights draft(stream,file,index);
    Buffer<float> taps(tokens*5*hidden);
    Conditioner condition;
    DraftBlock block(target.context);
    if (maximum) target.reserve_checkpoint();
    free_space(0,maximum ? nullptr : "loaded",4096);
    free_space(1,maximum ? nullptr : "loaded",4096);
    if (!maximum) release();
    std::vector<float> noise(tokens*hidden);
    float row[8192];
    weights.embedding(248077,row);
    for (int t=1;t<tokens;++t) std::copy_n(row,hidden,noise.begin()+t*hidden);
    Proposer session{target,weights,draft.weights,taps,condition,block,noise};
    if (maximum) return serve_production(maximum,target,session);
    if (depth) {
        generate(target,batch,false,&session,depth);
        return;
    }

    std::ifstream encoder("encoder.bin",std::ios::binary);
    std::vector<unsigned char> readback(8u<<20);
    transfer_draft(file,[&](size_t pos,const unsigned char *src,size_t n){
        draft.storage().read(stream,readback.data(),n,pos);
        if (std::memcmp(src,readback.data(),n)) throw std::runtime_error("DFlash placement bytes");
    });
    std::puts("draft 420172800 bytes exact");
    std::ifstream gold("features.bin",std::ios::binary),scores("greedy.bin",std::ios::binary),ids("expected.txt");
    std::vector<float> actual(vocab),expected(vocab);
    int prompt[tokens]={3710,369,220,22,10,20,30},id=0;
    target.reset();
    for (int j=0;j<4;++j) {
        const int n=j?1:tokens;
        target.consume(j?&id:prompt,n,[](const Stream &,const Buffer<float> &,int){});
        target.taps(taps);
        exact(stream,taps,n*5*hidden,gold,"features");
        condition.run(stream,draft.weights,taps,n);
        exact(stream,condition.output,n*hidden,encoder,"encoder");
        block.inject(stream,draft.weights,condition.output,n);
        target.project();
        Fallback fallback;
        id=target.pick(nullptr,fallback,actual);
        if (fallback==Fallback::none) target.read(actual);
        int want;
        if (!read_number(ids,want) || !scores.read(reinterpret_cast<char *>(expected.data()),vocab*4) ||
            std::memcmp(actual.data(),expected.data(),vocab*4) || id!=want || id!=sample(actual,nullptr))
            throw std::runtime_error("DFlash target control");
        std::printf("row %d token %d exact\n",j,id);
    }
    ids>>std::ws;
    if (encoder.peek()!=EOF || encoder.bad() || !ids.eof() || ids.bad() || scores.peek()!=EOF || scores.bad() || gold.peek()!=EOF || gold.bad())
        throw std::runtime_error("DFlash trailing reference");
    weights.embedding(id,row);
    std::copy_n(row,hidden,noise.begin());
    for (int n : {7,3,5}) {
        block.predict(stream,draft.weights,noise.data(),target.output_weights(),n);
        std::ifstream reference("draft.bin",std::ios::binary);
        exact(stream,block.logits,n*vocab,reference,"draft logits");
        if ((n==tokens && reference.peek()!=EOF) || reference.bad()) throw std::runtime_error("DFlash extra logits");
        DraftPath proposal;
        block.select(stream,draft.weights,id,proposal);
        std::vector<float> lattice(n*hidden);
        std::printf("proposal");
        for (int t=1;t<n;++t) {
            float *row=lattice.data()+t*hidden;
            std::copy_n(proposal.rows[t-1].ids,16,row);
            std::memcpy(row+16,proposal.scores[t-1],256*sizeof(float));
            std::printf(" %d",proposal.ids[t]);
        }
        std::puts("");
        if (n==tokens) {
            std::ofstream out("native.bin",std::ios::binary);
            out.write(reinterpret_cast<char *>(lattice.data()),lattice.size()*sizeof(float));
            out.close();
            if (!out) throw std::runtime_error("DFlash selector capture");
        }
        std::ifstream pairs("pairs.bin",std::ios::binary);
        std::vector<float> saved(lattice.size());
        if (!pairs.read(reinterpret_cast<char *>(saved.data()),saved.size()*sizeof(float)) ||
            (n==tokens && pairs.peek()!=EOF) || pairs.bad() || std::memcmp(saved.data(),lattice.data(),saved.size()*sizeof(float)))
            throw std::runtime_error("DFlash selector repeat");
        const int path_ids[tokens]={20,283,220,16,17,13,271};
        if (!std::equal(proposal.ids,proposal.ids+n,path_ids)) throw std::runtime_error("DFlash path");
    }
    std::ifstream input("requests.txt");
    const auto cases=requests(input);
    for (int depth : {0,2,4,6}) {
        std::printf("depth %d\n",depth);
        generate(target,cases,true,&session,depth);
    }
}

void run(const char *first, const char *second, const std::string &mode,const char *draft) {
    for (auto name : {"ready", "go", "permit0", "hold", "done0"})
        if (present(name)) throw std::runtime_error("stale control marker");
    const int maximum=mode=="production" ? start_production() : 0;
    std::ifstream index("weights.txt");
    const Context context=[&] {
        if (maximum) return Context(Context::fast,fast_rows);
        if (!present("context.txt")) return Context{};
        std::ifstream input("context.txt");
        return read_context(input);
    }();
    Weights weights(index, first, second, context.indexed());
    std::vector<Request> batch;
    if (mode=="generate" || mode=="verify") {
        std::ifstream input("requests.txt");
        batch=requests(input,context);
    }
    int depth=0;
    if (mode=="generate") {
        if (present("depth.txt")!=bool(draft)) throw std::invalid_argument("Swift draft configuration");
        if (draft) {
            std::ifstream config("depth.txt");
            depth=draft_depth(config,batch,context);
        }
    }
    Stream stream(0);
    if (mode=="bridge") {
        release();
        bridge(weights,stream);
        return;
    }
    free_space(0,maximum ? nullptr : "start",25000);
    free_space(1,maximum ? nullptr : "start",25000);
    Decode target(weights,stream,context);
    if (draft) {
        run_draft(target,weights,draft,batch,depth,maximum);
        free_space(0,maximum ? nullptr : "end",4096);
        free_space(1,maximum ? nullptr : "end",4096);
        return;
    }
    free_space(0,"loaded",4096);
    free_space(1,"loaded",4096);
    release();
    if (batch.empty()) replay(target,mode=="prompt");
    else generate(target,batch,mode=="verify");
    free_space(0,"end",4096);
    free_space(1,"end",4096);
}
} // namespace

int main(int argc, char **argv) try {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    if (argc==5 && std::string(argv[1])=="--serve-production") {
        run(argv[2],argv[3],"production",argv[4]);
        engine::hip::check(engine::hip::cleanup_status);
        control::publish("closed");
        std::puts("Swift passed");
        return 0;
    }
    if ((argc!=5 && argc!=6) || std::string(argv[1])!="--guarded")
        throw std::invalid_argument("guarded Swift target only");
    const std::string mode=argv[2];
    if (mode!="generate" && (mode=="draft-check")!=(argc==6)) throw std::invalid_argument("Swift draft argument");
    if (mode!="draft-check" && mode!="bridge" && mode!="full" && mode!="prompt" && mode!="generate" && mode!="verify")
        throw std::invalid_argument("Swift target mode");
    run(argv[3],argv[4],mode,argv[5]);
    engine::hip::check(engine::hip::cleanup_status);
    engine::swift::marker("done0");
    std::puts("replay passed");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "target failed %s\n", e.what());
    return 1;
}
