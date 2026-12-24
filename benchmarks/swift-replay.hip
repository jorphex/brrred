#include "hip/layers.hpp"
#include <algorithm>
#include "swift-io.hpp"
#include "kernels/q8_verify.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <thread>
#include <type_traits>

namespace {
using namespace engine::swift;
using engine::hip::Buffer;
using engine::hip::Stream;
using engine::hip::Event;

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

template<class T = float>
std::vector<T> read(const std::string &name, size_t count) {
    std::ifstream f(name + ".bin", std::ios::binary);
    std::vector<T> data(count);
    f.read(reinterpret_cast<char *>(data.data()), count * sizeof(T));
    require(f.good() && f.peek() == EOF, name + " size");
    for (auto &v : data) {
        if constexpr (std::is_same_v<T, Weight>) require(std::isfinite(float(v.d)), name);
        else require(std::isfinite(float(v)), name);
    }
    return data;
}

template<class T>
void load(const Stream &s, Buffer<T> &out, const std::string &name) {
    auto host = read<T>(name, out.size());
    out.upload(s, host.data(), host.size());
    s.sync();
}

template<class T>
void untouched(const Stream &s, const Buffer<T> &out, size_t used, const std::string &name) {
    require(used <= out.size(), name+" extent");
    if (used == out.size()) return;
    std::vector<T> tail(out.size()-used);
    out.read(s, tail.data(), tail.size(), used);
    auto *raw = reinterpret_cast<const unsigned char *>(tail.data());
    require(std::all_of(raw, raw+tail.size()*sizeof(T), [](unsigned char x) { return x == 255; }),
            name+" inactive write");
}

// Prefix trials use a full seven-row reference. Independent batches have their own files.
struct Trace {
    const Stream &s;
    int count;
    Position position{63, 4, true};
    std::string tag{};
    size_t reference_rows() const { return tag.empty() ? tokens : count; }

    void rows(const Buffer<float> &out, const std::string &name, size_t full = 0,
              size_t offset = 0, int prefix = 0) const {
        const bool packed = full != 0;
        if (!packed) {
            require(out.size()%(prompt_rows+prefix)==0,name+" allocation");
            full = out.size()/(prompt_rows+prefix)*(tokens+prefix);
        }
        const size_t stride = full / (tokens+prefix);
        const size_t rows = prefix && !position.keep ? prefix : count+prefix;
        const size_t n = stride * rows;
        require(full % (tokens+prefix) == 0, name+" shape");
        auto gold = read(tag+name, tag.empty() ? full : n);
        std::vector<float> got(n);
        out.read(s, got.data(), n, offset);
        for (size_t i = 0; i < n; ++i)
            if (std::memcmp(&got[i], &gold[i], 4))
                throw std::runtime_error(name+" mismatch at "+std::to_string(i));
        if (!packed) untouched(s, out, n, name);
        std::printf("%s %zu bitwise exact\n", name.c_str(), n);
    }

    void state(const Buffer<float> &out) const {
        auto gold = read(tag+"d-after", out.size());
        std::vector<float> got(out.size());
        out.read(s, got.data(), got.size());
        require(!std::memcmp(got.data(), gold.data(), got.size()*4), "d-after");
        std::printf("d-after %zu bitwise exact\n", got.size());
    }

    void cache(const Buffer<_Float16> &out, const std::string &name) const {
        auto gold = read<uint16_t>(tag+name, out.size());
        if (tag.empty()) {
            for (int h = 0; h < 2; ++h)
                std::fill(gold.begin()+(h*256+position.start+count)*256, gold.begin()+(h+1)*65536, 0);
        }
        std::vector<_Float16> got(out.size());
        out.read(s, got.data(), got.size());
        require(!std::memcmp(got.data(), gold.data(), got.size()*2), name);
        std::printf("%s %zu bitwise exact\n", name.c_str(), got.size());
    }
};

void selection(const Stream &s) {
    std::ifstream f("suppressed.txt");
    auto mask = read_mask(f);
    Selection work;
    Buffer<float> logits(tokens*vocab);
    std::vector<Tile> groups(tokens*tiles);
    Pick best[tokens];
    for (std::string name : {"stock", "proposal"}) {
        auto x = read(name, tokens*vocab);
        logits.upload(s, x.data(), x.size());
        work.run(s, logits, tokens, false);
        work.picks.read(s, best, tokens, max_rows*256);
        work.run(s, logits, tokens, true);
        work.groups.read(s, groups.data(), groups.size());
        int misses = 0;
        for (int r = 0; r < tokens; ++r) {
            const float *row = x.data() + r*vocab;
            std::vector<int> ids(vocab);
            std::iota(ids.begin(), ids.end(), 0);
            auto higher = [&](int a, int b) {
                return row[a] == row[b] ? a < b : row[a] > row[b];
            };
            std::partial_sort(ids.begin(), ids.begin()+top_k+1, ids.end(), higher);
            require(best[r].id == ids[0] && !std::memcmp(&best[r].bits, row+ids[0], 4) &&
                    best[r].flags == unsigned(row[ids[0]] == row[ids[1]]), "greedy");
            const Tile *parts = groups.data()+r*tiles;
            for (int t = 0; t < tiles; ++t) {
                int local[chunk];
                for (int i = 0; i < chunk; ++i) local[i] = t+i*tiles;
                std::partial_sort(local, local+kept+1, local+chunk, higher);
                for (int j = 0; j <= kept; ++j) {
                    const Pick &p = parts[t].rank[j];
                    require(p.id == local[j] && !(p.flags & 2) &&
                            !std::memcmp(&p.bits, row+p.id, 4), "tile");
                }
            }
            Shortlist result;
            auto status = shortlist(parts, mask, result);
            if (status == Fallback::none) {
                for (int j = 0; j < top_k; ++j)
                    require(result.ids[j] == ids[j] && !std::memcmp(result.logits+j, row+ids[j], 4),
                            "top-20 mismatch");
            } else {
                std::printf("%s fallback row %d reason %d\n", name.c_str(), r, int(status));
                ++misses;
            }
        }
        require((misses != 0) == (name == "proposal"), "unexpected batch fallback");
        if (misses) {
            std::vector<float> full(x.size());
            logits.read(s, full.data(), full.size());
            require(!std::memcmp(full.data(), x.data(), x.size()*4), "full fallback");
        }
        std::printf("%s greedy and tiled selection exact, %d rows requiring fallback\n", name.c_str(), misses);
    }
}

void projection(const Stream &s) {
    // Exact integer activations give a unit Q8 scale, isolating the split reduction.
    constexpr int n = tokens*8192;
    std::vector<float> x(n);
    std::vector<Activation> a(n/32);
    for (int i = 0; i < n; ++i) {
        auto &b = a[i/32];
        b.data.d = 1;
        x[i] = b.qs[i%32] = i%32 ? (i*23)%255-127 : 127;
    }
    auto w = read<Weight>("hc_ffn_down_inject", 260*256);
    Buffer<Weight> weights(w.size());
    Buffer<float> input(n), output(tokens*260);
    Buffer<Activation> scratch(a.size());
    input.upload(s, x.data(), n);
    weights.upload(s, w.data(), w.size());
    split_dense(s, weights, input, scratch, output);
    std::vector<float> got(output.size());
    output.read(s, got.data(), got.size());
    for (int row = 0; row < 260; ++row) {
        float lanes[32][tokens]{};
        for (int lane = 0; lane < 32; ++lane)
            engine::verify_q8_lane<tokens,true>(w.data()+256*row, a.data(), 256, 256, lane, lanes[lane]);
        for (int step = 1; step < 32; step *= 2)
            for (int i = 0; i < 32; i += 2*step)
                for (int j = 0; j < tokens; ++j) lanes[i][j] += lanes[i+step][j];
        for (int j = 0; j < tokens; ++j)
            require(!std::memcmp(&got[260*j+row], &lanes[0][j], 4), "split projection");
    }
    std::puts("8192 x 260 split projection, 1820 bitwise exact");
}

void load_moe(const Stream &s, Moe &m, const std::string &prefix) {
    load(s, m.router, prefix + "ffn_gate_inp");
    load(s, m.shared_gate, prefix + "ffn_gate_inp_shexp");
    for (auto w : {&m.shared, &m.routed}) {
        std::string suffix = w == &m.shared ? "_shexp" : "_exps";
        load(s, w->gate, prefix + "ffn_gate"+suffix);
        load(s, w->up, prefix + "ffn_up"+suffix);
        load(s, w->down, prefix + "ffn_down"+suffix);
    }
}

void check_moe(const Trace &trace, Moe &m, const std::string &prefix) {
    trace.rows(m.logits, prefix + "logits");
    trace.rows(m.scores, prefix + "scores");
    trace.rows(m.weights, prefix + "weights");
    trace.rows(m.mid, prefix + "mid", slots*inner);
    trace.rows(m.down, prefix + "down", slots*hidden);
    trace.rows(m.down, prefix + "shared", tokens*hidden, trace.count*ranks*hidden);
    if (trace.count < tokens) {
        untouched(trace.s, m.mid, trace.count*(ranks+1)*inner, "mid");
        untouched(trace.s, m.down, trace.count*(ranks+1)*hidden, "down");
    }
    trace.rows(m.mixed, prefix + "mixed");
    trace.rows(m.gated, prefix + "gated");
    trace.rows(m.output, prefix + "output");
}

void layer(const Stream &s, bool profile) {
    Moe m;
    load_moe(s, m, "");
    auto input = read("input", tokens*hidden);
    m.input.upload(s,input.data(),input.size());
    for (auto *b : {&m.logits, &m.scores, &m.weights, &m.mixed, &m.gated, &m.output})
        engine::hip::check(hipMemsetAsync(b->data(),255,b->size()*sizeof(float),s.get()));
    s.sync();
    Event e[5];
    m.run(s, tokens, profile ? &e : nullptr);
    check_moe({s, tokens}, m, "");
    if (!profile) return;
    std::printf("first ms %.6f\n", e[4].since(e[0]));
    for (int i = 0; i < 9; ++i) {
        m.run(s, tokens, &e);
        s.sync();
        std::printf("ms route %.6f expand %.6f down %.6f combine %.6f total %.6f\n",
            e[1].since(e[0]), e[2].since(e[1]), e[3].since(e[2]), e[4].since(e[3]), e[4].since(e[0]));
    }
    check_moe({s, tokens}, m, "");
}

void initialize(const Trace &trace, Buffer<_Float16> &cache, const std::string &name) {
    const int start = trace.position.start;
    const auto prefix = read<_Float16>(trace.tag+name+"-prefix", 2*start*256);
    std::vector<_Float16> state(cache.size(), 0);
    for (int h = 0; h < 2; ++h) {
        std::copy_n(prefix.data()+h*start*256, start*256, state.data()+h*65536);
        std::fill_n(state.data()+h*65536+start*256, trace.count*256, _Float16(NAN));
    }
    cache.upload(trace.s, state.data(), state.size());
    trace.s.sync();
}

template<class T>
void poison(const Stream &s, Buffer<T> &b) {
    engine::hip::check(hipMemsetAsync(b.data(),255,b.size()*sizeof(T),s.get()));
}

void setup(const Stream &s, Mixer &m, const std::string &tag) {
    load(s, m.gamma, tag+"norm");
    load(s, m.weights, tag+"down_inject");
    load(s, m.up, tag+"up");
}

void reset(const Stream &s, Mixer &m) {
    for (auto *b : {&m.norm, &m.down, &m.gate, &m.out}) poison(s, *b);
    poison(s, m.q);
    poison(s, m.qlow);
}

void verify(const Trace &trace, Mixer &m, const Buffer<float> &mixed, const std::string &tag) {
    trace.rows(m.norm, tag+"normalized");
    trace.rows(m.gate, tag+"gate");
    trace.rows(mixed, tag+"mixed");
    trace.rows(m.out, tag+"output");
    untouched(trace.s, m.down, trace.count*260, tag+"down");
    untouched(trace.s, m.q, trace.count*256, tag+"q");
    untouched(trace.s, m.qlow, trace.count*8, tag+"qlow");
}

void setup(const Stream &s,Delta &d, const std::string &prefix = "") {
    load(s,d.qkvz_w,prefix+"d-attn_qkv_gate.weight"); load(s,d.ba_w,prefix+"d-ssm_beta_alpha.weight");
    load(s,d.out_w,prefix+"d-ssm_out.weight"); load(s,d.kernel,prefix+"d-ssm_conv1d.weight");
    load(s,d.dt,prefix+"d-ssm_dt.bias"); load(s,d.a,prefix+"d-ssm_a"); load(s,d.gamma,prefix+"d-ssm_norm.weight");
}

void initialize(const Trace &trace, Delta &d) {
    const auto &s = trace.s;
    load(s, d.window, trace.tag+"d-window");
    load(s, d.state, trace.tag+"d-before");
    auto pending = [&](Buffer<float> &out, const std::string &key) {
        poison(s, out);
        auto data = read(trace.tag+"d-prev_"+key, trace.position.accepted*(out.size()/prompt_rows));
        out.upload(s, data.data(), data.size());
        s.sync();
    };
    pending(d.prev_k, "k");
    pending(d.prev_v, "v");
    pending(d.prev_gate, "gate");
    pending(d.prev_beta, "beta");
}

void reset(const Stream &s, Delta &d, int) {
    for(auto *b:{&d.qkvz,&d.ba,&d.history,&d.conv,&d.query,&d.k,&d.v,&d.gate,&d.beta,
                 &d.core,&d.projection,&d.output,&d.input}) poison(s,*b);
    poison(s,d.q);
}
void verify(const Trace &trace, Delta &d) {
    untouched(trace.s, d.query, trace.count*2048, "d-query");
    trace.rows(d.qkvz,"d-qkvz"); trace.rows(d.ba,"d-ba"); trace.rows(d.history, "d-history", 0, 0, 3);
    trace.rows(d.conv,"d-conv"); trace.rows(d.k,"d-k"); trace.rows(d.v,"d-v");
    trace.rows(d.gate,"d-gate"); trace.rows(d.beta,"d-beta"); trace.state(d.state);
    trace.rows(d.core,"d-core"); trace.rows(d.projection,"d-projection"); trace.rows(d.output,"d-output");
}
void setup(const Stream &s,Attention &d) {
    load(s,d.qw,"a-q.weight"); load(s,d.kw,"a-k.weight"); load(s,d.vw,"a-v.weight");
    load(s,d.qn,"a-q_norm.weight"); load(s,d.kn,"a-k_norm.weight"); load(s,d.ow,"a-output.weight");
}

void initialize(const Trace &trace, Attention &d) {
    initialize(trace, d.keys, "a-keys");
    initialize(trace, d.values, "a-values");
}

void reset(const Stream &s, Attention &d, int) {
    for(auto *b:{&d.qfull,&d.k,&d.v,&d.query,&d.context,&d.gated,&d.output,&d.input}) poison(s,*b);
    poison(s,d.q); poison(s,d.mask);
}
void verify_cache(const Trace &trace, Attention &d) {
    trace.cache(d.keys, "a-keys");
    trace.cache(d.values, "a-values");
    auto mask = read<uint16_t>(trace.tag+"a-mask", trace.reference_rows()*256);
    std::vector<_Float16> got(trace.count*256);
    d.mask.read(trace.s, got.data(), got.size());
    require(!std::memcmp(mask.data(), got.data(), got.size()*2), "a-mask");
    untouched(trace.s, d.mask, got.size(), "a-mask");
    std::printf("a-mask %zu bitwise exact\n", got.size());
}
void verify(const Trace &trace, Attention &d) {
    trace.rows(d.qfull,"a-qfull"); trace.rows(d.k,"a-k"); trace.rows(d.v,"a-v"); trace.rows(d.query,"a-query");
    verify_cache(trace,d);
    trace.rows(d.context,"a-context"); trace.rows(d.gated,"a-gated"); trace.rows(d.output,"a-output");
}

template<class Branch>
void full_layer(const Stream &s, const std::string &mode) {
    constexpr bool recurrent = std::is_same_v<Branch, Delta>;
    const std::string pre = recurrent ? "m-0-" : "m-2-";
    const std::string post = recurrent ? "m-1-" : "m-3-";
    Batch batch(s);
    Layer<Branch> layer(batch);
    setup(s, layer.pre, pre);
    setup(s, layer.post, post);
    setup(s, layer.branch);
    auto &m = layer.moe;
    load_moe(s, m, recurrent ? "f-l0-" : "f-l3-");
    auto run = [&](const Trace &trace, int accepted = -1) {
        const int count = trace.count;
        if (accepted < 0) {
            batch.set(count, trace.position);
            initialize(trace, layer.branch);
        } else {
            auto pos = batch.advance(count, accepted);
            require(pos.start == trace.position.start && pos.accepted == trace.position.accepted &&
                    pos.keep == trace.position.keep, "continuation position");
        }
        layer.prepare();
        auto input = read(trace.tag+pre+"input", trace.reference_rows()*8192);
        poison(s, layer.input);
        layer.input.upload(s, input.data(), count*8192);
        reset(s, layer.pre);
        reset(s, layer.post);
        reset(s, layer.branch, count);
        for (auto *b : {&m.input, &m.logits, &m.scores, &m.weights, &m.mid, &m.down, &m.mixed, &m.gated, &m.output})
            poison(s, *b);
        s.sync();
        layer.run();
        if (mode != "layers") std::printf("layer %d width %d\n", recurrent ? 0 : 3, count);
        verify(trace, layer.pre, layer.branch.input, pre);
        verify(trace, layer.branch);
        untouched(s, layer.branch.q, count*128, "branch Q8");
        verify(trace, layer.post, m.input, post);
        check_moe(trace, m, recurrent ? "f-0-" : "f-7-");
        untouched(s, layer.input, count*8192, "layer input");
    };
    if (mode == "continue") {
        run({s, 7, {63, 4, true}, "r0-"});
        run({s, 7, {70, 7, true}, "r1-"}, 7);
        run({s, 7, {75, 5, true}, "r2-"}, 5);
        run({s, 4, {82, 7, true}, "r3-"}, 7);
        run({s, 1, {85, 3, false}, "r4-"}, 3);
        return;
    }
    if (mode == "decode") {
        run({s, tokens, {63, 4, true}, "r0-"});
        run({s, 1, {85, 3, false}, "r4-"});
        return;
    }
    run({s, tokens});
    if (mode == "widths") {
        for (int i = 1; i < tokens; ++i) run({s, i});
        run({s, 1});
        run({s, tokens});
    }
}

void setup(const Stream &s, Ple &p) {
    load(s,p.key_w,"key"); load(s,p.value_w,"value"); load(s,p.filter,"conv1d");
    load(s,p.key_norm,"norm_key"); load(s,p.query_norm,"norm_query"); load(s,p.conv_norm,"norm_conv");
}

void inject(const Stream &s) {
    Ple p;
    setup(s,p);
    load(s,p.window,"window");
    Buffer<float> input(prompt_rows*8192), out(prompt_rows*8192);
    constexpr int widths[] = {7,7,7,4,1}, accepted[] = {0,7,5,7,3};
    for (int i = 0; i < 5; ++i) {
        int n = widths[i];
        if (i) p.advance(s,accepted[i]);
        Trace trace{s,n,{0,0,true},"r"+std::to_string(i)+"-"};
        auto x=read(trace.tag+"x",n*8192), emb=read(trace.tag+"emb",n*hidden);
        for (auto *b : {&input,&p.embedding,&p.key,&p.value,&p.query,&p.signed_mag,&p.gate,&p.gated,
                        &p.history,&p.conv,&out}) poison(s,*b);
        poison(s,p.q);
        input.upload(s,x.data(),x.size());
        p.embedding.upload(s,emb.data(),emb.size());
        p.run(s,n,input,out);
        std::printf("PLE round %d width %d\n",i,n);
        trace.rows(p.signed_mag,"signed"); trace.rows(p.gate,"gate"); trace.rows(p.gated,"gated");
        trace.rows(p.history,"history",0,0,9); trace.rows(p.conv,"conv"); trace.rows(out,"out");
        untouched(s,p.q,n*64,"PLE encoded");
        untouched(s,p.key,n*8192,"PLE keys"); untouched(s,p.query,n*8192,"PLE queries");
        untouched(s,p.value,n*hidden,"PLE values");
        untouched(s,input,x.size(),"PLE input"); untouched(s,p.embedding,emb.size(),"PLE embeddings");
    }
}

void stack(const Stream &s) {
    Batch batch(s);
    Layer<Delta> first(batch), second(batch), third(batch);
    Layer<Attention> fourth(batch);
    Ple p;
    setup(s,p);
    auto recurrent = [&](Layer<Delta> &layer, const std::string &prefix) {
        setup(s,layer.pre,prefix+"m-0-");
        setup(s,layer.post,prefix+"m-1-");
        setup(s,layer.branch,prefix);
        load_moe(s,layer.moe,prefix+"f-l0-");
    };
    recurrent(first,"");
    recurrent(second,"b1-");
    recurrent(third,"b2-");
    setup(s,fourth.pre,"m-2-");
    setup(s,fourth.post,"m-3-");
    setup(s,fourth.branch);
    load_moe(s,fourth.moe,"f-l3-");

    auto run = [&](const std::string &tag, int start, int n, int accepted) {
        const bool restart = accepted < 0;
        if (batch.width()) p.advance(s,restart ? 1 : accepted);
        Position pos{start,4,true};
        if (restart) {
            batch.set(n,pos);
            load(s,p.window,"window");
        } else {
            pos=batch.advance(n,accepted);
            require(pos.start==start && pos.accepted==accepted && pos.keep==(n!=1),"stack position");
        }
        std::printf("stack %s position %d width %d accepted %d\n",tag.c_str(),start,n,accepted);
        auto x=read(tag+"x",n*8192), emb=read(tag+"emb",n*hidden);
        poison(s,first.input);
        first.input.upload(s,x.data(),x.size());
        auto pass = [&](int index, auto &layer) {
            Trace t{s,n,pos,tag+"b"+std::to_string(index)+"-"};
            if (restart) initialize(t,layer.branch);
            layer.prepare();
            reset(s,layer.pre);
            reset(s,layer.post);
            reset(s,layer.branch,n);
            layer.run();
            std::printf("layer %d\n",index);
            t.rows(layer.pre.norm,"pre");
            t.rows(layer.post.norm,"post");
            t.rows(layer.post.out,"residual");
            auto &d=layer.branch;
            if constexpr (std::is_same_v<decltype(d),Delta &>) {
                t.state(d.state);
                t.rows(d.history,"d-history",0,0,3);
                t.rows(d.k,"d-k"); t.rows(d.v,"d-v");
                t.rows(d.gate,"d-gate"); t.rows(d.beta,"d-beta");
                t.rows(d.core,"d-core"); t.rows(d.projection,"d-projection");
            } else {
                verify_cache(t,d);
            }
            untouched(s,layer.input,n*8192,"linked input");
        };
        pass(0,first);
        poison(s,second.input);
        poison(s,p.history);
        p.embedding.upload(s,emb.data(),emb.size());
        p.run(s,n,first.post.out,second.input);
        Trace ple{s,n,{start,0,true},tag};
        ple.rows(p.history,"history",0,0,9);
        ple.rows(second.input,"out");
        pass(1,second);
        auto handoff = [&](const Buffer<float> &from, Buffer<float> &to) {
            poison(s,to);
            engine::hip::check(hipMemcpyAsync(to.data(),from.data(),x.size()*sizeof(float),
                                              hipMemcpyDeviceToDevice,s.get()));
        };
        handoff(second.post.out,third.input);
        pass(2,third);
        handoff(third.post.out,fourth.input);
        pass(3,fourth);
    };
    run("r0-",63,7,-1);
    run("r1-",70,7,7);
    run("rx-",70,3,0);
    run("r1-",70,7,0);
    run("r2-",75,7,5);
    run("r3-",82,4,7);
    run("r4-",85,1,3);
    run("r0-",63,7,-1);
}

void replay(const std::string &mode) {
    for (auto name : {"ready", "go", "permit0", "hold", "done0"})
        require(!present(name), "stale control marker");
    Stream stream(0);
    engine::swift::marker("ready");
    for (int i = 0; i < 150 && !present("permit0") && !present("hold"); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    require(present("go") && present("permit0") && !present("hold"), "missing release");
    if (mode == "stack") stack(stream);
    else if (mode == "inject") inject(stream);
    else if (mode == "selection") selection(stream);
    else if (mode == "projection") projection(stream);
    else if (mode == "layers" || mode == "widths" || mode == "decode" || mode == "continue") {
        full_layer<Delta>(stream, mode);
        full_layer<Attention>(stream, mode);
    } else layer(stream, mode == "profile");
    stream.sync();
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 3 && std::string(argv[1]) == "--guarded", "guarded Swift replay only");
    const std::string mode = argv[2];
    require(mode == "stack" || mode == "inject" || mode == "selection" || mode == "projection" || mode == "layer" || mode == "profile" || mode == "layers" || mode == "widths" || mode == "decode" || mode == "continue", "mode");
    replay(mode);
    engine::hip::check(engine::hip::cleanup_status);
    engine::swift::marker("done0");
    std::puts("replay passed");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "replay failed %s\n", e.what());
    return 1;
}
