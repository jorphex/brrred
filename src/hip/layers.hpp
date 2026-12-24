#pragma once

#include "index.hpp"
#include "moe.hpp"
#include "request.hpp"
#include "selection.hpp"
#include <memory>
#include <type_traits>

namespace engine::swift {
using hip::Buffer;
using hip::Stream;

struct Position {
    int start, accepted;
    bool keep;
};

// A graph may outlive a batch. Its device-side position must stay at a fixed
// address and change only between submissions on the same stream.
class Batch {
    Buffer<Position> current{1};
    int count = 0, previous_end = 0;
    Position pos{};
    uint64_t step = 0;
    template<class> friend class Layer;
public:
    const Stream &stream;
    const Context context;
    explicit Batch(const Stream &s, Context c={}) : stream(s), context(c) {}

    void set(int width, Position pos) {
        if (width < 1 || width > context.max_rows() || (width > tokens && !wide_prompt(width)) ||
            pos.start < 0 || pos.start > context.target-width ||
            pos.accepted < 0 || pos.accepted > context.max_rows() || pos.accepted > pos.start ||
            (!pos.keep && width != 1))
            throw std::invalid_argument("Swift short batch");
        current.upload(stream, &pos, 1);
        stream.sync();
        count = width;
        this->pos = pos;
        previous_end = 0;
        ++step;
    }

    Position advance(int width, int accepted) {
        if (!count || accepted < 0 || accepted > count || (!pos.keep && accepted != count))
            throw std::invalid_argument("Swift accepted prefix");
        const int end = pos.start + count;
        set(width, {pos.start + accepted, pos.keep ? accepted : 0, width != 1});
        previous_end = end;
        return pos;
    }

    int width() const { return count; }
    const Position *position() const { return current.data(); }
};

struct MixerScratch {
    Buffer<float> norm, down, gate;
    Buffer<Activation> q, qlow;
    explicit MixerScratch(int rows)
        : norm(size_t(rows)*8192), down(size_t(rows)*260), gate(size_t(rows)*8192),
          q(size_t(rows)*256), qlow(size_t(rows)*8) {}
};

struct Mixer {
    std::unique_ptr<MixerScratch> owned_scratch;
    MixerScratch &sc;
    explicit Mixer(int rows = prompt_rows, MixerScratch *shared_sc = nullptr)
        : owned_scratch(shared_sc ? nullptr : std::make_unique<MixerScratch>(rows)),
          sc(shared_sc ? *shared_sc : *owned_scratch),
          norm(sc.norm), down(sc.down), gate(sc.gate), out(size_t(rows)*8192),
          q(sc.q), qlow(sc.qlow) {}
    Buffer<float> gamma{8192};
    Buffer<float> &norm, &down, &gate;
    Buffer<float> out;
    Buffer<Weight> weights{260*256}, up{8192*8};
    Buffer<Activation> &q, &qlow;

    template<int N, bool Prefill> void begin(const Stream &, const Buffer<float> &input, Buffer<float> &mixed, Buffer<Activation> &packed);
    template<int N> void end(const Stream &, const Buffer<float> &input, const Buffer<float> &branch);
};

// The final mixer has no injection rows. It projects verification rows together.
struct Head {
    Buffer<float> gamma{8192}, norm{8192}, low{256}, gate{8192}, mixed{hidden}, logits{tokens*vocab};
    Buffer<Weight> down{256*256}, up{8192*8}, output{vocab*64};
    Buffer<Activation> q{256}, qlow{8}, packed{tokens*hidden/32};
    void mix(const Stream &, const Buffer<float> &residual, int row);
    void project(const Stream &, const Buffer<float> &residual, int first, int count);
};

// One nine-row dilated convolution window per sequence, before layer 1.
class Ple {
    int pending = 0;
public:
    explicit Ple(int rows = prompt_rows)
        : embedding(size_t(rows)*hidden), history(size_t(9+rows)*8192), q(size_t(rows)*64),
          key(size_t(rows)*8192), query(size_t(rows)*8192), value(size_t(rows)*hidden),
          signed_mag(size_t(rows)*4), gate(size_t(rows)*4), gated(size_t(rows)*8192), conv(size_t(rows)*8192) {}
    Buffer<Weight> key_w{8192*64}, value_w{hidden*64};
    Buffer<_Float16> filter{8192*4};
    Buffer<float> key_norm{8192}, query_norm{8192}, conv_norm{8192};
    Buffer<float> embedding, window{9*8192}, history;
    Buffer<Activation> q;
    Buffer<float> key, query, value;
    Buffer<float> signed_mag, gate, gated, conv;

    void reset(const Stream &);
    void advance(const Stream &, int accepted);
    void run(const Stream &, int count, const Buffer<float> &input, Buffer<float> &out,
             bool prefill = false);
};

struct DeltaScratch {
    Buffer<Activation> q;
    Buffer<float> qkvz, ba, conv, query, core, projection, output;
    explicit DeltaScratch(int rows)
        : q(size_t(rows)*128), qkvz(size_t(rows)*12288), ba(size_t(rows)*64),
          conv(size_t(rows)*8192), query(size_t(rows)*2048), core(size_t(rows)*4096),
          projection(size_t(rows)*4096), output(size_t(rows)*hidden) {}
};

struct PartitionScratch {
    MixerScratch mixer;
    DeltaScratch delta;
    MoeScratch moe;
    std::unique_ptr<Buffer<float>> index_scores;
    explicit PartitionScratch(Context c)
        : mixer(c.max_rows()), delta(c.max_rows()), moe(c.max_rows()) {
        if (c.indexed())
            index_scores = std::make_unique<Buffer<float>>(size_t(c.max_rows()) * (c.target / pool_size));
    }
};

// The previous batch supplies accepted rows to commit.
struct Delta {
    std::unique_ptr<DeltaScratch> owned_scratch;
    DeltaScratch &sc;
    explicit Delta(Context c, PartitionScratch *shared_sc = nullptr)
        : owned_scratch(shared_sc ? nullptr : std::make_unique<DeltaScratch>(c.max_rows())),
          sc(shared_sc ? shared_sc->delta : *owned_scratch),
          input(size_t(c.max_rows())*hidden), prev_k(size_t(c.max_rows())*2048), prev_v(size_t(c.max_rows())*4096),
          prev_gate(size_t(c.max_rows())*32), prev_beta(size_t(c.max_rows())*32), q(sc.q),
          qkvz(sc.qkvz), ba(sc.ba), history(8192*size_t(3+c.max_rows())),
          conv(sc.conv), query(sc.query), k(size_t(c.max_rows())*2048),
          v(size_t(c.max_rows())*4096), gate(size_t(c.max_rows())*32), beta(size_t(c.max_rows())*32),
          core(sc.core), projection(sc.projection), output(sc.output) {}
    Buffer<Weight> qkvz_w{12288*64}, ba_w{64*64}, out_w{2048*128};
    Buffer<float> kernel{8192*4}, dt{32}, a{32}, gamma{128};
    Buffer<float> input, window{8192*3}, state{524288};
    Buffer<float> prev_k, prev_v, prev_gate, prev_beta;
    Buffer<Activation> &q;
    Buffer<float> &qkvz, &ba;
    Buffer<float> history;
    Buffer<float> &conv, &query;
    Buffer<float> k, v, gate, beta;
    Buffer<float> &core, &projection, &output;
    template<int N, bool Prefill> void run(hipStream_t, const Position *);
};

// The index is only needed once a 513th pool can close.
struct Indexer {
    std::unique_ptr<Buffer<float>> owned_scores;
    Buffer<uint16_t> kw{128*hidden}, qw{512*hidden};
    Buffer<float> kn{128}, qn{128};
    Buffer<float> raw, query;
    Buffer<float> &scores;
    Buffer<_Float16> keys, pooled;
    std::unique_ptr<Buffer<int>> groups;
    explicit Indexer(int capacity, int rows = prompt_rows, Buffer<float> *shared_scores = nullptr)
        : owned_scores(shared_scores ? nullptr : std::make_unique<Buffer<float>>(size_t(rows)*(capacity/pool_size))),
          raw(size_t(rows)*128), query(size_t(rows)*512),
          scores(shared_scores ? *shared_scores : *owned_scores),
          keys(size_t(capacity)*128), pooled(size_t(capacity)/pool_size*128) {
        if (capacity>Context::direct) groups=std::make_unique<Buffer<int>>(size_t(rows)*pool_limit);
    }
    void run(hipStream_t s,const Buffer<float> &input,const Position *pos,int count,
             bool opening,bool select,Buffer<_Float16> &mask,int stride);
};

struct Attention {
    std::unique_ptr<Indexer> index;
    const int stride;
    explicit Attention(Context c, PartitionScratch *shared_sc = nullptr)
        : stride(c.stride()), input(size_t(c.max_rows())*hidden), q(size_t(c.max_rows())*128),
          qfull(size_t(c.max_rows())*8192), k(size_t(c.max_rows())*512), v(size_t(c.max_rows())*512),
          query(size_t(c.max_rows())*4096), keys(512*size_t(stride)), values(512*size_t(stride)),
          mask(c.target==Context::fast ? size_t(c.max_rows()) : size_t(c.max_rows())*stride),
          context(size_t(c.max_rows())*4096), gated(size_t(c.max_rows())*4096), output(size_t(c.max_rows())*hidden) {
        if (c.indexed()) index=std::make_unique<Indexer>(c.target, c.max_rows(), shared_sc ? shared_sc->index_scores.get() : nullptr);
    }
    Buffer<Weight> qw{8192*64},kw{512*64},vw{512*64},ow{2048*128};
    Buffer<float> qn{256},kn{256},input;
    Buffer<Activation> q;
    Buffer<float> qfull, k, v, query;
    Buffer<_Float16> keys,values,mask;
    Buffer<float> context,gated,output;
    template<int N, bool Prefill> void run(hipStream_t, const Position *,bool select);
};

enum class Pass { aligned, prefill, last_prefill };

// The graph owns no storage. Keep its addresses fixed for the lifetime of the layer.
template<class Branch>
class Layer {
    const Batch &batch;
    uint64_t submitted = 0, prepared = 0;
    std::unique_ptr<Buffer<float>> owned;
public:
    Buffer<float> &input;
    Mixer pre, post;
    Branch branch;
    Moe moe;

    explicit Layer(const Batch &b, Buffer<float> *previous = nullptr, PartitionScratch *shared_sc = nullptr)
        : batch(b), owned(previous ? nullptr : std::make_unique<Buffer<float>>(size_t(b.context.max_rows())*8192)),
          input(previous ? *previous : *owned),
          pre(b.context.max_rows(), shared_sc ? &shared_sc->mixer : nullptr),
          post(b.context.max_rows(), shared_sc ? &shared_sc->mixer : nullptr),
          branch(b.context, shared_sc),
          moe(b.context.max_rows(), shared_sc ? &shared_sc->moe : nullptr) {}
    // Preserve accepted rows before the next batch can reuse scratch.
    void prepare();
    void run(Pass pass = Pass::aligned);

private:
    template<int N, Pass Mode = Pass::aligned> hipGraphExec_t capture(bool select);
    struct Graph {
        hipGraphExec_t exec{};
        ~Graph() {
            if (exec) hip::cleanup(hipGraphExecDestroy(exec));
        }
    } graphs[std::is_same_v<Branch, Attention> ? 2 : 1][tokens+5];
};
} // namespace engine::swift
