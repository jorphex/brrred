#pragma once

#include "weights.hpp"
#include "target.hpp"
#include "sample.hpp"
#include <new>

namespace engine::swift {
using hip::check;

// Each stream and its allocations must be released with their own device current.
class Device {
    int previous;
public:
    explicit Device(int index) {
        check(hipGetDevice(&previous));
        check(hipSetDevice(index));
    }
    Device(const Device &) = delete;
    ~Device() { engine::hip::cleanup(hipSetDevice(previous)); }
};

struct PromptInput {
    float x[prompt_rows][8192], y[prompt_rows*hidden];
};

struct WidePromptInput {
    float x[fast_rows][8192], y[fast_rows*hidden];
};

struct Bridge {
    float rows[prompt_rows][8192];

    void send(const Stream &src, const Buffer<float> &from, const Stream &dst, Buffer<float> &to, int n,
              float *staging_x=nullptr) {
        const int limit = staging_x ? fast_rows : prompt_rows;
        if (n < 1 || n > limit || from.size() < size_t(n)*8192 || to.size() < size_t(n)*8192)
            throw std::invalid_argument("Swift bridge width");
        // The read follows the input upload on src. Finish both copies before reusing x.
        float *data = staging_x ? staging_x : &rows[0][0];
        {
            Device device(0);
            from.read(src, data, n*8192);
        }
        Device device(1);
        to.upload(dst, data, n*8192);
        dst.sync();
    }
};

struct Upload {
    Weights &weights;
    const Stream &stream;
    uint64_t bytes = 0;

    template<class T>
    void operator()(Buffer<T> &dst, const std::string &name) {
        constexpr int kind = std::is_same_v<T,Weight> ? 8 : std::is_same_v<T,float> ? 0 :
                             std::is_same_v<T,uint16_t> ? 30 : 1;
        const size_t size = dst.size()*sizeof(T);
        weights.transfer(name,kind,size,[&](size_t offset,const char *data,size_t n) {
            auto *base = reinterpret_cast<char *>(dst.data());
            check(hipMemcpyAsync(base+offset,data,n,hipMemcpyHostToDevice,stream.get()));
            stream.sync();
        });
        bytes += size;
    }
};

template<class T>
void zero(const Stream &s, Buffer<T> &b) {
    check(hipMemsetAsync(b.data(),0,b.size()*sizeof(T),s.get()));
}

inline void reset_partition(const Stream &s, Partition &part) {
    part.each([&](auto &layer, int) {
        auto &b = layer.branch;
        if constexpr (std::is_same_v<decltype(b),Delta &>) {
            zero(s,b.window);
            zero(s,b.state);
        } else {
            zero(s,b.keys);
            zero(s,b.values);
            if (b.index) {
                zero(s,b.index->keys);
                zero(s,b.index->pooled);
            }
        }
    });
    s.sync();
}

class Decode {
    Weights &weights;
    const Stream &first;
    Upload a;
    // Retain input storage until the first partition and all of its transfers are released.
    PromptInput pageable;
    struct Release {
        void operator()(PromptInput *ptr) const noexcept { hip::cleanup(hipHostFree(ptr)); }
    };
    std::unique_ptr<PromptInput,Release> pinned;
    struct ReleaseWide {
        void operator()(WidePromptInput *ptr) const noexcept { hip::cleanup(hipHostFree(ptr)); }
    };
    std::unique_ptr<WidePromptInput,ReleaseWide> pinned_wide;
    Partition left;
    Ple ple;
    PleTable table;
    Device second{1};
    Stream last{1};
    Upload b;
    Partition right;
    Head head;
    Selection selection;
    std::vector<Tile> groups = std::vector<Tile>(tiles);
    Bridge link;
    int start = 0, pending = 0, saved_rows = 0, restored_rows = 0;
    std::vector<int> history;

    template<class Visit>
    void forward(const Stream &s, Partition &part, int pos, int width, Ple *ple, Visit visit) {
        part.begin(pos,width,pending,restored_rows);
        const bool prefill = pos == 0 && width == tokens;
        const Buffer<float> *previous = nullptr;
        part.each([&](auto &layer, int index) {
            if (index == 1) ple->run(s,width,*previous,layer.input,prefill);
            layer.prepare();
            layer.run(!prefill ? Pass::aligned : index == 39 ? Pass::last_prefill : Pass::prefill);
            previous = &layer.post.out;
            visit(s,*previous,index);
        });
    }

public:
    const Context context;
    explicit Decode(Weights &w, const Stream &stream, Context c={})
        : weights(w), first(stream), a{w,first}, left(first,0,a,c), ple(c.max_rows()), table(w.table()),
          b{w,last}, right(last,20,b,c), history(c.target), context(c) {
        {
            Device source(0);
            bind_ple(ple,a);
        }
        bind_head(head,b);
        const uint64_t extra=c.indexed() ? 13112320 : 0;
        if (a.bytes!=18108806400ull+extra || b.bytes!=18631193856ull+extra)
            throw std::runtime_error("Swift placement");
    }

    void reset() {
        {
            Device source(0);
            ple.reset(first);
            reset_partition(first,left);
        }
        reset_partition(last,right);
        start = pending = restored_rows = 0;
    }

    void reserve_checkpoint() {
        if (context.target!=Context::fast || !wide_prompt(context.chunk))
            throw std::logic_error("Swift checkpoint layout");
        {
            Device source(0);
            left.reserve_checkpoint();
        }
        right.reserve_checkpoint();
    }

    void save_checkpoint() {
        if (!wide_prompt(pending)) throw std::logic_error("Swift checkpoint width");
        saved_rows=pending;
        {
            Device source(0);
            left.transfer_checkpoint(false,&ple,saved_rows);
        }
        right.transfer_checkpoint(false,nullptr,saved_rows);
    }

    void restore_checkpoint(int pos) {
        if (!wide_prompt(saved_rows)) throw std::logic_error("Swift checkpoint empty");
        {
            Device source(0);
            left.transfer_checkpoint(true,&ple,saved_rows);
        }
        right.transfer_checkpoint(true,nullptr,saved_rows);
        // The matching ID prefix and its attention/index KV are still in place.
        start=pos;
        pending=0;
        restored_rows=saved_rows;
    }

    // Only the first complete seven-row prompt uses the prefill arithmetic.
    template<class Visit>
    void consume(const int *ids, int width, Visit visit) {
        if (width<1 || width>context.max_rows() || (width>tokens && !wide_prompt(width)) || (!start && width!=1 && width!=tokens) || start>context.target-width)
            throw std::invalid_argument("Swift decode width");
        const bool super_wide = width==fast_rows;
        const bool wide = !super_wide && context.indexed() && width==prompt_rows;
        float (*x_rows)[8192] = pageable.x;
        float *y_ptr = pageable.y, *stage_x = nullptr;
        if (super_wide) {
            if (!pinned_wide) {
                Device source(0);
                void *data;
                check(hipHostMalloc(&data,sizeof(WidePromptInput),hipHostMallocPortable));
                pinned_wide.reset(new (data) WidePromptInput);
            }
            x_rows = pinned_wide->x;
            y_ptr = pinned_wide->y;
            stage_x = &x_rows[0][0];
        } else if (wide) {
            if (!pinned) {
                Device source(0);
                void *data;
                check(hipHostMalloc(&data,sizeof(PromptInput),hipHostMallocPortable));
                pinned.reset(new (data) PromptInput);
            }
            x_rows = pinned->x;
            y_ptr = pinned->y;
            stage_x = &x_rows[0][0];
        }
        for (int i=0; i<width; ++i) {
            const int token=ids[i];
            const int pos=start+i;
            auto row=table.lookup(token,pos?history[pos-1]:-1,pos>1?history[pos-2]:-1);
            weights.embedding(token,x_rows[i]);
            std::copy(row.begin(),row.end(),y_ptr+size_t(i)*hidden);
            history[pos]=token;
        }
        {
            Device source(0);
            if (pending) ple.advance(first,pending);
            left.input().upload(first,&x_rows[0][0],size_t(width)*8192);
            ple.embedding.upload(first,y_ptr,size_t(width)*hidden);
            forward(first,left,start,width,&ple,visit);
        }
        link.send(first,left.output(),last,right.input(),width,stage_x);
        forward(last,right,start,width,nullptr,visit);
        pending=width;
        start+=width;
    }

    // Leave rejected state outside the prefix. Both partitions and PLE
    // apply the same retained count at the next submission.
    void retain(int n) {
        if (n<1 || n>pending) throw std::invalid_argument("Swift retained prefix");
        start-=pending-n;
        pending=n;
    }

    // Read the attention mixer inputs while the latest right partition is still resident.
    void taps(Buffer<float> &rows,int offset=0) {
        if (offset<0 || offset>=pending) throw std::logic_error("Swift tap offset");
        const int count=std::min(tokens,pending-offset);
        if (rows.size()<size_t(count)*5*hidden)
            throw std::logic_error("Swift tap rows");
        right.each([&](auto &layer,int i) {
            if (i%4) return;
            for (int j=0;j<count;++j) {
                float *dst=rows.data()+(5*j+(i-20)/4)*hidden;
                const float *src=layer.branch.input.data()+(offset+j)*hidden;
                check(hipMemcpyAsync(dst,src,hidden*sizeof(float),hipMemcpyDeviceToDevice,last.get()));
            }
        });
    }

    void project() { head.project(last,right.output(),pending-1,1); }
    void project_batch() { head.project(last,right.output(),0,pending); }

    void read(std::vector<float> &scores,int row=0) const {
        scores.resize(vocab);
        head.logits.read(last,scores.data(),vocab,size_t(row)*vocab);
    }

    int pick(std::mt19937 *rng, Fallback &fallback, std::vector<float> &scores,
             const Sampler &sampler={},int row=0) {
        selection.run(last,head.logits,1,rng!=nullptr,row);
        if (rng) {
            selection.groups.read(last,groups.data(),tiles);
            Shortlist top;
            fallback=shortlist(groups.data(),sampler.recent,top);
            if (fallback==Fallback::none) return sample_top(top,*rng,sampler.settings);
        } else {
            Pick best;
            selection.picks.read(last,&best,1,max_rows*256);
            fallback=greedy(best,{});
            if (fallback==Fallback::none) return best.id;
        }
        read(scores,row);
        return sample(scores,rng,sampler);
    }

    const Buffer<Weight> &output_weights() const { return head.output; }
    const Stream &output_stream() const { return last; }
    const Buffer<float> &mixed() const { return head.mixed; }
};
} // namespace engine::swift
