#pragma once

namespace engine::glimmer {
// The primary owns the complete model and the only Prefix. Each permit
// advances a tile per active card, draining all streams before completion.
class Pipeline {
    using Layer=Target<Device>::Layer;
    static constexpr int width=prefill_rows;
    static constexpr size_t pitch=tap_count*hidden*sizeof(float);
    static_assert(tap_layers[0]==2 && tap_layers[1]==14 && tap_layers[2]==26 && tap_layers[3]==38);

    struct Stage {
        // Destroy the stream and allocations on their owning card first.
        struct Restore {
            ~Restore() {hip::cleanup(hipSetDevice(0));}
        } restore;
        const int card,first,end;
        const size_t bytes;
        Device front;
        std::vector<Layer> layers;
        Row hidden_rows;
        int ready=-1;

        // Keep the previous tile's taps disjoint from the new embedding and RoPE.
        float *taps() {
#ifdef ENGINE_GLIMMER_LONG
            static_assert(width*(3*hidden+2*dim)<=output_rows*vocab);
#else
            static_assert(4*hidden+2*dim<=vocab);
#endif
            return front.staging.get()+width*(hidden+2*dim);
        }

        template<class T> void mirror(std::unique_ptr<Buffer<T>> &dst,const std::unique_ptr<Buffer<T>> &src) {
            dst=std::make_unique<Buffer<T>>(src->size());
            // The front never computes logits. Its portable pinned buffer is idle.
            auto *host=front.staging.get();
            const size_t chunk=front.output.size()*sizeof(float)/sizeof(T);
            for(size_t i=0;i<src->size();i+=chunk) {
                const size_t bytes=std::min(chunk,src->size()-i)*sizeof(T);
                check(hipSetDevice(0));
                auto status=hipMemcpy(host,src->data()+i,bytes,hipMemcpyDeviceToHost);
                check(hipSetDevice(card));
                check(status);
                check(hipMemcpy(dst->data()+i,host,bytes,hipMemcpyHostToDevice));
            }
        }

        Stage(Target<Device> &target,int ordinal,int begin,int stop):
            card(ordinal),first(begin),end(stop),bytes((end==36?3:2)*hidden*sizeof(float)),
            front(end,false,card),layers(end) {
            require(target.layers.size()==52 && target.op.capacity==front.capacity,"Glimmer split");
#ifdef ENGINE_GLIMMER_LONG
            require(first==0 && end==26,"Glimmer long split");
            front.lookup=front.upload(target.embeddings);
#endif
            for(int i=first;i<end;++i) {
                for(auto field:{&Layer::pre,&Layer::qnorm,&Layer::knorm,&Layer::post,&Layer::pre_ff,&Layer::post_ff})
                    mirror(layers[i].*field,target.layers[i].*field);
                for(auto field:{&Layer::q,&Layer::k,&Layer::v,&Layer::gate,&Layer::o,&Layer::ff_gate,&Layer::up,&Layer::down})
                    mirror(layers[i].*field,target.layers[i].*field);
            }
            size_t available,total;
            check(hipMemGetInfo(&available,&total));
#ifdef ENGINE_GLIMMER_LONG
            // The 26-layer peer grows by 2403 whole MiB over the FP32 mirror.
            constexpr size_t reserve=23000-2403;
            require((available>>20)>reserve && available<=total,"peer memory");
#else
            require((available>>20)>23000 && available<=total,"peer memory");
#endif
            check(hipSetDevice(0));
        }
        ~Stage() {
            hip::cleanup(hipSetDevice(card));
            hip::cleanup(hipStreamSynchronize(front.stream.get()));
        }

#ifdef ENGINE_GLIMMER_LONG
        template<class Input> void submit(Input &x,int pos) {
#else
        void submit(Row &x,int pos) {
#endif
            front.forward(x,layers,{},{},pos,[](const char*,int,const Row &){},Projection::none,first);
        }
        void receive(int pos) {
            require(ready==-1,"Glimmer peer tile busy");
            check(hipSetDevice(card));
            check(hipMemcpy2DAsync(taps(),bytes,front.taps.data(),pitch,bytes,width,
                                   hipMemcpyDeviceToHost,front.stream.get()));
            hidden_rows=front.read(front.x,width*hidden);
            require(!front.read_error(),"nonfinite peer activation or scale");
            ready=pos;
        }
        Row &send(Device &dst,int pos) {
            require(ready==pos,"Glimmer peer tile order");
            check(hipMemcpy2DAsync(dst.taps.data(),pitch,taps(),bytes,bytes,width,
                                   hipMemcpyHostToDevice,dst.stream.get()));
            ready=-1;
            return hidden_rows;
        }

        void handoff(Device &primary,int n) {
            // Aligned full tiles cover either a physical prefix or the entire ring.
            static_assert(width%16==0 && ring_size%16==0);
            require(n>0 && n<=front.capacity && n%width==0,"Glimmer cache handoff");
            for(int i=first;i<end;++i) for(bool value:{false,true}) {
                const int rows=i%4==3?n:std::min(n,ring_size);
                auto &src=value?front.vals:front.keys;
                auto &dst=value?primary.vals:primary.keys;
                const size_t offset=cache_rows(i,front.capacity)*kv;
                // A full global layer exceeds the pinned logits buffer.
                const size_t count=rows*kv,chunk=front.output.size();
                for(size_t at=0;at<count;at+=chunk) {
                    const size_t size=std::min(chunk,count-at);
                    check(hipSetDevice(card));
                    auto *host=reinterpret_cast<Device::CacheElement *>(front.staging.get());
                    src.read(front.stream,host,size,offset+at);
                    check(hipSetDevice(0));
                    auto &stream=primary.stream;
                    check(hipMemcpyAsync(dst.data()+offset+at,host,size*sizeof(*host),
                                         hipMemcpyHostToDevice,stream.get()));
                    stream.sync();
                }
            }
        }
    };

    Target<Device> &target;
    // Consumers drain before producers release their portable host buffers.
    std::unique_ptr<Stage> lead;
    Stage middle;

    void start(Stage &stage,const std::vector<int> &ids,int pos) {
        check(hipSetDevice(stage.card));
#ifdef ENGINE_GLIMMER_LONG
        const std::vector<int> x(ids.begin()+pos,ids.begin()+pos+width);
#else
        auto x=target.embed({ids.begin()+pos,ids.begin()+pos+width});
#endif
        stage.submit(x,pos);
    }
    void advance(const std::vector<int> &ids,int pos,int end) {
        if(lead) {
            check(hipSetDevice(middle.card));
            middle.submit(lead->send(middle.front,pos),pos);
            if(pos+width<end) start(*lead,ids,pos+width);
        } else start(middle,ids,pos);
    }
    void finish(int pos,int end) {
        middle.receive(pos);
        if(lead && pos+width<end) lead->receive(pos+width);
        check(hipSetDevice(0));
    }
public:
    explicit Pipeline(Target<Device> &t,bool triple=false):target(t),
        lead(triple?std::make_unique<Stage>(t,2,0,18):nullptr),
        middle(t,1,triple?18:0,triple?36:26) {}
    ~Pipeline() {
        hip::cleanup(hipSetDevice(0));
        hip::cleanup(hipStreamSynchronize(target.op.stream.get()));
    }
    bool three() const {return bool(lead);}
    void prime(const std::vector<int> &ids) {
        require(!target.size() && ids.size()>=window,"Glimmer pipeline start");
        auto &stage=lead?*lead:middle;
        start(stage,ids,0);
        stage.receive(0);
        check(hipSetDevice(0));
    }
    void fill(const std::vector<int> &ids) {
        require(lead && ids.size()>=window,"Glimmer pipeline fill");
        advance(ids,0,ids.size());
        finish(0,ids.size());
    }

    template<class Inspect> Row project(const std::vector<int> &ids,int end,Inspect inspect,Projection projection) {
        const int pos=target.size(),next=pos+width;
        require(next<=end && end%width==0 && end<int(ids.size()),"Glimmer pipeline order");
        if(next<end) advance(ids,next,end);
        check(hipSetDevice(0));
        Row &rows=middle.send(target.op,pos);
        auto scores=target.stage(rows,middle.end,inspect,projection);
        if(next<end) finish(next,end);
        else {
            if(lead) lead->handoff(target.op,end);
            middle.handoff(target.op,end);
        }
        return scores;
    }
};
}
