#pragma once

#include "layers.hpp"
#include <memory>
#include <string>
#include <type_traits>

namespace engine::swift {

template<class Branch, class Load>
void bind_layer(Layer<Branch> &layer, int index, Load &load) {
    const std::string prefix = "blk."+std::to_string(index)+".";
    for (auto *m : {&layer.pre, &layer.post}) {
        const auto stem = prefix+(m == &layer.pre ? "hc_attn_" : "hc_ffn_");
        load(m->gamma, stem+"norm.weight");
        load(m->weights, stem+"down_inject.weight");
        load(m->up, stem+"up.weight");
    }
    auto &d = layer.branch;
    if constexpr (std::is_same_v<Branch, Delta>) {
        load(d.qkvz_w, prefix+"attn_qkv_gate.weight");
        load(d.ba_w, prefix+"ssm_beta_alpha.weight");
        load(d.out_w, prefix+"ssm_out.weight");
        load(d.kernel, prefix+"ssm_conv1d.weight");
        load(d.dt, prefix+"ssm_dt.bias");
        load(d.a, prefix+"ssm_a");
        load(d.gamma, prefix+"ssm_norm.weight");
    } else {
        load(d.qw, prefix+"attn_q.weight");
        load(d.kw, prefix+"attn_k.weight");
        load(d.vw, prefix+"attn_v.weight");
        load(d.ow, prefix+"attn_output.weight");
        load(d.qn, prefix+"attn_q_norm.weight");
        load(d.kn, prefix+"attn_k_norm.weight");
        if (auto *idx=d.index.get()) {
            load(idx->qw, prefix+"indexer.q_proj.weight");
            load(idx->kw, prefix+"indexer.k_proj.weight");
            load(idx->qn, prefix+"indexer.q_norm.weight");
            load(idx->kn, prefix+"indexer.k_norm.weight");
        }
    }
    auto &m = layer.moe;
    load(m.router, prefix+"ffn_gate_inp.weight");
    load(m.shared_gate, prefix+"ffn_gate_inp_shexp.weight");
    for (auto *w : {&m.shared,&m.routed}) {
        auto suffix = w == &m.shared ? "_shexp.weight" : "_exps.weight";
        load(w->gate, prefix+"ffn_gate"+suffix);
        load(w->up, prefix+"ffn_up"+suffix);
        load(w->down, prefix+"ffn_down"+suffix);
    }
}

template<class Load>
void bind_ple(Ple &p, Load &load) {
    load(p.key_w, "blk.1.ple_key.weight");
    load(p.value_w, "blk.1.ple_value.weight");
    load(p.filter, "blk.1.ple_conv1d.weight");
    load(p.key_norm, "blk.1.ple_norm_key.weight");
    load(p.query_norm, "blk.1.ple_norm_query.weight");
    load(p.conv_norm, "blk.1.ple_norm_conv.weight");
}

template<class Load>
void bind_head(Head &head, Load &load) {
    load(head.gamma, "output_hc_norm.weight");
    load(head.down, "output_hc_down.weight");
    load(head.up, "output_hc_up.weight");
    load(head.output, "output.weight");
}

// A contiguous half of the trunk on one device. Graphs retain these buffer addresses.
class Partition {
    Batch batch;
    int start;
    PartitionScratch scratch;
    std::unique_ptr<Layer<Delta>> delta[15];
    std::unique_ptr<Layer<Attention>> attention[5];
    std::unique_ptr<Buffer<float>> checkpoint;

public:
    template<class Load>
    Partition(const Stream &s, int first, Load &load, Context c={}) : batch(s,c), start(first), scratch(c) {
        if (start != 0 && start != 20) throw std::invalid_argument("Swift layer placement");
        // Only partition entry and the PLE injection need separate input storage.
        Buffer<float> *previous = nullptr;
        for (int i=0; i<5; ++i) {
            for (int j=0; j<3; ++j) {
                auto &layer = delta[3*i+j];
                layer = std::make_unique<Layer<Delta>>(batch, first+4*i+j==1 ? nullptr : previous, &scratch);
                previous = &layer->post.out;
            }
            attention[i] = std::make_unique<Layer<Attention>>(batch, previous, &scratch);
            previous = &attention[i]->post.out;
        }
        each([&](auto &layer, int i) { bind_layer(layer, i, load); });
    }

    template<class F>
    void each(F visit) {
        for (int i=0; i<5; ++i) {
            for (int j=0; j<3; ++j) visit(*delta[i*3+j], start+4*i+j);
            visit(*attention[i], start+4*i+3);
        }
    }

    Buffer<float> &input() { return delta[0]->input; }
    const Buffer<float> &output() const { return attention[4]->post.out; }
    void reserve_checkpoint() {
        const size_t per_layer=524288+3*8192+size_t(batch.context.max_rows())*(2048+4096+32+32);
        checkpoint=std::make_unique<Buffer<float>>(15*per_layer+(start==0 ? 9*8192 : 0));
    }

    // Match Layer::prepare and Ple::advance for the final wide prompt batch.
    // Its recurrent update is still pending, but later KV writes only touch the suffix.
    void transfer_checkpoint(bool restore,Ple *ple,int rows) {
        const auto &stream=batch.stream;
        float *slot=checkpoint->data();
        auto copy=[&](float *from,float *to,size_t n) {
            hip::check(hipMemcpyAsync(restore ? to : slot,restore ? slot : from,n*sizeof(float),
                                      hipMemcpyDeviceToDevice,stream.get()));
            slot+=n;
        };
        for (auto &layer:delta) {
            auto &d=layer->branch;
            copy(d.state.data(),d.state.data(),d.state.size());
            copy(d.history.data()+rows*8192,d.window.data(),d.window.size());
            copy(d.k.data(),d.prev_k.data(),rows*2048);
            copy(d.v.data(),d.prev_v.data(),rows*4096);
            copy(d.gate.data(),d.prev_gate.data(),rows*32);
            copy(d.beta.data(),d.prev_beta.data(),rows*32);
        }
        if (ple) {
            if (restore) ple->reset(stream);
            copy(ple->history.data()+rows*8192,ple->window.data(),ple->window.size());
        }
        stream.sync();
    }

    void begin(int pos, int width, int retained, int restored=0) {
        // Restore has pre-populated prev_* and both windows. Skip the old batch's prepare.
        if (!retained) batch.set(width,{pos,pos ? restored : 0,width>1});
        else if (batch.advance(width,retained).start != pos) throw std::logic_error("Swift decode order");
    }
};
} // namespace engine::swift
