#include "cpu.hpp"

#include <algorithm>

namespace engine::deepseek {

Model::Model(File &&source) : file(std::move(source)), width(file.get<uint64_t>("deepseek41.embedding_length")) {
    require(width == 32 || width == 256, "unsupported DeepSeek width");
    require(file.get<std::string>("general.architecture") == "deepseek41" &&
            file.get<Strings>("tokenizer.ggml.tokens").size() == vocab, "wrong DeepSeek fixture");

    const std::string prefix = "deepseek41.";
    size_t fields = 0;
    auto expect = [&](const std::string &key, const Field &value) {
        auto entry = file.meta.find(prefix+key);
        require(entry != file.meta.end() && entry->second == value, "unsupported DeepSeek " + key);
        ++fields;
    };
    const std::pair<const char *, uint64_t> dimensions[] = {
        {"context_length", context}, {"embedding_length", width}, {"block_count", ratios.size()},
        {"feed_forward_length", width}, {"expert_feed_forward_length", width},
        {"expert_count", 8}, {"expert_used_count", 6}, {"expert_shared_count", 1},
        {"expert_gating_func", 4}, {"hash_layer_count", 0}, {"attention.head_count", heads},
        {"attention.head_count_kv", 1}, {"attention.key_length", head_dim}, {"attention.value_length", head_dim},
        {"attention.q_lora_rank", head_dim}, {"attention.output_group_count", heads},
        {"attention.output_lora_rank", head_dim}, {"attention.sliding_window", window},
        {"rope.dimension_count", 16}, {"attention.indexer.head_count", heads},
        {"attention.indexer.key_length", head_dim}, {"attention.indexer.top_k", 2},
        {"attention.indexer.candidate_source_layer", 3}, {"attention.indexer.candidate_top_k_blocks", 2},
        {"attention.indexer.candidate_block_size", 2}, {"hyper_connection.count", streams},
        {"hyper_connection.sinkhorn_iterations", 20}, {"ple.ngram_size", 4},
        {"ple.heads_per_ngram", 2}, {"embedding_length_per_layer_input", 16}, {"engram.pad_token_id", 2},
    };
    for (auto [key, n] : dimensions) expect(key, n);
    expect("expert_weights_norm", true);
    expect("expert_weights_scale", 1.5f);
    expect("swiglu_clamp_exp", 10.f);
    expect("attention.layer_norm_rms_epsilon", eps);
    expect("rope.freq_base", base);
    expect("attention.compress_rope_freq_base", comp_base);
    expect("attention.compress_ratios", Numbers(ratios.begin(), ratios.end()));
    expect("attention.kv_source_layers", Numbers{1, 3});
    expect("attention.indexer.source_layers", Numbers{1, 3, 4});
    expect("hyper_connection.epsilon", eps);
    expect("ple.layers", Numbers{1});
    expect("ple.layer_multipliers", Numbers{1, 3, 5, 7});
    expect("ple.head_offsets", Numbers(offsets.begin(), offsets.end()));
    expect("ple.head_vocab_sizes", Numbers(sizes.begin(), sizes.end()));
    Numbers mapping(vocab);
    for (size_t i = 0; i < vocab; ++i) mapping[i] = i%193;
    expect("engram.token_map", mapping);
    require(size_t(std::ranges::count_if(file.meta, [&](const auto &entry) {
        return entry.first.starts_with(prefix);
    })) == fields, "unexpected DeepSeek metadata");

    size_t count = 0;
    auto tensor = [&](const std::string &name, Numbers shape, bool packed = false, unsigned format = 0) {
        const auto &t = file.weight(name, shape, packed, format);
        require(t.kind == format || (width == 32 && t.kind == 8), "unsupported DeepSeek type " + name);
        ++count;
        return &t;
    };
    embedding = tensor("token_embd.weight", {width, vocab}, true);
    table = tensor("per_layer_token_embd.weight", {16, offsets.back()+sizes.back()});
    output_norm = tensor("output_norm.weight", {width});
    output = tensor("output.weight", {width, vocab}, true);
    engram_kv = tensor("blk.1.engram_kv.weight", {96, 5*width}, true);
    engram_gate = tensor("blk.1.engram_gate.weight", {width, streams});
    for (size_t i = 0; i < layers.size(); ++i) {
        auto &l = layers[i];
        const auto p = "blk." + std::to_string(i) + ".";
        auto w = [&](const std::string &key, Numbers shape) {
            return tensor(p+key+".weight", shape, shape.size() > 1);
        };
        auto mixer = [&](const std::string &op) {
            auto key = "hc_"+op;
            return Mixer{w(key+"_fn", {streams*width, 24}), w(key+"_scale", {3}),
                         w(key+"_base", {24}), w(op+"_norm", {width})};
        };
        l.attention = mixer("attn");
        l.ffn = mixer("ffn");
        l.sinks = w("attn_sinks", {heads});
        l.qa = w("attn_q_a", {width, head_dim});
        l.qa_norm = w("attn_q_a_norm", {head_dim});
        l.qb = w("attn_q_b", {head_dim, heads*head_dim});
        l.kv = w("attn_kv", {width, head_dim});
        l.kv_norm = w("attn_kv_a_norm", {head_dim});
        l.oa = w("attn_output_a", {head_dim, head_dim, heads});
        l.ob = w("attn_output_b", {heads*head_dim, width});
        if (i == 1 || i == 3) {
            l.compress = w("attn_compressor_kv", {width, head_dim});
            if (i == 1) l.gate = w("attn_compressor_gate", {width, head_dim});
            l.comp_norm = w("attn_compressor_norm", {head_dim});
            l.index_k = w("indexer.attn_k", {head_dim, head_dim});
            l.index_norm = w("indexer.k_norm", {head_dim});
        }
        if (i == 1 || i == 3 || i == 4) {
            l.index_q = w("indexer.attn_q_b", {head_dim, heads*head_dim});
            l.index_proj = w("indexer.proj", {width, heads});
        }
        l.router = w("ffn_gate_inp", {width, 8});
        l.bias = tensor(p+"exp_probs_b.bias", {8});
        auto expert = [&](const std::string &suffix, Numbers shape, unsigned input, unsigned down) {
            auto matrix = [&](const std::string &op, unsigned kind) {
                return tensor(p+"ffn_"+op+"_"+suffix+".weight", shape, true, width == 256 ? kind : 0);
            };
            return FeedForward{matrix("gate", input), matrix("up", input), matrix("down", down)};
        };
        l.routed = expert("exps", {width, width, 8}, 19, i%2 ? 16 : 19);
        l.shared = expert("shexp", {width, width}, 14, 14);
    }
    require(count == file.tensors.size(), "unexpected DeepSeek tensor set");
}

} // namespace engine::deepseek
