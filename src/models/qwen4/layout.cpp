#include "cpu.hpp"

#include <algorithm>
#include <cmath>

namespace engine::qwen4 {

Model::Model(File &&source) : file(std::move(source)) {
    const std::string prefix = "qwen4exp.";
    auto dim = [&](const std::string &key) -> size_t {
        auto n = file.get<uint64_t>(prefix + key);
        require(n && n <= 4096, "invalid tiny model dimension " + key);
        return n;
    };
    const auto &schedule = file.meta.at(prefix + "attention.recurrent_layers");
    require(file.get<std::string>("general.architecture") == "qwen4exp" && dim("block_count") == 2 &&
            (schedule == Field{Flags{true, false}} || schedule == Field{Numbers{1, 0}}) &&
            file.get<Numbers>(prefix + "ple.layers") == Numbers{0}, "expected two-block hybrid fixture");
    for (auto name : {"nextn_predict_layers", "leading_dense_block_count"})
        if (file.meta.contains(prefix + name))
            require(file.get<uint64_t>(prefix + name) == 0, "unsupported extra layers");
    for (auto name : {"expert_weights_scale", "attention.scale", "rope.scaling.factor"}) {
        if (!file.meta.contains(prefix + name)) continue;
        float v = file.get<float>(prefix + name);
        require(v == 0 || (v == 1 && std::string_view(name) != "attention.scale"), "unsupported scale");
    }
    vocab = file.get<Strings>("tokenizer.ggml.tokens").size();
    context = dim("context_length");
    d = dim("embedding_length");
    streams = dim("hyper_connection.count");
    wide = streams*d;
    rank = dim("hyper_connection.low_rank");
    experts = dim("expert_count");
    top = dim("expert_used_count");
    ff = dim("expert_feed_forward_length");
    shared = dim("expert_shared_feed_forward_length");
    epsilon = file.get<float>(prefix + "attention.layer_norm_rms_epsilon");
    base = file.get<float>(prefix + "rope.freq_base");
    require(vocab && vocab <= 4096 && streams > 1 && top <= experts &&
            std::isfinite(epsilon) && epsilon > 0 && std::isfinite(base) && base > 0, "invalid model");
    heads = dim("attention.head_count");
    kv = dim("attention.head_count_kv");
    head = dim("attention.key_length");
    require(heads % kv == 0 && head % 2 == 0 && dim("attention.value_length") == head &&
            dim("rope.dimension_count") == head, "unsupported attention layout");
    index_top = dim("attention.indexer.top_k");
    index_heads = dim("attention.indexer.head_count");
    if (file.meta.contains(prefix + "attention.compress_ratios")) {
        const auto &r = file.get<Numbers>(prefix + "attention.compress_ratios");
        require(r.size() == 2 && (!r[0] || r[0] == r[1]) &&
                (!r[1] || (r[1] > 1 && index_top % r[1] == 0)), "invalid indexer pools");
        ratio = r[1];
    }
    pool_count = ratio ? (context+ratio-1)/ratio : 0;
    groups = dim("ssm.group_count");
    state = dim("ssm.state_size");
    inner = dim("ssm.inner_size");
    conv = dim("ssm.conv_kernel");
    require(dim("ssm.time_step_rank") == groups && inner == groups*state, "invalid recurrent heads");

    ngram = dim("ple.ngram_size");
    per_gram = dim("ple.heads_per_ngram");
    part = dim("embedding_length_per_layer_input");
    kernel = dim("ple.conv_kernel");
    eos = file.get<uint64_t>(prefix + "ple.eos_token_id");
    multipliers = file.get<Numbers>(prefix + "ple.layer_multipliers");
    offsets = file.get<Numbers>(prefix + "ple.head_offsets");
    sizes = file.get<Numbers>(prefix + "ple.head_vocab_sizes");
    require(ngram >= 2 && ngram <= 16 && multipliers.size() == ngram &&
            offsets.size() == sizes.size() && sizes.size() == (ngram-1)*per_gram &&
            sizes.size()*part == d && eos < vocab, "invalid PLE layout");
    uint64_t rows = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        require(sizes[i] && offsets[i] <= (1 << 24) && sizes[i] <= (1 << 24), "invalid PLE range");
        rows = std::max(rows, offsets[i]+sizes[i]);
    }

    auto w = [&](const std::string &key, Numbers dims, bool packed = true) {
        return &file.weight(key + ".weight", dims, packed);
    };
    auto mixer = [&](const std::string &name, bool inject = true) {
        return Mixer{w(name+"_norm", {d, streams}, false), w(name+"_down", {wide, rank}),
                     w(name+"_up", {rank, wide}), inject ? w(name+"_inject", {wide, streams}) : nullptr};
    };
    embedding = w("token_embd", {d, vocab});
    output = w("output", {d, vocab});
    final = mixer("output_hc", false);
    for (size_t i = 0; i < 2; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        layers[i] = {mixer(b+"hc_attn"), mixer(b+"hc_ffn"),
                     w(b+"ffn_gate_inp", {d, experts}), w(b+"ffn_gate_up_exps", {d, 2*ff, experts}),
                     w(b+"ffn_down_exps", {ff, d, experts}), w(b+"ffn_gate_inp_shexp", {d}, false),
                     w(b+"ffn_gate_shexp", {d, shared}), w(b+"ffn_up_shexp", {d, shared}),
                     w(b+"ffn_down_shexp", {shared, d})};
    }
    require(!file.tensors.contains("per_layer_token_embd.scale"), "scaled PLE unsupported");
    ple_table = w("per_layer_token_embd", {part, rows});
    ple_key = w("blk.0.ple_key", {d, wide});
    ple_value = w("blk.0.ple_value", {d, d});
    ple_conv = w("blk.0.ple_conv1d", {kernel, 1, wide}, false);
    ple_norm_q = w("blk.0.ple_norm_query", {d, streams}, false);
    ple_norm_k = w("blk.0.ple_norm_key", {d, streams}, false);
    ple_norm_c = w("blk.0.ple_norm_conv", {d, streams}, false);
    qkv = w("blk.0.attn_qkv", {d, 3*inner});
    gate = w("blk.0.attn_gate", {d, inner});
    alpha = w("blk.0.ssm_alpha", {d, groups});
    beta = w("blk.0.ssm_beta", {d, groups});
    dt = &file.weight("blk.0.ssm_dt.bias", {groups});
    decay = &file.weight("blk.0.ssm_a", {groups});
    filter = w("blk.0.ssm_conv1d", {conv, 3*inner}, false);
    ssm_norm = w("blk.0.ssm_norm", {state}, false);
    ssm_out = w("blk.0.ssm_out", {inner, d});
    query = w("blk.1.attn_q", {d, 2*heads*head});
    key = w("blk.1.attn_k", {d, kv*head});
    value = w("blk.1.attn_v", {d, kv*head});
    q_norm = w("blk.1.attn_q_norm", {head}, false);
    k_norm = w("blk.1.attn_k_norm", {head}, false);
    attn_out = w("blk.1.attn_output", {heads*head, d});

    size_t idx = dim("attention.indexer.key_length");
    require(!ratio || idx == head, "expected full-width indexer heads");
    index_q = w("blk.1.indexer.q_proj", {d, index_heads*idx});
    index_k = w("blk.1.indexer.k_proj", {d, idx});
    index_q_norm = w("blk.1.indexer.q_norm", {idx}, false);
    index_k_norm = w("blk.1.indexer.k_norm", {idx}, false);

    // Residual, mixed input, output and gains survive the current operator.
    // Mutually exclusive stages share the largest scratch region.
    workspace = wide + 2*d + streams +
        std::max({2*wide + rank, 3*wide + 2*d + streams, 5*inner + 2*groups,
                  3*heads*head + 2*((context+31)/32)*32, index_heads*idx + pool_count,
                  experts + std::max({top, 2*ff, 2*shared}) + d});
    size_t history = (kernel-1)*ngram*wide + (conv-1)*3*inner + inner*state + 2*context*kv*head;
    require(workspace + history + pool_count*idx <= (1 << 24), "CPU workspace and state exceed budget");
}

} // namespace engine::qwen4
