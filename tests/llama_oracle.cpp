// Test-only bridge to a CPU-only llama.cpp build. One position per decode.
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <charconv>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

template<typename T>
static void dump(const char *name, const T *values, int n) {
    std::printf("%s", name);
    for (int i = 0; i < n; ++i) std::printf(" %.9g", double(values[i]));
    std::puts("");
}

static bool trace(ggml_tensor *t, bool ask, void *deepseek) {
    const std::string name(t->name);
    if (name.find(' ') != std::string::npos) return false;
    const std::string key = name.substr(0, name.find('-'));
    if (name == "kq_mask_qsa-1" || key == "comp_kq_mask" || key == "cand_mask") {
        if (ask) return true;
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            (key != "cand_mask" && ggml_nrows(t) != 1)) std::abort();
        auto *mask = static_cast<const float *>(t->data);
        std::printf("%s%s", key == "cand_mask" ? "blocks" : "selected",
                    name.c_str() + key.size());
        for (int i = 0; i < ggml_nelements(t); ++i) if (mask[i] == 0) std::printf(" %d", i);
        std::puts("");
        return true;
    }
    if (deepseek) {
        if (key != "engram_gate" && key != "engram_out" && key != "hc_attn_pre" &&
            key != "hc_ffn_pre" && key != "idx_top_k" && key != "attn_derope" &&
            key != "attn_out" && key != "ffn_moe_topk" && key != "ffn_moe_weights_scaled" &&
            key != "ffn_out" && key != "l_out" && key != "hc_out") return false;
    } else if (name != "ple_gate-0" && name != "ple_conv_out-0" && name != "final_output-0" &&
        name != "ffn_out-0" && name != "ffn_out-1" && name != "attn_output-1" &&
        name != "ffn_moe_topk-0" && name != "ffn_moe_topk-1") return false;
    if (ask) return true;
    if (t->type == GGML_TYPE_I32) {
        dump(t->name, static_cast<int32_t *>(t->data), ggml_nelements(t));
    } else {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) std::abort();
        dump(t->name, static_cast<float *>(t->data), ggml_nelements(t));
    }
    return true;
}

int compare_draft(llama_model *, const char *, const char *, int);

int main(int argc, char **argv) {
    if (std::strncmp(ggml_commit(), "f78cebf", 7) != 0) return 2;
    if (argc == 2 && std::strcmp(argv[1], "--q8") == 0) {
        ggml_cpu_init();
        constexpr int n = 96;
        float inputs[2][n], dot;
        alignas(32) unsigned char weights[3*34], activation[3*34];
        if (std::fread(inputs, sizeof(inputs), 1, stdin) != 1) return 1;
        const auto *cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(inputs[0], weights, n);
        cpu->from_float(inputs[1], activation, n);
        cpu->vec_dot(n, &dot, 0, weights, 0, activation, 0, 1);
        std::fwrite(weights, sizeof(weights), 1, stdout);
        std::fwrite(activation, sizeof(activation), 1, stdout);
        std::fwrite(&dot, sizeof(dot), 1, stdout);
        return 0;
    }
    const bool drafting = argc == 6 && std::strcmp(argv[3], "--draft") == 0;
    int budget = 12;
    if (argc == 5) {
        const char *end = argv[4] + std::strlen(argv[4]);
        const auto parsed = std::from_chars(argv[4], end, budget);
        if (parsed.ec != std::errc{} || parsed.ptr != end || budget <= 0 || budget > 4096) return 2;
    } else if (!drafting && argc != 4) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = std::strcmp(argv[3], "--tokenize") == 0;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    if (drafting) {
        int rc = compare_draft(model, argv[2], argv[4], std::atoi(argv[5]));
        llama_model_free(model);
        llama_backend_free();
        return rc;
    }
    const auto *vocab = llama_model_get_vocab(model);
    if (mp.vocab_only) {
        std::vector<llama_token> ids(4096);
        int n = llama_tokenize(vocab, argv[2], std::strlen(argv[2]), ids.data(), ids.size(), true, true);
        if (n <= 0) return 1;
        dump("prompt", ids.data(), n);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = llama_model_n_ctx_train(model);
    if (!cp.n_ctx || cp.n_ctx > 4096) return 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = trace;
    char arch[64] = {};
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 0) return 1;
    if (std::strcmp(arch, "deepseek41") == 0) cp.cb_eval_user_data = model;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    std::vector<llama_token> prompt(cp.n_ctx);
    const int n = llama_tokenize(vocab, argv[2], std::strlen(argv[2]), prompt.data(), prompt.size(), true, true);
    if (n <= 0 || unsigned(n)+budget > cp.n_ctx) return 1;
    dump("prompt", prompt.data(), n);
    auto *chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (std::strcmp(argv[3], "greedy") == 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(20));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(42));
    }
    std::vector<llama_token> output;
    auto *batch = llama_batch_ext_init(ctx);
    for (int i = 0; i < n + budget - 1; ++i) {
        llama_token token = i < n ? prompt[i] : output.back();
        llama_batch_ext_clear(batch);
        if (llama_batch_ext_add_token(batch, 0, token) != 0 ||
            !llama_batch_ext_set_pos(batch, 0, &i) ||
            !llama_batch_ext_set_output_logits(batch, 0, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
        dump("logits", llama_get_logits_ith(ctx, -1), llama_vocab_n_tokens(vocab));
        if (i >= n-1) {
            auto next = llama_sampler_sample(chain, ctx, -1);
            output.push_back(next);
            if (llama_vocab_is_eog(vocab, next)) break;
        }
    }
    dump("output", output.data(), output.size());
    char text[1024];
    int size = llama_detokenize(vocab, output.data(), output.size(), text, sizeof(text), false, true);
    if (size < 0) return 1;
    dump("bytes", reinterpret_cast<unsigned char *>(text), size);
    std::printf("eos %d\n", int(llama_vocab_is_eog(vocab, output.back())));
    llama_batch_ext_free(batch);
    llama_sampler_free(chain);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
