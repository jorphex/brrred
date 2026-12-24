// CPU-only, two-block fixture. Capture the 35B path's attention inputs explicitly:
// llama_set_dflash_layer_inputs uses a stream mean for an unknown target size.
#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int width = 64;

void dump(const char *name, const float *row, int n) {
    std::printf("%s", name);
    for (int i = 0; i < n; ++i) std::printf(" %.9g", double(row[i]));
    std::puts("");
}

bool capture(ggml_tensor *t, bool ask, void *data) {
    auto &features = *static_cast<std::vector<float> *>(data);
    // Both sublayers expose hc_mixed. Take the first for each layer in order.
    if (features.size() == 2*width || t->name != "hc_mixed-" + std::to_string(features.size()/width))
        return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || ggml_nelements(t) != width || !ggml_is_contiguous(t)) std::abort();
    const auto *row = static_cast<const float *>(t->data);
    features.insert(features.end(), row, row+width);
    return true;
}

bool trace_draft(ggml_tensor *t, bool ask, void *) {
    const std::string name(t->name);
    if (name != "inp_g_embeddings" && name != "result_output" &&
        name.find("_conv_in-") == std::string::npos && name.find("_conv_out-") == std::string::npos)
        return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) std::abort();
    dump(t->name, static_cast<const float *>(t->data), ggml_nelements(t));
    return true;
}
}

int compare_draft(llama_model *target, const char *prompt, const char *path, int depth) {
    if (depth < 1 || depth > 7 || llama_model_n_embd(target) != width) return 1;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    auto *draft = llama_model_load_from_file(path, mp);
    if (!draft || llama_model_dflash_variant(draft) != LLAMA_DFLASH_VARIANT_DFLASH2 ||
        llama_model_n_embd(draft) != width) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::vector<float> features;
    cp.cb_eval = capture;
    cp.cb_eval_user_data = &features;
    auto *ctx = llama_init_from_model(target, cp);
    if (!ctx) return 1;
    cp.ctx_other = ctx;
    cp.cb_eval = trace_draft;
    cp.cb_eval_user_data = nullptr;
    auto *dft = llama_init_from_model(draft, cp);
    if (!dft) return 1;
    llama_set_embeddings_nextn(dft, true, false);
    llama_set_causal_attn(dft, true);
    auto *vocab = llama_model_get_vocab(target);
    llama_token ids[64];
    const int n = llama_tokenize(vocab, prompt, std::strlen(prompt), ids, 64, true, true);
    if (n <= 0 || n+depth >= 64) return 1;
    auto *batch = llama_batch_ext_init(ctx);
    auto *block = llama_batch_ext_init(dft);
    std::vector<float> prefix;
    for (int i = 0; i < n; ++i) {
        features.clear();
        llama_batch_ext_clear(batch);
        if (llama_batch_ext_add_token(batch, 0, ids[i]) != 0 ||
            !llama_batch_ext_set_pos(batch, 0, &i) ||
            !llama_batch_ext_set_output_logits(batch, 0, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
        llama_synchronize(ctx);
        if (features.size() != 2*width) return 1;
        dump("features", features.data(), features.size());
        prefix.insert(prefix.end(), features.begin(), features.end());
    }
    const auto *scores = llama_get_logits_ith(ctx, -1);
    const int anchor = std::max_element(scores, scores+llama_vocab_n_tokens(vocab)) - scores;
    std::printf("anchor %d\n", anchor);
    // Optional second pass with identical feature rows from our reference.
    const size_t count = std::fread(prefix.data(), sizeof(float), prefix.size(), stdin);
    if (count && count != prefix.size()) return 1;
    for (int i = 0; i < n; ++i) {
        const llama_pos pos[] = {i, i, i, 0};
        if (llama_batch_ext_add_embd(block, 0, {prefix.data()+i*2*width, 1, 2*width}) != i ||
            !llama_batch_ext_set_pos(block, i, pos) ||
            !llama_batch_ext_set_output_logits(block, i, false)) return 1;
    }
    if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, block)) return 1;
    llama_batch_ext_clear(block);
    const int mask = llama_vocab_mask(llama_model_get_vocab(draft));
    for (int i = 0; i <= depth; ++i) {
        int pos = n+i;
        if (llama_batch_ext_add_token(block, 0, i ? mask : anchor) != i ||
            !llama_batch_ext_set_pos(block, i, &pos) ||
            !llama_batch_ext_set_output_logits(block, i, false)) return 1;
    }
    if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, block)) return 1;
    auto *lattice = llama_get_embeddings_nextn(dft);
    int k = llama_model_dflash_selector_top_k(draft), prev = 0;
    if (!lattice || k != 4) return 1;
    for (int i = 1; i <= depth; ++i) {
        auto *row = lattice+i*width;
        dump("candidates", row, k);
        dump("transitions", row+k, k*k);
        auto *choices = row+k+prev*k;
        prev = std::max_element(choices, choices+k)-choices;
        std::printf("proposal %d\n", int(row[prev]));
    }
    llama_batch_ext_free(block);
    llama_batch_ext_free(batch);
    llama_free(dft);
    llama_free(ctx);
    llama_model_free(draft);
    return 0;
}
