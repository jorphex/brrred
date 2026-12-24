#include "dflash.hpp"
#include "ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ENGINE_DFLASH_AVX2 __attribute__((target("avx2,fma")))
#endif

namespace engine::qwen4 {
namespace {

constexpr size_t width = 64, head = 32, window = 8, top = 4, rank = 8, group = 16;
constexpr float eps = 1e-6f, base = 10000000.f;

void validate(const File &file) {
    const std::map<std::string, Field> expected = {
        {"context_length", 64UL}, {"embedding_length", width}, {"feed_forward_length", width},
        {"block_count", 5UL}, {"block_size", Draft::block}, {"target_layers", Numbers{0, 1}},
        {"attention.head_count", width/head}, {"attention.head_count_kv", 1UL},
        {"attention.key_length", head}, {"attention.value_length", head}, {"attention.causal", true},
        {"attention.layer_norm_rms_epsilon", eps}, {"attention.sliding_window", window},
        {"attention.sliding_window_pattern", Flags(5, true)}, {"rope.dimension_count", head},
        {"rope.freq_base", base}, {"selector_rank", rank}, {"selector_top_k", top},
        {"conv_kernel_size", 2UL}, {"conv_group_size", group},
    };
    require(file.get<std::string>("general.architecture") == "dflash", "expected DFlash2");
    size_t count = 0;
    for (const auto &[key, value] : file.meta) {
        if (!key.starts_with("dflash.")) continue;
        auto it = expected.find(key.substr(7));
        require(it != expected.end() && it->second == value, "invalid " + key);
        ++count;
    }
    require(count == expected.size(), "incomplete DFlash2 configuration");
}

} // namespace

Draft::Draft(const Model &target, const std::filesystem::path &path) : target(target), file(path) {
    validate(file);
    const auto &types = target.file.get<Numbers>("tokenizer.ggml.token_type");
    require(target.d == width && target.context <= 64 && target.vocab >= top &&
            file.get<Strings>("tokenizer.ggml.tokens") == target.file.get<Strings>("tokenizer.ggml.tokens"),
            "draft and target differ");
    mask = file.get<uint64_t>("tokenizer.ggml.mask_token_id");
    require(types.size() == target.vocab && mask < types.size() && types[mask] == 3, "invalid mask token");

    size_t bound = 0;
    auto w = [&](const std::string &name, Numbers dims) {
        ++bound;
        return &file.weight(name + ".weight", dims, dims.size() == 2);
    };
    fc = w("fc", {2*width, width});
    enc_norm = w("enc.output_norm", {width});
    out_norm = w("output_norm", {width});
    prev = w("selector_predecessor", {rank, target.vocab});
    next = w("selector_successor", {rank, target.vocab});
    selector = w("selector_hidden", {width, rank});
    for (size_t i = 0; i < std::size(layers); ++i) {
        const auto p = "blk." + std::to_string(i) + ".";
        auto stage = [&](const std::string &op) {
            ++bound;
            return Stage{w(p+op+"_norm", {width}),
                         &file.weight(p+op+"_conv_base", {width, 2, 2}),
                         w(p+op+"_conv_proj", {width, 4*width/group})};
        };
        layers[i] = {stage("attn"), stage("ffn"), w(p+"attn_q", {width, width}),
                     w(p+"attn_k", {width, head}), w(p+"attn_v", {width, head}),
                     w(p+"attn_q_norm", {head}), w(p+"attn_k_norm", {head}),
                     w(p+"attn_output", {width, width}), w(p+"ffn_gate", {width, width}),
                     w(p+"ffn_up", {width, width}), w(p+"ffn_down", {width, width})};
    }
    require(bound == file.tensors.size(), "unexpected draft tensor set");
}

Session::Session(const Draft &model, std::ostream *trace) : Session(model.target, trace) {
    draft = std::make_unique<DraftCache>(model);
    features.resize(m.context*2*width);
}

namespace {

#ifdef ENGINE_DFLASH_AVX2
bool vector_batch(size_t in) {
    return in%8 == 0 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

template<size_t Tokens, size_t Rows>
ENGINE_DFLASH_AVX2
inline void batch_lanes(Input x, const float *rows, __m128 (&sums)[Tokens][Rows]) {
    const size_t in = x.size()/Tokens;
    __m256 lanes[Tokens][Rows]{};
    for (size_t i = 0; i < in; i += 8) {
        __m256 a[Tokens];
        for (size_t t = 0; t < Tokens; ++t)
            a[t] = _mm256_loadu_ps(x.data()+t*in+i);
        for (size_t r = 0; r < Rows; ++r) {
            const auto w = _mm256_loadu_ps(rows+r*in+i);
            for (size_t t = 0; t < Tokens; ++t)
                lanes[t][r] = _mm256_fmadd_ps(a[t], w, lanes[t][r]);
        }
    }
    for (size_t t = 0; t < Tokens; ++t)
        for (size_t r = 0; r < Rows; ++r) {
            const auto v = lanes[t][r];
            sums[t][r] = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        }
}

ENGINE_DFLASH_AVX2
float batch_dot_avx2(Input a, Input b) {
    __m128 sums[1][1];
    batch_lanes(a, b.data(), sums);
    float last[4];
    _mm_storeu_ps(last, sums[0][0]);
    return (last[0]+last[2]) + (last[1]+last[3]);
}

ENGINE_DFLASH_AVX2
void weighted_values_avx2(Input prob, Input values, size_t offset, Vec out) {
    static_assert(head%8 == 0 && window == 8);
    // Keep both padded FMAs of batch_dot, with eight channels per vector.
    static constexpr float zero[head]{};
    const float *rows[16];
    std::ranges::fill(rows, zero);
    for (size_t j = 0; j < values.size()/head; ++j) rows[offset+j] = values.data()+j*head;
    for (size_t h = 0; h < head; h += 8) {
        __m256 lanes[8]{};
        for (size_t j = 0; j < 16; ++j)
            lanes[j%8] = _mm256_fmadd_ps(_mm256_set1_ps(prob[j]), _mm256_loadu_ps(rows[j]+h), lanes[j%8]);
        for (size_t j = 0; j < 4; ++j) lanes[j] = _mm256_add_ps(lanes[j], lanes[j+4]);
        const auto even = _mm256_add_ps(lanes[0], lanes[2]);
        const auto odd = _mm256_add_ps(lanes[1], lanes[3]);
        _mm256_storeu_ps(out.data()+h, _mm256_add_ps(even, odd));
    }
}

template<size_t Tokens>
ENGINE_DFLASH_AVX2
void batch_rows_avx2(Input x, const float *rows, Vec out) {
    const size_t in = x.size()/Tokens, height = out.size()/Tokens;
    for (size_t i = 0; i < height; i += 4) {
        __m128 sums[Tokens][4];
        batch_lanes(x, rows+i*in, sums);
        for (size_t t = 0; t < Tokens; ++t) {
            auto &s = sums[t];
            _MM_TRANSPOSE4_PS(s[0], s[1], s[2], s[3]);
            const auto even = _mm_add_ps(s[0], s[2]);
            const auto odd = _mm_add_ps(s[1], s[3]);
            _mm_storeu_ps(out.data()+t*height+i, _mm_add_ps(even, odd));
        }
    }
}

ENGINE_DFLASH_AVX2
void batch_matrix_avx2(Input x, const float *rows, Vec y, size_t in, size_t out) {
    while (x.size() >= 3*in) {
        batch_rows_avx2<3>(x.first(3*in), rows, y.first(3*out));
        x = x.subspan(3*in);
        y = y.subspan(3*out);
    }
    if (x.size() == 2*in) batch_rows_avx2<2>(x, rows, y);
    else if (!x.empty()) batch_rows_avx2<1>(x, rows, y);
}
#endif

// Batched GGML projections use an eight-lane reduction. Single rows and
// incomplete output tiles take the ordinary target projection path.
float batch_dot(Input a, Input b) {
#ifdef ENGINE_DFLASH_AVX2
    if (vector_batch(a.size())) return batch_dot_avx2(a, b);
#endif
    float lane[8] = {};
    for (size_t i = 0; i < a.size(); ++i) lane[i%8] = std::fma(a[i], b[i], lane[i%8]);
    for (size_t i = 0; i < 4; ++i) lane[i] += lane[i+4];
    return (lane[0]+lane[2]) + (lane[1]+lane[3]);
}

void weighted_values(Input prob, Input values, size_t offset, Vec out) {
#ifdef ENGINE_DFLASH_AVX2
    if (vector_batch(head)) return weighted_values_avx2(prob, values, offset, out);
#endif
    float column[16]{};
    for (size_t h = 0; h < head; ++h) {
        for (size_t j = 0; j < values.size()/head; ++j) column[offset+j] = values[j*head+h];
        out[h] = batch_dot(prob, column);
    }
}

// Sibling projections read identical rows until the next convolution or activation.
// The widest input joins the two target features for at most one draft block.
class Batch {
    Input rows;
    Q8Block packed[Draft::block*2*width/32];
    size_t packed_from;

    void into(const Tensor &w, Vec result, size_t first);

public:
    explicit Batch(Input x) : rows(x), packed_from(x.size()/32) {}
    std::vector<float> project(const Tensor &w, Input prefix = {});
    void update(std::vector<float> &dest, const Tensor &w, size_t keep);
};

void Batch::into(const Tensor &w, Vec result, size_t first) {
    const auto in = w.dims[0], out = w.dims[1], count = rows.size()/in;
    if (!w.blocks.empty()) {
        // After an interrupted proposal, a later layer can need a longer suffix.
        const size_t start = first*in/32;
        auto suffix = std::span(packed).subspan(start, rows.size()/32-start);
        if (start < packed_from) {
            const auto n = packed_from-start;
            quantize(rows.subspan(start*32, n*32), suffix.first(n));
            packed_from = start;
        }
        project_batch(w, suffix, result.subspan(first*out));
        return;
    }
    // The full batch determines rounding, even when only one new row remains.
    const bool batched = count > 1 && out%4 == 0;
#ifdef ENGINE_DFLASH_AVX2
    if (batched && vector_batch(in)) {
        batch_matrix_avx2(rows.subspan(first*in), w.data(), result.subspan(first*out), in, out);
        return;
    }
#endif
    for (size_t i = first; i < count; ++i) {
        auto x = rows.subspan(i*in, in);
        auto y = result.subspan(i*out, out);
        if (!batched) {
            engine::project(w, x, y, {});
        } else {
            for (size_t j = 0; j < out; ++j)
                y[j] = batch_dot(x, {w.data()+j*in, in});
        }
    }
}

std::vector<float> Batch::project(const Tensor &w, Input prefix) {
    std::vector<float> result(prefix.size()+rows.size()/w.dims[0]*w.dims[1]);
    std::ranges::copy(prefix, result.begin());
    into(w, Vec(result).subspan(prefix.size()), 0);
    return result;
}

void norm_rows(Input x, Vec y, const Tensor &norm) {
    for (size_t i = 0; i < x.size(); i += width)
        normalize(x.subspan(i, width), y.subspan(i, width), norm.values, eps);
}

void convolve(Vec rows, Input coeff, const Tensor &bias, size_t side) {
    // Walk backwards so the previous row is still the original input. Each
    // anchor starts a new convolution, independent of the injected prefix.
    for (size_t i = rows.size(); i-- > 0;) {
        auto tap = [&](size_t t) {
            const size_t index = 2*side + t;
            return coeff[(4*(i/width)+index)*(width/group)+(i%width)/group]
                   + bias.values[index*width+i%width];
        };
        rows[i] *= tap(0);
        if (i >= width) rows[i] += tap(1)*rows[i-width];
    }
}

void Batch::update(std::vector<float> &dest, const Tensor &w, size_t keep) {
    const auto retained = keep*w.dims[1];
    if (retained && retained < dest.size())
        std::copy(dest.end()-retained, dest.end(), dest.begin());
    dest.reserve((window-1)*w.dims[1]);
    dest.resize(rows.size()/w.dims[0]*w.dims[1]);
    // Project only the suffix, but choose arithmetic from the whole visible window.
    into(w, dest, keep);
}

} // namespace

std::vector<float> Draft::Block::attention(Input x, Input prefix_k, Input prefix_v, size_t pos) const {
    Batch local(x);
    auto queries = local.project(*q);
    auto keys = local.project(*k, prefix_k), values = local.project(*v, prefix_v);
    const size_t prefix = prefix_k.size()/head, origin = pos-prefix;
    for (size_t i = prefix; i < keys.size()/head; ++i)
        rotate(Vec(keys).subspan(i*head, head), *k_norm, origin+i, eps, base);

    std::vector<float> result(x.size());
    for (size_t i = 0; i < queries.size(); i += head) {
        const auto row = i/width, end = prefix+row+1;
        const auto start = end > window ? end-window : 0;
        auto query = Vec(queries).subspan(i, head);
        rotate(query, *q_norm, pos+row, eps, base);
        // An eight-position window can cross two aligned softmax groups.
        const size_t offset = (origin+start)%8;
        float prob[16];
        std::ranges::fill(prob, -INFINITY);
        for (size_t j = start; j < end; ++j)
            prob[offset+j-start] = dot(query, Input(keys).subspan(j*head, head)) * (1.f/std::sqrt(float(head)));
        softmax(prob);
        weighted_values(prob, Input(values).subspan(start*head, (end-start)*head),
                        offset, Vec(result).subspan(i, head));
    }
    return Batch(result).project(*out);
}

std::vector<int> Session::propose(int anchor, size_t depth) const {
    require(valid && draft && position() && depth && depth < Draft::block &&
            position()+depth < m.context && anchor >= 0 && size_t(anchor) < m.vocab, "invalid draft block");
    const auto &d = draft->model;
    const size_t pos = position(), count = std::min(window-1, pos), origin = pos-count;
    // Fill each stage at its original evaluation point, including on retries.
    auto refresh = [&](size_t &end, auto fill) {
        std::lock_guard lock(draft->mutex);
        if (end == pos) return;
        // A lone F32 row uses a different reduction. Recompute it when the prefix grows.
        const size_t keep = end > 1 && end > origin ? end-origin : 0;
        end = 0; // A failed fill must be rebuilt in full.
        fill(keep);
        end = pos;
    };
    refresh(draft->end, [&](size_t keep) {
        draft->layers.resize(std::size(d.layers));
        Batch taps(Input(features).subspan(origin*2*width, count*2*width));
        taps.update(draft->encoded, *d.fc, keep);
        auto fresh = Vec(draft->encoded).subspan(keep*width);
        norm_rows(fresh, fresh, *d.enc_norm);
    });
    record("draft.inp_g_embeddings", draft->encoded);
    Batch prefix(draft->encoded);

    std::vector<float> x((depth+1)*width), z(x.size());
    for (size_t i = 0; i <= depth; ++i)
        gather(*m.embedding, i ? d.mask : anchor, Vec(x).subspan(i*width, width));
    for (size_t i = 0; i < std::size(d.layers); ++i) {
        const auto &layer = d.layers[i];
        for (bool attn : {true, false}) {
            const auto &stage = attn ? layer.attn : layer.ffn;
            const std::string name = attn ? "draft.attn_conv_" : "draft.ffn_conv_";
            norm_rows(x, z, *stage.norm);
            auto coeff = Batch(z).project(*stage.coeff);
            convolve(z, coeff, *stage.base, 0);
            record(name+"in-"+std::to_string(i), z);
            std::vector<float> y;
            if (attn) {
                auto &kv = draft->layers[i];
                refresh(kv.end, [&](size_t keep) {
                    prefix.update(kv.keys, *layer.k, keep);
                    prefix.update(kv.values, *layer.v, keep);
                    for (size_t j = keep; j < count; ++j)
                        rotate(Vec(kv.keys).subspan(j*head, head), *layer.k_norm, origin+j, eps, base);
                });
                y = layer.attention(z, kv.keys, kv.values, pos);
            } else {
                Batch input(z);
                auto gate = input.project(*layer.gate), up = input.project(*layer.up);
                for (size_t j = 0; j < gate.size(); ++j) gate[j] = silu(gate[j])*up[j];
                y = Batch(gate).project(*layer.down);
            }
            convolve(y, coeff, *stage.base, 1);
            record(name+"out-"+std::to_string(i), y);
            for (size_t j = 0; j < x.size(); ++j) x[j] += y[j];
        }
    }
    norm_rows(x, x, *d.out_norm);
    Batch output(x);
    const auto logits = output.project(*m.output), gates = output.project(*d.selector);
    record("draft.result_output", logits);

    std::vector<int> ids(m.vocab), proposal;
    std::array<int, top> previous;
    previous.fill(anchor);
    size_t slot = 0;
    for (size_t i = 1; i <= depth; ++i) {
        auto unary = Input(logits).subspan(i*m.vocab, m.vocab);
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin()+top, ids.end(),
                          [&](int a, int b) { return unary[a] > unary[b]; });
        // The pinned ggml_top_k swaps the first two unordered candidates.
        std::swap(ids[0], ids[1]);
        float candidates[top], transitions[top*top];
        for (size_t j = 0; j < top; ++j) candidates[j] = ids[j];
        for (size_t j = 0; j < top; ++j) {
            float conditioned[rank];
            for (size_t r = 0; r < rank; ++r)
                conditioned[r] = d.prev->values[previous[j]*rank+r]*gates[i*rank+r];
            for (size_t k = 0; k < top; ++k) {
                Input next(d.next->data()+ids[k]*rank, rank);
                float score = i == 1 ? dot(conditioned, next) : batch_dot(conditioned, next);
                transitions[j*top+k] = score + unary[ids[k]];
            }
        }
        record("draft.candidates", candidates);
        record("draft.transitions", transitions);
        auto row = Input(transitions).subspan(slot*top, top);
        slot = std::ranges::max_element(row) - row.begin();
        proposal.push_back(ids[slot]);
        std::copy_n(ids.begin(), top, previous.begin());
    }
    return proposal;
}

} // namespace engine::qwen4
