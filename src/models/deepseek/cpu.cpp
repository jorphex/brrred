#include "cpu.hpp"
#include "kernels/iq.hpp"
#include "models/qwen4/ops.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <type_traits>

namespace engine::deepseek {
namespace {

using qwen4::normalize;
const float scale = 1.f / std::sqrt(float(head_dim));

void linear(const Tensor *w, Input x, Vec y, size_t expert = 0) {
    Q8Block scratch[streams*head_dim/32];
    project(*w, x, y, scratch, expert);
}

void linear(const Tensor *w, std::span<const iq::Q8K, 1> x, Vec y, size_t expert) {
    std::visit([&](const auto &blocks) {
        if constexpr (std::is_same_v<std::decay_t<decltype(blocks)>, std::monostate>)
            throw std::invalid_argument("expected packed expert weights");
        else
            iq::project(std::span(blocks).subspan(expert*y.size(), y.size()), x, y);
    }, w->expert);
}

void rotate(Vec x, int position, float frequency) {
    const float step = std::pow(frequency, -2.f/16);
    float angle = float(position);
    for (size_t j = head_dim-16; j < head_dim; j += 2, angle *= step) {
        float c = std::cos(angle), s = std::sin(angle), a = x[j], b = x[j+1];
        x[j] = a*c - b*s;
        x[j+1] = b*c + a*s;
    }
}

float sigmoid(float x) {
    return 1.f / (1.f + std::exp(-x));
}

struct Mix {
    float pre[streams], post[streams], combine[streams][streams];
};

template<size_t width>
Mix hyper(const Mixer &op, Input x) {
    float normalized[streams*width], z[24];
    normalize(x, normalized, {}, eps);
    linear(op.fn, normalized, z);
    for (size_t j = 0; j < 24; ++j)
        z[j] = z[j]*op.scale->data()[std::min(j/streams, size_t(2))] + op.bias->data()[j];

    Mix mix;
    for (size_t i = 0; i < streams; ++i) {
        mix.pre[i] = sigmoid(z[i])+eps;
        mix.post[i] = 2*sigmoid(z[streams+i]);
        auto row = z+2*streams+i*streams;
        auto peak = *std::max_element(row, row+streams);
        float sum = 0;
        for (size_t j = 0; j < streams; ++j)
            sum += mix.combine[i][j] = std::exp(row[j]-peak);
        for (float &v : mix.combine[i]) v = v*(1.f/sum) + eps;
    }
    // Sinkhorn starts with a column pass. The epsilon precedes the rounded sum.
    for (int pass = 0; pass < 39; ++pass) {
        for (size_t i = 0; i < streams; ++i) {
            auto entry = [&](size_t j) -> float & {
                return pass%2 ? mix.combine[i][j] : mix.combine[j][i];
            };
            float sum = eps;
            for (size_t j = 0; j < streams; ++j) sum += entry(j);
            for (size_t j = 0; j < streams; ++j) entry(j) *= 1.f/sum;
        }
    }
    return mix;
}

template<size_t N>
std::array<size_t, 2> top_two(const std::array<float, N> &scores) {
    std::array<size_t, N> order;
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin()+2, order.end(),
                      [&](auto a, auto b) { return scores[a] > scores[b]; });
    // The pinned ggml_top_k exchanges the first pair, including on ties.
    return {order[1], order[0]};
}

} // namespace

template<class T>
void Session::record(const char *name, const T &values, int layer) const {
    for (auto v : values) require(std::isfinite(v), "nonfinite DeepSeek output");
    if (!trace) return;
    *trace << name;
    if (layer >= 0) *trace << '-' << layer;
    for (auto v : values) *trace << ' ' << v;
    *trace << '\n';
}

template<size_t width>
void Session::engram(Vec x, int token) {
    float emb[96], kv[5*width];
    size_t hash = token%193;
    for (size_t n = 1; n <= 3; ++n) {
        hash ^= (used >= n ? history[used-n]%193 : 2)*(2*n+1);
        for (size_t j = 2*n-2; j < 2*n; ++j)
            gather(*m.table, offsets[j]+hash%sizes[j], {emb+j*16, 16});
    }
    linear(m.engram_kv, emb, kv);
    float gates[streams];
    for (size_t s = 0; s < streams; ++s) {
        std::array<float, width> a, b;
        auto row = Vec(x).subspan(s*width, width);
        normalize(row, a, {}, eps);
        normalize({kv+s*width, width}, b, {}, eps);
        double sum = 0;
        for (size_t j = 0; j < width; ++j)
            sum += a[j]*b[j]*m.engram_gate->data()[s*width+j];
        float score = float(sum)*(1.f/std::sqrt(float(width)));
        gates[s] = sigmoid((score < 0 ? -1.f : 1.f)*std::sqrt(std::max(std::abs(score), eps)));
        for (size_t j = 0; j < width; ++j) row[j] += gates[s]*kv[streams*width+j];
    }
    record("engram_gate", gates, 1);
    record("engram_out", x, 1);
}

void Session::compress(const Layer &l, Input x, Cache &cache, size_t ratio) {
    if (ratio == 2 && used%2 == 0) {
        linear(l.compress, x, latent);
        linear(l.gate, x, gate);
        return;
    }
    auto &value = cache.values[used/ratio];
    auto &key = cache.index[used/ratio];
    linear(l.compress, x, value);
    if (ratio == 2) {
        Row next;
        linear(l.gate, x, next);
        for (size_t j = 0; j < head_dim; ++j) {
            float peak = std::max(gate[j], next[j]);
            float a = std::exp(gate[j]-peak), b = std::exp(next[j]-peak);
            float inv = 1.0 / (double(a)+b);
            value[j] = latent[j]*(a*inv) + value[j]*(b*inv);
        }
    }
    normalize(value, value, l.comp_norm->values, eps);
    linear(l.index_k, value, key);
    normalize(key, key, l.index_norm->values, eps);
    rotate(value, used+1-ratio, comp_base);
    rotate(key, used+1-ratio, comp_base);
}

Session::Pair Session::select(size_t i, Input x, Input qr, const Cache &cache, Pair &blocks) {
    const auto &l = m.layers[i];
    const auto count = (used+1)/ratios[i];
    float query[heads*head_dim], weights[heads];
    linear(l.index_q, qr, query);
    linear(l.index_proj, x, weights);
    std::array<float, padded> rank{};
    std::fill(rank.begin()+count, rank.end(), -INFINITY);
    for (size_t h = 0; h < heads; ++h) {
        Vec head(query+h*head_dim, head_dim);
        rotate(head, used, comp_base);
        float weight = weights[h] * (1.f/std::sqrt(float(heads*head_dim)));
        for (size_t k = 0; k < count; ++k)
            rank[k] += std::max(dot(cache.index[k], head), 0.f)*weight;
    }
    for (size_t k = 0; k < count; ++k) require(std::isfinite(rank[k]), "invalid index score");
    if (i == 3) {
        std::array<float, padded/2> maxima;
        for (size_t k = 0; k < maxima.size(); ++k)
            maxima[k] = std::max(rank[2*k], rank[2*k+1]);
        maxima[(count-1)/2] += 1e30f;
        blocks = top_two(maxima);
        std::ranges::sort(blocks);
    } else if (i == 4) {
        record("blocks", blocks, i);
        for (size_t k = 0; k < count; ++k)
            if (k/2 != blocks[0] && k/2 != blocks[1]) rank[k] = -INFINITY;
    }
    auto selected = top_two(rank);
    record("idx_top_k", selected, i);
    std::ranges::sort(selected);
    return selected;
}

void Session::attention(size_t i, Input x, Pair &selected, Pair &blocks, Vec result) {
    const auto &l = m.layers[i];
    const auto ratio = ratios[i];
    float frequency = ratio ? comp_base : base;
    Row qr;
    std::array<float, heads*head_dim> query, grouped, output;
    linear(l.qa, x, qr);
    normalize(qr, qr, l.qa_norm->values, eps);
    linear(l.qb, qr, query);
    auto &kv = raw[i][used];
    linear(l.kv, x, kv);
    normalize(kv, kv, l.kv_norm->values, eps);
    rotate(kv, used, frequency);

    // Retain the physical lanes of the two padded caches through both reductions.
    auto &cache = ratio == 2 ? pairs : singles;
    std::array<size_t, window+2> positions;
    size_t count = 0;
    for (size_t k = used+1-std::min(used+1, window); k <= used; ++k) positions[count++] = k;
    if (ratio) {
        if (l.compress) compress(l, x, cache, ratio);
        if (l.index_q) selected = select(i, x, qr, cache, blocks);
        for (size_t k : selected)
            if (k < (used+1)/ratio) positions[count++] = padded+k;
        record("selected", std::span(positions).first(count), i);
    }
    auto key = [&](size_t k) -> const Row & {
        return k < padded ? raw[i][k] : cache.values[k-padded];
    };
    const auto length = ratio ? 2*padded : padded;
    for (size_t h = 0; h < heads; ++h) {
        auto q = Vec(query).subspan(h*head_dim, head_dim);
        rotate(q, used, frequency);
        float weights[2*padded], column[2*padded] = {};
        std::fill_n(weights, length, -INFINITY);
        for (size_t k : std::span(positions).first(count)) weights[k] = dot(key(k), q)*scale;
        qwen4::softmax({weights, length}, l.sinks->data()[h]);
        auto row = Vec(output).subspan(h*head_dim, head_dim);
        for (size_t j = 0; j < head_dim; ++j) {
            for (size_t k : std::span(positions).first(count)) column[k] = key(k)[j];
            row[j] = dot(Input(column, length), Input(weights, length));
        }
        rotate(row, -int(used), frequency);
        linear(l.oa, row, Vec(grouped).subspan(h*head_dim, head_dim), h);
    }
    record("attn_derope", output, i);
    linear(l.ob, grouped, result);
}

template<size_t width>
void Session::experts(size_t i, Input x, Vec result) {
    const auto &l = m.layers[i];
    float probs[8], rank[8], weights[6];
    std::array<size_t, 8> order;
    linear(l.router, x, probs);
    for (size_t j = 0; j < order.size(); ++j) {
        auto &v = probs[j];
        v = std::sqrt(v > 20.f ? v : std::log1p(std::exp(v)));
        rank[j] = v+l.bias->data()[j];
        require(std::isfinite(rank[j]), "invalid expert score");
        order[j] = j;
    }
    std::partial_sort(order.begin(), order.begin()+6, order.end(), [&](auto a, auto b) {
        return rank[a] == rank[b] ? a < b : rank[a] > rank[b];
    });
    double sum = 0;
    for (size_t j = 0; j < 6; ++j) sum += probs[order[j]];
    for (size_t j = 0; j < 6; ++j) weights[j] = probs[order[j]]/(float(sum)+1e-20f)*1.5f;
    record("ffn_moe_topk", std::span(order).first(6), i);
    record("ffn_moe_weights_scaled", weights, i);

    auto encode = [](Input row) {
        if constexpr (width == 256) {
            std::array<iq::Q8K, 1> block;
            iq::quantize(row, block);
            return block;
        } else return row;
    };
    const auto input = encode(x);
    std::ranges::fill(result, 0.f);
    auto accumulate = [&](const FeedForward &ff, size_t id, float weight) {
        std::array<float, width> g, up, down;
        linear(ff.gate, input, g, id);
        linear(ff.up, input, up, id);
        for (size_t j = 0; j < width; ++j) {
            float a = std::min(g[j], 10.f);
            g[j] = a/(1.f+std::exp(-a))*std::clamp(up[j], -10.f, 10.f);
        }
        linear(ff.down, encode(g), down, id);
        for (size_t j = 0; j < width; ++j) result[j] += weight*down[j];
    };
    for (size_t j = 0; j < 6; ++j) accumulate(l.routed, order[j], weights[j]);
    accumulate(l.shared, 0, 1.f);
}

template<size_t width>
void Session::step(int token) {
    using State = std::array<float, width*streams>;
    State x;
    gather(*m.embedding, token, Vec(x).first(width));
    for (size_t s = 1; s < streams; ++s) std::copy_n(x.begin(), width, x.begin()+s*width);
    Pair selected{}, blocks{};
    Mix mix{};
    auto reduce = [&] {
        std::array<float, width> row{};
        for (size_t s = 0; s < streams; ++s)
            for (size_t j = 0; j < width; ++j) row[j] += x[s*width+j]*mix.pre[s];
        return row;
    };
    for (size_t i = 0; i < m.layers.size(); ++i) {
        if (i == 1) engram<width>(x, token);
        const auto &l = m.layers[i];
        for (bool attn : {true, false}) {
            // The preceding sublayer supplies the input weights for this one.
            const auto &op = attn ? l.attention : l.ffn;
            std::array<float, width> row;
            if (i == 0 && attn) std::copy_n(x.begin(), width, row.begin());
            else row = reduce();
            record(attn ? "hc_attn_pre" : "hc_ffn_pre", row, i);
            mix = hyper<width>(op, x);
            normalize(row, row, op.norm->values, eps);
            std::array<float, width> y;
            if (attn) attention(i, row, selected, blocks, y);
            else experts<width>(i, row, y);
            record(attn ? "attn_out" : "ffn_out", y, i);
            State next;
            for (size_t dst = 0; dst < streams; ++dst) {
                for (size_t j = 0; j < width; ++j) {
                    float v = mix.post[dst]*y[j];
                    for (size_t s = 0; s < streams; ++s) v += mix.combine[s][dst]*x[s*width+j];
                    next[dst*width+j] = v;
                }
            }
            x = next;
        }
        record("l_out", x, i);
    }
    std::array<float, width> final = reduce();
    record("hc_out", final);
    normalize(final, final, m.output_norm->values, eps);
    linear(m.output, final, scores);
    record("logits", scores);
    history[used++] = token;
}

void Session::prefill(std::span<const int> ids) {
    require(valid, "discard session after failed evaluation");
    require(!ids.empty() && ids.size() <= m.context-used, "invalid context length");
    for (int id : ids) require(id >= 0 && size_t(id) < m.vocab, "invalid token ID");
    valid = false;
    for (int id : ids) {
        if (m.width == 256) step<256>(id);
        else step<32>(id);
    }
    valid = true;
}

Input Session::logits() const {
    require(valid && used, "no valid logits");
    return scores;
}

Session Session::snapshot() const {
    require(valid, "cannot snapshot interrupted evaluation");
    auto copy = *this;
    copy.trace = nullptr;
    return copy;
}

} // namespace engine::deepseek
