#include "cpu.hpp"
#include "ops.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ENGINE_QWEN_AVX2 __attribute__((target("avx2,fma")))
#endif

namespace engine::qwen4 {

static Vec take(Vec &arena, size_t n) {
    require(n <= arena.size(), "scratch overflow");
    auto result = arena.first(n);
    arena = arena.subspan(n);
    return result;
}

static float sigmoid(float x) {
    return 1.f / (1.f + std::exp(-x));
}

// Match the pinned GGML AVX2 range reduction and rounding.
#ifdef ENGINE_QWEN_AVX2
[[gnu::always_inline]]
#endif
static inline float exp_polynomial(float x) {
    require(std::isfinite(x), "invalid exponential input");
    x = std::clamp(x, -100.f, 100.f);
    float n = std::fma(x, 0x1.715476p0f, 0x1.8p23f) - 0x1.8p23f;
    float b = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    float u = b*b;
    float hi = std::fma(b, 0x1.0e4020p-7f, 0x1.573e2ep-5f);
    float mid = std::fma(b, 0x1.555e66p-3f, 0x1.fffdb6p-2f);
    float p = std::fma(u, std::fma(u, hi, mid), b*0x1.ffffecp-1f);
    return std::scalbn(1.f+p, int(n));
}

#ifdef ENGINE_QWEN_AVX2
static bool has_avx2_fma() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

ENGINE_QWEN_AVX2
static float exp_fma(float x) {
    return exp_polynomial(x);
}
#endif

static float avx_exp(float x) {
#ifdef ENGINE_QWEN_AVX2
    if (has_avx2_fma()) return exp_fma(x);
#endif
    return exp_polynomial(x);
}

float silu(float x) {
    return x / (1.f + avx_exp(-x));
}

// RMSNorm and PLE accumulate rounded FP32 products in double.
static float sum_products(Input x, Input y) {
    double sum = 0;
    for (size_t i = 0; i < x.size(); ++i) sum += x[i]*y[i];
    return float(sum);
}

void normalize(Input x, Vec y, Input gamma, float eps) {
    float scale = 1.f / std::sqrt(sum_products(x, x)/x.size() + eps);
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * scale * (gamma.empty() ? 1.f : gamma[i]);
}

static void grouped(Input x, Vec y, size_t d, const Tensor &norm, float eps) {
    for (size_t i = 0; i < x.size(); i += d)
        normalize(x.subspan(i, d), y.subspan(i, d), {norm.data()+i, d}, eps);
}

static void convolve(Vec x, Vec history, const Tensor &filter, size_t dilation) {
    auto n = x.size(), taps = filter.dims[0];
    for (size_t i = 0; i < n; ++i) {
        const float *w = filter.data() + i*taps;
        float sum = 0;
        for (size_t t = 0; t+1 < taps; ++t) sum += history[t*dilation*n + i]*w[t];
        sum += x[i]*w[taps-1];
        if (!history.empty()) {
            for (size_t p = i; p+n < history.size(); p += n) history[p] = history[p+n];
            history[history.size()-n+i] = x[i];
        }
        x[i] = silu(sum);
    }
}

void softmax(Vec scores, float sink) {
    float peak = std::max(sink, *std::max_element(scores.begin(), scores.end()));
    double total = 0;
    size_t i = 0;
    for (; i+8 <= scores.size(); i += 8) {
        auto group = scores.subspan(i, 8);
        for (float &v : group) v = v == -INFINITY ? 0.f : avx_exp(v-peak);
        float a = group[0]+group[4], b = group[1]+group[5];
        float c = group[2]+group[6], d = group[3]+group[7];
        total += (a+c) + (b+d);
    }
    for (float &v : scores.subspan(i)) total += v = std::exp(v-peak);
    if (sink != -INFINITY) total += std::exp(sink-peak);
    const float scale = 1.0 / total;
    for (float &v : scores) v *= scale;
}

Session::Session(const Model &model, std::ostream *trace)
    : m(model), trace(trace),
      storage(static_cast<float *>(std::aligned_alloc(64, ((m.workspace+15)/16)*64)), &std::free),
      quant(std::max({m.wide, m.rank, m.ff, m.shared, m.inner, m.heads*m.head})/32),
      order(m.experts), pool_order(m.pool_count), pools(m.pool_count*m.head),
      scores(m.vocab), ple_history((m.kernel-1)*m.ngram*m.wide),
      conv_history((m.conv-1)*3*m.inner), delta(m.inner*m.state),
      keys(m.context*m.kv*m.head), values(keys.size()) {
    if (!storage) throw std::bad_alloc();
    history.reserve(m.context);
    if (m.ratio) selected.reserve(m.context);
}

Session Session::snapshot() const {
    require(valid, "cannot snapshot interrupted evaluation");
    Session branch(m);
    if (draft) branch.draft = std::make_unique<DraftCache>(draft->model);
    branch.features = features;
    branch.history = history;
    branch.scores = scores;
    branch.ple_history = ple_history;
    branch.conv_history = conv_history;
    branch.delta = delta;
    const auto used = position()*m.kv*m.head;
    std::copy_n(keys.begin(), used, branch.keys.begin());
    for (size_t i = 0; i < values.size(); i += m.context)
        std::copy_n(values.begin()+i, position(), branch.values.begin()+i);
    if (m.ratio) {
        const auto rows = (position()+m.ratio-1)/m.ratio;
        std::copy_n(pools.begin(), rows*m.head, branch.pools.begin());
    }
    return branch;
}

void Session::record(std::string_view name, Input x) const {
    if (!std::ranges::all_of(x, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("nonfinite " + std::string(name));
    if (!trace) return;
    *trace << name;
    for (float v : x) *trace << ' ' << v;
    *trace << '\n';
}

void Session::mix(const Mixer &op, Input x, Vec z, Vec gain, Vec scratch) {
    auto normalized = take(scratch, m.wide);
    auto low = take(scratch, m.rank);
    auto gate = take(scratch, m.wide);
    grouped(x, normalized, m.d, *op.norm, m.epsilon);
    project(*op.down, normalized, low, quant);
    for (auto &v : low) v = silu(v / m.streams);
    project(*op.up, low, gate, quant);
    std::ranges::fill(z, 0);
    for (size_t i = 0; i < m.wide; ++i) z[i%m.d] += normalized[i] * sigmoid(gate[i]);
    for (float &v : z) v /= m.streams;
    if (op.inject) {
        project(*op.inject, normalized, gain, quant);
        for (float &v : gain) v = 2*sigmoid(v / m.streams);
    }
}

void Session::ple(int token, Vec x, Vec scratch) {
    auto emb = take(scratch, m.d), v = take(scratch, m.d);
    auto k = take(scratch, m.wide), q = take(scratch, m.wide);
    auto conv = take(scratch, m.wide), gates = take(scratch, m.streams);
    uint64_t hash = token*m.multipliers[0];
    bool cut = false;
    for (size_t n = 1, h = 0; n < m.ngram; ++n) {
        size_t prev = cut || n > position() ? m.eos : history[position()-n];
        cut = prev == m.eos;
        hash ^= prev*m.multipliers[n];
        for (size_t j = 0; j < m.per_gram; ++j, ++h)
            gather(*m.ple_table, m.offsets[h] + hash%m.sizes[h], emb.subspan(h*m.part, m.part));
    }
    project(*m.ple_key, emb, k, quant);
    project(*m.ple_value, emb, v, quant);
    grouped(k, k, m.d, *m.ple_norm_k, m.epsilon);
    grouped(x, q, m.d, *m.ple_norm_q, m.epsilon);
    for (size_t i = 0; i < m.streams; ++i) {
        auto row = q.subspan(i*m.d, m.d);
        float s = sum_products(row, k.subspan(i*m.d, m.d)) * (1.f/std::sqrt(float(m.d)));
        gates[i] = s == 0 ? 0.5f : sigmoid(std::copysign(std::sqrt(std::max(std::abs(s), 1e-6f)), s));
        for (size_t j = 0; j < m.d; ++j) row[j] = gates[i]*v[j];
    }
    record("ple_gate-0", gates);
    grouped(q, conv, m.d, *m.ple_norm_c, m.epsilon);
    convolve(conv, ple_history, *m.ple_conv, m.ngram);
    record("ple_conv_out-0", conv);
    for (size_t j = 0; j < m.wide; ++j) x[j] += q[j] + conv[j];
}

#ifdef ENGINE_QWEN_AVX2
ENGINE_QWEN_AVX2
static size_t correct_groups(Vec row, Input key, float correction) {
    const auto c = _mm256_set1_ps(correction);
    size_t i = 0;
    for (; i+8 <= row.size(); i += 8) {
        const auto k = _mm256_loadu_ps(key.data()+i);
        const auto state = _mm256_loadu_ps(row.data()+i);
        _mm256_storeu_ps(row.data()+i, _mm256_fmadd_ps(c, k, state));
    }
    return i;
}
#endif

static void correct_row(Vec row, Input key, float correction) {
    size_t i = 0;
#ifdef ENGINE_QWEN_AVX2
    if (has_avx2_fma()) i = correct_groups(row, key, correction);
#endif
    for (; i < row.size(); ++i) row[i] = std::fma(correction, key[i], row[i]);
}

void Session::recurrent(Input x, Vec out, Vec scratch) {
    auto qkv = take(scratch, 3*m.inner), gate = take(scratch, m.inner);
    auto y = take(scratch, m.inner);
    auto alpha = take(scratch, m.groups), beta = take(scratch, m.groups);
    project(*m.qkv, x, qkv, quant);
    project(*m.gate, x, gate, quant);
    project(*m.alpha, x, alpha, quant);
    project(*m.beta, x, beta, quant);
    convolve(qkv, conv_history, *m.filter, 1);
    auto s = m.state;
    const float scale = 1.f/std::sqrt(float(s));
    for (size_t g = 0; g < m.groups; ++g) {
        auto q = qkv.subspan(g*s, s), k = qkv.subspan(m.inner+g*s, s);
        auto v = qkv.subspan(2*m.inner+g*s, s);
        for (auto vec : {q, k}) {
            float norm = 1.f/std::sqrt(sum_products(vec, vec)/s + m.epsilon/s);
            for (float &a : vec) a = a * norm * scale;
        }
        float a = alpha[g] + m.dt->data()[g];
        float dt = a > 20.f ? a : std::log1p(std::exp(a));
        float decay = std::exp(dt*m.decay->data()[g]);
        float rate = sigmoid(beta[g]);
        auto head = y.subspan(g*s, s);
        for (size_t j = 0; j < s; ++j) {
            Vec row(delta.data() + (g*s+j)*s, s);
            for (float &entry : row) entry *= decay;
            float correction = rate * (v[j]-dot(row, k));
            correct_row(row, k, correction);
            head[j] = dot(row, q) * scale;
        }
        normalize(head, head, m.ssm_norm->values, m.epsilon);
    }
    for (size_t i = 0; i < m.inner; ++i) y[i] *= sigmoid(gate[i]);
    record("final_output-0", y);
    project(*m.ssm_out, y, out, quant);
}

void rotate(Vec row, const Tensor &norm, size_t pos, float eps, float base) {
    normalize(row, row, norm.values, eps);
    const auto half = row.size()/2;
    const float scale = std::pow(base, -1.f/half);
    float theta = pos;
    for (size_t j = 0; j < half; ++j) {
        float c = std::cos(theta), s = std::sin(theta), p = row[j], r = row[j+half];
        row[j] = p*c-r*s;
        row[j+half] = p*s+r*c;
        theta *= scale;
    }
}

static void score_pools(Input query, Input pools, Vec weights) {
    const auto width = query.size();
    const float divisor = std::sqrt(float(width));
    // Separate the dots from the clamp and division so the updates can vectorize.
    while (!weights.empty()) {
        float scores[32];
        const size_t n = std::min(std::size(scores), weights.size());
        dot_rows(query, pools.first(n*width), {scores, n});
        pools = pools.subspan(n*width);
        for (size_t i = 0; i < n; ++i) require(std::isfinite(scores[i]), "invalid index score");
        for (size_t i = 0; i < n; ++i) weights[i] += std::max(scores[i], 0.f)/divisor;
        weights = weights.subspan(n);
    }
}

size_t Session::select(Input x, Vec scratch) {
    const size_t n = position()+1, count = n/m.ratio, limit = m.index_top/m.ratio;
    const auto a = m.head;
    Vec row(pools.data()+position()/m.ratio*a, a);
    auto raw = scratch.first(a);
    project(*m.index_k, x, raw, quant);
    for (size_t i = 0; i < a; ++i) row[i] += raw[i];
    if (n % m.ratio == 0) {
        for (float &v : row) v *= 1.f/m.ratio;
        rotate(row, *m.index_k_norm, n-m.ratio, m.epsilon, m.base);
    }

    selected.clear();
    // Keep each score in its original FMA lane. One empty block per gap
    // preserves the effect of adding positive zero to a negative zero.
    auto append = [&](uint32_t p) {
        uint32_t block = 0;
        if (!selected.empty()) {
            auto prev = selected.back();
            block = prev.slot/32 + std::min(2u, p/32 - prev.cache/32);
        }
        selected.push_back({p, block*32 + p%32});
    };
    if (count > limit) {
        auto q = take(scratch, a*m.index_heads), weights = take(scratch, count);
        project(*m.index_q, x, q, quant);
        std::ranges::fill(weights, 0);
        for (size_t h = 0; h < m.index_heads; ++h) {
            auto query = q.subspan(h*a, a);
            rotate(query, *m.index_q_norm, position(), m.epsilon, m.base);
            score_pools(query, pools, weights);
        }
        auto first = pool_order.begin();
        std::iota(first, first+count, 0);
        std::partial_sort(first, first+limit, first+count,
                          [&](auto i, auto j) { return weights[i] > weights[j]; });
        std::sort(first, first+limit);
        for (size_t i = 0; i < limit; ++i)
            for (size_t j = 0; j < m.ratio; ++j) append(pool_order[i]*m.ratio+j);
    }
    for (size_t p = count > limit ? count*m.ratio : 0; p < n; ++p) append(p);
    if (trace) {
        *trace << "selected-1";
        for (auto p : selected) *trace << ' ' << p.cache;
        *trace << '\n';
    }
    auto last = selected.back();
    return (last.slot/32 + 1 + (last.cache/32 < position()/32))*32;
}

void Session::attention(Input x, Vec out, Vec scratch) {
    const size_t n = position()+1;
    const size_t width = m.ratio ? select(x, scratch) : (n+31)/32*32;
    const auto a = m.head, stride = a*m.kv;
    auto q = take(scratch, 2*m.heads*a), y = take(scratch, m.heads*a);
    auto probs = take(scratch, width);
    // Masked positions and a final partial cache block need explicit zero padding.
    auto column = m.ratio || width > m.context ? take(scratch, width) : Vec{};
    std::ranges::fill(column, 0);
    Vec k(keys.data()+position()*stride, stride);
    auto v = y.first(stride);
    project(*m.query, x, q, quant);
    project(*m.key, x, k, quant);
    project(*m.value, x, v, quant);
    for (size_t i = 0; i < stride; ++i) values[i*m.context+position()] = v[i];
    for (size_t g = 0; g < m.kv; ++g) rotate(k.subspan(g*a, a), *m.k_norm, position(), m.epsilon, m.base);
    for (size_t h = 0; h < m.heads; ++h) {
        auto query = q.subspan(2*h*a, a), gate = q.subspan((2*h+1)*a, a);
        rotate(query, *m.q_norm, position(), m.epsilon, m.base);
        auto offset = h/(m.heads/m.kv)*a;
        const float scale = 1.f/std::sqrt(float(a));
        const auto *key = keys.data()+offset;
        auto score = [&](size_t p) { return dot(query, {key+p*stride, a})*scale; };
        if (m.ratio) {
            std::ranges::fill(probs, -INFINITY);
            for (auto [p, slot] : selected) probs[slot] = score(p);
        } else {
            for (size_t p = 0; p < n; ++p) probs[p] = score(p);
            std::ranges::fill(probs.subspan(n), -INFINITY);
        }
        softmax(probs);
        for (size_t i = 0; i < a; ++i) {
            Input channel(values.data()+(offset+i)*m.context, m.context);
            if (!column.empty()) {
                if (m.ratio) {
                    for (auto [p, slot] : selected) column[slot] = channel[p];
                } else {
                    std::copy_n(channel.begin(), n, column.begin());
                }
                channel = column;
            }
            y[h*a+i] = dot(probs, channel.first(width))*sigmoid(gate[i]);
        }
    }
    project(*m.attn_out, y, out, quant);
    record("attn_output-1", out);
}

void Session::experts(size_t i, Input x, Vec out, Vec scratch) {
    const auto &layer = m.layers[i];
    auto probs = take(scratch, m.experts), down = take(scratch, m.d);
    project(*layer.router, x, probs, quant);
    require(std::ranges::all_of(probs, [](float v) { return std::isfinite(v); }), "invalid routes");
    softmax(probs);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin()+m.top, order.end(), [&](auto a, auto b) {
        return probs[a] == probs[b] ? a < b : probs[a] > probs[b];
    });
    if (trace) {
        *trace << "ffn_moe_topk-" << i;
        for (size_t j = 0; j < m.top; ++j) *trace << ' ' << order[j];
        *trace << '\n';
    }
    auto selected = scratch.first(m.top);
    for (size_t j = 0; j < m.top; ++j) selected[j] = probs[order[j]];
    probs = probs.first(m.top);
    const float total = std::accumulate(selected.begin(), selected.end(), 0.0);
    for (size_t j = 0; j < m.top; ++j) probs[j] = selected[j] / total;
    std::ranges::fill(out, 0);
    auto add = [&](size_t expert, size_t width, const Tensor &weights, float scale) {
        auto gate = scratch.first(width), up = scratch.subspan(width, width);
        for (size_t j = 0; j < width; ++j) gate[j] = silu(gate[j])*up[j];
        project(weights, gate, down, quant, expert);
        for (size_t j = 0; j < m.d; ++j) out[j] += scale*down[j];
    };
    for (size_t j = 0; j < m.top; ++j) {
        project(*layer.gate_up, x, scratch.first(2*m.ff), quant, order[j]);
        add(order[j], m.ff, *layer.down, probs[j]);
    }
    project(*layer.shared_gate, x, scratch.first(m.shared), quant);
    project(*layer.shared_up, x, scratch.subspan(m.shared, m.shared), quant);
    add(0, m.shared, *layer.shared_down, sigmoid(dot(layer.shared_router->values, x)));
    record(i ? "ffn_out-1" : "ffn_out-0", out);
}

void Session::step(int token) {
    Vec scratch(storage.get(), m.workspace);
    auto x = take(scratch, m.wide), z = take(scratch, m.d);
    auto out = take(scratch, m.d), gain = take(scratch, m.streams);
    gather(*m.embedding, token, z);
    for (size_t j = 0; j < m.streams; ++j) std::ranges::copy(z, x.begin()+j*m.d);
    ple(token, x, scratch);
    auto combine = [&] {
        for (size_t j = 0; j < m.wide; ++j) x[j] += gain[j/m.d]*out[j%m.d];
    };
    for (size_t i = 0; i < 2; ++i) {
        mix(m.layers[i].attention, x, z, gain, scratch);
        if (draft) std::ranges::copy(z, features.begin() + (2*position()+i)*m.d);
        if (i == 0) recurrent(z, out, scratch);
        else attention(z, out, scratch);
        combine();
        mix(m.layers[i].ffn, x, z, gain, scratch);
        experts(i, z, out, scratch);
        combine();
    }
    if (draft) record("draft.features", Input(features).subspan(2*position()*m.d, 2*m.d));
    mix(m.final, x, z, gain, scratch);
    project(*m.output, z, scores, quant);
    record("logits", scores);
    history.push_back(token);
}

void Session::prefill(std::span<const int> ids) {
    require(valid, "discard session after failed evaluation");
    require(!ids.empty() && ids.size() <= m.context - position(), "invalid context length");
    for (int id : ids) require(id >= 0 && size_t(id) < m.vocab, "invalid token ID");
    // Once history buffers start changing, an interrupted evaluation cannot be retried.
    valid = false;
    for (int id : ids) step(id);
    valid = true;
}

} // namespace engine::qwen4
