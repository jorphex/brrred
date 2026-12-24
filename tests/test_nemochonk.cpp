#include "models/nemochonk/layers.hpp"

#include <cmath>
#include <initializer_list>

static void routing() {
    using namespace engine::nemochonk;
    static float gate[experts * embedding]{};
    float x[embedding] = {1, 1, 1};
    gate[0] = 0x1p25f;
    gate[1] = 1;
    gate[2] = -0x1p25f;
    gate[embedding] = 100;
    auto logits = router_logits(gate, x);
    if (logits[0] != 1 || logits[1] != 100) throw std::runtime_error("router projection");

    // Bias moves nine neutral experts ahead of the saturated one, excluding ID 0.
    float bias[experts]{};
    for (int i = 0; i < active - 1; ++i) bias[511 - i] = 10.f - i;
    auto selected = route(logits, bias);
    for (int i = 0; i < active; ++i) {
        bool last = i == active - 1;
        if (selected[i].id != (last ? 1 : 511 - i) ||
            selected[i].weight != ((last ? 1.f : .5f) / 5.5f) * 3.16f)
            throw std::runtime_error("biased selection or unbiased weighting");
    }
    std::array<std::array<float, latent>, active> outputs{};
    outputs[0][0] = 0x1p27f;
    outputs[1][0] = 1;
    outputs[2][0] = -0x1p27f;
    outputs.back().back() = 2;
    auto reduced = combine(selected, outputs);
    if (reduced[0] != 0 || reduced.back() != 2 * selected.back().weight)
        throw std::runtime_error("weighted reduction order");

    logits.fill(-16.f);
    float small = 1.f / (1.f + std::exp(16.f));
    for (auto choice : route(logits, bias))
        if (choice.weight != (small / 0x1p-14f) * 3.16f)
            throw std::runtime_error("positive weight below denominator clamp");
    logits.fill(-100.f);
    for (auto choice : route(logits, bias))
        if (choice.weight != 0) throw std::runtime_error("router denominator clamp");
    for (auto value : {&logits[0], &bias[0]}) {
        *value = NAN;
        try { route(logits, bias); throw std::runtime_error("accepted NaN"); }
        catch (const std::domain_error &) {}
        *value = 0;
    }
}

static void latent_path() {
    using namespace engine::nemochonk;
    // Scaling the two four-element lanes separately would give 33,018,112.
    float rounding[32] = {127, 0, 0, 0, 1};
    engine::Q8Block row[] = {{2047, {127, 0, 0, 0, 1}}};
    if (project_latent<32, 1>(row, rounding)[0] != 33018110.f)
        throw std::runtime_error("latent Q8 block rounding");

    static engine::Q8Block weights[embedding * latent / 32]{};
    float x[embedding] = {127, .5f};
    x[embedding - 1] = -254;
    weights[0].scale = _Float16(.25f);
    weights[0].values[1] = 4;
    weights[embedding / 32 - 1].scale = _Float16(.5f);
    weights[embedding / 32 - 1].values[31] = -1;
    weights[embedding / 32].scale = 1;
    weights[embedding / 32].values[0] = -1;
    auto down = project_latent<embedding, latent>(weights, x);
    if (down[0] != 128 || down[1] != -127 || down.back() != 0)
        throw std::runtime_error("latent down projection");

    float norm[latent] = {2, -3};
    auto y = routed_norm(down, norm);
    float scale = 1.f / std::sqrt((128.f * 128 + 127.f * 127) / latent + 1e-5f);
    if (y[0] != 128 * scale * 2 || y[1] != -127 * scale * -3 || y.back() != 0)
        throw std::runtime_error("routed RMS normalization");
    auto up = project_latent<latent, embedding>(weights, down);
    auto block = pack(std::span(down).first<32>());
    if (up[0] != block.values[1] * float(block.scale) || up[4] != -127 * float(block.scale))
        throw std::runtime_error("latent up projection");
}

static void shared_path() {
    using namespace engine::nemochonk;
    static engine::Q8Block up[inner * embedding / 32]{}, down[embedding * inner / 32]{};
    float x[embedding] = {127, 8}, routed[embedding] = {3, -5};
    routed[embedding - 1] = 1;
    up[0] = {1, {-16}};
    up[32 * (embedding / 32)] = {1, {0, 1}};
    up[(inner - 1) * (embedding / 32)] = {1, {16}};
    down[0] = {1, {1}};
    down[2 * (inner / 32) + 1] = {1, {1}};
    down[embedding * inner / 32 - 1].scale = 1;
    down[embedding * inner / 32 - 1].values[31] = -1;
    auto sum = finish_moe(up, down, x, routed);
    // Input 8 gives (16*tanh(0.5))^2 repacked at half scale. The last row saturates.
    if (sum[0] != 3 || sum[1] != -5 || sum[2] != 54.663330078125f ||
        sum.back() != 1 - 127 * float(_Float16(256.f / 127)))
        throw std::runtime_error("shared FFN and routed sum");
}

static void layer_ops() {
    using namespace engine::nemochonk;
    int attn = 0, moe = 0, dense = 0, no_ffn = 0;
    for (int i = 0; i < layers_count; ++i) {
        attn += is_attention_layer(i);
        moe += is_moe_layer(i);
        dense += is_dense_ffn_layer(i);
        no_ffn += is_no_ffn_layer(i);
    }
    if (attn != 8 || moe != 28 || dense != 4 || no_ffn != 8)
        throw std::runtime_error("NemoChonk layer partition counts");

    // 3-stream hyper-connection read/write.
    Streams streams{};
    for (int d = 0; d < embedding; ++d) {
        streams[d * 3 + 0] = 1.f;
        streams[d * 3 + 1] = 2.f;
        streams[d * 3 + 2] = 4.f;
    }
    float rw[3] = {1.f, 0.5f, 0.25f};
    std::array<float, embedding> ones;
    ones.fill(1.f);
    auto r = hc_read(streams, rw, ones);
    // sum = 1 + 1 + 1 = 3 everywhere, rms = sqrt(9 + 1e-5) -> ~1.0
    if (std::fabs(r[0] - 3.f / std::sqrt(9.f + rms_eps)) > 1e-6f)
        throw std::runtime_error("NemoChonk hc_read");

    // BF16 identity mix + write weights [0.5, 0, -1]
    auto f32_to_bf16 = [](float v) { return std::uint16_t(std::bit_cast<std::uint32_t>(v) >> 16); };
    std::uint16_t mix[9] = {
        f32_to_bf16(1.f), 0, 0,
        0, f32_to_bf16(1.f), 0,
        0, 0, f32_to_bf16(1.f),
    };
    float ww[3] = {0.5f, 0.f, -1.f};
    std::array<float, embedding> upd{};
    upd[0] = 2.f;
    hc_write(streams, mix, ww, upd);
    if (streams[0] != 2.f || streams[1] != 2.f || streams[2] != 2.f || streams[3] != 1.f)
        throw std::runtime_error("NemoChonk hc_write");

    // 3-Householder Gated DeltaNet core sanity check.
    SsmState st;
    std::vector<float> qkv(ssm_channels, 0.f), conv_w(ssm_conv * ssm_channels, 0.f);
    for (int c = 0; c < ssm_channels; ++c) conv_w[c * ssm_conv + 3] = 1.f;
    qkv[0] = 2.f; // head 0 q[0]
    qkv[ssm_heads * ssm_state + 0] = 2.f; // step 0 head 0 k[0]
    qkv[ssm_heads * ssm_state * (1 + ssm_householder) + 0] = 3.f; // step 0 head 0 v[0]
    std::array<float, ssm_heads> alpha{}, dt{}, a{};
    a.fill(-1.f);
    std::array<float, ssm_heads * ssm_householder> beta{};
    std::array<float, ssm_inner> gate{}, snorm{};
    gate.fill(1.f);
    snorm.fill(1.f);
    auto ssm_out = gdp_core(st, std::span<const float, ssm_channels>(qkv.data(), ssm_channels),
                            std::span<const float, ssm_conv * ssm_channels>(conv_w.data(), ssm_conv * ssm_channels),
                            alpha, dt, a, beta, gate, snorm);
    if (!(ssm_out[0] > 0.f) || ssm_out[1] != 0.f)
        throw std::runtime_error("NemoChonk gdp_core");

    // Lightning indexer top-k + MQA attention.
    std::vector<std::array<float, idx_dim>> idx_k(6);
    for (int i = 0; i < 6; ++i) {
        idx_k[i].fill(0.f);
        idx_k[i][0] = float(i + 1);
    }
    std::array<float, idx_heads * idx_dim> idx_q{};
    idx_q[0] = 1.f;
    std::array<float, idx_heads> idx_w{1.f, 0.f, 0.f, 0.f};
    auto top = lightning_top_k(idx_q, idx_w, idx_k, 5, 2);
    if (top.size() != 2 || top[0] != 5 || top[1] != 4)
        throw std::runtime_error("NemoChonk lightning_top_k");

    std::vector<std::array<float, attn_head_dim>> kc(6), vc(6);
    for (int i = 0; i < 6; ++i) {
        kc[i].fill(0.f);
        vc[i].fill(float(i));
    }
    kc[5][0] = 100.f;
    std::array<float, attn_heads * attn_head_dim> mq{};
    mq[0] = 16.f;
    auto aout = mqa_attend(mq, kc, vc, top);
    if (std::fabs(aout[0] - 5.f) > 1e-4f || std::fabs(aout[attn_head_dim] - 4.5f) > 1e-4f)
        throw std::runtime_error("NemoChonk mqa_attend");
}

int main() {
    layer_ops();
    shared_path();
    latent_path();
    routing();
    using namespace engine::nemochonk;
    float values[32] = {127, .5f, -.5f, 1.5f, -1.5f};
    auto block = pack(values);
    if (block.scale != 1 || block.values[1] != 1 || block.values[2] != -1 ||
        block.values[3] != 2 || block.values[4] != -2) return 1;
    if (activate(-1) != 0 || activate(0) != 0 || activate(1000) != 256) return 1;
    for (float bad : {INFINITY, NAN, 1e10f}) {
        values[0] = bad;
        try { pack(values); return 1; } catch (const std::domain_error &) {}
    }
    constexpr float magnitude[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    MXFP4 w[2]{};
    engine::Q8Block y[2]{};
    for (int i = 0; i < 32; ++i) {
        const int code = i < 16 ? i : 31 - i;
        w[0].pairs[i % 16] |= code << (4 * (i / 16));
    }
    for (int e : {0, 1, 2, 126, 127, 128, 250}) {
        w[0].exponent = e;
        for (int i = 0; i < 32; ++i) {
            const int code = i < 16 ? i : 31 - i;
            y[0] = {};
            y[0].scale = 1;
            y[0].values[i] = -1;
            const float value = std::ldexp(magnitude[code & 7], e - 127);
            if (dot(w, y, 1) != (code < 8 ? -value : value)) return 1;
        }
    }
    w[0].exponent = 127;
    w[1].exponent = 128;
    w[1].pairs[0] = 0x7f;
    y[1].scale = _Float16(.25f);
    y[1].values[0] = -128;
    y[1].values[16] = 127;
    y[0].values[1] = 2;
    return dot(w, y, 2) != 766;
}
