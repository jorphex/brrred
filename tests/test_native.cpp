#include "core/cpu.hpp"
#include "models/deepseek/cpu.hpp"

#include <cstring>
#include "models/qwen4/dflash.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <limits>
#include <sstream>
#include <type_traits>

using namespace engine;

static_assert(!std::is_constructible_v<qwen4::Session, qwen4::Model &&>);

static_assert(!std::is_constructible_v<qwen4::Session, qwen4::Draft &&>);
static_assert(!std::is_constructible_v<qwen4::Draft, qwen4::Model &&, const char *>);

static_assert(!std::is_constructible_v<deepseek::Session, deepseek::Model &&>);

static void check_quantize() {
    float row[32]{};
    Q8Block block[1];
    auto reject = [&](Input x) {
        try { quantize(x, block); } catch (const std::invalid_argument &) { return; }
        throw std::runtime_error("accepted invalid Q8_0 activation");
    };
    reject(Input(row, 31));
    for (unsigned i = 0; i < 32; ++i) {
        row[i] = std::numeric_limits<float>::quiet_NaN();
        reject(row);
        row[i] = -std::numeric_limits<float>::infinity();
        reject(row);
        row[i] = 0;
    }
    row[0] = std::numeric_limits<float>::max();
    reject(row);
    row[0] = std::numeric_limits<float>::denorm_min();
    reject(row);
}

static void check_dots() {
    float a[64]{}, b[64]{};
    a[0] = -1;
    b[0] = 1;
    a[32] = 1+0x1p-23f;
    b[32] = 1-0x1p-23f;
    // The same product rounds before addition in the tail but fuses in a full group.
    require(dot(Input(a, 33), Input(b, 33)) == 0, "fused F32 tail");
    require(dot(a, b) == -0x1p-46f, "unfused F32 group");

    // Include an unaligned start, a partial batch and a separately rounded tail.
    float rows[1+7*64]{}, result[7];
    for (size_t width : {32, 33, 64}) {
        for (size_t i = 0; i < 7; ++i) {
            auto row = rows+1+i*width;
            std::fill_n(row, width, 0.f);
            row[0] = float(i+1);
            if (width > 32) row[32] = b[32];
        }
        dot_rows({a, width}, {rows+1, 7*width}, result);
        for (size_t i = 0; i < 7; ++i)
            require(result[i] == dot({a, width}, {rows+1+i*width, width}), "batched F32 dot differs");
    }

    Q8Block w{}, x{};
    w.scale = x.scale = 1;
    for (auto &v : w.values) v = -128;
    for (auto &v : x.values) v = -128;
    require(dot({&w, 1}, {&x, 1}) == 32*128*128, "Q8_0 signed product overflow");

    // Two token pairs and two four-row tiles, with a tail on both axes.
    Tensor t;
    t.kind = 8;
    t.dims = {64, 9};
    t.blocks.resize(18, w);
    for (size_t i = 0; i < t.blocks.size(); ++i) t.blocks[i].scale = static_cast<_Float16>(i+1);
    Q8Block packed[10] = {x, {}, {}, x, x, x, x, x, x, x};
    packed[6].scale = static_cast<_Float16>(-0.25f);
    packed[9].values[31] = 127;
    float batch[45];
    project_batch(t, packed, batch);
    for (size_t i = 0; i < std::size(batch); ++i)
        require(batch[i] == dot({t.blocks.data()+2*(i%9), 2}, {packed+2*(i/9), 2}),
                "batched Q8_0 dot differs");
    try {
        project_batch(t, std::span(packed).first(5), batch);
        throw std::runtime_error("accepted partial Q8_0 input");
    } catch (const std::invalid_argument &) {}
}

static void check_deepseek(const char *path) {
    const deepseek::Model model{File(path)};
    deepseek::Session full(model), split(model);
    const int prompt[] = {261, 259, 220, 64, 65, 66, 172, 253, 236, 117, 262, 4, 5, 6};
    full.prefill(prompt);
    split.prefill(std::span(prompt).first(9));
    auto retry = split.snapshot();
    auto branch = split.snapshot();
    branch.prefill(std::span(prompt).first(3));
    split.prefill(std::span(prompt).subspan(9));
    const int invalid[] = {7, -1};
    try {
        retry.prefill(invalid);
        throw std::runtime_error("invalid DeepSeek input accepted");
    } catch (const std::invalid_argument &) {}
    require(retry.position() == 9, "invalid prefill advanced DeepSeek");
    retry.prefill(std::span(prompt).subspan(9));
    for (const auto *session : {&split, &retry})
        require(!std::memcmp(full.logits().data(), session->logits().data(), full.logits().size_bytes()),
                "DeepSeek replay differs");
    branch.prefill(std::vector<int>(model.context-branch.position(), 1));
    try {
        branch.prefill(std::span(prompt).first(1));
        throw std::runtime_error("DeepSeek overflow accepted");
    } catch (const std::invalid_argument &) {}
    require(branch.position() == model.context && split.position() == std::size(prompt),
            "wrong DeepSeek history");
}

static void check_draft(const char *target, const char *path) {
    const qwen4::Model model(target);
    const qwen4::Draft draft(model, path);
    qwen4::Session session(draft);
    int prompt[] = {38};
    session.prefill(prompt);
    auto proposals = session.propose(213, 7);
    require(proposals == std::vector<int>{35, 161, 118, 161, 185, 161, 161}, "wrong draft tokens");
    auto branch = session.snapshot();
    branch.prefill(proposals);
    require(session.position() == 1 && session.propose(213, 7) == proposals, "draft advanced target");
    auto retry = session.snapshot();
    retry.prefill(proposals);
    require(std::ranges::equal(branch.logits(), retry.logits()) &&
            branch.propose(42, 6) == retry.propose(42, 6), "draft replay differs");
    branch.prefill(std::vector<int>(model.context-branch.position()-2, 1));
    for (size_t depth : {0, 2, 8}) {
        try {
            branch.propose(42, depth);
            throw std::runtime_error("invalid draft depth accepted");
        } catch (const std::invalid_argument &) {}
    }
    require(branch.propose(42, 1).size() == 1, "last draft position lost");

    // A cold replay must reproduce every draft stage after window shifts and skipped proposals.
    struct DraftTrace : std::stringbuf {
        bool interrupt = false;
        std::streamsize xsputn(const char *s, std::streamsize n) override {
            if (interrupt && std::string_view(s, n) == "draft.attn_conv_in-2") return 0;
            return std::stringbuf::xsputn(s, n);
        }
    } buffer;
    std::ostream trace(&buffer);
    trace.exceptions(std::ios::badbit);
    trace.precision(9);
    qwen4::Session warm(draft, &trace);
    std::vector<int> history;
    for (size_t count : {1, 1, 1, 4, 1, 1, 2, 5, 6, 7, 11}) {
        if (history.size() == 2) {
            auto sibling = warm.snapshot();
            int other[] = {99};
            sibling.prefill(other);
            sibling.propose(42, 6); // Same next position, different committed features.
        }
        history.insert(history.end(), count, int(history.size()+3));
        warm.prefill(std::span(history).last(count));
        if (history.size() == 9) {
            // The next proposal needs two fresh rows in layers 0–1 and three in layers 2–4.
            buffer.interrupt = true;
            try {
                warm.propose(42, 6);
                throw std::runtime_error("draft trace failure ignored");
            } catch (const std::ios_base::failure &) {}
            buffer.interrupt = false;
            trace.clear();
            continue;
        }
        std::ostringstream reference;
        reference.precision(9);
        qwen4::Session cold(draft, &reference);
        cold.prefill(history);
        for (int anchor : {42, 213}) {
            buffer.str("");
            reference.str("");
            require(warm.propose(anchor, 6) == cold.propose(anchor, 6) &&
                    buffer.view() == reference.view(), "draft prefix replay differs");
        }
    }
}

static void check_model(const char *path) {
    const qwen4::Model model(path);
    qwen4::Session full(model), split(model);
    const int prompt[] = {261, 259, 260, 0, 172, 253, 236, 117};
    std::ostringstream trace;
    trace.exceptions(std::ios::badbit);
    qwen4::Session interrupted(model, &trace);
    try {
        trace.setstate(std::ios::badbit);
    } catch (const std::ios_base::failure &) {}
    try {
        interrupted.prefill(prompt);
        throw std::runtime_error("trace failure ignored");
    } catch (const std::ios_base::failure &) {}
    trace.clear();
    try {
        interrupted.snapshot();
        throw std::runtime_error("snapshot of interrupted evaluation");
    } catch (const std::invalid_argument &) {}
    try {
        interrupted.prefill(prompt);
        throw std::runtime_error("partially advanced session reused");
    } catch (const std::invalid_argument &) {}
    full.prefill(prompt);
    split.prefill({prompt, 3});
    split.prefill({prompt+3, 5});
    require(full.position() == 8 && std::ranges::equal(full.logits(), split.logits()),
            "chunked prefill mismatch");
    require(std::ranges::max_element(full.logits()) - full.logits().begin() == 22,
            "first greedy ID differs");
    int invalid[] = {0, -1};
    try {
        split.prefill(invalid);
        throw std::runtime_error("bad token accepted");
    } catch (const std::invalid_argument &) {
        require(split.position() == 8, "invalid prefill changed state");
    }
    std::vector<int> tail(model.context - 8);
    for (size_t i = 0; i < tail.size(); ++i) tail[i] = int((i*17+5)%256);
    full.prefill(tail);
    const size_t cut = tail.size()/2+1;
    std::span<const int> ids(tail);
    split.prefill(ids.first(cut));
    auto checkpoint = split.snapshot();
    split.prefill(ids.subspan(cut));
    auto retry = checkpoint.snapshot();
    checkpoint.prefill(prompt);
    for (size_t i = cut; i < ids.size(); i += 17)
        retry.prefill(ids.subspan(i, std::min<size_t>(17, ids.size()-i)));
    require(std::ranges::equal(full.logits(), retry.logits()), "snapshot replay differs");
    require(std::ranges::equal(full.logits(), split.logits()), "continuation differs");
    try {
        split.prefill(prompt);
        throw std::runtime_error("past context accepted");
    } catch (const std::invalid_argument &) {
        require(split.position() == model.context, "context length changed");
    }
}

int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string_view(argv[2]) == "draft") {
            check_draft(argv[1], argv[3]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "deepseek") {
            check_deepseek(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "model") {
            check_model(argv[1]);
            return 0;
        }
        if (argc != 2) return 2;
        check_quantize();
        check_dots();
        const File file(argv[1]);
        const Tensor &w = file.weight("table", {64, 2}, true);
        float x[64] = {}, out[2];
        Q8Block tmp[2];
        x[0] = 127;
        x[1] = -2.5f;
        x[32] = -63.5f;
        project(w, x, out, tmp);
        require(out[0] == 125 && out[1] == 63.5f, "unexpected projection");
        gather(w, 1, x);
        require(x[0] == 0 && x[32] == -1, "wrong row");
        require(file.weight("half", {2}).values == std::vector<float>{2, -3}, "wrong half");
        require(file.weight("float", {1}).values[0] == -4, "wrong float");
        float a[96] = {}, b[96] = {};
        a[0] = b[0] = 0x1p-24f;
        a[1] = b[2] = 127*0x1p-24f;
        a[32] = 127*(1025.f/1024);
        a[33] = 4*(1025.f/1024);
        b[32] = 127;
        b[33] = 65;
        Q8Block u[3], v[3];
        quantize(a, u);
        quantize(b, v);
        require(dot(u, v) == 16405.005859375f, "wrong FMA rounding");
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
