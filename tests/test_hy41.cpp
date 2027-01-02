#include "models/hy41/safetensors.hpp"
#include "models/hy41/prefix_cache.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() / ("test_hy41_" + std::to_string(::getpid()));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_shard(const fs::path &p, const std::string &header_json, const std::vector<uint8_t> &payload) {
    std::ofstream out(p, std::ios::binary);
    if (!out) throw std::runtime_error("failed to create shard");
    uint64_t hlen = header_json.size();
    out.write(reinterpret_cast<const char *>(&hlen), 8);
    out.write(header_json.data(), std::streamsize(header_json.size()));
    if (!payload.empty()) out.write(reinterpret_cast<const char *>(payload.data()), std::streamsize(payload.size()));
    out.close();
}

void write_text(const fs::path &p, const std::string &s) {
    std::ofstream out(p, std::ios::binary);
    if (!out) throw std::runtime_error("failed to write text");
    out.write(s.data(), std::streamsize(s.size()));
}

template <typename Fn>
void expect_throws(const char *label, Fn &&fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error(std::string("expected exception for: ") + label);
}

void test_safetensors_bounds_and_parser() {
    using namespace engine::hy41;
    TempDir td;

    // 1. Valid multi-shard load + read_all / read_slice + OOB slice guard.
    {
        fs::path d = td.path / "ok";
        fs::create_directories(d);
        std::vector<uint8_t> data(16);
        for (size_t i = 0; i < 16; ++i) data[i] = uint8_t(0xA0 + i);
        write_shard(d / "s1.safetensors", R"({"w":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}})", data);
        write_text(d / "model.safetensors.index.json", R"({"weight_map":{"w":"s1.safetensors"}})");

        SafetensorsModel sf(d.string());
        if (!sf.has("w") || sf.has("missing")) throw std::runtime_error("has() mismatch");
        std::vector<uint8_t> got(16);
        sf.read_all("w", got.data(), 16, false);
        if (got != data) throw std::runtime_error("read_all data mismatch");
        uint8_t sub[4] = {};
        sf.read_slice("w", 4, 4, sub, false);
        if (sub[0] != 0xA4 || sub[3] != 0xA7) throw std::runtime_error("read_slice data mismatch");
        expect_throws("read_slice OOB", [&]() { sf.read_slice("w", 14, 4, sub, false); });
        expect_throws("read_all size mismatch", [&]() { sf.read_all("w", sub, 4, false); });
    }

    // 2. Truncated shard (data_offsets[1] past EOF).
    {
        fs::path d = td.path / "trunc";
        fs::create_directories(d);
        write_shard(d / "model.safetensors", R"({"w":{"dtype":"U8","shape":[32],"data_offsets":[0,32]}})", std::vector<uint8_t>(8, 1));
        expect_throws("truncated shard", [&]() { SafetensorsModel sf(d.string()); });
    }

    // 3. Inverted data_offsets (end < begin).
    {
        fs::path d = td.path / "inv";
        fs::create_directories(d);
        write_shard(d / "model.safetensors", R"({"w":{"dtype":"U8","shape":[4],"data_offsets":[8,4]}})", std::vector<uint8_t>(16, 0));
        expect_throws("inverted data_offsets", [&]() { SafetensorsModel sf(d.string()); });
    }

    // 4. parse_int uint64 overflow.
    {
        fs::path d = td.path / "ovf";
        fs::create_directories(d);
        write_shard(d / "model.safetensors",
                    R"({"w":{"dtype":"U8","shape":[1],"data_offsets":[0,99999999999999999999999999]}})",
                    std::vector<uint8_t>(16, 0));
        expect_throws("parse_int overflow", [&]() { SafetensorsModel sf(d.string()); });
    }

    // 5. skip_value excessive JSON nesting depth (>= 64).
    {
        fs::path d = td.path / "deep";
        fs::create_directories(d);
        std::string deep = R"({"__metadata__":)";
        for (int i = 0; i < 80; ++i) deep += '[';
        for (int i = 0; i < 80; ++i) deep += ']';
        deep += R"(,"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})";
        write_shard(d / "model.safetensors", deep, std::vector<uint8_t>(4, 0));
        expect_throws("excessive JSON nesting", [&]() { SafetensorsModel sf(d.string()); });
    }

    // 6. Shard path traversal in index.json.
    {
        fs::path d = td.path / "trav";
        fs::create_directories(d);
        write_text(d / "model.safetensors.index.json", R"({"weight_map":{"w":"../evil.safetensors"}})");
        expect_throws("shard path traversal", [&]() { SafetensorsModel sf(d.string()); });
    }
}

void test_engram_coalesced_parity() {
    using namespace engine::hy41;
    TempDir td;

    // Build a tiny 4-module synthetic EngramHost with small primes (3..19) so file is < 64 KiB.
    EngramHost eh;
    eh.token_map.resize(EngramHost::kVocab);
    for (int i = 0; i < EngramHost::kVocab; ++i) eh.token_map[i] = (i * 7 + 3) % 500;
    eh.pad_cid = eh.token_map[EngramHost::kPadId];
    eh.mults = {{
        {81853575799317ULL, 39690085502883ULL, 24229915018165ULL},
        {19457948045719ULL, 44729556510419ULL, 84779352922315ULL},
        {72974230057307ULL, 21530602121221ULL, 55998057243097ULL},
        {29128509562787ULL, 16745155128523ULL, 22474588302733ULL},
    }};
    for (int m = 0; m < 4; ++m) {
        uint64_t acc = 0;
        for (int c = 0; c < 16; ++c) {
            eh.primes[m][c] = uint64_t(11 + m * 2 + (c % 5));
            eh.offsets[m][c] = acc;
            acc += eh.primes[m][c];
        }
        std::vector<uint16_t> tbl(acc * EngramHost::kRowDim);
        for (size_t i = 0; i < tbl.size(); ++i) tbl[i] = uint16_t((m * 4096 + i * 131 + 17) & 0xFFFFu);
        fs::path f = td.path / ("eng_" + std::to_string(m) + ".bin");
        std::ofstream out(f, std::ios::binary);
        out.write(reinterpret_cast<const char *>(tbl.data()), std::streamsize(tbl.size() * 2));
        out.close();
        eh.fds[m] = ::open(f.c_str(), O_RDONLY);
        if (eh.fds[m] < 0) throw std::runtime_error("open synthetic engram failed");
        eh.base_offs[m] = 0;
    }
    eh.pool_ = std::make_unique<EngramHost::Pool>();

    std::vector<int32_t> h0 = {10, 20, 30, 40, 50, 60, 70};
    std::vector<int32_t> h1 = {5, 15, 25, 35, 45};
    std::vector<int32_t> h2 = {100, 200, 300, 400, 500, 600};
    std::vector<int32_t> h3 = {1, 2, 3};
    const int32_t *hptrs[4] = {h0.data(), h1.data(), h2.data(), h3.data()};
    const int pos_a[4] = {2, 1, 2, 0};

    // 1. fetch_all4_decode_multi == 4 x fetch_all4_decode
    uint16_t ref_anc[4][4 * 16 * 96] = {};
    uint8_t ref_anc_v[4][4] = {};
    uint16_t got_anc[4][4 * 16 * 96] = {};
    uint8_t got_anc_v[4][4] = {};
    for (int si = 0; si < 4; ++si) eh.fetch_all4_decode(hptrs[si], pos_a[si], ref_anc[si], ref_anc_v[si]);
    eh.fetch_all4_decode_multi(4, hptrs, pos_a, got_anc, got_anc_v);
    if (std::memcmp(ref_anc, got_anc, sizeof(ref_anc)) != 0 || std::memcmp(ref_anc_v, got_anc_v, sizeof(ref_anc_v)) != 0)
        throw std::runtime_error("fetch_all4_decode_multi mismatch");

    // 2. fetch_mod_batch_multi == per-slot fetch_mod_batch_range (heterogeneous B_ver = [3, 2, 2, 1], T_tot = 8)
    const int B_ver[4] = {3, 2, 2, 1};
    const int slot_off[4] = {0, 3, 5, 7};
    const int T_tot = 8;
    std::vector<uint16_t> ref_b(4 * T_tot * 16 * 96, 0), got_b(4 * T_tot * 16 * 96, 0);
    std::vector<uint8_t> ref_v(4 * T_tot, 0), got_v(4 * T_tot, 0);
    for (int mod = 0; mod < 4; ++mod) {
        for (int si = 0; si < 4; ++si) {
            if (B_ver[si] > 1) {
                eh.fetch_mod_batch_range(mod, hptrs[si], pos_a[si], 1, B_ver[si], T_tot,
                                         ref_b.data() + size_t(slot_off[si]) * 16 * 96,
                                         ref_v.data() + slot_off[si]);
            }
        }
        eh.fetch_mod_batch_multi(mod, 4, hptrs, pos_a, B_ver, slot_off, T_tot, got_b.data(), got_v.data());
    }
    if (ref_b != got_b || ref_v != got_v) throw std::runtime_error("fetch_mod_batch_multi mismatch");
}

void test_prefix_cache_image_spans() {
    using namespace engine::hy41;

    // 1. Appending a new image (0 -> 1 and 1 -> 2) preserves the entire preceding prefix.
    const ImageSpan img0{80000, (16 / 2) * ((16 / 2) + 1), 16, 16, 0x1111ULL};   // count = 72
    const ImageSpan img1{115500, (64 / 2) * ((64 / 2) + 1), 64, 64, 0x2222ULL};  // count = 1056
    if (clamp_prefix_for_images(115075, {}, {img1}) != 115075)
        throw std::runtime_error("0->1 appended image should keep full prefix");
    if (clamp_prefix_for_images(115075, {img0}, {img0, img1}) != 115075)
        throw std::runtime_error("1->2 appended image should keep full prefix including img0");

    // 2. Cross-chat text prompt reusing prefix before an image in a vision chat.
    if (clamp_prefix_for_images(15472, {img0}, {}) != 15472)
        throw std::runtime_error("text chat should reuse shared prefix before img0");
    if (clamp_prefix_for_images(90000, {img0}, {}) != 80000)
        throw std::runtime_error("text chat must clamp at removed image offset");

    // 3. Pixel edit in img0 invalidates from img0.offset onward (never reuses stale image KV).
    ImageSpan img0_edited = img0;
    img0_edited.hash = 0x9999ULL;
    if (clamp_prefix_for_images(115075, {img0}, {img0_edited, img1}) != 80000)
        throw std::runtime_error("edited image must clamp at img0.offset");

    // 4. Token match landing inside an image clamps cleanly to img.offset.
    if (clamp_prefix_for_images(80010, {img0}, {img0}) != 80000)
        throw std::runtime_error("mid-image raw_c must clamp to img.offset");

    // 4b. align4 mode for multimodal requests keeps cached 4-aligned and never inside an image.
    if (clamp_prefix_for_images(115075, {img0}, {img0, img1}, true) != 115072)
        throw std::runtime_error("align4 must align appended-image prefix to multiple of 4");
    const ImageSpan unaligned_img{101, 12, 6, 6, 0x3333ULL}; // ends at 113 (non-4-aligned!)
    if (clamp_prefix_for_images(113, {unaligned_img}, {unaligned_img, img1}, true) != 100)
        throw std::runtime_error("align4 must skip back past image ending at non-4-aligned pos");
    if (!pos_inside_image_span({unaligned_img}, 105) || pos_inside_image_span({unaligned_img}, 101) ||
        pos_inside_image_span({unaligned_img}, 113))
        throw std::runtime_error("pos_inside_image_span boundary mismatch");

    // 5. prefix_image_spans + compute_rope_delta must match build_mrope_positions exactly.
    std::vector<int32_t> pos3;
    const int rd0 = build_mrope_positions(100, {}, pos3);
    if (rd0 != 0 || compute_rope_delta({}) != 0)
        throw std::runtime_error("empty image rope_delta mismatch");

    const ImageSpan s0{10, 12, 6, 6, 0xAAAAULL};  // rows=3, cols=4, count=12, step=4, delta=-8
    const ImageSpan s1{30, 6, 4, 4, 0xBBBBULL};   // rows=2, cols=3, count=6,  step=3, delta=-3
    const int rd1 = build_mrope_positions(50, {s0}, pos3);
    if (rd1 != compute_rope_delta({s0}) || rd1 != -8)
        throw std::runtime_error("1-image rope_delta mismatch");
    const int rd2 = build_mrope_positions(36, {s0, s1}, pos3); // ends right at s1 end!
    if (rd2 != compute_rope_delta({s0, s1}) || rd2 != -11)
        throw std::runtime_error("2-image trailing rope_delta mismatch");
    if (prefix_image_spans({s0, s1}, 25).size() != 1 || prefix_image_spans({s0, s1}, 36).size() != 2)
        throw std::runtime_error("prefix_image_spans boundary mismatch");
    if (!images_match_prefix({s0}, {s0, s1}, 25) || images_match_prefix({s0}, {s0, s1}, 36))
        throw std::runtime_error("images_match_prefix mismatch");

    // 6. Overlapping / OOB image spans rejected.
    const ImageSpan bad_overlap{15, 6, 4, 4, 0xCCCCULL};
    expect_throws("overlapping image spans", [&]() { build_mrope_positions(50, {s0, bad_overlap}, pos3); });
    expect_throws("OOB image span", [&]() { build_mrope_positions(35, {s0, s1}, pos3); });
}

} // namespace

int main() {
    test_safetensors_bounds_and_parser();
    test_engram_coalesced_parity();
    test_prefix_cache_image_spans();
    std::cout << "hy41 unit tests passed\n";
    return 0;
}
