#include "hip/moe.hpp"
#include "kernels/q8_verify.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>

using namespace engine::swift;

static void check(bool value) {
    if (!value) throw std::runtime_error("Swift MoE replay mismatch");
}

static void groups() {
    for (int count = 1; count <= tokens; ++count) {
        uint64_t mask = 0;
        for (int i = 0; i < count; ++i) mask |= uint64_t(1) << (i*ranks + (i+1)%ranks);
        int members[tokens]{};
        for (int slot = 0; slot < slots; ++slot) {
            int n = group(mask, slot, members);
            check(n == (slot == 1 ? count : 0));
            for (int j = 0; j < n; ++j) check(members[j] == j*ranks + (j+1)%ranks);
        }
    }
}

// The 8192-wide projection assigns each reference partial to a different wave.
template<int Width>
static void split() {
    Weight w[256]{};
    Activation x[Width*256]{};
    for (int i = 0; i < 256; ++i) {
        w[i].d = _Float16((i%19 + 1)/71.f);
        for (int j = 0; j < 32; ++j) w[i].qs[j] = (13*i+29*j)%256 - 128;
    }
    for (int i = 0; i < Width*256; ++i) {
        x[i].data.d = _Float16((i%17 + 1)/91.f);
        for (int j = 0; j < 32; ++j) x[i].qs[j] = (i+23*j)%255 - 127;
    }
    for (int lane = 0; lane < 32; ++lane) {
        float ref[Width]{}, got[Width]{};
        engine::verify_q8_lane<Width,true>(w, x, 256, 256, lane, ref);
        for (int base = 0; base < 64; base += 8) {
            float part[Width];
            engine::verify_q8_lane<Width,true,true>(w+base, x+base, 256-base, 256, lane, part);
            for (int j = 0; j < Width; ++j) got[j] += part[j];
        }
        check(std::memcmp(ref, got, sizeof(ref)) == 0);
    }
}

static void scales() {
    check(activation_scale(0.f) == 0.f && activation_scale(127.f) == 1.f);

    // Layer 20, blocks 78 and 79, followed by the FP16 zero-rounding boundary.
    constexpr float tie = 127.f * 0x1p-25f;
    for (float peak : {0x1.741204p-19f, 0x1.6cdd84p-19f, std::nextafter(tie, 0.f), tie}) {
        const float scale = activation_scale(peak);
        check(scale == peak / 127.f && _Float16(scale) == 0.f);
        check(std::round(peak / scale) == 127.f);
    }
    check(_Float16(activation_scale(std::nextafter(tie, INFINITY))) == 0x1p-24f);

    constexpr float limit = 0x1p-128f;
    for (float peak : {0x1p-149f, 0x1p-126f, 127.f*limit, std::nextafter(127.f*limit, INFINITY)})
        check(activation_scale(peak) == 0.f);
    const float next = std::nextafter(limit, INFINITY);
    check(activation_scale(127.f*next) == next && std::isfinite(1.f/next));

    constexpr float overflow = 127.f * 65520.f;
    check(_Float16(activation_scale(std::nextafter(overflow, 0.f))) == 65504.f);
    for (float peak : {overflow, 1e8f, INFINITY, NAN})
        check(std::isnan(activation_scale(peak)));
}

int main() {
    scales();
    groups();
    split<tokens>();
    split<paired_rows>();
    split<prompt_rows>();
}
