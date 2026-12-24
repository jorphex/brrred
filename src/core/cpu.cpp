#include "cpu.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ENGINE_DOT_AVX2 __attribute__((target("avx2,fma")))
#endif

namespace engine {

static float q8_scale(float peak, Q8Block &block) {
    block.scale = static_cast<_Float16>(peak / 127.f);
    const float inverse = peak ? 127.f / peak : 0;
    require(std::isfinite(float(block.scale)) && std::isfinite(inverse), "invalid activation scale");
    return inverse;
}

#ifdef ENGINE_DOT_AVX2
// Clang 17 cannot query "f16c" with __builtin_cpu_supports.
#ifdef __clang__
#define ENGINE_Q8_AVX2 ENGINE_DOT_AVX2
#else
#define ENGINE_Q8_AVX2 __attribute__((target("avx2,fma,f16c")))
#endif

static bool q8_simd() {
    bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#ifndef __clang__
    supported = supported && __builtin_cpu_supports("f16c");
#endif
    return supported;
}

ENGINE_Q8_AVX2
static void quantize_avx2(Input x, std::span<Q8Block> output) {
    for (auto &block : output) {
        __m256 values[4];
        auto peak = _mm256_setzero_si256();
        for (unsigned j = 0; j < 4; ++j) {
            values[j] = _mm256_loadu_ps(x.data()+8*j);
            // Sign-cleared IEEE bits sort NaNs above infinity, so no invalid lane can disappear.
            const auto bits = _mm256_and_si256(_mm256_castps_si256(values[j]), _mm256_set1_epi32(0x7fffffff));
            peak = _mm256_max_epi32(peak, bits);
        }
        auto high = _mm_max_epi32(_mm256_castsi256_si128(peak), _mm256_extracti128_si256(peak, 1));
        high = _mm_max_epi32(high, _mm_srli_si128(high, 8));
        high = _mm_max_epi32(high, _mm_srli_si128(high, 4));
        const float maximum = std::bit_cast<float>(_mm_cvtsi128_si32(high));
        require(std::isfinite(maximum), "nonfinite activation");
        const auto inverse = _mm256_set1_ps(q8_scale(maximum, block));
        __m256i rounded[4];
        for (unsigned j = 0; j < 4; ++j)
            rounded[j] = _mm256_cvtps_epi32(_mm256_mul_ps(values[j], inverse));
        const auto a = _mm256_packs_epi32(rounded[0], rounded[1]);
        const auto b = _mm256_packs_epi32(rounded[2], rounded[3]);
        // Packing is lane-local. Interleave the two halves in groups of four bytes.
        const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        const auto bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(block.values), bytes);
        x = x.subspan(32);
    }
}
#endif

void quantize(Input x, std::span<Q8Block> output) {
    require(x.size() == output.size()*32, "incomplete Q8 input");
#ifdef ENGINE_DOT_AVX2
    if (q8_simd()) return quantize_avx2(x, output);
#endif
    for (auto &block : output) {
        float peak = 0;
        for (float value : x.first(32)) {
            if (!std::isfinite(value)) throw std::invalid_argument("nonfinite activation");
            peak = std::max(peak, std::abs(value));
        }
        const float inverse = q8_scale(peak, block);
        for (unsigned i = 0; i < 32; ++i)
            block.values[i] = static_cast<signed char>(std::nearbyint(x[i] * inverse));
        x = x.subspan(32);
    }
}

#ifdef ENGINE_DOT_AVX2
template<size_t Tokens, size_t Rows>
ENGINE_Q8_AVX2
static inline void q8_lanes(const Q8Block *rows, std::span<const Q8Block> x, __m128 (&sums)[Tokens][Rows]) {
    const size_t width = x.size()/Tokens;
    __m256 lanes[Tokens][Rows]{};
    for (size_t i = 0; i < width; ++i) {
        __m256i be[Tokens], bo[Tokens];
        float scale[Tokens];
        for (size_t t = 0; t < Tokens; ++t) {
            const auto &input = x[t*width+i];
            const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(input.values));
            be[t] = _mm256_srai_epi16(_mm256_slli_epi16(b, 8), 8);
            bo[t] = _mm256_srai_epi16(b, 8);
            scale[t] = float(input.scale);
        }
        for (size_t r = 0; r < Rows; ++r) {
            const auto &w = rows[r*width+i];
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.values));
            // Widen before multiplication so even two adjacent (-128)*(-128) products stay exact.
            const auto ae = _mm256_srai_epi16(_mm256_slli_epi16(a, 8), 8);
            for (size_t t = 0; t < Tokens; ++t) {
                const auto even = _mm256_madd_epi16(ae, be[t]);
                const auto odd = _mm256_madd_epi16(_mm256_srai_epi16(a, 8), bo[t]);
                const auto products = _mm256_cvtepi32_ps(_mm256_add_epi32(even, odd));
                auto &sum = lanes[t][r];
                sum = _mm256_fmadd_ps(products, _mm256_set1_ps(float(w.scale)*scale[t]), sum);
            }
        }
    }
    for (size_t t = 0; t < Tokens; ++t)
        for (size_t r = 0; r < Rows; ++r) {
            const auto v = lanes[t][r];
            sums[t][r] = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        }
}

ENGINE_Q8_AVX2
static float q8_avx2(std::span<const Q8Block> w, std::span<const Q8Block> x) {
    __m128 sums[1][1];
    q8_lanes(w.data(), x, sums);
    float last[4];
    _mm_storeu_ps(last, sums[0][0]);
    return (last[0]+last[2]) + (last[1]+last[3]);
}

template<size_t Tokens>
ENGINE_Q8_AVX2
static size_t q8_rows_avx2(const Q8Block *rows, std::span<const Q8Block> x, Vec out) {
    const size_t width = x.size()/Tokens, height = out.size()/Tokens;
    size_t i = 0;
    for (; i+4 <= height; i += 4) {
        __m128 sums[Tokens][4];
        q8_lanes(rows+i*width, x, sums);
        for (size_t t = 0; t < Tokens; ++t) {
            // Transpose to reduce four rows in Q8's (0+2)+(1+3) order.
            auto &s = sums[t];
            _MM_TRANSPOSE4_PS(s[0], s[1], s[2], s[3]);
            const auto even = _mm_add_ps(s[0], s[2]);
            const auto odd = _mm_add_ps(s[1], s[3]);
            _mm_storeu_ps(out.data()+t*height+i, _mm_add_ps(even, odd));
        }
    }
    return i;
}
#endif

float dot(std::span<const Q8Block> w, std::span<const Q8Block> x) {
    require(w.size() == x.size(), "Q8 length mismatch");
#ifdef ENGINE_DOT_AVX2
    if (q8_simd()) return q8_avx2(w, x);
#endif
    float lanes[8] = {};
    for (size_t i = 0; i < w.size(); ++i) {
        float scale = float(w[i].scale) * float(x[i].scale);
        for (unsigned lane = 0; lane < 8; ++lane) {
            int sum = 0;
            for (unsigned j = 4*lane; j < 4*lane+4; ++j)
                sum += int(w[i].values[j]) * int(x[i].values[j]);
            lanes[lane] = std::fma(float(sum), scale, lanes[lane]);
        }
    }
    for (unsigned step = 4; step; step /= 2)
        for (unsigned i = 0; i < step; ++i) lanes[i] += lanes[i+step];
    return lanes[0];
}

#ifdef ENGINE_DOT_AVX2
ENGINE_DOT_AVX2
static inline __m128 f32_lanes(Input w, Input x) {
    __m256 lanes[4]{};
    for (size_t i = 0; i < w.size(); i += 32) {
        for (unsigned j = 0; j < 4; ++j) {
            const auto a = _mm256_loadu_ps(w.data()+i+8*j);
            const auto b = _mm256_loadu_ps(x.data()+i+8*j);
            lanes[j] = _mm256_fmadd_ps(a, b, lanes[j]);
        }
    }
    const auto even = _mm256_add_ps(lanes[0], lanes[2]);
    const auto odd = _mm256_add_ps(lanes[1], lanes[3]);
    const auto sum = _mm256_add_ps(even, odd);
    return _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
}

ENGINE_DOT_AVX2
static float f32_groups_avx2(Input w, Input x) {
    float last[4];
    _mm_storeu_ps(last, f32_lanes(w, x));
    return (last[0]+last[1]) + (last[2]+last[3]);
}

ENGINE_DOT_AVX2
static size_t dot_rows_avx2(Input query, Input rows, Vec out) {
    size_t i = 0;
    for (; i+4 <= out.size(); i += 4) {
        __m128 sums[4];
        for (auto &sum : sums) {
            sum = f32_lanes(query, rows.first(query.size()));
            rows = rows.subspan(query.size());
        }
        // Finish four independent (0+1)+(2+3) reductions in row order.
        const auto a = _mm_hadd_ps(sums[0], sums[1]);
        const auto b = _mm_hadd_ps(sums[2], sums[3]);
        _mm_storeu_ps(out.data()+i, _mm_hadd_ps(a, b));
    }
    return i;
}
#endif

static float f32_groups(Input w, Input x) {
#ifdef ENGINE_DOT_AVX2
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return f32_groups_avx2(w, x);
#endif
    float lanes[32] = {};
    for (size_t i = 0; i < w.size(); i += 32)
        for (size_t j = 0; j < 32; ++j) lanes[j] = std::fma(w[i+j], x[i+j], lanes[j]);
    for (size_t n = 16; n >= 4; n /= 2)
        for (size_t j = 0; j < n; ++j) lanes[j] += lanes[j+n];
    return (lanes[0]+lanes[1]) + (lanes[2]+lanes[3]);
}

float dot(Input w, Input x) {
    require(w.size() == x.size(), "float length mismatch");
    // GGML fuses complete groups of 32 but rounds each tail product separately.
    const size_t n = w.size()/32*32;
    float sum = n ? f32_groups(w.first(n), x.first(n)) : 0.f;
    for (size_t i = n; i < w.size(); ++i) sum += w[i]*x[i];
    return sum;
}

template<size_t Tokens = 1>
static void q8_rows(const Q8Block *rows, std::span<const Q8Block> packed, Vec out) {
    const auto width = packed.size()/Tokens, height = out.size()/Tokens;
    size_t done = 0;
#ifdef ENGINE_DOT_AVX2
    if (q8_simd()) done = q8_rows_avx2<Tokens>(rows, packed, out);
#endif
    for (size_t t = 0; t < Tokens; ++t)
        for (size_t i = done; i < height; ++i)
            out[t*height+i] = dot({rows+i*width, width}, packed.subspan(t*width, width));
}

void project_batch(const Tensor &t, std::span<const Q8Block> inputs, Vec out) {
    require(t.dims.size() == 2 && t.dims[0]%32 == 0 && !t.blocks.empty(), "expected Q8 matrix");
    const auto width = t.dims[0]/32, height = t.dims[1];
    require(width && height && t.blocks.size()/width == height && t.blocks.size()%width == 0,
            "Q8 batch shape mismatch");
    if (inputs.size() == width && out.size() == height) return q8_rows(t.blocks.data(), inputs, out);
    require(inputs.size()%width == 0 && out.size()%height == 0 &&
            inputs.size()/width == out.size()/height, "Q8 batch shape mismatch");
    // A token pair shares each widened weight block and its scale.
    while (inputs.size() >= 2*width) {
        q8_rows<2>(t.blocks.data(), inputs.first(2*width), out.first(2*height));
        inputs = inputs.subspan(2*width);
        out = out.subspan(2*height);
    }
    if (!inputs.empty()) q8_rows(t.blocks.data(), inputs, out);
}

void dot_rows(Input query, Input rows, Vec out) {
    const size_t width = query.size();
    require(width && rows.size()/width == out.size() && rows.size()%width == 0, "invalid dot rows");
    size_t i = 0;
#ifdef ENGINE_DOT_AVX2
    if (width%32 == 0 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        i = dot_rows_avx2(query, rows, out);
#endif
    for (; i < out.size(); ++i) out[i] = dot(query, rows.subspan(i*width, width));
}

void gather(const Tensor &t, size_t row, Vec out) {
    require(t.dims.size() == 2 && t.dims[0] == out.size() && row < t.dims[1], "bad embedding row");
    if (t.blocks.empty()) {
        std::copy_n(t.data() + row*out.size(), out.size(), out.data());
    } else {
        for (size_t i = 0; i < out.size(); ++i) {
            auto &block = t.blocks[(row*out.size() + i)/32];
            out[i] = float(block.scale) * block.values[i%32];
        }
    }
}

void project(const Tensor &t, Input x, Vec out, std::span<Q8Block> scratch, size_t expert) {
    require((t.dims.size() == 2 || t.dims.size() == 3) && x.size() == t.dims[0] &&
            out.size() == t.dims[1] && expert < (t.dims.size() == 3 ? t.dims[2] : 1),
            "projection shape mismatch");
    size_t start = expert * out.size();
    if (t.blocks.empty()) {
        dot_rows(x, {t.data()+start*x.size(), out.size()*x.size()}, out);
    } else {
        auto width = x.size()/32;
        require(scratch.size() >= width, "Q8 workspace too small");
        auto packed = scratch.first(width);
        quantize(x, packed);
        q8_rows(t.blocks.data()+start*width, packed, out);
    }
}

} // namespace engine
