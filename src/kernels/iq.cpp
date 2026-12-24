#include "iq.hpp"
#include "iq_tables.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <type_traits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#define ENGINE_IQ_AVX2 __attribute__((target("avx2,fma,f16c")))
#endif

namespace engine::iq {

static_assert(std::endian::native == std::endian::little);

static float q8k_factor(float peak, Q8K &block) {
    if (!peak) {
        block = {};
        return 0;
    }
    const float factor = -127.f/peak;
    require(std::isfinite(factor), "invalid Q8_K multiplier");
    block.scale = 1.f/factor;
    require(std::isfinite(block.scale), "invalid Q8_K scale");
    return factor;
}

#ifdef ENGINE_IQ_AVX2
static bool iq_simd();

ENGINE_IQ_AVX2
static float signed_peak(const float *x) {
    // Sign-cleared IEEE bits put every NaN above infinity in the integer maximum.
    const auto mask = _mm256_set1_epi32(0x7fffffff);
    auto peak = _mm256_setzero_si256();
    for (unsigned i = 0; i < 256; i += 8) {
        const auto bits = _mm256_castps_si256(_mm256_loadu_ps(x+i));
        peak = _mm256_max_epi32(peak, _mm256_and_si256(bits, mask));
    }
    auto high = _mm_max_epi32(_mm256_castsi256_si128(peak), _mm256_extracti128_si256(peak, 1));
    high = _mm_max_epi32(high, _mm_srli_si128(high, 8));
    high = _mm_max_epi32(high, _mm_srli_si128(high, 4));
    const int maximum = _mm_cvtsi128_si32(high);
    require(maximum < 0x7f800000, "nonfinite Q8_K input");

    // Recover the sign of the first tied peak in input order.
    for (unsigned i = 0; i < 256; i += 8) {
        const auto bits = _mm256_castps_si256(_mm256_loadu_ps(x+i));
        const auto match = _mm256_cmpeq_epi32(_mm256_and_si256(bits, mask), _mm256_set1_epi32(maximum));
        const unsigned lanes = _mm256_movemask_ps(_mm256_castsi256_ps(match));
        if (lanes) return x[i+std::countr_zero(lanes)];
    }
    return 0;
}

ENGINE_IQ_AVX2
static void quantize_avx2(Input x, std::span<Q8K> blocks) {
    for (auto &block : blocks) {
        const auto *input = x.data();
        x = x.subspan(256);
        const float factor = q8k_factor(signed_peak(input), block);
        if (!factor) continue;
        const auto multiplier = _mm256_set1_ps(factor);
        __m256i sums[8];
        for (unsigned g = 0; g < 8; ++g) {
            __m256i rounded[4];
            for (unsigned j = 0; j < 4; ++j) {
                const auto values = _mm256_loadu_ps(input+32*g+8*j);
                rounded[j] = _mm256_cvtps_epi32(_mm256_mul_ps(values, multiplier));
            }
            const auto a = _mm256_packs_epi32(rounded[0], rounded[1]);
            const auto b = _mm256_packs_epi32(rounded[2], rounded[3]);
            const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            const auto bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(block.values+32*g), bytes);
            sums[g] = _mm256_maddubs_epi16(_mm256_set1_epi8(1), bytes);
        }
        // Horizontal adds keep even and odd 16-value groups in separate halves.
        for (unsigned n = 4; n; n /= 2)
            for (unsigned j = 0; j < n; ++j)
                sums[j] = _mm256_hadd_epi16(sums[2*j], sums[2*j+1]);
        const auto even = _mm256_castsi256_si128(sums[0]);
        const auto odd = _mm256_extracti128_si256(sums[0], 1);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(block.sums), _mm_unpacklo_epi16(even, odd));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(block.sums+8), _mm_unpackhi_epi16(even, odd));
    }
}
#endif

void quantize(Input x, std::span<Q8K> blocks) {
    require(!x.empty() && x.size()%256 == 0 && blocks.size() == x.size()/256, "incomplete Q8_K input");
#ifdef ENGINE_IQ_AVX2
    if (iq_simd()) return quantize_avx2(x, blocks);
#endif
    for (auto &block : blocks) {
        float peak = 0;
        for (float value : x.first(256)) {
            require(std::isfinite(value), "nonfinite Q8_K input");
            if (std::abs(value) > std::abs(peak)) peak = value;
        }
        const float factor = q8k_factor(peak, block);
        if (peak) {
            for (auto &sum : block.sums) sum = 0;
            for (unsigned j = 0; j < 256; ++j) {
                block.values[j] = static_cast<int8_t>(std::nearbyint(x[j]*factor));
                block.sums[j/16] += block.values[j];
            }
        }
        x = x.subspan(256);
    }
}

struct Group {
    int scale, offset;
    int8_t values[32];
};

static unsigned iq1_index(uint8_t low, unsigned high, unsigned k) {
    return low | (((high >> (3*k))&7) << 8);
}

static Group decode(const IQ1S &w, unsigned g) {
    const unsigned h = w.high[g];
    Group group{int(2*((h >> 12)&7)+1), h & 0x8000 ? -1 : 1, {}};
    for (unsigned k = 0; k < 4; ++k) {
        const unsigned index = iq1_index(w.low[4*g+k], h, k);
        const int code = iq1s[index];
        for (unsigned j = 0; j < 8; ++j)
            group.values[8*k+j] = ((code >> (2*j))&3)-1;
    }
    return group;
}

static constexpr int magnitudes[] = {8, 25, 43};

static constexpr unsigned iq2_signs(unsigned signs) {
    // Seven stored signs determine the eighth by even parity.
    return signs | ((std::popcount(signs)&1) << 7);
}

static Group decode(const IQ2XXS &w, unsigned g) {
    const auto &words = w.words[g];
    const uint32_t meta = words[2] | (uint32_t(words[3]) << 16);
    Group group{int(2*(meta >> 28)+1), 0, {}};
    for (unsigned k = 0; k < 4; ++k) {
        const int code = iq2xxs[(words[k/2] >> (8*(k%2)))&255];
        const unsigned signs = iq2_signs((meta >> (7*k))&127);
        for (unsigned j = 0; j < 8; ++j) {
            const int value = magnitudes[(code >> (2*j))&3];
            group.values[8*k+j] = signs & (1u << j) ? -value : value;
        }
    }
    return group;
}

void unpack(const IQ1S &block, std::span<float, 256> out) {
    require(std::isfinite(float(block.scale)), "nonfinite IQ scale");
    for (unsigned g = 0; g < 8; ++g) {
        const auto group = decode(block, g);
        for (unsigned j = 0; j < 32; ++j)
            out[32*g+j] = float(block.scale)*group.scale*(group.values[j]+0.125f*group.offset);
    }
}

void unpack(const IQ2XXS &block, std::span<float, 256> out) {
    require(std::isfinite(float(block.scale)), "nonfinite IQ scale");
    for (unsigned g = 0; g < 8; ++g) {
        const auto group = decode(block, g);
        for (unsigned j = 0; j < 32; ++j)
            out[32*g+j] = float(block.scale)*group.scale*0.125f*group.values[j];
    }
}

static int q6(const Q6K &w, unsigned g, unsigned j) {
    const int low = w.low[64*(g/4)+32*(g%2)+j] >> (4*((g/2)%2));
    const int high = w.high[32*(g/4)+j] >> (2*(g%4));
    return (low&15) | ((high&3)<<4);
}

void unpack(const Q6K &block, std::span<float, 256> out) {
    require(std::isfinite(float(block.scale)), "nonfinite Q6_K scale");
    for (unsigned g = 0; g < 8; ++g)
        for (unsigned j = 0; j < 32; ++j)
            out[32*g+j] = float(block.scale)*block.scales[2*g+j/16]*(q6(block, g, j)-32);
}

static void check_shape(size_t blocks, std::span<const Q8K> x, Vec out) {
    require(!x.empty() && !out.empty() && blocks%x.size() == 0 &&
            blocks/x.size() == out.size(), "IQ projection shape mismatch");
}

template<class Block>
static float reduce(float (&lanes)[8], float correction) {
    for (unsigned n = 4; n; n /= 2)
        for (unsigned j = 0; j < n; ++j) lanes[j] += lanes[j+n];
    if constexpr (std::is_same_v<Block, IQ1S>) return lanes[0]+0.125f*correction;
    if constexpr (std::is_same_v<Block, IQ2XXS>) return lanes[0]*0.125f;
    return lanes[0];
}

template<class Block>
static void project_rows(std::span<const Block> weights, std::span<const Q8K> x, Vec out) {
    check_shape(weights.size(), x, out);
    for (float &result : out) {
        float lanes[8] = {}, correction = 0;
        for (size_t b = 0; b < x.size(); ++b) {
            const float d = float(weights[b].scale)*x[b].scale;
            require(std::isfinite(d), "invalid IQ projection scale");
            int sums[8] = {}, bias = 0;
            for (unsigned g = 0; g < 8; ++g) {
                if constexpr (std::is_same_v<Block, Q6K>) {
                    const auto *scales = weights[b].scales+2*g;
                    for (unsigned j = 0; j < 32; ++j)
                        sums[j/4] += scales[j/16]*q6(weights[b], g, j)*x[b].values[32*g+j];
                    // GGML subtracts the two signed 16-value sums in lane g.
                    // Centering each code earlier changes FP32 rounding.
                    sums[g] -= 32*(scales[0]*x[b].sums[2*g]+scales[1]*x[b].sums[2*g+1]);
                } else {
                    const auto group = decode(weights[b], g);
                    for (unsigned j = 0; j < 32; ++j)
                        sums[j/4] += group.scale*group.values[j]*x[b].values[32*g+j];
                    if constexpr (std::is_same_v<Block, IQ1S>)
                        bias += group.scale*group.offset*(x[b].sums[2*g]+x[b].sums[2*g+1]);
                }
            }
            // The pinned x86 backend fuses the eight lanes but rounds the
            // IQ1_S correction product before adding it to its own accumulator.
            for (unsigned j = 0; j < 8; ++j) lanes[j] = std::fma(d, float(sums[j]), lanes[j]);
            if constexpr (std::is_same_v<Block, IQ1S>) correction += d*bias;
        }
        result = reduce<Block>(lanes, correction);
        weights = weights.subspan(x.size());
    }
}

void project_scalar(std::span<const IQ1S> weights, std::span<const Q8K> x, Vec out) {
    project_rows(weights, x, out);
}

void project_scalar(std::span<const IQ2XXS> weights, std::span<const Q8K> x, Vec out) {
    project_rows(weights, x, out);
}

void project_scalar(std::span<const Q6K> weights, std::span<const Q8K> x, Vec out) {
    project_rows(weights, x, out);
}

#ifdef ENGINE_IQ_AVX2
// Expand each ternary code once. Four lookups supply one 32-weight group.
static constexpr auto iq1_bytes = [] {
    std::array<int64_t, std::size(iq1s)> table{};
    for (size_t i = 0; i < table.size(); ++i) {
        std::array<int8_t, 8> values{};
        for (unsigned j = 0; j < 8; ++j) values[j] = ((iq1s[i] >> (2*j))&3)-1;
        table[i] = std::bit_cast<int64_t>(values);
    }
    return table;
}();

static constexpr auto iq2_bytes = [] {
    std::array<int64_t, std::size(iq2xxs)> table{};
    for (size_t i = 0; i < table.size(); ++i) {
        std::array<int8_t, 8> values{};
        for (unsigned j = 0; j < 8; ++j) values[j] = magnitudes[(iq2xxs[i] >> (2*j))&3];
        table[i] = std::bit_cast<int64_t>(values);
    }
    return table;
}();

ENGINE_IQ_AVX2
static __m256i iq2_sign_bytes(const IQ2XXS &w) {
    // Gather the eight metadata words in group order.
    const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.words));
    const auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.words+4));
    const auto odd = _mm256_shuffle_ps(_mm256_castsi256_ps(lo), _mm256_castsi256_ps(hi), _MM_SHUFFLE(3, 1, 3, 1));
    const auto meta = _mm256_permute4x64_epi64(_mm256_castps_si256(odd), _MM_SHUFFLE(3, 1, 2, 0));

    // Separate four 7-bit fields per word, first into pairs and then into bytes.
    const auto split = _mm256_blend_epi16(meta, _mm256_slli_epi32(meta, 2), 0xaa);
    const auto low = _mm256_and_si256(split, _mm256_set1_epi16(0x007f));
    const auto high = _mm256_and_si256(_mm256_slli_epi16(split, 1), _mm256_set1_epi16(0x7f00));
    const auto signs = _mm256_or_si256(low, high);

    // The parity of the two XORed nibbles supplies the eighth sign.
    const auto folded = _mm256_and_si256(_mm256_xor_si256(signs, _mm256_srli_epi16(signs, 4)), _mm256_set1_epi8(15));
    const auto parity = _mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0);
    return _mm256_or_si256(signs, _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(parity), folded));
}

ENGINE_IQ_AVX2
static int iq1_bias(const IQ1S &w, const Q8K &x) {
    const auto h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w.high));
    const auto one = _mm_set1_epi16(1);
    const auto scales = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(h, 11), _mm_set1_epi16(14)), one);
    // Only bit 15 controls the sign. A zero header still contributes +1.
    const auto signed_scales = _mm_sign_epi16(scales, _mm_or_si128(h, one));
    // Each scale covers two consecutive 16-value activation sums.
    const auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x.sums));
    const auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x.sums+8));
    const auto a = _mm_madd_epi16(_mm_unpacklo_epi16(signed_scales, signed_scales), lo);
    const auto b = _mm_madd_epi16(_mm_unpackhi_epi16(signed_scales, signed_scales), hi);
    const auto sum = _mm_add_epi32(a, b);
    const auto pairs = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs));
}

template<class Block>
ENGINE_IQ_AVX2
static __m256i dot_block(const Block &w, const Q8K &x, int &bias) {
    int masks[8];
    if constexpr (std::is_same_v<Block, IQ2XXS>)
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(masks), iq2_sign_bytes(w));
    __m256i sums = _mm256_setzero_si256();
    for (unsigned g = 0; g < 8; ++g) {
        int scale;
        __m256i values;
        int64_t codes[4];
        if constexpr (std::is_same_v<Block, IQ1S>) {
            const unsigned h = w.high[g];
            scale = 2*((h >> 12)&7)+1;
            for (unsigned k = 0; k < 4; ++k)
                codes[k] = iq1_bytes[iq1_index(w.low[4*g+k], h, k)];
            values = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(codes));
        } else {
            const auto &words = w.words[g];
            const auto *indices = reinterpret_cast<const unsigned char *>(&words);
            scale = 2*(words[3] >> 12)+1;
            for (unsigned k = 0; k < 4; ++k) codes[k] = iq2_bytes[indices[k]];

            // Repeat each sign byte across its eight weights and test one bit per lane.
            const auto spread = _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303);
            const auto signs = _mm256_shuffle_epi8(_mm256_set1_epi32(masks[g]), spread);
            const auto bits = _mm256_set1_epi64x(0x8040201008040201);
            const auto negative = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bits), bits);
            const auto polarity = _mm256_or_si256(negative, _mm256_set1_epi8(1));
            values = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(codes)), polarity);
        }
        const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x.values+32*g));
        // Move signs onto the weights so even -128 has unsigned magnitude 128.
        const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(values, q));
        sums = _mm256_add_epi32(sums, _mm256_madd_epi16(pairs, _mm256_set1_epi16(scale)));
    }
    if constexpr (std::is_same_v<Block, IQ1S>) bias = iq1_bias(w, x);
    return sums;
}

ENGINE_IQ_AVX2
static __m256i dot_block(const Q6K &w, const Q8K &x, int &) {
    // Keep the codes unsigned. Subtract the zero point once per lane, as in project_rows.
    const auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w.scales));
    const auto scales = _mm256_cvtepi8_epi16(raw);
    // Each 128-bit half handles 16 activations. Group its eight scales together.
    const auto order = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const auto grouped = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(raw, order));
    const auto q_sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x.sums));
    const auto correction = _mm256_slli_epi32(_mm256_madd_epi16(scales, q_sums), 5);
    __m256i sums = _mm256_setzero_si256();
    for (unsigned g = 0; g < 8; ++g) {
        const auto low = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.low+64*(g/4)+32*(g%2)));
        const auto high = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.high+32*(g/4)));
        const auto lo = _mm256_and_si256(_mm256_srli_epi16(low, 4*((g/2)%2)), _mm256_set1_epi8(15));
        const unsigned shift = 2*(g%4);
        const auto hi = shift < 4 ? _mm256_slli_epi16(high, 4-shift) : _mm256_srli_epi16(high, shift-4);
        const auto codes = _mm256_or_si256(lo, _mm256_and_si256(hi, _mm256_set1_epi8(0x30)));
        const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x.values+32*g));
        const auto pairs = _mm256_maddubs_epi16(codes, q);
        // Select bytes 2*g and 2*g+1 of the widened scales in each half.
        const auto scale = _mm256_shuffle_epi8(grouped, _mm256_set1_epi16(0x0100+0x0202*g));
        sums = _mm256_add_epi32(sums, _mm256_madd_epi16(pairs, scale));
    }
    return _mm256_sub_epi32(sums, correction);
}

template<class Block>
ENGINE_IQ_AVX2
static void project_avx2(std::span<const Block> weights, std::span<const Q8K> x, Vec out) {
    check_shape(weights.size(), x, out);
    for (float &result : out) {
        __m256 acc = _mm256_setzero_ps();
        float correction = 0;
        for (size_t b = 0; b < x.size(); ++b) {
            const auto &w = weights[b];
            const float d = float(w.scale)*x[b].scale;
            require(std::isfinite(d), "invalid IQ projection scale");
            int bias = 0;
            const auto sums = dot_block(w, x[b], bias);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sums), acc);
            if constexpr (std::is_same_v<Block, IQ1S>) correction += d*bias;
        }
        float lanes[8];
        _mm256_storeu_ps(lanes, acc);
        result = reduce<Block>(lanes, correction);
        weights = weights.subspan(x.size());
    }
}

static bool iq_simd() {
    // Clang 17 cannot query F16C with __builtin_cpu_supports.
    static const bool supported = [] {
        unsigned a, b, c, d;
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
               __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C);
    }();
    return supported;
}
#endif

template<class Block>
static void dispatch(std::span<const Block> weights, std::span<const Q8K> x, Vec out) {
#ifdef ENGINE_IQ_AVX2
    if (iq_simd()) return project_avx2(weights, x, out);
#endif
    project_scalar(weights, x, out);
}

void project(std::span<const IQ1S> weights, std::span<const Q8K> x, Vec out) {
    dispatch(weights, x, out);
}

void project(std::span<const IQ2XXS> weights, std::span<const Q8K> x, Vec out) {
    dispatch(weights, x, out);
}

void project(std::span<const Q6K> weights, std::span<const Q8K> x, Vec out) {
    dispatch(weights, x, out);
}

} // namespace engine::iq
