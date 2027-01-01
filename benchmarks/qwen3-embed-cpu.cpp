// Resident native CPU (AVX2 + F16C + OpenMP) Qwen3-Embedding-8B Q8_0 worker.
// Speaks the exact same binary stdin/stdout protocol as engine-qwen3-embed:
//   input:  uint32_t n_seqs (0 = clean exit),
//           uint32_t lengths[n_seqs],
//           int32_t  ids[sum(lengths)]
//   output: float32  embeddings[n_seqs * 4096]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if defined(__AVX2__) && defined(__F16C__)
#include <immintrin.h>
#endif

namespace {

constexpr int kLayers = 36;
constexpr int kEmbd = 4096;
constexpr int kFF = 12288;
constexpr int kHeads = 32;
constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kMaxSeq = 4096;
constexpr float kRmsEps = 1e-6f;
constexpr float kRopeTheta = 1000000.0f;

#pragma pack(push, 1)
struct Q8Block {
    uint16_t d;
    int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(Q8Block) == 34);

struct Q8Act {
    float d;
    int8_t qs[32];
};

static inline float fp16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else {
            float v = float(man) * (1.0f / 16777216.0f);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (man << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
#endif
}

struct MmapGguf {
    int fd = -1;
    const uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t data_offset = 0;
    struct Entry { uint64_t off; uint32_t kind; std::vector<uint64_t> dims; };
    std::map<std::string, Entry> entries;

    explicit MmapGguf(const std::string &path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open GGUF: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed");
        size = size_t(st.st_size);
        void *p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
        base = static_cast<const uint8_t *>(p);
#ifdef MADV_HUGEPAGE
        madvise(p, size, MADV_HUGEPAGE);
#endif
        madvise(p, size, MADV_WILLNEED);

        const uint8_t *cur = base, *end = base + size;
        auto rd = [&](auto &v) {
            if (size_t(end - cur) < sizeof(v)) throw std::runtime_error("GGUF EOF");
            std::memcpy(&v, cur, sizeof(v));
            cur += sizeof(v);
        };
        auto rd_str = [&]() {
            uint64_t n = 0; rd(n);
            if (size_t(end - cur) < n) throw std::runtime_error("GGUF string EOF");
            std::string s(reinterpret_cast<const char *>(cur), size_t(n));
            cur += n;
            return s;
        };
        auto skip_val = [&](auto &&self, uint32_t t) -> void {
            static const size_t sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
            if (t == 8) { (void)rd_str(); return; }
            if (t == 9) {
                uint32_t et = 0; uint64_t cnt = 0; rd(et); rd(cnt);
                for (uint64_t i = 0; i < cnt; ++i) self(self, et);
                return;
            }
            if (t >= 13) throw std::runtime_error("unknown GGUF meta type");
            cur += sz[t];
        };

        uint32_t magic = 0, ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        rd(magic); rd(ver); rd(n_tensors); rd(n_kv);
        if (magic != 0x46554747u || ver < 2) throw std::runtime_error("bad GGUF header");
        uint64_t align = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = rd_str();
            uint32_t t = 0; rd(t);
            if (k == "general.alignment" && t == 4) { uint32_t a = 0; rd(a); align = a; }
            else skip_val(skip_val, t);
        }
        for (uint64_t i = 0; i < n_tensors; ++i) {
            std::string name = rd_str();
            uint32_t nd = 0; rd(nd);
            Entry e{};
            e.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) rd(e.dims[d]);
            rd(e.kind);
            rd(e.off);
            entries[std::move(name)] = std::move(e);
        }
        uint64_t hdr_end = uint64_t(cur - base);
        data_offset = (hdr_end + align - 1) / align * align;
    }

    ~MmapGguf() {
        if (base) munmap(const_cast<uint8_t *>(base), size);
        if (fd >= 0) close(fd);
    }

    const Q8Block *q8(const std::string &name) const {
        auto it = entries.find(name);
        if (it == entries.end() || it->second.kind != 8)
            throw std::runtime_error("missing Q8_0 tensor: " + name);
        return reinterpret_cast<const Q8Block *>(base + data_offset + it->second.off);
    }

    const float *f32(const std::string &name) const {
        auto it = entries.find(name);
        if (it == entries.end() || it->second.kind != 0)
            throw std::runtime_error("missing F32 tensor: " + name);
        return reinterpret_cast<const float *>(base + data_offset + it->second.off);
    }
};

#if defined(__AVX2__) && defined(__F16C__)
static inline float hsum256_ps(__m256 v) {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline void hsum4_256_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3, float out[4]) {
    const __m256 s01 = _mm256_hadd_ps(v0, v1);
    const __m256 s23 = _mm256_hadd_ps(v2, v3);
    const __m256 s = _mm256_hadd_ps(s01, s23);
    const __m128 lo = _mm256_castps256_ps128(s);
    const __m128 hi = _mm256_extractf128_ps(s, 1);
    _mm_storeu_ps(out, _mm_add_ps(lo, hi));
}
#endif

static inline void quantize_q8_row(const float *src, Q8Act *dst, int n) {
    const int nb = n / 32;
#if defined(__AVX2__) && defined(__F16C__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax = _mm256_set1_ps(127.0f);
    for (int b = 0; b < nb; ++b) {
        const float *x = src + b * 32;
        const __m256 v0 = _mm256_loadu_ps(x + 0);
        const __m256 v1 = _mm256_loadu_ps(x + 8);
        const __m256 v2 = _mm256_loadu_ps(x + 16);
        const __m256 v3 = _mm256_loadu_ps(x + 24);
        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        __m256 m = _mm256_max_ps(m01, m23);
        __m128 mh = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        mh = _mm_max_ps(mh, _mm_movehl_ps(mh, mh));
        mh = _mm_max_ss(mh, _mm_shuffle_ps(mh, mh, 1));
        const float amax = _mm_cvtss_f32(mh);
        const float d = amax / 127.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        dst[b].d = d;
        const __m256 vinv = _mm256_set1_ps(inv);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(v0, vinv))));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(v1, vinv))));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(v2, vinv))));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(v3, vinv))));
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        const __m256i p8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst[b].qs), p8);
    }
#else
    for (int b = 0; b < nb; ++b) {
        const float *x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float inv = d > 0.0f ? (127.0f / amax) : 0.0f;
        dst[b].d = d;
        for (int i = 0; i < 32; ++i) {
            int q = int(std::lrintf(x[i] * inv));
            dst[b].qs[i] = int8_t(q < -127 ? -127 : (q > 127 ? 127 : q));
        }
    }
#endif
}

static inline float dot_q8_q8(const Q8Block *w, const Q8Act *x, int nb) {
#if defined(__AVX2__) && defined(__F16C__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const float sc0 = _cvtsh_ss(w[b].d) * x[b].d;
        const __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w[b].qs));
        const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[b].qs));
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vx0, vw0)), ones16);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(sc0), _mm256_cvtepi32_ps(p0), acc0);

        const float sc1 = _cvtsh_ss(w[b + 1].d) * x[b + 1].d;
        const __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w[b + 1].qs));
        const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[b + 1].qs));
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vx1, vw1)), ones16);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(sc1), _mm256_cvtepi32_ps(p1), acc1);
    }
    for (; b < nb; ++b) {
        const float sc = _cvtsh_ss(w[b].d) * x[b].d;
        const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w[b].qs));
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[b].qs));
        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw, vw), _mm256_sign_epi8(vx, vw)), ones16);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p), acc0);
    }
    return hsum256_ps(_mm256_add_ps(acc0, acc1));
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        int isum = 0;
        for (int i = 0; i < 32; ++i) isum += int(w[b].qs[i]) * int(x[b].qs[i]);
        acc += fp16_to_f32(w[b].d) * x[b].d * float(isum);
    }
    return acc;
#endif
}

// Zero-spill 1-row x 8-token AVX2 Q8_0 microkernel (14 YMMs <= 16 YMMs):
// Loads w[b], computes abs(w) and fp16->f32(w.d) ONCE across 8 tokens (8x reuse, 0 stack spills!).
static inline void dot_q8_1x8(
    const Q8Block *__restrict__ w,
    const Q8Act *__restrict__ X, int nb, float out[8]) {
#if defined(__AVX2__) && defined(__F16C__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    const Q8Act *x0 = X + size_t(0) * nb, *x1 = X + size_t(1) * nb;
    const Q8Act *x2 = X + size_t(2) * nb, *x3 = X + size_t(3) * nb;
    const Q8Act *x4 = X + size_t(4) * nb, *x5 = X + size_t(5) * nb;
    const Q8Act *x6 = X + size_t(6) * nb, *x7 = X + size_t(7) * nb;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w[b].qs));
        const __m256i aw = _mm256_sign_epi8(vw, vw);
        const float wd = _cvtsh_ss(w[b].d);
#define ACC_TOK(ACC, XP) do { \
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>((XP)[b].qs)); \
        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx, vw)), ones16); \
        (ACC) = _mm256_fmadd_ps(_mm256_set1_ps(wd * (XP)[b].d), _mm256_cvtepi32_ps(p), (ACC)); \
    } while (0)
        ACC_TOK(a0, x0); ACC_TOK(a1, x1); ACC_TOK(a2, x2); ACC_TOK(a3, x3);
        ACC_TOK(a4, x4); ACC_TOK(a5, x5); ACC_TOK(a6, x6); ACC_TOK(a7, x7);
#undef ACC_TOK
    }
    hsum4_256_ps(a0, a1, a2, a3, out);
    hsum4_256_ps(a4, a5, a6, a7, out + 4);
#else
    for (int i = 0; i < 8; ++i) out[i] = dot_q8_q8(w, X + size_t(i) * nb, nb);
#endif
}

static inline void dot_q8_1x4(
    const Q8Block *__restrict__ w,
    const Q8Act *__restrict__ X, int nb, float out[4]) {
#if defined(__AVX2__) && defined(__F16C__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    const Q8Act *x0 = X + size_t(0) * nb, *x1 = X + size_t(1) * nb;
    const Q8Act *x2 = X + size_t(2) * nb, *x3 = X + size_t(3) * nb;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w[b].qs));
        const __m256i aw = _mm256_sign_epi8(vw, vw);
        const float wd = _cvtsh_ss(w[b].d);
#define ACC_TOK(ACC, XP) do { \
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>((XP)[b].qs)); \
        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx, vw)), ones16); \
        (ACC) = _mm256_fmadd_ps(_mm256_set1_ps(wd * (XP)[b].d), _mm256_cvtepi32_ps(p), (ACC)); \
    } while (0)
        ACC_TOK(a0, x0); ACC_TOK(a1, x1); ACC_TOK(a2, x2); ACC_TOK(a3, x3);
#undef ACC_TOK
    }
    hsum4_256_ps(a0, a1, a2, a3, out);
#else
    for (int i = 0; i < 4; ++i) out[i] = dot_q8_q8(w, X + size_t(i) * nb, nb);
#endif
}

// Must be called inside an active `#pragma omp parallel` region!
static void matmul_q8_omp(const Q8Block *W, const Q8Act *X, float *Y, int T, int N, int K, bool add_out = false) {
    const int nb = K / 32;
    #pragma omp for schedule(static)
    for (int r = 0; r < N; ++r) {
        const Q8Block *wr = W + size_t(r) * nb;
        int t = 0;
        for (; t + 7 < T; t += 8) {
            float o[8];
            dot_q8_1x8(wr, X + size_t(t) * nb, nb, o);
            if (add_out) {
                for (int i = 0; i < 8; ++i) Y[size_t(t + i) * N + r] += o[i];
            } else {
                for (int i = 0; i < 8; ++i) Y[size_t(t + i) * N + r] = o[i];
            }
        }
        for (; t + 3 < T; t += 4) {
            float o[4];
            dot_q8_1x4(wr, X + size_t(t) * nb, nb, o);
            if (add_out) {
                for (int i = 0; i < 4; ++i) Y[size_t(t + i) * N + r] += o[i];
            } else {
                for (int i = 0; i < 4; ++i) Y[size_t(t + i) * N + r] = o[i];
            }
        }
        for (; t < T; ++t) {
            const float v = dot_q8_q8(wr, X + size_t(t) * nb, nb);
            if (add_out) Y[size_t(t) * N + r] += v;
            else Y[size_t(t) * N + r] = v;
        }
    }
}

// Fused gate + up + SiLU*up in one pass (eliminates T*kFF `up` buffer & L3/RAM round-trip!).
// Must be called inside an active `#pragma omp parallel` region!
static void matmul_q8_swiglu_omp(const Q8Block *Wg, const Q8Block *Wu, const Q8Act *X, float *Y, int T, int N, int K) {
    const int nb = K / 32;
    #pragma omp for schedule(static)
    for (int r = 0; r < N; ++r) {
        const Q8Block *wg = Wg + size_t(r) * nb;
        const Q8Block *wu = Wu + size_t(r) * nb;
        int t = 0;
        for (; t + 7 < T; t += 8) {
            float gv[8], uv[8];
            dot_q8_1x8(wg, X + size_t(t) * nb, nb, gv);
            dot_q8_1x8(wu, X + size_t(t) * nb, nb, uv);
            for (int i = 0; i < 8; ++i) {
                Y[size_t(t + i) * N + r] = (gv[i] / (1.0f + std::exp(-gv[i]))) * uv[i];
            }
        }
        for (; t + 3 < T; t += 4) {
            float gv[4], uv[4];
            dot_q8_1x4(wg, X + size_t(t) * nb, nb, gv);
            dot_q8_1x4(wu, X + size_t(t) * nb, nb, uv);
            for (int i = 0; i < 4; ++i) {
                Y[size_t(t + i) * N + r] = (gv[i] / (1.0f + std::exp(-gv[i]))) * uv[i];
            }
        }
        for (; t < T; ++t) {
            const Q8Act *xt = X + size_t(t) * nb;
            const float gv = dot_q8_q8(wg, xt, nb);
            const float uv = dot_q8_q8(wu, xt, nb);
            Y[size_t(t) * N + r] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
    }
}

static void rms_norm_quant_omp(const float *x, const float *gamma, Q8Act *out_q, int T) {
    #pragma omp for schedule(static)
    for (int t = 0; t < T; ++t) {
        const float *xt = x + size_t(t) * kEmbd;
#if defined(__AVX2__) && defined(__F16C__)
        __m256 sq0 = _mm256_setzero_ps(), sq1 = _mm256_setzero_ps();
        for (int d = 0; d < kEmbd; d += 16) {
            const __m256 a = _mm256_loadu_ps(xt + d);
            const __m256 b = _mm256_loadu_ps(xt + d + 8);
            sq0 = _mm256_fmadd_ps(a, a, sq0);
            sq1 = _mm256_fmadd_ps(b, b, sq1);
        }
        const float sq = hsum256_ps(_mm256_add_ps(sq0, sq1));
        const float inv = 1.0f / std::sqrt(sq / float(kEmbd) + kRmsEps);
        const __m256 vinv = _mm256_set1_ps(inv);
        float tmp[kEmbd];
        for (int d = 0; d < kEmbd; d += 8) {
            _mm256_storeu_ps(tmp + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xt + d), vinv), _mm256_loadu_ps(gamma + d)));
        }
        quantize_q8_row(tmp, out_q + size_t(t) * (kEmbd / 32), kEmbd);
#else
        float sq = 0.0f;
        for (int d = 0; d < kEmbd; ++d) sq += xt[d] * xt[d];
        const float inv = 1.0f / std::sqrt(sq / float(kEmbd) + kRmsEps);
        float tmp[kEmbd];
        for (int d = 0; d < kEmbd; ++d) tmp[d] = xt[d] * inv * gamma[d];
        quantize_q8_row(tmp, out_q + size_t(t) * (kEmbd / 32), kEmbd);
#endif
    }
}

static void qk_norm_rope_omp(float *x, const float *gamma, const int *pos_id,
                             const float *rope_cos, const float *rope_sin, int T, int heads) {
    #pragma omp for collapse(2) schedule(static)
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            float *v = x + (size_t(t) * heads + h) * kHeadDim;
            const int p = pos_id[t];
            const float *rc = rope_cos + size_t(p) * 64;
            const float *rs = rope_sin + size_t(p) * 64;
#if defined(__AVX2__) && defined(__F16C__)
            __m256 sq0 = _mm256_setzero_ps(), sq1 = _mm256_setzero_ps();
            for (int d = 0; d < kHeadDim; d += 16) {
                const __m256 a = _mm256_loadu_ps(v + d);
                const __m256 b = _mm256_loadu_ps(v + d + 8);
                sq0 = _mm256_fmadd_ps(a, a, sq0);
                sq1 = _mm256_fmadd_ps(b, b, sq1);
            }
            const float inv = 1.0f / std::sqrt(hsum256_ps(_mm256_add_ps(sq0, sq1)) / float(kHeadDim) + kRmsEps);
            const __m256 vinv = _mm256_set1_ps(inv);
            for (int j = 0; j < 64; j += 8) {
                const __m256 x0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(v + j), vinv), _mm256_loadu_ps(gamma + j));
                const __m256 x1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(v + j + 64), vinv), _mm256_loadu_ps(gamma + j + 64));
                const __m256 c = _mm256_loadu_ps(rc + j);
                const __m256 s = _mm256_loadu_ps(rs + j);
                _mm256_storeu_ps(v + j,      _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s)));
                _mm256_storeu_ps(v + j + 64, _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c)));
            }
#else
            float sq = 0.0f;
            for (int d = 0; d < kHeadDim; ++d) sq += v[d] * v[d];
            const float inv = 1.0f / std::sqrt(sq / float(kHeadDim) + kRmsEps);
            for (int j = 0; j < 64; ++j) {
                const float x0 = v[j] * inv * gamma[j];
                const float x1 = v[j + 64] * inv * gamma[j + 64];
                v[j]      = x0 * rc[j] - x1 * rs[j];
                v[j + 64] = x0 * rs[j] + x1 * rc[j];
            }
#endif
        }
    }
}

static inline void attn_head_causal(const float *qt, const float *k_base, const float *v_base,
                                    int j0, int j_end, int kvh, float scale, float *dst) {
    float m = -1e30f, l = 0.0f;
    alignas(32) float acc[kHeadDim] = {};
    for (int j = j0; j <= j_end; ++j) {
        const float *kj = k_base + (size_t(j) * kKvHeads + kvh) * kHeadDim;
        const float *vj = v_base + (size_t(j) * kKvHeads + kvh) * kHeadDim;
#if defined(__AVX2__) && defined(__F16C__)
        __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps(), d2 = _mm256_setzero_ps(), d3 = _mm256_setzero_ps();
        for (int d = 0; d < kHeadDim; d += 32) {
            d0 = _mm256_fmadd_ps(_mm256_loadu_ps(qt + d + 0),  _mm256_loadu_ps(kj + d + 0),  d0);
            d1 = _mm256_fmadd_ps(_mm256_loadu_ps(qt + d + 8),  _mm256_loadu_ps(kj + d + 8),  d1);
            d2 = _mm256_fmadd_ps(_mm256_loadu_ps(qt + d + 16), _mm256_loadu_ps(kj + d + 16), d2);
            d3 = _mm256_fmadd_ps(_mm256_loadu_ps(qt + d + 24), _mm256_loadu_ps(kj + d + 24), d3);
        }
        const float dot = hsum256_ps(_mm256_add_ps(_mm256_add_ps(d0, d1), _mm256_add_ps(d2, d3)));
        const float s = dot * scale;
        const float mn = std::max(m, s);
        const float eo = (m < -1e29f) ? 0.0f : std::exp(m - mn);
        const float ec = std::exp(s - mn);
        l = l * eo + ec;
        const __m256 veo = _mm256_set1_ps(eo);
        const __m256 vec = _mm256_set1_ps(ec);
        for (int d = 0; d < kHeadDim; d += 8) {
            const __m256 a = _mm256_mul_ps(_mm256_load_ps(acc + d), veo);
            _mm256_store_ps(acc + d, _mm256_fmadd_ps(vec, _mm256_loadu_ps(vj + d), a));
        }
        m = mn;
#else
        float dot = 0.0f;
        for (int d = 0; d < kHeadDim; ++d) dot += qt[d] * kj[d];
        const float s = dot * scale;
        const float mn = std::max(m, s);
        const float eo = (m < -1e29f) ? 0.0f : std::exp(m - mn);
        const float ec = std::exp(s - mn);
        l = l * eo + ec;
        for (int d = 0; d < kHeadDim; ++d) acc[d] = acc[d] * eo + ec * vj[d];
        m = mn;
#endif
    }
    const float inv_l = 1.0f / l;
#if defined(__AVX2__) && defined(__F16C__)
    const __m256 vil = _mm256_set1_ps(inv_l);
    for (int d = 0; d < kHeadDim; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_load_ps(acc + d), vil));
    }
#else
    for (int d = 0; d < kHeadDim; ++d) dst[d] = acc[d] * inv_l;
#endif
}

struct CpuEmbedEngine {
    MmapGguf gguf;
    const Q8Block *tok_embd = nullptr;
    const float *out_norm = nullptr;
    struct Layer {
        const float *attn_norm, *q_norm, *k_norm, *ffn_norm;
        const Q8Block *wq, *wk, *wv, *wo, *wgate, *wup, *wdown;
    };
    Layer layers[kLayers]{};

    // Precomputed RoPE tables [kMaxSeq][64] (2 MiB) + reusable scratch buffers
    std::vector<float> rope_cos, rope_sin;
    std::vector<float> x, x_last, q, k, v, attn_out, gate;
    std::vector<Q8Act> xq, xq_last, ffq;
    std::vector<int> pos_id, pos_last, seq_start, last_idx;

    explicit CpuEmbedEngine(const std::string &path) : gguf(path) {
        tok_embd = gguf.q8("token_embd.weight");
        out_norm = gguf.f32("output_norm.weight");
        for (int i = 0; i < kLayers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            layers[i] = {
                gguf.f32(p + "attn_norm.weight"),
                gguf.f32(p + "attn_q_norm.weight"),
                gguf.f32(p + "attn_k_norm.weight"),
                gguf.f32(p + "ffn_norm.weight"),
                gguf.q8(p + "attn_q.weight"),
                gguf.q8(p + "attn_k.weight"),
                gguf.q8(p + "attn_v.weight"),
                gguf.q8(p + "attn_output.weight"),
                gguf.q8(p + "ffn_gate.weight"),
                gguf.q8(p + "ffn_up.weight"),
                gguf.q8(p + "ffn_down.weight"),
            };
        }
        rope_cos.resize(size_t(kMaxSeq) * 64);
        rope_sin.resize(size_t(kMaxSeq) * 64);
        float freqs[64];
        for (int j = 0; j < 64; ++j) freqs[j] = std::pow(kRopeTheta, -float(2 * j) / float(kHeadDim));
        for (int p = 0; p < kMaxSeq; ++p) {
            for (int j = 0; j < 64; ++j) {
                const float ang = float(p) * freqs[j];
                rope_cos[size_t(p) * 64 + j] = std::cos(ang);
                rope_sin[size_t(p) * 64 + j] = std::sin(ang);
            }
        }
    }

    void ensure_scratch(int T, int n_seqs) {
        if (x.size() < size_t(T) * kEmbd) {
            x.resize(size_t(T) * kEmbd);
            xq.resize(size_t(T) * (kEmbd / 32));
            ffq.resize(size_t(T) * (kFF / 32));
            q.resize(size_t(T) * kEmbd);
            k.resize(size_t(T) * (kKvHeads * kHeadDim));
            v.resize(size_t(T) * (kKvHeads * kHeadDim));
            attn_out.resize(size_t(T) * kEmbd);
            gate.resize(size_t(T) * kFF);
        }
        if (x_last.size() < size_t(n_seqs) * kEmbd) {
            x_last.resize(size_t(n_seqs) * kEmbd);
            xq_last.resize(size_t(n_seqs) * (kEmbd / 32));
        }
    }

    void embed_batch(const int *ids, const uint32_t *lengths, int n_seqs, float *out) {
        int T = 0;
        for (int s = 0; s < n_seqs; ++s) T += int(lengths[s]);
        pos_id.resize(T);
        seq_start.resize(T);
        last_idx.resize(n_seqs);
        pos_last.resize(n_seqs);
        {
            int off = 0;
            for (int s = 0; s < n_seqs; ++s) {
                for (uint32_t j = 0; j < lengths[s]; ++j) {
                    pos_id[off + int(j)] = int(j);
                    seq_start[off + int(j)] = off;
                }
                last_idx[s] = off + int(lengths[s]) - 1;
                pos_last[s] = int(lengths[s]) - 1;
                off += int(lengths[s]);
            }
        }
        ensure_scratch(T, n_seqs);

        const float scale = 1.0f / std::sqrt(float(kHeadDim));
        const float *rc = rope_cos.data();
        const float *rs = rope_sin.data();

        // Single OpenMP parallel region across embedding lookup + all 36 layers!
        #pragma omp parallel
        {
            #pragma omp for schedule(static)
            for (int t = 0; t < T; ++t) {
                const Q8Block *row = tok_embd + size_t(ids[t]) * (kEmbd / 32);
                float *dst = x.data() + size_t(t) * kEmbd;
                for (int b = 0; b < kEmbd / 32; ++b) {
                    const float d = fp16_to_f32(row[b].d);
                    for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * float(row[b].qs[i]);
                }
            }

            for (int il = 0; il < kLayers; ++il) {
                const auto &L = layers[il];
                const bool is_last_layer = (il == kLayers - 1);
                rms_norm_quant_omp(x.data(), L.attn_norm, xq.data(), T);

                if (is_last_layer) {
                    // Layer 35 last-token pruning (100% exact): Q, attn, wo, and FFN only run on the n_seqs last tokens!
                    #pragma omp for schedule(static)
                    for (int s = 0; s < n_seqs; ++s) {
                        std::memcpy(xq_last.data() + size_t(s) * (kEmbd / 32),
                                    xq.data() + size_t(last_idx[s]) * (kEmbd / 32),
                                    size_t(kEmbd / 32) * sizeof(Q8Act));
                        std::memcpy(x_last.data() + size_t(s) * kEmbd,
                                    x.data() + size_t(last_idx[s]) * kEmbd,
                                    size_t(kEmbd) * sizeof(float));
                    }
                    matmul_q8_omp(L.wk, xq.data(), k.data(), T, kKvHeads * kHeadDim, kEmbd);
                    matmul_q8_omp(L.wv, xq.data(), v.data(), T, kKvHeads * kHeadDim, kEmbd);
                    matmul_q8_omp(L.wq, xq_last.data(), q.data(), n_seqs, kEmbd, kEmbd);
                    qk_norm_rope_omp(q.data(), L.q_norm, pos_last.data(), rc, rs, n_seqs, kHeads);
                    qk_norm_rope_omp(k.data(), L.k_norm, pos_id.data(), rc, rs, T, kKvHeads);

                    #pragma omp for collapse(2) schedule(dynamic, 4)
                    for (int s = 0; s < n_seqs; ++s) {
                        for (int h = 0; h < kHeads; ++h) {
                            const int t_last = last_idx[s];
                            attn_head_causal(q.data() + (size_t(s) * kHeads + h) * kHeadDim,
                                             k.data(), v.data(), seq_start[t_last], t_last,
                                             h >> 2, scale,
                                             attn_out.data() + (size_t(s) * kHeads + h) * kHeadDim);
                        }
                    }
                    #pragma omp for schedule(static)
                    for (int s = 0; s < n_seqs; ++s)
                        quantize_q8_row(attn_out.data() + size_t(s) * kEmbd, xq_last.data() + size_t(s) * (kEmbd / 32), kEmbd);
                    matmul_q8_omp(L.wo, xq_last.data(), x_last.data(), n_seqs, kEmbd, kEmbd, /*add_out=*/true);

                    rms_norm_quant_omp(x_last.data(), L.ffn_norm, xq_last.data(), n_seqs);
                    matmul_q8_swiglu_omp(L.wgate, L.wup, xq_last.data(), gate.data(), n_seqs, kFF, kEmbd);
                    #pragma omp for schedule(static)
                    for (int s = 0; s < n_seqs; ++s)
                        quantize_q8_row(gate.data() + size_t(s) * kFF, ffq.data() + size_t(s) * (kFF / 32), kFF);
                    matmul_q8_omp(L.wdown, ffq.data(), x_last.data(), n_seqs, kEmbd, kFF, /*add_out=*/true);
                } else {
                    matmul_q8_omp(L.wq, xq.data(), q.data(), T, kEmbd, kEmbd);
                    matmul_q8_omp(L.wk, xq.data(), k.data(), T, kKvHeads * kHeadDim, kEmbd);
                    matmul_q8_omp(L.wv, xq.data(), v.data(), T, kKvHeads * kHeadDim, kEmbd);
                    qk_norm_rope_omp(q.data(), L.q_norm, pos_id.data(), rc, rs, T, kHeads);
                    qk_norm_rope_omp(k.data(), L.k_norm, pos_id.data(), rc, rs, T, kKvHeads);

                    #pragma omp for collapse(2) schedule(dynamic, 4)
                    for (int t = 0; t < T; ++t) {
                        for (int h = 0; h < kHeads; ++h) {
                            attn_head_causal(q.data() + (size_t(t) * kHeads + h) * kHeadDim,
                                             k.data(), v.data(), seq_start[t], t,
                                             h >> 2, scale,
                                             attn_out.data() + (size_t(t) * kHeads + h) * kHeadDim);
                        }
                    }
                    #pragma omp for schedule(static)
                    for (int t = 0; t < T; ++t)
                        quantize_q8_row(attn_out.data() + size_t(t) * kEmbd, xq.data() + size_t(t) * (kEmbd / 32), kEmbd);
                    matmul_q8_omp(L.wo, xq.data(), x.data(), T, kEmbd, kEmbd, /*add_out=*/true);

                    rms_norm_quant_omp(x.data(), L.ffn_norm, xq.data(), T);
                    matmul_q8_swiglu_omp(L.wgate, L.wup, xq.data(), gate.data(), T, kFF, kEmbd);
                    #pragma omp for schedule(static)
                    for (int t = 0; t < T; ++t)
                        quantize_q8_row(gate.data() + size_t(t) * kFF, ffq.data() + size_t(t) * (kFF / 32), kFF);
                    matmul_q8_omp(L.wdown, ffq.data(), x.data(), T, kEmbd, kFF, /*add_out=*/true);
                }
            }
        }

        // Last-token RMSNorm + L2 normalize
        for (int s = 0; s < n_seqs; ++s) {
            const float *xt = x_last.data() + size_t(s) * kEmbd;
            float *dst = out + size_t(s) * kEmbd;
            float sq = 0.0f;
            for (int d = 0; d < kEmbd; ++d) sq += xt[d] * xt[d];
            const float inv_rms = 1.0f / std::sqrt(sq / float(kEmbd) + kRmsEps);
            float l2 = 0.0f;
            for (int d = 0; d < kEmbd; ++d) {
                dst[d] = xt[d] * inv_rms * out_norm[d];
                l2 += dst[d] * dst[d];
            }
            const float inv_l2 = 1.0f / std::sqrt(std::max(l2, 1e-12f));
            for (int d = 0; d < kEmbd; ++d) dst[d] *= inv_l2;
        }
    }
};

static bool read_exact(void *dst, size_t n) {
    return std::fread(dst, 1, n, stdin) == n;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <Qwen3-Embedding-8B-Q8_0.gguf>\n", argv[0]);
        return 2;
    }
    try {
        CpuEmbedEngine eng(argv[1]);
        std::fprintf(stderr, "READY\n");
        std::fflush(stderr);

        std::vector<uint32_t> lengths;
        std::vector<int> ids;
        std::vector<float> out;
        uint32_t n_seqs = 0;
        while (read_exact(&n_seqs, sizeof(n_seqs))) {
            if (n_seqs == 0) break;
            lengths.resize(n_seqs);
            if (!read_exact(lengths.data(), size_t(n_seqs) * sizeof(uint32_t))) return 1;
            size_t total = 0;
            for (uint32_t l : lengths) total += l;
            ids.resize(total);
            if (!read_exact(ids.data(), total * sizeof(int))) return 1;
            out.resize(size_t(n_seqs) * kEmbd);

            size_t seq_off = 0, tok_off = 0;
            while (seq_off < n_seqs) {
                size_t chunk_seqs = 0, chunk_toks = 0;
                while (seq_off + chunk_seqs < n_seqs &&
                       chunk_toks + lengths[seq_off + chunk_seqs] <= size_t(kMaxSeq)) {
                    chunk_toks += lengths[seq_off + chunk_seqs];
                    ++chunk_seqs;
                }
                if (chunk_seqs == 0) return 1;
                eng.embed_batch(ids.data() + tok_off, lengths.data() + seq_off,
                                int(chunk_seqs), out.data() + seq_off * kEmbd);
                seq_off += chunk_seqs;
                tok_off += chunk_toks;
            }
            const size_t n_floats = size_t(n_seqs) * kEmbd;
            if (std::fwrite(out.data(), sizeof(float), n_floats, stdout) != n_floats) return 1;
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "qwen3-embed-cpu error: %s\n", e.what());
        return 1;
    }
}
