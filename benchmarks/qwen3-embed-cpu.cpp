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

static inline void quantize_q8_row(const float *src, Q8Act *dst, int n) {
    const int nb = n / 32;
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
}

static inline float dot_q8_q8(const Q8Block *w, const Q8Act *x, int nb) {
#if defined(__AVX2__) && defined(__F16C__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const float sc = _cvtsh_ss(w[b].d) * x[b].d;
        const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w[b].qs));
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[b].qs));
        const __m256i aw = _mm256_sign_epi8(vw, vw);
        const __m256i sx = _mm256_sign_epi8(vx, vw);
        const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
        const __m256i p32 = _mm256_madd_epi16(p16, ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p32), acc);
    }
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    const __m128 lo = _mm256_castps256_ps128(acc);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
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

static void matmul_q8(const Q8Block *W, const Q8Act *X, float *Y, int T, int N, int K, bool add_out = false) {
    const int nb = K / 32;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) {
        const Q8Block *wr = W + size_t(r) * nb;
        for (int t = 0; t < T; ++t) {
            const float v = dot_q8_q8(wr, X + size_t(t) * nb, nb);
            if (add_out) Y[size_t(t) * N + r] += v;
            else Y[size_t(t) * N + r] = v;
        }
    }
}

static void rms_norm_quant(const float *x, const float *gamma, Q8Act *out_q, int T) {
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        const float *xt = x + size_t(t) * kEmbd;
        float sq = 0.0f;
        for (int d = 0; d < kEmbd; ++d) sq += xt[d] * xt[d];
        const float inv = 1.0f / std::sqrt(sq / float(kEmbd) + kRmsEps);
        float tmp[kEmbd];
        for (int d = 0; d < kEmbd; ++d) tmp[d] = xt[d] * inv * gamma[d];
        quantize_q8_row(tmp, out_q + size_t(t) * (kEmbd / 32), kEmbd);
    }
}

static void qk_norm_rope(float *x, const float *gamma, const std::vector<int> &pos_id, int T, int heads) {
    static float freqs[64];
    static bool inited = false;
    if (!inited) {
        for (int j = 0; j < 64; ++j) freqs[j] = std::pow(kRopeTheta, -float(2 * j) / float(kHeadDim));
        inited = true;
    }
    #pragma omp parallel for collapse(2) schedule(static)
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            float *v = x + (size_t(t) * heads + h) * kHeadDim;
            float sq = 0.0f;
            for (int d = 0; d < kHeadDim; ++d) sq += v[d] * v[d];
            const float inv = 1.0f / std::sqrt(sq / float(kHeadDim) + kRmsEps);
            const float p = float(pos_id[t]);
            for (int j = 0; j < 64; ++j) {
                const float x0 = v[j] * inv * gamma[j];
                const float x1 = v[j + 64] * inv * gamma[j + 64];
                const float ang = p * freqs[j];
                const float s = std::sin(ang), c = std::cos(ang);
                v[j]      = x0 * c - x1 * s;
                v[j + 64] = x0 * s + x1 * c;
            }
        }
    }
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
    }

    void embed_batch(const int *ids, const uint32_t *lengths, int n_seqs, float *out) {
        int T = 0;
        for (int s = 0; s < n_seqs; ++s) T += int(lengths[s]);
        std::vector<int> pos_id(T), seq_start(T), last_idx(n_seqs);
        {
            int off = 0;
            for (int s = 0; s < n_seqs; ++s) {
                for (uint32_t j = 0; j < lengths[s]; ++j) {
                    pos_id[off + int(j)] = int(j);
                    seq_start[off + int(j)] = off;
                }
                last_idx[s] = off + int(lengths[s]) - 1;
                off += int(lengths[s]);
            }
        }

        std::vector<float> x(size_t(T) * kEmbd);
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
            const Q8Block *row = tok_embd + size_t(ids[t]) * (kEmbd / 32);
            float *dst = x.data() + size_t(t) * kEmbd;
            for (int b = 0; b < kEmbd / 32; ++b) {
                const float d = fp16_to_f32(row[b].d);
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * float(row[b].qs[i]);
            }
        }

        std::vector<Q8Act> xq(size_t(T) * (kEmbd / 32));
        std::vector<Q8Act> ffq(size_t(T) * (kFF / 32));
        std::vector<float> q(size_t(T) * kEmbd);
        std::vector<float> k(size_t(T) * (kKvHeads * kHeadDim));
        std::vector<float> v(size_t(T) * (kKvHeads * kHeadDim));
        std::vector<float> attn_out(size_t(T) * kEmbd);
        std::vector<float> gate(size_t(T) * kFF);
        std::vector<float> up(size_t(T) * kFF);

        const float scale = 1.0f / std::sqrt(float(kHeadDim));
        for (int il = 0; il < kLayers; ++il) {
            const auto &L = layers[il];
            rms_norm_quant(x.data(), L.attn_norm, xq.data(), T);
            matmul_q8(L.wq, xq.data(), q.data(), T, kEmbd, kEmbd);
            matmul_q8(L.wk, xq.data(), k.data(), T, kKvHeads * kHeadDim, kEmbd);
            matmul_q8(L.wv, xq.data(), v.data(), T, kKvHeads * kHeadDim, kEmbd);
            qk_norm_rope(q.data(), L.q_norm, pos_id, T, kHeads);
            qk_norm_rope(k.data(), L.k_norm, pos_id, T, kKvHeads);

            #pragma omp parallel for collapse(2) schedule(dynamic, 4)
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < kHeads; ++h) {
                    const int kvh = h >> 2;
                    const int j0 = seq_start[t];
                    const float *qt = q.data() + (size_t(t) * kHeads + h) * kHeadDim;
                    float m = -1e30f, l = 0.0f;
                    float acc[kHeadDim] = {};
                    for (int j = j0; j <= t; ++j) {
                        const float *kj = k.data() + (size_t(j) * kKvHeads + kvh) * kHeadDim;
                        const float *vj = v.data() + (size_t(j) * kKvHeads + kvh) * kHeadDim;
                        float dot = 0.0f;
                        for (int d = 0; d < kHeadDim; ++d) dot += qt[d] * kj[d];
                        const float s = dot * scale;
                        const float mn = std::max(m, s);
                        const float eo = (m < -1e29f) ? 0.0f : std::exp(m - mn);
                        const float ec = std::exp(s - mn);
                        l = l * eo + ec;
                        for (int d = 0; d < kHeadDim; ++d) acc[d] = acc[d] * eo + ec * vj[d];
                        m = mn;
                    }
                    const float inv_l = 1.0f / l;
                    float *dst = attn_out.data() + (size_t(t) * kHeads + h) * kHeadDim;
                    for (int d = 0; d < kHeadDim; ++d) dst[d] = acc[d] * inv_l;
                }
            }
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < T; ++t)
                quantize_q8_row(attn_out.data() + size_t(t) * kEmbd, xq.data() + size_t(t) * (kEmbd / 32), kEmbd);
            matmul_q8(L.wo, xq.data(), x.data(), T, kEmbd, kEmbd, /*add_out=*/true);

            rms_norm_quant(x.data(), L.ffn_norm, xq.data(), T);
            matmul_q8(L.wgate, xq.data(), gate.data(), T, kFF, kEmbd);
            matmul_q8(L.wup, xq.data(), up.data(), T, kFF, kEmbd);
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < T; ++t) {
                float *gt = gate.data() + size_t(t) * kFF;
                const float *ut = up.data() + size_t(t) * kFF;
                for (int i = 0; i < kFF; ++i) {
                    const float g = gt[i];
                    gt[i] = (g / (1.0f + std::exp(-g))) * ut[i];
                }
                quantize_q8_row(gt, ffq.data() + size_t(t) * (kFF / 32), kFF);
            }
            matmul_q8(L.wdown, ffq.data(), x.data(), T, kEmbd, kFF, /*add_out=*/true);
        }

        // Last-token RMSNorm + L2 normalize
        for (int s = 0; s < n_seqs; ++s) {
            const float *xt = x.data() + size_t(last_idx[s]) * kEmbd;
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
