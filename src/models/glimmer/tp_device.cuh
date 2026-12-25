#pragma once
#ifdef ENGINE_GLIMMER_LONG
#include "draft.cuh"
#include <atomic>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace engine::glimmer {

// Read-only mmap wrapper for zero-copy parallel GGUF weight loading.
struct MappedGGUF {
    const char *base = nullptr;
    size_t size = 0;
    explicit MappedGGUF(const char *path, size_t expected) : size(expected) {
        int fd = ::open(path, O_RDONLY);
        require(fd >= 0, "Glimmer mmap open");
        void *p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        require(p != MAP_FAILED, "Glimmer mmap");
        ::madvise(p, size, MADV_SEQUENTIAL);
        base = static_cast<const char *>(p);
    }
    ~MappedGGUF() { if (base) ::munmap(const_cast<char *>(base), size); }
    MappedGGUF(const MappedGGUF &) = delete;
    MappedGGUF &operator=(const MappedGGUF &) = delete;
    template<class T> const T *at(size_t offset) const {
        return reinterpret_cast<const T *>(base + offset);
    }
};

// Reusable pinned double-buffer + parallel CPU transpose uploader for one GPU.
struct TileUploader {
    int ordinal;
    hipStream_t stream;
    static constexpr size_t max_tiles = 128 * (features / 256); // 128 * 130 = 16640 tiles (~38 MiB/buf)
    Tile *buf[2]{};
    hipEvent_t ev[2]{};
    int cur = 0;
    int nthreads;

    TileUploader(int ord, hipStream_t s, int threads = 6) : ordinal(ord), stream(s), nthreads(threads) {
        check(hipSetDevice(ordinal));
        for (int b = 0; b < 2; ++b) {
            check(hipHostMalloc(&buf[b], max_tiles * sizeof(Tile), hipHostMallocPortable));
            check(hipEventCreateWithFlags(&ev[b], hipEventDisableTiming));
        }
    }
    ~TileUploader() {
        check(hipSetDevice(ordinal));
        hip::cleanup(hipStreamSynchronize(stream));
        for (int b = 0; b < 2; ++b) {
            if (ev[b]) hip::cleanup(hipEventDestroy(ev[b]));
            if (buf[b]) hip::cleanup(hipHostFree(buf[b]));
        }
    }

    template<class T> std::unique_ptr<Buffer<T>> upload_raw(const T *src, size_t count) {
        check(hipSetDevice(ordinal));
        auto m = std::make_unique<Buffer<T>>(count);
        check(hipMemcpyAsync(m->data(), src, count * sizeof(T), hipMemcpyHostToDevice, stream));
        return m;
    }

    Device::Matrix upload_rows(const Q4 *w, int cols, size_t row_off, size_t row_cnt) {
        check(hipSetDevice(ordinal));
        const size_t blocks = cols / 256;
        const size_t groups = row_cnt / 16;
        const size_t chunk = std::max<size_t>(1, std::min<size_t>(128, max_tiles / blocks));
        auto m = std::make_unique<Buffer<Tile>>(blocks * groups);
        for (size_t i = 0; i < groups; i += chunk) {
            const size_t n = std::min(chunk, groups - i);
            const int slot = cur;
            cur ^= 1;
            check(hipEventSynchronize(ev[slot]));
            Tile *stage = buf[slot];
            auto work = [&](size_t g0, size_t g1) {
                for (size_t j = g0; j < g1; ++j)
                    for (int row = 0; row < 16; ++row)
                        for (size_t b = 0; b < blocks; ++b) {
                            const Weight weight = transpose(w[(row_off + (i + j) * 16 + row) * blocks + b]);
                            auto &tile = stage[j * blocks + b];
                            tile.header[row] = weight.header;
                            std::memcpy(tile.data[row], weight.lane, sizeof(weight.lane));
                        }
            };
            if (nthreads > 1 && n >= size_t(nthreads)) {
                std::vector<std::thread> workers;
                workers.reserve(nthreads - 1);
                for (int t = 0; t < nthreads - 1; ++t)
                    workers.emplace_back(work, n * t / nthreads, n * (t + 1) / nthreads);
                work(n * (nthreads - 1) / nthreads, n);
                for (auto &th : workers) th.join();
            } else {
                work(0, n);
            }
            check(hipMemcpyAsync(m->data() + i * blocks, stage, n * blocks * sizeof(Tile), hipMemcpyHostToDevice, stream));
            check(hipEventRecord(ev[slot], stream));
        }
        return m;
    }

    Device::Matrix upload_cols(const Q4 *w, int full_cols, size_t rows, size_t col_blk_off, size_t col_blks) {
        check(hipSetDevice(ordinal));
        const size_t full_blks = full_cols / 256;
        const size_t groups = rows / 16;
        const size_t chunk = std::max<size_t>(1, std::min<size_t>(128, max_tiles / col_blks));
        auto m = std::make_unique<Buffer<Tile>>(col_blks * groups);
        for (size_t i = 0; i < groups; i += chunk) {
            const size_t n = std::min(chunk, groups - i);
            const int slot = cur;
            cur ^= 1;
            check(hipEventSynchronize(ev[slot]));
            Tile *stage = buf[slot];
            auto work = [&](size_t g0, size_t g1) {
                for (size_t j = g0; j < g1; ++j)
                    for (int row = 0; row < 16; ++row)
                        for (size_t b = 0; b < col_blks; ++b) {
                            const Weight weight = transpose(w[((i + j) * 16 + row) * full_blks + col_blk_off + b]);
                            auto &tile = stage[j * col_blks + b];
                            tile.header[row] = weight.header;
                            std::memcpy(tile.data[row], weight.lane, sizeof(weight.lane));
                        }
            };
            if (nthreads > 1 && n >= size_t(nthreads)) {
                std::vector<std::thread> workers;
                workers.reserve(nthreads - 1);
                for (int t = 0; t < nthreads - 1; ++t)
                    workers.emplace_back(work, n * t / nthreads, n * (t + 1) / nthreads);
                work(n * (nthreads - 1) / nthreads, n);
                for (auto &th : workers) th.join();
            } else {
                work(0, n);
            }
            check(hipMemcpyAsync(m->data() + i * col_blks, stage, n * col_blks * sizeof(Tile), hipMemcpyHostToDevice, stream));
            check(hipEventRecord(ev[slot], stream));
        }
        return m;
    }

    void finish() {
        check(hipSetDevice(ordinal));
        check(hipStreamSynchronize(stream));
    }
};

constexpr int tp_heads = heads / 2;           // 16
constexpr int tp_kv = kv / 2;                 // 128 (1 KV head per rank)
constexpr int tp_ff = ff / 2;                 // 9984 (39 * 256)
constexpr int tp_q_tiles = tp_heads * dim / 16; // 128
constexpr int tp_kv_tiles = tp_kv / 16;         // 8
constexpr int tp_ff_tiles = tp_ff / 16;         // 624
constexpr int tp_vocab0 = 395 * leader_tile;    // 101120 (6320 * 16)
constexpr int tp_vocab1 = vocab - tp_vocab0;    // 100928 (6308 * 16)
constexpr int tp_leaders0 = 395;
constexpr int tp_leaders1 = leader_count - tp_leaders0; // 395
static_assert(tp_vocab0 % 16 == 0 && tp_vocab1 % 16 == 0 && tp_ff % 256 == 0);
static_assert(tp_leaders0 + tp_leaders1 == leader_count);

// Coherent 2-GPU spin-barrier using pinned system-coherent host flags.
static __global__ void p2p_barrier2(volatile uint32_t *flags, int rank, uint32_t target) {
    __threadfence_system();
    flags[rank] = target;
    __threadfence_system();
    while (int32_t(flags[0] - target) < 0 || int32_t(flags[1] - target) < 0) {}
}

static __global__ void p2p_barrier2_graph(volatile uint32_t *flags, int rank, const uint32_t *d_base, uint32_t k) {
    const uint32_t target = *d_base + k;
    __threadfence_system();
    flags[rank] = target;
    __threadfence_system();
    while (int32_t(flags[0] - target) < 0 || int32_t(flags[1] - target) < 0) {}
}

static __global__ void lookup_rows_dev(const Q4 *table, float *x, const int *ids) {
    constexpr int blocks = hidden / 256;
    const int row = blockIdx.y, col = blockIdx.x;
    const Q4 &q = table[ids[row] * blocks + col];
    const int g = threadIdx.x / 32, j = threadIdx.x % 32;
    x[(row * blocks + col) * 256 + threadIdx.x] = float(q.d) * scale(q, g) * code(q, g, j) - float(q.minimum) * minimum(q, g);
}

static __global__ void qk_norm_rope_store_kv_tp_dyn(float *__restrict__ q, const float *__restrict__ k_in,
                                                    const float *__restrict__ v_in, const float *__restrict__ qnorm,
                                                    const float *__restrict__ knorm, const float *__restrict__ rot_base,
                                                    _Float16 *__restrict__ keys, _Float16 *__restrict__ vals,
                                                    const int *__restrict__ d_pos, bool sliding, int *error) {
    const int pos = *d_pos;
    const float *table = rot_base + size_t(pos) * dim;
    const int tid = threadIdx.x, tok = blockIdx.y, blk = blockIdx.x;
    const bool is_q = blk < tp_heads;
    float *q_row = is_q ? q + (tok * tp_heads + blk) * dim : nullptr;
    const float *src = is_q ? q_row : k_in + tok * dim;
    const float *gamma = is_q ? qnorm : knorm;
    const float val = src[tid];
    __shared__ double parts[4];
    __shared__ float scale, sh[dim];
    double sum = val * val;
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i);
    if (!(tid % 32)) parts[tid / 32] = sum;
    __syncthreads();
    if (!tid) {
        sum = (parts[0] + parts[1]) + (parts[2] + parts[3]);
        double mean = sum / dim;
        if (float(mean * (1. - 0x1p-37)) != float(mean * (1. + 0x1p-37))) {
            sum = 0;
            for (int i = 0; i < dim; ++i) sum += src[i] * src[i];
            mean = sum / dim;
        }
        scale = __fdiv_rn(1.f, float(__dsqrt_rn(double(float(mean) + 1e-5f))));
    }
    __syncthreads();
    sh[tid] = (val * scale) * gamma[tid];
    __syncthreads();
    float out_v = sh[tid];
    if (sliding) {
        const int pair = tid & ~1;
        const float c = table[tok * dim + pair], s = table[tok * dim + pair + 1];
        const float a = sh[pair], b = sh[pair + 1];
        out_v = (tid & 1) ? (a * s + b * c) : (a * c - b * s);
    }
    if (is_q) {
        q_row[tid] = out_v;
    } else {
        const int slot = cache_slot(pos + tok, sliding);
        const _Float16 kv_k = _Float16(out_v);
        const _Float16 kv_v = _Float16(v_in[tok * dim + tid]);
        if (!isfinite(float(kv_k)) || !isfinite(float(kv_v))) atomicExch(error, 1);
        keys[cache_half(slot, tid, false, 1)] = kv_k;
        vals[cache_half(slot, tid, true, 1)] = kv_v;
    }
}

static __global__ void flash_tiles_tp_dyn(const float *__restrict__ query, const _Float16 *__restrict__ keys,
                                          const _Float16 *__restrict__ vals, float *__restrict__ scratch,
                                          const int *__restrict__ d_pos, int width, int stride, bool sliding) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    Attention a{*d_pos, width, stride, 1, sliding, true};
    const int r = threadIdx.x % 16, half = threadIdx.x / 16 * 8;
    const int t = int(blockIdx.x);
    const int end = a.end(t), first = end - a.length(t), begin = first / 16 * 16 + blockIdx.y * flash_chunk;
    if (begin >= end) return;
    const int head = t * tp_heads + r;
    Half8 q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        Float8 x;
        __builtin_memcpy(&x, query + head * dim + k * 16 + half, sizeof(x));
        q[k] = __builtin_convertvector(x, Half8);
    }
    Float8 acc[8]{};
    float peak = -INFINITY, sum = 0;
#pragma unroll 1
    for (int tile = begin; tile < min(end, begin + flash_chunk); tile += 16) {
        const int base = (cache_slot(tile, a.sliding) / 16) * 16 * dim;
        Float8 scores{};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            Half8 key;
            __builtin_memcpy(&key, keys + base + k * 256 + half * 16 + r * 8, sizeof(key));
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key, q[k], scores);
        }
        float next = peak;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int pos = tile + half + i;
            scores[i] = pos >= first && pos < end ? scores[i] * 0x1.6a09e6p-4f : -INFINITY;
            next = fmaxf(next, scores[i]);
        }
        next = fmaxf(next, __shfl_xor(next, 16, 32));
        const float scale = __expf(peak - next);
        peak = next;
        sum *= scale;
        Half8 weights;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = __expf(scores[i] - peak);
            sum += w;
            weights[i] = _Float16(w);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            Half8 v;
            __builtin_memcpy(&v, vals + base + (k * 16 + r) * 16 + half, sizeof(v));
            acc[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v, weights, acc[k] * scale);
        }
    }
    sum += __shfl_xor(sum, 16, 32);
    float *record = scratch + head * a.stride + blockIdx.y * flash_record;
#pragma unroll
    for (int k = 0; k < 8; ++k) __builtin_memcpy(record + k * 16 + half, &acc[k], sizeof(Float8));
    if (!half) {
        record[dim] = peak;
        record[dim + 1] = sum;
    }
}

static __global__ void flash_merge_tp_dyn(const float *__restrict__ scratch, float *__restrict__ out,
                                          const int *__restrict__ d_pos, int width, int stride, bool sliding) {
    Attention a{*d_pos, width, stride, 1, sliding, true};
    const int t = blockIdx.y, head = t * tp_heads + blockIdx.x, j = threadIdx.x;
    const int end = a.end(t), begin = (end - a.length(t)) / 16 * 16;
    const int count = (end - begin + flash_chunk - 1) / flash_chunk;
    const float *record = scratch + head * a.stride;
    __shared__ float peaks[4], sums[4], weights[dim];
    const float local = j < count ? record[j * flash_record + dim] : -INFINITY;
    float peak = local;
    for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor(peak, i, 32));
    if (j % 32 == 0) peaks[j / 32] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    const float scale = __expf(local - peak);
    weights[j] = scale;
    float sum = j < count ? record[j * flash_record + dim + 1] * scale : 0.f;
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i, 32);
    if (j % 32 == 0) sums[j / 32] = sum;
    __syncthreads();
    float result = 0;
#pragma unroll 8
    for (int i = 0; i < count; ++i) result = fmaf(record[i * flash_record + j], weights[i], result);
    out[head * dim + j] = result / ((sums[0] + sums[1]) + (sums[2] + sums[3]));
}

template<int N>
static __global__ void qkvg_tp(ProjectionPair q, ProjectionPair k, ProjectionPair v, ProjectionPair gate,
                               const Activation *input) {
    static_assert(N == 1 || N == 5 || N == 8);
    int tile = N == 8 ? blockIdx.y : blockIdx.x;
    unsigned stride = tp_heads * dim;
    ProjectionPair p = q;
    if (tile >= tp_q_tiles + 2 * tp_kv_tiles) {
        p = gate;
        tile -= tp_q_tiles + 2 * tp_kv_tiles;
    } else if (tile >= tp_q_tiles + tp_kv_tiles) {
        p = v;
        stride = tp_kv;
        tile -= tp_q_tiles + tp_kv_tiles;
    } else if (tile >= tp_q_tiles) {
        p = k;
        stride = tp_kv;
        tile -= tp_q_tiles;
    }
    dot_rows<N>(p.weight, input, p.out, hidden / 256, N, tile, N == 1 ? 0 : stride);
}

template<int N>
static __global__ void ff_gate_up_tp(ProjectionPair gate, ProjectionPair up, const Activation *input) {
    static_assert(N == 1 || N == 5 || N == 8);
    int tile = N == 8 ? blockIdx.y : blockIdx.x;
    ProjectionPair p = gate;
    if (tile >= tp_ff_tiles) {
        p = up;
        tile -= tp_ff_tiles;
    }
    dot_rows<N>(p.weight, input, p.out, hidden / 256, N, tile, N == 1 ? 0 : tp_ff);
}

// Fused RMS-norm (16 Q heads + 1 K head) + optional RoPE + F16 KV store (Groups=1).
static __global__ void qk_norm_rope_store_kv_tp(float *__restrict__ q, const float *__restrict__ k_in,
                                                const float *__restrict__ v_in, const float *__restrict__ qnorm,
                                                const float *__restrict__ knorm, const float *__restrict__ table,
                                                _Float16 *__restrict__ keys, _Float16 *__restrict__ vals,
                                                int pos, bool sliding, int *error) {
    const int tid = threadIdx.x, tok = blockIdx.y, blk = blockIdx.x;
    const bool is_q = blk < tp_heads;
    float *q_row = is_q ? q + (tok * tp_heads + blk) * dim : nullptr;
    const float *src = is_q ? q_row : k_in + tok * dim;
    const float *gamma = is_q ? qnorm : knorm;
    const float val = src[tid];
    __shared__ double parts[4];
    __shared__ float scale, sh[dim];
    double sum = val * val;
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i);
    if (!(tid % 32)) parts[tid / 32] = sum;
    __syncthreads();
    if (!tid) {
        sum = (parts[0] + parts[1]) + (parts[2] + parts[3]);
        double mean = sum / dim;
        if (float(mean * (1. - 0x1p-37)) != float(mean * (1. + 0x1p-37))) {
            sum = 0;
            for (int i = 0; i < dim; ++i) sum += src[i] * src[i];
            mean = sum / dim;
        }
        scale = __fdiv_rn(1.f, float(__dsqrt_rn(double(float(mean) + 1e-5f))));
    }
    __syncthreads();
    sh[tid] = (val * scale) * gamma[tid];
    __syncthreads();
    float out_v = sh[tid];
    if (sliding) {
        const int pair = tid & ~1;
        const float c = table[tok * dim + pair], s = table[tok * dim + pair + 1];
        const float a = sh[pair], b = sh[pair + 1];
        out_v = (tid & 1) ? (a * s + b * c) : (a * c - b * s);
    }
    if (is_q) {
        q_row[tid] = out_v;
    } else {
        const int slot = cache_slot(pos + tok, sliding);
        const _Float16 kv_k = _Float16(out_v);
        const _Float16 kv_v = _Float16(v_in[tok * dim + tid]);
        if (!isfinite(float(kv_k)) || !isfinite(float(kv_v))) atomicExch(error, 1);
        keys[cache_half(slot, tid, false, 1)] = kv_k;
        vals[cache_half(slot, tid, true, 1)] = kv_v;
    }
}

// TP=2 flash attention (16 Q heads, 1 KV head).
static __global__ void flash_tiles_tp(const float *__restrict__ query, const _Float16 *__restrict__ keys,
                                      const _Float16 *__restrict__ vals, float *__restrict__ scratch, Attention a) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int r = threadIdx.x % 16, half = threadIdx.x / 16 * 8;
    const int t = int(blockIdx.x);
    const int end = a.end(t), first = end - a.length(t), begin = first / 16 * 16 + blockIdx.y * flash_chunk;
    if (begin >= end) return;
    const int head = t * tp_heads + r;
    Half8 q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        Float8 x;
        __builtin_memcpy(&x, query + head * dim + k * 16 + half, sizeof(x));
        q[k] = __builtin_convertvector(x, Half8);
    }
    Float8 acc[8]{};
    float peak = -INFINITY, sum = 0;
#pragma unroll 1
    for (int tile = begin; tile < min(end, begin + flash_chunk); tile += 16) {
        const int base = (cache_slot(tile, a.sliding) / 16) * 16 * dim;
        Float8 scores{};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            Half8 key;
            __builtin_memcpy(&key, keys + base + k * 256 + half * 16 + r * 8, sizeof(key));
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key, q[k], scores);
        }
        float next = peak;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int pos = tile + half + i;
            scores[i] = pos >= first && pos < end ? scores[i] * 0x1.6a09e6p-4f : -INFINITY;
            next = fmaxf(next, scores[i]);
        }
        next = fmaxf(next, __shfl_xor(next, 16, 32));
        const float scale = __expf(peak - next);
        peak = next;
        sum *= scale;
        Half8 weights;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = __expf(scores[i] - peak);
            sum += w;
            weights[i] = _Float16(w);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            Half8 v;
            __builtin_memcpy(&v, vals + base + (k * 16 + r) * 16 + half, sizeof(v));
            acc[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v, weights, acc[k] * scale);
        }
    }
    sum += __shfl_xor(sum, 16, 32);
    float *record = scratch + head * a.stride + blockIdx.y * flash_record;
#pragma unroll
    for (int k = 0; k < 8; ++k) __builtin_memcpy(record + k * 16 + half, &acc[k], sizeof(Float8));
    if (!half) {
        record[dim] = peak;
        record[dim + 1] = sum;
    }
}

static __global__ void flash_global128_tp(const float *__restrict__ query, const _Float16 *__restrict__ keys,
                                          const _Float16 *__restrict__ vals, float *__restrict__ scratch, Attention a) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int t = blockIdx.x * full_queries + wave, r = lane % 16, half = lane / 16 * 8;
    const int head = t * tp_heads + r;
    Half8 q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        Float8 x;
        __builtin_memcpy(&x, query + head * dim + k * 16 + half, sizeof(x));
        q[k] = __builtin_convertvector(x, Half8);
    }
    Float8 acc[8]{};
    float peak = -INFINITY, sum = 0;
    constexpr int steps = full_keys / 16;
    const int base = blockIdx.y * full_keys * tp_kv;
    keys += base + wave * 256 + half * 16 + r * 8;
    vals += base + wave * 256 + r * 16 + half;
    __shared__ Half8 tile_k[2][8][32], tile_v[2][8][32];
    Half8 next_k, next_v;
    __builtin_memcpy(&next_k, keys, sizeof(Half8));
    __builtin_memcpy(&next_v, vals, sizeof(Half8));
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        const int slot = step & 1;
        tile_k[slot][wave][lane] = next_k;
        tile_v[slot][wave][lane] = next_v;
        __syncthreads();
        if (step + 1 < steps) {
            __builtin_memcpy(&next_k, keys + (step + 1) * 16 * tp_kv, sizeof(Half8));
            __builtin_memcpy(&next_v, vals + (step + 1) * 16 * tp_kv, sizeof(Half8));
        }
        __builtin_amdgcn_sched_barrier(0);
        Float8 scores{};
#pragma unroll
        for (int k = 0; k < 8; ++k)
            scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tile_k[slot][k][lane], q[k], scores);
        float next = peak;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            scores[i] *= 0x1.6a09e6p-4f;
            next = fmaxf(next, scores[i]);
        }
        next = fmaxf(next, __shfl_xor(next, 16, 32));
        const float scale = __expf(peak - next);
        peak = next;
        sum *= scale;
        Half8 weights;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = __expf(scores[i] - peak);
            sum += w;
            weights[i] = _Float16(w);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k)
            acc[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tile_v[slot][k][lane], weights, acc[k] * scale);
    }
    sum += __shfl_xor(sum, 16, 32);
    float *record = scratch + head * a.stride + blockIdx.y * flash_record;
#pragma unroll
    for (int k = 0; k < 8; ++k) __builtin_memcpy(record + k * 16 + half, &acc[k], sizeof(Float8));
    if (!half) {
        record[dim] = peak;
        record[dim + 1] = sum;
    }
}

static __global__ void flash_merge_tp(const float *__restrict__ scratch, float *__restrict__ out, Attention a) {
    const int t = blockIdx.y, head = t * tp_heads + blockIdx.x, j = threadIdx.x;
    const int end = a.end(t), begin = (end - a.length(t)) / 16 * 16;
    const int count = (end - begin + flash_chunk - 1) / flash_chunk;
    const float *record = scratch + head * a.stride;
    __shared__ float peaks[4], sums[4], weights[dim];
    const float local = j < count ? record[j * flash_record + dim] : -INFINITY;
    float peak = local;
    for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor(peak, i, 32));
    if (j % 32 == 0) peaks[j / 32] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    const float scale = __expf(local - peak);
    weights[j] = scale;
    float sum = j < count ? record[j * flash_record + dim + 1] * scale : 0.f;
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i, 32);
    if (j % 32 == 0) sums[j / 32] = sum;
    __syncthreads();
    float result = 0;
#pragma unroll 8
    for (int i = 0; i < count; ++i) result = fmaf(record[i * flash_record + j], weights[i], result);
    out[head * dim + j] = result / ((sums[0] + sums[1]) + (sums[2] + sums[3]));
}

static __global__ void flash_merge_long_tp(const float *__restrict__ scratch, float *__restrict__ out,
                                           Attention a, int first) {
    const int t = first + blockIdx.y, head = t * tp_heads + blockIdx.x, j = threadIdx.x;
    const int count = (a.end(t) + flash_chunk - 1) / flash_chunk;
    const float *record = scratch + head * a.stride;
    __shared__ float peaks[8], sums[8], weights[flash_chunks], odd[dim];
    float local[4], peak = -INFINITY;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = j + k * flash_threads;
        local[k] = i < count ? record[i * flash_record + dim] : -INFINITY;
        peak = fmaxf(peak, local[k]);
    }
    for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor(peak, i, 32));
    if (j % 32 == 0) peaks[j / 32] = peak;
    __syncthreads();
    peak = peaks[j % 8];
    for (int i = 4; i; i /= 2) peak = fmaxf(peak, __shfl_xor(peak, i, 8));
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = j + k * flash_threads;
        if (i < count) {
            const float scale = __expf(local[k] - peak);
            weights[i] = scale;
            sum = fmaf(record[i * flash_record + dim + 1], scale, sum);
        }
    }
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i, 32);
    if (j % 32 == 0) sums[j / 32] = sum;
    __syncthreads();
    float acc[4]{};
    for (int i = j / dim; i < count; i += 8) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int row = i + 2 * k;
            if (row < count) acc[k] = fmaf(record[row * flash_record + j % dim], weights[row], acc[k]);
        }
    }
    const float result = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    if (j >= dim) odd[j - dim] = result;
    __syncthreads();
    if (j < dim) {
        sum = sums[j % 8];
        for (int i = 4; i; i /= 2) sum += __shfl_xor(sum, i, 8);
        out[head * dim + j] = (result + odd[j]) / sum;
    }
}

inline void flash_attention_tp(const float *query, const _Float16 *keys, const _Float16 *vals,
                               float *scratch, float *out, Attention a, hipStream_t s) {
    const int span = std::min(a.pos + a.width, a.sliding ? window + 15 : target_capacity);
    int chunks = (span + flash_chunk - 1) / flash_chunk;
    if (!a.sliding && a.causal && a.width == prefill_rows && a.pos >= full_keys) {
        const int full = a.pos / full_keys;
        flash_global128_tp<<<dim3(a.width / full_queries, full, 1), 32 * full_queries, 0, s>>>(query, keys, vals, scratch, a);
        Attention tail = a;
        tail.pos -= full * full_keys;
        const int offset = full * full_keys * tp_kv;
        const int suffix = (tail.pos + a.width + flash_chunk - 1) / flash_chunk;
        flash_tiles_tp<<<dim3(a.width, suffix, 1), 32, 0, s>>>(
            query, keys + offset, vals + offset, scratch + full * flash_record, tail);
        a.pos = full * flash_chunk + tail.pos;
        chunks = full + suffix;
    } else {
        flash_tiles_tp<<<dim3(a.width, chunks, 1), 32, 0, s>>>(query, keys, vals, scratch, a);
    }
    const int prefix = chunks <= dim ? a.width : std::max(0, dim * flash_chunk - a.pos);
    if (prefix) flash_merge_tp<<<dim3(tp_heads, prefix), dim, 0, s>>>(scratch, out, a);
    if (prefix < a.width)
        flash_merge_long_tp<<<dim3(tp_heads, a.width - prefix), flash_threads, 0, s>>>(scratch, out, a, prefix);
}

// Direct-BAR-read 2-GPU sum (float4 vectorized) + post RMS-norm + residual into x.
static __global__ void p2p_sum2_post_norm_res(float *__restrict__ x, const float *__restrict__ b0,
                                              const float *__restrict__ b1, const float *__restrict__ post) {
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, tok = blockIdx.x;
    float4 *x4 = reinterpret_cast<float4 *>(x + tok * hidden);
    const float4 *a4 = reinterpret_cast<const float4 *>(b0 + tok * hidden);
    const float4 *b4 = reinterpret_cast<const float4 *>(b1 + tok * hidden);
    const float4 *p4 = reinterpret_cast<const float4 *>(post);
    constexpr int n4 = hidden / 4; // 1664
    __shared__ double parts[8];
    __shared__ float s1;
    float4 bv[7];
    double sum = 0;
    int idx = 0;
    for (int i = tid; i < n4; i += 256, ++idx) {
        const float4 va = a4[i], vb = b4[i];
        const float4 v{va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w};
        bv[idx] = v;
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i);
    if (!lane) parts[wave] = sum;
    __syncthreads();
    if (!tid) {
        sum = 0;
        for (int i = 0; i < 8; ++i) sum += parts[i];
        double mean = sum / hidden;
        s1 = __fdiv_rn(1.f, float(__dsqrt_rn(double(float(mean) + 1e-8f))));
    }
    __syncthreads();
    const float sc = s1;
    idx = 0;
    for (int i = tid; i < n4; i += 256, ++idx) {
        const float4 cur = x4[i], g = p4[i], v = bv[idx];
        x4[i] = {cur.x + (v.x * sc) * g.x, cur.y + (v.y * sc) * g.y,
                 cur.z + (v.z * sc) * g.z, cur.w + (v.w * sc) * g.w};
    }
}

// Compact 34-byte Q8_0 block (32 floats -> 34 bytes, ~1.88x smaller than FP16, full dynamic range).
struct Q8Comm {
    _Float16 d;
    int8_t q[32];
};
static_assert(sizeof(Q8Comm) == 34 && hidden % 32 == 0);

static __global__ void f32_to_q8_comm(const float *__restrict__ src, Q8Comm *__restrict__ dst) {
    const int blk = blockIdx.x, lane = threadIdx.x;
    const float v = src[blk * 32 + lane];
    float amax = fabsf(v);
    for (int i = 16; i; i /= 2) amax = fmaxf(amax, __shfl_xor(amax, i));
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    const float scale = amax > 0.f ? amax / 127.f : 0.f;
    if (!lane) dst[blk].d = _Float16(scale);
    dst[blk].q[lane] = int8_t(__float2int_rn(v * inv));
}

// Local VRAM sum (FP32 self + Q8_0 peer from SDMA) + post RMS-norm + residual into x.
static __global__ void sum_f32_q8_post_norm_res(float *__restrict__ x, const float *__restrict__ b0,
                                                const Q8Comm *__restrict__ b1_q, const float *__restrict__ post) {
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, tok = blockIdx.x;
    x += tok * hidden;
    b0 += tok * hidden;
    b1_q += tok * (hidden / 32);
    __shared__ double parts[8];
    __shared__ float s1;
    float bv[hidden / 256];
    double sum = 0;
#pragma unroll
    for (int k = 0; k < hidden / 256; ++k) {
        const int i = k * 256 + tid;
        const Q8Comm &qb = b1_q[i >> 5];
        const float v = b0[i] + float(qb.d) * float(qb.q[i & 31]);
        bv[k] = v;
        sum += v * v;
    }
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i);
    if (!lane) parts[wave] = sum;
    __syncthreads();
    if (!tid) {
        sum = 0;
        for (int i = 0; i < 8; ++i) sum += parts[i];
        double mean = sum / hidden;
        s1 = __fdiv_rn(1.f, float(__dsqrt_rn(double(float(mean) + 1e-8f))));
    }
    __syncthreads();
    const float sc = s1;
#pragma unroll
    for (int k = 0; k < hidden / 256; ++k) {
        const int i = k * 256 + tid;
        x[i] += (bv[k] * sc) * post[i];
    }
}

static __global__ void p2p_sum2_post_norm_res_pre_norm_pack(float *__restrict__ x, const float *__restrict__ b0,
                                                            const float *__restrict__ b1, const float *__restrict__ post,
                                                            const float *__restrict__ pre, Activation *__restrict__ packed,
                                                            int *error) {
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, tok = blockIdx.x;
    float4 *x4 = reinterpret_cast<float4 *>(x + tok * hidden);
    const float4 *a4 = reinterpret_cast<const float4 *>(b0 + tok * hidden);
    const float4 *b4 = reinterpret_cast<const float4 *>(b1 + tok * hidden);
    const float4 *p4 = reinterpret_cast<const float4 *>(post);
    packed += tok * (hidden / 256);
    constexpr int n4 = hidden / 4; // 1664
    __shared__ double parts[8];
    __shared__ float s1, s2;
    __shared__ float sh_x[hidden];
    __shared__ int qbuf[8][8][32];
    float4 bv[7];
    double sum = 0;
    int idx = 0;
    for (int i = tid; i < n4; i += 256, ++idx) {
        const float4 va = a4[i], vb = b4[i];
        const float4 v{va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w};
        bv[idx] = v;
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i);
    if (!lane) parts[wave] = sum;
    __syncthreads();
    if (!tid) {
        sum = 0;
        for (int i = 0; i < 8; ++i) sum += parts[i];
        double mean = sum / hidden;
        s1 = __fdiv_rn(1.f, float(__dsqrt_rn(double(float(mean) + 1e-8f))));
    }
    __syncthreads();
    const float sc1 = s1;
    double sum2 = 0;
    float4 *sh4 = reinterpret_cast<float4 *>(sh_x);
    idx = 0;
    for (int i = tid; i < n4; i += 256, ++idx) {
        const float4 cur = x4[i], g = p4[i], v = bv[idx];
        const float4 xj{cur.x + (v.x * sc1) * g.x, cur.y + (v.y * sc1) * g.y,
                        cur.z + (v.z * sc1) * g.z, cur.w + (v.w * sc1) * g.w};
        x4[i] = xj;
        sh4[i] = xj;
        sum2 += xj.x * xj.x + xj.y * xj.y + xj.z * xj.z + xj.w * xj.w;
    }
    for (int i = 16; i; i /= 2) sum2 += __shfl_xor(sum2, i);
    if (!lane) parts[wave] = sum2;
    __syncthreads();
    if (!tid) {
        sum = 0;
        for (int i = 0; i < 8; ++i) sum += parts[i];
        double mean = sum / hidden;
        s2 = __fdiv_rn(1.f, float(__dsqrt_rn(double(float(mean) + 1e-5f))));
    }
    __syncthreads();
    const float sc2 = s2;
    for (int blk = wave; blk < hidden / 256; blk += 8) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = blk * 256 + 32 * i + lane;
            v[i] = (sh_x[j] * sc2) * pre[j];
        }
        wave_pack_q8(v, packed[blk], error, qbuf[wave]);
    }
}

// Sharded leader_tiles / sample_tiles for TP=2 vocab halves.
static __global__ void leader_tiles_tp(const float *raw, float *records, int *error, int v_cnt, int v_off, int t_cnt) {
    const int row = blockIdx.y, tile = blockIdx.x;
    float hi = -INFINITY, lo = -INFINITY;
    int id = -1;
#pragma unroll
    for (int i = 0; i < leader_tile; i += 32) {
        int j = tile * leader_tile + i + threadIdx.x;
        if (j < v_cnt) {
            float x = raw[row * v_cnt + j];
            if (!isfinite(x)) { atomicExch(error, 1); x = 0; }
            if (x > hi) { lo = hi; hi = x; id = v_off + j; }
            else lo = fmaxf(lo, x);
        }
    }
    for (int d = 16; d; d /= 2) {
        const float a = __shfl_xor(hi, d, 32), b = __shfl_xor(lo, d, 32);
        const int k = __shfl_xor(id, d, 32);
        lo = fmaxf(fmaxf(lo, b), fminf(hi, a));
        if (a > hi) { hi = a; id = k; }
    }
    if (threadIdx.x == 0) {
        const int j = 3 * (row * t_cnt + tile);
        records[j] = hi; records[j + 1] = lo; records[j + 2] = id;
    }
}

static __global__ void sample_tiles_tp(const float *raw, float *records, int *error, int v_cnt, int v_off, int t_cnt) {
    constexpr int count = leader_tile / 32;
    const int lane = threadIdx.x, row = blockIdx.y, tile = blockIdx.x;
    const int first = tile + lane * t_cnt;
    records += row * (7 * t_cnt) + 7 * tile;
    float values[count];
    bool bad = false;
#pragma unroll
    for (int i = 0; i < count; ++i) {
        const int local_id = first + i * 32 * t_cnt;
        const float x = local_id < v_cnt ? raw[row * v_cnt + local_id] : -INFINITY;
        const bool invalid = local_id < v_cnt && !isfinite(x);
        bad |= invalid;
        values[i] = invalid ? 0.f : x;
    }
    if (bad) atomicExch(error, 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int slot = 0;
        float best = values[0];
#pragma unroll
        for (int i = 1; i < count; ++i)
            if (values[i] > best) { best = values[i]; slot = i; }
        float peak = best;
        for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
        if (k == 3) {
            if (!lane) records[6] = peak;
            break;
        }
        const int winner = __builtin_ctz(unsigned(__ballot(best == peak)));
        if (lane == winner) {
            records[2 * k] = best;
            records[2 * k + 1] = v_off + first + slot * 32 * t_cnt;
        }
#pragma unroll
        for (int i = 0; i < count; ++i)
            if (lane == winner && i == slot) values[i] = -INFINITY;
    }
}

inline bool sample_candidates_tp(const float *records, std::mt19937 &rng, swift::Sampling settings, int k, int &token) {
    require(k >= 1 && k <= max_top_k, "Glimmer top-k");
    struct Pick { float raw; int id; };
    Pick picks[3 * leader_count];
    float bound = -INFINITY;
    for (int j = 0; j < leader_count; ++j, records += 7) {
        for (int i = 0; i < 3; ++i) {
            const float x = records[2 * i], id = records[2 * i + 1];
            require(std::isfinite(x) && x >= records[2 * i + 2] && id >= 0 && id < vocab &&
                    int(id) == id, "Glimmer sample candidate");
            picks[3 * j + i] = {x, int(id)};
        }
        require(std::isfinite(records[6]) && records[1] != records[3] && records[1] != records[5] &&
                records[3] != records[5], "Glimmer sample tile");
        bound = std::max(bound, records[6]);
    }
    std::partial_sort(picks, picks + k + 1, picks + 3 * leader_count,
                      [](Pick a, Pick b) { return a.raw > b.raw; });
    float next = softcap(std::max(bound, picks[k].raw));
    Candidates top;
    for (int i = k - 1; i >= 0; --i) {
        const float score = softcap(picks[i].raw);
        if (!(score > next)) return false;
        top.ids[i] = picks[i].id;
        top.logits[i] = score;
        next = score;
    }
    token = swift::sample_prefix(top, k, rng, settings);
    return true;
}

// Per-rank TP=2 state on GPU `ordinal`.
struct TpRank {
    int ordinal;
    int v_cnt, v_off, t_cnt;
    hip::Stream stream;
    static constexpr int B = prefill_rows;

    struct Layer {
        Device::Gamma pre, qnorm, knorm, post, pre_ff, post_ff;
        Device::Matrix q, k, v, gate, o, ff_gate, up, down;
    };
    std::vector<Layer> layers;
    Device::Gamma final_norm;
    Device::Matrix output_shard;
    std::unique_ptr<Buffer<Q4>> lookup;

    Buffer<_Float16> keys, vals;
    Buffer<float> x, work, branch_a, branch_b, q, k, v, gate, context, attention, g, up, output;
    Buffer<float> rotation;
    Buffer<_Float16> half_strips;
    Buffer<Q8Comm> comm_send_a, comm_send_b, comm_recv;
    Buffer<Activation> packed;
    Buffer<int> error, d_pos, d_tokens;
    Buffer<uint32_t> d_bar_base;
    Buffer<double> powers;
    Buffer<float> taps; // only allocated on rank 0
    hipEvent_t ev_ready{}, ev_done_a{}, ev_done_b{};

    struct DecodeGraph {
        hipGraphExec_t exec = nullptr;
        int width = 0, g_chunks = 0, s_chunks = 0;
        Projection proj = Projection::none;
        void clear() {
            if (exec) { hip::cleanup(hipGraphExecDestroy(exec)); exec = nullptr; }
            width = g_chunks = s_chunks = 0;
        }
    };
    DecodeGraph graph[3]; // 0: width=1, 1: width=5, 2: width=8

    TpRank(int ord, const float *shared_rot)
        : ordinal(ord),
          v_cnt(ord == 0 ? tp_vocab0 : tp_vocab1),
          v_off(ord == 0 ? 0 : tp_vocab0),
          t_cnt(ord == 0 ? tp_leaders0 : tp_leaders1),
          stream(ord),
          keys(cache_rows(52, target_capacity) * tp_kv),
          vals(cache_rows(52, target_capacity) * tp_kv),
          x(B * hidden), work(B * hidden), branch_a(B * hidden), branch_b(B * hidden),
          q(B * tp_heads * dim), k(B * tp_kv), v(B * tp_kv), gate(B * tp_heads * dim),
          context(B * tp_heads * dim),
          attention(B * tp_heads * flash_stride(target_capacity, B)),
          g(B * tp_ff), up(B * tp_ff), output(output_rows * v_cnt),
          rotation(size_t(target_capacity) * dim),
          half_strips(B * tp_ff),
          comm_send_a(B * (hidden / 32)), comm_send_b(B * (hidden / 32)), comm_recv(B * (hidden / 32)),
          packed(B * tp_ff / 256),
          error(1), d_pos(1), d_tokens(block_size), d_bar_base(1), powers(32),
          taps(ord == 0 ? B * tap_count * hidden : 1) {
        check(hipSetDevice(ordinal));
        check(hipEventCreateWithFlags(&ev_ready, hipEventDisableTiming));
        check(hipEventCreateWithFlags(&ev_done_a, hipEventDisableTiming));
        check(hipEventCreateWithFlags(&ev_done_b, hipEventDisableTiming));
        for (auto *buf : {&keys, &vals})
            check(hipMemsetAsync(buf->data(), 0, buf->size() * sizeof(_Float16), stream.get()));
        double table[32];
        for (int i = 0; i < 32; ++i) table[i] = std::exp2(double(i) / 32);
        check(hipMemcpyAsync(powers.data(), table, sizeof(table), hipMemcpyHostToDevice, stream.get()));
        check(hipMemcpyAsync(rotation.data(), shared_rot, rotation.size() * sizeof(float), hipMemcpyHostToDevice, stream.get()));
        stream.sync();
    }

    ~TpRank() {
        for (auto &dg : graph) dg.clear();
        if (ev_ready) hip::cleanup(hipEventDestroy(ev_ready));
        if (ev_done_a) hip::cleanup(hipEventDestroy(ev_done_a));
        if (ev_done_b) hip::cleanup(hipEventDestroy(ev_done_b));
    }

    template<class T> std::unique_ptr<Buffer<T>> upload_vec(const std::vector<T> &w) {
        check(hipSetDevice(ordinal));
        auto m = std::make_unique<Buffer<T>>(w.size());
        check(hipMemcpy(m->data(), w.data(), w.size() * sizeof(T), hipMemcpyHostToDevice));
        return m;
    }

    Device::Matrix upload_tile_rows(const std::vector<Q4> &w, int cols, size_t row_off, size_t row_cnt) {
        check(hipSetDevice(ordinal));
        const size_t blocks = cols / 256;
        const size_t groups = row_cnt / 16;
        auto m = std::make_unique<Buffer<Tile>>(blocks * groups);
        constexpr size_t chunk = 32;
        std::vector<Tile> stage(chunk * blocks);
        for (size_t i = 0; i < groups; i += chunk) {
            const size_t n = std::min(chunk, groups - i);
            for (size_t j = 0; j < n; ++j)
                for (int row = 0; row < 16; ++row)
                    for (size_t b = 0; b < blocks; ++b) {
                        const Weight weight = transpose(w[(row_off + (i + j) * 16 + row) * blocks + b]);
                        auto &tile = stage[j * blocks + b];
                        tile.header[row] = weight.header;
                        std::memcpy(tile.data[row], weight.lane, sizeof(weight.lane));
                    }
            check(hipMemcpy(m->data() + i * blocks, stage.data(), n * blocks * sizeof(Tile), hipMemcpyHostToDevice));
        }
        return m;
    }

    Device::Matrix upload_tile_cols(const std::vector<Q4> &w, int full_cols, size_t rows, size_t col_blk_off, size_t col_blks) {
        check(hipSetDevice(ordinal));
        const size_t full_blks = full_cols / 256;
        const size_t groups = rows / 16;
        auto m = std::make_unique<Buffer<Tile>>(col_blks * groups);
        constexpr size_t chunk = 32;
        std::vector<Tile> stage(chunk * col_blks);
        for (size_t i = 0; i < groups; i += chunk) {
            const size_t n = std::min(chunk, groups - i);
            for (size_t j = 0; j < n; ++j)
                for (int row = 0; row < 16; ++row)
                    for (size_t b = 0; b < col_blks; ++b) {
                        const Weight weight = transpose(w[((i + j) * 16 + row) * full_blks + col_blk_off + b]);
                        auto &tile = stage[j * col_blks + b];
                        tile.header[row] = weight.header;
                        std::memcpy(tile.data[row], weight.lane, sizeof(weight.lane));
                    }
            check(hipMemcpy(m->data() + i * col_blks, stage.data(), n * col_blks * sizeof(Tile), hipMemcpyHostToDevice));
        }
        return m;
    }

    template<int N> void dot_proj(const Device::Matrix &w, Buffer<float> &dest, int blocks, int width, int out_rows) {
        dim3 grid(out_rows / 16, (width + N - 1) / N);
        if constexpr (N == 8) {
            dim3 adjacent(grid.y, grid.x);
            glimmer_dot<N><<<adjacent, 128, 0, stream.get()>>>(w->data(), packed.data(), dest.data(), blocks, width, grid.x * 16);
        } else {
            glimmer_dot<N><<<grid, 128, 0, stream.get()>>>(w->data(), packed.data(), dest.data(), blocks, width);
        }
    }

    void mul_decode(const Device::Matrix &w, Buffer<float> &dest, int cols, int width, int out_rows) {
        const int blocks = cols / 256;
        if (width == 1) dot_proj<1>(w, dest, blocks, width, out_rows);
        else if (width == 2) dot_proj<2>(w, dest, blocks, width, out_rows);
        else if (width <= 4) dot_proj<4>(w, dest, blocks, width, out_rows);
        else if (width == 5) dot_proj<5>(w, dest, blocks, width, out_rows);
        else if (width == 9) dot_proj<9>(w, dest, blocks, width, out_rows);
        else dot_proj<8>(w, dest, blocks, width, out_rows);
    }

    void mul_prefill_half(const Device::Matrix &w, Buffer<float> &dest, int cols, int width, int out_rows) {
        muse::project_half(stream.get(), out_rows / 16, w->data(), half_strips.data(), dest.data(), cols / 256, width);
    }
};

// 2-GPU TP=2 Target with a rank-0 Draft companion.
class TpTarget {
public:
    std::unique_ptr<TpRank> r[2];
    Prefix prefix;
    volatile uint32_t *flags = nullptr;
    uint32_t barrier_seq = 0;
    struct FreeHost { void operator()(float *p) const { hip::cleanup(hipHostFree(p)); } };
    std::unique_ptr<float, FreeHost> staging;
    struct PinnedCtrl {
        int pos;
        uint32_t base;
        int tokens[block_size];
        int failed[2];
    };
    PinnedCtrl *h_ctrl = nullptr;
    int last_width = 0;

    // Draft-compatible Device on rank 0 (minimal KV, shares rank 0 taps and full output matrix).
    // Instead of a separate Device, TpDraft talks directly to TpTarget!
    Device::Matrix full_output_r0; // full 202048-row output on rank 0 for DFlash2 draft

    TpTarget(const char *path, Source &src) {
        int can01 = 0, can10 = 0;
        check(hipDeviceCanAccessPeer(&can01, 0, 1));
        check(hipDeviceCanAccessPeer(&can10, 1, 0));
        require(can01 && can10, "Glimmer TP=2 requires bidirectional P2P");
        check(hipSetDevice(0));
        check(hipDeviceEnablePeerAccess(1, 0));
        check(hipSetDevice(1));
        check(hipDeviceEnablePeerAccess(0, 0));
        check(hipSetDevice(0));

        uint32_t *f = nullptr;
        check(hipHostMalloc(&f, 64, hipHostMallocCoherent | hipHostMallocMapped));
        std::memset(f, 0, 64);
        flags = f;

        float *stg = nullptr;
        check(hipHostMalloc(&stg, output_rows * vocab * sizeof(float), hipHostMallocPortable));
        staging.reset(stg);
        check(hipHostMalloc(&h_ctrl, sizeof(PinnedCtrl), hipHostMallocPortable));

        // Parse entire directory upfront (< 1 ms) and mmap file once for zero-copy parallel load.
        MappedGGUF mm(path, src.file_bytes());
        struct LayerOffs {
            size_t pre, qn, kn, post, pre_ff, post_ff;
            size_t q, k, v, gate, o, ff_gate, up, down;
        };
        const size_t emb_off = src.locate("token_embd", size_t(vocab) * (hidden / 256) * sizeof(Q4)).first;
        std::vector<LayerOffs> lo(52);
        for (int i = 0; i < 52; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            lo[i] = {
                src.locate(p + "attn_norm", hidden * sizeof(float)).first,
                src.locate(p + "attn_q_norm", dim * sizeof(float)).first,
                src.locate(p + "attn_k_norm", dim * sizeof(float)).first,
                src.locate(p + "post_attention_norm", hidden * sizeof(float)).first,
                src.locate(p + "ffn_norm", hidden * sizeof(float)).first,
                src.locate(p + "post_ffw_norm", hidden * sizeof(float)).first,
                src.locate(p + "attn_q", size_t(heads) * dim * (hidden / 256) * sizeof(Q4)).first,
                src.locate(p + "attn_k", size_t(kv) * (hidden / 256) * sizeof(Q4)).first,
                src.locate(p + "attn_v", size_t(kv) * (hidden / 256) * sizeof(Q4)).first,
                src.locate(p + "attn_gate", size_t(heads) * dim * (hidden / 256) * sizeof(Q4)).first,
                src.locate(p + "attn_output", size_t(hidden) * (heads * dim / 256) * sizeof(Q4)).first,
                src.locate(p + "ffn_gate", size_t(ff) * (hidden / 256) * sizeof(Q4)).first,
                src.locate(p + "ffn_up", size_t(ff) * (hidden / 256) * sizeof(Q4)).first,
                src.locate(p + "ffn_down", size_t(hidden) * (ff / 256) * sizeof(Q4)).first,
            };
        }
        const size_t fn_off = src.locate("output_norm", hidden * sizeof(float)).first;
        const size_t out_off = src.locate("output", size_t(vocab) * (hidden / 256) * sizeof(Q4)).first;
        src.finish();

        // Compute RoPE table once in parallel (~30 ms).
        Row shared_rot(size_t(target_capacity) * dim);
        {
            const int nt = 8;
            std::vector<std::thread> rw;
            auto fill = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float theta = float(t);
                    for (int j = 0; j < dim; j += 2) {
                        shared_rot[size_t(t) * dim + j] = std::cos(theta);
                        shared_rot[size_t(t) * dim + j + 1] = std::sin(theta);
                        theta *= std::pow(500000.f, -2.f / dim);
                    }
                }
            };
            for (int t = 0; t < nt - 1; ++t) rw.emplace_back(fill, target_capacity * t / nt, target_capacity * (t + 1) / nt);
            fill(target_capacity * (nt - 1) / nt, target_capacity);
            for (auto &th : rw) th.join();
        }

        // Load Rank 0 and Rank 1 in parallel on two GPU-owner threads!
        std::exception_ptr err[2]{};
        auto load_rank = [&](int k) {
            try {
                r[k] = std::make_unique<TpRank>(k, shared_rot.data());
                TileUploader up(k, r[k]->stream.get(), 6);
                r[k]->lookup = up.upload_raw(mm.at<Q4>(emb_off), size_t(vocab) * (hidden / 256));
                r[k]->layers.reserve(52);
                for (int i = 0; i < 52; ++i) {
                    const auto &o = lo[i];
                    r[k]->layers.push_back({
                        up.upload_raw(mm.at<float>(o.pre), hidden),
                        up.upload_raw(mm.at<float>(o.qn), dim),
                        up.upload_raw(mm.at<float>(o.kn), dim),
                        up.upload_raw(mm.at<float>(o.post), hidden),
                        up.upload_raw(mm.at<float>(o.pre_ff), hidden),
                        up.upload_raw(mm.at<float>(o.post_ff), hidden),
                        up.upload_rows(mm.at<Q4>(o.q), hidden, k * tp_heads * dim, tp_heads * dim),
                        up.upload_rows(mm.at<Q4>(o.k), hidden, k * tp_kv, tp_kv),
                        up.upload_rows(mm.at<Q4>(o.v), hidden, k * tp_kv, tp_kv),
                        up.upload_rows(mm.at<Q4>(o.gate), hidden, k * tp_heads * dim, tp_heads * dim),
                        up.upload_cols(mm.at<Q4>(o.o), heads * dim, hidden, k * (tp_heads * dim / 256), tp_heads * dim / 256),
                        up.upload_rows(mm.at<Q4>(o.ff_gate), hidden, k * tp_ff, tp_ff),
                        up.upload_rows(mm.at<Q4>(o.up), hidden, k * tp_ff, tp_ff),
                        up.upload_cols(mm.at<Q4>(o.down), ff, hidden, k * (tp_ff / 256), tp_ff / 256),
                    });
                }
                r[k]->final_norm = up.upload_raw(mm.at<float>(fn_off), hidden);
                if (k == 0) full_output_r0 = up.upload_rows(mm.at<Q4>(out_off), hidden, 0, vocab);
                else r[1]->output_shard = up.upload_rows(mm.at<Q4>(out_off), hidden, tp_vocab0, tp_vocab1);
                up.finish();
            } catch (...) {
                err[k] = std::current_exception();
            }
        };
        std::thread t1(load_rank, 1);
        load_rank(0);
        t1.join();
        if (err[0]) std::rethrow_exception(err[0]);
        if (err[1]) std::rethrow_exception(err[1]);
        check(hipSetDevice(0));
    }

    ~TpTarget() {
        if (flags) hip::cleanup(hipHostFree(const_cast<uint32_t *>(flags)));
        if (h_ctrl) hip::cleanup(hipHostFree(h_ctrl));
    }

    void reset() { prefix.reset(); }
    void rewind(int n) { prefix.rewind(n); }
    int size() const { return prefix.size(); }
    void commit(int n) { prefix.commit(n); }

    template<class Inspect>
    Row project(const std::vector<int> &tokens, Inspect, Projection projection = Projection::all) {
        const int width = int(tokens.size());
        prefix.begin(width, target_capacity);
        const int pos = prefix.size();
        last_width = width;
        require(forward_shape(width, target_capacity, projection, 52), "Glimmer TP forward width");

        TokenRows batch{};
        for (int i = 0; i < width; ++i) {
            require(tokens[i] >= 0 && tokens[i] < vocab, "Glimmer token");
            batch.id[i] = tokens[i];
        }

        const bool half_prefill = (width == 4 * block_size || width == prefill_rows);
        const bool fused_decode = (!wide_prompt(width) && width < block_size);

        // Fast HIP Graph path for common decode widths (1, 5, 8) when global_chunks <= 128 (<= 32K context).
        const int g_chunks = (pos + width + flash_chunk - 1) / flash_chunk;
        const int s_chunks = (std::min(pos + width, window + 15) + flash_chunk - 1) / flash_chunk;
        const int gslot = (width == 1) ? 0 : (width == 5) ? 1 : (width == 8) ? 2 : -1;
        if (gslot >= 0 && g_chunks <= dim && (projection == Projection::leaders || projection == Projection::shortlist)) {
            const int attn_stride = flash_stride(target_capacity, width);
            for (int k = 0; k < 2; ++k) {
                auto &dg = r[k]->graph[gslot];
                if (!dg.exec || dg.g_chunks != g_chunks || dg.s_chunks != s_chunks || dg.proj != projection) {
                    dg.clear();
                    check(hipSetDevice(k));
                    auto s = r[k]->stream.get();
                    const int peer = 1 - k;
                    hipGraph_t g_cap{};
                    check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
                    check(hipMemsetAsync(r[k]->error.data(), 0, sizeof(int), s));
                    lookup_rows_dev<<<dim3(hidden / 256, width), 256, 0, s>>>(r[k]->lookup->data(), r[k]->x.data(), r[k]->d_tokens.data());
                    norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), nullptr, r[k]->x.data(), hidden, 1e-5f, false);
                    uint32_t bk = 0;
                    for (int i = 0; i < 52; ++i) {
                        const bool sliding = i % 4 != 3;
                        const int kv_base = cache_rows(i, target_capacity) * tp_kv;
                        const auto &l = r[k]->layers[i];
                        if (k == 0) {
                            for (int j = 0; j < tap_count; ++j)
                                if (i == tap_layers[j])
                                    check(hipMemcpy2DAsync(r[0]->taps.data() + j * hidden, tap_count * hidden * 4,
                                                           r[0]->x.data(), hidden * 4, hidden * 4, width,
                                                           hipMemcpyDeviceToDevice, s));
                        }
                        norm_pack_hidden<<<width, 256, 0, s>>>(r[k]->x.data(), nullptr, nullptr, l.pre->data(),
                                                               r[k]->packed.data(), r[k]->error.data());
                        if (width == 1)
                            qkvg_tp<1><<<2 * (tp_q_tiles + tp_kv_tiles), 128, 0, s>>>(
                                {l.q->data(), r[k]->q.data()}, {l.k->data(), r[k]->k.data()},
                                {l.v->data(), r[k]->v.data()}, {l.gate->data(), r[k]->gate.data()}, r[k]->packed.data());
                        else if (width == 5)
                            qkvg_tp<5><<<2 * (tp_q_tiles + tp_kv_tiles), 128, 0, s>>>(
                                {l.q->data(), r[k]->q.data()}, {l.k->data(), r[k]->k.data()},
                                {l.v->data(), r[k]->v.data()}, {l.gate->data(), r[k]->gate.data()}, r[k]->packed.data());
                        else
                            qkvg_tp<8><<<dim3(1, 2 * (tp_q_tiles + tp_kv_tiles)), 128, 0, s>>>(
                                {l.q->data(), r[k]->q.data()}, {l.k->data(), r[k]->k.data()},
                                {l.v->data(), r[k]->v.data()}, {l.gate->data(), r[k]->gate.data()}, r[k]->packed.data());
                        qk_norm_rope_store_kv_tp_dyn<<<dim3(tp_heads + 1, width), dim, 0, s>>>(
                            r[k]->q.data(), r[k]->k.data(), r[k]->v.data(), l.qnorm->data(), l.knorm->data(),
                            r[k]->rotation.data(), r[k]->keys.data() + kv_base, r[k]->vals.data() + kv_base,
                            r[k]->d_pos.data(), sliding, r[k]->error.data());
                        const int ch = sliding ? s_chunks : g_chunks;
                        flash_tiles_tp_dyn<<<dim3(width, ch, 1), 32, 0, s>>>(
                            r[k]->q.data(), r[k]->keys.data() + kv_base, r[k]->vals.data() + kv_base,
                            r[k]->attention.data(), r[k]->d_pos.data(), width, attn_stride, sliding);
                        flash_merge_tp_dyn<<<dim3(tp_heads, width), dim, 0, s>>>(
                            r[k]->attention.data(), r[k]->context.data(), r[k]->d_pos.data(), width, attn_stride, sliding);
                        apply_gate_quantize<<<width * (tp_heads * dim / 256), 32, 0, s>>>(
                            r[k]->context.data(), r[k]->gate.data(), r[k]->powers.data(), r[k]->packed.data(), r[k]->error.data());
                        r[k]->mul_decode(l.o, r[k]->branch_a, tp_heads * dim, width, hidden);
                        p2p_barrier2_graph<<<1, 1, 0, s>>>(flags, k, r[k]->d_bar_base.data(), ++bk);
                        p2p_sum2_post_norm_res_pre_norm_pack<<<width, 256, 0, s>>>(
                            r[k]->x.data(), r[k]->branch_a.data(), r[peer]->branch_a.data(),
                            l.post->data(), l.pre_ff->data(), r[k]->packed.data(), r[k]->error.data());
                        if (width == 1)
                            ff_gate_up_tp<1><<<2 * tp_ff_tiles, 128, 0, s>>>(
                                {l.ff_gate->data(), r[k]->g.data()}, {l.up->data(), r[k]->up.data()}, r[k]->packed.data());
                        else if (width == 5)
                            ff_gate_up_tp<5><<<2 * tp_ff_tiles, 128, 0, s>>>(
                                {l.ff_gate->data(), r[k]->g.data()}, {l.up->data(), r[k]->up.data()}, r[k]->packed.data());
                        else
                            ff_gate_up_tp<8><<<dim3(1, 2 * tp_ff_tiles), 128, 0, s>>>(
                                {l.ff_gate->data(), r[k]->g.data()}, {l.up->data(), r[k]->up.data()}, r[k]->packed.data());
                        activate_quantize<<<width * (tp_ff / 256), 32, 0, s>>>(
                            r[k]->g.data(), r[k]->up.data(), r[k]->packed.data(), r[k]->error.data());
                        r[k]->mul_decode(l.down, r[k]->branch_b, tp_ff, width, hidden);
                        p2p_barrier2_graph<<<1, 1, 0, s>>>(flags, k, r[k]->d_bar_base.data(), ++bk);
                        p2p_sum2_post_norm_res<<<width, 256, 0, s>>>(
                            r[k]->x.data(), r[k]->branch_b.data(), r[peer]->branch_b.data(), l.post_ff->data());
                    }
                    p2p_barrier2_graph<<<1, 1, 0, s>>>(flags, k, r[k]->d_bar_base.data(), ++bk);
                    norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), r[k]->final_norm->data(),
                                                    r[k]->work.data(), hidden, 1e-5f, false);
                    quantize<<<width * (hidden / 256), 32, 0, s>>>(r[k]->work.data(), r[k]->packed.data(), r[k]->error.data());
                    const Device::Matrix &out_m = (k == 0) ? full_output_r0 : r[1]->output_shard;
                    r[k]->mul_decode(out_m, r[k]->output, hidden, width, r[k]->v_cnt);
                    if (projection == Projection::leaders)
                        leader_tiles_tp<<<dim3(r[k]->t_cnt, width), 32, 0, s>>>(
                            r[k]->output.data(), r[k]->work.data(), r[k]->error.data(),
                            r[k]->v_cnt, r[k]->v_off, r[k]->t_cnt);
                    else
                        sample_tiles_tp<<<dim3(r[k]->t_cnt, width), 32, 0, s>>>(
                            r[k]->output.data(), r[k]->work.data(), r[k]->error.data(),
                            r[k]->v_cnt, r[k]->v_off, r[k]->t_cnt);
                    check(hipStreamEndCapture(s, &g_cap));
                    check(hipGraphInstantiate(&dg.exec, g_cap, nullptr, nullptr, 0));
                    check(hipGraphDestroy(g_cap));
                    dg.width = width;
                    dg.g_chunks = g_chunks;
                    dg.s_chunks = s_chunks;
                    dg.proj = projection;
                }
            }
            h_ctrl->pos = pos;
            h_ctrl->base = barrier_seq;
            std::memcpy(h_ctrl->tokens, batch.id, size_t(width) * sizeof(int));
            h_ctrl->failed[0] = h_ctrl->failed[1] = 0;
            barrier_seq += 105; // 52 * 2 + 1 barriers
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                auto s = r[k]->stream.get();
                check(hipMemcpyAsync(r[k]->d_pos.data(), &h_ctrl->pos, sizeof(int), hipMemcpyHostToDevice, s));
                check(hipMemcpyAsync(r[k]->d_tokens.data(), h_ctrl->tokens, size_t(width) * sizeof(int), hipMemcpyHostToDevice, s));
                check(hipMemcpyAsync(r[k]->d_bar_base.data(), &h_ctrl->base, sizeof(uint32_t), hipMemcpyHostToDevice, s));
                check(hipGraphLaunch(r[k]->graph[gslot].exec, s));
            }
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                auto s = r[k]->stream.get();
                if (projection == Projection::leaders) {
                    const int per_row = r[k]->t_cnt * 3;
                    for (int t = 0; t < width; ++t) {
                        const int dst_off = t * leader_count * 3 + (k == 0 ? 0 : tp_leaders0 * 3);
                        check(hipMemcpyAsync(staging.get() + dst_off, r[k]->work.data() + t * per_row,
                                             per_row * sizeof(float), hipMemcpyDeviceToHost, s));
                    }
                } else {
                    const int per_row = r[k]->t_cnt * 7;
                    for (int t = 0; t < width; ++t) {
                        const int dst_off = t * sample_stride + (k == 0 ? 0 : tp_leaders0 * 7);
                        check(hipMemcpyAsync(staging.get() + dst_off, r[k]->work.data() + t * per_row,
                                             per_row * sizeof(float), hipMemcpyDeviceToHost, s));
                    }
                }
                check(hipMemcpyAsync(&h_ctrl->failed[k], r[k]->error.data(), sizeof(int), hipMemcpyDeviceToHost, s));
            }
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                r[k]->stream.sync();
            }
            check(hipSetDevice(0));
            require(!h_ctrl->failed[0] && !h_ctrl->failed[1], "nonfinite Glimmer TP graph activation or scale");
            const size_t total = (projection == Projection::leaders) ? size_t(width) * leader_count * 3
                                                                     : size_t(width) * sample_stride;
            return Row(staging.get(), staging.get() + total);
        }

        for (int k = 0; k < 2; ++k) {
            check(hipSetDevice(k));
            auto s = r[k]->stream.get();
            check(hipMemsetAsync(r[k]->error.data(), 0, sizeof(int), s));
            lookup_rows<<<dim3(hidden / 256, width), 256, 0, s>>>(r[k]->lookup->data(), r[k]->x.data(), batch);
            norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), nullptr, r[k]->x.data(), hidden, 1e-5f, false);
        }

        for (int i = 0; i < 52; ++i) {
            const bool sliding = i % 4 != 3;
            const int kv_base = cache_rows(i, target_capacity) * tp_kv;
            const int attn_rows = flash_rows(width, target_capacity);
            const int attn_stride = flash_stride(target_capacity, width);

            // Tap capture on rank 0
            for (int j = 0; j < tap_count; ++j) {
                if (i == tap_layers[j]) {
                    check(hipSetDevice(0));
                    check(hipMemcpy2DAsync(r[0]->taps.data() + j * hidden, tap_count * hidden * 4,
                                           r[0]->x.data(), hidden * 4, hidden * 4, width,
                                           hipMemcpyDeviceToDevice, r[0]->stream.get()));
                }
            }

            // 1. Attention sublayer on both ranks
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                auto s = r[k]->stream.get();
                const auto &l = r[k]->layers[i];
                if (fused_decode) {
                    norm_pack_hidden<<<width, 256, 0, s>>>(r[k]->x.data(), nullptr, nullptr, l.pre->data(),
                                                           r[k]->packed.data(), r[k]->error.data());
                    if (width == 1)
                        qkvg_tp<1><<<2 * (tp_q_tiles + tp_kv_tiles), 128, 0, s>>>(
                            {l.q->data(), r[k]->q.data()}, {l.k->data(), r[k]->k.data()},
                            {l.v->data(), r[k]->v.data()}, {l.gate->data(), r[k]->gate.data()}, r[k]->packed.data());
                    else if (width == 5)
                        qkvg_tp<5><<<2 * (tp_q_tiles + tp_kv_tiles), 128, 0, s>>>(
                            {l.q->data(), r[k]->q.data()}, {l.k->data(), r[k]->k.data()},
                            {l.v->data(), r[k]->v.data()}, {l.gate->data(), r[k]->gate.data()}, r[k]->packed.data());
                    else if (width == 8)
                        qkvg_tp<8><<<dim3(1, 2 * (tp_q_tiles + tp_kv_tiles)), 128, 0, s>>>(
                            {l.q->data(), r[k]->q.data()}, {l.k->data(), r[k]->k.data()},
                            {l.v->data(), r[k]->v.data()}, {l.gate->data(), r[k]->gate.data()}, r[k]->packed.data());
                    else {
                        r[k]->mul_decode(l.q, r[k]->q, hidden, width, tp_heads * dim);
                        r[k]->mul_decode(l.k, r[k]->k, hidden, width, tp_kv);
                        r[k]->mul_decode(l.v, r[k]->v, hidden, width, tp_kv);
                        r[k]->mul_decode(l.gate, r[k]->gate, hidden, width, tp_heads * dim);
                    }
                } else if (half_prefill) {
                    norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), l.pre->data(), r[k]->work.data(), hidden, 1e-5f, false);
                    muse::pack_half(s, r[k]->work.data(), r[k]->half_strips.data(), hidden / 256, width, r[k]->error.data());
                    r[k]->mul_prefill_half(l.q, r[k]->q, hidden, width, tp_heads * dim);
                    r[k]->mul_prefill_half(l.k, r[k]->k, hidden, width, tp_kv);
                    r[k]->mul_prefill_half(l.v, r[k]->v, hidden, width, tp_kv);
                    r[k]->mul_prefill_half(l.gate, r[k]->gate, hidden, width, tp_heads * dim);
                } else {
                    norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), l.pre->data(), r[k]->work.data(), hidden, 1e-5f, false);
                    quantize<<<width * (hidden / 256), 32, 0, s>>>(r[k]->work.data(), r[k]->packed.data(), r[k]->error.data());
                    r[k]->mul_decode(l.q, r[k]->q, hidden, width, tp_heads * dim);
                    r[k]->mul_decode(l.k, r[k]->k, hidden, width, tp_kv);
                    r[k]->mul_decode(l.v, r[k]->v, hidden, width, tp_kv);
                    r[k]->mul_decode(l.gate, r[k]->gate, hidden, width, tp_heads * dim);
                }
                qk_norm_rope_store_kv_tp<<<dim3(tp_heads + 1, width), dim, 0, s>>>(
                    r[k]->q.data(), r[k]->k.data(), r[k]->v.data(), l.qnorm->data(), l.knorm->data(),
                    r[k]->rotation.data() + pos * dim, r[k]->keys.data() + kv_base, r[k]->vals.data() + kv_base,
                    pos, sliding, r[k]->error.data());
                for (int at = 0; at < width; at += attn_rows) {
                    const int off = at * tp_heads * dim;
                    flash_attention_tp(r[k]->q.data() + off, r[k]->keys.data() + kv_base, r[k]->vals.data() + kv_base,
                                       r[k]->attention.data(), r[k]->context.data() + off,
                                       {pos + at, attn_rows, attn_stride, 1, sliding, true}, s);
                }
                if (half_prefill) {
                    muse::apply_gate_pack_half(s, r[k]->context.data(), r[k]->gate.data(), r[k]->powers.data(),
                                               r[k]->half_strips.data(), tp_heads * dim / 256, width, r[k]->error.data());
                    r[k]->mul_prefill_half(l.o, r[k]->branch_a, tp_heads * dim, width, hidden);
                } else {
                    apply_gate_quantize<<<width * (tp_heads * dim / 256), 32, 0, s>>>(
                        r[k]->context.data(), r[k]->gate.data(), r[k]->powers.data(), r[k]->packed.data(), r[k]->error.data());
                    r[k]->mul_decode(l.o, r[k]->branch_a, tp_heads * dim, width, hidden);
                }
            }

            // 2. All-Reduce #1 + Post-Attn Norm + Pre-FFN Norm + FFN
            if (half_prefill) {
                const int blks = width * (hidden / 32);
                for (int k = 0; k < 2; ++k) {
                    check(hipSetDevice(k));
                    auto s = r[k]->stream.get();
                    if (i > 0) check(hipStreamWaitEvent(s, r[1 - k]->ev_done_a, 0));
                    f32_to_q8_comm<<<blks, 32, 0, s>>>(r[k]->branch_a.data(), r[k]->comm_send_a.data());
                    check(hipEventRecord(r[k]->ev_ready, s));
                }
                for (int k = 0; k < 2; ++k) {
                    check(hipSetDevice(k));
                    auto s = r[k]->stream.get();
                    const int peer = 1 - k;
                    check(hipStreamWaitEvent(s, r[peer]->ev_ready, 0));
                    check(hipMemcpyPeerAsync(r[k]->comm_recv.data(), k, r[peer]->comm_send_a.data(), peer,
                                             size_t(blks) * sizeof(Q8Comm), s));
                    check(hipEventRecord(r[k]->ev_done_a, s));
                    const auto &l = r[k]->layers[i];
                    sum_f32_q8_post_norm_res<<<width, 256, 0, s>>>(
                        r[k]->x.data(), r[k]->branch_a.data(), r[k]->comm_recv.data(), l.post->data());
                    norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), l.pre_ff->data(), r[k]->work.data(), hidden, 1e-5f, false);
                    muse::pack_half(s, r[k]->work.data(), r[k]->half_strips.data(), hidden / 256, width, r[k]->error.data());
                    r[k]->mul_prefill_half(l.ff_gate, r[k]->g, hidden, width, tp_ff);
                    r[k]->mul_prefill_half(l.up, r[k]->up, hidden, width, tp_ff);
                    muse::activate_pack_half(s, r[k]->g.data(), r[k]->up.data(), r[k]->half_strips.data(),
                                             tp_ff / 256, width, r[k]->error.data());
                    r[k]->mul_prefill_half(l.down, r[k]->branch_b, tp_ff, width, hidden);
                }
            } else {
                ++barrier_seq;
                for (int k = 0; k < 2; ++k) {
                    check(hipSetDevice(k));
                    auto s = r[k]->stream.get();
                    const auto &l = r[k]->layers[i];
                    const int peer = 1 - k;
                    p2p_barrier2<<<1, 1, 0, s>>>(flags, k, barrier_seq);
                    if (fused_decode) {
                        p2p_sum2_post_norm_res_pre_norm_pack<<<width, 256, 0, s>>>(
                            r[k]->x.data(), r[k]->branch_a.data(), r[peer]->branch_a.data(),
                            l.post->data(), l.pre_ff->data(), r[k]->packed.data(), r[k]->error.data());
                        if (width == 1)
                            ff_gate_up_tp<1><<<2 * tp_ff_tiles, 128, 0, s>>>(
                                {l.ff_gate->data(), r[k]->g.data()}, {l.up->data(), r[k]->up.data()}, r[k]->packed.data());
                        else if (width == 5)
                            ff_gate_up_tp<5><<<2 * tp_ff_tiles, 128, 0, s>>>(
                                {l.ff_gate->data(), r[k]->g.data()}, {l.up->data(), r[k]->up.data()}, r[k]->packed.data());
                        else if (width == 8)
                            ff_gate_up_tp<8><<<dim3(1, 2 * tp_ff_tiles), 128, 0, s>>>(
                                {l.ff_gate->data(), r[k]->g.data()}, {l.up->data(), r[k]->up.data()}, r[k]->packed.data());
                        else {
                            r[k]->mul_decode(l.ff_gate, r[k]->g, hidden, width, tp_ff);
                            r[k]->mul_decode(l.up, r[k]->up, hidden, width, tp_ff);
                        }
                        activate_quantize<<<width * (tp_ff / 256), 32, 0, s>>>(
                            r[k]->g.data(), r[k]->up.data(), r[k]->packed.data(), r[k]->error.data());
                        r[k]->mul_decode(l.down, r[k]->branch_b, tp_ff, width, hidden);
                    } else {
                        p2p_sum2_post_norm_res<<<width, 256, 0, s>>>(
                            r[k]->x.data(), r[k]->branch_a.data(), r[peer]->branch_a.data(), l.post->data());
                        norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), l.pre_ff->data(), r[k]->work.data(), hidden, 1e-5f, false);
                        quantize<<<width * (hidden / 256), 32, 0, s>>>(r[k]->work.data(), r[k]->packed.data(), r[k]->error.data());
                        r[k]->mul_decode(l.ff_gate, r[k]->g, hidden, width, tp_ff);
                        r[k]->mul_decode(l.up, r[k]->up, hidden, width, tp_ff);
                        activate_quantize<<<width * (tp_ff / 256), 32, 0, s>>>(
                            r[k]->g.data(), r[k]->up.data(), r[k]->packed.data(), r[k]->error.data());
                        r[k]->mul_decode(l.down, r[k]->branch_b, tp_ff, width, hidden);
                    }
                }
            }

            // 3. All-Reduce #2 + Post-FFN Norm + Residual
            if (half_prefill) {
                const int blks = width * (hidden / 32);
                for (int k = 0; k < 2; ++k) {
                    check(hipSetDevice(k));
                    auto s = r[k]->stream.get();
                    if (i > 0) check(hipStreamWaitEvent(s, r[1 - k]->ev_done_b, 0));
                    f32_to_q8_comm<<<blks, 32, 0, s>>>(r[k]->branch_b.data(), r[k]->comm_send_b.data());
                    check(hipEventRecord(r[k]->ev_ready, s));
                }
                for (int k = 0; k < 2; ++k) {
                    check(hipSetDevice(k));
                    auto s = r[k]->stream.get();
                    const int peer = 1 - k;
                    check(hipStreamWaitEvent(s, r[peer]->ev_ready, 0));
                    check(hipMemcpyPeerAsync(r[k]->comm_recv.data(), k, r[peer]->comm_send_b.data(), peer,
                                             size_t(blks) * sizeof(Q8Comm), s));
                    check(hipEventRecord(r[k]->ev_done_b, s));
                    const auto &l = r[k]->layers[i];
                    sum_f32_q8_post_norm_res<<<width, 256, 0, s>>>(
                        r[k]->x.data(), r[k]->branch_b.data(), r[k]->comm_recv.data(), l.post_ff->data());
                }
            } else {
                ++barrier_seq;
                for (int k = 0; k < 2; ++k) {
                    check(hipSetDevice(k));
                    auto s = r[k]->stream.get();
                    const auto &l = r[k]->layers[i];
                    const int peer = 1 - k;
                    p2p_barrier2<<<1, 1, 0, s>>>(flags, k, barrier_seq);
                    p2p_sum2_post_norm_res<<<width, 256, 0, s>>>(
                        r[k]->x.data(), r[k]->branch_b.data(), r[peer]->branch_b.data(), l.post_ff->data());
                }
            }
        }

        // Final barrier so both ranks finish reading branch_b before any next call can overwrite it.
        ++barrier_seq;
        for (int k = 0; k < 2; ++k) {
            check(hipSetDevice(k));
            p2p_barrier2<<<1, 1, 0, r[k]->stream.get()>>>(flags, k, barrier_seq);
        }

        Row y;
        int failed[2] = {0, 0};
        if (projection != Projection::none) {
            const int head_w = (projection == Projection::last) ? 1 : width;
            const int row_off = width - head_w;
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                auto s = r[k]->stream.get();
                norm_rows<<<head_w, 256, 0, s>>>(r[k]->x.data() + row_off * hidden, r[k]->final_norm->data(),
                                                 r[k]->work.data(), hidden, 1e-5f, false);
                quantize<<<head_w * (hidden / 256), 32, 0, s>>>(r[k]->work.data(), r[k]->packed.data(), r[k]->error.data());
                const Device::Matrix &out_m = (k == 0) ? full_output_r0 : r[1]->output_shard;
                r[k]->mul_decode(out_m, r[k]->output, hidden, head_w, r[k]->v_cnt);
                if (projection == Projection::leaders) {
                    leader_tiles_tp<<<dim3(r[k]->t_cnt, head_w), 32, 0, s>>>(
                        r[k]->output.data(), r[k]->work.data(), r[k]->error.data(),
                        r[k]->v_cnt, r[k]->v_off, r[k]->t_cnt);
                    const int per_row = r[k]->t_cnt * 3;
                    for (int t = 0; t < head_w; ++t) {
                        const int dst_off = t * leader_count * 3 + (k == 0 ? 0 : tp_leaders0 * 3);
                        check(hipMemcpyAsync(staging.get() + dst_off, r[k]->work.data() + t * per_row,
                                             per_row * sizeof(float), hipMemcpyDeviceToHost, s));
                    }
                } else if (projection == Projection::shortlist) {
                    sample_tiles_tp<<<dim3(r[k]->t_cnt, head_w), 32, 0, s>>>(
                        r[k]->output.data(), r[k]->work.data(), r[k]->error.data(),
                        r[k]->v_cnt, r[k]->v_off, r[k]->t_cnt);
                    const int per_row = r[k]->t_cnt * 7;
                    for (int t = 0; t < head_w; ++t) {
                        const int dst_off = t * sample_stride + (k == 0 ? 0 : tp_leaders0 * 7);
                        check(hipMemcpyAsync(staging.get() + dst_off, r[k]->work.data() + t * per_row,
                                             per_row * sizeof(float), hipMemcpyDeviceToHost, s));
                    }
                } else {
                    for (int t = 0; t < head_w; ++t) {
                        check(hipMemcpyAsync(staging.get() + t * vocab + r[k]->v_off,
                                             r[k]->output.data() + t * r[k]->v_cnt,
                                             r[k]->v_cnt * sizeof(float), hipMemcpyDeviceToHost, s));
                    }
                }
                check(hipMemcpyAsync(&failed[k], r[k]->error.data(), sizeof(int), hipMemcpyDeviceToHost, s));
            }
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                r[k]->stream.sync();
            }
            check(hipSetDevice(0));
            require(!failed[0] && !failed[1], "nonfinite Glimmer TP activation or scale");
            const size_t total = (projection == Projection::leaders) ? size_t(head_w) * leader_count * 3
                               : (projection == Projection::shortlist) ? size_t(head_w) * sample_stride
                               : size_t(head_w) * vocab;
            y.assign(staging.get(), staging.get() + total);
        } else {
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                check(hipMemcpyAsync(&failed[k], r[k]->error.data(), sizeof(int), hipMemcpyDeviceToHost, r[k]->stream.get()));
            }
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                r[k]->stream.sync();
            }
            check(hipSetDevice(0));
            require(!failed[0] && !failed[1], "nonfinite Glimmer TP activation or scale");
        }
        return y;
    }

    Row read_full_output_row(int i) {
        Row row(vocab);
        for (int k = 0; k < 2; ++k) {
            check(hipSetDevice(k));
            check(hipMemcpyAsync(row.data() + r[k]->v_off, r[k]->output.data() + i * r[k]->v_cnt,
                                 r[k]->v_cnt * sizeof(float), hipMemcpyDeviceToHost, r[k]->stream.get()));
        }
        for (int k = 0; k < 2; ++k) {
            check(hipSetDevice(k));
            r[k]->stream.sync();
        }
        check(hipSetDevice(0));
        return row;
    }

    int sample_row(const Row &records, int i, std::mt19937 &rng, swift::Sampling settings, int k) {
        require(i >= 0 && i < last_width && records.size() == size_t(last_width * sample_stride), "Glimmer TP sample row");
        const float *tiles = records.data() + i * sample_stride;
        int token;
        if (sample_candidates_tp(tiles, rng, settings, k, token)) return token;
        Row row = read_full_output_row(i);
        require(std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }), "nonfinite Glimmer TP projection");
        cap(row.data());
        return draw(row.data(), &rng, settings, k);
    }

    template<class Inspect>
    std::vector<int> greedy(const std::vector<int> &input, Inspect inspect) {
        auto records = project(input, inspect, Projection::leaders);
        std::vector<int> ids;
        if (greedy_winners(records.data(), input.size(), ids)) return ids;
        for (size_t i = 0; i < input.size(); ++i) {
            Row row = read_full_output_row(int(i));
            cap(row.data());
            ids.push_back(draw(row.data(), nullptr));
        }
        return ids;
    }
};

// Rank-0 DFlash2 Draft companion for TpTarget (zero changes to glimmer-production.hpp!).
class TpDraft {
    using Matrix = Device::Matrix;
    using Vector = Buffer<float>;
    using Gamma = Device::Gamma;
    struct Layer {
        Gamma pre, qn, kn, fn;
        Matrix q, k, v, o, gate, up, down;
        Gamma attn_base;
        std::unique_ptr<Buffer<uint16_t>> attn_proj;
        Gamma ffn_base;
        std::unique_ptr<Buffer<uint16_t>> ffn_proj;
    };
    TpTarget &target;
    TpRank &d; // rank 0
    std::unique_ptr<Buffer<uint16_t>> selector_gate;
    Selector selector;
    Matrix fc;
    Gamma enc, final_norm;
    std::vector<Layer> layers;
    static constexpr int B = prefill_rows;
    static constexpr int layer_stride = ring_size * draft_kv;
    Buffer<_Float16> keys, vals;
    // Draft-only scratch (full 32 heads / 19968 ff on rank 0 — small!).
    Vector q_buf, k_buf, v_buf, ctx_buf, attn_buf, g_buf, up_buf, out_buf, dyn, projected;
    Buffer<Activation> draft_packed;
    Buffer<DraftKey> tiles, merged;

    std::unique_ptr<Buffer<_Float16>> checkpoint;
    int saved_rows = 0;
    int encoded = 0;
    static constexpr size_t sliding_group_tp = cache_rows(3, target_capacity) * tp_kv;
    static constexpr size_t ring_elements = 2 * (2 * 13 * sliding_group_tp + 5 * ring_size * draft_kv);
    static_assert(ring_elements * sizeof(_Float16) == 139198464);

    struct HostCheckpoint {
        std::unique_ptr<_Float16[]> data;
        int rows = 0;
    };
    static constexpr int host_slots = (target_capacity - 1) / 4096;
    HostCheckpoint host[host_slots];

    void copy_rings(bool restore) {
        require(checkpoint && target.size() == encoded && encoded > 0 && encoded % prefill_rows == 0,
                "Glimmer TP ring checkpoint position");
        check(hipSetDevice(0));
        auto *saved = checkpoint->data();
        auto s0 = target.r[0]->stream.get();
        auto copy_rank = [&](int rk, _Float16 *live, size_t count) {
            if (rk == 0) {
                check(hipMemcpyAsync(restore ? live : saved, restore ? saved : live, count * sizeof(_Float16),
                                     hipMemcpyDeviceToDevice, s0));
            } else {
                check(hipMemcpyPeerAsync(restore ? live : saved, restore ? 1 : 0,
                                         restore ? saved : live, restore ? 0 : 1,
                                         count * sizeof(_Float16), s0));
            }
            saved += count;
        };
        for (int rk = 0; rk < 2; ++rk) {
            for (auto *buf : {&target.r[rk]->keys, &target.r[rk]->vals})
                for (int i = 0; i < 52; i += 4)
                    copy_rank(rk, buf->data() + cache_rows(i, target_capacity) * tp_kv, sliding_group_tp);
        }
        for (auto *buf : {&keys, &vals}) copy_rank(0, buf->data(), buf->size());
        if (restore) {
            target.r[0]->stream.sync();
        }
    }

    size_t spill_elements(int anchor) const {
        require(checkpoint && checkpoint->size() == ring_elements && anchor > 0 &&
                anchor < target_capacity && anchor % prefill_rows == 0, "Glimmer TP spill geometry");
        return ring_elements + 2 * 2 * (52 / 4) * size_t(anchor) * tp_kv;
    }

    void copy_spill(_Float16 *host_data, int anchor, bool restore) {
        check(hipSetDevice(0));
        auto s0 = target.r[0]->stream.get();
        check(hipMemcpyWithStream(restore ? checkpoint->data() : host_data,
                                  restore ? host_data : checkpoint->data(),
                                  ring_elements * sizeof(_Float16),
                                  restore ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, s0));
        host_data += ring_elements;
        for (int rk = 0; rk < 2; ++rk) {
            check(hipSetDevice(rk));
            auto sr = target.r[rk]->stream.get();
            for (auto *buf : {&target.r[rk]->keys, &target.r[rk]->vals})
                for (int i = 3; i < 52; i += 4) {
                    const size_t cnt = size_t(anchor) * tp_kv;
                    auto *dev = buf->data() + size_t(cache_rows(i, target_capacity)) * tp_kv;
                    check(hipMemcpyWithStream(restore ? dev : host_data, restore ? host_data : dev,
                                              cnt * sizeof(_Float16),
                                              restore ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, sr));
                    host_data += cnt;
                }
        }
        check(hipSetDevice(0));
    }

    void draft_mul(const Matrix &w, Vector &dest, int cols, int width, int out_rows) {
        const int blocks = cols / 256;
        auto s = d.stream.get();
        auto launch = [&](auto tag) {
            constexpr int N = decltype(tag)::value;
            dim3 grid(out_rows / 16, (width + N - 1) / N);
            if constexpr (N == 8) {
                dim3 adj(grid.y, grid.x);
                glimmer_dot<N><<<adj, 128, 0, s>>>(w->data(), draft_packed.data(), dest.data(), blocks, width, grid.x * 16);
            } else {
                glimmer_dot<N><<<grid, 128, 0, s>>>(w->data(), draft_packed.data(), dest.data(), blocks, width);
            }
        };
        if (width == 1) launch(std::integral_constant<int, 1>{});
        else if (width == 2) launch(std::integral_constant<int, 2>{});
        else if (width <= 4) launch(std::integral_constant<int, 4>{});
        else if (width == 5) launch(std::integral_constant<int, 5>{});
        else if (width == 9) launch(std::integral_constant<int, 9>{});
        else launch(std::integral_constant<int, 8>{});
    }

    void store(int i, int pos, int width) {
        const auto &l = layers[i];
        auto s = d.stream.get();
        draft_mul(l.k, k_buf, hidden, width, draft_kv);
        draft_mul(l.v, v_buf, hidden, width, draft_kv);
        norm_rows<<<width * (draft_kv / dim), 256, 0, s>>>(k_buf.data(), l.kn->data(), k_buf.data(), dim, 1e-5f, false);
        draft_rope<<<dim3(8, width), dim / 2, 0, s>>>(k_buf.data(), d.rotation.data() + pos * dim);
        const int off = i * layer_stride;
        store_kv<8><<<width, draft_kv, 0, s>>>(keys.data() + off, vals.data() + off, k_buf.data(), v_buf.data(),
                                               pos, true, d.error.data());
    }

    void inject() {
        check(hipSetDevice(0));
        const int keep = target.size() - encoded;
        require(keep > 0 && keep <= prefill_rows, "Glimmer TP draft prefix");
        auto s = d.stream.get();
        check(hipMemsetAsync(d.error.data(), 0, 4, s));
        quantize<<<keep * (features / 256), 32, 0, s>>>(d.taps.data(), draft_packed.data(), d.error.data());
        draft_mul(fc, d.work, features, keep, hidden);
        norm_rows<<<keep, 256, 0, s>>>(d.work.data(), enc->data(), d.work.data(), hidden, 1e-5f, false);
        quantize<<<keep * (hidden / 256), 32, 0, s>>>(d.work.data(), draft_packed.data(), d.error.data());
        for (int i = 0; i < 5; ++i) store(i, encoded, keep);
        encoded = target.size();
    }

public:
    TpDraft(TpTarget &t, const char *path, Source &src)
        : target(t), d(*t.r[0]), selector(src),
          keys(5 * layer_stride), vals(5 * layer_stride),
          q_buf(block_size * heads * dim), k_buf(B * draft_kv), v_buf(B * draft_kv),
          ctx_buf(block_size * heads * dim),
          attn_buf(block_size * heads * draft_flash_stride(target_capacity)),
          g_buf(block_size * ff), up_buf(block_size * ff),
          out_buf(block_size * vocab), dyn(block_size * coefficients), projected(block_size * rank),
          draft_packed(B * features / 256),
          tiles(block_size * 1024 * retained), merged(block_size * 32 * retained) {
        check(hipSetDevice(0));
        require(src.count == 5, "Glimmer TP draft geometry");
        for (auto *buf : {&keys, &vals})
            check(hipMemsetAsync(buf->data(), 0, buf->size() * sizeof(_Float16), d.stream.get()));
        MappedGGUF mm(path, src.file_bytes());
        TileUploader up(0, d.stream.get(), 8);
        auto proj = [&](const std::string &name, int rows = coefficients) {
            auto [off, _] = src.locate(name, size_t(rows) * hidden * sizeof(uint16_t));
            return up.upload_raw(mm.at<uint16_t>(off), size_t(rows) * hidden);
        };
        auto mat = [&](const std::string &name, int rows, int cols = hidden) {
            auto [off, _] = src.locate(name, size_t(rows) * (cols / 256) * sizeof(Q4));
            return up.upload_rows(mm.at<Q4>(off), cols, 0, rows);
        };
        auto gam = [&](const std::string &name, int sz = hidden) {
            auto [off, _] = src.locate(name, size_t(sz) * sizeof(float));
            return up.upload_raw(mm.at<float>(off), sz);
        };
        selector_gate = proj("selector_hidden", rank);
        fc = mat("fc", hidden, features);
        enc = gam("enc.output_norm", hidden);
        for (int i = 0; i < 5; ++i) {
            auto k = "blk." + std::to_string(i) + ".";
            layers.push_back({gam(k + "attn_norm"), gam(k + "attn_q_norm", dim), gam(k + "attn_k_norm", dim),
                gam(k + "ffn_norm"), mat(k + "attn_q", heads * dim), mat(k + "attn_k", draft_kv), mat(k + "attn_v", draft_kv),
                mat(k + "attn_output", hidden, heads * dim), mat(k + "ffn_gate", ff), mat(k + "ffn_up", ff),
                mat(k + "ffn_down", hidden, ff), gam(k + "attn_conv_base", 4 * hidden), proj(k + "attn_conv_proj"),
                gam(k + "ffn_conv_base", 4 * hidden), proj(k + "ffn_conv_proj")});
        }
        final_norm = gam("output_norm", hidden);
        src.finish();
        up.finish();
    }

    void allocate_rings() {
        check(hipSetDevice(0));
        checkpoint = std::make_unique<Buffer<_Float16>>(ring_elements);
    }
    void save_rings() { copy_rings(false); saved_rows = encoded; }
    void sync() {
        for (int k = 0; k < 2; ++k) { check(hipSetDevice(k)); target.r[k]->stream.sync(); }
        check(hipSetDevice(0));
    }
    void restore_rings() { require(saved_rows == encoded, "Glimmer TP ring checkpoint mismatch"); copy_rings(true); }

    struct Spill {
        std::unique_ptr<_Float16[]> data;
        size_t elements = 0;
        int rows = 0;
    };
    Spill spill(int anchor) {
        require(saved_rows == anchor, "Glimmer TP spill checkpoint mismatch");
        Spill slot;
        slot.elements = spill_elements(anchor);
        slot.data.reset(new _Float16[slot.elements]);
        copy_spill(slot.data.get(), anchor, false);
        sync();
        slot.rows = anchor;
        return slot;
    }
    void load_spill(const Spill &slot, int anchor) {
        require(slot.data && slot.rows == anchor && slot.elements == spill_elements(anchor), "Glimmer TP spill mismatch");
        Prefix p = target.prefix;
        p.restore(anchor);
        saved_rows = 0;
        copy_spill(slot.data.get(), anchor, true);
        sync();
        target.prefix = p;
        encoded = saved_rows = anchor;
        restore_rings();
        sync();
    }
    void save_host(int slot) {
        require(slot >= 0 && slot < host_slots, "Glimmer TP host checkpoint slot");
        auto &entry = host[slot];
        entry.rows = 0;
        if (!entry.data) entry.data.reset(new _Float16[ring_elements]);
        saved_rows = 0;
        save_rings();
        check(hipSetDevice(0));
        check(hipMemcpyWithStream(entry.data.get(), checkpoint->data(), ring_elements * sizeof(_Float16),
                                  hipMemcpyDeviceToHost, d.stream.get()));
        entry.rows = saved_rows;
    }
    void restore_host(int slot) {
        require(slot >= 0 && slot < host_slots, "Glimmer TP host checkpoint slot");
        const auto &entry = host[slot];
        require(entry.rows > 0 && entry.rows == encoded && target.size() == encoded, "Glimmer TP host checkpoint mismatch");
        saved_rows = 0;
        check(hipSetDevice(0));
        check(hipMemcpyWithStream(checkpoint->data(), entry.data.get(), ring_elements * sizeof(_Float16),
                                  hipMemcpyHostToDevice, d.stream.get()));
        saved_rows = entry.rows;
        restore_rings();
    }

    void reset() { encoded = 0; }
    void rewind(int n) { require(n >= 0 && n <= encoded, "Glimmer TP draft rewind"); encoded = n; }
    void skip_prefill() { encoded = target.size(); }
    void prefill() {
        inject();
        int failed = 0;
        d.error.read(d.stream, &failed, 1);
        require(!failed, "Glimmer TP draft prefill");
    }

    std::vector<int> propose(int anchor, int n) {
        require(n >= 2 && n <= block_size && target.size() <= target_capacity - n, "Glimmer TP draft width");
        inject();
        check(hipSetDevice(0));
        auto s = d.stream.get();
        TokenRows noise{};
        noise.id[0] = anchor;
        for (int i = 1; i < n; ++i) noise.id[i] = mask_token;
        lookup_rows<<<dim3(hidden / 256, n), 256, 0, s>>>(d.lookup->data(), d.x.data(), noise);
        for (int i = 0; i < 5; ++i) {
            const auto &l = layers[i];
            norm_rows<<<n, 256, 0, s>>>(d.x.data(), l.pre->data(), d.work.data(), hidden, 1e-5f, false);
            bf_tile<<<coefficients / 16, dim3(32, 8), 0, s>>>(l.attn_proj->data(), d.work.data(), dyn.data(), d.error.data(), n);
            mix<<<dim3(hidden / 256, n), 256, 0, s>>>(d.work.data(), l.attn_base->data(), dyn.data(), d.branch_a.data(), 0);
            quantize<<<n * (hidden / 256), 32, 0, s>>>(d.branch_a.data(), draft_packed.data(), d.error.data());
            draft_mul(l.q, q_buf, hidden, n, heads * dim);
            norm_rows<<<n * heads, 256, 0, s>>>(q_buf.data(), l.qn->data(), q_buf.data(), dim, 1e-5f, false);
            draft_rope<<<dim3(heads, n), dim / 2, 0, s>>>(q_buf.data(), d.rotation.data() + encoded * dim);
            store(i, encoded, n);
            const int off = i * layer_stride;
            Attention a{encoded, n, draft_flash_stride(target_capacity), 8, true, false};
            const int rows = ((encoded + 1) % 4 + n + 3) / 4;
            const int span = std::min(encoded + n, window + n - 1 + 15);
            const int chunks = (span + flash_chunk - 1) / flash_chunk;
            flash_tiles<8><<<dim3(rows, chunks, 8), 32, 0, s>>>(
                q_buf.data(), keys.data() + off, vals.data() + off, attn_buf.data(), a);
            flash_merge<<<dim3(heads, n), dim, 0, s>>>(attn_buf.data(), ctx_buf.data(), a);
            quantize<<<n * (heads * dim / 256), 32, 0, s>>>(ctx_buf.data(), draft_packed.data(), d.error.data());
            draft_mul(l.o, d.branch_a, heads * dim, n, hidden);
            mix<<<dim3(hidden / 256, n), 256, 0, s>>>(d.branch_a.data(), l.attn_base->data(), dyn.data(), d.work.data(), 1);
            add_branch<<<n * hidden / 256, 256, 0, s>>>(d.x.data(), d.work.data());
            norm_rows<<<n, 256, 0, s>>>(d.x.data(), l.fn->data(), d.work.data(), hidden, 1e-5f, false);
            bf_tile<<<coefficients / 16, dim3(32, 8), 0, s>>>(l.ffn_proj->data(), d.work.data(), dyn.data(), d.error.data(), n);
            mix<<<dim3(hidden / 256, n), 256, 0, s>>>(d.work.data(), l.ffn_base->data(), dyn.data(), d.branch_a.data(), 0);
            quantize<<<n * (hidden / 256), 32, 0, s>>>(d.branch_a.data(), draft_packed.data(), d.error.data());
            if (n == 5) ff_gate_up_dot<5><<<2 * ff_tiles, 128, 0, s>>>({l.gate->data(), g_buf.data()}, {l.up->data(), up_buf.data()}, draft_packed.data());
            else if (n == 8) ff_gate_up_dot<8><<<dim3(1, 2 * ff_tiles), 128, 0, s>>>({l.gate->data(), g_buf.data()}, {l.up->data(), up_buf.data()}, draft_packed.data());
            else {
                draft_mul(l.gate, g_buf, hidden, n, ff);
                draft_mul(l.up, up_buf, hidden, n, ff);
            }
            activate_quantize<<<n * (ff / 256), 32, 0, s>>>(g_buf.data(), up_buf.data(), draft_packed.data(), d.error.data());
            draft_mul(l.down, d.branch_a, ff, n, hidden);
            mix<<<dim3(hidden / 256, n), 256, 0, s>>>(d.branch_a.data(), l.ffn_base->data(), dyn.data(), d.work.data(), 1);
            add_branch<<<n * hidden / 256, 256, 0, s>>>(d.x.data(), d.work.data());
        }
        norm_rows<<<n, 256, 0, s>>>(d.x.data(), final_norm->data(), d.work.data(), hidden, 1e-5f, false);
        bf_tile<<<rank / 16, dim3(32, 8), 0, s>>>(selector_gate->data(), d.work.data(), projected.data(), d.error.data(), n);
        quantize<<<n * (hidden / 256), 32, 0, s>>>(d.work.data(), draft_packed.data(), d.error.data());
        draft_mul(target.full_output_r0, out_buf, hidden, n, vocab);
        draft_top<1024><<<dim3(1024, n), 32, 0, s>>>(out_buf.data(), tiles.data());
        draft_top<32><<<dim3(32, n), 32, 0, s>>>(tiles.data(), merged.data());
        draft_top<1><<<dim3(1, n), 32, 0, s>>>(merged.data(), tiles.data());
        DraftKey keys_h[block_size * retained];
        Row gate_h(n * rank);
        int failed = 0;
        check(hipMemcpyAsync(keys_h, tiles.data(), n * retained * sizeof(DraftKey), hipMemcpyDeviceToHost, s));
        check(hipMemcpyAsync(gate_h.data(), projected.data(), n * rank * sizeof(float), hipMemcpyDeviceToHost, s));
        check(hipMemcpyAsync(&failed, d.error.data(), sizeof(int), hipMemcpyDeviceToHost, s));
        d.stream.sync();
        require(!failed, "Glimmer TP draft values");
        DraftTop rows[block_size];
        if (unpack_top(keys_h, n, rows)) return selector.propose(anchor, n, rows, gate_h);
        Row logits(n * vocab);
        out_buf.read(d.stream, logits.data(), n * vocab);
        require(std::all_of(logits.begin(), logits.end(), [](float y) { return std::isfinite(y); }), "Glimmer TP draft logits");
        return selector.propose(anchor, logits, gate_h);
    }
};

} // namespace engine::glimmer
#endif
