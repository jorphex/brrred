#pragma once
#ifdef ENGINE_GLIMMER_LONG
#include "draft.cuh"
#include "lora.hpp"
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
        // Stage through pinned double-buffer so ROCr never tries KFD init_user_pages on PROT_READ mmap.
        const size_t total_bytes = count * sizeof(T);
        const size_t max_bytes = max_tiles * sizeof(Tile);
        const auto *src_b = reinterpret_cast<const uint8_t *>(src);
        auto *dst_b = reinterpret_cast<uint8_t *>(m->data());
        for (size_t off = 0; off < total_bytes; off += max_bytes) {
            const size_t n = std::min(max_bytes, total_bytes - off);
            const int slot = cur;
            cur ^= 1;
            check(hipEventSynchronize(ev[slot]));
            std::memcpy(buf[slot], src_b + off, n);
            check(hipMemcpyAsync(dst_b + off, buf[slot], n, hipMemcpyHostToDevice, stream));
            check(hipEventRecord(ev[slot], stream));
        }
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
constexpr size_t tp_slot_kv_elems = size_t(cache_rows(52, target_capacity)) * tp_kv;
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
    const int pos = d_pos[0], kv_slot = d_pos[1];
    const size_t slot_off = size_t(kv_slot) * tp_slot_kv_elems;
    keys += slot_off;
    vals += slot_off;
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
    const size_t slot_off = size_t(d_pos[1]) * tp_slot_kv_elems;
    keys += slot_off;
    vals += slot_off;
    Attention a{d_pos[0], width, stride, 1, sliding, true};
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

// Multi-wave shared-KV decode flash attention for full-attention layers (width=2..8):
// All `width` speculative tokens share 1 HBM load of each 16-key K/V tile via 8 KiB LDS (width x less KV BW!).
static __global__ void flash_tiles_tp_dyn_shared(const float *__restrict__ query, const _Float16 *__restrict__ keys,
                                                 const _Float16 *__restrict__ vals, float *__restrict__ scratch,
                                                 const int *__restrict__ d_pos, int width, int stride) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const size_t slot_off = size_t(d_pos[1]) * tp_slot_kv_elems;
    keys += slot_off;
    vals += slot_off;
    Attention a{d_pos[0], width, stride, 1, false, true};
    const int wave = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31);
    const int r = lane & 15, half = (lane >> 4) * 8;
    const int begin = int(blockIdx.y) * flash_chunk;
    const int end_max = a.end(width - 1);
    if (begin >= end_max) return;
    const int end = a.end(wave);
    const int head = wave * tp_heads + r;
    Half8 q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        Float8 x;
        __builtin_memcpy(&x, query + head * dim + k * 16 + half, sizeof(x));
        q[k] = __builtin_convertvector(x, Half8);
    }
    __shared__ Half8 tile_k[8][32], tile_v[8][32];
    Float8 acc[8]{};
    float peak = -INFINITY, sum = 0;
#pragma unroll 1
    for (int tile = begin; tile < min(end_max, begin + flash_chunk); tile += 16) {
        const int base = (tile / 16) * 16 * dim;
        for (int k = wave; k < 8; k += width) {
            __builtin_memcpy(&tile_k[k][lane], keys + base + k * 256 + half * 16 + r * 8, sizeof(Half8));
            __builtin_memcpy(&tile_v[k][lane], vals + base + (k * 16 + r) * 16 + half, sizeof(Half8));
        }
        __syncthreads();
        if (tile < end) {
            Float8 scores{};
#pragma unroll
            for (int k = 0; k < 8; ++k)
                scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tile_k[k][lane], q[k], scores);
            float next = peak;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int pos = tile + half + i;
                scores[i] = pos < end ? scores[i] * 0x1.6a09e6p-4f : -INFINITY;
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
                acc[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tile_v[k][lane], weights, acc[k] * scale);
        }
        __syncthreads();
    }
    if (begin < end) {
        sum += __shfl_xor(sum, 16, 32);
        float *record = scratch + head * a.stride + blockIdx.y * flash_record;
#pragma unroll
        for (int k = 0; k < 8; ++k) __builtin_memcpy(record + k * 16 + half, &acc[k], sizeof(Float8));
        if (!half) {
            record[dim] = peak;
            record[dim + 1] = sum;
        }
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

static __global__ void flash_merge_long_tp_dyn(const float *__restrict__ scratch, float *__restrict__ out,
                                               const int *__restrict__ d_pos, int width, int stride) {
    Attention a{*d_pos, width, stride, 1, false, true};
    const int t = blockIdx.y, head = t * tp_heads + blockIdx.x, j = threadIdx.x;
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

// Per-token multi-slot batched decode kernels (each token tok in 0..B-1 has its own slot and pos).
static __global__ void qk_norm_rope_store_kv_tp_batch(float *__restrict__ q, const float *__restrict__ k_in,
                                                      const float *__restrict__ v_in, const float *__restrict__ qnorm,
                                                      const float *__restrict__ knorm, const float *__restrict__ rot_base,
                                                      _Float16 *__restrict__ keys, _Float16 *__restrict__ vals,
                                                      const int *__restrict__ d_pos, const int *__restrict__ d_slot,
                                                      bool sliding, int *error) {
    const int tid = threadIdx.x, tok = blockIdx.y, blk = blockIdx.x;
    const int pos = d_pos[tok], kv_slot = d_slot[tok];
    const float *table = rot_base + size_t(pos) * dim;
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
        scale = __fdiv_rn(1.f, float(__dsqrt_rn(double(float(mean) + 1e-5f))));
    }
    __syncthreads();
    sh[tid] = (val * scale) * gamma[tid];
    __syncthreads();
    float out_v = sh[tid];
    if (sliding) {
        const int pair = tid & ~1;
        const float c = table[pair], s = table[pair + 1];
        const float a = sh[pair], b = sh[pair + 1];
        out_v = (tid & 1) ? (a * s + b * c) : (a * c - b * s);
    }
    if (is_q) {
        q_row[tid] = out_v;
    } else {
        const size_t slot_off = size_t(kv_slot) * tp_slot_kv_elems;
        const int cslot = cache_slot(pos, sliding);
        const _Float16 kv_k = _Float16(out_v);
        const _Float16 kv_v = _Float16(v_in[tok * dim + tid]);
        if (!isfinite(float(kv_k)) || !isfinite(float(kv_v))) atomicExch(error, 1);
        keys[slot_off + cache_half(cslot, tid, false, 1)] = kv_k;
        vals[slot_off + cache_half(cslot, tid, true, 1)] = kv_v;
    }
}

static __global__ void flash_tiles_tp_batch(const float *__restrict__ query, const _Float16 *__restrict__ keys,
                                            const _Float16 *__restrict__ vals, float *__restrict__ scratch,
                                            const int *__restrict__ d_pos, const int *__restrict__ d_slot,
                                            int stride, bool sliding) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int t = int(blockIdx.x);
    const int pos = d_pos[t], kv_slot = d_slot[t];
    const size_t slot_off = size_t(kv_slot) * tp_slot_kv_elems;
    keys += slot_off;
    vals += slot_off;
    Attention a{pos, 1, stride, 1, sliding, true};
    const int r = threadIdx.x % 16, half = threadIdx.x / 16 * 8;
    const int end = a.end(0), first = end - a.length(0), begin = first / 16 * 16 + blockIdx.y * flash_chunk;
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
            const int p = tile + half + i;
            scores[i] = p >= first && p < end ? scores[i] * 0x1.6a09e6p-4f : -INFINITY;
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

static __global__ void flash_merge_tp_batch(const float *__restrict__ scratch, float *__restrict__ out,
                                            const int *__restrict__ d_pos, int stride, bool sliding) {
    const int t = blockIdx.y, head = t * tp_heads + blockIdx.x, j = threadIdx.x;
    Attention a{d_pos[t], 1, stride, 1, sliding, true};
    const int end = a.end(0), begin = (end - a.length(0)) / 16 * 16;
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

static __global__ void flash_merge_long_tp_batch(const float *__restrict__ scratch, float *__restrict__ out,
                                                 const int *__restrict__ d_pos, int stride) {
    const int t = blockIdx.y, head = t * tp_heads + blockIdx.x, j = threadIdx.x;
    Attention a{d_pos[t], 1, stride, 1, false, true};
    const int count = (a.end(0) + flash_chunk - 1) / flash_chunk;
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

// Multi-wave shared-KV SWA prefill flash attention (8 queries/block sharing 1 HBM load per K/V tile via 8 KiB LDS!).
static __global__ void flash_swa_shared_tp(const float *__restrict__ query, const _Float16 *__restrict__ keys,
                                           const _Float16 *__restrict__ vals, float *__restrict__ scratch, Attention a) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int wave = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31);
    const int r = lane & 15, half = (lane >> 4) * 8;
    const int t0 = int(blockIdx.x) * 8;
    const int t = t0 + wave;
    const int head = t * tp_heads + r;
    const int end = a.end(t), first = end - a.length(t);
    const int my_begin = (first / 16) * 16 + int(blockIdx.y) * flash_chunk;
    const int my_hi = min(end, my_begin + flash_chunk);
    const int blk_begin = ((a.end(t0) - a.length(t0)) / 16) * 16 + int(blockIdx.y) * flash_chunk;
    const int t7_end = a.end(t0 + 7);
    const int t7_begin = ((t7_end - a.length(t0 + 7)) / 16) * 16 + int(blockIdx.y) * flash_chunk;
    const int blk_end = min(t7_end, t7_begin + flash_chunk);
    if (blk_begin >= blk_end) return;

    Half8 q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        Float8 x;
        __builtin_memcpy(&x, query + head * dim + k * 16 + half, sizeof(x));
        q[k] = __builtin_convertvector(x, Half8);
    }
    __shared__ Half8 tile_k[8][32], tile_v[8][32];
    Float8 acc[8]{};
    float peak = -INFINITY, sum = 0;
#pragma unroll 1
    for (int tile = blk_begin; tile < blk_end; tile += 16) {
        const int base = (cache_slot(tile, true) / 16) * 16 * dim;
        __builtin_memcpy(&tile_k[wave][lane], keys + base + wave * 256 + half * 16 + r * 8, sizeof(Half8));
        __builtin_memcpy(&tile_v[wave][lane], vals + base + (wave * 16 + r) * 16 + half, sizeof(Half8));
        __syncthreads();
        if (tile >= my_begin && tile < my_hi) {
            Float8 scores{};
#pragma unroll
            for (int k = 0; k < 8; ++k)
                scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tile_k[k][lane], q[k], scores);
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
            for (int k = 0; k < 8; ++k)
                acc[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tile_v[k][lane], weights, acc[k] * scale);
        }
        __syncthreads();
    }
    if (my_begin < my_hi) {
        sum += __shfl_xor(sum, 16, 32);
        float *record = scratch + head * a.stride + blockIdx.y * flash_record;
#pragma unroll
        for (int k = 0; k < 8; ++k) __builtin_memcpy(record + k * 16 + half, &acc[k], sizeof(Float8));
        if (!half) {
            record[dim] = peak;
            record[dim + 1] = sum;
        }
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
    } else if (a.sliding && a.causal && (a.width % 8 == 0) && a.width >= 16) {
        flash_swa_shared_tp<<<dim3(a.width / 8, chunks, 1), 256, 0, s>>>(query, keys, vals, scratch, a);
    } else {
        flash_tiles_tp<<<dim3(a.width, chunks, 1), 32, 0, s>>>(query, keys, vals, scratch, a);
    }
    const int prefix = chunks <= dim ? a.width : std::max(0, dim * flash_chunk - a.pos);
    if (prefix) flash_merge_tp<<<dim3(tp_heads, prefix), dim, 0, s>>>(scratch, out, a);
    if (prefix < a.width)
        flash_merge_long_tp<<<dim3(tp_heads, a.width - prefix), flash_threads, 0, s>>>(scratch, out, a, prefix);
}

// Direct-BAR-read 2-GPU sum (float4 vectorized) + post RMS-norm + residual into x.
using Half4 = _Float16 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ float4 load_bar_f4(const float *p, int i) {
    return reinterpret_cast<const float4 *>(p)[i];
}
static __device__ __forceinline__ float4 load_bar_f4(const _Float16 *p, int i) {
    const Half4 h = reinterpret_cast<const Half4 *>(p)[i];
    return {float(h[0]), float(h[1]), float(h[2]), float(h[3])};
}

template<typename PeerT = float>
static __global__ void p2p_sum2_post_norm_res(float *__restrict__ x, const PeerT *__restrict__ b0,
                                              const PeerT *__restrict__ b1, const float *__restrict__ post,
                                              const float *__restrict__ lp0 = nullptr,
                                              const float *__restrict__ lp1 = nullptr,
                                              const float *__restrict__ lb = nullptr,
                                              int lora_rank = 0, int lora_blks = 0, float lora_scale = 0.f) {
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, tok = blockIdx.x;
    float4 *x4 = reinterpret_cast<float4 *>(x + tok * hidden);
    const PeerT *a = b0 + tok * hidden;
    const PeerT *b = b1 + tok * hidden;
    const float4 *p4 = reinterpret_cast<const float4 *>(post);
    constexpr int n4 = hidden / 4; // 1664
    __shared__ double parts[8];
    __shared__ float s1, sh_mid[fused_lora_max_rank];
    if (lora_rank > 0) {
        for (int r = 0; r < lora_rank; ++r) {
            const size_t base = (size_t(tok) * lora_rank + r) * lora_blks;
            float acc = 0.f;
            for (int blk = tid; blk < lora_blks; blk += 256) acc += lp0[base + blk] + lp1[base + blk];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
            if (!lane) parts[wave] = acc;
            __syncthreads();
            if (!tid) {
                float tot = 0.f;
                for (int w = 0; w < 8; ++w) tot += float(parts[w]);
                sh_mid[r] = tot * lora_scale;
            }
            __syncthreads();
        }
    }
    float4 bv[7];
    double sum = 0;
    int idx = 0;
    for (int i = tid; i < n4; i += 256, ++idx) {
        const float4 va = load_bar_f4(a, i), vb = load_bar_f4(b, i);
        float4 v{va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w};
        if (lora_rank > 0) {
            for (int r = 0; r < lora_rank; ++r) {
                const float m = sh_mid[r];
                const float4 br = reinterpret_cast<const float4 *>(lb + size_t(r) * hidden)[i];
                v.x += m * br.x; v.y += m * br.y; v.z += m * br.z; v.w += m * br.w;
            }
        }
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

// Compact 36-byte Q8_0 block (4-byte aligned for coalesced BAR loads, ~1.78x smaller than FP16).
struct alignas(4) Q8Comm {
    _Float16 d, pad;
    int8_t q[32];
};
static_assert(sizeof(Q8Comm) == 36 && hidden % 32 == 0);

static __global__ void f32_to_q8_comm(const float *__restrict__ src, Q8Comm *__restrict__ dst, int total_blks) {
    const int blk = int(blockIdx.x) * 8 + int(threadIdx.x >> 5);
    if (blk >= total_blks) return;
    const int lane = int(threadIdx.x & 31);
    const float v = src[size_t(blk) * 32 + lane];
    float amax = fabsf(v);
    for (int i = 16; i; i /= 2) amax = fmaxf(amax, __shfl_xor(amax, i));
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    const float scale = amax > 0.f ? amax / 127.f : 0.f;
    if (!lane) dst[blk].d = _Float16(scale);
    dst[blk].q[lane] = int8_t(__float2int_rn(v * inv));
}

static __device__ __forceinline__ int tp_half_index(int chunk, int blocks, int block, int wave, int p, int tile, int lane) {
    return (((((chunk * blocks + block) * 4 + wave) * 4 + p) * 4 + tile) * 32 + lane) * 8;
}

// Fused direct-BAR-read Q8Comm all-reduce + post RMS-norm + residual + next pre RMS-norm + pack_half (prefill).
static __global__ void p2p_sum2_q8_post_norm_res_pack_half(float *__restrict__ x, const float *__restrict__ b0,
                                                           const Q8Comm *__restrict__ b1_q, const float *__restrict__ post,
                                                           const float *__restrict__ pre, _Float16 *__restrict__ half_strips,
                                                           int *error) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, tok = blockIdx.x;
    x += tok * hidden;
    b0 += tok * hidden;
    b1_q += tok * (hidden / 32);
    __shared__ double parts[8];
    __shared__ float s1, s2;
    __shared__ union {
        uint4 q8_u4[hidden / 32 * sizeof(Q8Comm) / 16];
        float x[hidden];
    } sh;
    constexpr int q8_u4_cnt = hidden / 32 * sizeof(Q8Comm) / 16; // 208 * 36 / 16 = 468
    static_assert((hidden / 32 * sizeof(Q8Comm)) % 16 == 0);
    const uint4 *b1_u4 = reinterpret_cast<const uint4 *>(b1_q);
    // Issue both 16-byte BAR loads per thread before writing LDS.
    uint4 r0 = b1_u4[tid];
    uint4 r1 = (tid + 256 < q8_u4_cnt) ? b1_u4[tid + 256] : uint4{0, 0, 0, 0};
    sh.q8_u4[tid] = r0;
    if (tid + 256 < q8_u4_cnt) sh.q8_u4[tid + 256] = r1;
    __syncthreads();
    const Q8Comm *sq = reinterpret_cast<const Q8Comm *>(sh.q8_u4);
    float bv[hidden / 256];
    double sum = 0;
#pragma unroll
    for (int k = 0; k < hidden / 256; ++k) {
        const int i = k * 256 + tid;
        const Q8Comm &qb = sq[i >> 5];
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
    const float sc1 = s1;
    double sum2 = 0;
#pragma unroll
    for (int k = 0; k < hidden / 256; ++k) {
        const int i = k * 256 + tid;
        const float xi = x[i] + (bv[k] * sc1) * post[i];
        x[i] = xi;
        sh.x[i] = xi;
        sum2 += xi * xi;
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
    const int chunk = tok / 64, tile = (tok / 16) % 4, r = tok % 16;
    constexpr int blocks = hidden / 256;
    const int slice = lane & 7, p = lane >> 3, out_lane = 16 * (slice & 1) + r;
    bool invalid = false;
    for (int blk = wave; blk < blocks; blk += 8) {
        Half8 a;
        const int base = blk * 256 + slice;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = base + (2 * p + g) * 32 + 8 * j;
                const _Float16 v = _Float16((sh.x[idx] * sc2) * pre[idx]);
                invalid |= !isfinite(float(v));
                a[4 * g + 2 * (j % 2) + j / 2] = v;
            }
        }
        const int at = tp_half_index(chunk, blocks, blk, slice >> 1, p, tile, out_lane);
        __builtin_memcpy(__builtin_assume_aligned(half_strips + at, 16), &a, sizeof(a));
    }
    if (invalid) atomicExch(error, 1);
}

// Local VRAM sum (FP32 self + Q8_0 peer from SDMA or direct BAR) + post RMS-norm + residual into x.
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

template<typename PeerT = float>
static __global__ void p2p_sum2_post_norm_res_pre_norm_pack(float *__restrict__ x, const PeerT *__restrict__ b0,
                                                            const PeerT *__restrict__ b1, const float *__restrict__ post,
                                                            const float *__restrict__ pre, Activation *__restrict__ packed,
                                                            int *error,
                                                            const float *__restrict__ lp0 = nullptr,
                                                            const float *__restrict__ lp1 = nullptr,
                                                            const float *__restrict__ lb = nullptr,
                                                            int lora_rank = 0, int lora_blks = 0, float lora_scale = 0.f) {
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, tok = blockIdx.x;
    float4 *x4 = reinterpret_cast<float4 *>(x + tok * hidden);
    const PeerT *a = b0 + tok * hidden;
    const PeerT *b = b1 + tok * hidden;
    const float4 *p4 = reinterpret_cast<const float4 *>(post);
    packed += tok * (hidden / 256);
    constexpr int n4 = hidden / 4; // 1664
    __shared__ double parts[8];
    __shared__ float s1, s2, sh_mid[fused_lora_max_rank];
    __shared__ float sh_x[hidden];
    __shared__ int qbuf[8][8][32];
    if (lora_rank > 0) {
        for (int r = 0; r < lora_rank; ++r) {
            const size_t base = (size_t(tok) * lora_rank + r) * lora_blks;
            float acc = 0.f;
            for (int blk = tid; blk < lora_blks; blk += 256) acc += lp0[base + blk] + lp1[base + blk];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
            if (!lane) parts[wave] = acc;
            __syncthreads();
            if (!tid) {
                float tot = 0.f;
                for (int w = 0; w < 8; ++w) tot += float(parts[w]);
                sh_mid[r] = tot * lora_scale;
            }
            __syncthreads();
        }
    }
    float4 bv[7];
    double sum = 0;
    int idx = 0;
    for (int i = tid; i < n4; i += 256, ++idx) {
        const float4 va = load_bar_f4(a, i), vb = load_bar_f4(b, i);
        float4 v{va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w};
        if (lora_rank > 0) {
            for (int r = 0; r < lora_rank; ++r) {
                const float m = sh_mid[r];
                const float4 br = reinterpret_cast<const float4 *>(lb + size_t(r) * hidden)[i];
                v.x += m * br.x; v.y += m * br.y; v.z += m * br.z; v.w += m * br.w;
            }
        }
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

// LoRA GPU kernels (HIP-graph compatible; zero-cost no-op when pair == nullptr).
static __global__ void lora_embed_add_dev(const int *__restrict__ ids, const float *__restrict__ a,
                                          const float *__restrict__ b, float *__restrict__ x,
                                          int rank, float scale) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (j >= hidden) return;
    const int id = ids[tok];
    const float *ar = a + size_t(id) * rank;
    float acc = 0.f;
    for (int r = 0; r < rank; ++r) acc += ar[r] * b[size_t(r) * hidden + j];
    x[size_t(tok) * hidden + j] += acc * scale;
}

static __global__ void lora_embed_add_batch(TokenRows ids, const float *__restrict__ a,
                                            const float *__restrict__ b, float *__restrict__ x,
                                            int rank, float scale) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (j >= hidden) return;
    const int id = ids.id[tok];
    const float *ar = a + size_t(id) * rank;
    float acc = 0.f;
    for (int r = 0; r < rank; ++r) acc += ar[r] * b[size_t(r) * hidden + j];
    x[size_t(tok) * hidden + j] += acc * scale;
}

static __global__ void lora_a_act(const Activation *__restrict__ x, const float *__restrict__ a,
                                  float *__restrict__ mid, int in_dim, int rank) {
    const int r = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const int blocks = in_dim / 256;
    const Activation *xt = x + size_t(tok) * blocks;
    const float *ar = a + size_t(r) * in_dim;
    const int g = tid >> 5, rem = tid & 31, j = rem >> 3, i = rem & 7;
    float acc = 0.f;
    for (int b = 0; b < blocks; ++b) {
        const uint32_t w = xt[b].lane[i][g >> 2].word[g & 3];
        const int8_t q = int8_t((w >> (8 * j)) & 0xffu);
        acc += (xt[b].d * float(q)) * ar[b * 256 + tid];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
    __shared__ float parts[8];
    if ((tid & 31) == 0) parts[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? parts[tid] : 0.f;
        v += __shfl_xor(v, 4);
        v += __shfl_xor(v, 2);
        v += __shfl_xor(v, 1);
        if (tid == 0) mid[size_t(tok) * rank + r] = v;
    }
}

static __global__ void lora_a_half_strips(const _Float16 *__restrict__ half_strips, const float *__restrict__ a,
                                          float *__restrict__ mid, int in_dim, int rank) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    const int r = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int chunk = tok / 64, tile = (tok / 16) % 4, row = tok % 16;
    const int blocks = in_dim / 256;
    const int slice = lane & 7, p = lane >> 3, out_lane = 16 * (slice & 1) + row;
    const float *ar = a + size_t(r) * in_dim;
    float acc = 0.f;
    for (int blk = wave; blk < blocks; blk += 8) {
        const int at = tp_half_index(chunk, blocks, blk, slice >> 1, p, tile, out_lane);
        Half8 hv;
        __builtin_memcpy(&hv, __builtin_assume_aligned(half_strips + at, 16), sizeof(hv));
        const int base = blk * 256 + slice;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = base + (2 * p + g) * 32 + 8 * j;
                const float val = float(hv[4 * g + 2 * (j % 2) + j / 2]);
                acc += val * ar[col];
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
    __shared__ float parts[8];
    if (lane == 0) parts[wave] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? parts[tid] : 0.f;
        v += __shfl_xor(v, 4);
        v += __shfl_xor(v, 2);
        v += __shfl_xor(v, 1);
        if (tid == 0) mid[size_t(tok) * rank + r] = v;
    }
}

template<typename OutT>
static __global__ void lora_b_add(const float *__restrict__ mid, const float *__restrict__ b,
                                  OutT *__restrict__ out, int out_dim, int rank, float scale) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (j >= out_dim) return;
    const float *mt = mid + size_t(tok) * rank;
    float acc = 0.f;
    for (int r = 0; r < rank; ++r) acc += mt[r] * b[size_t(r) * out_dim + j];
    const size_t idx = size_t(tok) * out_dim + j;
    out[idx] = OutT(float(out[idx]) + acc * scale);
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
        std::unique_ptr<LoraPair> lora_q, lora_k, lora_v, lora_gate, lora_o, lora_ff_gate, lora_up, lora_down;
    };
    std::vector<Layer> layers;
    Device::Gamma final_norm;
    Device::Matrix output_shard;
    std::unique_ptr<Buffer<Q4>> lookup;
    std::unique_ptr<LoraPair> lora_emb;

    Buffer<_Float16> keys, vals;
    Buffer<float> x, work, branch_a, branch_b, q, k, v, gate, context, attention, g, up, output, lora_mid, lora_part_a, lora_part_b;
    Buffer<_Float16> branch_a_h, branch_b_h;
    Buffer<float> rotation;
    Buffer<_Float16> half_strips;
    Buffer<Q8Comm> comm_send_a, comm_send_b, comm_recv;
    Buffer<Activation> packed;
    Buffer<int> error, d_pos, d_tokens, d_batch_pos, d_batch_slot;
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
    static constexpr int max_batch_decode = 16;
    DecodeGraph graph[3]; // 0: width=1, 1: width=5, 2: width=8
    DecodeGraph batch_graph[4];
    int batch_graph_next = 0;

    TpRank(int ord, const float *shared_rot, int n_slots = 1)
        : ordinal(ord),
          v_cnt(ord == 0 ? tp_vocab0 : tp_vocab1),
          v_off(ord == 0 ? 0 : tp_vocab0),
          t_cnt(ord == 0 ? tp_leaders0 : tp_leaders1),
          stream(ord),
          keys(size_t(n_slots) * tp_slot_kv_elems),
          vals(size_t(n_slots) * tp_slot_kv_elems),
          x(B * hidden), work(B * hidden), branch_a(B * hidden), branch_b(B * hidden),
          q(B * tp_heads * dim), k(B * tp_kv), v(B * tp_kv), gate(B * tp_heads * dim),
          context(B * tp_heads * dim),
          attention(B * tp_heads * flash_stride(target_capacity, B)),
          g(B * tp_ff), up(B * tp_ff), output(max_batch_decode * v_cnt),
          lora_mid(size_t(B) * max_lora_rank),
          lora_part_a(size_t(max_batch_decode) * fused_lora_max_rank * (tp_heads * dim / 256)),
          lora_part_b(size_t(max_batch_decode) * fused_lora_max_rank * (tp_ff / 256)),
          branch_a_h(max_batch_decode * hidden), branch_b_h(max_batch_decode * hidden),
          rotation(size_t(target_capacity) * dim),
          half_strips(ord == 0 ? B * features : B * tp_ff),
          comm_send_a(B * (hidden / 32)), comm_send_b(B * (hidden / 32)), comm_recv(B * (hidden / 32)),
          packed(B * tp_ff / 256),
          error(1), d_pos(2), d_tokens(max_batch_decode), d_batch_pos(max_batch_decode), d_batch_slot(max_batch_decode),
          d_bar_base(1), powers(32),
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
        for (auto &bg : batch_graph) bg.clear();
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

    template<int N, typename OutT = float> void dot_proj(const Device::Matrix &w, Buffer<OutT> &dest, int blocks, int width, int out_rows) {
        dim3 grid(out_rows / 16, (width + N - 1) / N);
        if constexpr (N == 8) {
            dim3 adjacent(grid.y, grid.x);
            glimmer_dot<N, OutT><<<adjacent, 128, 0, stream.get()>>>(w->data(), packed.data(), dest.data(), blocks, width, grid.x * 16);
        } else {
            glimmer_dot<N, OutT><<<grid, 128, 0, stream.get()>>>(w->data(), packed.data(), dest.data(), blocks, width);
        }
    }

    template<typename OutT>
    void apply_lora_q8(const std::unique_ptr<LoraPair> &lora, OutT *out, int width) {
        if (!lora) return;
        auto s = stream.get();
        lora_a_act<<<dim3(lora->rank, width), 256, 0, s>>>(packed.data(), lora->a.data(), lora_mid.data(), lora->in_dim, lora->rank);
        lora_b_add<OutT><<<dim3((lora->out_dim + 255) / 256, width), 256, 0, s>>>(
            lora_mid.data(), lora->b.data(), out, lora->out_dim, lora->rank, lora->scale);
    }

    template<typename OutT>
    void apply_lora_half(const std::unique_ptr<LoraPair> &lora, OutT *out, int width) {
        if (!lora) return;
        auto s = stream.get();
        lora_a_half_strips<<<dim3(lora->rank, width), 256, 0, s>>>(
            half_strips.data(), lora->a.data(), lora_mid.data(), lora->in_dim, lora->rank);
        lora_b_add<OutT><<<dim3((lora->out_dim + 255) / 256, width), 256, 0, s>>>(
            lora_mid.data(), lora->b.data(), out, lora->out_dim, lora->rank, lora->scale);
    }

    void apply_lora_embed_dev(int width) {
        if (!lora_emb) return;
        lora_embed_add_dev<<<dim3((hidden + 255) / 256, width), 256, 0, stream.get()>>>(
            d_tokens.data(), lora_emb->a.data(), lora_emb->b.data(), x.data(), lora_emb->rank, lora_emb->scale);
    }

    void apply_lora_embed_batch(const TokenRows &batch, int width) {
        if (!lora_emb) return;
        lora_embed_add_batch<<<dim3((hidden + 255) / 256, width), 256, 0, stream.get()>>>(
            batch, lora_emb->a.data(), lora_emb->b.data(), x.data(), lora_emb->rank, lora_emb->scale);
    }

    template<typename OutT = float>
    void mul_decode(const Device::Matrix &w, Buffer<OutT> &dest, int cols, int width, int out_rows) {
        const int blocks = cols / 256;
        if (width == 1) dot_proj<1, OutT>(w, dest, blocks, width, out_rows);
        else if (width == 2) dot_proj<2, OutT>(w, dest, blocks, width, out_rows);
        else if (width <= 4) dot_proj<4, OutT>(w, dest, blocks, width, out_rows);
        else if (width == 5) dot_proj<5, OutT>(w, dest, blocks, width, out_rows);
        else if (width == 9) dot_proj<9, OutT>(w, dest, blocks, width, out_rows);
        else if (width >= 10 && width <= block_size)
            muse::project<false, OutT><<<out_rows / 16, dim3(32, 8), 0, stream.get()>>>(
                w->data(), packed.data(), dest.data(), blocks, width);
        else dot_proj<8, OutT>(w, dest, blocks, width, out_rows);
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
        int pos_slot[2];
        uint32_t base;
        int tokens[TpRank::max_batch_decode];
        int batch_pos[TpRank::max_batch_decode];
        int batch_slot[TpRank::max_batch_decode];
        int failed[2];
    };
    PinnedCtrl *h_ctrl = nullptr;
    int last_width = 0;
    int num_slots = 1;
    int active_slot = 0;
    Prefix saved_prefix[4];
    struct VisionSpan {
        int start = 0;
        int count = 0;
        std::shared_ptr<Buffer<float>> d_emb;
    };
    std::vector<VisionSpan> vision_spans[4];

    void set_vision(int s, std::vector<VisionSpan> spans) {
        require(s >= 0 && s < num_slots, "Glimmer TP vision slot");
        vision_spans[s] = std::move(spans);
    }
    void clear_vision(int s) {
        if (s >= 0 && s < num_slots) vision_spans[s].clear();
    }

    // Draft-compatible Device on rank 0 (minimal KV, shares rank 0 taps and full output matrix).
    // Instead of a separate Device, TpDraft talks directly to TpTarget!
    TpTarget(const char *path, Source &src, int n_slots = 1,
             const std::string &lora_path = "", const std::string &lora_scale = "1.0") : num_slots(n_slots) {
        require(n_slots >= 1 && n_slots <= 4, "Glimmer TP slot count");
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
                r[k] = std::make_unique<TpRank>(k, shared_rot.data(), num_slots);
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
                        {}, {}, {}, {}, {}, {}, {}, {},
                    });
                }
                r[k]->final_norm = up.upload_raw(mm.at<float>(fn_off), hidden);
                r[k]->output_shard = up.upload_rows(mm.at<Q4>(out_off), hidden, r[k]->v_off, r[k]->v_cnt);
                up.finish();
                if (!lora_path.empty()) {
                    LoraStack lora(lora_path, lora_scale);
                    auto s = r[k]->stream.get();
                    r[k]->lora_emb = lora.load_embed(s, "token_embd.weight", vocab, hidden);
                    for (int i = 0; i < 52; ++i) {
                        const std::string p = "blk." + std::to_string(i) + ".";
                        auto &ly = r[k]->layers[i];
                        ly.lora_q = lora.load_pair(s, p + "attn_q.weight", hidden, heads * dim, 0, hidden, k * tp_heads * dim, tp_heads * dim);
                        ly.lora_k = lora.load_pair(s, p + "attn_k.weight", hidden, kv, 0, hidden, k * tp_kv, tp_kv);
                        ly.lora_v = lora.load_pair(s, p + "attn_v.weight", hidden, kv, 0, hidden, k * tp_kv, tp_kv);
                        ly.lora_gate = lora.load_pair(s, p + "attn_gate.weight", hidden, heads * dim, 0, hidden, k * tp_heads * dim, tp_heads * dim);
                        ly.lora_o = lora.load_pair(s, p + "attn_output.weight", heads * dim, hidden, k * tp_heads * dim, tp_heads * dim, 0, hidden);
                        ly.lora_ff_gate = lora.load_pair(s, p + "ffn_gate.weight", hidden, ff, 0, hidden, k * tp_ff, tp_ff);
                        ly.lora_up = lora.load_pair(s, p + "ffn_up.weight", hidden, ff, 0, hidden, k * tp_ff, tp_ff);
                        ly.lora_down = lora.load_pair(s, p + "ffn_down.weight", ff, hidden, k * tp_ff, tp_ff, 0, hidden);
                    }
                    if (k == 0) lora.verify_all_matched();
                }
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

    void select_slot(int s) {
        require(s >= 0 && s < num_slots, "Glimmer TP slot index");
        if (s == active_slot) return;
        saved_prefix[active_slot] = prefix;
        active_slot = s;
        prefix = saved_prefix[active_slot];
    }
    void reset() { prefix.reset(); }
    void rewind(int n) { prefix.rewind(n); }
    int size() const { return prefix.size(); }
    void commit(int n) { prefix.commit(n); }

    struct BatchItem {
        int slot;
        int pos;
        int token;
    };

    // HIP-graphed batched multi-slot DFlash2 verification: runs 1 TP=2 forward pass for N = items.size() (1..16)
    // tokens across any mix of slots, captures rank-0 taps for all N tokens, and returns shortlisted rows.
    Row project_dflash_batch(const std::vector<BatchItem> &items, Projection projection) {
        const int width = int(items.size());
        require(width >= 1 && width <= TpRank::max_batch_decode, "Glimmer TP dflash batch width");
        require(projection == Projection::leaders || projection == Projection::shortlist,
                "Glimmer TP dflash batch projection");
        last_width = width;
        int max_pos = 0;
        for (int i = 0; i < width; ++i) {
            require(items[i].slot >= 0 && items[i].slot < num_slots, "Glimmer TP dflash batch slot");
            require(items[i].pos >= 0 && items[i].pos < target_capacity, "Glimmer TP dflash batch pos");
            if (items[i].pos > max_pos) max_pos = items[i].pos;
            h_ctrl->tokens[i] = items[i].token;
            h_ctrl->batch_pos[i] = items[i].pos;
            h_ctrl->batch_slot[i] = items[i].slot;
        }
        const int raw_g_chunks = (std::min(max_pos + 1, target_capacity) + flash_chunk - 1) / flash_chunk;
        const int max_g_cap = (target_capacity + flash_chunk - 1) / flash_chunk;
        const int g_chunks = std::min(max_g_cap, ((raw_g_chunks + 7) / 8) * 8);
        const int s_chunks = (std::min(max_pos + 1, window + 15) + flash_chunk - 1) / flash_chunk;
        const int attn_stride = flash_stride(target_capacity, width);

        int bslot = -1;
        for (int i = 0; i < 4; ++i) {
            const auto &bg = r[0]->batch_graph[i];
            if (bg.exec && bg.width == width && bg.g_chunks == g_chunks &&
                bg.s_chunks == s_chunks && bg.proj == projection) {
                bslot = i;
                break;
            }
        }
        if (bslot < 0) {
            bslot = r[0]->batch_graph_next++ & 3;
            for (int k = 0; k < 2; ++k) {
                const int peer = 1 - k;
                check(hipSetDevice(k));
                auto &bg = r[k]->batch_graph[bslot];
                bg.clear();
                auto s = r[k]->stream.get();
                hipGraph_t g_cap = nullptr;
                check(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
                uint32_t bk = 0;
                check(hipMemsetAsync(r[k]->error.data(), 0, sizeof(int), s));
                lookup_rows_dev<<<dim3(hidden / 256, width), 256, 0, s>>>(
                    r[k]->lookup->data(), r[k]->x.data(), r[k]->d_tokens.data());
                r[k]->apply_lora_embed_dev(width);
                norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), nullptr, r[k]->x.data(), hidden, 1e-5f, false);
                norm_pack_hidden<<<width, 256, 0, s>>>(r[k]->x.data(), nullptr, nullptr,
                                                       r[k]->layers[0].pre->data(), r[k]->packed.data(), r[k]->error.data());
                for (int i = 0; i < 52; ++i) {
                    const bool sliding = i % 4 != 3;
                    const size_t kv_base = size_t(cache_rows(i, target_capacity)) * tp_kv;
                    const auto &l = r[k]->layers[i];
                    if (k == 0) {
                        for (int j = 0; j < tap_count; ++j)
                            if (i == tap_layers[j])
                                check(hipMemcpy2DAsync(r[0]->taps.data() + j * hidden, tap_count * hidden * 4,
                                                       r[0]->x.data(), hidden * 4, hidden * 4, width,
                                                       hipMemcpyDeviceToDevice, s));
                    }
                    if (width == 8) {
                        qkvg_tp<8><<<dim3(1, 2 * (tp_q_tiles + tp_kv_tiles)), 128, 0, s>>>(
                            {l.q->data(), r[k]->q.data()}, {l.k->data(), r[k]->k.data()},
                            {l.v->data(), r[k]->v.data()}, {l.gate->data(), r[k]->gate.data()}, r[k]->packed.data());
                    } else {
                        r[k]->mul_decode(l.q, r[k]->q, hidden, width, tp_heads * dim);
                        r[k]->mul_decode(l.k, r[k]->k, hidden, width, tp_kv);
                        r[k]->mul_decode(l.v, r[k]->v, hidden, width, tp_kv);
                        r[k]->mul_decode(l.gate, r[k]->gate, hidden, width, tp_heads * dim);
                    }
                    r[k]->apply_lora_q8(l.lora_q, r[k]->q.data(), width);
                    r[k]->apply_lora_q8(l.lora_k, r[k]->k.data(), width);
                    r[k]->apply_lora_q8(l.lora_v, r[k]->v.data(), width);
                    r[k]->apply_lora_q8(l.lora_gate, r[k]->gate.data(), width);
                    qk_norm_rope_store_kv_tp_batch<<<dim3(tp_heads + 1, width), dim, 0, s>>>(
                        r[k]->q.data(), r[k]->k.data(), r[k]->v.data(), l.qnorm->data(), l.knorm->data(),
                        r[k]->rotation.data(), r[k]->keys.data() + kv_base, r[k]->vals.data() + kv_base,
                        r[k]->d_batch_pos.data(), r[k]->d_batch_slot.data(), sliding, r[k]->error.data());
                    const int chunks = sliding ? s_chunks : g_chunks;
                    flash_tiles_tp_batch<<<dim3(width, chunks, 1), 32, 0, s>>>(
                        r[k]->q.data(), r[k]->keys.data() + kv_base, r[k]->vals.data() + kv_base,
                        r[k]->attention.data(), r[k]->d_batch_pos.data(), r[k]->d_batch_slot.data(),
                        attn_stride, sliding);
                    if (!sliding && g_chunks > dim) {
                        flash_merge_long_tp_batch<<<dim3(tp_heads, width), flash_threads, 0, s>>>(
                            r[k]->attention.data(), r[k]->context.data(), r[k]->d_batch_pos.data(), attn_stride);
                    } else {
                        flash_merge_tp_batch<<<dim3(tp_heads, width), dim, 0, s>>>(
                            r[k]->attention.data(), r[k]->context.data(), r[k]->d_batch_pos.data(), attn_stride, sliding);
                    }
                    const bool o_fused = l.lora_o && l.lora_o->rank <= fused_lora_max_rank;
                    apply_gate_quantize<<<width * (tp_heads * dim / 256), 32, 0, s>>>(
                        r[k]->context.data(), r[k]->gate.data(), r[k]->powers.data(), r[k]->packed.data(), r[k]->error.data(),
                        o_fused ? l.lora_o->a.data() : nullptr, o_fused ? r[k]->lora_part_a.data() : nullptr,
                        o_fused ? l.lora_o->rank : 0, tp_heads * dim / 256);
                    r[k]->mul_decode<_Float16>(l.o, r[k]->branch_a_h, tp_heads * dim, width, hidden);
                    if (!o_fused) r[k]->apply_lora_q8(l.lora_o, r[k]->branch_a_h.data(), width);
                    p2p_barrier2_graph<<<1, 1, 0, s>>>(flags, k, r[k]->d_bar_base.data(), ++bk);
                    p2p_sum2_post_norm_res_pre_norm_pack<_Float16><<<width, 256, 0, s>>>(
                        r[k]->x.data(), r[k]->branch_a_h.data(), r[peer]->branch_a_h.data(),
                        l.post->data(), l.pre_ff->data(), r[k]->packed.data(), r[k]->error.data(),
                        o_fused ? r[k]->lora_part_a.data() : nullptr,
                        o_fused ? r[peer]->lora_part_a.data() : nullptr,
                        o_fused ? l.lora_o->b.data() : nullptr,
                        o_fused ? l.lora_o->rank : 0,
                        o_fused ? (tp_heads * dim / 256) : 0,
                        o_fused ? l.lora_o->scale : 0.f);
                    if (width == 8) {
                        ff_gate_up_tp<8><<<dim3(1, 2 * tp_ff_tiles), 128, 0, s>>>(
                            {l.ff_gate->data(), r[k]->g.data()}, {l.up->data(), r[k]->up.data()}, r[k]->packed.data());
                    } else {
                        r[k]->mul_decode(l.ff_gate, r[k]->g, hidden, width, tp_ff);
                        r[k]->mul_decode(l.up, r[k]->up, hidden, width, tp_ff);
                    }
                    r[k]->apply_lora_q8(l.lora_ff_gate, r[k]->g.data(), width);
                    r[k]->apply_lora_q8(l.lora_up, r[k]->up.data(), width);
                    const bool d_fused = l.lora_down && l.lora_down->rank <= fused_lora_max_rank;
                    activate_quantize<<<width * (tp_ff / 256), 32, 0, s>>>(
                        r[k]->g.data(), r[k]->up.data(), r[k]->packed.data(), r[k]->error.data(),
                        d_fused ? l.lora_down->a.data() : nullptr, d_fused ? r[k]->lora_part_b.data() : nullptr,
                        d_fused ? l.lora_down->rank : 0, tp_ff / 256);
                    r[k]->mul_decode<_Float16>(l.down, r[k]->branch_b_h, tp_ff, width, hidden);
                    if (!d_fused) r[k]->apply_lora_q8(l.lora_down, r[k]->branch_b_h.data(), width);
                    p2p_barrier2_graph<<<1, 1, 0, s>>>(flags, k, r[k]->d_bar_base.data(), ++bk);
                    if (i + 1 < 52) {
                        p2p_sum2_post_norm_res_pre_norm_pack<_Float16><<<width, 256, 0, s>>>(
                            r[k]->x.data(), r[k]->branch_b_h.data(), r[peer]->branch_b_h.data(),
                            l.post_ff->data(), r[k]->layers[i + 1].pre->data(), r[k]->packed.data(), r[k]->error.data(),
                            d_fused ? r[k]->lora_part_b.data() : nullptr,
                            d_fused ? r[peer]->lora_part_b.data() : nullptr,
                            d_fused ? l.lora_down->b.data() : nullptr,
                            d_fused ? l.lora_down->rank : 0,
                            d_fused ? (tp_ff / 256) : 0,
                            d_fused ? l.lora_down->scale : 0.f);
                    } else {
                        p2p_sum2_post_norm_res<_Float16><<<width, 256, 0, s>>>(
                            r[k]->x.data(), r[k]->branch_b_h.data(), r[peer]->branch_b_h.data(), l.post_ff->data(),
                            d_fused ? r[k]->lora_part_b.data() : nullptr,
                            d_fused ? r[peer]->lora_part_b.data() : nullptr,
                            d_fused ? l.lora_down->b.data() : nullptr,
                            d_fused ? l.lora_down->rank : 0,
                            d_fused ? (tp_ff / 256) : 0,
                            d_fused ? l.lora_down->scale : 0.f);
                    }
                }
                p2p_barrier2_graph<<<1, 1, 0, s>>>(flags, k, r[k]->d_bar_base.data(), ++bk);
                norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), r[k]->final_norm->data(),
                                                r[k]->work.data(), hidden, 1e-5f, false);
                quantize<<<width * (hidden / 256), 32, 0, s>>>(r[k]->work.data(), r[k]->packed.data(), r[k]->error.data());
                r[k]->mul_decode(r[k]->output_shard, r[k]->output, hidden, width, r[k]->v_cnt);
                if (projection == Projection::leaders)
                    leader_tiles_tp<<<dim3(r[k]->t_cnt, width), 32, 0, s>>>(
                        r[k]->output.data(), r[k]->work.data(), r[k]->error.data(),
                        r[k]->v_cnt, r[k]->v_off, r[k]->t_cnt);
                else
                    sample_tiles_tp<<<dim3(r[k]->t_cnt, width), 32, 0, s>>>(
                        r[k]->output.data(), r[k]->work.data(), r[k]->error.data(),
                        r[k]->v_cnt, r[k]->v_off, r[k]->t_cnt);
                check(hipStreamEndCapture(s, &g_cap));
                check(hipGraphInstantiate(&bg.exec, g_cap, nullptr, nullptr, 0));
                check(hipGraphDestroy(g_cap));
                bg.width = width;
                bg.g_chunks = g_chunks;
                bg.s_chunks = s_chunks;
                bg.proj = projection;
            }
        }
        h_ctrl->base = barrier_seq;
        h_ctrl->failed[0] = h_ctrl->failed[1] = 0;
        barrier_seq += 105;
        for (int k = 0; k < 2; ++k) {
            check(hipSetDevice(k));
            auto s = r[k]->stream.get();
            check(hipMemcpyAsync(r[k]->d_tokens.data(), h_ctrl->tokens, size_t(width) * sizeof(int), hipMemcpyHostToDevice, s));
            check(hipMemcpyAsync(r[k]->d_batch_pos.data(), h_ctrl->batch_pos, size_t(width) * sizeof(int), hipMemcpyHostToDevice, s));
            check(hipMemcpyAsync(r[k]->d_batch_slot.data(), h_ctrl->batch_slot, size_t(width) * sizeof(int), hipMemcpyHostToDevice, s));
            check(hipMemcpyAsync(r[k]->d_bar_base.data(), &h_ctrl->base, sizeof(uint32_t), hipMemcpyHostToDevice, s));
            check(hipGraphLaunch(r[k]->batch_graph[bslot].exec, s));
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
        require(!h_ctrl->failed[0] && !h_ctrl->failed[1], "nonfinite Glimmer TP dflash batch graph");
        const size_t total = (projection == Projection::leaders) ? size_t(width) * leader_count * 3
                                                                 : size_t(width) * sample_stride;
        return Row(staging.get(), staging.get() + total);
    }

    int greedy_from_leaders(const Row &scores, int row_idx) const {
        const float *rec = scores.data() + size_t(row_idx) * leader_count * 3;
        float best = -INFINITY;
        int best_id = 0;
        for (int t = 0; t < leader_count; ++t) {
            const float v = rec[3 * t];
            const int id = int(rec[3 * t + 2]);
            if (v > best || (v == best && id < best_id)) { best = v; best_id = id; }
        }
        return best_id;
    }

    int greedy_from_shortlist(const Row &scores, int row_idx) const {
        const float *rec = scores.data() + size_t(row_idx) * sample_stride;
        float best = -INFINITY;
        int best_id = 0;
        for (int t = 0; t < leader_count; ++t) {
            const float v = rec[7 * t];
            const int id = int(rec[7 * t + 1]);
            if (v > best || (v == best && id < best_id)) { best = v; best_id = id; }
        }
        return best_id;
    }

    // Multi-slot batched decode (B = 1..4 concurrent requests in one TP=2 forward pass).
    // Returns B * vocab raw logits on host (ready for cap() + draw() + optional compute_logprobs()).
    Row project_batch(const std::vector<BatchItem> &items) {
        const int width = int(items.size());
        require(width >= 1 && width <= block_size, "Glimmer TP batch width");
        int max_g_chunks = 1, max_s_chunks = 1;
        for (int t = 0; t < width; ++t) {
            require(items[t].slot >= 0 && items[t].slot < num_slots &&
                    items[t].pos >= 0 && items[t].pos < target_capacity &&
                    items[t].token >= 0 && items[t].token < vocab, "Glimmer TP batch item");
            h_ctrl->tokens[t] = items[t].token;
            h_ctrl->batch_pos[t] = items[t].pos;
            h_ctrl->batch_slot[t] = items[t].slot;
            max_g_chunks = std::max(max_g_chunks, (items[t].pos + 1 + flash_chunk - 1) / flash_chunk);
            max_s_chunks = std::max(max_s_chunks, (std::min(items[t].pos + 1, window + 15) + flash_chunk - 1) / flash_chunk);
        }
        const int attn_stride = flash_stride(target_capacity, width);
        for (int k = 0; k < 2; ++k) {
            check(hipSetDevice(k));
            auto s = r[k]->stream.get();
            check(hipMemsetAsync(r[k]->error.data(), 0, sizeof(int), s));
            check(hipMemcpyAsync(r[k]->d_tokens.data(), h_ctrl->tokens, size_t(width) * sizeof(int), hipMemcpyHostToDevice, s));
            check(hipMemcpyAsync(r[k]->d_batch_pos.data(), h_ctrl->batch_pos, size_t(width) * sizeof(int), hipMemcpyHostToDevice, s));
            check(hipMemcpyAsync(r[k]->d_batch_slot.data(), h_ctrl->batch_slot, size_t(width) * sizeof(int), hipMemcpyHostToDevice, s));
            lookup_rows_dev<<<dim3(hidden / 256, width), 256, 0, s>>>(r[k]->lookup->data(), r[k]->x.data(), r[k]->d_tokens.data());
            r[k]->apply_lora_embed_dev(width);
            norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), nullptr, r[k]->x.data(), hidden, 1e-5f, false);
            norm_pack_hidden<<<width, 256, 0, s>>>(r[k]->x.data(), nullptr, nullptr, r[k]->layers[0].pre->data(),
                                                   r[k]->packed.data(), r[k]->error.data());
        }
        for (int i = 0; i < 52; ++i) {
            const bool sliding = i % 4 != 3;
            const int kv_base = cache_rows(i, target_capacity) * tp_kv;
            const int ch = sliding ? max_s_chunks : max_g_chunks;
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                auto s = r[k]->stream.get();
                const auto &l = r[k]->layers[i];
                r[k]->mul_decode(l.q, r[k]->q, hidden, width, tp_heads * dim);
                r[k]->mul_decode(l.k, r[k]->k, hidden, width, tp_kv);
                r[k]->mul_decode(l.v, r[k]->v, hidden, width, tp_kv);
                r[k]->mul_decode(l.gate, r[k]->gate, hidden, width, tp_heads * dim);
                r[k]->apply_lora_q8(l.lora_q, r[k]->q.data(), width);
                r[k]->apply_lora_q8(l.lora_k, r[k]->k.data(), width);
                r[k]->apply_lora_q8(l.lora_v, r[k]->v.data(), width);
                r[k]->apply_lora_q8(l.lora_gate, r[k]->gate.data(), width);
                qk_norm_rope_store_kv_tp_batch<<<dim3(tp_heads + 1, width), dim, 0, s>>>(
                    r[k]->q.data(), r[k]->k.data(), r[k]->v.data(), l.qnorm->data(), l.knorm->data(),
                    r[k]->rotation.data(), r[k]->keys.data() + kv_base, r[k]->vals.data() + kv_base,
                    r[k]->d_batch_pos.data(), r[k]->d_batch_slot.data(), sliding, r[k]->error.data());
                flash_tiles_tp_batch<<<dim3(width, ch, 1), 32, 0, s>>>(
                    r[k]->q.data(), r[k]->keys.data() + kv_base, r[k]->vals.data() + kv_base,
                    r[k]->attention.data(), r[k]->d_batch_pos.data(), r[k]->d_batch_slot.data(), attn_stride, sliding);
                if (!sliding && max_g_chunks > dim) {
                    flash_merge_long_tp_batch<<<dim3(tp_heads, width), flash_threads, 0, s>>>(
                        r[k]->attention.data(), r[k]->context.data(), r[k]->d_batch_pos.data(), attn_stride);
                } else {
                    flash_merge_tp_batch<<<dim3(tp_heads, width), dim, 0, s>>>(
                        r[k]->attention.data(), r[k]->context.data(), r[k]->d_batch_pos.data(), attn_stride, sliding);
                }
                const bool o_fused = l.lora_o && l.lora_o->rank <= fused_lora_max_rank;
                apply_gate_quantize<<<width * (tp_heads * dim / 256), 32, 0, s>>>(
                    r[k]->context.data(), r[k]->gate.data(), r[k]->powers.data(), r[k]->packed.data(), r[k]->error.data(),
                    o_fused ? l.lora_o->a.data() : nullptr, o_fused ? r[k]->lora_part_a.data() : nullptr,
                    o_fused ? l.lora_o->rank : 0, tp_heads * dim / 256);
                r[k]->mul_decode<_Float16>(l.o, r[k]->branch_a_h, tp_heads * dim, width, hidden);
                if (!o_fused) r[k]->apply_lora_q8(l.lora_o, r[k]->branch_a_h.data(), width);
            }
            ++barrier_seq;
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                auto s = r[k]->stream.get();
                const int peer = 1 - k;
                const auto &l = r[k]->layers[i];
                const bool o_fused = l.lora_o && l.lora_o->rank <= fused_lora_max_rank;
                p2p_barrier2<<<1, 1, 0, s>>>(flags, k, barrier_seq);
                p2p_sum2_post_norm_res_pre_norm_pack<_Float16><<<width, 256, 0, s>>>(
                    r[k]->x.data(), r[k]->branch_a_h.data(), r[peer]->branch_a_h.data(),
                    l.post->data(), l.pre_ff->data(), r[k]->packed.data(), r[k]->error.data(),
                    o_fused ? r[k]->lora_part_a.data() : nullptr,
                    o_fused ? r[peer]->lora_part_a.data() : nullptr,
                    o_fused ? l.lora_o->b.data() : nullptr,
                    o_fused ? l.lora_o->rank : 0,
                    o_fused ? (tp_heads * dim / 256) : 0,
                    o_fused ? l.lora_o->scale : 0.f);
                r[k]->mul_decode(l.ff_gate, r[k]->g, hidden, width, tp_ff);
                r[k]->mul_decode(l.up, r[k]->up, hidden, width, tp_ff);
                r[k]->apply_lora_q8(l.lora_ff_gate, r[k]->g.data(), width);
                r[k]->apply_lora_q8(l.lora_up, r[k]->up.data(), width);
                const bool d_fused = l.lora_down && l.lora_down->rank <= fused_lora_max_rank;
                activate_quantize<<<width * (tp_ff / 256), 32, 0, s>>>(
                    r[k]->g.data(), r[k]->up.data(), r[k]->packed.data(), r[k]->error.data(),
                    d_fused ? l.lora_down->a.data() : nullptr, d_fused ? r[k]->lora_part_b.data() : nullptr,
                    d_fused ? l.lora_down->rank : 0, tp_ff / 256);
                r[k]->mul_decode<_Float16>(l.down, r[k]->branch_b_h, tp_ff, width, hidden);
                if (!d_fused) r[k]->apply_lora_q8(l.lora_down, r[k]->branch_b_h.data(), width);
            }
            ++barrier_seq;
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                auto s = r[k]->stream.get();
                const int peer = 1 - k;
                const auto &l = r[k]->layers[i];
                const bool d_fused = l.lora_down && l.lora_down->rank <= fused_lora_max_rank;
                p2p_barrier2<<<1, 1, 0, s>>>(flags, k, barrier_seq);
                if (i + 1 < 52) {
                    p2p_sum2_post_norm_res_pre_norm_pack<_Float16><<<width, 256, 0, s>>>(
                        r[k]->x.data(), r[k]->branch_b_h.data(), r[peer]->branch_b_h.data(),
                        l.post_ff->data(), r[k]->layers[i + 1].pre->data(), r[k]->packed.data(), r[k]->error.data(),
                        d_fused ? r[k]->lora_part_b.data() : nullptr,
                        d_fused ? r[peer]->lora_part_b.data() : nullptr,
                        d_fused ? l.lora_down->b.data() : nullptr,
                        d_fused ? l.lora_down->rank : 0,
                        d_fused ? (tp_ff / 256) : 0,
                        d_fused ? l.lora_down->scale : 0.f);
                } else {
                    p2p_sum2_post_norm_res<_Float16><<<width, 256, 0, s>>>(
                        r[k]->x.data(), r[k]->branch_b_h.data(), r[peer]->branch_b_h.data(), l.post_ff->data(),
                        d_fused ? r[k]->lora_part_b.data() : nullptr,
                        d_fused ? r[peer]->lora_part_b.data() : nullptr,
                        d_fused ? l.lora_down->b.data() : nullptr,
                        d_fused ? l.lora_down->rank : 0,
                        d_fused ? (tp_ff / 256) : 0,
                        d_fused ? l.lora_down->scale : 0.f);
                }
            }
        }
        ++barrier_seq;
        h_ctrl->failed[0] = h_ctrl->failed[1] = 0;
        for (int k = 0; k < 2; ++k) {
            check(hipSetDevice(k));
            auto s = r[k]->stream.get();
            p2p_barrier2<<<1, 1, 0, s>>>(flags, k, barrier_seq);
            norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), r[k]->final_norm->data(),
                                            r[k]->work.data(), hidden, 1e-5f, false);
            quantize<<<width * (hidden / 256), 32, 0, s>>>(r[k]->work.data(), r[k]->packed.data(), r[k]->error.data());
            r[k]->mul_decode(r[k]->output_shard, r[k]->output, hidden, width, r[k]->v_cnt);
            for (int t = 0; t < width; ++t) {
                check(hipMemcpyAsync(staging.get() + size_t(t) * vocab + r[k]->v_off,
                                     r[k]->output.data() + size_t(t) * r[k]->v_cnt,
                                     size_t(r[k]->v_cnt) * sizeof(float), hipMemcpyDeviceToHost, s));
            }
            check(hipMemcpyAsync(&h_ctrl->failed[k], r[k]->error.data(), sizeof(int), hipMemcpyDeviceToHost, s));
        }
        for (int k = 0; k < 2; ++k) {
            check(hipSetDevice(k));
            r[k]->stream.sync();
        }
        check(hipSetDevice(0));
        require(!h_ctrl->failed[0] && !h_ctrl->failed[1], "nonfinite Glimmer TP batch activation or scale");
        return Row(staging.get(), staging.get() + size_t(width) * vocab);
    }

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

        const bool half_prefill = (width == block_size || width == 2 * block_size || width == 4 * block_size || width == prefill_rows);
        const bool fused_decode = (!wide_prompt(width) && width < block_size);

        // Fast HIP Graph path for common decode widths (1, 5, 8) across the full 256K context window.
        const int raw_g_chunks = (pos + width + flash_chunk - 1) / flash_chunk;
        const int max_g_cap = (target_capacity + flash_chunk - 1) / flash_chunk;
        const int g_chunks = std::min(max_g_cap, ((raw_g_chunks + 7) / 8) * 8);
        const int s_chunks = (std::min(pos + width, window + 15) + flash_chunk - 1) / flash_chunk;
        const int gslot = (width == 1) ? 0 : (width == 5) ? 1 : (width == 8) ? 2 : -1;
        if (gslot >= 0 && (projection == Projection::leaders || projection == Projection::shortlist)) {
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
                    r[k]->apply_lora_embed_dev(width);
                    norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), nullptr, r[k]->x.data(), hidden, 1e-5f, false);
                    norm_pack_hidden<<<width, 256, 0, s>>>(r[k]->x.data(), nullptr, nullptr, r[k]->layers[0].pre->data(),
                                                           r[k]->packed.data(), r[k]->error.data());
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
                        r[k]->apply_lora_q8(l.lora_q, r[k]->q.data(), width);
                        r[k]->apply_lora_q8(l.lora_k, r[k]->k.data(), width);
                        r[k]->apply_lora_q8(l.lora_v, r[k]->v.data(), width);
                        r[k]->apply_lora_q8(l.lora_gate, r[k]->gate.data(), width);
                        qk_norm_rope_store_kv_tp_dyn<<<dim3(tp_heads + 1, width), dim, 0, s>>>(
                            r[k]->q.data(), r[k]->k.data(), r[k]->v.data(), l.qnorm->data(), l.knorm->data(),
                            r[k]->rotation.data(), r[k]->keys.data() + kv_base, r[k]->vals.data() + kv_base,
                            r[k]->d_pos.data(), sliding, r[k]->error.data());
                        const int ch = sliding ? s_chunks : g_chunks;
                        if (!sliding && width > 1) {
                            flash_tiles_tp_dyn_shared<<<dim3(1, ch, 1), 32 * width, 0, s>>>(
                                r[k]->q.data(), r[k]->keys.data() + kv_base, r[k]->vals.data() + kv_base,
                                r[k]->attention.data(), r[k]->d_pos.data(), width, attn_stride);
                        } else {
                            flash_tiles_tp_dyn<<<dim3(width, ch, 1), 32, 0, s>>>(
                                r[k]->q.data(), r[k]->keys.data() + kv_base, r[k]->vals.data() + kv_base,
                                r[k]->attention.data(), r[k]->d_pos.data(), width, attn_stride, sliding);
                        }
                        if (!sliding && g_chunks > dim) {
                            flash_merge_long_tp_dyn<<<dim3(tp_heads, width), flash_threads, 0, s>>>(
                                r[k]->attention.data(), r[k]->context.data(), r[k]->d_pos.data(), width, attn_stride);
                        } else {
                            flash_merge_tp_dyn<<<dim3(tp_heads, width), dim, 0, s>>>(
                                r[k]->attention.data(), r[k]->context.data(), r[k]->d_pos.data(), width, attn_stride, sliding);
                        }
                        const bool o_fused = l.lora_o && l.lora_o->rank <= fused_lora_max_rank;
                        apply_gate_quantize<<<width * (tp_heads * dim / 256), 32, 0, s>>>(
                            r[k]->context.data(), r[k]->gate.data(), r[k]->powers.data(), r[k]->packed.data(), r[k]->error.data(),
                            o_fused ? l.lora_o->a.data() : nullptr, o_fused ? r[k]->lora_part_a.data() : nullptr,
                            o_fused ? l.lora_o->rank : 0, tp_heads * dim / 256);
                        r[k]->mul_decode<_Float16>(l.o, r[k]->branch_a_h, tp_heads * dim, width, hidden);
                        if (!o_fused) r[k]->apply_lora_q8(l.lora_o, r[k]->branch_a_h.data(), width);
                        p2p_barrier2_graph<<<1, 1, 0, s>>>(flags, k, r[k]->d_bar_base.data(), ++bk);
                        p2p_sum2_post_norm_res_pre_norm_pack<_Float16><<<width, 256, 0, s>>>(
                            r[k]->x.data(), r[k]->branch_a_h.data(), r[peer]->branch_a_h.data(),
                            l.post->data(), l.pre_ff->data(), r[k]->packed.data(), r[k]->error.data(),
                            o_fused ? r[k]->lora_part_a.data() : nullptr,
                            o_fused ? r[peer]->lora_part_a.data() : nullptr,
                            o_fused ? l.lora_o->b.data() : nullptr,
                            o_fused ? l.lora_o->rank : 0,
                            o_fused ? (tp_heads * dim / 256) : 0,
                            o_fused ? l.lora_o->scale : 0.f);
                        if (width == 1)
                            ff_gate_up_tp<1><<<2 * tp_ff_tiles, 128, 0, s>>>(
                                {l.ff_gate->data(), r[k]->g.data()}, {l.up->data(), r[k]->up.data()}, r[k]->packed.data());
                        else if (width == 5)
                            ff_gate_up_tp<5><<<2 * tp_ff_tiles, 128, 0, s>>>(
                                {l.ff_gate->data(), r[k]->g.data()}, {l.up->data(), r[k]->up.data()}, r[k]->packed.data());
                        else
                            ff_gate_up_tp<8><<<dim3(1, 2 * tp_ff_tiles), 128, 0, s>>>(
                                {l.ff_gate->data(), r[k]->g.data()}, {l.up->data(), r[k]->up.data()}, r[k]->packed.data());
                        r[k]->apply_lora_q8(l.lora_ff_gate, r[k]->g.data(), width);
                        r[k]->apply_lora_q8(l.lora_up, r[k]->up.data(), width);
                        const bool d_fused = l.lora_down && l.lora_down->rank <= fused_lora_max_rank;
                        activate_quantize<<<width * (tp_ff / 256), 32, 0, s>>>(
                            r[k]->g.data(), r[k]->up.data(), r[k]->packed.data(), r[k]->error.data(),
                            d_fused ? l.lora_down->a.data() : nullptr, d_fused ? r[k]->lora_part_b.data() : nullptr,
                            d_fused ? l.lora_down->rank : 0, tp_ff / 256);
                        r[k]->mul_decode<_Float16>(l.down, r[k]->branch_b_h, tp_ff, width, hidden);
                        if (!d_fused) r[k]->apply_lora_q8(l.lora_down, r[k]->branch_b_h.data(), width);
                        p2p_barrier2_graph<<<1, 1, 0, s>>>(flags, k, r[k]->d_bar_base.data(), ++bk);
                        if (i + 1 < 52) {
                            p2p_sum2_post_norm_res_pre_norm_pack<_Float16><<<width, 256, 0, s>>>(
                                r[k]->x.data(), r[k]->branch_b_h.data(), r[peer]->branch_b_h.data(),
                                l.post_ff->data(), r[k]->layers[i + 1].pre->data(), r[k]->packed.data(), r[k]->error.data(),
                                d_fused ? r[k]->lora_part_b.data() : nullptr,
                                d_fused ? r[peer]->lora_part_b.data() : nullptr,
                                d_fused ? l.lora_down->b.data() : nullptr,
                                d_fused ? l.lora_down->rank : 0,
                                d_fused ? (tp_ff / 256) : 0,
                                d_fused ? l.lora_down->scale : 0.f);
                        } else {
                            p2p_sum2_post_norm_res<_Float16><<<width, 256, 0, s>>>(
                                r[k]->x.data(), r[k]->branch_b_h.data(), r[peer]->branch_b_h.data(), l.post_ff->data(),
                                d_fused ? r[k]->lora_part_b.data() : nullptr,
                                d_fused ? r[peer]->lora_part_b.data() : nullptr,
                                d_fused ? l.lora_down->b.data() : nullptr,
                                d_fused ? l.lora_down->rank : 0,
                                d_fused ? (tp_ff / 256) : 0,
                                d_fused ? l.lora_down->scale : 0.f);
                        }
                    }
                    p2p_barrier2_graph<<<1, 1, 0, s>>>(flags, k, r[k]->d_bar_base.data(), ++bk);
                    norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), r[k]->final_norm->data(),
                                                    r[k]->work.data(), hidden, 1e-5f, false);
                    quantize<<<width * (hidden / 256), 32, 0, s>>>(r[k]->work.data(), r[k]->packed.data(), r[k]->error.data());
                    r[k]->mul_decode(r[k]->output_shard, r[k]->output, hidden, width, r[k]->v_cnt);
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
            h_ctrl->pos_slot[0] = pos;
            h_ctrl->pos_slot[1] = active_slot;
            h_ctrl->base = barrier_seq;
            std::memcpy(h_ctrl->tokens, batch.id, size_t(width) * sizeof(int));
            h_ctrl->failed[0] = h_ctrl->failed[1] = 0;
            barrier_seq += 105; // 52 * 2 + 1 barriers
            for (int k = 0; k < 2; ++k) {
                check(hipSetDevice(k));
                auto s = r[k]->stream.get();
                check(hipMemcpyAsync(r[k]->d_pos.data(), h_ctrl->pos_slot, 2 * sizeof(int), hipMemcpyHostToDevice, s));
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
            r[k]->apply_lora_embed_batch(batch, width);
            if (!vision_spans[active_slot].empty()) {
                for (const auto &vs : vision_spans[active_slot]) {
                    const int lo = std::max(pos, vs.start);
                    const int hi = std::min(pos + width, vs.start + vs.count);
                    if (lo < hi) {
                        const size_t dst_off = size_t(lo - pos) * hidden;
                        const size_t src_off = size_t(lo - vs.start) * hidden;
                        const size_t bytes = size_t(hi - lo) * hidden * sizeof(float);
                        if (k == 0) {
                            check(hipMemcpyAsync(r[0]->x.data() + dst_off, vs.d_emb->data() + src_off,
                                                 bytes, hipMemcpyDeviceToDevice, s));
                        } else {
                            check(hipMemcpyPeerAsync(r[1]->x.data() + dst_off, 1, vs.d_emb->data() + src_off, 0,
                                                     bytes, s));
                        }
                    }
                }
            }
            norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), nullptr, r[k]->x.data(), hidden, 1e-5f, false);
            if (half_prefill) {
                norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), r[k]->layers[0].pre->data(), r[k]->work.data(), hidden, 1e-5f, false);
                muse::pack_half(s, r[k]->work.data(), r[k]->half_strips.data(), hidden / 256, width, r[k]->error.data());
            }
        }

        for (int i = 0; i < 52; ++i) {
            const bool sliding = i % 4 != 3;
            const size_t kv_base = size_t(active_slot) * tp_slot_kv_elems + size_t(cache_rows(i, target_capacity)) * tp_kv;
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
                    muse::project_half_qkvg(s,
                        l.q->data(), r[k]->q.data(), tp_heads * dim / 16,
                        l.k->data(), r[k]->k.data(), tp_kv / 16,
                        l.v->data(), r[k]->v.data(), tp_kv / 16,
                        l.gate->data(), r[k]->gate.data(), tp_heads * dim / 16,
                        r[k]->half_strips.data(), hidden / 256, width);
                    r[k]->apply_lora_half(l.lora_q, r[k]->q.data(), width);
                    r[k]->apply_lora_half(l.lora_k, r[k]->k.data(), width);
                    r[k]->apply_lora_half(l.lora_v, r[k]->v.data(), width);
                    r[k]->apply_lora_half(l.lora_gate, r[k]->gate.data(), width);
                } else {
                    norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), l.pre->data(), r[k]->work.data(), hidden, 1e-5f, false);
                    quantize<<<width * (hidden / 256), 32, 0, s>>>(r[k]->work.data(), r[k]->packed.data(), r[k]->error.data());
                    if (width == 8) {
                        qkvg_tp<8><<<dim3(1, 2 * (tp_q_tiles + tp_kv_tiles)), 128, 0, s>>>(
                            {l.q->data(), r[k]->q.data()}, {l.k->data(), r[k]->k.data()},
                            {l.v->data(), r[k]->v.data()}, {l.gate->data(), r[k]->gate.data()}, r[k]->packed.data());
                    } else {
                        r[k]->mul_decode(l.q, r[k]->q, hidden, width, tp_heads * dim);
                        r[k]->mul_decode(l.k, r[k]->k, hidden, width, tp_kv);
                        r[k]->mul_decode(l.v, r[k]->v, hidden, width, tp_kv);
                        r[k]->mul_decode(l.gate, r[k]->gate, hidden, width, tp_heads * dim);
                    }
                    r[k]->apply_lora_q8(l.lora_q, r[k]->q.data(), width);
                    r[k]->apply_lora_q8(l.lora_k, r[k]->k.data(), width);
                    r[k]->apply_lora_q8(l.lora_v, r[k]->v.data(), width);
                    r[k]->apply_lora_q8(l.lora_gate, r[k]->gate.data(), width);
                }
                if (fused_decode) {
                    r[k]->apply_lora_q8(l.lora_q, r[k]->q.data(), width);
                    r[k]->apply_lora_q8(l.lora_k, r[k]->k.data(), width);
                    r[k]->apply_lora_q8(l.lora_v, r[k]->v.data(), width);
                    r[k]->apply_lora_q8(l.lora_gate, r[k]->gate.data(), width);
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
                    r[k]->apply_lora_half(l.lora_o, r[k]->branch_a.data(), width);
                } else {
                    apply_gate_quantize<<<width * (tp_heads * dim / 256), 32, 0, s>>>(
                        r[k]->context.data(), r[k]->gate.data(), r[k]->powers.data(), r[k]->packed.data(), r[k]->error.data());
                    r[k]->mul_decode(l.o, r[k]->branch_a, tp_heads * dim, width, hidden);
                    r[k]->apply_lora_q8(l.lora_o, r[k]->branch_a.data(), width);
                }
            }

            // 2. All-Reduce #1 + Post-Attn Norm + Pre-FFN Norm + FFN
            if (half_prefill) {
                const int blks = width * (hidden / 32);
                ++barrier_seq;
                for (int k = 0; k < 2; ++k) {
                    check(hipSetDevice(k));
                    auto s = r[k]->stream.get();
                    const int peer = 1 - k;
                    const auto &l = r[k]->layers[i];
                    f32_to_q8_comm<<<(blks + 7) / 8, 256, 0, s>>>(r[k]->branch_a.data(), r[k]->comm_send_a.data(), blks);
                    p2p_barrier2<<<1, 1, 0, s>>>(flags, k, barrier_seq);
                    p2p_sum2_q8_post_norm_res_pack_half<<<width, 256, 0, s>>>(
                        r[k]->x.data(), r[k]->branch_a.data(), r[peer]->comm_send_a.data(),
                        l.post->data(), l.pre_ff->data(), r[k]->half_strips.data(), r[k]->error.data());
                    muse::project_half_pair(s,
                        l.ff_gate->data(), r[k]->g.data(), tp_ff / 16,
                        l.up->data(), r[k]->up.data(), tp_ff / 16,
                        r[k]->half_strips.data(), hidden / 256, width);
                    r[k]->apply_lora_half(l.lora_ff_gate, r[k]->g.data(), width);
                    r[k]->apply_lora_half(l.lora_up, r[k]->up.data(), width);
                    muse::activate_pack_half(s, r[k]->g.data(), r[k]->up.data(), r[k]->half_strips.data(),
                                             tp_ff / 256, width, r[k]->error.data());
                    r[k]->mul_prefill_half(l.down, r[k]->branch_b, tp_ff, width, hidden);
                    r[k]->apply_lora_half(l.lora_down, r[k]->branch_b.data(), width);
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
                        r[k]->apply_lora_q8(l.lora_ff_gate, r[k]->g.data(), width);
                        r[k]->apply_lora_q8(l.lora_up, r[k]->up.data(), width);
                        activate_quantize<<<width * (tp_ff / 256), 32, 0, s>>>(
                            r[k]->g.data(), r[k]->up.data(), r[k]->packed.data(), r[k]->error.data());
                        r[k]->mul_decode(l.down, r[k]->branch_b, tp_ff, width, hidden);
                        r[k]->apply_lora_q8(l.lora_down, r[k]->branch_b.data(), width);
                    } else {
                        p2p_sum2_post_norm_res<<<width, 256, 0, s>>>(
                            r[k]->x.data(), r[k]->branch_a.data(), r[peer]->branch_a.data(), l.post->data());
                        norm_rows<<<width, 256, 0, s>>>(r[k]->x.data(), l.pre_ff->data(), r[k]->work.data(), hidden, 1e-5f, false);
                        quantize<<<width * (hidden / 256), 32, 0, s>>>(r[k]->work.data(), r[k]->packed.data(), r[k]->error.data());
                        r[k]->mul_decode(l.ff_gate, r[k]->g, hidden, width, tp_ff);
                        r[k]->mul_decode(l.up, r[k]->up, hidden, width, tp_ff);
                        r[k]->apply_lora_q8(l.lora_ff_gate, r[k]->g.data(), width);
                        r[k]->apply_lora_q8(l.lora_up, r[k]->up.data(), width);
                        activate_quantize<<<width * (tp_ff / 256), 32, 0, s>>>(
                            r[k]->g.data(), r[k]->up.data(), r[k]->packed.data(), r[k]->error.data());
                        r[k]->mul_decode(l.down, r[k]->branch_b, tp_ff, width, hidden);
                        r[k]->apply_lora_q8(l.lora_down, r[k]->branch_b.data(), width);
                    }
                }
            }

            // 3. All-Reduce #2 + Post-FFN Norm + Residual (+ next layer Pre-Attn Norm + pack_half)
            if (half_prefill) {
                const int blks = width * (hidden / 32);
                ++barrier_seq;
                for (int k = 0; k < 2; ++k) {
                    check(hipSetDevice(k));
                    auto s = r[k]->stream.get();
                    const int peer = 1 - k;
                    const auto &l = r[k]->layers[i];
                    f32_to_q8_comm<<<(blks + 7) / 8, 256, 0, s>>>(r[k]->branch_b.data(), r[k]->comm_send_b.data(), blks);
                    p2p_barrier2<<<1, 1, 0, s>>>(flags, k, barrier_seq);
                    if (i + 1 < 52) {
                        p2p_sum2_q8_post_norm_res_pack_half<<<width, 256, 0, s>>>(
                            r[k]->x.data(), r[k]->branch_b.data(), r[peer]->comm_send_b.data(),
                            l.post_ff->data(), r[k]->layers[i + 1].pre->data(), r[k]->half_strips.data(), r[k]->error.data());
                    } else {
                        sum_f32_q8_post_norm_res<<<width, 256, 0, s>>>(
                            r[k]->x.data(), r[k]->branch_b.data(), r[peer]->comm_send_b.data(), l.post_ff->data());
                    }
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
                r[k]->mul_decode(r[k]->output_shard, r[k]->output, hidden, head_w, r[k]->v_cnt);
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

// Vocab-sharded draft_top for TP=2 DFlash2 LM head (each GPU handles half of vocab in parallel).
template<int Tiles>
static __global__ void draft_top_tp(const float *input, DraftKey *output, int v_cnt, int v_off) {
    constexpr int stride = Tiles * 32;
    constexpr int count = (101024 + stride - 1) / stride;
    int lane = threadIdx.x, tile = blockIdx.x, row = blockIdx.y;
    DraftKey keys[count]{};
#pragma unroll
    for (int i = 0; i < count; ++i) {
        int j = 32 * tile + lane + i * stride;
        if (j < v_cnt) keys[i] = draft_key(input[size_t(row) * v_cnt + j], v_off + j);
    }
    for (int k = 0; k < retained; ++k) {
        DraftKey best = 0;
#pragma unroll
        for (auto x : keys) if (x > best) best = x;
#pragma unroll
        for (int step = 16; step; step /= 2) {
            auto x = __shfl_xor(best, step);
            if (x > best) best = x;
        }
        if (!lane) output[(row * Tiles + tile) * retained + k] = best;
#pragma unroll
        for (auto &x : keys) if (x == best) x = 0;
    }
}

// Final 16-tile -> 1-tile reduction for TP=2 sharded draft LM head (16 * retained = 256 keys/row).
static __global__ void draft_top_16(const DraftKey *input, DraftKey *output) {
    constexpr int width = 16 * retained;
    constexpr int count = width / 32;
    int lane = threadIdx.x, row = blockIdx.y;
    DraftKey keys[count];
#pragma unroll
    for (int i = 0; i < count; ++i)
        keys[i] = input[row * width + lane + i * 32];
    for (int k = 0; k < retained; ++k) {
        DraftKey best = 0;
#pragma unroll
        for (auto x : keys) if (x > best) best = x;
#pragma unroll
        for (int step = 16; step; step /= 2) {
            auto x = __shfl_xor(best, step);
            if (x > best) best = x;
        }
        if (!lane) output[row * retained + k] = best;
#pragma unroll
        for (auto &x : keys) if (x == best) x = 0;
    }
}

// Fused DFlash2 mix(side=0) + quantize (eliminates 10 launches & 10 global round-trips per draft round).
static __global__ void draft_mix_quantize(const float *__restrict__ src, const float *__restrict__ base,
                                          const float *__restrict__ dynamic, Activation *__restrict__ packed, int *error,
                                          int slot_w = 0) {
    constexpr int blocks = hidden / 256;
    const int token = blockIdx.x, tok = token / blocks, blk = token % blocks, lane = threadIdx.x;
    float x[8], peak = 0.f;
    int first = 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = blk * 256 + i * 32 + lane;
        const float v = convolve(src, base, dynamic, tok, j, 0, slot_w);
        x[i] = v;
        if (!isfinite(v)) atomicExch(error, 1);
        else if (fabsf(v) > fabsf(peak) || (fabsf(v) == fabsf(peak) && i * 32 + lane < first)) {
            peak = v;
            first = i * 32 + lane;
        }
    }
    for (int i = 16; i; i /= 2) {
        const float p = __shfl_xor(peak, i);
        const int j = __shfl_xor(first, i);
        if (fabsf(p) > fabsf(peak) || (fabsf(p) == fabsf(peak) && j < first)) { peak = p; first = j; }
    }
    float factor = peak == 0.f ? 0.f : __fdiv_rn(-127.f, peak);
    if (!isfinite(factor)) { atomicExch(error, 1); factor = 0.f; }
    if (!lane) packed[token].d = factor == 0.f ? 0.f : __fdiv_rn(1.f, factor);
    __shared__ int s[8][32];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        s[i][lane] = isfinite(x[i]) ? __float2int_rn(x[i] * factor) : 0;
    __syncthreads();
    for (int g = lane / 8; g < 8; g += 4) {
        uint32_t word = 0;
        for (int i = 0; i < 4; ++i) word |= uint32_t(uint8_t(s[g][lane % 8 + 8 * i])) << (8 * i);
        packed[token].lane[lane % 8][g / 4].word[g % 4] = word;
    }
    int sum = 0;
    for (int i = 0; i < 8; ++i) sum += s[lane / 4][lane % 4 + i * 4];
    sum += __shfl_xor(sum, 2);
    sum += __shfl_xor(sum, 1);
    uint32_t bytes = uint16_t(sum);
    bytes |= __shfl_xor(bytes, 4) << 16;
    uint32_t lo = (bytes & 255) | ((bytes >> 8) & 0xff00);
    uint32_t hi = ((bytes >> 8) & 255) | ((bytes >> 16) & 0xff00);
    lo |= __shfl_xor(lo, 8) << 16;
    hi |= __shfl_xor(hi, 8) << 16;
    if (!(lane % 16)) {
        packed[token].lo[lane / 16] = lo;
        packed[token].hi[lane / 16] = hi;
    }
}

// Fused DFlash2 mix(side=1) + residual add into x + next RMS-norm (eliminates 20 launches & round-trips/round).
static __global__ void draft_mix_add_norm(float *__restrict__ x, const float *__restrict__ branch,
                                          const float *__restrict__ base, const float *__restrict__ dynamic,
                                          const float *__restrict__ gamma, float *__restrict__ out, int slot_w = 0) {
    const int tok = blockIdx.x, tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    __shared__ double parts[8];
    __shared__ float scale;
    float xv[hidden / 256];
    double sum = 0;
#pragma unroll
    for (int k = 0; k < hidden / 256; ++k) {
        const int j = k * 256 + tid;
        const float xi = x[tok * hidden + j] + convolve(branch, base, dynamic, tok, j, 1, slot_w);
        x[tok * hidden + j] = xi;
        xv[k] = xi;
        sum += double(xi) * double(xi);
    }
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i);
    if (!lane) parts[wave] = sum;
    __syncthreads();
    if (!tid) {
        sum = 0;
        for (int i = 0; i < 8; ++i) sum += parts[i];
        double mean = sum / hidden;
        scale = __fdiv_rn(1.f, float(__dsqrt_rn(double(float(mean) + 1e-5f))));
    }
    __syncthreads();
    const float sc = scale;
#pragma unroll
    for (int k = 0; k < hidden / 256; ++k) {
        const int j = k * 256 + tid;
        out[tok * hidden + j] = (xv[k] * sc) * gamma[j];
    }
}

// Dynamic control block for HIP-graphed TpDraft::propose() and propose_batch().
struct DraftCtrl {
    int anchor;
    int encoded;
    uint32_t bar_base;
    int slot;
    int batch_anchors[4];
    int batch_encoded[4];
    int batch_slots[4];
};

static __global__ void draft_lookup_batch_dev(const Q4 *__restrict__ table, float *__restrict__ x,
                                              const DraftCtrl *__restrict__ ctrl, int slot_w) {
    constexpr int blocks = hidden / 256;
    const int row = blockIdx.y, col = blockIdx.x;
    const int bi = row / slot_w, lt = row % slot_w;
    const int id = (lt == 0) ? ctrl->batch_anchors[bi] : mask_token;
    const Q4 &q = table[id * blocks + col];
    const int g = threadIdx.x / 32, j = threadIdx.x % 32;
    x[(row * blocks + col) * 256 + threadIdx.x] =
        float(q.d) * scale(q, g) * code(q, g, j) - float(q.minimum) * minimum(q, g);
}

static __global__ void draft_qk_norm_rope_store_batch(float *__restrict__ q, const float *__restrict__ k_in,
                                                      const float *__restrict__ v_in, const float *__restrict__ qn,
                                                      const float *__restrict__ kn, const float *__restrict__ rot_base,
                                                      _Float16 *__restrict__ keys, _Float16 *__restrict__ vals,
                                                      const DraftCtrl *__restrict__ ctrl, int slot_w, int *error) {
    const int tid = threadIdx.x, tok = blockIdx.y, blk = blockIdx.x;
    const int bi = tok / slot_w, lt = tok % slot_w;
    const int pos = ctrl->batch_encoded[bi];
    const bool is_q = blk < heads;
    const int h = is_q ? blk : (blk - heads);
    float *q_row = is_q ? q + (tok * heads + h) * dim : nullptr;
    const float *src = is_q ? q_row : k_in + (tok * 8 + h) * dim;
    const float *gamma = is_q ? qn : kn;
    const float val = src[tid];
    __shared__ double parts[4];
    __shared__ float sc, sh[dim];
    double sum = double(val) * double(val);
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i);
    if (!(tid % 32)) parts[tid / 32] = sum;
    __syncthreads();
    if (!tid) {
        sum = (parts[0] + parts[1]) + (parts[2] + parts[3]);
        double mean = sum / dim;
        sc = __fdiv_rn(1.f, float(__dsqrt_rn(double(float(mean) + 1e-5f))));
    }
    __syncthreads();
    sh[tid] = (val * sc) * gamma[tid];
    __syncthreads();
    const int j = tid & (dim / 2 - 1);
    const float *rot = rot_base + size_t(pos + lt) * dim + 2 * j;
    const float a = sh[j], b = sh[j + dim / 2];
    const float out_v = (tid < dim / 2) ? (a * rot[0] - b * rot[1]) : (a * rot[1] + b * rot[0]);
    if (is_q) {
        q_row[tid] = out_v;
    } else {
        const size_t slot_off = size_t(ctrl->batch_slots[bi]) * 5 * ring_size * draft_kv;
        const int slot = cache_slot(pos + lt, true);
        const int kv_j = h * dim + tid;
        const _Float16 kv_k = _Float16(out_v);
        const _Float16 kv_v = _Float16(v_in[tok * draft_kv + kv_j]);
        if (!isfinite(float(kv_k)) || !isfinite(float(kv_v))) atomicExch(error, 1);
        keys[slot_off + cache_half(slot, kv_j, false, 8)] = kv_k;
        vals[slot_off + cache_half(slot, kv_j, true, 8)] = kv_v;
    }
}

static __global__ void flash_tiles_draft_batch(const float *__restrict__ query, const _Float16 *__restrict__ keys,
                                               const _Float16 *__restrict__ vals, float *__restrict__ scratch,
                                               const DraftCtrl *__restrict__ ctrl, int slot_w, int max_rows) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int bi = int(blockIdx.x) / max_rows;
    const int rx = int(blockIdx.x) % max_rows;
    const int encoded = ctrl->batch_encoded[bi];
    if (rx >= ((encoded + 1) % 4 + slot_w + 3) / 4) return;
    const size_t slot_off = size_t(ctrl->batch_slots[bi]) * 5 * ring_size * draft_kv;
    keys += slot_off;
    vals += slot_off;
    Attention a{encoded, slot_w, draft_flash_stride(target_capacity), 8, true, false};
    constexpr int Groups = 8, per_group = heads / Groups, rows = 16 / per_group;
    const int group = blockIdx.z, r = threadIdx.x % 16, half = threadIdx.x / 16 * 8;
    const int row = rx * rows + r / per_group - (a.pos + 1) % rows;
    const int lt = min(max(row, 0), a.width - 1);
    const int end = a.end(lt), first = end - a.length(lt), begin = first / 16 * 16 + blockIdx.y * flash_chunk;
    if (begin >= end) return;
    const int tok = bi * slot_w + lt;
    const int head = tok * heads + group * per_group + r % per_group;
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
        const int base = (cache_slot(tile, a.sliding) / 16 * Groups + group) * 16 * dim;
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
    if (row >= 0 && row < a.width) {
        float *record = scratch + head * a.stride + blockIdx.y * flash_record;
#pragma unroll
        for (int k = 0; k < 8; ++k) __builtin_memcpy(record + k * 16 + half, &acc[k], sizeof(Float8));
        if (!half) {
            record[dim] = peak;
            record[dim + 1] = sum;
        }
    }
}

static __global__ void flash_merge_draft_batch(const float *__restrict__ scratch, float *__restrict__ out,
                                               const DraftCtrl *__restrict__ ctrl, int slot_w) {
    const int tok = blockIdx.y, bi = tok / slot_w, lt = tok % slot_w;
    Attention a{ctrl->batch_encoded[bi], slot_w, draft_flash_stride(target_capacity), 8, true, false};
    const int head = tok * heads + blockIdx.x, j = threadIdx.x;
    const int end = a.end(lt), begin = (end - a.length(lt)) / 16 * 16;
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

static __global__ void draft_lookup_dev(const Q4 *__restrict__ table, float *__restrict__ x,
                                        const DraftCtrl *__restrict__ ctrl) {
    constexpr int blocks = hidden / 256;
    const int row = blockIdx.y, col = blockIdx.x;
    const int id = (row == 0) ? ctrl->anchor : mask_token;
    const Q4 &q = table[id * blocks + col];
    const int g = threadIdx.x / 32, j = threadIdx.x % 32;
    x[(row * blocks + col) * 256 + threadIdx.x] =
        float(q.d) * scale(q, g) * code(q, g, j) - float(q.minimum) * minimum(q, g);
}

// Fuses Q-norm + NeoX RoPE (blocks 0..31) and K-norm + NeoX RoPE + store_kv<8> (blocks 32..39) into 1 kernel!
static __global__ void draft_qk_norm_rope_store_dyn(float *__restrict__ q, const float *__restrict__ k_in,
                                                    const float *__restrict__ v_in, const float *__restrict__ qn,
                                                    const float *__restrict__ kn, const float *__restrict__ rot_base,
                                                    _Float16 *__restrict__ keys, _Float16 *__restrict__ vals,
                                                    const DraftCtrl *__restrict__ ctrl, int *error) {
    const int pos = ctrl->encoded;
    const int tid = threadIdx.x, tok = blockIdx.y, blk = blockIdx.x;
    const bool is_q = blk < heads;
    const int h = is_q ? blk : (blk - heads);
    float *q_row = is_q ? q + (tok * heads + h) * dim : nullptr;
    const float *src = is_q ? q_row : k_in + (tok * 8 + h) * dim;
    const float *gamma = is_q ? qn : kn;
    const float val = src[tid];
    __shared__ double parts[4];
    __shared__ float sc, sh[dim];
    double sum = double(val) * double(val);
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i);
    if (!(tid % 32)) parts[tid / 32] = sum;
    __syncthreads();
    if (!tid) {
        sum = (parts[0] + parts[1]) + (parts[2] + parts[3]);
        double mean = sum / dim;
        sc = __fdiv_rn(1.f, float(__dsqrt_rn(double(float(mean) + 1e-5f))));
    }
    __syncthreads();
    sh[tid] = (val * sc) * gamma[tid];
    __syncthreads();
    const int j = tid & (dim / 2 - 1);
    const float *rot = rot_base + size_t(pos + tok) * dim + 2 * j;
    const float a = sh[j], b = sh[j + dim / 2];
    const float out_v = (tid < dim / 2) ? (a * rot[0] - b * rot[1]) : (a * rot[1] + b * rot[0]);
    if (is_q) {
        q_row[tid] = out_v;
    } else {
        const size_t slot_off = size_t(ctrl->slot) * 5 * ring_size * draft_kv;
        const int slot = cache_slot(pos + tok, true);
        const int kv_j = h * dim + tid;
        const _Float16 kv_k = _Float16(out_v);
        const _Float16 kv_v = _Float16(v_in[tok * draft_kv + kv_j]);
        if (!isfinite(float(kv_k)) || !isfinite(float(kv_v))) atomicExch(error, 1);
        keys[slot_off + cache_half(slot, kv_j, false, 8)] = kv_k;
        vals[slot_off + cache_half(slot, kv_j, true, 8)] = kv_v;
    }
}

static __global__ void flash_tiles_draft_dyn(const float *__restrict__ query, const _Float16 *__restrict__ keys,
                                             const _Float16 *__restrict__ vals, float *__restrict__ scratch,
                                             const DraftCtrl *__restrict__ ctrl, int width) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int encoded = ctrl->encoded;
    if (int(blockIdx.x) >= ((encoded + 1) % 4 + width + 3) / 4) return;
    const size_t slot_off = size_t(ctrl->slot) * 5 * ring_size * draft_kv;
    keys += slot_off;
    vals += slot_off;
    Attention a{encoded, width, draft_flash_stride(target_capacity), 8, true, false};
    constexpr int Groups = 8, per_group = heads / Groups, rows = 16 / per_group;
    const int group = blockIdx.z, r = threadIdx.x % 16, half = threadIdx.x / 16 * 8;
    const int row = int(blockIdx.x) * rows + r / per_group - (a.pos + 1) % rows;
    const int t = min(max(row, 0), a.width - 1);
    const int end = a.end(t), first = end - a.length(t), begin = first / 16 * 16 + blockIdx.y * flash_chunk;
    if (begin >= end) return;
    const int head = t * heads + group * per_group + r % per_group;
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
        const int base = (cache_slot(tile, a.sliding) / 16 * Groups + group) * 16 * dim;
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
    if (row != t) return;
    float *record = scratch + head * a.stride + blockIdx.y * flash_record;
#pragma unroll
    for (int k = 0; k < 8; ++k) __builtin_memcpy(record + k * 16 + half, &acc[k], sizeof(Float8));
    if (!half) {
        record[dim] = peak;
        record[dim + 1] = sum;
    }
}

static __global__ void flash_merge_draft_dyn(const float *__restrict__ scratch, float *__restrict__ out,
                                             const DraftCtrl *__restrict__ ctrl, int width) {
    Attention a{ctrl->encoded, width, draft_flash_stride(target_capacity), 8, true, false};
    const int t = blockIdx.y, head = t * heads + blockIdx.x, j = threadIdx.x;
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

static __global__ void p2p_copy_u32(uint32_t *__restrict__ dst, const uint32_t *__restrict__ src, int words) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) dst[i] = src[i];
}

// Fused TP=2 draft FFN direct-BAR FP16 sum + mix(side=1) + residual add + next RMS-norm!
static __global__ void draft_p2p_sum2_mix_add_norm(float *__restrict__ x, const _Float16 *__restrict__ b0,
                                                   const _Float16 *__restrict__ b1, const float *__restrict__ base,
                                                   const float *__restrict__ dynamic, const float *__restrict__ gamma,
                                                   float *__restrict__ out, int slot_w = 0) {
    const int tok = blockIdx.x, tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const bool has_prev = slot_w > 0 ? ((tok % slot_w) != 0) : (tok != 0);
    const float *dyn = dynamic + tok * coefficients + 2 * groups;
    const float *base0 = base + 2 * hidden;
    const float *base1 = base + 3 * hidden;
    __shared__ double parts[8];
    __shared__ float scale;
    float xv[hidden / 256];
    double sum = 0;
#pragma unroll
    for (int k = 0; k < hidden / 256; ++k) {
        const int j = k * 256 + tid;
        const int g = j >> 4;
        const float cur_b = float(b0[tok * hidden + j]) + float(b1[tok * hidden + j]);
        const float prev_b = has_prev ? (float(b0[(tok - 1) * hidden + j]) + float(b1[(tok - 1) * hidden + j])) : 0.f;
        const float mixed = (base0[j] + dyn[g]) * cur_b + (base1[j] + dyn[groups + g]) * prev_b;
        const float xi = x[tok * hidden + j] + mixed;
        x[tok * hidden + j] = xi;
        xv[k] = xi;
        sum += double(xi) * double(xi);
    }
    for (int i = 16; i; i /= 2) sum += __shfl_xor(sum, i);
    if (!lane) parts[wave] = sum;
    __syncthreads();
    if (!tid) {
        sum = 0;
        for (int i = 0; i < 8; ++i) sum += parts[i];
        double mean = sum / hidden;
        scale = __fdiv_rn(1.f, float(__dsqrt_rn(double(float(mean) + 1e-5f))));
    }
    __syncthreads();
    const float sc = scale;
#pragma unroll
    for (int k = 0; k < hidden / 256; ++k) {
        const int j = k * 256 + tid;
        out[tok * hidden + j] = (xv[k] * sc) * gamma[j];
    }
}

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
    struct LayerR1 {
        Matrix gate, up, down;
    };
    TpTarget &target;
    TpRank &d; // rank 0
    std::unique_ptr<Buffer<uint16_t>> selector_gate;
    Selector selector;
    Matrix fc;
    Gamma enc, final_norm;
    std::vector<Layer> layers;
    std::vector<LayerR1> layers_r1;
    static constexpr int B = prefill_rows;
    static constexpr int layer_stride = ring_size * draft_kv;
    Buffer<_Float16> keys, vals;
    // Draft-only scratch (full 32 heads / 19968 ff on rank 0 — small!).
    Vector q_buf, k_buf, v_buf, ctx_buf, attn_buf, g_buf, up_buf, dyn, projected;
    Buffer<Activation> draft_packed;
    Buffer<DraftKey> tiles, merged;
    std::unique_ptr<Buffer<DraftKey>> tiles_r1, merged_r1; // rank-1 TP=2 draft LM head top-k buffers
    Buffer<DraftCtrl> d_ctrl;
    DraftCtrl *h_ctrl = nullptr;
    DraftKey *h_keys0 = nullptr, *h_keys1 = nullptr;
    float *h_gate = nullptr;
    int *h_failed = nullptr;
    struct DraftGraph {
        hipGraphExec_t g0 = nullptr, g1 = nullptr;
        int n = 0, chunks = 0, b = 1;
        void clear() {
            if (g0) { hip::cleanup(hipGraphExecDestroy(g0)); g0 = nullptr; }
            if (g1) { hip::cleanup(hipGraphExecDestroy(g1)); g1 = nullptr; }
            n = chunks = 0; b = 1;
        }
    };
    DraftGraph dgraph[8];
    int dgraph_next = 0;

    std::unique_ptr<Buffer<_Float16>> checkpoint[4];
    int saved_rows[4]{};
    int encoded = 0;
    int active_slot = 0;
    int saved_encoded[4]{};
    static constexpr size_t sliding_group_tp = cache_rows(3, target_capacity) * tp_kv;
    static constexpr size_t ring_elements = 2 * (2 * 13 * sliding_group_tp + 5 * ring_size * draft_kv);
    static_assert(ring_elements * sizeof(_Float16) == 139198464);

    struct HostCheckpoint {
        std::unique_ptr<_Float16[]> data;
        int rows = 0;
    };
    static constexpr int host_step_min = 2048;
    static constexpr int host_slots = (target_capacity - 1) / host_step_min;
    HostCheckpoint host[4][host_slots];

    void copy_rings(bool restore) {
        require(checkpoint[active_slot] && target.size() == encoded && encoded > 0 && encoded % prefill_rows == 0,
                "Glimmer TP ring checkpoint position");
        check(hipSetDevice(0));
        auto *saved = checkpoint[active_slot]->data();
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
        const size_t t_base = size_t(active_slot) * tp_slot_kv_elems;
        for (int rk = 0; rk < 2; ++rk) {
            for (auto *buf : {&target.r[rk]->keys, &target.r[rk]->vals})
                for (int i = 0; i < 52; i += 4)
                    copy_rank(rk, buf->data() + t_base + cache_rows(i, target_capacity) * tp_kv, sliding_group_tp);
        }
        const size_t d_base = size_t(active_slot) * 5 * layer_stride;
        const size_t d_cnt = size_t(5) * layer_stride;
        for (auto *buf : {&keys, &vals}) copy_rank(0, buf->data() + d_base, d_cnt);
        if (restore) {
            target.r[0]->stream.sync();
        }
    }

    size_t spill_elements(int anchor) const {
        require(checkpoint[active_slot] && checkpoint[active_slot]->size() == ring_elements && anchor > 0 &&
                anchor < target_capacity && anchor % prefill_rows == 0, "Glimmer TP spill geometry");
        return ring_elements + 2 * 2 * (52 / 4) * size_t(anchor) * tp_kv;
    }

    void copy_spill(_Float16 *host_data, int anchor, bool restore) {
        check(hipSetDevice(0));
        auto s0 = target.r[0]->stream.get();
        check(hipMemcpyWithStream(restore ? checkpoint[active_slot]->data() : host_data,
                                  restore ? host_data : checkpoint[active_slot]->data(),
                                  ring_elements * sizeof(_Float16),
                                  restore ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, s0));
        host_data += ring_elements;
        const size_t t_base = size_t(active_slot) * tp_slot_kv_elems;
        for (int rk = 0; rk < 2; ++rk) {
            check(hipSetDevice(rk));
            auto sr = target.r[rk]->stream.get();
            for (auto *buf : {&target.r[rk]->keys, &target.r[rk]->vals})
                for (int i = 3; i < 52; i += 4) {
                    const size_t cnt = size_t(anchor) * tp_kv;
                    auto *dev = buf->data() + t_base + size_t(cache_rows(i, target_capacity)) * tp_kv;
                    check(hipMemcpyWithStream(restore ? dev : host_data, restore ? host_data : dev,
                                              cnt * sizeof(_Float16),
                                              restore ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, sr));
                    host_data += cnt;
                }
        }
        check(hipSetDevice(0));
    }

    template<typename OutT = float>
    void draft_mul(const Matrix &w, Buffer<OutT> &dest, int cols, int width, int out_rows) {
        const int blocks = cols / 256;
        auto s = d.stream.get();
        auto launch = [&](auto tag) {
            constexpr int N = decltype(tag)::value;
            dim3 grid(out_rows / 16, (width + N - 1) / N);
            if constexpr (N == 8) {
                dim3 adj(grid.y, grid.x);
                glimmer_dot<N, OutT><<<adj, 128, 0, s>>>(w->data(), draft_packed.data(), dest.data(), blocks, width, grid.x * 16);
            } else {
                glimmer_dot<N, OutT><<<grid, 128, 0, s>>>(w->data(), draft_packed.data(), dest.data(), blocks, width);
            }
        };
        if (width == 1) launch(std::integral_constant<int, 1>{});
        else if (width == 2) launch(std::integral_constant<int, 2>{});
        else if (width <= 4) launch(std::integral_constant<int, 4>{});
        else if (width == 5) launch(std::integral_constant<int, 5>{});
        else if (width == 9) launch(std::integral_constant<int, 9>{});
        else launch(std::integral_constant<int, 8>{});
    }

    void store(int i, int pos, int width, bool use_half = false) {
        const auto &l = layers[i];
        auto s = d.stream.get();
        if (use_half) {
            muse::project_half(s, draft_kv / 16, l.k->data(), d.half_strips.data(), k_buf.data(), hidden / 256, width);
            muse::project_half(s, draft_kv / 16, l.v->data(), d.half_strips.data(), v_buf.data(), hidden / 256, width);
        } else {
            draft_mul(l.k, k_buf, hidden, width, draft_kv);
            draft_mul(l.v, v_buf, hidden, width, draft_kv);
        }
        norm_rows<<<width * (draft_kv / dim), 256, 0, s>>>(k_buf.data(), l.kn->data(), k_buf.data(), dim, 1e-5f, false);
        draft_rope<<<dim3(8, width), dim / 2, 0, s>>>(k_buf.data(), d.rotation.data() + pos * dim);
        const size_t off = (size_t(active_slot) * 5 + i) * layer_stride;
        store_kv<8><<<width, draft_kv, 0, s>>>(keys.data() + off, vals.data() + off, k_buf.data(), v_buf.data(),
                                               pos, true, d.error.data());
    }

    void inject_from(int tap_row_offset, int keep) {
        check(hipSetDevice(0));
        require(keep > 0 && keep <= prefill_rows, "Glimmer TP draft prefix");
        auto s = d.stream.get();
        check(hipMemsetAsync(d.error.data(), 0, 4, s));
        const float *taps_ptr = d.taps.data() + size_t(tap_row_offset) * features;
        const bool use_half = (keep == 4 * block_size || keep == prefill_rows);
        if (use_half) {
            muse::pack_half(s, taps_ptr, d.half_strips.data(), features / 256, keep, d.error.data());
            muse::project_half(s, hidden / 16, fc->data(), d.half_strips.data(), d.work.data(), features / 256, keep);
            norm_rows<<<keep, 256, 0, s>>>(d.work.data(), enc->data(), d.work.data(), hidden, 1e-5f, false);
            muse::pack_half(s, d.work.data(), d.half_strips.data(), hidden / 256, keep, d.error.data());
            for (int i = 0; i < 5; ++i) store(i, encoded, keep, true);
        } else {
            quantize<<<keep * (features / 256), 32, 0, s>>>(taps_ptr, draft_packed.data(), d.error.data());
            draft_mul(fc, d.work, features, keep, hidden);
            norm_rows<<<keep, 256, 0, s>>>(d.work.data(), enc->data(), d.work.data(), hidden, 1e-5f, false);
            quantize<<<keep * (hidden / 256), 32, 0, s>>>(d.work.data(), draft_packed.data(), d.error.data());
            for (int i = 0; i < 5; ++i) store(i, encoded, keep, false);
        }
        encoded += keep;
    }

    void inject() {
        const int keep = target.size() - encoded;
        inject_from(0, keep);
    }

public:
    TpDraft(TpTarget &t, const char *path, Source &src)
        : target(t), d(*t.r[0]), selector(src),
          keys(size_t(t.num_slots) * 5 * layer_stride), vals(size_t(t.num_slots) * 5 * layer_stride),
          q_buf(block_size * heads * dim), k_buf(B * draft_kv), v_buf(B * draft_kv),
          ctx_buf(block_size * heads * dim),
          attn_buf(block_size * heads * draft_flash_stride(target_capacity)),
          g_buf(block_size * ff), up_buf(block_size * ff),
          dyn(block_size * coefficients), projected(block_size * rank),
          draft_packed(B * features / 256),
          tiles(block_size * 512 * retained), merged(block_size * 16 * retained),
          d_ctrl(1) {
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
            auto g_pre = gam(k + "attn_norm"), g_qn = gam(k + "attn_q_norm", dim),
                 g_kn = gam(k + "attn_k_norm", dim), g_fn = gam(k + "ffn_norm");
            auto m_q = mat(k + "attn_q", heads * dim), m_k = mat(k + "attn_k", draft_kv),
                 m_v = mat(k + "attn_v", draft_kv), m_o = mat(k + "attn_output", hidden, heads * dim);
            auto [fg_off, _1] = src.locate(k + "ffn_gate", size_t(ff) * (hidden / 256) * sizeof(Q4));
            auto [fu_off, _2] = src.locate(k + "ffn_up", size_t(ff) * (hidden / 256) * sizeof(Q4));
            auto [fd_off, _3] = src.locate(k + "ffn_down", size_t(hidden) * (ff / 256) * sizeof(Q4));
            layers.push_back({std::move(g_pre), std::move(g_qn), std::move(g_kn), std::move(g_fn),
                std::move(m_q), std::move(m_k), std::move(m_v), std::move(m_o),
                up.upload_rows(mm.at<Q4>(fg_off), hidden, 0, tp_ff),
                up.upload_rows(mm.at<Q4>(fu_off), hidden, 0, tp_ff),
                up.upload_cols(mm.at<Q4>(fd_off), ff, hidden, 0, tp_ff / 256),
                gam(k + "attn_conv_base", 4 * hidden), proj(k + "attn_conv_proj"),
                gam(k + "ffn_conv_base", 4 * hidden), proj(k + "ffn_conv_proj")});
            check(hipSetDevice(1));
            TileUploader up1(1, target.r[1]->stream.get(), 4);
            layers_r1.push_back({
                up1.upload_rows(mm.at<Q4>(fg_off), hidden, tp_ff, tp_ff),
                up1.upload_rows(mm.at<Q4>(fu_off), hidden, tp_ff, tp_ff),
                up1.upload_cols(mm.at<Q4>(fd_off), ff, hidden, tp_ff / 256, tp_ff / 256),
            });
            up1.finish();
            check(hipSetDevice(0));
        }
        final_norm = gam("output_norm", hidden);
        src.finish();
        up.finish();
        check(hipSetDevice(1));
        tiles_r1 = std::make_unique<Buffer<DraftKey>>(block_size * 512 * retained);
        merged_r1 = std::make_unique<Buffer<DraftKey>>(block_size * 16 * retained);
        check(hipSetDevice(0));
        check(hipHostMalloc(&h_ctrl, sizeof(DraftCtrl), hipHostMallocDefault));
        check(hipHostMalloc(&h_keys0, block_size * retained * sizeof(DraftKey), hipHostMallocDefault));
        check(hipHostMalloc(&h_keys1, block_size * retained * sizeof(DraftKey), hipHostMallocDefault));
        check(hipHostMalloc(&h_gate, block_size * rank * sizeof(float), hipHostMallocDefault));
        check(hipHostMalloc(&h_failed, sizeof(int), hipHostMallocDefault));
    }

    ~TpDraft() {
        for (auto &dg : dgraph) dg.clear();
        if (h_ctrl) hip::cleanup(hipHostFree(h_ctrl));
        if (h_keys0) hip::cleanup(hipHostFree(h_keys0));
        if (h_keys1) hip::cleanup(hipHostFree(h_keys1));
        if (h_gate) hip::cleanup(hipHostFree(h_gate));
        if (h_failed) hip::cleanup(hipHostFree(h_failed));
    }

    void allocate_rings() {
        check(hipSetDevice(0));
        for (int s = 0; s < target.num_slots; ++s)
            checkpoint[s] = std::make_unique<Buffer<_Float16>>(ring_elements);
    }
    void save_rings() { copy_rings(false); saved_rows[active_slot] = encoded; }
    void sync() {
        for (int k = 0; k < 2; ++k) { check(hipSetDevice(k)); target.r[k]->stream.sync(); }
        check(hipSetDevice(0));
    }
    void restore_rings() { require(saved_rows[active_slot] == encoded, "Glimmer TP ring checkpoint mismatch"); copy_rings(true); }

    using SpillCheckpoint = HostCheckpoint;
    static constexpr size_t spill_ring_bytes = ring_elements * sizeof(_Float16);
    struct Spill {
        std::unique_ptr<_Float16[]> data;
        size_t elements = 0;
        int rows = 0;
    };
    Spill spill(int anchor) {
        require(saved_rows[active_slot] == anchor, "Glimmer TP spill checkpoint mismatch");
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
        saved_rows[active_slot] = 0;
        copy_spill(slot.data.get(), anchor, true);
        sync();
        target.prefix = p;
        encoded = saved_rows[active_slot] = anchor;
        restore_rings();
        sync();
    }
    void load_spill_prefix(const Spill &slot, const _Float16 *ring_data, int keep) {
        require(slot.data && ring_data && keep > 0 && keep <= slot.rows && keep % prefill_rows == 0 &&
                slot.elements == spill_elements(slot.rows), "Glimmer TP spill prefix mismatch");
        Prefix p = target.prefix;
        p.restore(keep);
        saved_rows[active_slot] = 0;
        check(hipSetDevice(0));
        auto s0 = target.r[0]->stream.get();
        check(hipMemcpyWithStream(checkpoint[active_slot]->data(), ring_data,
                                  ring_elements * sizeof(_Float16), hipMemcpyHostToDevice, s0));
        const _Float16 *host_data = slot.data.get() + ring_elements;
        const size_t t_base = size_t(active_slot) * tp_slot_kv_elems;
        const size_t stride = size_t(slot.rows) * tp_kv;
        const size_t cnt = size_t(keep) * tp_kv;
        for (int rk = 0; rk < 2; ++rk) {
            check(hipSetDevice(rk));
            auto sr = target.r[rk]->stream.get();
            for (auto *buf : {&target.r[rk]->keys, &target.r[rk]->vals})
                for (int i = 3; i < 52; i += 4) {
                    auto *dev = buf->data() + t_base + size_t(cache_rows(i, target_capacity)) * tp_kv;
                    check(hipMemcpyWithStream(dev, host_data, cnt * sizeof(_Float16), hipMemcpyHostToDevice, sr));
                    host_data += stride;
                }
        }
        check(hipSetDevice(0));
        sync();
        target.prefix = p;
        encoded = saved_rows[active_slot] = keep;
        restore_rings();
        sync();
    }
    void clear_host() {
        for (int s = 0; s < host_slots; ++s) {
            host[active_slot][s].data.reset();
            host[active_slot][s].rows = 0;
        }
    }
    std::vector<HostCheckpoint> take_host_checkpoints(int cp_step, int cp_floor, int cp_max, int anchor_pos,
                                                      int keep_below = 0) {
        sync();
        std::vector<HostCheckpoint> out;
        if (cp_step > 0 && cp_max > 0) {
            for (int pos = cp_step; pos <= cp_max && pos < anchor_pos; pos += cp_step) {
                if (pos <= cp_floor) continue;
                const int idx = pos / cp_step - 1;
                if (idx < 0 || idx >= host_slots) continue;
                auto &entry = host[active_slot][idx];
                if (entry.data && entry.rows == pos && (pos <= 32768 || pos % 16384 == 0)) {
                    if (keep_below > 0 && pos <= keep_below) {
                        HostCheckpoint copy;
                        copy.data.reset(new _Float16[ring_elements]);
                        std::memcpy(copy.data.get(), entry.data.get(), ring_elements * sizeof(_Float16));
                        copy.rows = entry.rows;
                        out.push_back(std::move(copy));
                    } else {
                        out.push_back(std::move(entry));
                        entry.rows = 0;
                    }
                }
            }
        }
        for (int s = 0; s < host_slots; ++s) {
            if (keep_below == 0 || host[active_slot][s].rows > keep_below) {
                host[active_slot][s].data.reset();
                host[active_slot][s].rows = 0;
            }
        }
        return out;
    }
    void restore_host_checkpoints(int cp_step, std::vector<HostCheckpoint> &&cps) {
        clear_host();
        if (cp_step <= 0) return;
        for (auto &cp : cps) {
            if (!cp.data || cp.rows <= 0 || cp.rows % cp_step != 0) continue;
            const int idx = cp.rows / cp_step - 1;
            if (idx >= 0 && idx < host_slots) host[active_slot][idx] = std::move(cp);
        }
    }
    void save_host_from_host(int slot, const _Float16 *ring_data, int rows) {
        require(slot >= 0 && slot < host_slots && ring_data && rows > 0, "Glimmer TP host copy slot");
        auto &entry = host[active_slot][slot];
        if (!entry.data) entry.data.reset(new _Float16[ring_elements]);
        std::memcpy(entry.data.get(), ring_data, ring_elements * sizeof(_Float16));
        entry.rows = rows;
    }
    const _Float16 *host_ring_ptr(int src_slot, int cp_idx) const {
        require(src_slot >= 0 && src_slot < target.num_slots && cp_idx >= 0 && cp_idx < host_slots,
                "Glimmer TP host ptr");
        return host[src_slot][cp_idx].data.get();
    }
    int highest_host_cp(int src_slot, int limit, int cp_step) const {
        if (cp_step <= 0 || limit < cp_step) return 0;
        for (int pos = (limit / cp_step) * cp_step; pos >= cp_step; pos -= cp_step) {
            const int idx = pos / cp_step - 1;
            if (idx >= 0 && idx < host_slots && host[src_slot][idx].data && host[src_slot][idx].rows == pos)
                return pos;
        }
        return 0;
    }
    void save_host(int slot) {
        require(slot >= 0 && slot < host_slots, "Glimmer TP host checkpoint slot");
        auto &entry = host[active_slot][slot];
        entry.rows = 0;
        if (!entry.data) entry.data.reset(new _Float16[ring_elements]);
        saved_rows[active_slot] = 0;
        save_rings();
        check(hipSetDevice(0));
        check(hipMemcpyWithStream(entry.data.get(), checkpoint[active_slot]->data(), ring_elements * sizeof(_Float16),
                                  hipMemcpyDeviceToHost, d.stream.get()));
        entry.rows = saved_rows[active_slot];
    }
    void restore_host(int slot) {
        require(slot >= 0 && slot < host_slots, "Glimmer TP host checkpoint slot");
        const auto &entry = host[active_slot][slot];
        require(entry.rows > 0 && entry.rows == encoded && target.size() == encoded, "Glimmer TP host checkpoint mismatch");
        saved_rows[active_slot] = 0;
        check(hipSetDevice(0));
        check(hipMemcpyWithStream(checkpoint[active_slot]->data(), entry.data.get(), ring_elements * sizeof(_Float16),
                                  hipMemcpyHostToDevice, d.stream.get()));
        saved_rows[active_slot] = entry.rows;
        restore_rings();
    }
    // Instant GPU-to-GPU prefix clone from another slot (active or idle) into active_slot.
    void clone_prefix_from(int src_slot, int keep, int src_host_cp = -1) {
        require(src_slot >= 0 && src_slot < target.num_slots && src_slot != active_slot, "Glimmer TP clone slot");
        require(keep > 0 && keep % prefill_rows == 0, "Glimmer TP clone keep");
        const size_t src_base = size_t(src_slot) * tp_slot_kv_elems;
        const size_t dst_base = size_t(active_slot) * tp_slot_kv_elems;
        for (int rk = 0; rk < 2; ++rk) {
            check(hipSetDevice(rk));
            auto sr = target.r[rk]->stream.get();
            for (auto *buf : {&target.r[rk]->keys, &target.r[rk]->vals})
                for (int i = 3; i < 52; i += 4) {
                    const size_t off = size_t(cache_rows(i, target_capacity)) * tp_kv;
                    check(hipMemcpyAsync(buf->data() + dst_base + off, buf->data() + src_base + off,
                                         size_t(keep) * tp_kv * sizeof(_Float16), hipMemcpyDeviceToDevice, sr));
                }
        }
        check(hipSetDevice(0));
        if (src_host_cp >= 0) {
            require(src_host_cp < host_slots && host[src_slot][src_host_cp].rows == keep, "Glimmer TP clone host cp");
            check(hipMemcpyWithStream(checkpoint[active_slot]->data(), host[src_slot][src_host_cp].data.get(),
                                      ring_elements * sizeof(_Float16), hipMemcpyHostToDevice, d.stream.get()));
        } else {
            require(saved_rows[src_slot] == keep, "Glimmer TP clone anchor");
            check(hipMemcpyAsync(checkpoint[active_slot]->data(), checkpoint[src_slot]->data(),
                                 ring_elements * sizeof(_Float16), hipMemcpyDeviceToDevice, d.stream.get()));
        }
        Prefix p = target.prefix;
        p.restore(keep);
        target.prefix = p;
        encoded = saved_rows[active_slot] = keep;
        restore_rings();
        sync();
    }

    void select_slot(int s) {
        require(s >= 0 && s < target.num_slots, "Glimmer TP draft slot");
        if (s == active_slot) return;
        saved_encoded[active_slot] = encoded;
        active_slot = s;
        encoded = saved_encoded[active_slot];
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

    void inject_batch_rows(int tap_row_offset, int keep) {
        inject_from(tap_row_offset, keep);
    }

    std::vector<int> propose(int anchor, int n) {
        require(n >= 2 && n <= block_size && target.size() <= target_capacity - n, "Glimmer TP draft width");
        if (encoded < target.size()) inject();
        check(hipSetDevice(0));
        auto s = d.stream.get();
        auto s1 = target.r[1]->stream.get();
        const int span = std::min(encoded + n, window + n - 1 + 15);
        const int chunks = (span + flash_chunk - 1) / flash_chunk;
        const int max_rows = (3 + n + 3) / 4;
        h_ctrl->anchor = anchor;
        h_ctrl->encoded = encoded;
        h_ctrl->slot = active_slot;
        check(hipMemcpyAsync(d_ctrl.data(), h_ctrl, sizeof(DraftCtrl), hipMemcpyHostToDevice, s));

        // Find or capture single-graph-per-GPU TP=2 draft (5 TP=2 FFN layers + TP=2 LM head!).
        DraftGraph *dg = nullptr;
        for (auto &slot : dgraph)
            if (slot.g0 && slot.b == 1 && slot.n == n && slot.chunks == chunks) { dg = &slot; break; }
        const int pack_words = int(size_t(n) * (hidden / 256) * sizeof(Activation) / sizeof(uint32_t));
        if (!dg) {
            dg = &dgraph[dgraph_next++ & 7];
            dg->clear();
            hipGraph_t g_cap = nullptr;
            uint32_t bk = 0;
            // Capture GPU 0 full draft graph (attention + TP=2 FFN shard 0 + LM head shard 0).
            check(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
            draft_lookup_dev<<<dim3(hidden / 256, n), 256, 0, s>>>(d.lookup->data(), d.x.data(), d_ctrl.data());
            norm_rows<<<n, 256, 0, s>>>(d.x.data(), layers[0].pre->data(), d.work.data(), hidden, 1e-5f, false);
            for (int i = 0; i < 5; ++i) {
                const auto &l = layers[i];
                bf_tile<<<coefficients / 16, dim3(32, 8), 0, s>>>(l.attn_proj->data(), d.work.data(), dyn.data(), d.error.data(), n);
                draft_mix_quantize<<<n * (hidden / 256), 32, 0, s>>>(d.work.data(), l.attn_base->data(), dyn.data(), draft_packed.data(), d.error.data());
                draft_mul(l.q, q_buf, hidden, n, heads * dim);
                draft_mul(l.k, k_buf, hidden, n, draft_kv);
                draft_mul(l.v, v_buf, hidden, n, draft_kv);
                const int off = i * layer_stride;
                draft_qk_norm_rope_store_dyn<<<dim3(heads + 8, n), dim, 0, s>>>(
                    q_buf.data(), k_buf.data(), v_buf.data(), l.qn->data(), l.kn->data(),
                    d.rotation.data(), keys.data() + off, vals.data() + off, d_ctrl.data(), d.error.data());
                flash_tiles_draft_dyn<<<dim3(max_rows, chunks, 8), 32, 0, s>>>(
                    q_buf.data(), keys.data() + off, vals.data() + off, attn_buf.data(), d_ctrl.data(), n);
                flash_merge_draft_dyn<<<dim3(heads, n), dim, 0, s>>>(attn_buf.data(), ctx_buf.data(), d_ctrl.data(), n);
                quantize<<<n * (heads * dim / 256), 32, 0, s>>>(ctx_buf.data(), draft_packed.data(), d.error.data());
                draft_mul(l.o, d.branch_a, heads * dim, n, hidden);
                draft_mix_add_norm<<<n, 256, 0, s>>>(d.x.data(), d.branch_a.data(), l.attn_base->data(), dyn.data(), l.fn->data(), d.work.data());
                bf_tile<<<coefficients / 16, dim3(32, 8), 0, s>>>(l.ffn_proj->data(), d.work.data(), dyn.data(), d.error.data(), n);
                draft_mix_quantize<<<n * (hidden / 256), 32, 0, s>>>(d.work.data(), l.ffn_base->data(), dyn.data(), draft_packed.data(), d.error.data());
                p2p_barrier2_graph<<<1, 1, 0, s>>>(target.flags, 0, d.d_bar_base.data(), ++bk);
                if (n == 5) ff_gate_up_tp<5><<<2 * tp_ff_tiles, 128, 0, s>>>({l.gate->data(), g_buf.data()}, {l.up->data(), up_buf.data()}, draft_packed.data());
                else if (n == 8) ff_gate_up_tp<8><<<dim3(1, 2 * tp_ff_tiles), 128, 0, s>>>({l.gate->data(), g_buf.data()}, {l.up->data(), up_buf.data()}, draft_packed.data());
                else {
                    draft_mul(l.gate, g_buf, hidden, n, tp_ff);
                    draft_mul(l.up, up_buf, hidden, n, tp_ff);
                }
                activate_quantize<<<n * (tp_ff / 256), 32, 0, s>>>(g_buf.data(), up_buf.data(), draft_packed.data(), d.error.data());
                draft_mul<_Float16>(l.down, d.branch_b_h, tp_ff, n, hidden);
                p2p_barrier2_graph<<<1, 1, 0, s>>>(target.flags, 0, d.d_bar_base.data(), ++bk);
                const float *next_gamma = (i + 1 < 5) ? layers[i + 1].pre->data() : final_norm->data();
                draft_p2p_sum2_mix_add_norm<<<n, 256, 0, s>>>(
                    d.x.data(), d.branch_b_h.data(), target.r[1]->branch_b_h.data(),
                    l.ffn_base->data(), dyn.data(), next_gamma, d.work.data());
            }
            bf_tile<<<rank / 16, dim3(32, 8), 0, s>>>(selector_gate->data(), d.work.data(), projected.data(), d.error.data(), n);
            quantize<<<n * (hidden / 256), 32, 0, s>>>(d.work.data(), draft_packed.data(), d.error.data());
            p2p_barrier2_graph<<<1, 1, 0, s>>>(target.flags, 0, d.d_bar_base.data(), ++bk);
            draft_mul(target.r[0]->output_shard, d.output, hidden, n, target.r[0]->v_cnt);
            draft_top_tp<512><<<dim3(512, n), 32, 0, s>>>(d.output.data(), tiles.data(), target.r[0]->v_cnt, 0);
            draft_top<16><<<dim3(16, n), 32, 0, s>>>(tiles.data(), merged.data());
            draft_top_16<<<dim3(1, n), 32, 0, s>>>(merged.data(), tiles.data());
            check(hipMemcpyAsync(h_keys0, tiles.data(), n * retained * sizeof(DraftKey), hipMemcpyDeviceToHost, s));
            check(hipMemcpyAsync(h_gate, projected.data(), n * rank * sizeof(float), hipMemcpyDeviceToHost, s));
            check(hipMemcpyAsync(h_failed, d.error.data(), sizeof(int), hipMemcpyDeviceToHost, s));
            check(hipStreamEndCapture(s, &g_cap));
            check(hipGraphInstantiate(&dg->g0, g_cap, nullptr, nullptr, 0));
            check(hipGraphDestroy(g_cap));

            // Capture GPU 1 full draft graph (5 TP=2 FFN shard 1 layers + LM head shard 1).
            check(hipSetDevice(1));
            uint32_t bk1 = 0;
            check(hipStreamBeginCapture(s1, hipStreamCaptureModeRelaxed));
            for (int i = 0; i < 5; ++i) {
                const auto &l1 = layers_r1[i];
                p2p_barrier2_graph<<<1, 1, 0, s1>>>(target.flags, 1, target.r[1]->d_bar_base.data(), ++bk1);
                p2p_copy_u32<<<(pack_words + 255) / 256, 256, 0, s1>>>(
                    reinterpret_cast<uint32_t *>(target.r[1]->packed.data()),
                    reinterpret_cast<const uint32_t *>(draft_packed.data()), pack_words);
                if (n == 5) ff_gate_up_tp<5><<<2 * tp_ff_tiles, 128, 0, s1>>>({l1.gate->data(), target.r[1]->g.data()}, {l1.up->data(), target.r[1]->up.data()}, target.r[1]->packed.data());
                else if (n == 8) ff_gate_up_tp<8><<<dim3(1, 2 * tp_ff_tiles), 128, 0, s1>>>({l1.gate->data(), target.r[1]->g.data()}, {l1.up->data(), target.r[1]->up.data()}, target.r[1]->packed.data());
                else {
                    target.r[1]->mul_decode(l1.gate, target.r[1]->g, hidden, n, tp_ff);
                    target.r[1]->mul_decode(l1.up, target.r[1]->up, hidden, n, tp_ff);
                }
                activate_quantize<<<n * (tp_ff / 256), 32, 0, s1>>>(target.r[1]->g.data(), target.r[1]->up.data(), target.r[1]->packed.data(), target.r[1]->error.data());
                target.r[1]->mul_decode<_Float16>(l1.down, target.r[1]->branch_b_h, tp_ff, n, hidden);
                p2p_barrier2_graph<<<1, 1, 0, s1>>>(target.flags, 1, target.r[1]->d_bar_base.data(), ++bk1);
            }
            p2p_barrier2_graph<<<1, 1, 0, s1>>>(target.flags, 1, target.r[1]->d_bar_base.data(), ++bk1);
            p2p_copy_u32<<<(pack_words + 255) / 256, 256, 0, s1>>>(
                reinterpret_cast<uint32_t *>(target.r[1]->packed.data()),
                reinterpret_cast<const uint32_t *>(draft_packed.data()), pack_words);
            target.r[1]->mul_decode(target.r[1]->output_shard, target.r[1]->output, hidden, n, target.r[1]->v_cnt);
            draft_top_tp<512><<<dim3(512, n), 32, 0, s1>>>(
                target.r[1]->output.data(), tiles_r1->data(), target.r[1]->v_cnt, target.r[1]->v_off);
            draft_top<16><<<dim3(16, n), 32, 0, s1>>>(tiles_r1->data(), merged_r1->data());
            draft_top_16<<<dim3(1, n), 32, 0, s1>>>(merged_r1->data(), tiles_r1->data());
            check(hipMemcpyAsync(h_keys1, tiles_r1->data(), n * retained * sizeof(DraftKey), hipMemcpyDeviceToHost, s1));
            check(hipStreamEndCapture(s1, &g_cap));
            check(hipGraphInstantiate(&dg->g1, g_cap, nullptr, nullptr, 0));
            check(hipGraphDestroy(g_cap));
            check(hipSetDevice(0));
            dg->n = n;
            dg->chunks = chunks;
            dg->b = 1;
        }

        // Launch 1 graph per GPU!
        h_ctrl->bar_base = target.barrier_seq;
        target.barrier_seq += 11;
        check(hipMemcpyAsync(d.d_bar_base.data(), &h_ctrl->bar_base, sizeof(uint32_t), hipMemcpyHostToDevice, s));
        check(hipGraphLaunch(dg->g0, s));
        check(hipSetDevice(1));
        check(hipMemcpyAsync(target.r[1]->d_bar_base.data(), &h_ctrl->bar_base, sizeof(uint32_t), hipMemcpyHostToDevice, s1));
        check(hipGraphLaunch(dg->g1, s1));
        target.r[1]->stream.sync();
        check(hipSetDevice(0));
        d.stream.sync();
        require(!*h_failed, "Glimmer TP draft values");
        Row gate_h(h_gate, h_gate + n * rank);
        DraftKey keys_h[block_size * retained];
        for (int row = 0; row < n; ++row) {
            DraftKey both[2 * retained];
            std::memcpy(both, h_keys0 + row * retained, retained * sizeof(DraftKey));
            std::memcpy(both + retained, h_keys1 + row * retained, retained * sizeof(DraftKey));
            std::partial_sort(both, both + retained, both + 2 * retained, std::greater<DraftKey>{});
            std::memcpy(keys_h + row * retained, both, retained * sizeof(DraftKey));
        }
        DraftTop rows[block_size];
        if (unpack_top(keys_h, n, rows)) return selector.propose(anchor, n, rows, gate_h);
        Row logits(n * vocab);
        for (int row = 0; row < n; ++row) {
            check(hipMemcpy(logits.data() + size_t(row) * vocab, d.output.data() + size_t(row) * target.r[0]->v_cnt,
                            size_t(target.r[0]->v_cnt) * sizeof(float), hipMemcpyDeviceToHost));
            check(hipSetDevice(1));
            check(hipMemcpy(logits.data() + size_t(row) * vocab + target.r[1]->v_off,
                            target.r[1]->output.data() + size_t(row) * target.r[1]->v_cnt,
                            size_t(target.r[1]->v_cnt) * sizeof(float), hipMemcpyDeviceToHost));
            check(hipSetDevice(0));
        }
        require(std::all_of(logits.begin(), logits.end(), [](float y) { return std::isfinite(y); }), "Glimmer TP draft logits");
        return selector.propose(anchor, logits, gate_h);
    }

    // Batched HIP-graphed DFlash2 proposal across B_act concurrent slots (N = B_act * W <= 16 in ONE weight read!).
    std::vector<std::vector<int>> propose_batch(const std::vector<int> &slot_ids, const std::vector<int> &anchors, int W) {
        const int B_act = int(slot_ids.size());
        const int N = B_act * W;
        require(B_act >= 2 && B_act <= 4 && W >= 2 && N <= block_size, "Glimmer TP draft batch size");
        int max_enc = 0;
        for (int bi = 0; bi < B_act; ++bi) {
            const int sl = slot_ids[bi];
            target.select_slot(sl);
            select_slot(sl);
            if (encoded < target.size()) inject();
            require(encoded <= target_capacity - W, "Glimmer TP draft batch capacity");
            h_ctrl->batch_slots[bi] = sl;
            h_ctrl->batch_anchors[bi] = anchors[bi];
            h_ctrl->batch_encoded[bi] = encoded;
            if (encoded > max_enc) max_enc = encoded;
        }
        check(hipSetDevice(0));
        auto s = d.stream.get();
        auto s1 = target.r[1]->stream.get();
        const int span = std::min(max_enc + W, window + W - 1 + 15);
        const int chunks = (span + flash_chunk - 1) / flash_chunk;
        const int max_rows = (3 + W + 3) / 4;
        *h_failed = 0;
        check(hipMemcpyAsync(d_ctrl.data(), h_ctrl, sizeof(DraftCtrl), hipMemcpyHostToDevice, s));

        DraftGraph *dg = nullptr;
        for (auto &slot : dgraph) {
            if (slot.g0 && slot.b == B_act && slot.n == N && slot.chunks == chunks) { dg = &slot; break; }
        }
        if (!dg) {
            dg = &dgraph[dgraph_next++ & 7];
            dg->clear();
            const int pack_words = int(size_t(N) * (hidden / 256) * sizeof(Activation) / sizeof(uint32_t));
            hipGraph_t g_cap = nullptr;
            uint32_t bk = 0;
            check(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
            check(hipMemsetAsync(d.error.data(), 0, sizeof(int), s));
            draft_lookup_batch_dev<<<dim3(hidden / 256, N), 256, 0, s>>>(d.lookup->data(), d.x.data(), d_ctrl.data(), W);
            norm_rows<<<N, 256, 0, s>>>(d.x.data(), layers[0].pre->data(), d.work.data(), hidden, 1e-5f, false);
            for (int i = 0; i < 5; ++i) {
                const auto &l = layers[i];
                bf_tile<<<coefficients / 16, dim3(32, 8), 0, s>>>(l.attn_proj->data(), d.work.data(), dyn.data(), d.error.data(), N);
                draft_mix_quantize<<<N * (hidden / 256), 32, 0, s>>>(d.work.data(), l.attn_base->data(), dyn.data(), draft_packed.data(), d.error.data(), W);
                draft_mul(l.q, q_buf, hidden, N, heads * dim);
                draft_mul(l.k, k_buf, hidden, N, draft_kv);
                draft_mul(l.v, v_buf, hidden, N, draft_kv);
                const int off = i * layer_stride;
                draft_qk_norm_rope_store_batch<<<dim3(heads + 8, N), dim, 0, s>>>(
                    q_buf.data(), k_buf.data(), v_buf.data(), l.qn->data(), l.kn->data(),
                    d.rotation.data(), keys.data() + off, vals.data() + off, d_ctrl.data(), W, d.error.data());
                flash_tiles_draft_batch<<<dim3(B_act * max_rows, chunks, 8), 32, 0, s>>>(
                    q_buf.data(), keys.data() + off, vals.data() + off, attn_buf.data(), d_ctrl.data(), W, max_rows);
                flash_merge_draft_batch<<<dim3(heads, N), dim, 0, s>>>(attn_buf.data(), ctx_buf.data(), d_ctrl.data(), W);
                quantize<<<N * (heads * dim / 256), 32, 0, s>>>(ctx_buf.data(), draft_packed.data(), d.error.data());
                draft_mul(l.o, d.branch_a, heads * dim, N, hidden);
                draft_mix_add_norm<<<N, 256, 0, s>>>(d.x.data(), d.branch_a.data(), l.attn_base->data(), dyn.data(), l.fn->data(), d.work.data(), W);
                bf_tile<<<coefficients / 16, dim3(32, 8), 0, s>>>(l.ffn_proj->data(), d.work.data(), dyn.data(), d.error.data(), N);
                draft_mix_quantize<<<N * (hidden / 256), 32, 0, s>>>(d.work.data(), l.ffn_base->data(), dyn.data(), draft_packed.data(), d.error.data(), W);
                p2p_barrier2_graph<<<1, 1, 0, s>>>(target.flags, 0, d.d_bar_base.data(), ++bk);
                draft_mul(l.gate, g_buf, hidden, N, tp_ff);
                draft_mul(l.up, up_buf, hidden, N, tp_ff);
                activate_quantize<<<N * (tp_ff / 256), 32, 0, s>>>(g_buf.data(), up_buf.data(), draft_packed.data(), d.error.data());
                draft_mul<_Float16>(l.down, d.branch_b_h, tp_ff, N, hidden);
                p2p_barrier2_graph<<<1, 1, 0, s>>>(target.flags, 0, d.d_bar_base.data(), ++bk);
                const float *next_gamma = (i + 1 < 5) ? layers[i + 1].pre->data() : final_norm->data();
                draft_p2p_sum2_mix_add_norm<<<N, 256, 0, s>>>(
                    d.x.data(), d.branch_b_h.data(), target.r[1]->branch_b_h.data(),
                    l.ffn_base->data(), dyn.data(), next_gamma, d.work.data(), W);
            }
            bf_tile<<<rank / 16, dim3(32, 8), 0, s>>>(selector_gate->data(), d.work.data(), projected.data(), d.error.data(), N);
            quantize<<<N * (hidden / 256), 32, 0, s>>>(d.work.data(), draft_packed.data(), d.error.data());
            p2p_barrier2_graph<<<1, 1, 0, s>>>(target.flags, 0, d.d_bar_base.data(), ++bk);
            draft_mul(target.r[0]->output_shard, d.output, hidden, N, target.r[0]->v_cnt);
            draft_top_tp<512><<<dim3(512, N), 32, 0, s>>>(d.output.data(), tiles.data(), target.r[0]->v_cnt, 0);
            draft_top<16><<<dim3(16, N), 32, 0, s>>>(tiles.data(), merged.data());
            draft_top_16<<<dim3(1, N), 32, 0, s>>>(merged.data(), tiles.data());
            check(hipMemcpyAsync(h_keys0, tiles.data(), N * retained * sizeof(DraftKey), hipMemcpyDeviceToHost, s));
            check(hipMemcpyAsync(h_gate, projected.data(), N * rank * sizeof(float), hipMemcpyDeviceToHost, s));
            check(hipMemcpyAsync(h_failed, d.error.data(), sizeof(int), hipMemcpyDeviceToHost, s));
            check(hipStreamEndCapture(s, &g_cap));
            check(hipGraphInstantiate(&dg->g0, g_cap, nullptr, nullptr, 0));
            check(hipGraphDestroy(g_cap));

            check(hipSetDevice(1));
            uint32_t bk1 = 0;
            check(hipStreamBeginCapture(s1, hipStreamCaptureModeRelaxed));
            for (int i = 0; i < 5; ++i) {
                const auto &l1 = layers_r1[i];
                p2p_barrier2_graph<<<1, 1, 0, s1>>>(target.flags, 1, target.r[1]->d_bar_base.data(), ++bk1);
                p2p_copy_u32<<<(pack_words + 255) / 256, 256, 0, s1>>>(
                    reinterpret_cast<uint32_t *>(target.r[1]->packed.data()),
                    reinterpret_cast<const uint32_t *>(draft_packed.data()), pack_words);
                target.r[1]->mul_decode(l1.gate, target.r[1]->g, hidden, N, tp_ff);
                target.r[1]->mul_decode(l1.up, target.r[1]->up, hidden, N, tp_ff);
                activate_quantize<<<N * (tp_ff / 256), 32, 0, s1>>>(target.r[1]->g.data(), target.r[1]->up.data(), target.r[1]->packed.data(), target.r[1]->error.data());
                target.r[1]->mul_decode<_Float16>(l1.down, target.r[1]->branch_b_h, tp_ff, N, hidden);
                p2p_barrier2_graph<<<1, 1, 0, s1>>>(target.flags, 1, target.r[1]->d_bar_base.data(), ++bk1);
            }
            p2p_barrier2_graph<<<1, 1, 0, s1>>>(target.flags, 1, target.r[1]->d_bar_base.data(), ++bk1);
            p2p_copy_u32<<<(pack_words + 255) / 256, 256, 0, s1>>>(
                reinterpret_cast<uint32_t *>(target.r[1]->packed.data()),
                reinterpret_cast<const uint32_t *>(draft_packed.data()), pack_words);
            target.r[1]->mul_decode(target.r[1]->output_shard, target.r[1]->output, hidden, N, target.r[1]->v_cnt);
            draft_top_tp<512><<<dim3(512, N), 32, 0, s1>>>(
                target.r[1]->output.data(), tiles_r1->data(), target.r[1]->v_cnt, target.r[1]->v_off);
            draft_top<16><<<dim3(16, N), 32, 0, s1>>>(tiles_r1->data(), merged_r1->data());
            draft_top_16<<<dim3(1, N), 32, 0, s1>>>(merged_r1->data(), tiles_r1->data());
            check(hipMemcpyAsync(h_keys1, tiles_r1->data(), N * retained * sizeof(DraftKey), hipMemcpyDeviceToHost, s1));
            check(hipStreamEndCapture(s1, &g_cap));
            check(hipGraphInstantiate(&dg->g1, g_cap, nullptr, nullptr, 0));
            check(hipGraphDestroy(g_cap));
            check(hipSetDevice(0));
            dg->n = N;
            dg->chunks = chunks;
            dg->b = B_act;
        }

        h_ctrl->bar_base = target.barrier_seq;
        target.barrier_seq += 11;
        check(hipMemcpyAsync(d.d_bar_base.data(), &h_ctrl->bar_base, sizeof(uint32_t), hipMemcpyHostToDevice, s));
        check(hipGraphLaunch(dg->g0, s));
        check(hipSetDevice(1));
        check(hipMemcpyAsync(target.r[1]->d_bar_base.data(), &h_ctrl->bar_base, sizeof(uint32_t), hipMemcpyHostToDevice, s1));
        check(hipGraphLaunch(dg->g1, s1));
        target.r[1]->stream.sync();
        check(hipSetDevice(0));
        d.stream.sync();
        require(!*h_failed, "Glimmer TP draft batch values");

        DraftKey keys_h[block_size * retained];
        for (int row = 0; row < N; ++row) {
            DraftKey both[2 * retained];
            std::memcpy(both, h_keys0 + row * retained, retained * sizeof(DraftKey));
            std::memcpy(both + retained, h_keys1 + row * retained, retained * sizeof(DraftKey));
            std::partial_sort(both, both + retained, both + 2 * retained, std::greater<DraftKey>{});
            std::memcpy(keys_h + row * retained, both, retained * sizeof(DraftKey));
        }
        std::vector<std::vector<int>> out(B_act);
        for (int bi = 0; bi < B_act; ++bi) {
            Row gate_bi(h_gate + size_t(bi * W) * rank, h_gate + size_t((bi + 1) * W) * rank);
            DraftTop rows[block_size];
            if (unpack_top(keys_h + bi * W * retained, W, rows)) {
                out[bi] = selector.propose(anchors[bi], W, rows, gate_bi);
            } else {
                Row logits(W * vocab);
                for (int row = 0; row < W; ++row) {
                    const int grow = bi * W + row;
                    check(hipMemcpy(logits.data() + size_t(row) * vocab, d.output.data() + size_t(grow) * target.r[0]->v_cnt,
                                    size_t(target.r[0]->v_cnt) * sizeof(float), hipMemcpyDeviceToHost));
                    check(hipSetDevice(1));
                    check(hipMemcpy(logits.data() + size_t(row) * vocab + target.r[1]->v_off,
                                    target.r[1]->output.data() + size_t(grow) * target.r[1]->v_cnt,
                                    size_t(target.r[1]->v_cnt) * sizeof(float), hipMemcpyDeviceToHost));
                    check(hipSetDevice(0));
                }
                out[bi] = selector.propose(anchors[bi], logits, gate_bi);
            }
        }
        return out;
    }
};

} // namespace engine::glimmer
#endif
