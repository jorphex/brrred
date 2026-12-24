#include "q8.cuh"

namespace engine::swift {
static __global__ void gates(const float *x, const float *router, const float *shared,
                             float *logits, float *scores) {
    const int row = blockIdx.x, token = blockIdx.y, tid = threadIdx.x;
    const float *w = row == experts ? shared : router + row * hidden;
    x += token * hidden;
    float v = 0;
    for (int i = 2 * tid; i < hidden; i += 512) {
        v = fmaf(w[i], x[i], v);
        v = fmaf(w[i+1], x[i+1], v);
    }
    __shared__ float waves[8];
    v = sum32(v);
    if (!(tid % 32)) waves[tid / 32] = v;
    __syncthreads();
    if (tid < 32) {
        v = sum32(tid < 8 ? waves[tid] : 0.f);
        if (!tid) {
            if (row == experts) scores[token] = v;
            else logits[token * experts + row] = v;
        }
    }
}

static __global__ void route_top8(const float *logits, int *ids, float *weights) {
    const int token = blockIdx.x, lane = threadIdx.x;
    float p[8], peak = -INFINITY;
    for (int j = 0; j < 8; ++j) {
        p[j] = logits[token * experts + lane + 32*j];
        peak = fmaxf(peak, p[j]);
    }
    for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor(peak, i, 32));
    float sum = 0.f;
    for (float &v : p) { v = expf(v - peak); sum += v; }
    const float inv = 1.f / sum32(sum);
    for (float &v : p) v *= inv;
    float selected = 0.f, subtotal = 0.f;
    for (int rank = 0; rank < ranks; ++rank) {
        int id = lane;
        float best = p[0];
        for (int j = 1; j < 8; ++j)
            if (p[j] > best) { best = p[j]; id = lane + 32*j; }
        for (int i = 16; i; i /= 2) {
            int other = __shfl_xor(id, i, 32);
            float v = __shfl_xor(best, i, 32);
            if (v > best || (v == best && other < id)) { id = other; best = v; }
        }
        if (lane == rank) { ids[token*ranks + rank] = id; selected = best; }
        // Match the original reduction by accumulating on the expert's lane.
        if (id % 32 == lane) { subtotal += best; p[id / 32] = -INFINITY; }
    }
    const float norm = 1.f / fmaxf(sum32(subtotal), 6.103515625e-5f);
    if (lane < ranks) weights[token*ranks + lane] = selected * norm;
}

static __global__ void gates_wmma(const float *__restrict__ x, const float *__restrict__ router,
                                  float *__restrict__ logits) {
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int e0 = (blockIdx.x * 4 + threadIdx.y) * 16;
    const int t0 = blockIdx.y * 16;
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const float *w_row = router + size_t(e0 + r) * hidden;
    const float *x_tok = x + size_t(t0 + r) * hidden;
    Float8 acc{};
    for (int k = 0; k < hidden; k += 16) {
        Float8 wf, xf;
        __builtin_memcpy(&wf, w_row + k + half, sizeof(Float8));
        __builtin_memcpy(&xf, x_tok + k + half, sizeof(Float8));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
            __builtin_convertvector(wf, Half8), __builtin_convertvector(xf, Half8), acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        logits[size_t(t0 + r) * experts + (e0 + half + i)] = acc[i];
}

static __global__ void gates_shared(const float *__restrict__ x, const float *__restrict__ shared,
                                    float *__restrict__ scores) {
    const int token = blockIdx.x, tid = threadIdx.x;
    x += size_t(token) * hidden;
    float v = 0;
    for (int i = 2 * tid; i < hidden; i += 512) {
        v = fmaf(shared[i], x[i], v);
        v = fmaf(shared[i + 1], x[i + 1], v);
    }
    __shared__ float waves[8];
    v = sum32(v);
    if (!(tid % 32)) waves[tid / 32] = v;
    __syncthreads();
    if (tid < 32) {
        v = sum32(tid < 8 ? waves[tid] : 0.f);
        if (!tid) scores[token] = v;
    }
}

template<int N>
static __global__ void gates_n(const float *__restrict__ x, const float *__restrict__ router,
                               const float *__restrict__ shared, float *__restrict__ logits,
                               float *__restrict__ scores) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row > experts) return;
    const int lane = threadIdx.x;
    const float4 *w = reinterpret_cast<const float4 *>(row == experts ? shared : router + size_t(row) * hidden);
    float acc[N]{};
    for (int i = lane; i < hidden / 4; i += 32) {
        const float4 wv = w[i];
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float4 xv = reinterpret_cast<const float4 *>(x + size_t(t) * hidden)[i];
            acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) acc[t] = sum32(acc[t]);
    if (!lane) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            if (row == experts) scores[t] = acc[t];
            else logits[size_t(t) * experts + row] = acc[t];
        }
    }
}

void Moe::route(const hip::Stream &s, int count) {
    if (count == fast_rows) {
        gates_wmma<<<dim3(experts / 64, count / 16), dim3(32, 4), 0, s.get()>>>(
            input.data(), router.data(), logits.data());
        hip::check(hipGetLastError());
        gates_shared<<<count, 256, 0, s.get()>>>(input.data(), shared_gate.data(), scores.data());
    } else if (count == tokens) {
        gates_n<tokens><<<(experts + 4) / 4, dim3(32, 4), 0, s.get()>>>(
            input.data(), router.data(), shared_gate.data(), logits.data(), scores.data());
    } else if (count == 1) {
        gates_n<1><<<(experts + 4) / 4, dim3(32, 4), 0, s.get()>>>(
            input.data(), router.data(), shared_gate.data(), logits.data(), scores.data());
    } else {
        gates<<<dim3(experts+1, count), 256, 0, s.get()>>>(input.data(), router.data(), shared_gate.data(),
                                                           logits.data(), scores.data());
    }
    hip::check(hipGetLastError());
    route_top8<<<count, 32, 0, s.get()>>>(logits.data(), ids.data(), weights.data());
    hip::check(hipGetLastError());
}

static __device__ __forceinline__ int dot8(const int8_t *w, const int8_t *x) {
    int v[2], u[2];
    __builtin_memcpy(v, w, 8);
    __builtin_memcpy(u, x, 8);
    int dot = __builtin_amdgcn_sudot4(true, v[0], true, u[0], 0, false);
    return __builtin_amdgcn_sudot4(true, v[1], true, u[1], dot, false);
}

// Widths through fourteen have at most two shared groups after the routed slots.
static __device__ __forceinline__ int active_slots() {
    return min(paired_rows*ranks, int(gridDim.y)-1);
}

template<int N, bool Gate, bool Prefill, bool Pair = false>
static __device__ __forceinline__ void rows(const int *members, const Weight *w, const Weight *gate,
                                            const Activation *x, float *out, int row, int active = active_slots()) {
    constexpr int width = Gate ? hidden : inner, height = Gate ? inner : hidden;
    static_assert(!Pair || (!Gate && !Prefill));
    // Bound the lane so both adjacent rows can share the same activation loads.
    const int lane = Pair ? threadIdx.x % 32 : threadIdx.x, offset = (lane % 4) * 8;
    float up[N]{}, gates[N]{}, next[N]{};
    int inputs[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        int slot = members[i];
        int token = slot < active ? slot/ranks : slot-active;
        inputs[i] = (Gate ? token : slot) * (width/32);
    }
    if constexpr (Prefill) {
        // Even an expert visited by only one token uses the multi-token dispatch.
        prefill_q8_lane<N>(w, x, width/32, inputs, lane, up);
        if constexpr (Gate) prefill_q8_lane<N>(gate, x, width/32, inputs, lane, gates);
    } else if constexpr (Gate) {
        for (int b = lane/4; b < width/32; b += 8) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const auto &a = x[inputs[j] + b];
                const int u = dot8(w[b].qs + offset, a.qs + offset);
                const int g = dot8(gate[b].qs + offset, a.qs + offset);
                up[j] += fmaf(float(w[b].d)*float(a.data.d), float(u), 0.f);
                gates[j] += fmaf(float(gate[b].d)*float(a.data.d), float(g), 0.f);
            }
        }
    } else {
        verify_q8_lane<N, false>(w, x, width/32, inputs, lane, up);
        if constexpr (Pair) verify_q8_lane<N, false>(w + width/32, x, width/32, inputs, lane, next);
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        float v = sum32(up[j]);
        if constexpr (Gate) {
            const float g = sum32(gates[j]) + 0.f;
            v = (v + 0.f) * (g / (1.f + expf(-g)));
        }
        if constexpr (Pair) {
            float other = sum32(next[j]);
            if (!lane) {
                out[members[j] * height + row] = v;
                out[members[j] * height + row + 1] = other;
            }
        } else if (!lane) out[members[j] * height + row] = v;
    }
}

// One token has a single contribution per rank and one shared expert.
// The slot is already the output row, so no group construction is needed.
template<bool Gate>
static __global__ void single(const int *ids, const Weight *w, const Weight *gate,
                              const Weight *shared, const Weight *shared_gate,
                              const Activation *x, float *out) {
    const int row = blockIdx.x * 4 + threadIdx.y, slot = blockIdx.y;
    constexpr int blocks = (Gate ? hidden : inner) / 32;
    const bool routed = slot < ranks;
    const int base = (routed ? ids[slot]*matrix_blocks : 0) + row*blocks;
    w = (routed ? w : shared) + base;
    if constexpr (Gate) gate = (routed ? gate : shared_gate) + base;
    rows<1, Gate, false>(&slot, w, gate, x, out, row);
}

template<bool Gate, bool Prefill, bool Wide = false>
static __global__ void grouped(const Group *groups, const Weight *w, const Weight *gate,
                               const Weight *shared, const Weight *shared_gate,
                               const Activation *x, float *out) {
    constexpr bool pair = Wide && !Gate;
    const int row = (blockIdx.x * 4 + threadIdx.y) * (pair ? 2 : 1), slot = blockIdx.y;
    constexpr int blocks = (Gate ? hidden : inner) / 32;
    const auto &g = groups[slot];
    const int n = g.n, expert = g.expert;
    const int *members = g.members;
    if (!n) return;
    const int active = Wide ? prompt_rows*ranks : active_slots();
    if (slot >= active) {
        w = shared;
        if constexpr (Gate) gate = shared_gate;
    }
    const int base = expert * matrix_blocks + row * blocks;
    w += base;
    if constexpr (Gate) gate += base;
    switch (n) {
        case 1: rows<1, Gate, Prefill, pair>(members, w, gate, x, out, row, active); break;
        case 2: rows<2, Gate, Prefill, pair>(members, w, gate, x, out, row, active); break;
        case 3: rows<3, Gate, Prefill, pair>(members, w, gate, x, out, row, active); break;
        case 4: rows<4, Gate, Prefill, pair>(members, w, gate, x, out, row, active); break;
        case 5: rows<5, Gate, Prefill, pair>(members, w, gate, x, out, row, active); break;
        case 6: rows<6, Gate, Prefill, pair>(members, w, gate, x, out, row, active); break;
        case 7: rows<7, Gate, Prefill, pair>(members, w, gate, x, out, row, active); break;
    }
}

static __global__ void prepare(const int *ids, Group *groups) {
    const int slot = blockIdx.x, lane = threadIdx.x;
    const int active = int(gridDim.x)-1;
    if (slot == active) {
        if (!lane) {
            auto &g = groups[slot];
            g.expert = 0;
            g.n = active/ranks;
            for (int i=0; i<g.n; ++i) g.members[i] = active+i;
        }
        return;
    }
    const int expert = ids[slot];
    const uint64_t lo = uint32_t(__ballot(lane < active && ids[lane] == expert));
    const uint64_t hi = uint32_t(__ballot(lane + 32 < active && ids[lane + 32] == expert));
    if (!lane) {
        auto &g = groups[slot];
        g.expert = expert;
        g.n = group(lo | (hi << 32), slot, g.members);
    }
}

// One lane finds this expert's rank in each token. Only every seventh
// occurrence starts a group, so the existing seven-row kernels can consume it.
template<int Width>
static __global__ void prepare_prompt(const int *ids, Group *groups) {
    static_assert(Width <= 32);
    constexpr int active = Width*ranks;
    const int slot = blockIdx.x, lane = threadIdx.x;
    auto &g = groups[slot];
    if (slot >= active) {
        if (!lane) { g.expert = 0; g.n = tokens; }
        if (lane < tokens) g.members[lane] = active + (slot-active)*tokens + lane;
        return;
    }
    const int expert = ids[slot];
    int member = -1;
    if (lane < Width) {
        for (int r = 0; r < ranks; ++r)
            if (ids[lane*ranks+r] == expert) member = lane*ranks+r;
    }
    const unsigned mask = __ballot(member >= 0);
    const int start = __popc(mask & ((1u << (slot/ranks))-1));
    const int n = start % tokens ? 0 : min(tokens, __popc(mask)-start);
    if (!lane) { g.expert = expert; g.n = n; }
    const int i = __popc(mask & ((1u << lane)-1))-start;
    if (member >= 0 && i >= 0 && i < n) g.members[i] = member;
}

template<int Width>
static __global__ void prepare_wide(const int *ids, int *counts, int *members) {
    static_assert(Width <= 512 && Width % 8 == 0);
    const int e = blockIdx.x, tid = threadIdx.x;
    if (e >= experts) {
        constexpr int per = Width / 8;
        const int chunk = e - experts;
        if (!tid) counts[e] = per;
        if (tid < per) members[e * Width + tid] = Width * ranks + chunk * per + tid;
        return;
    }
    int member = -1;
    if (tid < Width) {
        for (int r = 0; r < ranks; ++r)
            if (ids[tid * ranks + r] == e) member = tid * ranks + r;
    }
    const int wave = tid / 32, lane = tid % 32;
    const unsigned mask = __ballot(member >= 0);
    const int wave_count = __popc(mask);
    const int lane_off = __popc(mask & ((1u << lane) - 1));
    __shared__ int wave_totals[16];
    if (!lane) wave_totals[wave] = wave_count;
    __syncthreads();
    int base = 0;
    for (int w = 0; w < wave; ++w) base += wave_totals[w];
    if (member >= 0) members[e * Width + base + lane_off] = member;
    if (!tid) {
        int total = 0;
        for (int w = 0; w < 16; ++w) total += wave_totals[w];
        counts[e] = total;
    }
}

template<bool Gate, int Width>
static __global__ void grouped_wide(const int *__restrict__ counts, const int *__restrict__ members,
                                    const Weight *__restrict__ w, const Weight *__restrict__ gate,
                                    const Weight *__restrict__ shared, const Weight *__restrict__ shared_gate,
                                    const Activation *__restrict__ x, float *__restrict__ out) {
    using Int8x8 = signed char __attribute__((ext_vector_type(8)));
    using Int32x8 = int __attribute__((ext_vector_type(8)));
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 16, slot = blockIdx.y;
    const int total = counts[slot];
    if (!total) return;
    constexpr int active = Width * ranks;
    constexpr int width = Gate ? hidden : inner, height = Gate ? inner : hidden, blocks = width / 32;
    const bool is_shared = slot >= experts;
    if (is_shared) {
        w = shared;
        if constexpr (Gate) gate = shared_gate;
    }
    const int lane = threadIdx.x, r = lane & 15, half = (lane >> 4) * 8;
    const size_t base = size_t(is_shared ? 0 : slot) * matrix_blocks + size_t(row0 + r) * blocks;
    const Weight *w_row = w + base;
    const Weight *g_row = Gate ? (gate + base) : nullptr;
    const int *m = members + size_t(slot) * Width;

    for (int off = 0; off < total; off += 64) {
        const int rem = total - off;
        const int nt = (rem + 15) / 16 < 4 ? (rem + 15) / 16 : 4;
        int ns[4]{}, mr[4]{};
        const Activation *xt[4]{};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int rk = rem - k * 16;
            ns[k] = rk > 0 ? (rk < 16 ? rk : 16) : 0;
            mr[k] = ns[k] ? m[off + k * 16 + min(r, ns[k] - 1)] : m[off];
            const int tok_r = mr[k] < active ? (mr[k] / ranks) : (mr[k] - active);
            xt[k] = x + size_t(Gate ? tok_r : mr[k]) * blocks;
        }
        float up_acc[4][8]{}, gate_acc[4][8]{};
        for (int b = 0; b < blocks; ++b) {
            const Weight &wb = w_row[b];
            Int8x8 a0, a1;
            __builtin_memcpy(&a0, wb.qs + half, 8);
            __builtin_memcpy(&a1, wb.qs + 16 + half, 8);
            const float wd = float(wb.d);
            float wds[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) wds[i] = __shfl(wd, half + i, 32);
            Int8x8 g0{}, g1{};
            float gwds[8]{};
            if constexpr (Gate) {
                const Weight &gb = g_row[b];
                __builtin_memcpy(&g0, gb.qs + half, 8);
                __builtin_memcpy(&g1, gb.qs + 16 + half, 8);
                const float gwd = float(gb.d);
#pragma unroll
                for (int i = 0; i < 8; ++i) gwds[i] = __shfl(gwd, half + i, 32);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= nt) break;
                const Activation &xb = xt[k][b];
                Int8x8 b0, b1;
                __builtin_memcpy(&b0, xb.qs + half, 8);
                __builtin_memcpy(&b1, xb.qs + 16 + half, 8);
                Int32x8 ud{};
                ud = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, ud, false);
                ud = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, ud, false);
                const float xd = float(xb.data.d);
#pragma unroll
                for (int i = 0; i < 8; ++i) up_acc[k][i] = fmaf(wds[i] * xd, float(ud[i]), up_acc[k][i]);
                if constexpr (Gate) {
                    Int32x8 gd{};
                    gd = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, g0, true, b0, gd, false);
                    gd = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, g1, true, b1, gd, false);
#pragma unroll
                    for (int i = 0; i < 8; ++i) gate_acc[k][i] = fmaf(gwds[i] * xd, float(gd[i]), gate_acc[k][i]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < nt && r < ns[k]) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = up_acc[k][i];
                    if constexpr (Gate) {
                        const float g = gate_acc[k][i];
                        v = v * (g / (1.f + expf(-g)));
                    }
                    out[size_t(mr[k]) * height + (row0 + half + i)] = v;
                }
            }
        }
    }
}

template<bool Prefill>
void Moe::run(const hip::Stream &s, int count, hip::Event (*events)[5],
              const hip::Buffer<Activation> *packed) {
    if (count < 1 || (count > tokens && !wide_prompt(count)) || (Prefill && count != tokens))
        throw std::invalid_argument("active tokens");
    if (events) (*events)[0].record(s);
    route(s, count);
    const int groups_count = count*ranks + (wide_prompt(count) ? count/tokens : 1);
    if (!packed) {
        encode<<<count*hidden/256, 256, 0, s.get()>>>(input.data(), xq.data());
        hip::check(hipGetLastError());
        packed = &xq;
    } else if (packed->size() < size_t(count)*hidden/32) {
        throw std::invalid_argument("Swift encoded MoE input");
    }
    if (events) (*events)[1].record(s);
    if (count == 1) {
        single<true><<<dim3(inner/4, ranks+1), dim3(32,4), 0, s.get()>>>(ids.data(),
            routed.up.data(), routed.gate.data(), shared.up.data(), shared.gate.data(), packed->data(), mid.data());
    } else if (count == fast_rows) {
        prepare_wide<fast_rows><<<experts + 8, 512, 0, s.get()>>>(ids.data(), expert_counts->data(), expert_members->data());
        hip::check(hipGetLastError());
        grouped_wide<true, fast_rows><<<dim3(inner/64, experts + 8), dim3(32,4), 0, s.get()>>>(
            expert_counts->data(), expert_members->data(),
            routed.up.data(), routed.gate.data(), shared.up.data(), shared.gate.data(), packed->data(), mid.data());
    } else {
        if (count==prompt_rows)
            prepare_prompt<prompt_rows><<<groups_count, 32, 0, s.get()>>>(ids.data(), groups.data());
        else if (count==paired_rows)
            prepare_prompt<paired_rows><<<groups_count, 32, 0, s.get()>>>(ids.data(), groups.data());
        else
            prepare<<<groups_count, 32, 0, s.get()>>>(ids.data(), groups.data());
        hip::check(hipGetLastError());
        if (count == prompt_rows)
            grouped<true, false, true><<<dim3(inner/4, groups_count), dim3(32,4), 0, s.get()>>>(groups.data(),
                routed.up.data(), routed.gate.data(), shared.up.data(), shared.gate.data(), packed->data(), mid.data());
        else grouped<true, Prefill><<<dim3(inner/4, groups_count), dim3(32,4), 0, s.get()>>>(groups.data(),
            routed.up.data(), routed.gate.data(), shared.up.data(), shared.gate.data(), packed->data(), mid.data());
    }
    hip::check(hipGetLastError());
    if (events) (*events)[2].record(s);
    encode<<<(count*(ranks+1))*inner/256, 256, 0, s.get()>>>(mid.data(), midq.data());
    hip::check(hipGetLastError());
    if (count == 1) {
        single<false><<<dim3(hidden/4, ranks+1), dim3(32,4), 0, s.get()>>>(ids.data(),
            routed.down.data(), nullptr, shared.down.data(), nullptr, midq.data(), down.data());
    } else if (count == fast_rows) {
        grouped_wide<false, fast_rows><<<dim3(hidden/64, experts + 8), dim3(32,4), 0, s.get()>>>(
            expert_counts->data(), expert_members->data(),
            routed.down.data(), nullptr, shared.down.data(), nullptr, midq.data(), down.data());
    } else if (count == prompt_rows) {
        grouped<false, false, true><<<dim3(hidden/8, groups_count), dim3(32,4), 0, s.get()>>>(groups.data(),
            routed.down.data(), nullptr, shared.down.data(), nullptr, midq.data(), down.data());
    } else {
        grouped<false, Prefill><<<dim3(hidden/4, groups_count), dim3(32,4), 0, s.get()>>>(groups.data(),
            routed.down.data(), nullptr, shared.down.data(), nullptr, midq.data(), down.data());
    }
    hip::check(hipGetLastError());
    if (events) (*events)[3].record(s);
    combine(s, count);
    if (events) (*events)[4].record(s);
}

template void Moe::run<false>(const hip::Stream &, int, hip::Event (*)[5], const hip::Buffer<Activation> *);
template void Moe::run<true>(const hip::Stream &, int, hip::Event (*)[5], const hip::Buffer<Activation> *);

static __global__ void combine_rows(const float *down, const float *weights, const float *gate,
                                    float *mixed, float *gated, float *out) {
    // The reference rounds the gated shared expert before adding the routed sum.
#pragma clang fp contract(off)
    int i = blockIdx.x * 256 + threadIdx.x, token = i/hidden, first = token * ranks;
    float v = 0;
    for (int j = first; j < first+ranks; ++j)
        v = fmaf(down[j*hidden + i%hidden], weights[j], v);
    float shared = down[gridDim.x*256*ranks + i] * (1.f / (1.f + expf(-gate[token])));
    mixed[i] = v;
    gated[i] = shared;
    out[i] = v + shared;
}

void Moe::combine(const hip::Stream &s, int count) {
    combine_rows<<<count*hidden/256, 256, 0, s.get()>>>(down.data(), weights.data(), scores.data(),
                                                        mixed.data(), gated.data(), output.data());
    hip::check(hipGetLastError());
}
} // namespace engine::swift
