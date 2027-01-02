#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace engine::hy41 {

struct ImageSpan {
    int offset = 0; // token index of first image placeholder token in full prompt
    int count = 0;  // (gh / 2) * ((gw / 2) + 1)
    int gh = 0;     // patch grid height (H / 16)
    int gw = 0;     // patch grid width  (W / 16)
    uint64_t hash = 0;

    bool operator==(const ImageSpan &o) const {
        return offset == o.offset && count == o.count && gh == o.gh && gw == o.gw && hash == o.hash;
    }
    bool operator!=(const ImageSpan &o) const { return !(*this == o); }
};

inline int image_span_mrope_step(const ImageSpan &s) {
    const int rows = s.gh >> 1;
    const int cols = (s.gw >> 1) + 1;
    return std::max(rows, cols);
}

// Exact cumulative M-RoPE position delta after all complete images in `spans`.
inline int compute_rope_delta(const std::vector<ImageSpan> &spans) {
    int delta = 0;
    for (const auto &s : spans) delta += image_span_mrope_step(s) - s.count;
    return delta;
}

// Return the subset of sorted `spans` completely contained in [0, pos).
inline std::vector<ImageSpan> prefix_image_spans(const std::vector<ImageSpan> &spans, int pos) {
    std::vector<ImageSpan> out;
    for (const auto &s : spans) {
        if (s.offset + s.count <= pos) out.push_back(s);
        else break;
    }
    return out;
}

// Clamp a token-level prefix match `raw_c` to the longest prefix where both sorted image lists
// agree identically on every image span before the cut (and never split inside an image span).
inline int clamp_prefix_for_images(int raw_c,
                                   const std::vector<ImageSpan> &cached_imgs,
                                   const std::vector<ImageSpan> &req_imgs) {
    if (raw_c <= 0) return 0;
    int limit = raw_c;
    const size_t nc = cached_imgs.size();
    const size_t nr = req_imgs.size();
    size_t i = 0;
    while (i < nc || i < nr) {
        if (i < nc && i < nr && cached_imgs[i] == req_imgs[i]) {
            const auto &s = cached_imgs[i];
            if (s.offset >= limit) return limit;
            if (s.offset + s.count > limit) return std::min(limit, s.offset);
            ++i;
        } else {
            int cut = limit;
            if (i < nc) cut = std::min(cut, cached_imgs[i].offset);
            if (i < nr) cut = std::min(cut, req_imgs[i].offset);
            return std::min(limit, cut);
        }
    }
    return limit;
}

// True if `pos` falls strictly inside any image span in `spans`.
inline bool pos_inside_image_span(const std::vector<ImageSpan> &spans, int pos) {
    for (const auto &s : spans) {
        if (s.offset < pos && pos < s.offset + s.count) return true;
        if (s.offset >= pos) break;
    }
    return false;
}

// Clamp `raw_c` for image spans and, when `align4` is true (multimodal requests), align down to a
// 4-token boundary without ever landing inside an image span (preserves exact 2D M-RoPE for DSA pools).
inline int clamp_prefix_for_images(int raw_c,
                                   const std::vector<ImageSpan> &cached_imgs,
                                   const std::vector<ImageSpan> &req_imgs,
                                   bool align4) {
    if (!align4) return clamp_prefix_for_images(raw_c, cached_imgs, req_imgs);
    int cur = raw_c;
    while (cur > 0) {
        int clamped = clamp_prefix_for_images(cur, cached_imgs, req_imgs);
        if ((clamped & 3) == 0) return clamped;
        cur = clamped & ~3;
    }
    return 0;
}

// True if `a` and `b` have identical image spans throughout [0, pos).
inline bool images_match_prefix(const std::vector<ImageSpan> &a,
                                const std::vector<ImageSpan> &b,
                                int pos) {
    return clamp_prefix_for_images(pos, a, b) == pos;
}

// Build full 3D M-RoPE position table [3, n_p] matching HYV4VL get_mrope_input_positions
// and return the exact rope_delta for decode tokens at >= n_p.
inline int build_mrope_positions(int n_p,
                                 const std::vector<ImageSpan> &spans,
                                 std::vector<int32_t> &pos3_full) {
    if (n_p < 0) throw std::runtime_error("invalid prompt length");
    pos3_full.assign(size_t(3) * size_t(n_p), 0);
    int start_pos = 0;
    int start_idx = 0;
    for (const auto &s : spans) {
        const int rows = s.gh >> 1;
        const int cols = (s.gw >> 1) + 1;
        const int count = rows * cols;
        if (s.count != count || s.gh <= 0 || s.gw <= 0 || (s.gh & 1) || (s.gw & 1) ||
            s.offset < start_pos || s.offset + count > n_p) {
            throw std::runtime_error("image span out of bounds");
        }
        for (int p = start_pos; p < s.offset; ++p) {
            pos3_full[0 * size_t(n_p) + p] = start_idx;
            pos3_full[1 * size_t(n_p) + p] = start_idx;
            pos3_full[2 * size_t(n_p) + p] = start_idx;
            ++start_idx;
        }
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const int p = s.offset + r * cols + c;
                pos3_full[0 * size_t(n_p) + p] = start_idx;
                pos3_full[1 * size_t(n_p) + p] = start_idx + r;
                pos3_full[2 * size_t(n_p) + p] = start_idx + c;
            }
        }
        start_idx += std::max(rows, cols);
        start_pos = s.offset + count;
    }
    for (int p = start_pos; p < n_p; ++p) {
        pos3_full[0 * size_t(n_p) + p] = start_idx;
        pos3_full[1 * size_t(n_p) + p] = start_idx;
        pos3_full[2 * size_t(n_p) + p] = start_idx;
        ++start_idx;
    }
    int max_pos = 0;
    for (int32_t v : pos3_full) if (v > max_pos) max_pos = v;
    return (n_p > 0) ? (max_pos + 1 - n_p) : 0;
}

} // namespace engine::hy41
