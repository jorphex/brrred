#pragma once

#include "moe.hpp"
#include "selection.hpp"
#include <algorithm>
#include <charconv>
#include <istream>
#include <string>
#include <stdexcept>

namespace engine::swift {
struct Context {
    static constexpr int dense=2048, direct=4096, extended=8192, radix=16384, maximum=32768, fast=262144;
    const int target=96, draft=64, chunk=1;

    Context() = default;
    explicit Context(int n, int width=1) : target(n), draft(n), chunk(width) {
        if (n!=96 && n!=128 && n!=256 && n!=512 && n!=1024 && n!=dense && n!=direct && n!=extended &&
            n!=radix && n!=maximum && n!=fast)
            throw std::invalid_argument("Swift context size");
        if (n>direct && n!=fast && width!=14) throw std::invalid_argument("Swift context above 4096 requires prefill width 14");
        if (width==28 && n!=direct && n!=fast) throw std::invalid_argument("Swift prefill width 28 requires context 4096");
        if (width==fast_rows && n!=fast) throw std::invalid_argument("Swift prefill width 448 requires fast context");
        if (width<1 || (width>7 && width!=14 && width!=28 && width!=fast_rows)) throw std::invalid_argument("Swift prefill width");
    }
    int max_rows() const { return target==fast ? fast_rows : prompt_rows; }
    int prompt_width(int start, int remaining) const {
        // Only a complete opening block uses stock prefill arithmetic.
        if (!start) return remaining>=7 ? 7 : 1;
        // Long prompts must land on each native pause at 245, 483, ... after the seven-row opener.
        if (chunk==28 && target!=fast && start+remaining>512) remaining=std::min(remaining,238-(start-7)%238);
        if (chunk==fast_rows && remaining>=fast_rows) return fast_rows;
        if (chunk>=28 && remaining>=28) return 28;
        if (chunk>=14) return remaining>=14 ? 14 : std::min(7,remaining);
        return std::min(chunk,remaining);
    }
    bool indexed() const { return target>dense; }
    int stride() const { return (target+255)/256*256; }
};

struct Sampling {
    float temperature=1, top_p=.95f, presence=0;
};

struct Request {
    std::vector<int> prompt;
    int limit;
    int64_t seed;
    Sampling sampling{};
};

template<class T>
inline bool read_number(std::istream &in, T &value) {
    std::string word;
    if (!(in >> word)) return false;
    const auto end = word.data()+word.size();
    const auto result = std::from_chars(word.data(),end,value);
    return result.ec == std::errc{} && result.ptr == end;
}

inline Context read_context(std::istream &in) {
    int n;
    if (!read_number(in,n) || n==Context::fast) throw std::invalid_argument("Swift context");
    in >> std::ws;
    int chunk=1;
    if (!in.eof()) {
        if (!read_number(in,chunk)) throw std::invalid_argument("Swift prefill width");
        in >> std::ws;
    }
    if (!in.eof() || in.bad()) throw std::invalid_argument("Swift trailing context");
    return Context(n,chunk);
}

inline std::vector<Request> requests(std::istream &in, Context context={}) {
    int count;
    if (!read_number(in,count) || count < 1 || count > 4) throw std::invalid_argument("Swift request count");
    std::vector<Request> batch(count);
    for (auto &r : batch) {
        in >> std::ws;
        const bool custom=in.peek()=='s';
        auto &s=r.sampling;
        if (custom) {
            std::string tag;
            if (!(in>>tag) || tag!="s" || !read_number(in,s.temperature) ||
                !read_number(in,s.top_p) || !read_number(in,s.presence) ||
                !(s.temperature>=.01f && s.temperature<=2 && s.top_p>=.001f && s.top_p<=1 &&
                  s.presence>=0 && s.presence<=2))
                throw std::invalid_argument("Swift sampler settings");
        }
        int n;
        if (!read_number(in,n) || !read_number(in,r.limit) || !read_number(in,r.seed) || n < 1 || n > context.target || r.limit < 1 ||
            r.limit > context.target-n+1 || r.seed < (custom ? 0 : -1) || r.seed > UINT32_MAX)
            throw std::invalid_argument("Swift request bounds");
        r.prompt.resize(n);
        for (auto &id : r.prompt)
            if (!read_number(in,id) || id < 0 || id >= vocab) throw std::invalid_argument("Swift prompt ID");
    }
    in >> std::ws;
    if (!in.eof() || in.bad()) throw std::invalid_argument("Swift trailing request");
    return batch;
}

inline int draft_depth(std::istream &in, const std::vector<Request> &batch, Context context={}) {
    int depth;
    if (!read_number(in,depth) || (depth!=2 && depth!=4 && depth!=6))
        throw std::invalid_argument("DFlash depth");
    in >> std::ws;
    if (!in.eof() || in.bad()) throw std::invalid_argument("DFlash trailing depth");
    // The last speculative block can use one extra mask row for odd width.
    for (const auto &r : batch)
        if (r.prompt.size()+r.limit>size_t(context.draft)) throw std::invalid_argument("DFlash short request");
    return depth;
}

inline bool end_token(int id) {
    return id == 248044 || id == 248046 || (id >= 248063 && id <= 248065);
}
} // namespace engine::swift
