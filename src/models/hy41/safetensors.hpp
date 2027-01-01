#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace engine::hy41 {

struct TensorInfo {
    std::string shard;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0; // absolute byte offset inside shard file
    uint64_t nbytes = 0;
};

namespace detail {

inline void require(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

inline void skip_ws(const std::string &s, size_t &p) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
}

inline std::string parse_str(const std::string &s, size_t &p) {
    skip_ws(s, p);
    require(p < s.size() && s[p] == '"', "safetensors json: expected '\"'");
    ++p;
    std::string out;
    while (p < s.size() && s[p] != '"') {
        if (s[p] == '\\') {
            ++p;
            require(p < s.size(), "safetensors json: truncated escape");
            out.push_back(s[p++]);
        } else {
            out.push_back(s[p++]);
        }
    }
    require(p < s.size() && s[p] == '"', "safetensors json: unterminated string");
    ++p;
    return out;
}

inline int64_t parse_int(const std::string &s, size_t &p) {
    skip_ws(s, p);
    bool neg = false;
    if (p < s.size() && s[p] == '-') { neg = true; ++p; }
    require(p < s.size() && std::isdigit(static_cast<unsigned char>(s[p])), "safetensors json: expected int");
    uint64_t v = 0;
    const uint64_t limit = neg ? (uint64_t(INT64_MAX) + 1ULL) : uint64_t(INT64_MAX);
    while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
        const uint64_t d = uint64_t(s[p++] - '0');
        require(v <= (limit - d) / 10ULL, "safetensors json: int overflow");
        v = v * 10ULL + d;
    }
    if (neg) return (v == uint64_t(INT64_MAX) + 1ULL) ? INT64_MIN : -int64_t(v);
    return int64_t(v);
}

inline bool pread_all_raw(int fd, void *dst, size_t nbytes, off_t off) {
    uint8_t *out = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, out + done, nbytes - done, off + off_t(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += size_t(r);
    }
    return true;
}

inline void skip_value(const std::string &s, size_t &p, int depth = 0) {
    require(depth < 64, "safetensors json: max nesting depth exceeded");
    skip_ws(s, p);
    require(p < s.size(), "safetensors json: unexpected eof");
    char c = s[p];
    if (c == '"') { (void)parse_str(s, p); return; }
    if (c == '{') {
        ++p;
        skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return; }
        while (p < s.size()) {
            (void)parse_str(s, p);
            skip_ws(s, p); require(p < s.size() && s[p] == ':', "expected ':'"); ++p;
            skip_value(s, p, depth + 1);
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            require(p < s.size() && s[p] == '}', "expected '}'"); ++p; return;
        }
    }
    if (c == '[') {
        ++p;
        skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return; }
        while (p < s.size()) {
            skip_value(s, p, depth + 1);
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            require(p < s.size() && s[p] == ']', "expected ']'"); ++p; return;
        }
    }
    while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' && !std::isspace(static_cast<unsigned char>(s[p])))
        ++p;
}

} // namespace detail

class SafetensorsModel {
    std::string dir_;
    std::unordered_map<std::string, TensorInfo> tensors_;
    mutable std::mutex fd_mu_;
    mutable std::unordered_map<std::string, int> fds_;

    int get_fd(const std::string &shard) const {
        std::lock_guard<std::mutex> lk(fd_mu_);
        auto it = fds_.find(shard);
        if (it != fds_.end()) return it->second;
        detail::require(!shard.empty() && shard[0] != '/' && shard.find("..") == std::string::npos,
                        ("invalid shard name: " + shard).c_str());
        std::string path = dir_ + "/" + shard;
        int fd = ::open(path.c_str(), O_RDONLY);
        detail::require(fd >= 0, ("failed to open shard: " + path).c_str());
        fds_[shard] = fd;
        return fd;
    }

    void parse_shard_header(const std::string &shard) {
        int fd = get_fd(shard);
        struct stat st_buf{};
        detail::require(::fstat(fd, &st_buf) == 0 && st_buf.st_size >= 8, "safetensors shard stat failed");
        const uint64_t file_size = uint64_t(st_buf.st_size);
        uint64_t hlen = 0;
        detail::require(detail::pread_all_raw(fd, &hlen, 8, 0), "safetensors header len");
        detail::require(hlen > 0 && hlen < (64ULL << 20) && 8ULL + hlen <= file_size, "safetensors header bounds");
        std::string hdr(hlen, '\0');
        detail::require(detail::pread_all_raw(fd, hdr.data(), size_t(hlen), 8), "safetensors header read");
        const uint64_t base = 8 + hlen;
        const uint64_t data_size = file_size - base;
        size_t p = 0;
        detail::skip_ws(hdr, p);
        detail::require(p < hdr.size() && hdr[p] == '{', "shard header '{'");
        ++p;
        detail::skip_ws(hdr, p);
        if (p < hdr.size() && hdr[p] == '}') return;
        while (p < hdr.size()) {
            std::string name = detail::parse_str(hdr, p);
            detail::skip_ws(hdr, p);
            detail::require(p < hdr.size() && hdr[p] == ':', "shard ':'");
            ++p;
            if (name == "__metadata__") {
                detail::skip_value(hdr, p);
            } else {
                detail::skip_ws(hdr, p);
                detail::require(p < hdr.size() && hdr[p] == '{', "tensor '{'");
                ++p;
                TensorInfo info;
                info.shard = shard;
                uint64_t off0 = 0, off1 = 0;
                while (p < hdr.size()) {
                    std::string field = detail::parse_str(hdr, p);
                    detail::skip_ws(hdr, p);
                    detail::require(p < hdr.size() && hdr[p] == ':', "field ':'");
                    ++p;
                    if (field == "dtype") {
                        info.dtype = detail::parse_str(hdr, p);
                    } else if (field == "shape") {
                        detail::skip_ws(hdr, p);
                        detail::require(p < hdr.size() && hdr[p] == '[', "shape '['");
                        ++p;
                        detail::skip_ws(hdr, p);
                        if (p < hdr.size() && hdr[p] != ']') {
                            while (p < hdr.size()) {
                                info.shape.push_back(detail::parse_int(hdr, p));
                                detail::skip_ws(hdr, p);
                                if (p < hdr.size() && hdr[p] == ',') { ++p; continue; }
                                break;
                            }
                        }
                        detail::require(p < hdr.size() && hdr[p] == ']', "shape ']'");
                        ++p;
                    } else if (field == "data_offsets") {
                        detail::skip_ws(hdr, p);
                        detail::require(p < hdr.size() && hdr[p] == '[', "offsets '['");
                        ++p;
                        const int64_t s_off0 = detail::parse_int(hdr, p);
                        detail::skip_ws(hdr, p);
                        detail::require(p < hdr.size() && hdr[p] == ',', "offsets ','");
                        ++p;
                        const int64_t s_off1 = detail::parse_int(hdr, p);
                        detail::require(s_off0 >= 0 && s_off1 >= s_off0 && uint64_t(s_off1) <= data_size,
                                        "safetensors data_offsets out of bounds");
                        off0 = uint64_t(s_off0);
                        off1 = uint64_t(s_off1);
                        detail::skip_ws(hdr, p);
                        detail::require(p < hdr.size() && hdr[p] == ']', "offsets ']'");
                        ++p;
                    } else {
                        detail::skip_value(hdr, p);
                    }
                    detail::skip_ws(hdr, p);
                    if (p < hdr.size() && hdr[p] == ',') { ++p; continue; }
                    detail::require(p < hdr.size() && hdr[p] == '}', "tensor '}'");
                    ++p;
                    break;
                }
                info.data_offset = base + off0;
                info.nbytes = off1 - off0;
                tensors_.emplace(std::move(name), std::move(info));
            }
            detail::skip_ws(hdr, p);
            if (p < hdr.size() && hdr[p] == ',') { ++p; continue; }
            break;
        }
    }

public:
    explicit SafetensorsModel(const std::string &model_dir) : dir_(model_dir) {
        std::string idx_path = dir_ + "/model.safetensors.index.json";
        std::ifstream f(idx_path);
        detail::require(f.is_open(), ("failed to open " + idx_path).c_str());
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        size_t pos = text.find("\"weight_map\"");
        detail::require(pos != std::string::npos, "missing weight_map in index.json");
        pos = text.find('{', pos);
        detail::require(pos != std::string::npos, "missing weight_map '{'");
        ++pos;
        std::vector<std::string> shards;
        std::unordered_map<std::string, bool> seen;
        while (pos < text.size()) {
            detail::skip_ws(text, pos);
            detail::require(pos < text.size(), "index.json unexpected eof");
            if (text[pos] == '}') break;
            (void)detail::parse_str(text, pos);
            detail::skip_ws(text, pos);
            detail::require(pos < text.size() && text[pos] == ':', "index ':'");
            ++pos;
            std::string shard = detail::parse_str(text, pos);
            if (!seen[shard]) { seen[shard] = true; shards.push_back(shard); }
            detail::skip_ws(text, pos);
            if (pos < text.size() && text[pos] == ',') ++pos;
        }
        for (const auto &sh : shards) parse_shard_header(sh);
    }

    ~SafetensorsModel() {
        for (auto &kv : fds_) ::close(kv.second);
    }

    bool has(const std::string &name) const { return tensors_.count(name) != 0; }

    const TensorInfo &info(const std::string &name) const {
        auto it = tensors_.find(name);
        detail::require(it != tensors_.end(), ("missing tensor: " + name).c_str());
        return it->second;
    }

    void read_slice(const std::string &name, uint64_t byte_off, uint64_t nbytes, void *dst,
                    bool evict = true) const {
        const auto &t = info(name);
        detail::require(byte_off <= t.nbytes && nbytes <= t.nbytes - byte_off,
                        ("slice out of bounds: " + name).c_str());
        int fd = get_fd(t.shard);
        detail::require(detail::pread_all_raw(fd, dst, size_t(nbytes), off_t(t.data_offset + byte_off)),
                        ("pread failed: " + name).c_str());
        // Evict large disjoint weight chunks (>= 16 MiB, e.g. EP expert slices) so loading >62 GiB doesn't thrash page cache.
        if (evict && nbytes >= (16ULL << 20)) {
            (void)::posix_fadvise(fd, off_t(t.data_offset + byte_off), off_t(nbytes), POSIX_FADV_DONTNEED);
        }
    }

    void read_all(const std::string &name, void *dst, uint64_t expected_bytes, bool evict = true) const {
        const auto &t = info(name);
        detail::require(t.nbytes == expected_bytes, ("unexpected tensor size: " + name).c_str());
        read_slice(name, 0, expected_bytes, dst, evict);
    }

    struct MmapRegion {
        void *base = MAP_FAILED;
        size_t map_len = 0;
        const uint8_t *data = nullptr;
        uint64_t nbytes = 0;
        MmapRegion() = default;
        MmapRegion(MmapRegion &&o) noexcept : base(o.base), map_len(o.map_len), data(o.data), nbytes(o.nbytes) {
            o.base = MAP_FAILED; o.data = nullptr; o.map_len = 0; o.nbytes = 0;
        }
        MmapRegion &operator=(MmapRegion &&o) noexcept {
            if (this != &o) {
                reset();
                base = o.base; map_len = o.map_len; data = o.data; nbytes = o.nbytes;
                o.base = MAP_FAILED; o.data = nullptr; o.map_len = 0; o.nbytes = 0;
            }
            return *this;
        }
        void reset() {
            if (base != MAP_FAILED) { ::munmap(base, map_len); base = MAP_FAILED; data = nullptr; }
        }
        ~MmapRegion() { reset(); }
    };

    MmapRegion mmap_tensor(const std::string &name) const {
        const auto &t = info(name);
        int fd = get_fd(t.shard);
        const size_t pg = size_t(::sysconf(_SC_PAGESIZE));
        const uint64_t aligned = (t.data_offset / pg) * pg;
        const size_t delta = size_t(t.data_offset - aligned);
        const size_t map_len = delta + size_t(t.nbytes);
        void *p = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, off_t(aligned));
        detail::require(p != MAP_FAILED, ("mmap failed: " + name).c_str());
        ::madvise(p, map_len, MADV_RANDOM);
        MmapRegion r;
        r.base = p;
        r.map_len = map_len;
        r.data = static_cast<const uint8_t *>(p) + delta;
        r.nbytes = t.nbytes;
        return r;
    }
};

// Multi-threaded NVMe pread Engram table reader (QD=16) for HY4.1 Flash (4 modules at 0-based layers 1, 11, 21, 31).
class EngramHost {
public:
    static constexpr int kNumModules = 4;
    static constexpr int kLayers[4] = {1, 11, 21, 31};
    static constexpr int kCols = 16;   // 2 n-grams (bigram + trigram) x 8 heads
    static constexpr int kRowDim = 96; // BF16 elements per head row
    static constexpr int kPadId = 120002;
    static constexpr int kVocab = 120832;
    static constexpr int kThreads = 32;

    std::vector<int32_t> token_map;
    int64_t pad_cid = 0;
    std::array<std::array<uint64_t, 3>, 4> mults{};
    std::array<std::array<uint64_t, 16>, 4> primes{};
    std::array<std::array<uint64_t, 16>, 4> offsets{};
    std::array<int, 4> fds{{-1, -1, -1, -1}};
    std::array<uint64_t, 4> base_offs{{0, 0, 0, 0}};

    // Persistent 16-thread pool for high-QD NVMe random reads (zero thread-spawn overhead per token).
    struct Pool {
        std::vector<std::thread> workers;
        std::mutex mu;
        std::condition_variable cv, done_cv;
        std::function<void(int)> job;
        int gen = 0;
        int remaining = 0;
        bool stop = false;

        Pool() {
            workers.reserve(kThreads);
            for (int t = 0; t < kThreads; ++t) {
                workers.emplace_back([this, t]() {
                    int my_gen = 0;
                    for (;;) {
                        std::function<void(int)> fn;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk, [&]() { return stop || gen != my_gen; });
                            if (stop) return;
                            my_gen = gen;
                            fn = job;
                        }
                        fn(t);
                        std::lock_guard<std::mutex> lk(mu);
                        if (--remaining == 0) done_cv.notify_one();
                    }
                });
            }
        }
        ~Pool() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_all();
            for (auto &w : workers) w.join();
        }
        void run(const std::function<void(int)> &fn) {
            {
                std::lock_guard<std::mutex> lk(mu);
                job = fn;
                remaining = kThreads;
                ++gen;
            }
            cv.notify_all();
            std::unique_lock<std::mutex> lk(mu);
            done_cv.wait(lk, [&]() { return remaining == 0; });
        }
    };
    mutable std::unique_ptr<Pool> pool_;

    ~EngramHost() {
        pool_.reset();
        for (int fd : fds) if (fd >= 0) ::close(fd);
    }

    void load(const SafetensorsModel &sf, const std::string &model_dir) {
        primes = {{
            {10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147,
             10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259},
            {10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453,
             10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571},
            {10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747,
             10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903},
            {10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057,
             10313063, 10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201},
        }};
        mults = {{
            {81853575799317ULL, 39690085502883ULL, 24229915018165ULL},
            {19457948045719ULL, 44729556510419ULL, 84779352922315ULL},
            {72974230057307ULL, 21530602121221ULL, 55998057243097ULL},
            {29128509562787ULL, 16745155128523ULL, 22474588302733ULL},
        }};
        for (int m = 0; m < 4; ++m) {
            uint64_t acc = 0;
            for (int c = 0; c < 16; ++c) { offsets[m][c] = acc; acc += primes[m][c]; }
            const std::string key = "model.layers." + std::to_string(kLayers[m]) +
                                    ".engram_layer.multi_head_embedding.embedding.weight";
            const auto &ti = sf.info(key);
            detail::require(ti.nbytes == acc * kRowDim * 2ULL, "engram table size mismatch");
            std::string path = model_dir + "/" + ti.shard;
            fds[m] = ::open(path.c_str(), O_RDONLY);
            detail::require(fds[m] >= 0, "open engram shard failed");
            (void)::posix_fadvise(fds[m], 0, 0, POSIX_FADV_RANDOM);
            base_offs[m] = ti.data_offset;
        }
        const auto &lt = sf.info("model.layers.1.engram_layer.lookup_table");
        detail::require((lt.nbytes % 4) == 0 && (lt.nbytes / 4) <= size_t(kVocab),
                        "engram lookup_table size exceeds kVocab");
        const size_t n_lt = size_t(lt.nbytes / 4);
        token_map.resize(kVocab);
        sf.read_all("model.layers.1.engram_layer.lookup_table", token_map.data(), lt.nbytes);
        for (size_t i = n_lt; i < kVocab; ++i) token_map[i] = int32_t(i);
        pad_cid = token_map[kPadId];
        pool_ = std::make_unique<Pool>();
    }

    // Parallel QD=16 fetch of [T, 16, 96] BF16 rows for one module.
    void fetch(int mod, const int32_t *all_tokens, int start, int T,
               uint16_t *out_bf16, uint8_t *out_valid) const {
        const auto &m = mults[mod];
        const auto &pr = primes[mod];
        const auto &off = offsets[mod];
        const int fd = fds[mod];
        const uint64_t base = base_offs[mod];
        auto cid = [&](int idx) -> int64_t {
            if (idx < 0) return -1;
            int32_t tok = all_tokens[idx];
            return (tok < 0 || tok >= kVocab) ? -1 : int64_t(token_map[tok]);
        };
        std::vector<uint64_t> row_ids(size_t(T) * kCols);
        for (int i = 0; i < T; ++i) {
            const int pos = start + i;
            int64_t c0 = cid(pos);
            bool dead = c0 < 0;
            out_valid[i] = dead ? 0 : 1;
            uint64_t t0 = uint64_t(dead ? pad_cid : c0);
            int64_t c1 = cid(pos - 1);
            int64_t c2 = cid(pos - 2);
            uint64_t t1 = uint64_t(c1 < 0 ? pad_cid : c1);
            uint64_t t2 = uint64_t(c2 < 0 ? pad_cid : c2);
            uint64_t r1 = (t0 * m[0]) ^ (t1 * m[1]);
            uint64_t r2 = r1 ^ (t2 * m[2]);
            for (int h = 0; h < 8; ++h) {
                row_ids[size_t(i) * kCols + h]     = (r1 % pr[h]) + off[h];
                row_ids[size_t(i) * kCols + 8 + h] = (r2 % pr[8 + h]) + off[8 + h];
            }
        }
        const int total = T * kCols;
        std::atomic<bool> io_err{false};
        pool_->run([&](int tid) {
            for (int idx = tid; idx < total; idx += kThreads) {
                const uint64_t foff = base + row_ids[idx] * kRowDim * 2ULL;
                if (!detail::pread_all_raw(fd, out_bf16 + size_t(idx) * kRowDim, kRowDim * 2ULL, off_t(foff))) {
                    io_err.store(true, std::memory_order_relaxed);
                }
            }
        });
        detail::require(!io_err.load(std::memory_order_relaxed), "engram fetch pread failed");
    }

    // Parallel fetch of a single Engram module `mod` (0..3) for token range [t_begin, t_end) into T_stride-strided buffer.
    void fetch_mod_batch_range(int mod, const int32_t *all_tokens, int start, int t_begin, int t_end, int T_stride,
                               uint16_t *out_bf16, uint8_t *out_valid) const {
        const int n_tok = t_end - t_begin;
        if (n_tok <= 0) return;
        auto cid = [&](int idx) -> int64_t {
            if (idx < 0) return -1;
            int32_t tok = all_tokens[idx];
            return (tok < 0 || tok >= kVocab) ? -1 : int64_t(token_map[tok]);
        };
        const int total = n_tok * kCols;
        uint64_t row_ids[8 * kCols]; // B_ver <= 8 -> at most 128 entries (stack-allocated, zero heap alloc!)
        std::vector<uint64_t> row_ids_dyn;
        uint64_t *rids = row_ids;
        if (total > 8 * kCols) {
            row_ids_dyn.resize(total);
            rids = row_ids_dyn.data();
        }
        const auto &m = mults[mod];
        const auto &pr = primes[mod];
        const auto &off = offsets[mod];
        for (int ti = 0; ti < n_tok; ++ti) {
            const int t = t_begin + ti;
            const int pos = start + t;
            int64_t c0 = cid(pos);
            bool dead = c0 < 0;
            uint64_t t0 = uint64_t(dead ? pad_cid : c0);
            int64_t c1 = cid(pos - 1);
            int64_t c2 = cid(pos - 2);
            uint64_t t1 = uint64_t(c1 < 0 ? pad_cid : c1);
            uint64_t t2 = uint64_t(c2 < 0 ? pad_cid : c2);
            out_valid[mod * T_stride + t] = dead ? 0 : 1;
            uint64_t r1 = (t0 * m[0]) ^ (t1 * m[1]);
            uint64_t r2 = r1 ^ (t2 * m[2]);
            const size_t base_i = size_t(ti) * kCols;
            for (int h = 0; h < 8; ++h) {
                rids[base_i + h]     = (r1 % pr[h]) + off[h];
                rids[base_i + 8 + h] = (r2 % pr[8 + h]) + off[8 + h];
            }
        }
        std::atomic<bool> io_err{false};
        pool_->run([&](int tid) {
            for (int idx = tid; idx < total; idx += kThreads) {
                const int ti = idx / kCols;
                const int col = idx - ti * kCols;
                const int t = t_begin + ti;
                const uint64_t foff = base_offs[mod] + rids[idx] * kRowDim * 2ULL;
                uint16_t *dst = out_bf16 + ((size_t(mod) * T_stride + t) * kCols + col) * kRowDim;
                if (!detail::pread_all_raw(fds[mod], dst, kRowDim * 2ULL, off_t(foff))) {
                    io_err.store(true, std::memory_order_relaxed);
                }
            }
        });
        detail::require(!io_err.load(std::memory_order_relaxed), "engram fetch_mod_batch_range pread failed");
    }

    // Parallel fetch of ALL 4 modules for token range [t_begin, t_end) into a T_stride-strided batch buffer.
    void fetch_all4_batch_range(const int32_t *all_tokens, int start, int t_begin, int t_end, int T_stride,
                                uint16_t *out_bf16, uint8_t *out_valid) const {
        const int n_tok = t_end - t_begin;
        if (n_tok <= 0) return;
        auto cid = [&](int idx) -> int64_t {
            if (idx < 0) return -1;
            int32_t tok = all_tokens[idx];
            return (tok < 0 || tok >= kVocab) ? -1 : int64_t(token_map[tok]);
        };
        const int total = 4 * n_tok * kCols;
        std::vector<uint64_t> row_ids(total);
        for (int ti = 0; ti < n_tok; ++ti) {
            const int t = t_begin + ti;
            const int pos = start + t;
            int64_t c0 = cid(pos);
            bool dead = c0 < 0;
            uint64_t t0 = uint64_t(dead ? pad_cid : c0);
            int64_t c1 = cid(pos - 1);
            int64_t c2 = cid(pos - 2);
            uint64_t t1 = uint64_t(c1 < 0 ? pad_cid : c1);
            uint64_t t2 = uint64_t(c2 < 0 ? pad_cid : c2);
            for (int mod = 0; mod < 4; ++mod) {
                out_valid[mod * T_stride + t] = dead ? 0 : 1;
                const auto &m = mults[mod];
                const auto &pr = primes[mod];
                const auto &off = offsets[mod];
                uint64_t r1 = (t0 * m[0]) ^ (t1 * m[1]);
                uint64_t r2 = r1 ^ (t2 * m[2]);
                const size_t base_i = (size_t(mod) * n_tok + ti) * kCols;
                for (int h = 0; h < 8; ++h) {
                    row_ids[base_i + h]     = (r1 % pr[h]) + off[h];
                    row_ids[base_i + 8 + h] = (r2 % pr[8 + h]) + off[8 + h];
                }
            }
        }
        std::atomic<bool> io_err{false};
        pool_->run([&](int tid) {
            for (int idx = tid; idx < total; idx += kThreads) {
                const int mod = idx / (n_tok * kCols);
                const int rem = idx - mod * (n_tok * kCols);
                const int ti = rem / kCols;
                const int col = rem - ti * kCols;
                const int t = t_begin + ti;
                const uint64_t foff = base_offs[mod] + row_ids[idx] * kRowDim * 2ULL;
                uint16_t *dst = out_bf16 + ((size_t(mod) * T_stride + t) * kCols + col) * kRowDim;
                if (!detail::pread_all_raw(fds[mod], dst, kRowDim * 2ULL, off_t(foff))) {
                    io_err.store(true, std::memory_order_relaxed);
                }
            }
        });
        detail::require(!io_err.load(std::memory_order_relaxed), "engram fetch_all4_batch_range pread failed");
    }

    // Parallel QD=32 fetch of ALL 4 modules for a small batch of T tokens (e.g. T=8 verify = 512 rows in 1 call!).
    // Output layout: out_bf16[mod * T * 16 * 96 + t * 16 * 96 + col * 96], out_valid[mod * T + t].
    void fetch_all4_batch(const int32_t *all_tokens, int start, int T,
                          uint16_t *out_bf16, uint8_t *out_valid) const {
        fetch_all4_batch_range(all_tokens, start, 0, T, T, out_bf16, out_valid);
    }

    // Parallel QD=16 fetch of ALL 4 modules for a single decode token (64 rows across 16 threads = 4 rows/thread!).
    void fetch_all4_decode(const int32_t *all_tokens, int pos,
                           uint16_t *out_bf16, uint8_t *out_valid) const {
        auto cid = [&](int idx) -> int64_t {
            if (idx < 0) return -1;
            int32_t tok = all_tokens[idx];
            return (tok < 0 || tok >= kVocab) ? -1 : int64_t(token_map[tok]);
        };
        int64_t c0 = cid(pos);
        bool dead = c0 < 0;
        uint64_t t0 = uint64_t(dead ? pad_cid : c0);
        int64_t c1 = cid(pos - 1);
        int64_t c2 = cid(pos - 2);
        uint64_t t1 = uint64_t(c1 < 0 ? pad_cid : c1);
        uint64_t t2 = uint64_t(c2 < 0 ? pad_cid : c2);
        uint64_t row_ids[64];
        for (int mod = 0; mod < 4; ++mod) {
            out_valid[mod] = dead ? 0 : 1;
            const auto &m = mults[mod];
            const auto &pr = primes[mod];
            const auto &off = offsets[mod];
            uint64_t r1 = (t0 * m[0]) ^ (t1 * m[1]);
            uint64_t r2 = r1 ^ (t2 * m[2]);
            for (int h = 0; h < 8; ++h) {
                row_ids[mod * 16 + h]     = (r1 % pr[h]) + off[h];
                row_ids[mod * 16 + 8 + h] = (r2 % pr[8 + h]) + off[8 + h];
            }
        }
        std::atomic<bool> io_err{false};
        pool_->run([&](int tid) {
            for (int idx = tid; idx < 64; idx += kThreads) {
                const int mod = idx >> 4;
                const uint64_t foff = base_offs[mod] + row_ids[idx] * kRowDim * 2ULL;
                if (!detail::pread_all_raw(fds[mod], out_bf16 + size_t(idx) * kRowDim, kRowDim * 2ULL, off_t(foff))) {
                    io_err.store(true, std::memory_order_relaxed);
                }
            }
        });
        detail::require(!io_err.load(std::memory_order_relaxed), "engram fetch_all4_decode pread failed");
    }

    // Coalesced QD=32 fetch of ALL 4 modules for S <= 4 single-token decode anchors in 1 pool_->run().
    void fetch_all4_decode_multi(int S, const int32_t *const *hist_ptrs, const int *positions,
                                 uint16_t (*out_bf16)[4 * 16 * 96], uint8_t (*out_valid)[4]) const {
        if (S <= 0) return;
        uint64_t row_ids[4 * 64];
        for (int si = 0; si < S; ++si) {
            const int32_t *all_tokens = hist_ptrs[si];
            const int pos = positions[si];
            auto cid = [&](int idx) -> int64_t {
                if (idx < 0) return -1;
                int32_t tok = all_tokens[idx];
                return (tok < 0 || tok >= kVocab) ? -1 : int64_t(token_map[tok]);
            };
            int64_t c0 = cid(pos);
            bool dead = c0 < 0;
            uint64_t t0 = uint64_t(dead ? pad_cid : c0);
            int64_t c1 = cid(pos - 1);
            int64_t c2 = cid(pos - 2);
            uint64_t t1 = uint64_t(c1 < 0 ? pad_cid : c1);
            uint64_t t2 = uint64_t(c2 < 0 ? pad_cid : c2);
            for (int mod = 0; mod < 4; ++mod) {
                out_valid[si][mod] = dead ? 0 : 1;
                const auto &m = mults[mod];
                const auto &pr = primes[mod];
                const auto &off = offsets[mod];
                uint64_t r1 = (t0 * m[0]) ^ (t1 * m[1]);
                uint64_t r2 = r1 ^ (t2 * m[2]);
                const int base_i = si * 64 + mod * 16;
                for (int h = 0; h < 8; ++h) {
                    row_ids[base_i + h]     = (r1 % pr[h]) + off[h];
                    row_ids[base_i + 8 + h] = (r2 % pr[8 + h]) + off[8 + h];
                }
            }
        }
        const int total = S * 64;
        std::atomic<bool> io_err{false};
        pool_->run([&](int tid) {
            for (int idx = tid; idx < total; idx += kThreads) {
                const int si = idx >> 6;
                const int local = idx & 63;
                const int mod = local >> 4;
                const uint64_t foff = base_offs[mod] + row_ids[idx] * kRowDim * 2ULL;
                if (!detail::pread_all_raw(fds[mod], out_bf16[si] + size_t(local) * kRowDim, kRowDim * 2ULL, off_t(foff))) {
                    io_err.store(true, std::memory_order_relaxed);
                }
            }
        });
        detail::require(!io_err.load(std::memory_order_relaxed), "engram fetch_all4_decode_multi pread failed");
    }

    // Coalesced fetch of a single module `mod` across all S <= 4 batched slots' tail tokens [1, B_ver[si]) in 1 pool_->run().
    void fetch_mod_batch_multi(int mod, int S, const int32_t *const *hist_ptrs, const int *pos_a,
                               const int *B_ver, const int *slot_off, int T_stride,
                               uint16_t *out_bf16, uint8_t *out_valid) const {
        struct Task { uint64_t rid; int t_dst; int col; };
        Task tasks[8 * kCols]; // T_tot <= 8, tail <= 6 -> at most 96 tasks
        int n_tasks = 0;
        const auto &m = mults[mod];
        const auto &pr = primes[mod];
        const auto &off = offsets[mod];
        for (int si = 0; si < S; ++si) {
            if (B_ver[si] <= 1) continue;
            const int32_t *all_tokens = hist_ptrs[si];
            auto cid = [&](int idx) -> int64_t {
                if (idx < 0) return -1;
                int32_t tok = all_tokens[idx];
                return (tok < 0 || tok >= kVocab) ? -1 : int64_t(token_map[tok]);
            };
            for (int j = 1; j < B_ver[si]; ++j) {
                const int pos = pos_a[si] + j;
                const int t_dst = slot_off[si] + j;
                int64_t c0 = cid(pos);
                bool dead = c0 < 0;
                uint64_t t0 = uint64_t(dead ? pad_cid : c0);
                int64_t c1 = cid(pos - 1);
                int64_t c2 = cid(pos - 2);
                uint64_t t1 = uint64_t(c1 < 0 ? pad_cid : c1);
                uint64_t t2 = uint64_t(c2 < 0 ? pad_cid : c2);
                out_valid[mod * T_stride + t_dst] = dead ? 0 : 1;
                uint64_t r1 = (t0 * m[0]) ^ (t1 * m[1]);
                uint64_t r2 = r1 ^ (t2 * m[2]);
                for (int h = 0; h < 8; ++h) {
                    tasks[n_tasks++] = {(r1 % pr[h]) + off[h], t_dst, h};
                    tasks[n_tasks++] = {(r2 % pr[8 + h]) + off[8 + h], t_dst, 8 + h};
                }
            }
        }
        if (n_tasks == 0) return;
        std::atomic<bool> io_err{false};
        pool_->run([&](int tid) {
            for (int idx = tid; idx < n_tasks; idx += kThreads) {
                const auto &tk = tasks[idx];
                const uint64_t foff = base_offs[mod] + tk.rid * kRowDim * 2ULL;
                uint16_t *dst = out_bf16 + ((size_t(mod) * T_stride + tk.t_dst) * kCols + tk.col) * kRowDim;
                if (!detail::pread_all_raw(fds[mod], dst, kRowDim * 2ULL, off_t(foff))) {
                    io_err.store(true, std::memory_order_relaxed);
                }
            }
        });
        detail::require(!io_err.load(std::memory_order_relaxed), "engram fetch_mod_batch_multi pread failed");
    }
};

} // namespace engine::hy41
