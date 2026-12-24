#include "gguf.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <regex>

namespace engine {
namespace {

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(size_t) == 8, "GGUF and state budgets require 64-bit arithmetic");
constexpr uint64_t budget = 64 << 20;

struct Reader {
    std::vector<char> bytes;
    size_t pos = 0;
    size_t items = 0;

    const char *take(size_t n) {
        require(n <= bytes.size() - pos, "truncated GGUF");
        pos += n;
        return bytes.data() + pos - n;
    }

    template<class T> T read() {
        T v;
        std::memcpy(&v, take(sizeof(T)), sizeof(T));
        return v;
    }

    std::string text() {
        auto n = read<uint64_t>();
        require(n <= 1 << 20, "oversized GGUF string");
        return {take(n), n};
    }

    uint64_t number(unsigned kind) {
        switch (kind) {
            case 0: return read<uint8_t>();
            case 2: return read<uint16_t>();
            case 4: return read<uint32_t>();
            case 5: {
                auto n = read<int32_t>();
                require(n >= 0, "negative GGUF integer");
                return n;
            }
            case 10: return read<uint64_t>();
            default: throw std::invalid_argument("unsupported GGUF integer");
        }
    }

    Field field() {
        auto kind = read<uint32_t>();
        if (kind == 6) return read<float>();
        if (kind == 7) {
            auto v = read<uint8_t>();
            require(v <= 1, "invalid boolean");
            return bool(v);
        }
        if (kind == 8) return text();
        if (kind != 9) return number(kind);
        auto elem = read<uint32_t>();
        auto n = read<uint64_t>();
        require(n <= (1 << 18) && n <= (1 << 19) - items, "oversized GGUF array");
        items += n;
        if (elem == 8) {
            Strings result(n);
            for (auto &v : result) v = text();
            return result;
        }
        if (elem == 7) {
            Flags result(n);
            for (size_t i = 0; i < n; ++i) {
                auto v = read<uint8_t>();
                require(v <= 1, "invalid boolean");
                result[i] = v;
            }
            return result;
        }
        Numbers result(n);
        for (auto &v : result) v = number(elem);
        return result;
    }
};

struct Record {
    uint64_t offset, elements;
    unsigned kind;
    std::string name;
    Numbers dims;
};

template<class Block>
void load_expert(Tensor &t, const Record &r, const char *data) {
    auto &blocks = t.expert.emplace<std::vector<Block>>(r.elements/256);
    std::memcpy(blocks.data(), data, blocks.size()*sizeof(Block));
    for (const auto &block : blocks) require(std::isfinite(float(block.scale)), "bad expert scale");
}

void load(Tensor &t, const Record &r, const char *data) {
    t.kind = r.kind;
    t.dims = r.dims;
    if (r.kind == 14) return load_expert<iq::Q6K>(t, r, data);
    if (r.kind == 16) return load_expert<iq::IQ2XXS>(t, r, data);
    if (r.kind == 19) return load_expert<iq::IQ1S>(t, r, data);
    if (r.kind == 8) {
        t.blocks.resize(r.elements / 32);
        std::memcpy(t.blocks.data(), data, t.blocks.size() * sizeof(Q8Block));
        for (const auto &block : t.blocks)
            if (!std::isfinite(float(block.scale))) throw std::invalid_argument("bad Q8 scale");
        return;
    }
    t.values.resize(r.elements);
    if (r.kind == 0) {
        std::memcpy(t.values.data(), data, r.elements * 4);
    } else {
        for (auto &v : t.values) {
            _Float16 half;
            std::memcpy(&half, data, 2);
            data += 2;
            v = float(half);
        }
    }
    for (float v : t.values)
        if (!std::isfinite(v)) throw std::invalid_argument("nonfinite GGUF weight");
}

} // namespace

File::File(const std::filesystem::path &first) {
    std::smatch split;
    const auto filename = first.filename().string();
    unsigned count = 1;
    if (std::regex_match(filename, split, std::regex(R"((.+)-(\d{5})-of-(\d{5})\.gguf)"))) {
        require(split[2] == "00001", "expected first GGUF shard");
        count = std::stoul(split[3]);
    }
    require(count && count <= 16, "invalid shard count");
    uint64_t remaining = budget, elements = budget / 4;
    for (unsigned index = 0; index < count; ++index) {
        auto path = first;
        if (index) {
            char suffix[32];
            std::snprintf(suffix, sizeof(suffix), "-%05u-of-%05u.gguf", index+1, count);
            path = first.parent_path() / (split[1].str() + suffix);
        }
        require(std::filesystem::is_regular_file(path), "expected regular GGUF");
        auto size = std::filesystem::file_size(path);
        require(size && size <= remaining, "fixture exceeds file budget");
        remaining -= size;
        Reader r{std::vector<char>(size)};
        std::ifstream file(path, std::ios::binary);
        require(bool(file.read(r.bytes.data(), size)), "cannot read GGUF");
        require(r.read<uint32_t>() == 0x46554747 && r.read<uint32_t>() == 3, "expected GGUF v3");
        auto nt = r.read<uint64_t>(), nk = r.read<uint64_t>();
        require(nt <= 4096 && nk <= 4096, "oversized GGUF directory");
        std::map<std::string, Field> fields;
        for (size_t i = 0; i < nk; ++i) {
            auto key = r.text();
            require(!key.empty() && fields.emplace(key, r.field()).second, "bad metadata key");
        }
        uint64_t align = 32;
        if (fields.contains("general.alignment")) align = std::get<uint64_t>(fields.at("general.alignment"));
        require(align <= 4096 && std::has_single_bit(align), "invalid GGUF alignment");
        if (count > 1 || fields.contains("split.no") || fields.contains("split.count") ||
            fields.contains("split.tensors.count")) {
            require(std::get<uint64_t>(fields.at("split.no")) == index &&
                    std::get<uint64_t>(fields.at("split.count")) == count &&
                    std::get<uint64_t>(fields.at("split.tensors.count")) > 0, "invalid split");
        }
        if (!index) meta = std::move(fields);
        else {
            for (auto &[key, value] : fields)
                if (key != "split.no" && key != "general.alignment")
                    require(meta.at(key) == value, "inconsistent split metadata");
        }
        std::vector<Record> records(nt);
        for (auto &entry : records) {
            entry.name = r.text();
            auto rank = r.read<uint32_t>();
            require(!entry.name.empty() && rank && rank <= 4, "bad tensor rank or name");
            entry.dims.resize(rank);
            entry.elements = 1;
            for (auto &n : entry.dims) {
                n = r.read<uint64_t>();
                require(n && n <= elements / entry.elements, "invalid tensor size");
                entry.elements *= n;
            }
            elements -= entry.elements;
            entry.kind = r.read<uint32_t>();
            require(entry.kind == 0 || entry.kind == 1 ||
                    (entry.kind == 8 && entry.dims[0] % 32 == 0) ||
                    ((entry.kind == 14 || entry.kind == 16 || entry.kind == 19) && entry.dims[0] % 256 == 0), "unsupported tensor format");
            entry.offset = r.read<uint64_t>();
        }
        auto base = (r.pos + align - 1) & ~(align - 1);
        std::ranges::sort(records, {}, &Record::offset);
        uint64_t end = 0;
        for (auto &entry : records) {
            uint64_t length = entry.elements*(entry.kind == 0 ? 4 : 2);
            if (entry.kind == 8) length = (entry.elements/32)*sizeof(Q8Block);
            if (entry.kind == 14) length = (entry.elements/256)*sizeof(iq::Q6K);
            if (entry.kind == 16) length = (entry.elements/256)*sizeof(iq::IQ2XXS);
            if (entry.kind == 19) length = (entry.elements/256)*sizeof(iq::IQ1S);
            require(entry.offset % align == 0 && entry.offset >= end && base <= size &&
                    entry.offset <= size - base && length <= size - base - entry.offset,
                    "misaligned, overlapping or truncated tensor");
            auto [it, inserted] = tensors.try_emplace(entry.name);
            require(inserted, "duplicate tensor");
            load(it->second, entry, r.bytes.data() + base + entry.offset);
            end = entry.offset + length;
        }
    }
    require(!tensors.empty() && (!meta.contains("split.tensors.count") ||
            get<uint64_t>("split.tensors.count") == tensors.size()), "incomplete GGUF");
}

} // namespace engine
