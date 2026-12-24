#pragma once

#include "../kernels/q8.hpp"
#include "../kernels/iq_blocks.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace engine {

inline void require(bool valid, std::string_view message) {
    if (!valid) throw std::invalid_argument(std::string(message));
}

using Numbers = std::vector<uint64_t>;
using Flags = std::vector<bool>;
using Strings = std::vector<std::string>;
using Field = std::variant<uint64_t, float, bool, std::string, Numbers, Flags, Strings>;

struct Tensor {
    unsigned kind = 0;
    Numbers dims; // GGUF order, fastest dimension first
    std::vector<float> values;
    std::vector<Q8Block> blocks;
    std::variant<std::monostate, std::vector<iq::Q6K>, std::vector<iq::IQ2XXS>, std::vector<iq::IQ1S>> expert;

    const float *data() const {
        require(kind <= 1, "expected floating point tensor");
        return values.data();
    }
};

struct File {
    explicit File(const std::filesystem::path &first);
    std::map<std::string, Field> meta;
    std::map<std::string, Tensor> tensors;

    template<class T>
    const T &get(const std::string &name) const {
        auto it = meta.find(name);
        require(it != meta.end() && std::holds_alternative<T>(it->second), "invalid " + name);
        return std::get<T>(it->second);
    }

    const Tensor &weight(const std::string &name, Numbers shape, bool packed = false, unsigned format = 0) const {
        auto it = tensors.find(name);
        require(it != tensors.end() && it->second.dims == shape &&
                (format ? it->second.kind == format :
                 it->second.kind <= 1 || (packed && it->second.kind == 8)), "invalid tensor " + name);
        return it->second;
    }
};

} // namespace engine
