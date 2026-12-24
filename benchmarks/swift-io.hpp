#pragma once

#include "hip/selection.hpp"
#include <charconv>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace engine::swift {
inline std::vector<int> read_mask(std::istream &input) {
    std::vector<int> mask;
    for (std::string word; input >> word;) {
        int id;
        auto end = word.data() + word.size();
        auto parsed = std::from_chars(word.data(), end, id);
        if (parsed.ec != std::errc{} || parsed.ptr != end || id < 0 || id >= vocab)
            throw std::runtime_error("suppressed id");
        mask.push_back(id);
    }
    if (input.bad() || !input.eof()) throw std::runtime_error("mask read");
    return mask;
}

inline bool present(const char *name) {
    auto status = std::filesystem::symlink_status(name);
    if (status.type() == std::filesystem::file_type::not_found) return false;
    if (!std::filesystem::is_regular_file(status)) throw std::runtime_error(name);
    return true;
}

inline void marker(const char *name) {
    std::ofstream file(name);
    file.close();
    if (!file) throw std::runtime_error(name);
}
} // namespace engine::swift
