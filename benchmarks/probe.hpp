#pragma once

#include <string_view>

namespace probe {

inline bool address(std::string_view id) {
    if (id.size() != 12 || id[4] != ':' || id[7] != ':' || id[10] != '.') return false;
    for (int i : {0, 1, 2, 3, 5, 6, 8, 9, 11})
        if (std::string_view("0123456789abcdef").find(id[i]) == std::string_view::npos) return false;
    return id[8] <= '1' && id[11] <= '7';
}

inline bool preflight(std::string_view test) {
    return test == "identify" || test == "alloc" || test == "smoke";
}

inline unsigned peer_bytes(std::string_view test) {
    if (test == "peer-smoke") return 4;
    if (test == "peer-4k" || test == "peer-latency") return 4096;
    if (test == "peer-1m") return 1u << 20;
    if (test == "peer-128m" || test == "peer-bandwidth" || test == "peer-ring") return 128u << 20;
    return 0;
}

inline bool valid(std::string_view test, int count, const char *const *devices, const char *visible = nullptr) {
    if (count < 1 || count > 3) return false;
    for (int i = 0; i < count; ++i) {
        if (!address(devices[i])) return false;
        for (int j = 0; j < i; ++j)
            if (std::string_view(devices[i]) == devices[j]) return false;
    }
    if (preflight(test)) {
        if (count != 1 || !visible || !*visible) return false;
        const std::string_view id = visible;
        if (id.substr(0, 4) == "GPU-")
            return id.size() > 4 && id.find_first_not_of("0123456789abcdefABCDEF", 4) == id.npos;
        return id.find_first_not_of("0123456789") == id.npos;
    }
    if (peer_bytes(test)) {
        if (count != (test == "peer-ring" ? 3 : 2) || !visible) return false;
        const std::string_view mask = visible;
        if (mask.size() != 21u * count - 1) return false;
        for (int i = 0; i < count; ++i) {
            if (i && mask[21*i - 1] != ',') return false;
            const auto id = mask.substr(21*i, 20);
            if (id.substr(0, 4) != "GPU-" || id.find_first_not_of("0123456789abcdef", 4) != id.npos)
                return false;
            for (int j = 0; j < i; ++j)
                if (id == mask.substr(21*j, 20)) return false;
        }
        return true;
    }
    if (test == "peer") return count == 2;
    if (test == "h2d" || test == "d2h") return true;
    return count == 1 && (test == "vram" || test == "direct" || test == "graph");
}

} // namespace probe
