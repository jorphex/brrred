#include "probe.hpp"

int main() {
    using probe::valid;
    const char *cards[] = {"0000:01:00.0", "0000:03:00.0", "0000:02:00.0"};
    if (valid("all", 1, cards) || valid("peer", 1, cards) || valid("peer", 3, cards) ||
        !valid("peer", 2, cards) || valid("h2d", 0, cards) || valid("d2h", 4, cards)) return 1;
    for (auto test : {"identify", "alloc", "smoke"}) {
        if (!valid(test, 1, cards, "0") || !valid(test, 1, cards, "GPU-0123456789abcdef") ||
            valid(test, 2, cards, "0") || valid(test, 1, cards, nullptr)) return 1;
        for (auto mask : {"", "-1", "all", "0,1", "0 1", "GPU-", "GPU-abc,1"})
            if (valid(test, 1, cards, mask)) return 1;
    }
    constexpr auto pair = "GPU-0123456789abcdef,GPU-fedcba9876543210";
    constexpr auto triple = "GPU-0123456789abcdef,GPU-fedcba9876543210,GPU-1111111111111111";
    using probe::peer_bytes;
    if (peer_bytes("peer") || peer_bytes("peer-smoke") != 4 || peer_bytes("peer-4k") != 4096 ||
        peer_bytes("peer-latency") != 4096 || peer_bytes("peer-1m") != 1048576 ||
        peer_bytes("peer-128m") != 134217728 || peer_bytes("peer-bandwidth") != 134217728 ||
        peer_bytes("peer-ring") != 134217728) return 1;
    if (!valid("peer-ring", 3, cards, triple) || valid("peer-ring", 3, cards) ||
        valid("peer-ring", 2, cards, pair) || valid("peer-ring", 3, cards, pair) ||
        valid("peer-ring", 3, cards, "GPU-0123456789abcdef,GPU-fedcba9876543210,GPU-0123456789abcdef") ||
        valid("peer-ring", 3, cards, "GPU-0123456789abcdef,GPU-fedcba9876543210,GPU-1111111111111111,"))
        return 1;
    for (auto test : {"peer-smoke", "peer-4k", "peer-latency", "peer-1m", "peer-128m", "peer-bandwidth"}) {
        if (!valid(test, 2, cards, pair) || valid(test, 1, cards, pair) ||
            valid(test, 3, cards, triple) || valid(test, 2, cards, triple) || valid(test, 2, cards)) return 1;
        for (auto mask : {"", "0,1", "GPU-0123456789abcdef", "GPU-0123456789abcdef,GPU-0123456789abcdef",
                          "GPU-0123456789abcdef,GPU-fedcba9876543210,2", "GPU-0123456789abcdef GPU-fedcba9876543210",
                          "GPU-0123456789abcdef,GPU-fedcba987654321g", "GPU-123,GPU-456"})
            if (valid(test, 2, cards, mask)) return 1;
    }
    for (auto test : {"vram", "direct", "graph"})
        if (!valid(test, 1, cards) || valid(test, 2, cards)) return 1;
    for (auto test : {"h2d", "d2h"})
        for (int n = 1; n <= 3; ++n)
            if (!valid(test, n, cards)) return 1;
    for (auto bad : {"", "0", "0000:01:00.0", "0000:03:00.8", "0000:gg:00.0", "0000:03:20.0"}) {
        cards[1] = bad;
        if (valid("peer-ring", 3, cards, triple)) return 1;
        for (auto test : {"peer", "peer-smoke", "peer-4k", "peer-latency", "peer-1m", "peer-128m", "peer-bandwidth"})
            if (valid(test, 2, cards, pair)) return 1;
    }
}
