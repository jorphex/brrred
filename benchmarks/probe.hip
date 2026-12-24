#include <hip/hip_runtime.h>
#include "probe.hpp"
#include <strings.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HIP(call) check((call), #call, __LINE__)

static void check(hipError_t status, const char *call, int line) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "line %d: %s failed: %s\n", line, call, hipGetErrorString(status));
        std::exit(1);
    }
}

constexpr size_t bytes = 128u << 20;
constexpr int samples = 5;
constexpr int launches = 64;

struct Card {
    int id = -1;
    hipStream_t stream;
    unsigned *host = nullptr, *src = nullptr, *dst = nullptr;

    void select() const { HIP(hipSetDevice(id)); }
    void sync() const { HIP(hipStreamSynchronize(stream)); }
};

static unsigned pattern(int id, size_t i) {
    return 0x9e3779b9u * unsigned(i + 1) ^ (unsigned(id) + 1) * 0x85ebca6bu;
}

static void verify(const Card &c, int source, size_t size, bool on_host = false) {
    if (!on_host) {
        std::memset(c.host, 0, size);
        HIP(hipMemcpy(c.host, c.dst, size, hipMemcpyDeviceToHost));
    }
    for (size_t i = 0; i < size / sizeof(unsigned); ++i) {
        if (c.host[i] != pattern(source, i)) {
            std::fprintf(stderr, "device %d failed verification at word %zu\n", c.id, i);
            std::exit(1);
        }
    }
}

template<class Operation>
static double median_us(int iterations, Operation operation) {
    using clock = std::chrono::steady_clock;
    std::array<double, samples> times;
    operation(1);
    for (double &us : times) {
        auto start = clock::now();
        operation(iterations);
        us = std::chrono::duration<double, std::micro>(clock::now() - start).count() / iterations;
    }
    std::sort(times.begin(), times.end());
    return times[samples / 2];
}

static void bandwidth(const char *kind, int src, int dst, size_t size, double us, int factor = 1) {
    std::printf("{\"test\":\"%s\",\"src\":%d,\"dst\":%d,\"bytes\":%zu,"
                "\"us\":%.4f,\"GB_s\":%.4f}\n", kind, src, dst, size, us, factor * size / us / 1000);
}

__global__ void copy_words(uint4 *__restrict__ dst, const uint4 *__restrict__ src, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

// On a peer link the destination GPU reads the source memory directly.
static void copy_test(const Card &src, const Card &dst, size_t size, std::string_view test = {}) {
    dst.select();
    const bool local = src.id == dst.id;
    const bool small = size == 4096;
    const int words = int(size / sizeof(uint4));
    const int blocks = std::min(4096, (words + 255) / 256);
    HIP(hipMemsetAsync(dst.dst, 0, size, dst.stream));
    auto copy = [&](int n) {
        for (int i = 0; i < n; ++i) {
            copy_words<<<blocks, 256, 0, dst.stream>>>(reinterpret_cast<uint4 *>(dst.dst),
                                                       reinterpret_cast<uint4 *>(src.src), words);
            if (small) dst.sync();
        }
        HIP(hipGetLastError());
        if (!small) dst.sync();
    };
    if (test == "peer-1m" || test == "peer-128m") {
        copy(1);
        verify(dst, src.id, size);
        std::printf("{\"test\":\"%s\",\"src\":%d,\"dst\":%d,\"bytes\":%zu,\"kernels\":1}\n",
                    test.data(), src.id, dst.id, size);
        return;
    }
    double us = median_us(small ? 100 : 8, copy);
    verify(dst, src.id, size);
    const char *kind = local ? "vram" : small ? "peer_read_sync" : "peer_read";
    bandwidth(test.empty() ? kind : test.data(), src.id, dst.id, size, us, local ? 2 : 1);
}

static void host_test(Card *cards, int count, bool upload) {
    for (int i = 0; i < count; ++i) {
        auto &c = cards[i];
        c.select();
        if (upload) {
            for (size_t j = 0; j < bytes / sizeof(unsigned); ++j) c.host[j] = pattern(c.id, j);
            HIP(hipMemsetAsync(c.dst, 0, bytes, c.stream));
        } else {
            std::memset(c.host, 0, bytes);
        }
    }
    double us = median_us(8, [&](int n) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < count; ++i) {
                auto &c = cards[i];
                c.select();
                if (upload) {
                    HIP(hipMemcpyAsync(c.dst, c.host, bytes, hipMemcpyHostToDevice, c.stream));
                } else {
                    HIP(hipMemcpyAsync(c.host, c.src, bytes, hipMemcpyDeviceToHost, c.stream));
                }
            }
        }
        for (int i = 0; i < count; ++i) {
            cards[i].select();
            cards[i].sync();
        }
    });
    for (int i = 0; i < count; ++i) {
        cards[i].select();
        verify(cards[i], cards[i].id, bytes, !upload);
    }
    int device = count > 1 ? -2 : cards->id;
    bandwidth(upload ? "h2d" : "d2h", upload ? -1 : device, upload ? device : -1,
              count * bytes, us);
}

__global__ void increment(unsigned *counter) {
    ++*counter;
}

static int preflight_test(const Card &c, std::string_view test) {
    if (test == "identify") return 0;

    c.select();
    unsigned *counter = nullptr;
    unsigned value = 0;
    HIP(hipMalloc(&counter, sizeof(value)));
    if (test == "smoke") {
        HIP(hipMemcpy(counter, &value, sizeof(value), hipMemcpyHostToDevice));
        increment<<<1, 1>>>(counter);
        HIP(hipGetLastError());
        HIP(hipStreamSynchronize(nullptr));
        HIP(hipMemcpy(&value, counter, sizeof(value), hipMemcpyDeviceToHost));
    }
    HIP(hipFree(counter));
    if (test == "smoke" && value != 1) {
        std::fprintf(stderr, "Expected one increment, got %u\n", value);
        return 1;
    }
    std::printf("{\"test\":\"%s\",\"device\":%d,\"bytes\":%zu,\"kernels\":%u}\n",
                test.data(), c.id, sizeof(value), value);
    return 0;
}

static void launch_test(const Card &c, bool replay) {
    c.select();
    auto enqueue = [&] {
        for (int i = 0; i < launches; ++i) increment<<<1, 1, 0, c.stream>>>(c.dst);
        HIP(hipGetLastError());
    };
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    if (replay) {
        HIP(hipStreamBeginCapture(c.stream, hipStreamCaptureModeGlobal));
        enqueue();
        HIP(hipStreamEndCapture(c.stream, &graph));
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    }
    HIP(hipMemsetAsync(c.dst, 0, sizeof(unsigned), c.stream));
    constexpr int iterations = 32;
    double us = median_us(iterations, [&](int n) {
        for (int i = 0; i < n; ++i) {
            if (replay) HIP(hipGraphLaunch(exec, c.stream));
            else enqueue();
        }
        c.sync();
    });
    unsigned counter;
    HIP(hipMemcpy(&counter, c.dst, sizeof(counter), hipMemcpyDeviceToHost));
    if (counter != (1 + samples * iterations) * launches) {
        std::fprintf(stderr, "device %d failed launch count check\n", c.id);
        std::exit(1);
    }
    if (replay) {
        HIP(hipGraphExecDestroy(exec));
        HIP(hipGraphDestroy(graph));
    }
    std::printf("{\"test\":\"%s\",\"device\":%d,\"kernels\":%d,\"us\":%.4f}\n",
                replay ? "graph" : "direct", c.id, launches, us);
}

__global__ void read_word(unsigned *dst, const unsigned *src) {
    *dst = *src;
}

template<size_t Size>
static int peer_smoke(Card &src, Card &dst) {
    std::array<unsigned, Size / sizeof(unsigned)> values;
    for (size_t i = 0; i < values.size(); ++i) values[i] = pattern(src.id, i);
    src.select();
    HIP(hipMalloc(&src.src, Size));
    HIP(hipMemcpy(src.src, values.data(), Size, hipMemcpyHostToDevice));
    HIP(hipStreamSynchronize(nullptr));

    values.fill(0);
    dst.select();
    HIP(hipMalloc(&dst.dst, Size));
    HIP(hipMemcpy(dst.dst, values.data(), Size, hipMemcpyHostToDevice));
    HIP(hipDeviceEnablePeerAccess(src.id, 0));
    if constexpr (Size == sizeof(unsigned)) {
        read_word<<<1, 1>>>(dst.dst, src.src);
    } else {
        static_assert(Size == 256 * sizeof(uint4));
        copy_words<<<1, 256>>>(reinterpret_cast<uint4 *>(dst.dst),
                               reinterpret_cast<const uint4 *>(src.src), 256);
    }
    HIP(hipGetLastError());
    HIP(hipStreamSynchronize(nullptr));
    HIP(hipDeviceDisablePeerAccess(src.id));
    HIP(hipMemcpy(values.data(), dst.dst, Size, hipMemcpyDeviceToHost));
    HIP(hipFree(dst.dst));
    src.select();
    HIP(hipFree(src.src));
    for (size_t i = 0; i < values.size(); ++i) {
        const unsigned expected = pattern(src.id, i);
        if (values[i] != expected) {
            std::fprintf(stderr, "Peer read at word %zu expected %08x, got %08x\n", i, expected, values[i]);
            return 1;
        }
    }
    std::printf("{\"test\":\"%s\",\"src\":%d,\"dst\":%d,\"bytes\":%zu,\"kernels\":1}\n",
                Size == sizeof(unsigned) ? "peer-smoke" : "peer-4k", src.id, dst.id, Size);
    return 0;
}

static void ring_test(Card *cards) {
    for (int i = 0; i < 3; ++i) {
        const auto &dst = cards[(i+1)%3];
        dst.select();
        HIP(hipDeviceEnablePeerAccess(cards[i].id, 0));
        HIP(hipMemsetAsync(dst.dst, 0, bytes, dst.stream));
    }
    double us = median_us(8, [&](int n) {
        for (int i = 0; i < 3; ++i) {
            const auto &dst = cards[(i+1)%3];
            dst.select();
            for (int j = 0; j < n; ++j)
                copy_words<<<4096, 256, 0, dst.stream>>>(reinterpret_cast<uint4 *>(dst.dst),
                    reinterpret_cast<const uint4 *>(cards[i].src), bytes / sizeof(uint4));
            HIP(hipGetLastError());
        }
        for (int i = 0; i < 3; ++i) {
            cards[i].select();
            cards[i].sync();
        }
    });
    for (int i = 0; i < 3; ++i) {
        const auto &dst = cards[(i+1)%3];
        dst.select();
        HIP(hipDeviceDisablePeerAccess(cards[i].id));
        verify(dst, cards[i].id, bytes);
    }
    std::printf("{\"test\":\"peer-ring\",\"ring\":[%d,%d,%d],\"bytes\":%zu,\"us\":%.4f,\"GB_s\":%.4f}\n",
                cards[0].id, cards[1].id, cards[2].id, 3*bytes, us, 3*bytes / us / 1000);
}

static bool env_is(const char *name, const char *value) {
    auto setting = std::getenv(name);
    return setting && std::strcmp(setting, value) == 0;
}

int main(int argc, char **argv) {
    if (argc < 4 || std::strcmp(argv[1], "--run") != 0 ||
        !probe::valid(argv[2], argc-3, argv+3, std::getenv("ROCR_VISIBLE_DEVICES"))) {
        std::puts("Usage: engine-probe --run identify|alloc|smoke|peer-smoke|peer-4k|peer-latency|"
                  "peer-1m|peer-128m|peer-bandwidth|peer-ring|vram|direct|graph|h2d|d2h|peer "
                  "PCI_ADDRESS [PCI_ADDRESS ...]\n"
                  "For identify, alloc or smoke, set ROCR_VISIBLE_DEVICES to a single GPU.\n"
                  "For peer-* tests, set two GPU UUIDs and pass source then destination PCI addresses, "
                  "or three UUIDs and three addresses in cycle order for peer-ring.");
        return argc == 2 && std::strcmp(argv[1], "--help") == 0 ? 0 : 2;
    }
    if (!env_is("HSA_USE_SVM", "0") || !env_is("HSA_USERPTR_FOR_PAGED_MEM", "0") ||
        env_is("HSA_ENABLE_SDMA", "0")) {
        std::fprintf(stderr, "Set HSA_USE_SVM=0 HSA_USERPTR_FOR_PAGED_MEM=0 and keep SDMA enabled\n");
        return 2;
    }
    int count = 0;
    HIP(hipGetDeviceCount(&count));
    if (count != argc-3) {
        std::fprintf(stderr, "Restrict visibility to exactly the requested GPUs\n");
        return 2;
    }
    std::vector<Card> cards(count);
    for (int i = 0; i < count; ++i) {
        char bdf[32];
        HIP(hipDeviceGetPCIBusId(bdf, sizeof(bdf), i));
        int index = 0;
        while (index < count && strcasecmp(argv[index+3], bdf) != 0) ++index;
        if (index == count || cards[index].id != -1) {
            std::fprintf(stderr, "Unexpected visible device %s\n", bdf);
            return 2;
        }
        cards[index].id = i;
        std::printf("{\"device\":%d,\"pci\":\"%s\"}\n", i, bdf);
    }

    const std::string_view test = argv[2];
    if (probe::preflight(test)) return preflight_test(cards[0], test);
    const size_t peer_size = probe::peer_bytes(test);
    const bool peer = test == "peer" || peer_size != 0;
    const bool ring = test == "peer-ring";
    for (int i = 0; i < (ring ? 3 : peer ? 1 : 0); ++i) {
        int supported = 0;
        HIP(hipDeviceCanAccessPeer(&supported, cards[(i+1)%count].id, cards[i].id));
        if (!supported) {
            if (peer_size) {
                std::fprintf(stderr, "Peer access unsupported in requested direction\n");
                return 1;
            }
            std::printf("{\"test\":\"peer_read\",\"src\":%d,\"dst\":%d,\"skipped\":\"unsupported\"}\n",
                        cards[0].id, cards[1].id);
            return 0;
        }
    }
    if (test == "peer-smoke") return peer_smoke<4>(cards[0], cards[1]);
    if (test == "peer-4k") return peer_smoke<4096>(cards[0], cards[1]);
    const size_t size = peer_size ? peer_size : bytes;
    const bool launch = test == "direct" || test == "graph";
    for (auto &c : cards) {
        c.select();
        HIP(hipStreamCreateWithFlags(&c.stream, hipStreamNonBlocking));
        if (launch) {
            HIP(hipMalloc(&c.dst, sizeof(unsigned)));
            continue;
        }
        HIP(hipHostMalloc(&c.host, size));
        if (test == "vram" || test == "d2h" || ring || (peer && &c == &cards[0])) {
            HIP(hipMalloc(&c.src, size));
            for (size_t j = 0; j < size / sizeof(unsigned); ++j) c.host[j] = pattern(c.id, j);
            HIP(hipMemcpy(c.src, c.host, size, hipMemcpyHostToDevice));
            if (peer) HIP(hipStreamSynchronize(nullptr));
        }
        if (test == "vram" || test == "h2d" || ring || (peer && &c == &cards[1]))
            HIP(hipMalloc(&c.dst, size));
    }
    if (launch) {
        launch_test(cards[0], test == "graph");
    } else if (test == "vram") {
        copy_test(cards[0], cards[0], bytes);
    } else if (ring) {
        ring_test(cards.data());
    } else if (peer) {
        const auto &src = cards[0], &dst = cards[1];
        dst.select();
        HIP(hipDeviceEnablePeerAccess(src.id, 0));
        if (test == "peer") {
            copy_test(src, dst, 4096);
            copy_test(src, dst, bytes);
        } else {
            copy_test(src, dst, size, test);
        }
        HIP(hipDeviceDisablePeerAccess(src.id));
    } else {
        host_test(cards.data(), count, test == "h2d");
    }
    for (auto &c : cards) {
        c.select();
        HIP(hipStreamDestroy(c.stream));
        if (c.src) HIP(hipFree(c.src));
        if (c.dst) HIP(hipFree(c.dst));
        if (c.host) HIP(hipHostFree(c.host));
    }
}
