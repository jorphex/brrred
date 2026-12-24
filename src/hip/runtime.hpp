#pragma once

#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>

namespace engine::hip {

inline void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

// Never throw from a destructor, including during unwinding. The owner checks
// the first cleanup failure after releasing its last resource.
inline thread_local hipError_t cleanup_status = hipSuccess;
inline void cleanup(hipError_t status) noexcept {
    if (cleanup_status == hipSuccess) cleanup_status = status;
}

// One submission thread per device. Buffers and events must die before their stream.
class Stream {
    hipStream_t stream_{};
public:
    explicit Stream(int ordinal) {
        check(hipSetDevice(ordinal));
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop, ordinal));
        if (prop.warpSize != 32 || std::string(prop.gcnArchName).substr(0, 7) != "gfx1201")
            throw std::runtime_error("Swift replay requires gfx1201 wave32");
        check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
    }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
    ~Stream() { cleanup(hipStreamDestroy(stream_)); }
    hipStream_t get() const { return stream_; }
    void sync() const { check(hipStreamSynchronize(stream_)); }
};

class Event {
    hipEvent_t event_{};
public:
    Event() { check(hipEventCreate(&event_)); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
    ~Event() { cleanup(hipEventDestroy(event_)); }
    void record(const Stream &s) { check(hipEventRecord(event_, s.get())); }
    float since(const Event &begin) const {
        float ms;
        check(hipEventSynchronize(event_));
        check(hipEventElapsedTime(&ms, begin.event_, event_));
        return ms;
    }
};

template<class T> class Buffer {
    T *ptr_ = nullptr;
    size_t count_;
public:
    explicit Buffer(size_t count) : count_(count) {
        if (!count || count > SIZE_MAX / sizeof(T)) throw std::length_error("invalid HIP allocation");
        check(hipMalloc(reinterpret_cast<void **>(&ptr_), count * sizeof(T)));
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { cleanup(hipFree(ptr_)); }
    T *data() const { return ptr_; }
    size_t size() const { return count_; }
    void upload(const Stream &s, const T *src, size_t n) {
        if (n > count_) throw std::length_error("HIP upload");
        check(hipMemcpyAsync(ptr_, src, n * sizeof(T), hipMemcpyHostToDevice, s.get()));
    }
    void read(const Stream &s, T *dst, size_t n, size_t offset = 0) const {
        if (offset > count_ || n > count_ - offset) throw std::length_error("HIP read");
        check(hipMemcpyAsync(dst, ptr_ + offset, n * sizeof(T), hipMemcpyDeviceToHost, s.get()));
        s.sync();
    }
};
} // namespace engine::hip
