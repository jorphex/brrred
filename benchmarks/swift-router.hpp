#pragma once

// Include once in the private diagnostic executable. The solution index is local
// to the recorded ROCm library and gfx1201. Re-trace stock after any upgrade.
#include <dlfcn.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <vector>

namespace swift_router {
static decltype(&hipblasSgemm) sgemm;
static decltype(&hipblasLtMatmul) matmul;
static thread_local int active, routes, matched, changed;
static thread_local bool router, failed;

inline bool bind() {
    sgemm = reinterpret_cast<decltype(sgemm)>(dlsym(RTLD_NEXT, "hipblasSgemm"));
    matmul = reinterpret_cast<decltype(matmul)>(dlsym(RTLD_NEXT, "hipblasLtMatmul"));
    return sgemm && sgemm != &hipblasSgemm && matmul && matmul != &hipblasLtMatmul;
}

inline void begin(int width) {
    switch (width) {
        case 4: case 44: case 59: case 63: case 64: case 65: case 127: case 128: case 129:
        case 251: case 252: case 253: case 368: case 608: case 848: case 1024: break;
        default: failed = true; return;
    }
    active = width;
    routes = matched = changed = 0;
}

inline bool end() {
    const int expected = active == 4 ? 0 : 39;
    active = 0;
    return !failed && routes == expected && matched + changed == routes;
}
} // namespace swift_router

extern "C" hipblasStatus_t hipblasSgemm(
        hipblasHandle_t handle, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k,
        const float *alpha, const float *a, int la, const float *b, int lb, const float *beta, float *c, int lc) {
    using namespace swift_router;
    router = active > 0 && m == 256 && n == active && k == 2048 && ta == HIPBLAS_OP_T && tb == HIPBLAS_OP_N &&
             la == 2048 && lb == 2048 && lc == 256;
    if (router) {
        ++routes;
        if (active == 4) router = false;
    }
    const auto status = sgemm(handle, ta, tb, m, n, k, alpha, a, la, b, lb, beta, c, lc);
    router = false;
    return status;
}

extern "C" hipblasStatus_t hipblasLtMatmul(
        hipblasLtHandle_t h, hipblasLtMatmulDesc_t desc, const void *alpha,
        const void *a, hipblasLtMatrixLayout_t la, const void *b, hipblasLtMatrixLayout_t lb, const void *beta,
        const void *c, hipblasLtMatrixLayout_t lc, void *dst, hipblasLtMatrixLayout_t ld,
        const hipblasLtMatmulAlgo_t *algo, void *work, size_t bytes, hipStream_t stream) {
    using namespace swift_router;
    auto submit = [&](const hipblasLtMatmulAlgo_t *choice) {
        return matmul(h, desc, alpha, a, la, b, lb, beta, c, lc, dst, ld, choice, work, bytes, stream);
    };
    if (!router) return submit(algo);

    // Keep the original call on a failed lookup, but invalidate the trial even
    // if rocBLAS recovers internally. Never launch an unchecked replacement.
    if (!algo || failed) {
        failed = true;
        return submit(algo);
    }
    constexpr int stock = 140217;
    auto choice = *algo;
    const bool replace = hipblaslt_ext::getIndexFromAlgo(choice) != stock;
    if (replace) {
        std::vector<int> ids{stock};
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        if (hipblaslt_ext::getAlgosFromIndex(h, ids, results) != HIPBLAS_STATUS_SUCCESS ||
            results.size() != 1 || results[0].state != HIPBLAS_STATUS_SUCCESS) {
            failed = true;
            return submit(algo);
        }
        choice = results[0].algo;
    }
    size_t required = 0;
    if (hipblaslt_ext::matmulIsAlgoSupported(h, desc, alpha, la, lb, beta, lc, ld, choice, required) != HIPBLAS_STATUS_SUCCESS ||
        required != 0 || hipblaslt_ext::getIndexFromAlgo(choice) != stock) {
        failed = true;
        return submit(algo);
    }
    const auto status = submit(replace ? &choice : algo);
    if (status != HIPBLAS_STATUS_SUCCESS) failed = true;
    else if (replace) ++changed;
    else ++matched;
    return status;
}
