#include "hip/index.hpp"
#include <cmath>
#include <stdexcept>

using namespace engine::swift;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("Swift sparse index mismatch");
}

template<class F> void reject(F operation) {
    try { operation(); }
    catch (const std::invalid_argument &) { return; }
    check(false);
}

int main() {
    for (int width : {1,2,3,4,5,6,7,14,28}) {
        for (int start=0;start+width<=32768;++start)
            check(needs_selection(start+width)==(start+width>=2052));
    }
    IndexQuery q{};
    q[0] = 1;
    q[128] = -3;
    q[256] = 2;
    q[384] = -1;
    std::vector<IndexKey> keys(514);
    for (unsigned i = 0; i < keys.size(); ++i) keys[i][0] = _Float16((i*41)%514 + 1);
    for (int n : {1, 3, 4, 2048, 2051, 2052, 2053, 2054, 2055, 2056}) {
        auto mask = index_mask(q, keys, n, 2304);
        check(mask.size() == 2304);
        for (int p = 0; p < 2304; ++p) {
            bool keep = p < n && (p/4 == n/4 || n/4 <= 512 || float(keys[p/4][0]) > n/4 - 512);
            check(float(mask[p]) == (keep ? 0.f : -INFINITY));
        }
    }
    std::vector<IndexKey> large(8192);
    for (int i=0;i<8192;++i) large[i][0]=_Float16(std::ldexp(1.f+(i%1024)/1024.f,i/1024));
    for (int n : {4095,4096,4097,4098,4099,4100,8184,8191,8192,8193,8196,12288,16376,16383,16384,16385,16388,20472,24568,28664,32760,32767,32768}) {
        const int capacity=n>16384?32768:n>8192?16384:8192;
        auto mask=index_mask(q,large,n,capacity);
        for (int p=0;p<capacity;++p) {
            const bool keep=p>=n/4*4-2048 && p<n;
            check(float(mask[p])==(keep?0.f:-INFINITY));
        }
    }
    reject([&] { index_mask(q, keys, 2052, 2048); });
    reject([&] { index_mask(q, keys, 2060, 2304); });
    reject([&] { index_mask(q, keys, -1, 256); });
    keys[0][0] = INFINITY;
    reject([&] { index_mask(q, keys, 2052, 2304); });
    keys[0][0] = 2;
    reject([&] { index_mask(q, keys, 2052, 2304); });
}
