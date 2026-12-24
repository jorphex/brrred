#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace engine::glimmer {
struct Q4 {
    _Float16 d, minimum;
    uint8_t scales[12], qs[128];
};
struct Q8 {
    float d;
    int8_t qs[256];
    int16_t sums[16];
};
static_assert(sizeof(Q4)==144 && sizeof(Q8)==292);

#ifdef __HIPCC__
#define GLIMMER_INLINE __host__ __device__ inline
#else
#define GLIMMER_INLINE inline
#endif
GLIMMER_INLINE int scale(const Q4 &x,int g) {
    return g<4 ? x.scales[g]&63 : (x.scales[g+4]&15) | ((x.scales[g-4]>>6)<<4);
}
GLIMMER_INLINE int minimum(const Q4 &x,int g) {
    return g<4 ? x.scales[g+4]&63 : (x.scales[g+4]>>4) | ((x.scales[g]>>6)<<4);
}
GLIMMER_INLINE int code(const Q4 &x,int g,int j) {
    return (x.qs[32*(g/2)+j]>>(4*(g%2)))&15;
}
#undef GLIMMER_INLINE

inline void unpack(const Q4 &x,float *out) {
    for (int g=0;g<8;++g)
        for (int j=0;j<32;++j)
            *out++=float(x.d)*scale(x,g)*code(x,g,j)-float(x.minimum)*minimum(x,g);
}
inline Q8 pack(const float *x) {
    float peak=0;
    for(int i=0;i<256;++i) {
        if (!std::isfinite(x[i])) throw std::domain_error("nonfinite activation");
        if (std::abs(x[i])>std::abs(peak)) peak=x[i];
    }
    Q8 y{};
    if (!peak) return y;
    float factor=-127.f/peak;
    if (!std::isfinite(factor)) throw std::domain_error("Q8_K scale");
    y.d=1.f/factor;
    for(int i=0;i<256;++i) {
        y.qs[i]=static_cast<int8_t>(std::nearbyint(factor*x[i]));
        y.sums[i/16]+=y.qs[i];
    }
    return y;
}

// Preserve the eight independent accumulators and separate correction in GGML's generic dot.
inline float dot(const Q4 *x,const Q8 *y,int blocks) {
    float sums[8]{},result=0;
    for(int b=0;b<blocks;++b) {
        int values[8]{},correction=0;
        for(int g=0;g<8;++g) {
            correction+=minimum(x[b],g)*(y[b].sums[2*g]+y[b].sums[2*g+1]);
            for(int j=0;j<32;++j)
                values[j%8]+=scale(x[b],g)*code(x[b],g,j)*y[b].qs[32*g+j];
        }
        for(int i=0;i<8;++i) sums[i]+=float(x[b].d)*y[b].d*values[i];
        result-=float(x[b].minimum)*y[b].d*correction;
    }
    for(float sum:sums) result+=sum;
    return result;
}
}
