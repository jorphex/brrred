#pragma once
#include "q4.hpp"
#include <cstring>

namespace engine::glimmer {
// One 16-byte vector per accumulator, with the two nibbles of each GGUF byte intact.
struct alignas(16) Quad { uint32_t word[4]; };
struct alignas(16) Weight {
    Quad header;
    Quad lane[8];
};
struct alignas(16) Activation {
    Quad lane[8][2];
    uint32_t lo[2],hi[2];
    float d;
};
static_assert(sizeof(Weight)==sizeof(Q4) && sizeof(Activation)==288);

inline Weight transpose(const Q4 &x) {
    Weight dst;
    std::memcpy(&dst.header,&x,16);
    for (int i=0;i<8;++i)
        for (int p=0;p<4;++p) {
            uint32_t word=0;
            for(int j=0;j<4;++j) word|=uint32_t(x.qs[p*32+j*8+i])<<(8*j);
            dst.lane[i].word[p]=word;
        }
    return dst;
}
inline Activation transpose(const Q8 &x) {
    Activation y{};
    y.d=x.d;
    for(int g=0;g<8;++g) {
        int sum=x.sums[2*g]+x.sums[2*g+1];
        y.lo[g/4]|=uint32_t(uint8_t(sum))<<(8*(g%4));
        y.hi[g/4]|=uint32_t(uint8_t((sum-int(uint8_t(sum)))/256))<<(8*(g%4));
        for(int i=0;i<8;++i)
            for(int j=0;j<4;++j)
                y.lane[i][g/4].word[g%4]|=uint32_t(uint8_t(x.qs[32*g+8*j+i]))<<(8*j);
    }
    return y;
}
}
