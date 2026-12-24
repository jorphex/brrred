#pragma once
#include <stdint.h>
struct Pick { uint32_t bits; int id; unsigned flags; };
static_assert(sizeof(Pick)==12);
#ifdef __HIPCC__
#define SELECT_FN __host__ __device__ __forceinline__
#else
#define SELECT_FN inline
#endif
SELECT_FN unsigned order_key(uint32_t bits) {
    if(!(bits&0x7fffffffu)) bits=0;
    return (bits>>31)?~bits:(bits^0x80000000u);
}
SELECT_FN Pick score(uint32_t bits,int id) {
    return {bits,id,(bits&0x7fffffffu)>=0x7f800000u?2u:0u};
}
SELECT_FN Pick merge_pick(Pick a, Pick b) {
    const unsigned x=order_key(a.bits), y=order_key(b.bits);
    Pick result=(x>y || (x==y && a.id<b.id))?a:b;
    result.flags|=((a.flags|b.flags)&2u) | unsigned(x==y && a.id!=b.id);
    return result;
}
#undef SELECT_FN
