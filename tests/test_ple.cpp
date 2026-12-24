#include "hip/ple.hpp"

#include <cstdio>
#include <memory>

using namespace engine::swift;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("Swift PLE mismatch");
}

int main() {
    std::array<uint64_t,16> offsets{}, sizes{};
    std::unique_ptr<FILE, int(*)(FILE*)> tmp(std::tmpfile(), std::fclose);
    check(tmp && std::fwrite("header", 1, 6, tmp.get()) == 6);
    const int file = fileno(tmp.get());
    for (int h = 0; h < 16; ++h) {
        offsets[h] = h*5;
        sizes[h] = 5;
        for (int k = 0; k < 5; ++k) {
            for (int b = 0; b < 4; ++b) {
                Weight block{};
                block.d = _Float16(5*h+k+1);
                for (int i = 0; i < 32; ++i) block.qs[i] = b*32+i-64;
                check(std::fwrite(&block, sizeof(block), 1, tmp.get()) == 1);
            }
        }
    }
    check(std::fflush(tmp.get()) == 0);
    PleTable table(file, 6, 80, 9, {3,5,7}, offsets, sizes);
    auto one = table.lookup(9, 2, 3);
    for (int h = 0; h < 16; ++h) {
        int row = (27 ^ 10 ^ (h<8 ? 0 : 21))%5;
        for (int i = 0; i < 128; ++i) check(one[h*128+i] == (5*h+row+1)*(i-64));
    }
    check(table.lookup(1,9,3) == table.lookup(1));
    check(table.lookup(1,2) == table.lookup(1,2,9));
    check(table.lookup(1,2) != table.lookup(1,2,3));
    auto invalid = [&](auto op) {
        try { op(); } catch (const std::invalid_argument &) { return; }
        check(false);
    };
    invalid([&] { table.lookup(vocab); });
    invalid([&] { table.lookup(1,-2); });
    invalid([&] { PleTable small(file,6,79,9,{3,5,7},offsets,sizes); });
    PleTable padded(file,6,85,9,{3,5,7},offsets,sizes);
    check(padded.lookup(9,2,3) == one);
    sizes[1] = 0;
    invalid([&] { PleTable bad(file,6,80,9,{3,5,7},offsets,sizes); });
    check(lseek(file, 0, SEEK_CUR) == 6 + 80*4*sizeof(Weight));
    check(ftruncate(file, 6 + 2*4*sizeof(Weight) + 1) == 0);
    try { table.lookup(9,2,3); } catch (const std::runtime_error &) { return 0; }
    return 1;
}
