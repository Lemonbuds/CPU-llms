// same.h against the C library of this machine. With glibc nothing may differ. Other libraries may: then this says how often, and the engine uses same.h.
//   g++ -O2 -std=c++17 -march=native -Isrc bench/test_same.cpp -o test_same && ./test_same
#include "same.h"
#include <cstdio>

static bool differ(float a, float b) { return memcmp(&a, &b, 4) && !(std::isnan(a) && std::isnan(b)); }

int main() {
    long wrong[6] = {}, of[6] = {};
    const auto look = [&](int what, float ours, float theirs) { of[what]++, wrong[what] += differ(ours, theirs); };
    float frequency[64];
    for (int i = 0; i < 64; i++) frequency[i] = same::frequency(i, 64), look(0, frequency[i], 1.f / powf(500000.f, i / 64.f));
    for (int p = -20000; p < 140000; p++) for (int i = 0; i < 64; i++) {          // every angle of a context of 140,000 tokens, and of texts that move back
        const float x = p * frequency[i];
        float c, s;
        same::turn(x, c, s), look(1, c, cosf(x)), look(2, s, sinf(x));
    }
    for (int i = -7000000; i <= 7000000; i++) { const float x = i * 0x1.0624dep-16f; look(3, same::exp2(x), exp2f(x)); }          // -106 to 106
    for (uint32_t bits = 0; bits < 0x7f800000; bits += 211) { float x; memcpy(&x, &bits, 4); look(4, same::log(x), logf(x)), look(5, same::log2(x), log2f(x)); }
    const char *names[6] = {"frequencies", "cosines", "sines", "powers of two", "natural logarithms", "logarithms to base 2"};
    long all = 0;
    for (int i = 0; i < 6; i++) printf("%s: %ld of %ld differ from the C library\n", names[i], wrong[i], of[i]), all += wrong[i];
    return all != 0;
}
