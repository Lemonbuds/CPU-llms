// Elementary functions with the same bits on every machine: the C libraries of Linux and macOS round some values differently, and one other cosine changes
// all that follows. These use only operations that IEEE 754 defines to the last bit. Methods and constants are those of ARM's optimized routines (MIT
// license), which glibc has as well, so on Linux the results are what sinf, cosf, exp2f, logf, log2f and powf gave before: bench/test_same.cpp.
// From the engine for Glimmer (../../glimmer/src/same.h, where its test is).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace same {
// x >= 0 less a whole number of quarter turns, between -pi/4 and pi/4. quarters: that number, modulo 4.
inline double reduce(float x, int &quarters) {
    if (x < 120) {
        quarters = ((int32_t)((double)x * 0x1.45F306DC9C883p+23) + 0x800000) >> 24;
        return std::fma(-(double)quarters, 0x1.921FB54442D18p0, (double)x);
    }
    static const uint32_t FOUR_BY_PI[] = {0xa2, 0xa2f9, 0xa2f983, 0xa2f9836e, 0xf9836e4e, 0x836e4e44, 0x6e4e4415, 0x4e441529, 0x441529fc, 0x1529fc27, 0x29fc2757, 0xfc2757d1,
                                          0x2757d1f5, 0x57d1f534, 0xd1f534dd, 0xf534ddc0, 0x34ddc0db, 0xddc0db62, 0xc0db6295, 0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041};
    uint32_t bits;
    memcpy(&bits, &x, 4);
    const uint32_t *const part = FOUR_BY_PI + (bits >> 26 & 15), whole = ((bits & 0xffffff) | 0x800000) << (bits >> 23 & 7);
    uint64_t r = ((uint64_t)whole * part[8] >> 32 | (uint64_t)(whole * part[0]) << 32) + (uint64_t)whole * part[4];
    const uint64_t n = (r + (1ull << 61)) >> 62;
    r -= n << 62, quarters = (int)n;
    return (double)(int64_t)r * 0x1.921FB54442D18p-62;
}
inline void turn(float x, float &cosine, float &sine) {
    int n;
    const double r = reduce(x, n), r2 = r * r, r3 = r * r2, r4 = r2 * r2;
    const float s = (float)std::fma(r3 * r2, std::fma(r2, -0x1.994eb3774cf24p-13, 0x1.1107605230bc4p-7), std::fma(r3, -0x1.555545995a603p-3, r));
    const float c = (float)std::fma(r4 * r2, std::fma(r2, 0x1.99343027bf8c3p-16, -0x1.6c087e89a359dp-10), std::fma(r4, 0x1.55553e1068f19p-5, std::fma(r2, -0x1.ffffffd0c621cp-2, 1.)));
    switch (n & 3) {
        case 0: cosine = c, sine = s; break;
        case 1: cosine = -s, sine = c; break;
        case 2: cosine = -c, sine = -s; break;
        case 3: cosine = s, sine = -c;
    }
}
inline float exp2(float x) {                                                       // for |x| < 120
    struct Roots {                                                                // 2^(i / 32)
        double of[32] = {1};
        Roots() { double root = 2; for (int i = 0; i < 5; i++) root = std::sqrt(root); for (int i = 1; i < 32; i++) of[i] = of[i - 1] * root; }
    };
    static const Roots roots;
    const double k = std::floor((double)x * 32 + .5), r = x - k / 32;
    const int i = (int)k;
    const double y = std::fma(std::fma(0x1.c6af84b912394p-5, r, 0x1.ebfce50fac4f3p-3), r * r, std::fma(0x1.62e42ff0c52d6p-1, r, 1.));
    return (float)(y * std::ldexp(roots.of[i & 31], i >> 5));
}
// Both logarithms: x = 2^k z, with z near 1 / inverse of one of 16 parts of an octave.
struct Parts { double inverse, k, r; int i; };
inline Parts parts(float x) {
    static const double INVERSE[16] = {0x1.661ec79f8f3bep+0, 0x1.571ed4aaf883dp+0, 0x1.49539f0f010bp+0, 0x1.3c995b0b80385p+0, 0x1.30d190c8864a5p+0, 0x1.25e227b0b8eap+0, 0x1.1bb4a4a1a343fp+0, 0x1.12358f08ae5bap+0,
                                       0x1.0953f419900a7p+0, 0x1p+0, 0x1.e608cfd9a47acp-1, 0x1.ca4b31f026aap-1, 0x1.b2036576afce6p-1, 0x1.9c2d163a1aa2dp-1, 0x1.886e6037841edp-1, 0x1.767dcf5534862p-1};
    uint32_t bits;
    memcpy(&bits, &x, 4);
    const uint32_t past = bits - 0x3f330000, rest = bits - (past & 0xff800000);
    const int i = past >> 19 & 15;
    float z;
    memcpy(&z, &rest, 4);
    return {INVERSE[i], (double)((int32_t)past >> 23), std::fma((double)z, INVERSE[i], -1.), i};
}
inline bool normal(float x) { return x >= 0x1p-126f && x <= 0x1.fffffep127f; }
inline float log(float x) {
    static const double LOG[16] = {-0x1.57bf7808caadep-2, -0x1.2bef0a7c06ddbp-2, -0x1.01eae7f513a67p-2, -0x1.b31d8a68224e9p-3, -0x1.6574f0ac07758p-3, -0x1.1aa2bc79c81p-3, -0x1.a4e76ce8c0e5ep-4, -0x1.1973c5a611cccp-4,
                                   -0x1.252f438e10c1ep-5, 0, 0x1.aa5aa5df25984p-5, 0x1.c5e53aa362eb4p-4, 0x1.526e57720db08p-3, 0x1.bc2860d22477p-3, 0x1.1058bc8a07ee1p-2, 0x1.4043057b6ee09p-2};
    if (!normal(x)) return std::log(x);
    const Parts p = parts(x);
    const double r = p.r, r2 = r * r;
    return (float)std::fma(std::fma(-0x1.00ea348b88334p-2, r2, std::fma(0x1.5575b0be00b6ap-2, r, -0x1.ffffef20a4123p-2)), r2, std::fma(p.k, 0x1.62e42fefa39efp-1, LOG[p.i]) + r);
}
inline float log2(float x) {
    static const double LOG2[16] = {-0x1.efec65b963019p-2, -0x1.b0b6832d4fca4p-2, -0x1.7418b0a1fb77bp-2, -0x1.39de91a6dcf7bp-2, -0x1.01d9bf3f2b631p-2, -0x1.97c1d1b3b7afp-3, -0x1.2f9e393af3c9fp-3, -0x1.960cbbf788d5cp-4,
                                    -0x1.a6f9db6475fcep-5, 0, 0x1.338ca9f24f53dp-4, 0x1.476a9543891bap-3, 0x1.e840b4ac4e4d2p-3, 0x1.40645f0c6651cp-2, 0x1.88e9c2c1b9ff8p-2, 0x1.ce0a44eb17bccp-2};
    if (!normal(x)) return std::log2(x);
    const Parts p = parts(x);
    const double r = p.r, r2 = r * r;
    return (float)std::fma(std::fma(-0x1.712b6f70a7e4dp-2, r2, std::fma(0x1.ecabf496832ep-2, r, -0x1.715479ffae3dep-1)), r2, std::fma(0x1.715475f35c8b8p0, r, LOG2[p.i] + p.k));
}
// 500000^(-i / half), the frequencies of the rotary positions; half is a power of two.
inline float frequency(int i, int half) {
    double root = 500000, power = 1;
    for (; half > 1; half /= 2) root = std::sqrt(root);
    for (; i > 0; i--) power *= root;
    return 1.f / (float)power;
}
}
