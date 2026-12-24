// Five weights of three values in a byte, and the way back in few instructions.
//
// 3^5 = 243 states fit in a byte. The usual code, a number in base 3, needs two table look-ups for every weight. Here the lower seven bits say everything
// about the first two weights and nearly everything about the other three; the eighth bit only decides, in most codes, whether one of those three is 0 or 1.
// So two look-ups in tables of 128 bytes serve all five weights, and one instruction of GFNI cuts each of them out: 9 instructions for 320 weights.
//
// A weight is stored as 0, 1 or 2 for -1, 0 or 1. A line is 64 bytes: five lanes of 64 weights, the i-th byte holds the i-th weight of every lane.
#pragma once
#include <immintrin.h>
#include <stdint.h>
#define TRITS_AI static inline __attribute__((always_inline))

namespace trits {
// The three weights c, d, e share 14 codes of 7 bits: r = 0..8 is (r % 3, r / 3, bit 7), 9..11 is (r - 9, bit 7, 2), 12 is (bit 7, 2, 2), 13 is (2, 2, 2).
static inline void parts(int code, int w[5]) {
    const int low = code & 127, high = code >> 7, r = low % 14, ab = low / 14; w[0] = ab % 3, w[1] = ab / 3;
    if (r < 9) w[2] = r % 3, w[3] = r / 3, w[4] = high; else if (r < 12) w[2] = r - 9, w[3] = high, w[4] = 2; else if (r == 12) w[2] = high, w[3] = w[4] = 2; else w[2] = w[3] = w[4] = 2;
}
struct Tables {
    alignas(64) uint8_t a[128], b[128]; uint8_t code[243];
    // a: the first weight in bits 1 and 2, the second in 4 and 5; bits 0, 3 and 6 say whether bit 7 of the code is the third, fourth or fifth weight.
    // b: the third in bits 0 and 1, the fourth in 3 and 4, the fifth in 6 and 7.
    Tables() {
        for (int c = 0; c < 128; c++) {
            a[c] = b[c] = 0; if (c / 14 > 8) continue;
            int w[5]; parts(c, w); const int r = c % 14, mark = r < 9 ? 64 : r < 12 ? 8 : r == 12 ? 1 : 0;
            a[c] = w[0] << 1 | w[1] << 4 | mark, b[c] = w[2] | w[3] << 3 | w[4] << 6;
        }
        for (int c = 255; c >= 0; c--) { if ((c & 127) / 14 > 8) continue; int w[5]; parts(c, w); code[w[0] + 3 * w[1] + 9 * w[2] + 27 * w[3] + 81 * w[4]] = c; }
    }
};
static const Tables TABLES;

struct Decoder {
    __m512i a0, a1, b0, b1, high, cut[5];
    static __m512i matrix(int p) { return _mm512_set1_epi64((long long)((1ull << p) << 56 | (2ull << p) << 48)); }       // two neighbouring bits, p and p + 1, to the bottom
    Decoder() {
        a0 = _mm512_load_si512(TABLES.a), a1 = _mm512_load_si512(TABLES.a + 64), b0 = _mm512_load_si512(TABLES.b), b1 = _mm512_load_si512(TABLES.b + 64);
        high = _mm512_set1_epi64(0x80ull << 56 | 0x80ull << 32 | 0x80ull << 8);                                              // bit 7 to bits 0, 3 and 6
        cut[0] = matrix(1), cut[1] = matrix(4), cut[2] = matrix(0), cut[3] = matrix(3), cut[4] = matrix(6);
    }
    TRITS_AI void inner(const Decoder &d, __m512i z, __m512i w[5]) {
        const __m512i a = _mm512_permutex2var_epi8(d.a0, z, d.a1), b = _mm512_ternarylogic_epi64(_mm512_permutex2var_epi8(d.b0, z, d.b1), a, _mm512_gf2p8affine_epi64_epi8(z, d.high, 0), 0xF8);
        w[0] = _mm512_gf2p8affine_epi64_epi8(a, d.cut[0], 0), w[1] = _mm512_gf2p8affine_epi64_epi8(a, d.cut[1], 0);
        w[2] = _mm512_gf2p8affine_epi64_epi8(b, d.cut[2], 0), w[3] = _mm512_gf2p8affine_epi64_epi8(b, d.cut[3], 0), w[4] = _mm512_gf2p8affine_epi64_epi8(b, d.cut[4], 0);
    }
    inline __attribute__((always_inline)) void operator()(__m512i z, __m512i w[5]) const { inner(*this, z, w); }
};
}
