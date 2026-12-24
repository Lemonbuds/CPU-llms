// The products of triple.h for long passes on the matrix unit that Apple's processors from the M1 on have beside their cores, one for each group of fast
// cores. (It is called AMX as well, but has nothing in common with Intel's.) Apple does not document its instructions, others have worked them out:
// https://github.com/corsix/amx. One of them multiplies the weights of 32 outputs for an input by that input at 32 positions and adds the 1,024 products to
// whole numbers of 16 bits; the vector units of a core do 64 products in a cycle. The results are those of narrow.h to the last bit: the same whole numbers and
// the same scales, added up in the same order.
#pragma once
#include "narrow.h"
#ifndef APPLE_IN_SOFTWARE
#include <csetjmp>
#include <csignal>
#endif

namespace apple {
#ifndef APPLE_IN_SOFTWARE
#define APPLE_OP(op, x) __asm__ volatile(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))" : : "i"(op), "r"((uint64_t)(x)) : "memory")      // the number of the register that holds the operand is a part of the instruction
AI void ldx(uint64_t x) { APPLE_OP(0, x); }
AI void ldy(uint64_t x) { APPLE_OP(1, x); }
AI void ldz(uint64_t x) { APPLE_OP(4, x); }
AI void stz(uint64_t x) { APPLE_OP(5, x); }
AI void mac16(uint64_t x) { APPLE_OP(14, x); }
AI void matint(uint64_t x) { APPLE_OP(20, x); }
AI void begin() { __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + 0)" ::: "memory"); }
AI void end() { __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + 1)" ::: "memory"); }
// Is it there? macOS has no name for it that could be asked for (hw.optional.amx_version is unknown on an M1 Max with macOS 27), so one of its instructions is tried.
static bool there() {
    static const bool yes = [] {
        static sigjmp_buf back; struct sigaction mine = {}, before; mine.sa_handler = [](int) { siglongjmp(back, 1); }; sigemptyset(&mine.sa_mask); sigaction(SIGILL, &mine, &before);
        bool works = false; if (!sigsetjmp(back, 1)) begin(), end(), works = true; sigaction(SIGILL, &before, 0); return works;
    }(); return yes;
}
#else
// The same instructions in software, to try the code on any other ARM processor or in an emulator.
static bool there() { return true; }
struct Unit { alignas(128) uint8_t x[8 * 64 + 64], y[8 * 64 + 64]; int16_t z[64][32]; }; static thread_local Unit U;
inline void load(uint8_t *r, uint64_t x) { r += (x >> 56 & 7) * 64; memcpy(r, (const void *)(x << 8 >> 8), x >> 62 & 1 ? 128 : 64); }
inline void ldx(uint64_t x) { load(U.x, x); }
inline void ldy(uint64_t x) { load(U.y, x); }
inline void ldz(uint64_t x) { memcpy(U.z[x >> 56 & 63], (const void *)(x << 8 >> 8), x >> 62 & 1 ? 128 : 64); }
inline void stz(uint64_t x) { memcpy((void *)(x << 8 >> 8), U.z[x >> 56 & 63], x >> 62 & 1 ? 128 : 64); }
inline void mac16(uint64_t o) {                                                   // bytes times bytes to 16 bits, all lanes
    const uint8_t *const x = U.x + (o >> 10 & 511), *const y = U.y + (o & 511); const bool fresh = o >> 27 & 1; const int half = o >> 20 & 1;
    for (int j = 0; j < 32; j++) for (int i = 0; i < 32; i++) { int16_t &z = U.z[2 * j + half][i]; z = (int16_t)((fresh ? 0 : z) + (int8_t)x[2 * i] * (int8_t)y[2 * j]); }
}
inline void matint(uint64_t o) {                                                  // only what COUNT below asks for
    uint16_t x[32], y[32]; memcpy(x, U.x + (o >> 10 & 511), 64), memcpy(y, U.y + (o & 511), 64);
    for (int j = 0; j < 32; j++) for (int i = 0; i < 32; i++) U.z[2 * j + (o >> 20 & 1)][i] += __builtin_popcount((uint16_t)~(x[i] ^ y[j]));
}
inline void begin() {}
inline void end() {}
#endif
// ---- passes of a few positions
//
// A weight of -1, 0 or 1 is half the sum of two signs, and an input of 8 bits is a sum of eight signs times 1/2, 1, 2 ... 32 and -64, less a half. So a product with
// such weights consists of products of signs, and for those it is enough to count how many are equal. One instruction (matint) compares 16 bits of 32 outputs
// with 16 bits of 32 rows and adds the 1,024 counts to whole numbers of 16 bits. The rows are the eight bits of an input at four positions, which is why four
// positions take the unit no longer than one. The vector units of the cores only put the eight counts together.
//
// The half: the first signs meet the input itself, the second ones the input less 1, which makes them a half too large and a half too small. For a weight that is
// not zero this cancels, and for the zeros it does as well, if as many have a plus first as have a minus first. With an odd number of zeros one is left, and twice the
// sum is larger by 1 than it should be: the shift that halves it drops that. So the whole numbers are those of narrow.h, and so are the results to the last bit.
//
// The engine does not use this: on an M1 Max it is no faster than the vector units (107 ms for all weights of Qwen 3.8 27B and four positions, they take 101), because
// the unit needs longer to store its counts than to make them. checks/apple.cpp compares both.
//
// The weights lie in memory as these signs, 68 lines for 128 outputs and 128 inputs instead of 59: the scales as before, then
// [2 x 64 outputs][8 x 16 inputs][2 x 32 outputs][first and second signs][32 outputs] 16 bits, a 1 for a plus.
enum { COUNT_LINES = 68 };
static void keep(const uint8_t *p, uint8_t *to) {                                  // from the 59 lines of the file
    typedef unsigned __int128 Bits128; memcpy(to, p, 256);
    for (int r = 0; r < 128; r++) {
        const int b = r / 16, up = b % 2 * 4; Bits128 sign[2] = {};                 // the weights that are 1, those that are -1
        for (int i = 0; i < 43; i++) {
            const uint8_t *const s = p + 256 + i / 4 * 320 + r % 16 * 4 + i % 4; const signed char *const w = TRIPLES[s[64 + b / 2 * 64] >> up & 15]; const int turned = *s >> b & 1;
            for (int d = 0; d < 3 && 3 * i + d < 128; d++) if (w[d]) sign[(w[d] < 0) ^ turned] |= (Bits128)1 << (3 * i + d);
        }
        const Bits128 zero = ~(sign[0] | sign[1]); Bits128 odd = zero; for (int k = 1; k < 128; k *= 2) odd ^= odd << k;      // odd: up to here, this place included, the number of zeros is odd
        const Bits128 plus[2] = {sign[0] | (zero & odd), sign[0] | (zero & ~odd)};
        for (int h = 0; h < 8; h++) for (int k = 0; k < 2; k++) { const uint16_t v = (uint16_t)(plus[k] >> 16 * h); memcpy(to + 256 + r / 64 * 2048 + h * 256 + r / 32 % 2 * 128 + k * 64 + r % 32 * 2, &v, 2); }
    }
}
// The inputs of such a pass: q [rows / 4][in / 16][the input, the input less 1][32], number 8 i + b: bit b of 16 inputs at position i of the four. s: as in Sums.
struct Signs {
    uint8_t *q; float *s; int in;
    void make(Arena &a, int in_, int rows) { in = in_; q = (uint8_t *)big((size_t)(rows + 3) / 4 * (in / 16) * 128); s = a.take<float>((size_t)rows * in / 128); }
    void put(int row, int from, const float *x, int count) {                      // inputs [from, from + count) of a row, both multiples of 128
        uint8_t *to = q + ((size_t)(row / 4) * in + from) / 16 * 128 + row % 4 * 16; float *k = s + ((size_t)row * in + from) / 128;
        for (int g = 0; g < count; g += 128, x += 128) {
            alignas(64) int8_t y[160]; *k++ = small(x, y);
            for (int h = 0; h < 8; h++, to += 128) for (int less = 0; less < 2; less++) {
                uint64x2_t v = vreinterpretq_u64_s8(vsubq_s8(vld1q_s8(y + 16 * h), vdupq_n_s8((int8_t)less)));      // two squares of 8 x 8 bits change rows and columns
#define TURN_BITS(by, mask) { const uint64x2_t t = vandq_u64(veorq_u64(v, vshrq_n_u64(v, by)), vdupq_n_u64(mask)); v = veorq_u64(v, veorq_u64(t, vshlq_n_u64(t, by))); }
                TURN_BITS(7, 0x00AA00AA00AA00AAull) TURN_BITS(14, 0x0000CCCC0000CCCCull) TURN_BITS(28, 0x00000000F0F0F0F0ull)
#undef TURN_BITS
                const uint8x16_t z = vreinterpretq_u8_u64(v); vst1q_u8(to + 64 * less, vzip1q_u8(z, vextq_u8(z, z, 8)));
            }
        }
    }
};
// One panel, C positions from the first of a group of four on: adds to y [i][128]. The unit gets the work for 64 outputs and 128 inputs in one go and the core
// takes up what the unit stored two such portions before, so neither waits for the other. The sums of the unit are never set back, the core subtracts what
// there was before: they may run over, because the difference has room in 16 bits.
template <int C> static __attribute__((noinline)) void counted(const uint8_t *p, int groups, const uint8_t *x, const float *const *s, float *y, size_t ys) {
    enum : uint64_t { PAIR = 1ull << 62, COUNT = 9ull << 47, HALF = 1ull << 20, X = 64ull << 10, REG = 1ull << 56 }; enum { BEHIND = 2, RING = 4 };
    struct Room { alignas(128) int16_t z[RING][64][32], before[4][64], zero[64][32]; }; static thread_local Room *room = (Room *)big(sizeof(Room)); Room *const R = room;
    for (uint64_t i = 0; i < 64; i += 2) ldz(PAIR | i * REG | (uint64_t)R->zero[i]); memset(R->before, 0, sizeof R->before); const int16_t factors[8] = {1, 2, 4, 8, 16, 32, 64, -128}; const int16x8_t factor = vld1q_s16(factors);
    for (int t = 0; t < 2 * groups + BEHIND; t++) {
        if (t < 2 * groups) {
            const uint8_t *const w = p + (size_t)(t / 2) * COUNT_LINES * 64 + 256 + t % 2 * 2048, *const q = x + (size_t)(t / 2) * 1024;
#pragma GCC unroll 8
            for (uint64_t h = 0; h < 8; h++) {
                const uint64_t a = h % 2 * 4, b = h % 4 * 2; ldx(PAIR | a * REG | (uint64_t)(w + 256 * h)), ldx(PAIR | (a + 2) * REG | (uint64_t)(w + 256 * h + 128)), ldy(PAIR | b * REG | (uint64_t)(q + 128 * h));
                matint(COUNT | a * X | b * 64), matint(COUNT | HALF | (a + 2) * X | b * 64), matint(COUNT | (a + 1) * X | (b + 1) * 64), matint(COUNT | HALF | (a + 3) * X | (b + 1) * 64);
            }
            for (uint64_t i = 0; i < 16 * C; i += 2) stz(PAIR | i * REG | (uint64_t)R->z[t % RING][i]);
        }
        if (const int u = t - BEHIND; u >= 0) {
            const int16_t *const z = R->z[u % RING][0]; const float16_t *const k = (const float16_t *)(p + (size_t)(u / 2) * COUNT_LINES * 64) + u % 2 * 64; const int16x8_t grown = vdupq_n_s16((int16_t)(128 * (u + 1)));      // the 128 inputs belong to every difference
#pragma GCC unroll 8
            for (int j = 0; j < 64; j += 8) {
                const float16x8_t half = vld1q_f16(k + j); const float32x4_t k0 = vcvt_f32_f16(vget_low_f16(half)), k1 = vcvt_high_f32_f16(half);
#pragma GCC unroll 4
                for (int i = 0; i < C; i++) {
                    const int16_t *const from = z + 512 * i + j; int16x8_t r = grown;
#define ADD_BIT(b) __asm__("mla %0.8h, %1.8h, %2.h[" #b "]" : "+w"(r) : "w"(vld1q_s16(from + 64 * b)), "x"(factor));      // in assembly: clang makes a shift and an addition of it
                    ADD_BIT(0) ADD_BIT(1) ADD_BIT(2) ADD_BIT(3) ADD_BIT(4) ADD_BIT(5) ADD_BIT(6) ADD_BIT(7)
#undef ADD_BIT
                    const int16x8_t sum = vshrq_n_s16(vsubq_s16(r, vld1q_s16(R->before[i] + j)), 1); vst1q_s16(R->before[i] + j, r);
                    float *const to = y + i * ys + u % 2 * 64 + j; const float f = s[i][u / 2];
                    vst1q_f32(to, vfmaq_f32(vld1q_f32(to), vcvtq_f32_s32(vmovl_s16(vget_low_s16(sum))), vmulq_n_f32(k0, f))), vst1q_f32(to + 4, vfmaq_f32(vld1q_f32(to + 4), vcvtq_f32_s32(vmovl_high_s16(sum)), vmulq_n_f32(k1, f)));
                }
            }
        }
    }
}
// y[i][...] = panels [from, to) of a matrix times the first n rows.
static void counts(const uint8_t *p, int from, int to, const Signs &x, int n, float *y, size_t ys) {
    static constexpr void (*some[4])(const uint8_t *, int, const uint8_t *, const float *const *, float *, size_t) = {counted<1>, counted<2>, counted<3>, counted<4>}; const int G = x.in / 128; const size_t step = (size_t)G * COUNT_LINES * 64; begin();
    for (int q = from; q < to; q++) {
        float *const at = y + (size_t)(q - from) * 128; for (int i = 0; i < n; i++) memset(at + i * ys, 0, 512);
        for (int first = 0; first < n; first += 4) { const int c = std::min(4, n - first); const float *s[4]; for (int i = 0; i < c; i++) s[i] = x.s + (size_t)(first + i) * G; some[c - 1](p + q * step, G, x.q + (size_t)(first / 4) * (x.in / 16) * 128, s, at + first * ys, ys); }
    }
    end();
}

// ---- long passes
enum { MANY = 128 };                                                              // positions whose sums stay in the first-level cache

// The inputs of a long pass, one byte each: q [rows / 64][in][64], those of an input at 64 positions in a line, of the first 32 at the even places. s: as in Sums.
struct Columns {
    int8_t *q; float *s; int in;
    void make(Arena &a, int in_, int rows) { in = in_; q = (int8_t *)big((size_t)((rows + 63) / 64) * in * 64); s = a.take<float>((size_t)rows * in / 128); }
    void put(int row, const float *x) {
        int8_t *to = q + (size_t)(row / 64) * in * 64 + row % 32 * 2 + row / 32 % 2; float *k = s + (size_t)row * in / 128; alignas(64) int8_t y[160];
        for (int g = 0; g < in; g += 128) { *k++ = small(x + g, y); for (int i = 0; i < 128; i++, to += 64) *to = y[i]; }
    }
};
// The weights of a group of 128 outputs and 128 inputs, one byte each: w [2][128 inputs][64 outputs], of 64 outputs the first 32 at the even places.
static void open(const uint8_t *p, int8_t (*w)[128][64]) {
    static const struct Table { int8_t t[3][16]; Table() { for (int d = 0; d < 3; d++) for (int c = 0; c < 16; c++) t[d][c] = c < 14 ? TRIPLES[c][d] : 0; } } TABLE;
    const uint8x16_t low = vdupq_n_u8(15), one = vdupq_n_u8(1); p += 256;
    for (int v = 0; v < TRIPLE_STEPS; v++, p += 320) for (int j = 0; j < 4; j++) {
        const uint8x16_t signs = vld1q_u8(p + 16 * j);
        for (int h = 0; h < 2; h++) {
            uint8x16_t code[4]; int8x16_t sign[4]; for (int b = 0; b < 4; b++) { const uint8x16_t c = vld1q_u8(p + 64 + (4 * h + b) / 2 * 64 + 16 * j); code[b] = b & 1 ? vshrq_n_u8(c, 4) : vandq_u8(c, low); sign[b] = vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(signs, vdupq_n_u8((uint8_t)(1 << (4 * h + b)))), one)); }
            for (int d = 0; d < 3; d++) {
                const int k = 12 * v + 3 * j + d; if (k >= 128) break; const int8x16_t t = vld1q_s8(TABLE.t[d]); int8x16_t x[4]; for (int b = 0; b < 4; b++) x[b] = vmulq_s8(vqtbl1q_s8(t, code[b]), sign[b]);
                const int8x16x2_t first = vzipq_s8(x[0], x[2]), second = vzipq_s8(x[1], x[3]); int8_t *to = w[h][k]; vst1q_s8(to, first.val[0]), vst1q_s8(to + 16, first.val[1]), vst1q_s8(to + 32, second.val[0]), vst1q_s8(to + 48, second.val[1]);
            }
        }
    }
}
// z [32 positions][2][32 outputs] = the weights of 64 outputs times 128 inputs, at every second of 64 positions, from `odd` on. No sum leaves 16 bits: those of three products are 126 at most.
AI void product(const int8_t *w, const int8_t *x, int odd, int16_t *z) {
    enum : uint64_t { BYTES = 3ull << 60, FRESH = 1ull << 27, PAIR = 1ull << 62, HALF = 1ull << 20, X = 1ull << 10 };
    for (int k = 0; k < 128; k += 2) {                                             // two inputs with each load
        ldx(PAIR | (uint64_t)(w + 64 * k)), ldy(PAIR | (uint64_t)(x + 64 * k)); const uint64_t o = BYTES | (uint64_t)odd | (k ? 0 : FRESH);
        mac16(o), mac16(o | HALF | X), mac16((BYTES | (uint64_t)odd) + 64 * X + 64), mac16((BYTES | HALF | (uint64_t)odd) + 65 * X + 64);
    }
    for (int i = 0; i < 64; i += 2) stz(PAIR | (uint64_t)i << 56 | (uint64_t)(z + 32 * i));
}
// y[i][...] = panels [from, to) of a matrix times the first n rows.
static void triples(const uint8_t *p, int from, int to, const Columns &x, int n, float *y, size_t ys) {
    struct Room { alignas(128) int8_t w[2][128][64]; int16_t z[64][32]; float sum[MANY][128]; }; static thread_local Room *R = (Room *)big(sizeof(Room)); const size_t step = panel_of(TRIPLE, x.in); const int G = x.in / 128;
    begin();
    for (int q = from; q < to; q++) for (int first = 0; first < n; first += MANY) {
        const int count = std::min((int)MANY, n - first); memset(R->sum, 0, (size_t)count * sizeof *R->sum); const uint8_t *at = p + q * step;
        for (int g = 0; g < G; g++, at += TRIPLE_LINES * 64) {
            open(at, R->w); float32x4_t k[32]; for (int i = 0; i < 32; i += 2) { const float16x8_t half = vld1q_f16((const float16_t *)at + 4 * i); k[i] = vcvt_f32_f16(vget_low_f16(half)), k[i + 1] = vcvt_high_f32_f16(half); }
            for (int r = 0; r < count; r += 32) {
                const int row = first + r, rows = std::min(32, count - r); const int8_t *const from = x.q + ((size_t)(row / 64) * x.in + 128 * g) * 64;
                for (int h = 0; h < 2; h++) {
                    product(R->w[h][0], from, row / 32 % 2, R->z[0]);
                    for (int i = 0; i < rows; i++) {
                        const float f = x.s[(size_t)(row + i) * G + g]; const int16_t *z = R->z[2 * i]; float *to = R->sum[r + i] + 64 * h;
#pragma GCC unroll 8
                        for (int j = 0; j < 64; j += 8) { const int16x8_t s = vld1q_s16(z + j); const float32x4_t *const o = k + 16 * h + j / 4;
                            vst1q_f32(to + j, vfmaq_f32(vld1q_f32(to + j), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s))), vmulq_n_f32(o[0], f))); vst1q_f32(to + j + 4, vfmaq_f32(vld1q_f32(to + j + 4), vcvtq_f32_s32(vmovl_high_s16(s)), vmulq_n_f32(o[1], f))); }
                    }
                }
            }
        }
        for (int i = 0; i < count; i++) memcpy(y + (size_t)(first + i) * ys + (size_t)(q - from) * 128, R->sum[i], sizeof *R->sum);
    }
    end();
}
}
