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
AI void stz(uint64_t x) { APPLE_OP(5, x); }
AI void mac16(uint64_t x) { APPLE_OP(14, x); }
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
inline size_t length(uint64_t x) { const bool two = x >> 62 & 1; if (two && x % 128) die("the unit loads and stores two registers at once only at multiples of 128 bytes"); return two ? 128 : 64; }
inline void load(uint8_t *r, uint64_t x) { r += (x >> 56 & 7) * 64; memcpy(r, (const void *)(x << 8 >> 8), length(x)); }
static __attribute__((noinline)) void ldx(uint64_t x) { load(U.x, x); }
static __attribute__((noinline)) void ldy(uint64_t x) { load(U.y, x); }
static __attribute__((noinline)) void stz(uint64_t x) { memcpy((void *)(x << 8 >> 8), U.z[x >> 56 & 63], length(x)); }
static __attribute__((noinline)) void mac16(uint64_t o) {                                                   // bytes times bytes to 16 bits, all lanes
    const uint8_t *const x = U.x + (o >> 10 & 511), *const y = U.y + (o & 511); const bool fresh = o >> 27 & 1; const int half = o >> 20 & 1;
    for (int j = 0; j < 32; j++) for (int i = 0; i < 32; i++) { int16_t &z = U.z[2 * j + half][i]; z = (int16_t)((fresh ? 0 : z) + (int8_t)x[2 * i] * (int8_t)y[2 * j]); }
}
inline void begin() { memset(&U, 0, sizeof U); }
inline void end() {}
#endif
#define INLINE __attribute__((always_inline))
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
// z [32 positions][2][32 outputs] = the weights of 64 outputs times 128 inputs, at every second of 64 positions, from `odd` on. No sum leaves 16 bits: those of three
// products are 126 at most. The operands go to four pairs of registers in turns, and each load comes one step before it is needed, between two products.
AI void product(const int8_t (*w)[64], const int8_t *x, uint64_t odd) {
    enum : uint64_t { BYTES = 3ull << 60, FRESH = 1ull << 27, PAIR = 1ull << 62, HALF = 1ull << 20, X = 1ull << 10, REG = 1ull << 56 };
    const auto load_w = [&](uint64_t k) INLINE { if (k < 64) ldx(PAIR | k % 4 * 2 * REG | (uint64_t)w[2 * k]); }; const auto load_x = [&](uint64_t k) INLINE { if (k < 64) ldy(PAIR | k % 4 * 2 * REG | (uint64_t)(x + 128 * k)); }; load_w(0), load_x(0);
#pragma GCC unroll 4
    for (uint64_t k = 0; k < 64; k++) {
        const uint64_t a = k % 4 * 128, b = a + odd, o = BYTES | (k ? 0 : FRESH);
        mac16(o | a * X | b), load_w(k + 1), mac16(o | HALF | (a + 1) * X | b), load_x(k + 1), mac16(BYTES | (a + 64) * X | (b + 64)), mac16(BYTES | HALF | (a + 65) * X | (b + 64));
    }
}
AI void store(int16_t *z) { for (uint64_t i = 0; i < 64; i += 2) stz(1ull << 62 | i << 56 | (uint64_t)(z + 32 * i)); }
// y[i][...] = panels [from, to) of a matrix times the first n rows. The core adds up the sums of one step while the unit is at the products of the next.
static void triples(const uint8_t *p, int from, int to, const Columns &x, int n, float *y, size_t ys) {
    struct Room { alignas(128) int8_t w[2][128][64]; int16_t z[2][64][32]; float sum[MANY][128]; }; static thread_local Room *const R = (Room *)big(sizeof(Room)); const int G = x.in / 128; const size_t step = panel_of(TRIPLE, x.in); begin();
    for (int q = from; q < to; q++) for (int first = 0; first < n; first += MANY) {
        const int count = std::min((int)MANY, n - first); memset(R->sum, 0, (size_t)count * sizeof *R->sum); const uint8_t *at = p + q * step; int turn = 0; struct { int g = -1, r, h; } last;
        const auto take_up = [&](int g, int r, int h, const int16_t (*z)[32]) INLINE {
            const float16_t *const half = (const float16_t *)(p + q * step + (size_t)g * TRIPLE_LINES * 64) + 64 * h; float32x4_t k[16]; for (int i = 0; i < 16; i += 2) { const float16x8_t v = vld1q_f16(half + 4 * i); k[i] = vcvt_f32_f16(vget_low_f16(v)), k[i + 1] = vcvt_high_f32_f16(v); }
            const int row = first + r, rows = std::min(32, count - r);
            for (int i = 0; i < rows; i++) {
                const float f = x.s[(size_t)(row + i) * G + g]; const int16_t *const s16 = z[2 * i]; float *const to = R->sum[r + i] + 64 * h;
#pragma GCC unroll 8
                for (int j = 0; j < 64; j += 8) { const int16x8_t s = vld1q_s16(s16 + j); const float32x4_t *const o = k + j / 4;
                    vst1q_f32(to + j, vfmaq_f32(vld1q_f32(to + j), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s))), vmulq_n_f32(o[0], f))); vst1q_f32(to + j + 4, vfmaq_f32(vld1q_f32(to + j + 4), vcvtq_f32_s32(vmovl_high_s16(s)), vmulq_n_f32(o[1], f))); }
            }
        };
        for (int g = 0; g < G; g++, at += TRIPLE_LINES * 64) {
            open(at, R->w);
            for (int r = 0; r < count; r += 32) {
                const int row = first + r; const int8_t *const inputs = x.q + ((size_t)(row / 64) * x.in + 128 * g) * 64;
                for (int h = 0; h < 2; h++) { product(R->w[h], inputs, row / 32 % 2); if (last.g >= 0) take_up(last.g, last.r, last.h, R->z[turn ^ 1]); store(R->z[turn][0]), turn ^= 1, last = {g, r, h}; }
            }
        }
        take_up(last.g, last.r, last.h, R->z[turn ^ 1]);
        for (int i = 0; i < count; i++) memcpy(y + (size_t)(first + i) * ys + (size_t)(q - from) * 128, R->sum[i], sizeof *R->sum);
    }
    end();
}
}
