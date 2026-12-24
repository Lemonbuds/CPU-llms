// The matrix unit that Apple's processors have beside their cores from the M1 on, one for each group of fast cores. (It is called AMX as well, but has nothing in
// common with Intel's.) Apple does not document its instructions, others have worked them out: https://github.com/corsix/amx. Those used here, and their
// stand-ins in software, come from engines/ternary/inkling/apple.h.
//
// One instruction multiplies 32 bytes by 32 other ones, each by each, and adds the 1,024 products to numbers of 16 bits. The vector units of a core do 64
// products in a cycle; the unit takes two cycles for an instruction, and three or four cores share it.
//
// -DAPPLE_IN_SOFTWARE replaces the instructions by plain loops, so that the rest can be tested on any other ARM processor or in an emulator.
#pragma once
#if defined(__aarch64__) && (defined(__APPLE__) || defined(APPLE_IN_SOFTWARE))
#define APPLE_UNIT 1
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#define APPLE_AI static inline __attribute__((always_inline))
#ifndef APPLE_IN_SOFTWARE
#include <csetjmp>
#include <csignal>
#endif

namespace apple {
[[maybe_unused]] static bool off = false, empty = false;                            // to measure what it is good for: without it, and with calls of product() that do nothing
#ifndef APPLE_IN_SOFTWARE
#define APPLE_OP(op, x) __asm__ volatile(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))" : : "i"(op), "r"((uint64_t)(x)) : "memory")      // the number of the register that holds the operand is a part of the instruction
APPLE_AI void ldx(uint64_t x) { APPLE_OP(0, x); }
APPLE_AI void ldy(uint64_t x) { APPLE_OP(1, x); }
APPLE_AI void stz(uint64_t x) { APPLE_OP(5, x); }
APPLE_AI void mac16(uint64_t x) { APPLE_OP(14, x); }
#undef APPLE_OP
APPLE_AI void begin() { __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + 0)" ::: "memory"); }
APPLE_AI void end() { __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + 1)" ::: "memory"); }
// Can it be used? macOS has no name for it that could be asked for, so one of its instructions is tried.
static bool there() {
    static const bool yes = [] {
        static sigjmp_buf back;
        struct sigaction mine = {}, before;
        mine.sa_handler = [](int) { siglongjmp(back, 1); };
        sigemptyset(&mine.sa_mask), sigaction(SIGILL, &mine, &before);
        volatile bool works = false;
        if (!sigsetjmp(back, 1)) begin(), end(), works = true;
        sigaction(SIGILL, &before, 0);
        return works;
    }();
    return yes && !off;
}
#else
static bool there() { return !off; }
struct Unit { alignas(128) uint8_t x[8 * 64 + 64], y[8 * 64 + 64]; int16_t z[64][32]; };
static thread_local Unit U;
static void *place(uint64_t x) { if (x & (x >> 62 & 1 ? 127 : 63)) __builtin_trap(); return (void *)(x << 8 >> 8); }                    // two registers at a time have to lie at a multiple of 128
static void load(uint8_t *r, uint64_t x) { memcpy(r + (x >> 56 & 7) * 64, place(x), x >> 62 & 1 ? 128 : 64); }
static void ldx(uint64_t x) { load(U.x, x); }
static void ldy(uint64_t x) { load(U.y, x); }
static void stz(uint64_t x) { memcpy(place(x), U.z[x >> 56 & 63], x >> 62 & 1 ? 128 : 64); }
static void mac16(uint64_t o) {                                                   // bytes times bytes, all lanes; sums that leave 16 bits stop the program
    const uint8_t *const x = U.x + (o >> 10 & 511), *const y = U.y + (o & 511);
    const int half = o >> 20 & 1, keep = o >> 27 & 1 ? 0 : -1;
    int lost = 0;
    for (int j = 0; j < 32; j++) for (int i = 0; i < 32; i++) {
        int16_t &z = U.z[2 * j + half][i];
        const int sum = (z & keep) + (int8_t)x[2 * i] * (int8_t)y[2 * j];
        z = (int16_t)sum, lost |= sum ^ z;
    }
    if (lost) __builtin_trap();
}
static void begin() {}
static void end() {}
#endif

enum { LARGEST_SUM = 32767 };                                                     // the largest sum that a number of 16 bits can hold on both sides of 0
// The sums over k of x[k][i] * y[k][2 j + odd] for the 64 columns i and 32 rows j, taken in `pieces` parts of `inputs` values of k one behind the other: z[piece][row][column % 2][column / 2].
// x, y, z begin at multiples of 128 bytes, and no sum on the way may leave 16 bits.
APPLE_AI void product(int16_t *z, int pieces, int inputs, const int8_t *x, const int8_t *y, int odd) {
    enum : uint64_t { BYTES = 3ull << 60, FRESH = 1ull << 27, PAIR = 1ull << 62, SECOND = 1ull << 20, X = 1ull << 10 };      // SECOND: into the odd rows of the unit
    if (__builtin_expect(empty, 0)) return;
    for (int piece = 0; piece < pieces; piece++, x += inputs * 64, y += inputs * 64, z += 64 * 32) {
        for (int k = 0; k < inputs; k += 2) {                                     // two at a time, in one of four pairs of registers in turn
            const uint64_t to = PAIR | (uint64_t)(k / 2 % 4) << 57, at = k / 2 % 4 * 128, o = BYTES | at * X | (at + (uint64_t)odd) | (k ? 0 : FRESH), next = (o & ~FRESH) + 64 * X + 64;
            ldx(to | (uint64_t)(x + 64 * k)), ldy(to | (uint64_t)(y + 64 * k));
            mac16(o), mac16((o + X) | SECOND), mac16(next), mac16((next + X) | SECOND);
        }
        for (int i = 0; i < 64; i += 2) stz(PAIR | (uint64_t)i << 56 | (uint64_t)(z + 32 * i));
    }
}
// Rows become columns, for product(): 16 bytes from each of 64 places, or 0 where there is none, to 16 lines of 64, the first 32 places at the even ones.
APPLE_AI void turn(const int8_t *const *from, int8_t *to) {
    int8x16_t t[4][16];                                                           // [place / 16][line][place % 16]
    for (int g = 0; g < 4; g++) {
        int8x16_t x[16];
        for (int r = 0; r < 16; r++) x[r] = from[16 * g + r] ? vld1q_s8(from[16 * g + r]) : vdupq_n_s8(0);
        for (int again = 0; again < 4; again++) {                                 // four times the two halves into each other
            for (int r = 0; r < 8; r++) t[g][2 * r] = vzip1q_s8(x[r], x[r + 8]), t[g][2 * r + 1] = vzip2q_s8(x[r], x[r + 8]);
            if (again < 3) memcpy(x, t[g], sizeof x);
        }
    }
    for (int i = 0; i < 16; i++, to += 64) {
        vst1q_s8(to, vzip1q_s8(t[0][i], t[2][i])), vst1q_s8(to + 16, vzip2q_s8(t[0][i], t[2][i]));
        vst1q_s8(to + 32, vzip1q_s8(t[1][i], t[3][i])), vst1q_s8(to + 48, vzip2q_s8(t[1][i], t[3][i]));
    }
}
#undef APPLE_AI
}
#else
#define APPLE_UNIT 0
namespace apple {
[[maybe_unused]] static bool off = false;
[[maybe_unused]] static bool there() { return false; }
}
#endif
