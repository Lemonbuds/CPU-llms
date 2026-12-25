// The matrix unit that Apple's processors have beside their cores from the M1 on, one for each group of fast cores. (It is called AMX as well, but has nothing in
// common with Intel's.) Apple does not document its instructions, others have worked them out: https://github.com/corsix/amx. Those used here, and their
// stand-ins in software, come from engines/ternary/inkling/apple.h.
//
// One instruction multiplies 32 bytes by 32 other ones, each by each, and adds the 1,024 products to numbers of 16 bits. The vector units of a core do 64
// products in a cycle; the unit takes two cycles for an instruction, and three or four cores share it. Another one does the same with 16 and 16 floats, 256
// products in one cycle, for which a core has 16.
//
// -DAPPLE_IN_SOFTWARE replaces the instructions by plain loops, so that the rest can be tested on any other ARM processor or in an emulator.
#pragma once
#if defined(__aarch64__) && (defined(__APPLE__) || defined(APPLE_IN_SOFTWARE))
#define APPLE_UNIT 1
#include <arm_neon.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#define APPLE_AI static inline __attribute__((always_inline))
#ifndef APPLE_IN_SOFTWARE
#include <csetjmp>
#include <csignal>
#endif

namespace apple {
[[maybe_unused]] static bool off = false;                                           // to measure what it is good for
[[maybe_unused]] static thread_local bool may_leave = false;                        // for the stand-in: sums may leave 16 bits, the caller knows what that means
[[maybe_unused]] static int strict = 0;                                            // for a test: so much more of the numbers of the search by a sample are taken for sums that left 16 bits
#ifndef APPLE_IN_SOFTWARE
#define APPLE_OP(op, x) __asm__ volatile(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))" : : "i"(op), "r"((uint64_t)(x)) : "memory")      // the number of the register that holds the operand is a part of the instruction
APPLE_AI void ldx(uint64_t x) { APPLE_OP(0, x); }
APPLE_AI void ldy(uint64_t x) { APPLE_OP(1, x); }
APPLE_AI void stz(uint64_t x) { APPLE_OP(5, x); }
APPLE_AI void fma32(uint64_t x) { APPLE_OP(12, x); }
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
static long left = 0;                                                             // how often a sum has left 16 bits
struct Unit { alignas(128) uint8_t x[8 * 64 + 64], y[8 * 64 + 64]; int16_t z[64][32]; };
static thread_local Unit U;
static void *place(uint64_t x) { if (x & (x >> 62 & 1 ? 127 : 63)) __builtin_trap(); return (void *)(x << 8 >> 8); }                    // two registers at a time have to lie at a multiple of 128
static void load(uint8_t *r, uint64_t x) { memcpy(r + (x >> 56 & 7) * 64, place(x), x >> 62 & 1 ? 128 : 64); }
static void ldx(uint64_t x) { load(U.x, x); }
static void ldy(uint64_t x) { load(U.y, x); }
static void stz(uint64_t x) { memcpy(place(x), U.z[x >> 56 & 63], x >> 62 & 1 ? 128 : 64); }
static void mac16(uint64_t o) {                                                   // bytes times bytes, all lanes; sums that leave 16 bits come back from the other side, or stop the program
    const uint8_t *const x = U.x + (o >> 10 & 511), *const y = U.y + (o & 511);
    const int half = o >> 20 & 1, keep = o >> 27 & 1 ? 0 : -1;
    if (o >> 62 & 1) {                                                            // sums of 32 bits
        for (int j = 0; j < 32; j++) for (int i = 0; i < 32; i++) {
            uint8_t *const at = (uint8_t *)U.z[2 * j + i % 2] + 4 * (i / 2);
            int32_t z;
            memcpy(&z, at, 4), z = (z & keep) + (int8_t)x[2 * i] * (int8_t)y[2 * j], memcpy(at, &z, 4);
        }
        return;
    }
    int lost = 0;
    for (int j = 0; j < 32; j++) for (int i = 0; i < 32; i++) {
        int16_t &z = U.z[2 * j + half][i];
        const int sum = (z & keep) + (int8_t)x[2 * i] * (int8_t)y[2 * j];
        z = (int16_t)sum, lost |= sum ^ z;
    }
    if (lost && !may_leave) __builtin_trap();
    left += lost != 0;
}
static void fma32(uint64_t o) {                                                   // floats times floats, all lanes, rounded once
    const uint8_t *const x = U.x + (o >> 10 & 511), *const y = U.y + (o & 511);
    for (int j = 0; j < 16; j++) for (int i = 0; i < 16; i++) {
        uint8_t *const at = (uint8_t *)U.z[4 * j + (o >> 20 & 3)] + 4 * i;
        float a, b, z;
        memcpy(&a, x + 4 * i, 4), memcpy(&b, y + 4 * j, 4), memcpy(&z, at, 4);
        z = __builtin_fmaf(a, b, o >> 27 & 1 ? 0 : z), memcpy(at, &z, 4);
    }
}
static void begin() {}
static void end() {}
#endif

enum : uint64_t { PAIR = 1ull << 62, FRESH = 1ull << 27 };                          // two registers at a time; sums that begin with this product
enum { LARGEST_SUM = 32767 };                                                     // the largest sum that a number of 16 bits can hold on both sides of 0
// The sums over k of x[k][i] * y[k][2 j + odd] for the 64 columns i and 32 rows j, taken in `pieces` parts of `inputs` values of k one behind the other: z[piece][row][column % 2][column / 2].
// x, y, z begin at multiples of 128 bytes, and no sum on the way may leave 16 bits.
APPLE_AI void product(int16_t *z, int pieces, int inputs, const int8_t *x, const int8_t *y, int odd) {
    enum : uint64_t { BYTES = 3ull << 60, SECOND = 1ull << 20, X = 1ull << 10 };      // SECOND: into the odd rows of the unit
    for (int piece = 0; piece < pieces; piece++, x += inputs * 64, y += inputs * 64, z += 64 * 32) {
        for (int k = 0; k < inputs; k += 2) {                                     // two at a time, in one of four pairs of registers in turn
            const uint64_t to = PAIR | (uint64_t)(k / 2 % 4) << 57, at = k / 2 % 4 * 128, o = BYTES | at * X | (at + (uint64_t)odd) | (k ? 0 : FRESH), next = (o & ~FRESH) + 64 * X + 64;
            ldx(to | (uint64_t)(x + 64 * k)), ldy(to | (uint64_t)(y + 64 * k));
            mac16(o), mac16((o + X) | SECOND), mac16(next), mac16((next + X) | SECOND);
        }
        for (int i = 0; i < 64; i += 2) stz(PAIR | (uint64_t)i << 56 | (uint64_t)(z + 32 * i));
    }
}
// The same for half as many columns and twice as many rows: the sums over k of x[k][2 i] * y[k][j] for 32 columns i and 64 rows j, z[piece][j][i].
APPLE_AI void product_tall(int16_t *z, int pieces, int inputs, const int8_t *x, const int8_t *y) {
    enum : uint64_t { BYTES = 3ull << 60, SECOND = 1ull << 20, X = 1ull << 10 };
    for (int piece = 0; piece < pieces; piece++, x += inputs * 64, y += inputs * 64, z += 64 * 32) {
        for (int k = 0; k < inputs; k += 2) {
            const uint64_t to = PAIR | (uint64_t)(k / 2 % 4) << 57, at = k / 2 % 4 * 128, o = BYTES | at * X | at | (k ? 0 : FRESH), next = (o & ~FRESH) + 64 * X + 64;
            ldx(to | (uint64_t)(x + 64 * k)), ldy(to | (uint64_t)(y + 64 * k));
            mac16(o), mac16((o + 1) | SECOND), mac16(next), mac16((next + 1) | SECOND);
        }
        for (int i = 0; i < 64; i += 2) stz(PAIR | (uint64_t)i << 56 | (uint64_t)(z + 32 * i));
    }
}
// The sums over k of x[k][i] * y[k / 2][2 j + k % 2] for 64 columns i and 32 rows j: a line of y has the factors for two lines of x, in turns. z[j][i % 2][i / 2].
// inputs: a multiple of 4.
APPLE_AI void product_of_pairs(int16_t *z, int inputs, const int8_t *x, const int8_t *y) {
    enum : uint64_t { BYTES = 3ull << 60, SECOND = 1ull << 20, X = 1ull << 10 };
    for (int k = 0; k < inputs; k += 4) {
        const uint64_t of_x = k / 4 % 2 * 4, of_y = k / 4 % 4 * 2;                 // registers, in turns
        ldx(PAIR | of_x << 56 | (uint64_t)(x + 64 * k)), ldx(PAIR | (of_x + 2) << 56 | (uint64_t)(x + 64 * k + 128)), ldy(PAIR | of_y << 56 | (uint64_t)(y + 32 * k));
        for (uint64_t e = 0; e < 4; e++) {
            const uint64_t o = BYTES | (of_x + e) * 64 * X | (of_y + e / 2) * 64 | e % 2 | (k || e ? 0 : FRESH);
            mac16(o), mac16((o + X) | SECOND);
        }
    }
    for (int i = 0; i < 64; i += 2) stz(PAIR | (uint64_t)i << 56 | (uint64_t)(z + 32 * i));
}
// Does a sum that leaves 16 bits come back from the other side? The unit is not documented, so it is asked: 3 * 127 * 127 has to become that less 65,536, and right again with the next product.
static bool goes_round() {
    static const bool yes = [] {
        alignas(128) int8_t x[4][64], y[4][64];
        alignas(128) int16_t z[64][32];
        memset(x, 127, sizeof x), memset(y, 127, sizeof y);
        for (int i = 0; i < 64; i++) x[3][i] = i % 4 < 2 ? 0 : -127;               // columns 0, 1, 4, 5 ... have three products, the others four
        const bool before = may_leave;
        may_leave = true, begin(), product(z[0], 1, 4, x[0], y[0], 0), end(), may_leave = before;
        bool right = true;
        for (int j = 0; j < 64; j++) for (int i = 0; i < 32; i++) right &= z[j][i] == (i % 2 ? 2 * 127 * 127 : 3 * 127 * 127 - 65536);
        return right;
    }();
    return yes;
}
// The sums over k of x[k][4 (i % 16) + 2 (i / 16) + half] * y[k][2 j + odd] for 32 columns i and 32 rows j, in 32 bits: z[j][i]. x, y, z begin at multiples of 128 bytes.
// They fill the unit, so each instruction waits for the one before it: it takes as long as two of those with sums of 16 bits that take turns (bench/unit_sums.cpp).
APPLE_AI void product_wide(int32_t *z, int inputs, const int8_t *x, const int8_t *y, int half, int odd) {
    enum : uint64_t { BYTES = 3ull << 60, WIDE = 1ull << 62, X = 1ull << 10 };
    for (int k = 0; k < inputs; k += 2) {
        const uint64_t to = PAIR | (uint64_t)(k / 2 % 4) << 57, at = k / 2 % 4 * 128, o = BYTES | WIDE | (at + (uint64_t)half) * X | (at + (uint64_t)odd);
        ldx(to | (uint64_t)(x + 64 * k)), ldy(to | (uint64_t)(y + 64 * k));
        mac16(o | (k ? 0 : FRESH)), mac16(o + 64 * X + 64);
    }
    for (int i = 0; i < 64; i += 2) stz(PAIR | (uint64_t)i << 56 | (uint64_t)(z + 16 * i));
}
// Does the unit do that, and are the sums where they are looked for? It is asked, with 256 random bytes for each of them.
static bool wide_right() {
    static const bool yes = [] {
        struct alignas(128) Data { int8_t x[256][64], y[256][64]; int32_t z[32][32]; };
        const std::unique_ptr<Data, void (*)(void *)> d((Data *)aligned_alloc(128, sizeof(Data)), free);
        uint32_t state = 1;
        for (int8_t *p = d->x[0]; p < d->x[0] + 2 * sizeof d->x; p++) state = state * 1664525 + 1013904223, *p = (int8_t)((int)(state >> 16) % 255 - 127);
        bool right = true;
        for (int half = 0; half < 2; half++) for (int odd = 0; odd < 2; odd++) {
            begin(), product_wide(d->z[0], 256, d->x[0], d->y[0], half, odd), end();
            for (int j = 0; j < 32; j++) for (int i = 0; i < 32; i++) {
                int sum = 0;
                for (int k = 0; k < 256; k++) sum += d->x[k][4 * (i % 16) + 2 * (i / 16) + half] * d->y[k][2 * j + odd];
                right &= d->z[j][i] == sum;
            }
        }
        return right;
    }();
    return yes;
}
// Floats. The sums over 16 pairs k of a[k][half][odd][i] * b[k][odd][j], apart for the two of a pair, for 16 columns i of two halves and the first `rows` of 16
// rows j: z[j][half][odd][i]. With TURNED a has the rows and b the columns: z[j][half][odd][i] is of a[k][half][odd][j] * b[k][odd][i].
// step: floats from one pair of a to the next. All three begin at multiples of 128 bytes. The four sums of a place take turns, because each waits for its last product.
template <bool TURNED> APPLE_AI void floats(float *z, int rows, const float *a, size_t step, const float *b) {
    const auto load_a = [](uint64_t x) __attribute__((always_inline)) { if (TURNED) ldy(x); else ldx(x); };
    const auto load_b = [](uint64_t x) __attribute__((always_inline)) { if (TURNED) ldx(x); else ldy(x); };
    for (uint64_t k = 0; k < 16; k++, a += step, b += 32) {
        const uint64_t at_a = k % 2 * 4, at_b = k % 4 * 2;                         // registers, in turns
        load_b(PAIR | at_b << 56 | (uint64_t)b), load_a(PAIR | at_a << 56 | (uint64_t)a), load_a(PAIR | (at_a + 2) << 56 | (uint64_t)(a + 32));
        for (uint64_t sum = 0; sum < 4; sum++) {
            const uint64_t of_a = (at_a + sum) * 64, of_b = (at_b + sum % 2) * 64;
            fma32(sum << 20 | (TURNED ? of_b << 10 | of_a : of_a << 10 | of_b) | (k ? 0 : FRESH));
        }
    }
    for (uint64_t j = 0; j < (uint64_t)rows; j++) for (uint64_t half = 0; half < 2; half++) stz(PAIR | (4 * j + 2 * half) << 56 | (uint64_t)(z + 64 * j + 32 * half));
}
// Does the unit do that as expected? It is not documented, so it is asked, with numbers whose sums have to be rounded.
static bool floats_right() {
    static const bool yes = [] {
        alignas(128) float a[16][2][2][16], b[16][2][16], z[2][16][2][2][16];
        uint32_t x = 1;
        const auto any = [&] { x = x * 1664525 + 1013904223; return (float)((int)(x >> 24) - 128) / (float)(1 << (x >> 20 & 7)); };      // eight bits, as in BF16
        for (float *p = a[0][0][0]; p < a[0][0][0] + 1024; p++) *p = any();
        for (float *p = b[0][0]; p < b[0][0] + 512; p++) *p = any();
        begin(), floats<false>(z[0][0][0][0], 16, a[0][0][0], 64, b[0][0]), floats<true>(z[1][0][0][0], 16, a[0][0][0], 64, b[0][0]), end();
        bool right = true;
        for (int j = 0; j < 16; j++) for (int half = 0; half < 2; half++) for (int odd = 0; odd < 2; odd++) for (int i = 0; i < 16; i++) {
            float s = 0, t = 0;
            for (int k = 0; k < 16; k++) s = __builtin_fmaf(a[k][half][odd][i], b[k][odd][j], s), t = __builtin_fmaf(a[k][half][odd][j], b[k][odd][i], t);
            right &= z[0][j][half][odd][i] == s && z[1][j][half][odd][i] == t;
        }
        return right;
    }();
    return yes;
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
