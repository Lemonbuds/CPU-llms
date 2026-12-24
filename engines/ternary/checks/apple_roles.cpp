// Passes of a few positions with shared roles on Apple's processors: in each group of four fast cores one core does nothing but send Apple's matrix unit its work, and the
// others make floats of what the unit stores. The unit either counts equal signs, and then does all the products, or finds sums in tables like the vector units; then the
// other cores compute on their own as well. Against the vector units of all cores (../inkling/narrow.h), on made-up weights: the same numbers? how fast? 1.5 GB of memory,
// up to a minute.
//   clang++ -O3 -mcpu=apple-m1 -std=c++20 -DTHREADS=8 -DMODEL_LAYOUT='"../bonsai/layout.h"' -o apple_roles apple_roles.cpp && ./apple_roles
// Elsewhere on ARM, only for the numbers: -DAPPLE_IN_SOFTWARE -DONLY_NUMBERS.
#include "../inkling/triple.h"
#ifdef __APPLE__
#include <pthread.h>
#endif

namespace apple {
// The order of the unit's instructions. PLAIN: compute, then store. HALVES: 32 outputs at a time, and meanwhile the sums of the other 32 are stored. SECTIONS: the rows of sums are used in two halves:
// one is added to while the other one is stored. FULL: compute until all rows of sums are used, then store them all.
enum Order { PLAIN, HALVES, SECTIONS, FULL };

// ---- counting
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
#ifndef APPLE_IN_SOFTWARE
AI void counted(uint64_t x) { APPLE_OP(20, x); }
#else
static __attribute__((noinline)) void counted(uint64_t o) {                          // matint: z [j][i] += the number of equal bits of x [i] and y [j], 16 bits each; or only for some of y; or all sums become 0
    const int mode = o >> 38 & 7, n = o >> 32 & 63, some = o >> 25 & 1 ? mode : 0, from = some == 3 && n ? 32 - n : 0, to = some == 2 && n ? n : 32; uint16_t a[32], b[32]; memcpy(a, U.x + (o >> 10 & 511), 64), memcpy(b, U.y + (o & 511), 64);
    for (int j = from; j < to; j++) for (int i = 0; i < 32; i++) { int16_t &z = U.z[2 * j + (o >> 20 & 1)][i]; z = (int16_t)(!mode && n == 3 ? 0 : z + __builtin_popcount((uint16_t)~(a[i] ^ b[j]))); }
}
#endif
// The inputs of such a pass: q [rows / 4][in / 16][the input, the input less 1][32], number 8 i + b: bit b of 16 inputs at position i of the four. If the pass has only one or two of them, they are there twice, for SECTIONS
// and FULL. s: as in Sums.
struct Signs {
    uint8_t *q; float *s; int in;
    void make(Arena &a, int in_, int rows) { in = in_; q = (uint8_t *)big((size_t)(rows + 3) / 4 * (in / 16) * 128); s = a.take<float>((size_t)rows * in / 128); }
    const uint8_t *four(int row) const { return q + (size_t)(row / 4) * (in / 16) * 128; }
    void put(int row, const float *x, int n) {                                     // n: positions of the pass
        uint8_t *to = q + (size_t)(row / 4) * in / 16 * 128 + row % 4 * 16; float *k = s + (size_t)row * in / 128; const bool twice = n - row / 4 * 4 <= 2;
        for (int g = 0; g < in; g += 128, x += 128) {
            alignas(64) int8_t y[160]; *k++ = small(x, y);
            for (int h = 0; h < 8; h++, to += 128) for (int less = 0; less < 2; less++) {
                uint64x2_t v = vreinterpretq_u64_s8(vsubq_s8(vld1q_s8(y + 16 * h), vdupq_n_s8((int8_t)less)));      // two squares of 8 x 8 bits change rows and columns
#define TURN_BITS(by, mask) { const uint64x2_t t = vandq_u64(veorq_u64(v, vshrq_n_u64(v, by)), vdupq_n_u64(mask)); v = veorq_u64(v, veorq_u64(t, vshlq_n_u64(t, by))); }
                TURN_BITS(7, 0x00AA00AA00AA00AAull) TURN_BITS(14, 0x0000CCCC0000CCCCull) TURN_BITS(28, 0x00000000F0F0F0F0ull)
#undef TURN_BITS
                const uint8x16_t z = vreinterpretq_u8_u64(v), bits = vzip1q_u8(z, vextq_u8(z, z, 8)); vst1q_u8(to + 64 * less, bits); if (twice) vst1q_u8(to + 64 * less + 32, bits);
            }
        }
    }
};
// The unit's part of some panels for C positions of a group of four: a turn is the work for 64 outputs and 128 inputs, z [turn][8 C bits][2 x 32 outputs] are the counts so far. They are never set
// back and may run over. With up to two positions a turn needs only half of the rows, and with SECTIONS and FULL every second turn has the other half. More positions take HALVES or PLAIN then.
constexpr int sections(int c, Order how) { return c <= 2 && how >= SECTIONS ? 2 : 1; }
template <int C, Order HOW> static __attribute__((noinline)) void send(const uint8_t *p, int panels, int groups, const uint8_t *x, int16_t *z) {
    enum : uint64_t { PAIR = 1ull << 62, COUNT = 9ull << 47, HALF = 1ull << 20, X = 64ull << 10, REG = 1ull << 56, NONE = 3ull << 32, FIRST = 1ull << 25 | 2ull << 38 | 16ull << 32, LAST = 1ull << 25 | 3ull << 38 | 16ull << 32 };
    enum { PARTS = sections(C, HOW), IN_HALVES = HOW == HALVES || (HOW == SECTIONS && PARTS == 1) }; const int turns = 2 * panels * groups; begin(), counted(COUNT | NONE), counted(COUNT | HALF | NONE);
    const auto store = [](uint64_t part, int16_t *to, uint64_t from, uint64_t end) __attribute__((always_inline)) {
#pragma GCC unroll 32
        for (uint64_t i = from; i < end; i++) stz(PAIR | (32 * part + 2 * i) * REG | (uint64_t)(to + 64 * i));
    };
    for (int t = 0; t < turns; t++, z += 512 * C) {
        const uint8_t *const w = p + (size_t)(t / 2) * COUNT_LINES * 64 + 256 + t % 2 * 2048, *const q = x + (size_t)(t / 2 % groups) * 1024;
        if (IN_HALVES) {
#pragma GCC unroll 2
            for (uint64_t half = 0; half < 2; half++) {
                const int16_t *const other = half ? z : t ? z - 512 * C + 32 : 0;
#pragma GCC unroll 8
                for (uint64_t h = 0; h < 8; h++) {
                    const uint64_t a = h % 4 * 2; ldx(PAIR | a * REG | (uint64_t)(w + 256 * h + 128 * half)), ldy(PAIR | a * REG | (uint64_t)(q + 128 * h)); const auto some = [&](uint64_t from, uint64_t to) __attribute__((always_inline)) { if (other) for (uint64_t i = C * h + from; i < C * h + to; i++) stz((2 * i + 1 - half) * REG | (uint64_t)(other + 64 * i)); };
                    counted(COUNT | half * HALF | a * X | a * 64), some(0, (C + 1) / 2), counted(COUNT | half * HALF | (a + 1) * X | (a + 1) * 64), some((C + 1) / 2, C);
                }
            }
        } else {
            const auto turn = [&](uint64_t part) __attribute__((always_inline)) {
                const uint64_t only = PARTS == 1 ? (uint64_t)COUNT : part ? COUNT | LAST : COUNT | FIRST;
#pragma GCC unroll 8
                for (uint64_t h = 0; h < 8; h++) {
                    const uint64_t a = h % 2 * 4, b = h % 4 * 2; ldx(PAIR | a * REG | (uint64_t)(w + 256 * h)), ldx(PAIR | (a + 2) * REG | (uint64_t)(w + 256 * h + 128)), ldy(PAIR | b * REG | (uint64_t)(q + 128 * h));
                    counted(only | a * X | b * 64), counted(only | HALF | (a + 2) * X | b * 64), counted(only | (a + 1) * X | (b + 1) * 64), counted(only | HALF | (a + 3) * X | (b + 1) * 64); if (HOW == SECTIONS && t) store(part ^ 1, z - 512 * C, C * h, C * h + C);
                }
            }; if (PARTS == 1) turn(0), store(0, z, 0, 8 * C); else if (t % 2) { turn(1); if (HOW == FULL) store(0, z - 512 * C, 0, 8 * C), store(1, z, 0, 8 * C); } else turn(0);
        }
    }
    if (IN_HALVES) {
#pragma GCC unroll 32
        for (uint64_t i = 0; i < 8 * C; i++) stz((2 * i + 1) * REG | (uint64_t)(z - 512 * C + 32 + 64 * i));
    }
    if (PARTS == 2 && HOW == SECTIONS) store(1, z - 512 * C, 0, 8 * C);              // the number of turns is even
    uint64_t last; __asm__ volatile("ldr %0, [%1]\ndmb ish" : "=r"(last) : "r"(z - 4) : "memory"); end();      // a load of this core waits until the unit has stored everything
}
// The cores' part: y [i][...] of these panels for C positions. s: their scales. parts: how many turns have rows of their own. soon: panels that this group of cores will need soon, so their lines are asked for, or 0.
template <int C> static __attribute__((noinline)) void take_up(const uint8_t *p, int panels, int groups, const int16_t *z, const float *const *s, float *y, size_t ys, int parts, const uint8_t *soon) {
    static constexpr int16_t FACTORS[8] = {1, 2, 4, 8, 16, 32, 64, -128}; const int16x8_t factor = vld1q_s16(FACTORS); alignas(64) int16_t before[2][C][64] = {}; float sum[C][128];
    for (int q = 0, t = 0; q < panels; q++) {
        memset(sum, 0, sizeof sum);
        for (int g = 0; g < groups; g++) for (int h = 0; h < 2; h++, t++, z += 512 * C) {
            const float16_t *const k = (const float16_t *)(p + (size_t)(t / 2) * COUNT_LINES * 64) + 64 * h; const int16x8_t grown = vdupq_n_s16((int16_t)(128 * (t / parts + 1))); int16_t (*const was)[64] = before[t % parts];      // the 128 inputs belong to every difference
            if (soon) for (int i = 0; i < COUNT_LINES * 32; i += 128) __builtin_prefetch(soon + (size_t)t * COUNT_LINES * 32 + i, 0, 2);
#pragma GCC unroll 8
            for (int j = 0; j < 64; j += 8) {
                const float16x8_t half = vld1q_f16(k + j); const float32x4_t k0 = vcvt_f32_f16(vget_low_f16(half)), k1 = vcvt_high_f32_f16(half);
#pragma GCC unroll 4
                for (int i = 0; i < C; i++) {
                    const int16_t *const from = z + 512 * i + j; int16x8_t r = grown;
#define ADD_BIT(b) __asm__("mla %0.8h, %1.8h, %2.h[" #b "]" : "+w"(r) : "w"(vld1q_s16(from + 64 * b)), "x"(factor));      // in assembly: clang makes a shift and an addition of it
                    ADD_BIT(0) ADD_BIT(1) ADD_BIT(2) ADD_BIT(3) ADD_BIT(4) ADD_BIT(5) ADD_BIT(6) ADD_BIT(7)
#undef ADD_BIT
                    const int16x8_t v = vshrq_n_s16(vsubq_s16(r, vld1q_s16(was[i] + j)), 1); vst1q_s16(was[i] + j, r); float *const to = sum[i] + 64 * h + j; const float f = s[i][g];
                    vst1q_f32(to, vfmaq_f32(vld1q_f32(to), vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), vmulq_n_f32(k0, f))), vst1q_f32(to + 4, vfmaq_f32(vld1q_f32(to + 4), vcvtq_f32_s32(vmovl_high_s16(v)), vmulq_n_f32(k1, f)));
                }
            }
        }
        for (int i = 0; i < C; i++) memcpy(y + i * ys + 128 * q, sum[i], sizeof sum[i]);
    }
}
// ---- the same by look-ups
//
// The unit can also do what the vector units do: find the sums of three products in a table, multiply them by a sign and add them up, for 64 outputs with each instruction.
// Two panels lie together, for 256 outputs and 128 inputs 116 lines: [256 scales][43 x 3 inputs][4 x 64 outputs] codes of 4 bits, then [22 x 6 inputs][4 x 64 outputs] signs of 2 x 1 bit.
enum { LOOK_LINES = 116 }; static constexpr int lane(int o) { return o % 32 * 2 + o / 32; }      // of 64 outputs: this way their sums come out in order
static void pack(const uint8_t *a, const uint8_t *b, uint8_t *to) {               // the same group of two panels, from the file
    memset(to, 0, LOOK_LINES * 64); memcpy(to, a, 256), memcpy(to + 256, b, 256);
    for (int o = 0; o < 256; o++) for (int i = 0; i < 43; i++) {
        const int r = o % 128, band = r / 16, l = lane(o % 64); const uint8_t *const s = (o < 128 ? a : b) + 256 + i / 4 * 320 + r % 16 * 4 + i % 4; const int code = s[64 + band / 2 * 64] >> band % 2 * 4 & 15, minus = *s >> band & 1;
        to[512 + 128 * i + o / 64 * 32 + l / 2] |= (uint8_t)(code << l % 2 * 4); to[512 + 43 * 128 + i / 2 * 64 + o / 64 * 16 + l / 4] |= (uint8_t)(minus << (l % 4 * 2 + i % 2));
    }
}
// The inputs: tables of 16 sums, each at the start of 64 bytes, [rows / 4][in / 128][44][room for 1, 2 or 4 positions]. The last of 44 is empty: the unit loads two registers at once only from multiples of 128 bytes.
struct Looks {
    int8_t *t; float *s; int in; static constexpr int room(int n) { return n < 3 ? n : 4; }
    void make(Arena &a, int in_, int rows) { in = in_; t = (int8_t *)big((size_t)(rows + 3) / 4 * (in / 128) * 44 * 256); s = a.take<float>((size_t)rows * in / 128); }
    const int8_t *four(int row) const { return t + (size_t)(row / 4) * (in / 128) * 44 * 256; }
    void put(int row, const float *x, int n) {                                     // n: positions of the pass; the last group of four may be smaller
        const int c = std::min(4, n - row / 4 * 4), step = 64 * room(c); int8_t *to = (int8_t *)four(row) + row % 4 * 64; float *k = s + (size_t)row * in / 128;
        for (int g = 0; g < in; g += 128, to += step) { alignas(64) int8_t y[160] = {}; *k++ = small(x + g, y); y[128] = 0; for (int i = 0; i < 43; i++, to += step) for (int j = 0; j < 16; j++) to[j] = j < 14 ? (int8_t)(TRIPLES[j][0] * y[3 * i] + TRIPLES[j][1] * y[3 * i + 1] + TRIPLES[j][2] * (i < 42 ? y[3 * i + 2] : 0)) : 0; }
    }
};
#ifndef APPLE_IN_SOFTWARE
AI void vecint(uint64_t x) { APPLE_OP(18, x); }
AI void genlut(uint64_t x) { APPLE_OP(22, x); }
#else
static __attribute__((noinline)) void vecint(uint64_t o) {                          // only z += table [4 bits of x] * y, bytes to 16 bits
    const uint8_t *const at = U.x + (o >> 10 & 511); const int8_t *const table = (const int8_t *)U.x + 64 * (o >> 49 & 7), *const y = (const int8_t *)U.y + (o & 511); const int row = (int)(o >> 20 & 62); for (int i = 0; i < 64; i++) U.z[row + i % 2][i / 2] += table[at[i / 2] >> i % 2 * 4 & 15] * y[i];
}
static __attribute__((noinline)) void genlut(uint64_t o) {                          // only 64 bytes of a register of Y, found with 2 bits each from Y
    uint8_t v[64]; for (int i = 0; i < 64; i++) v[i] = U.y[64 * (o >> 60 & 7) + (U.y[(o & 511) + i / 4] >> i % 4 * 2 & 3)]; memcpy(U.y + 64 * (o >> 20 & 7), v, 64);
}
#endif
// The unit's part of two panels for N positions, z [groups][N][256]. A group of 128 inputs needs 8 N of the 64 rows. With SECTIONS the sums are never set back, and every second group has the other half of the rows.
constexpr int groups_kept(int n, Order how) { return how == FULL ? 8 / n : how == SECTIONS ? 2 : 1; }
template <int N, Order HOW> static __attribute__((noinline)) void look(const uint8_t *p, int groups, const int8_t *x, int16_t *z) {
    enum : uint64_t { PAIR = 1ull << 62, REG = 1ull << 56, CLEAR = 1ull << 63 | 1ull << 26 | 8ull << 47 | 11ull << 42 | 3ull << 32, SIGN = 1ull << 59 | 9ull << 53 | 1ull << 25 | 1ull << 10, ADD = 1ull << 63 | 1ull << 26 | 1ull << 53 | 1ull << 48 | 11ull << 42, ROOM = 64 * Looks::room(N) }; enum { KEPT = groups_kept(N, HOW) };
    alignas(128) static const int8_t SIGNS[128] = {1, -1, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1};
    const auto store = [](uint64_t row, int16_t *to, uint64_t from, uint64_t end) __attribute__((always_inline)) {
#pragma GCC unroll 16
        for (uint64_t i = from; i < end; i++) stz(PAIR | (row + 2 * i) * REG | (uint64_t)(to + 64 * i));
    }; begin(), ldy(PAIR | (uint64_t)SIGNS), matint(CLEAR);
    for (int g = 0; g < groups; g++, p += LOOK_LINES * 64, x += 44 * ROOM, z += 256 * N) {
        const uint8_t *const w = p + 512, *const signs = w + 43 * 128; const uint64_t row = HOW == SECTIONS ? g % 2 * 32 : g % KEPT * 8 * N;
#pragma GCC unroll 4
        for (uint64_t t = 0; t < 43; t++) {
            const uint64_t c = t % 2 * 2, s = 2 + t / 2 % 2, own = N == 1 ? 4 + t % 4 : N == 2 ? 4 + t % 2 * 2 : 4; ldx(PAIR | c * REG | (uint64_t)(w + 128 * t)); if (t % 2 == 0) ldy(s * REG | (uint64_t)(signs + 32 * t));
            if (N > 1 || t % 2 == 0) ldx(PAIR | own * REG | (uint64_t)(x + ROOM * t)); if (N > 2) ldx((N == 4 ? PAIR : 0) | (own + 2) * REG | (uint64_t)(x + ROOM * t + 128));
#pragma GCC unroll 4
            for (uint64_t b = 0; b < 4; b++) {
                genlut(SIGN | (t % 2) << 60 | (4 + b) << 20 | (64 * s + 16 * b));
#pragma GCC unroll 4
                for (uint64_t j = 0; j < N; j++) vecint(ADD | (own + j) << 49 | (row + 2 * (4 * j + b)) << 20 | (64 * c + 32 * b) << 10 | 64 * (4 + b));
            }
            if (HOW == SECTIONS && g && t < 4 * N) store(row ^ 32, z - 256 * N, t, t + 1);
        }
        if (HOW == PLAIN) store(0, z, 0, 4 * N), matint(CLEAR);
        if (HOW == FULL && (g % KEPT == KEPT - 1 || g == groups - 1)) { for (int k = g % KEPT; k >= 0; k--) store((uint64_t)(g % KEPT - k) * 8 * N, z - 256 * N * k, 0, 4 * N); matint(CLEAR); }
    }
    if (HOW == SECTIONS) store((uint64_t)((groups - 1) % 2 * 32), z - 256 * N, 0, 4 * N);
    uint64_t last; __asm__ volatile("ldr %0, [%1]\ndmb ish" : "=r"(last) : "r"(z - 4) : "memory"); end();
}
template <int N> static __attribute__((noinline)) void look_taken_up(const uint8_t *p, int groups, const int16_t *z, const float *const *s, float *y, size_t ys, bool never_set_back) {
    alignas(64) static const int16_t NOTHING[N * 256] = {}; float sum[N][256] = {};
    for (int g = 0; g < groups; g++, p += LOOK_LINES * 64, z += 256 * N) { const int16_t *const before = never_set_back && g > 1 ? z - 2 * 256 * N : NOTHING; for (int j = 0; j < 256; j += 8) {
        const float16x8_t half = vld1q_f16((const float16_t *)p + j); const float32x4_t k0 = vcvt_f32_f16(vget_low_f16(half)), k1 = vcvt_high_f32_f16(half);
#pragma GCC unroll 4
        for (int i = 0; i < N; i++) { const int16x8_t v = vsubq_s16(vld1q_s16(z + 256 * i + j), vld1q_s16(before + 256 * i + j)); float *const to = sum[i] + j; const float f = s[i][g]; vst1q_f32(to, vfmaq_f32(vld1q_f32(to), vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), vmulq_n_f32(k0, f))), vst1q_f32(to + 4, vfmaq_f32(vld1q_f32(to + 4), vcvtq_f32_s32(vmovl_high_s16(v)), vmulq_n_f32(k1, f))); }
    } }
    for (int i = 0; i < N; i++) memcpy(y + i * ys, sum[i], sizeof sum[i]);
}

// Which group of fast cores is this thread on? macOS gives the number of the processor; the M1 Max has two slow ones, then two groups of four. Elsewhere every second thread belongs to the second one, to try the code.
static int group_now() {
#ifdef __APPLE__
    size_t cpu = 0; pthread_cpu_number_np(&cpu); return cpu >= 6;
#else
    static std::atomic<int> threads{0}; static thread_local const int own = threads.fetch_add(1) % 2; return own;
#endif
}
// The roles are given anew for every lot. A thread first looks whether nobody sends to the unit of its group; if so, it does, for one lot. Otherwise it takes up a lot that is ready, or computes one alone.
// The first group of cores takes the lots from the first one on, the second group from the last one back, so each knows which ones it needs next.
struct Roles {
    enum { GROUPS = 2, SLOTS = 6 }; enum State { EMPTY, SENT, READY };
    struct alignas(128) Slot { std::atomic<int> state{EMPTY}; int lot = 0; int16_t *z = 0; }; struct alignas(128) Group { std::atomic<int> busy{0}; Slot slot[SLOTS]; } group[GROUPS]; alignas(128) std::atomic<uint64_t> given{0}; alignas(128) std::atomic<int> done{0};
    void make(size_t bytes) { for (Group &g : group) for (Slot &s : g.slot) s.z = (int16_t *)big(bytes); }
    void open() { given = 0, done = 0; }
    int left(int lots) const { const uint64_t v = given.load(std::memory_order_relaxed); return lots - (int)(uint32_t)v - (int)(v >> 32); }
    int next(int own, int lots) { const uint64_t v = given.fetch_add(own ? 1ull << 32 : 1, std::memory_order_relaxed); const int a = (int)(uint32_t)v, b = (int)(v >> 32); return a + b >= lots ? -1 : own ? lots - 1 - b : a; }
    // send(lot, z); take(lot, z, own): own: which group of cores takes it up; alone(lot): all of it by the vector units, but not the last `reserve` lots, which the unit has done sooner.
    template <class Send, class Take, class Alone> void run(int lots, int senders, int reserve, Send &&send, Take &&take, Alone &&alone) {
        while (done.load(std::memory_order_acquire) < lots) {
            const int own = group_now(); Group &G = group[own]; bool did = false;
            if (left(lots) > 0) {
                if (G.busy.fetch_add(1, std::memory_order_acquire) < senders) for (Slot &s : G.slot) { int e = EMPTY; if (!s.state.compare_exchange_strong(e, SENT, std::memory_order_acquire)) continue; const int c = next(own, lots); if (c >= 0) send(c, s.z), s.lot = c, did = true; s.state.store(did ? READY : EMPTY, std::memory_order_release); break; }
                G.busy.fetch_sub(1, std::memory_order_release);
            }
            if (did) continue;
            for (int k = 0; k < GROUPS && !did; k++) for (Slot &s : group[own ^ k].slot) { int r = READY; if (s.state.load(std::memory_order_relaxed) != READY || !s.state.compare_exchange_strong(r, SENT, std::memory_order_acquire)) continue; take(s.lot, s.z, own), s.state.store(EMPTY, std::memory_order_release), done.fetch_add(1, std::memory_order_release), did = true; break; }
            if (!did && left(lots) > reserve) { const int c = next(own, lots); if (c >= 0) alone(c), done.fetch_add(1, std::memory_order_release), did = true; }
            if (!did) for (int i = 0; i < 8; i++) _mm_pause();
        }
    }
};
}

enum { IN = 5120, G = IN / 128 };
static unsigned seed = 7; static unsigned next() { seed = seed * 1664525 + 1013904223; return seed >> 8; }
static uint8_t *weights(size_t groups) {                                           // in the order of the file. A group: 128 scales, then for each of 11 steps the signs of 64 codes for 8 bands and the codes of two bands in a byte
    uint8_t *w = (uint8_t *)big(groups * TRIPLE_LINES * 64);
    for (size_t g = 0; g < groups; g++) { uint8_t *p = w + g * TRIPLE_LINES * 64; for (int i = 0; i < 128; i++, p += 2) { const float16_t h = (float16_t)(.01f + next() % 1000 * 1e-5f); memcpy(p, &h, 2); } for (int v = 0; v < TRIPLE_STEPS; v++) { for (int i = 0; i < 64; i++) *p++ = (uint8_t)next(); for (int i = 0; i < 256; i++) *p++ = (uint8_t)(next() % 14 | next() % 14 << 4); } }
    return w;
}
using namespace apple; typedef void Look(const uint8_t *, int, const int8_t *, int16_t *); typedef void Looked(const uint8_t *, int, const int16_t *, const float *const *, float *, size_t, bool); typedef void Send(const uint8_t *, int, int, const uint8_t *, int16_t *); typedef void Take(const uint8_t *, int, int, const int16_t *, const float *const *, float *, size_t, int, const uint8_t *);
#define FOUR(f, how) {f<1, how>, f<2, how>, f<3, how>, f<4, how>}
static Send *const SEND[4][4] = {FOUR(send, PLAIN), FOUR(send, HALVES), FOUR(send, SECTIONS), FOUR(send, FULL)}; static Take *const TAKE[4] = {take_up<1>, take_up<2>, take_up<3>, take_up<4>};
static Look *const LOOK[4][4] = {FOUR(look, PLAIN), {}, FOUR(look, SECTIONS), FOUR(look, FULL)}; static Looked *const LOOKED[4] = {look_taken_up<1>, look_taken_up<2>, look_taken_up<3>, look_taken_up<4>};
enum Work { CORES, COUNT, LOOKS, LOOKS_ONLY }; struct Kind { const char *name; Work work; Order how; int senders, lot; bool ask; };      // lot: panels; ask: the cores that take up ask for the lines of weights that the unit needs soon
struct Test {                                                                     // a pass over `panels` panels, all of them different places in memory or (near) few that stay in the second cache
    enum { MOST = 8, LOT = 2 }; Pool &pool; const uint8_t *w[3]; Sums tables; Signs signs; Looks looks; Roles roles; float *y; int panels, stored, n = 1, way = 0;      // stored: how many panels there are; way: see WAYS
    void run() { roles.open(); next = 0; pool.run([](void *c, int t) { ((Test *)c)->thread(t); }, this); } std::atomic<int> next{0};
    static constexpr Kind WAYS[] = {{"vector units", CORES}, {"counting, one core sends: counts, then stores", COUNT, PLAIN, 1, 2}, {"  half of the outputs is stored meanwhile", COUNT, HALVES, 1, 2}, {"  up to 2 positions: half of the rows is stored meanwhile", COUNT, SECTIONS, 1, 2}, {"  up to 2 positions: counts for two turns, then stores", COUNT, FULL, 1, 2},
        {"  counts, then stores; others ask for the weights", COUNT, PLAIN, 1, 2, true}, {"  halves; others ask for the weights", COUNT, HALVES, 1, 2, true}, {"  halves; others ask for the weights; lots of one panel", COUNT, HALVES, 1, 1, true}, {"  halves; others ask; two cores send", COUNT, HALVES, 2, 1, true}, {"  counts, then stores; others ask; two cores send", COUNT, PLAIN, 2, 1, true}, {"  the same, three cores send", COUNT, PLAIN, 3, 1, true},
        {"look-ups, one core sends, others alone: sums, then stores", LOOKS, PLAIN, 1, 2}, {"  half of the rows is stored meanwhile", LOOKS, SECTIONS, 1, 2}, {"  sums in all rows, then stores", LOOKS, FULL, 1, 2}, {"  two cores send", LOOKS, FULL, 2, 2}, {"  one core sends, nobody computes alone", LOOKS_ONLY, FULL, 1, 2}};
    void thread(int) {
        const Kind &K = WAYS[way]; const size_t one[2] = {(size_t)G * TRIPLE_LINES * 64, (size_t)G * COUNT_LINES * 64}; const int lot = K.work == CORES ? LOT : K.lot, lots = panels / lot, fours = (n + 3) / 4; const auto from = [&](int c) { return c * lot % stored; };
        if (K.work == CORES) { for (int c; (c = next.fetch_add(1)) < lots;) { const int q = from(c); triples(w[0] + q * one[0], 0, LOT, tables, n, y + (size_t)q * 128, (size_t)stored * 128); } return; }
        struct Part { int row, count, q; float *y; const float *s[4]; }; const auto part = [&](int c, const float *scales) { Part p; p.row = c % fours * 4, p.count = std::min(4, n - p.row), p.q = from(c / fours), p.y = y + ((size_t)p.row * stored + p.q) * 128; for (int i = 0; i < p.count; i++) p.s[i] = scales + (size_t)(p.row + i) * G; return p; }; const size_t ys = (size_t)stored * 128;
        if (K.work != COUNT) return roles.run(lots * fours, K.senders, K.work == LOOKS ? 8 : 1 << 30, [&](int c, int16_t *z) { const Part p = part(c, looks.s); LOOK[K.how][p.count - 1](w[2] + (size_t)p.q / 2 * G * LOOK_LINES * 64, G, looks.four(p.row), z); },
            [&](int c, const int16_t *z, int) { const Part p = part(c, looks.s); LOOKED[p.count - 1](w[2] + (size_t)p.q / 2 * G * LOOK_LINES * 64, G, z, p.s, p.y, ys, K.how == SECTIONS); },
            [&](int c) { const Part p = part(c, looks.s); Sums some = tables; some.t += (size_t)p.row * G * Sums::SIZE, some.s += (size_t)p.row * G; triples(w[0] + p.q * one[0], 0, LOT, some, p.count, p.y, ys); });
        roles.run(lots * fours, K.senders, 1 << 30, [&](int c, int16_t *z) { const Part p = part(c, signs.s); SEND[K.how][p.count - 1](w[1] + p.q * one[1], lot, G, signs.four(p.row), z); },
            [&](int c, const int16_t *z, int own) { const Part p = part(c, signs.s); const int later = c + (own ? -3 : 3) * fours; const bool ask = K.ask && c % fours == 0 && later >= 0 && later < lots * fours; TAKE[p.count - 1](w[1] + p.q * one[1], lot, G, z, p.s, p.y, ys, sections(p.count, K.how), ask ? w[1] + from(later / fours) * one[1] : 0); }, [](int) {});
    }
};
int main() {
    setvbuf(stdout, 0, _IOLBF, 0); if (!tiles_on()) return 1; if (!there()) { printf("This processor has no such unit: its first instruction is refused.\n"); return 1; } static Pool pool; pool.start(); enum { MOST = Test::MOST, FEW = 16 }; Arena A;
    uint8_t *w = weights((size_t)FEW * G), *c = (uint8_t *)big((size_t)FEW * (int)G * COUNT_LINES * 64); { std::vector<std::thread> th; for (int t = 0; t < T; t++) th.emplace_back([=] { for (int g = t; g < FEW * G; g += T) keep(w + (size_t)g * TRIPLE_LINES * 64, c + (size_t)g * COUNT_LINES * 64); }); for (auto &t : th) t.join(); }
    uint8_t *l = (uint8_t *)big((size_t)FEW / 2 * G * LOOK_LINES * 64); for (int q = 0; q < FEW; q += 2) for (int g = 0; g < G; g++) pack(w + ((size_t)q * G + g) * TRIPLE_LINES * 64, w + ((size_t)(q + 1) * G + g) * TRIPLE_LINES * 64, l + ((size_t)q / 2 * G + g) * LOOK_LINES * 64); arrange(w, FEW * 128, IN);
    std::vector<float> x((size_t)MOST * IN); for (float &v : x) v = ((int)(::next() % 2001) - 1000) * ((::next() & 63) ? .001f : .004f); static Test j{pool, {w, c, l}}; j.tables.make(A, IN, MOST), j.signs.make(A, IN, MOST), j.looks.make(A, IN, MOST); for (int i = 0; i < MOST; i++) j.tables.put(i, 0, &x[(size_t)i * IN], IN); const auto inputs = [&](int n) { for (int i = 0; i < n; i++) j.signs.put(i, &x[(size_t)i * IN], n), j.looks.put(i, &x[(size_t)i * IN], n); };
    j.roles.make((size_t)2 * Test::LOT * G * 4096); enum { WAYS = sizeof Test::WAYS / sizeof *Test::WAYS }; j.panels = j.stored = FEW; j.y = (float *)big((size_t)MOST * FEW * 512); std::vector<float> good[MOST + 1]; bool same = true;
    for (int n = 1; n <= MOST; n++) for (int way = 0; way < WAYS; way++) { if (!way) inputs(n); memset(j.y, 0, (size_t)MOST * FEW * 512), j.n = n, j.way = way; j.run(); const float *y = j.y; const size_t size = (size_t)n * FEW * 128; if (!way) good[n].assign(y, y + size); else if (memcmp(y, good[n].data(), size * 4)) same = false, printf("%d positions, %s: OTHER NUMBERS\n", n, Test::WAYS[way].name); }
    printf("Passes that write: %s\n", same ? "the same numbers" : "OTHER NUMBERS");
#ifndef ONLY_NUMBERS
    enum { ALL = 2048, TURNS = 11 }; const uint8_t *all[3]; for (int k = 0; k < 3; k++) { const size_t one = (size_t)FEW * G * (k == 2 ? LOOK_LINES / 2 : k ? (int)COUNT_LINES : (int)TRIPLE_LINES) * 64; uint8_t *to = (uint8_t *)big(one * (ALL / FEW)); std::vector<std::thread> th; for (int t = 0; t < T; t++) th.emplace_back([=] { for (int i = t; i < ALL / FEW; i += T) memcpy(to + i * one, j.w[k], one); }); for (auto &t : th) t.join(); all[k] = to; }
    const uint8_t *const few[3] = {w, c, l}; float *const y = j.y, *const more = (float *)big((size_t)MOST * ALL * 512); std::vector<double> t[2][WAYS][MOST + 1]; const int NS[] = {1, 2, 3, 4, 6, 8}; long wrong = 0;
    for (int k = 0; k < TURNS; k++) for (int far = 0; far < 2; far++) for (int n : NS) for (int way = 0; way < WAYS; way++) {
        if (!way) inputs(n); for (int i = 0; i < 3; i++) j.w[i] = far ? all[i] : few[i]; j.y = far ? more : y, j.stored = far ? ALL : FEW, j.panels = ALL, j.n = n, j.way = way; const double at = now(); j.run(); t[far][way][n].push_back((now() - at) * 1e3 * 25.6e9 / ((double)ALL * 128 * IN));
        for (int i = 0; i < n; i++) for (int q = 0; q < j.stored; q++) if (memcmp(j.y + ((size_t)i * j.stored + q) * 128, &good[n][((size_t)i * FEW + q % FEW) * 128], 512)) wrong++; }
    printf("While they are timed: %s\n%d threads, ms for a pass over all weights of Qwen 3.8 27B, the middle of %d turns (the best)\n", wrong ? "OTHER NUMBERS" : "the same numbers", (int)T, (int)TURNS); same &= !wrong;
    for (int far = 0; far < 2; far++) { printf("%-60s", far ? "Weights in memory; positions:" : "Weights in the second cache; positions:"); for (int n : NS) printf("%12d ", n); printf("\n"); for (int way = 0; way < WAYS; way++) { printf("%-60s", Test::WAYS[way].name); for (int n : NS) { std::vector<double> &v = t[far][way][n]; std::sort(v.begin(), v.end()); printf("%5.0f (%4.0f) ", v[v.size() / 2], v[0]); } printf("\n"); } }
#endif
    fflush(stdout); _exit(!same);
}
