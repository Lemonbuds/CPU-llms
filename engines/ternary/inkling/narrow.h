// The products of triple.h for processors without AVX-512: the same tables of 14 sums, the same whole numbers and so the same results to the last bit.
//
// A look-up has only 16 places here, which is just enough for the sums of one triple. So all codes of a register must belong to the same triple, and the lines
// of the file are put into another order once, after loading: 16 rows of the first triple, then those of the second, and so on. The signs stand in the order in
// which the sums meet them.
#pragma once
#include "panels.h"
#ifndef FETCH_AT_ONCE                                                             // 1: ask for all lines of a block of weights in one go (fetch), not one after the other (fetch_part)
#define FETCH_AT_ONCE 0
#endif

static inline int code_at(int row, int triple) { return 16 * triple + row; }       // where in a line the codes of a row are, and its signs
#ifdef __aarch64__
static inline int sign_at(int row, int triple) { return 16 * triple + row; }
#else
static inline int sign_at(int row, int triple) { return row / 8 * 32 + triple % 2 * 16 + row % 8 * 2 + triple / 2; }
#endif
// Puts the lines of a matrix from the file into that order.
static void arrange(uint8_t *w, int rows, int in) {
    every_block(w, rows, in, [](uint8_t *block) {
#ifndef __aarch64__
        balance(block);
#endif
        for (int l = 4; l < TRIPLE_LINES; l++) { uint8_t *p = block + l * 64, old[64]; memcpy(old, p, 64); const bool signs = (l - 4) % 5 == 0; for (int r = 0; r < 16; r++) for (int j = 0; j < 4; j++) p[signs ? sign_at(r, j) : code_at(r, j)] = old[4 * r + j]; }
    });
}
// 128 inputs as whole numbers, with 32 zeros behind them, so small that no sum of three leaves 8 bits. Returns their scale.
static inline float small(const float *x, int8_t *y) {
    static const struct First { __mmask16 at[3]; First() { for (int o = 0; o < 3; o++) { at[o] = 0; for (int i = 0; i < 16; i++) if ((o + i) % 3 == 0) at[o] |= 1 << i; } } } FIRST;      // where a triple begins
    alignas(64) float a[160]; for (int i = 0; i < 128; i += 16) _mm512_store_ps(a + i, _mm512_loadu_ps(x + i)); _mm512_store_ps(a + 128, _mm512_setzero_ps()); _mm512_store_ps(a + 144, _mm512_setzero_ps());
    __m512 top = _mm512_setzero_ps(); for (int i = 0; i < 128; i += 16) top = _mm512_mask_max_ps(top, FIRST.at[i % 3], top, _mm512_add_ps(_mm512_add_ps(_mm512_abs_ps(_mm512_load_ps(a + i)), _mm512_abs_ps(_mm512_loadu_ps(a + i + 1))), _mm512_abs_ps(_mm512_loadu_ps(a + i + 2))));
    const float most = _mm512_reduce_max_ps(top); const __m512 f = _mm512_set1_ps(most > 0 ? 126 / most : 0);      // rounding makes a sum of three larger by 1.5 at most
    for (int i = 0; i < 160; i += 16) _mm_storeu_si128((__m128i *)(y + i), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(a + i), f)))); return most / 126;
}
// The inputs of some positions as tables: t [rows][in / 128][TRIPLE_STEPS][4 triples][16 sums, with AVX2 + 128], with a scale for every 128 inputs: s [rows][in / 128].
// With AVX2 the last of them says how uneven the signs are (balance in triple.h).
struct Sums {
    enum { SIZE = TRIPLE_STEPS * 64 }; uint8_t *t; float *s; int in; bool tiles = false;
    struct Plan {                                                                 // for the 14 sums of a triple, twice 16 bytes: from: which of its inputs, sign: 1, 0, -1
        alignas(64) int8_t from[2][3][32], sign[3][32];
        Plan() {
            for (int d = 0; d < 3; d++) for (int i = 0; i < 32; i++) { sign[d][i] = TRIPLES[i % 16][d]; for (int h = 0; h < 2; h++) from[h][d][i] = 3 * (2 * h + i / 16) + d; }
        }
    };
    void make(Arena &a, int in_, int rows) { in = in_; t = (uint8_t *)big((size_t)rows * (in / 128) * SIZE); s = a.take<float>((size_t)rows * in / 128); }
    const uint8_t *tables(int row) const { return t + (size_t)row * (in / 128) * SIZE; }
    const float *scales(int row) const { return s + (size_t)row * (in / 128); }
    void put(int row, int from, const float *x, int count) {                      // inputs [from, from + count) of a row, both multiples of 128
        static const Plan plan; uint8_t *to = t + (((size_t)row * in + from) / 128) * SIZE; float *k = s + ((size_t)row * in + from) / 128;
        for (int g = 0; g < count; g += 128, x += 128, to += SIZE) {
            alignas(64) int8_t y[160]; *k++ = small(x, y);
            for (int v = 0; v < TRIPLE_STEPS; v++) for (int h = 0; h < 2; h++) {
#ifdef __aarch64__
                const int8x16_t z = vld1q_s8(y + 12 * v); for (int l = 0; l < 32; l += 16) { int8x16_t u = vdupq_n_s8(0); for (int d = 0; d < 3; d++) u = vmlaq_s8(u, vqtbl1q_s8(z, vld1q_u8((const uint8_t *)plan.from[h][d] + l)), vld1q_s8(plan.sign[d] + l)); vst1q_s8((int8_t *)to + 64 * v + 32 * h + l, u); }
#else
                const __m256i z = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(y + 12 * v))); __m256i u = _mm256_set1_epi8(-128);
                for (int d = 0; d < 3; d++) u = _mm256_add_epi8(u, _mm256_sign_epi8(_mm256_shuffle_epi8(z, _mm256_load_si256((const __m256i *)plan.from[h][d])), _mm256_load_si256((const __m256i *)plan.sign[d]))); _mm256_store_si256((__m256i *)(to + 64 * v + 32 * h), u);
#endif
            }
#ifndef __aarch64__
            for (int c = 0; c < 16; c++) to[64 * TRIPLE_STEPS - 16 + c] = (uint8_t)(4 * c + 2);
#endif
        }
    }
};
#ifdef __aarch64__
// 128 inputs, C positions, BANDS bands of 16 rows from band b on: sum [BANDS][C][2]. Two bands share a line of codes, so b is even if BANDS is 2. HIGH: b is
// 4 or more, ODD: a single odd band: then the signs, or the codes, are in the upper halves of the bytes. An addition waits three cycles for the one before it, and these cores begin four in a cycle: so there have to be a
// dozen sums under way at least, or the core waits for itself. A single position gets there with two sums for every row, which take turns.
template <int C, int BANDS, bool HIGH, bool ODD> AI void look_up(const uint8_t *p, int b, const int8_t *const *t, int16x8_t (*sum)[C][2], bool ahead) {
    enum { WAYS = C == 1 ? 2 : 1 }; int16x8_t a[WAYS][BANDS][C][2]; for (auto &way : a) for (auto &band : way) for (auto &row : band) row[0] = row[1] = vdupq_n_s16(0);
    static constexpr struct Bits { int8_t sign[4][16]; constexpr Bits() : sign() { for (int k = 0; k < 4; k++) for (int c = 0; c < 16; c++) sign[k][c] = c >> k & 1 ? -1 : 1; } } BITS;
    const uint8x16_t low = vdupq_n_u8(15); int8x16_t bit[BANDS]; for (int h = 0; h < BANDS; h++) bit[h] = vld1q_s8(BITS.sign[b % 4 + h]); const uint8_t *w = p + 256, *codes = w + 64 + b / 2 * 64;
    for (int v = 0; v < TRIPLE_STEPS; v++, w += 320, codes += 320) {
        if (ahead) fetch_part(p, b / BANDS * TRIPLE_STEPS + v, 8 / BANDS * TRIPLE_STEPS);
#pragma GCC unroll 4
        for (int j = 0; j < 4; j++) {
            const uint8x16_t eight = vld1q_u8(w + 16 * j), signs = HIGH ? vshrq_n_u8(eight, 4) : vandq_u8(eight, low), both = vld1q_u8(codes + 16 * j); uint8x16_t code[BANDS]; int8x16_t sign[BANDS];
#pragma GCC unroll 2
            for (int h = 0; h < BANDS; h++) code[h] = ODD || h ? vshrq_n_u8(both, 4) : vandq_u8(both, low), sign[h] = vqtbl1q_s8(bit[h], signs);
#pragma GCC unroll 8
            for (int i = 0; i < C; i++) {
                const int8x16_t table = vld1q_s8(t[i] + 64 * v + 16 * j);
#pragma GCC unroll 2
                for (int h = 0; h < BANDS; h++) { const int8x16_t u = vqtbl1q_s8(table, code[h]); int16x8_t (&s)[2] = a[j % WAYS][h][i]; s[0] = vmlal_s8(s[0], vget_low_s8(u), vget_low_s8(sign[h])); s[1] = vmlal_high_s8(s[1], u, sign[h]); }
            }
        }
    }
    for (int h = 0; h < BANDS; h++) for (int i = 0; i < C; i++) for (int e = 0; e < 2; e++) sum[h][i][e] = WAYS == 2 ? vaddq_s16(a[0][h][i][e], a[WAYS - 1][h][i][e]) : a[0][h][i][e];
}
// 128 inputs, a panel of 128 rows, C positions: adds to y[i][128]. t, s: the tables and the scale of these inputs for every position.
template <int C> static __attribute__((noinline)) void group(const uint8_t *p, const int8_t *const *t, const float *s, float *y, size_t ys, bool ahead) {
    enum { BANDS = C <= 4 ? 2 : 1 };                                               // as many as there are registers for
    for (int b = 0; b < 8; b += BANDS) {
        int16x8_t sum[BANDS][C][2]; const bool odd = BANDS == 1 && b % 2; if (b < 4) { if (odd) look_up<C, BANDS, false, true>(p, b, t, sum, ahead); else look_up<C, BANDS, false, false>(p, b, t, sum, ahead); } else { if (odd) look_up<C, BANDS, true, true>(p, b, t, sum, ahead); else look_up<C, BANDS, true, false>(p, b, t, sum, ahead); }
        for (int h = 0; h < BANDS; h++) {
            const float16x8_t half = vld1q_f16((const float16_t *)(p + 32 * (b + h))), more = vld1q_f16((const float16_t *)(p + 32 * (b + h) + 16)); const float32x4_t k[4] = {vcvt_f32_f16(vget_low_f16(half)), vcvt_high_f32_f16(half), vcvt_f32_f16(vget_low_f16(more)), vcvt_high_f32_f16(more)};
            for (int i = 0; i < C; i++) for (int e = 0; e < 4; e++) { const int16x8_t x = sum[h][i][e / 2]; float *to = y + i * ys + 16 * (b + h) + 4 * e; vst1q_f32(to, vfmaq_f32(vld1q_f32(to), vcvtq_f32_s32(e & 1 ? vmovl_high_s16(x) : vmovl_s16(vget_low_s16(x))), vmulq_n_f32(k[e], s[i]))); }
        }
    }
}
// One panel, n positions from `row` on: adds to y[i][128].
static void few_sums(const uint8_t *p, int groups, const Sums &x, int row, int n, float *y, size_t ys) {
    enum { MOST = 8 }; static constexpr void (*some[MOST])(const uint8_t *, const int8_t *const *, const float *, float *, size_t, bool) = {group<1>, group<2>, group<3>, group<4>, group<5>, group<6>, group<7>, group<8>};
    for (int g = 0; g < groups; g++, p += TRIPLE_LINES * 64) {
        if (FETCH_AT_ONCE) for (int l = 0; l < TRIPLE_LINES; l++) fetch(p + 64 * l);
        for (int i = 0; i < n; i += MOST) { const int c = std::min((int)MOST, n - i); const int8_t *t[MOST]; float s[MOST]; for (int j = 0; j < c; j++) t[j] = (const int8_t *)x.tables(row + i + j) + (size_t)g * Sums::SIZE, s[j] = x.scales(row + i + j)[g]; some[c - 1](p, t, s, y + i * ys, ys, !i && !FETCH_AT_ONCE); }
    }
}
#else
struct Step { __m256i at[2], sign[2]; };                                           // for a band and 12 inputs: the codes of two triples in each, and the signs of 8 rows
AI __m256i line(const uint8_t *p) { return _mm256_load_si256((const __m256i *)p); }
// Step v of band b, whose codes are in the upper halves of the bytes if b is odd. bit: 1 << b.
template <bool ODD> AI Step open(const uint8_t *p, int b, int v, const __m256i &bit) {
    const uint8_t *w = p + 256 + 320 * v; const __m256i low = _mm256_set1_epi8(15); Step s;
#pragma GCC unroll 2
    for (int h = 0; h < 2; h++) {
        const __m256i c = line(w + 64 + b / 2 * 64 + 32 * h), minus = _mm256_cmpeq_epi8(_mm256_and_si256(line(w + 32 * h), bit), bit); s.at[h] = _mm256_and_si256(ODD ? _mm256_srli_epi16(c, 4) : c, low);
        s.sign[h] = v < TRIPLE_STEPS - 1 ? _mm256_or_si256(minus, _mm256_set1_epi8(1)) : _mm256_or_si256(_mm256_and_si256(minus, _mm256_set_epi64x(0x80FF80FF80FF80FF, 0x80FF80FF80FF80FF, -1, -1)), _mm256_set_epi64x(0x4001400140014001, 0x4001400140014001, 0x0101010101010101, 0x0101010101010101));      // 64 or -64 in the fourth place
    }
    return s;
}
// Adds a step to the sums of a position: a [2][16], in the first half of a register the sums of 8 rows over two of the triples, in the second half those over the other two. t: its tables.
AI void look_up(const uint8_t *t, const Step &s, __m256i (&a)[2]) {
    const __m256i u = _mm256_shuffle_epi8(line(t), s.at[0]), w = _mm256_shuffle_epi8(line(t + 32), s.at[1]); a[0] = _mm256_add_epi16(a[0], _mm256_maddubs_epi16(_mm256_unpacklo_epi8(u, w), s.sign[0])), a[1] = _mm256_add_epi16(a[1], _mm256_maddubs_epi16(_mm256_unpackhi_epi8(u, w), s.sign[1]));
}
// Adds the sums of a band and a position to its outputs. k: the scales of the 16 rows times that of the inputs.
AI void add(const __m256i (&a)[2], const __m256 (&k)[2], float s, float *to) {
#pragma GCC unroll 2
    for (int h = 0; h < 2; h++) _mm256_storeu_ps(to + 8 * h, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_add_epi16(_mm256_castsi256_si128(a[h]), _mm256_extracti128_si256(a[h], 1)))), _mm256_mul_ps(k[h], _mm256_set1_ps(s)), _mm256_loadu_ps(to + 8 * h)));
}
// Band b for C positions: opened and looked up at once if the registers are enough for that, for up to three. More take the steps from memory, four positions at a time.
template <int C, bool ODD> AI void band(const uint8_t *p, int g, int b, const uint8_t *const *t, const float *const *s, float *y, size_t ys, Fours &ahead) {
    const __m256i bit = _mm256_set1_epi8((char)(1 << b)); const __m256 k[2] = {_mm256_cvtph_ps(_mm_load_si128((const __m128i *)(p + 32 * b))), _mm256_cvtph_ps(_mm_load_si128((const __m128i *)(p + 32 * b + 16)))};
    __m256i a[C][2];
#pragma GCC unroll 4
    for (int i = 0; i < C; i++) a[i][0] = a[i][1] = _mm256_setzero_si256();
#pragma GCC unroll 11
    for (int v = 0; v < TRIPLE_STEPS; v++) {
        const Step x = open<ODD>(p, b, v, bit); if (v == 2 || v == 8) ahead.sixteenth(p, g, 2 * b + (v > 5));
#pragma GCC unroll 4
        for (int i = 0; i < C; i++) look_up(t[i] + 64 * v, x, a[i]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < C; i++) add(a[i], k, s[i][g], y + i * ys + 16 * b);
}
template <int C> static __attribute__((noinline)) void group(const uint8_t *p, int g, const uint8_t *const *t, const float *const *s, float *y, size_t ys, Fours &ahead) { for (int b = 0; b < 8; b += 2) band<C, false>(p, g, b, t, s, y, ys, ahead), band<C, true>(p, g, b + 1, t, s, y, ys, ahead); }
template <int C> AI void band(const Step (&step)[TRIPLE_STEPS], const __m256 (&k)[2], int g, const uint8_t *const *t, const float *const *s, float *y, size_t ys) {      // steps that are open already
    __m256i a[C][2]; for (auto &x : a) x[0] = x[1] = _mm256_setzero_si256();
    for (int v = 0; v < TRIPLE_STEPS; v++) {
#pragma GCC unroll 4
        for (int i = 0; i < C; i++) look_up(t[i] + 64 * v, step[v], a[i]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < C; i++) add(a[i], k, s[i][g], y + i * ys);
}
static __attribute__((noinline)) void group_of_many(const uint8_t *p, int g, const uint8_t *const *t, const float *const *s, int n, float *y, size_t ys, Fours &ahead) {
    for (int b = 0; b < 8; b++, y += 16) {
        Step step[TRIPLE_STEPS]; const __m256i bit = _mm256_set1_epi8((char)(1 << b)); for (int v = 0; v < TRIPLE_STEPS; v++) { step[v] = b & 1 ? open<true>(p, b, v, bit) : open<false>(p, b, v, bit); if (v == 2 || v == 8) ahead.sixteenth(p, g, 2 * b + (v > 5)); }
        const __m256 k[2] = {_mm256_cvtph_ps(_mm_load_si128((const __m128i *)(p + 32 * b))), _mm256_cvtph_ps(_mm_load_si128((const __m128i *)(p + 32 * b + 16)))}; int i = 0; for (; i + 4 <= n; i += 4) band<4>(step, k, g, t + i, s + i, y + i * ys, ys);
        if (n - i == 3) band<3>(step, k, g, t + i, s + i, y + i * ys, ys); else if (n - i == 2) band<2>(step, k, g, t + i, s + i, y + i * ys, ys); else if (n - i) band<1>(step, k, g, t + i, s + i, y + i * ys, ys);
    }
}
// One panel, n positions from `row` on: adds to y[i][128].
static void few_sums(const uint8_t *p, int groups, const Sums &x, int row, int n, float *y, size_t ys) {
    enum { MOST = 16 }; static constexpr void (*few[])(const uint8_t *, int, const uint8_t *const *, const float *const *, float *, size_t, Fours &) = {group<1>, group<2>, group<3>}; const uint8_t *t[MOST]; const float *s[MOST]; for (int i = 0; i < n; i++) t[i] = x.tables(row + i), s[i] = x.scales(row + i); Fours ahead(p);
    for (int g = 0; g < groups; g++, p += TRIPLE_LINES * 64) { if (n <= 3) few[n - 1](p, g, t, s, y, ys, ahead); else group_of_many(p, g, t, s, n, y, ys, ahead); for (int i = 0; i < n; i++) t[i] += Sums::SIZE; }
}
#endif
enum { TILED = 1 << 30 };                                                         // from so many positions on tiles are better: never
// y[i][...] = panels [from, to) of a matrix times rows [0, n) of x. A row of y does not depend on how many there are.
static void triples(const uint8_t *p, int from, int to, const Sums &x, int n, float *y, size_t ys) {
    enum { ROWS = 16 }; const size_t step = panel_of(TRIPLE, x.in); alignas(64) float sum[ROWS][128];      // here first: the rows of y lie so far apart that they would push each other out of L1
    for (int q = from; q < to; q++) for (int r = 0; r < n; r += ROWS) {
        const int c = std::min((int)ROWS, n - r); memset(sum, 0, (size_t)c * sizeof *sum); few_sums(p + q * step, x.in / 128, x, r, c, sum[0], 128);
        for (int i = 0; i < c; i++) memcpy(y + (r + i) * ys + (size_t)(q - from) * 128, sum[i], sizeof *sum);
    }
}
