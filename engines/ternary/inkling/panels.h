// Products with matrices in panels of 16 rows, 4, 5 or 8 bits a weight, one scale for every 32 weights (kinds.h).
//
// Passes of a few positions take their inputs in 8 bits, each 32 of them with a scale of their own, and read the weights once for all positions. Passes of
// many positions turn each panel into BF16 and use tiles.
#pragma once
#include "common.h"

struct Acts {                                                                     // inputs of a product: q [rows][in] with s and sum [rows][in / 32], or b [rows][in]
    int8_t *q; float *s; int32_t *sum; uint16_t *b; int in; bool wide;
    void make(Arena &a, int in_) { in = in_; const size_t n = NMAX + 32; q = a.take<int8_t>(n * in); b = (uint16_t *)a.take<uint16_t>(n * in); s = a.take<float>(n * in / 32); sum = a.take<int32_t>(n * in / 32); }
    void put(int row, const float *x, int from, int count) {                      // inputs [from, from + count) of a row, both multiples of 32
        if (wide) { for (int i = 0; i < count; i += 32) _mm512_storeu_si512(b + (size_t)row * in + from + i, bf16(x + i)); return; }
        int8_t *to = q + (size_t)row * in + from; float *k = s + (size_t)row * (in / 32) + from / 32; int32_t *z = sum + (size_t)row * (in / 32) + from / 32;
        for (int i = 0; i < count; i += 32) {
            const __m512 a = _mm512_loadu_ps(x + i), c = _mm512_loadu_ps(x + i + 16); const float most = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(c))); const __m512 f = _mm512_set1_ps(most > 0 ? 127 / most : 0);
            const __m512i u = _mm512_cvtps_epi32(_mm512_mul_ps(a, f)), v = _mm512_cvtps_epi32(_mm512_mul_ps(c, f)); _mm_storeu_si128((__m128i *)(to + i), _mm512_cvtepi32_epi8(u)); _mm_storeu_si128((__m128i *)(to + i + 16), _mm512_cvtepi32_epi8(v));
            k[i / 32] = most / 127; z[i / 32] = _mm512_reduce_add_epi32(_mm512_add_epi32(u, v));
        }
    }
};
#ifdef __AVX512F__
#define DOT(s, w, p) __asm__("vpdpbusd %2%{1to16%}, %1, %0" : "+v"(s) : "v"(w), "m"(*(const int32_t *)(p)))      // in assembly: GCC spills such sums otherwise
#define VDOT(s, w, x) __asm__("vpdpbusd %2, %1, %0" : "+v"(s) : "v"(w), "v"(x))
#define TOP_BIT(z, v) _mm512_gf2p8affine_epi64_epi8(z, _mm512_set1_epi64((1ll << (v)) << 24), 0)                 // bit v of every byte becomes bit 4
#define UPPER_FOUR(z) _mm512_gf2p8affine_epi64_epi8(z, _mm512_set1_epi64(0x1020408000000000ll), 0)
#else
#define DOT(s, w, p) s = _mm512_dpbusd_epi32(s, w, _mm512_set1_epi32(*(const int32_t *)(p)))
#define TOP_BIT(z, v) _mm512_and_si512((v) < 4 ? _mm512_slli_epi16(z, 4 - (v)) : _mm512_srli_epi16(z, (v) - 4), _mm512_set1_epi8(16))
#define UPPER_FOUR(z) _mm512_and_si512(_mm512_srli_epi16(z, 4), _mm512_set1_epi8(15))
#endif
// Weights come from memory into L2 long before their use, and from L2 into L1 shortly before it: 12% faster than one step.
enum { AHEAD = 4096, FAR_AHEAD = 16384 };
AI void fetch(const uint8_t *p) { _mm_prefetch((const char *)p + AHEAD, _MM_HINT_T0); _mm_prefetch((const char *)p + FAR_AHEAD, _MM_HINT_T1); }
// The lines of a block of three-value weights (triple.h, narrow.h) are asked for at an even pace while the sums of an earlier one are made: part k of `parts`. A
// core can only wait for about 16 lines that it asked for, but what the machine fetches on its own when a page is read in order comes on top, up to 20 lines for
// each page. So the lines of four pages are asked for in turn. That way fetching and computing take little more time than the longer of the two alone. The cores
// of a Mac (M1 Max) fetch what is read in order early enough on their own, and asking for it as well makes them about 10% slower.
#ifdef __APPLE__
enum { FETCH_ITSELF = 1 };
#else
enum { FETCH_ITSELF = 0 };
#endif
#ifndef FETCH_NEAR                                                                // how many bytes ahead into L1 and into L2, 0: not at all, and from how many pages in turn; checks/cores.cpp tries others
#define FETCH_NEAR (FETCH_ITSELF ? 0 : 4096)
#endif
#ifndef FETCH_FAR
#define FETCH_FAR (FETCH_ITSELF ? 0 : 32768)
#endif
#ifndef FETCH_PAGES
#define FETCH_PAGES 4
#endif
AI void fetch_part(const uint8_t *p, int k, int parts) {
    enum { PAGES = FETCH_PAGES };
    for (int l = TRIPLE_LINES * k / parts; l < TRIPLE_LINES * (k + 1) / parts; l++) {
        const size_t a = (size_t)p + 64 * l + FETCH_FAR, i = a / 64 % (64 * PAGES); if (FETCH_NEAR) _mm_prefetch((const char *)p + 64 * l + FETCH_NEAR, _MM_HINT_T0);
        if (FETCH_FAR) _mm_prefetch((const char *)((a & -(size_t)(4096 * PAGES)) + i % PAGES * 4096 + i / PAGES * 64), _MM_HINT_T1);
    }
}

// The same with next to no instructions besides the hints: 59 lines take as many as the arithmetic of a position otherwise. PART of PARTS is known when this is
// compiled, and the far hints come from a pointer of their own, 60 for a group. They go through four pages at a time as well, but each of these is a quarter of a page
// farther than the one behind it, so that the machine's own fetching, which begins anew in every page, does not begin in all four at once.
#ifndef FAR_LINES
#define FAR_LINES 384
#endif
struct Fours {
    enum { PAGES = 4, EACH = (TRIPLE_LINES + PAGES - 1) / PAGES * PAGES, STEP = 3072 }; const char *far;      // far: the line in the first of the four pages, whose last quarter is next
    __attribute__((always_inline)) explicit Fours(const uint8_t *p) { const size_t x = (size_t)p / 64 + FAR_LINES - 192; far = (const char *)(x / 64 * 4096 + STEP + x % 64 / 4 * 64); }
    template <int L, int END> __attribute__((always_inline)) static void near(const uint8_t *p) { if constexpr (L < END) { _mm_prefetch((const char *)p + 64 * L + FETCH_NEAR, _MM_HINT_T0); near<L + 1, END>(p); } }
    template <int L, int END> __attribute__((always_inline)) void more(int group) {
        if constexpr (L < END) { _mm_prefetch(far + STEP * (L % PAGES), _MM_HINT_T1); if constexpr (L % PAGES == PAGES - 1) if (L < EACH - 1 || group % PAGES) { far += 64; if (!((size_t)far & 4095)) far += STEP; } more<L + 1, END>(group); }      // the last four of every fourth group again: 59 lines, not 60
    }
    // One of 16 parts of these hints, where that is known only when it runs.
    __attribute__((always_inline)) void sixteenth(const uint8_t *p, int group, int part) {
        if (FETCH_NEAR > 0) near<0, 4>(p + TRIPLE_LINES * part / 16 * 64); if (FETCH_FAR > 0 && part < 15 - (group % PAGES == PAGES - 1)) { for (int i = 0; i < PAGES; i++) _mm_prefetch(far + i * STEP, _MM_HINT_T1); far += 64; if (!((size_t)far & 4095)) far += STEP; }
    }
    template <int PART, int PARTS> __attribute__((always_inline)) void part(const uint8_t *p, int group) {      // for the group whose lines are at p
        if constexpr (FETCH_NEAR > 0) near<TRIPLE_LINES * PART / PARTS, TRIPLE_LINES * (PART + 1) / PARTS>(p); if constexpr (FETCH_FAR > 0) more<EACH * PART / PARTS, EACH * (PART + 1) / PARTS>(group);
    }
};

// One panel, N positions: y[i][16] for i < N.
template <int KIND, int N> static __attribute__((noinline)) void few(const uint8_t *p, const Acts &a, int row, float *y, size_t ys) {
    const int in = a.in, blocks = in / 32, H = (KIND - 64) / 2, SHIFT = KIND == FOUR ? 3 : KIND == FIVE ? 4 : 7; const int8_t *q = a.q + (size_t)row * in; const float *s = a.s + (size_t)row * blocks; const int32_t *sum = a.sum + (size_t)row * blocks;
    __m512 y0 = _mm512_setzero_ps(), y1 = y0, y2 = y0, y3 = y0, y4 = y0, y5 = y0, y6 = y0, y7 = y0;
    for (int b = 0; b < blocks; b++, q += 32) {
        if (!(b & 1)) for (int l = 0; l < KIND; l += 64) fetch(p + l);
        const uint8_t *w = p + 64 + (b & 1) * H; const __m512 k = half16(p + 32 * (b & 1)); __m512i w0, w1, w2, w3, w4, w5, w6, w7;
        if (KIND == FIVE) {
            const __m512i top = _mm512_load_si512(w + 256), low = _mm512_set1_epi8(15), a0 = _mm512_load_si512(w), a1 = _mm512_load_si512(w + 64), a2 = _mm512_load_si512(w + 128), a3 = _mm512_load_si512(w + 192);
            w0 = _mm512_ternarylogic_epi64(a0, low, TOP_BIT(top, 0), 0xEA), w1 = _mm512_or_si512(UPPER_FOUR(a0), TOP_BIT(top, 1)), w2 = _mm512_ternarylogic_epi64(a1, low, TOP_BIT(top, 2), 0xEA), w3 = _mm512_or_si512(UPPER_FOUR(a1), TOP_BIT(top, 3));
            w4 = _mm512_ternarylogic_epi64(a2, low, TOP_BIT(top, 4), 0xEA), w5 = _mm512_or_si512(UPPER_FOUR(a2), TOP_BIT(top, 5)), w6 = _mm512_ternarylogic_epi64(a3, low, TOP_BIT(top, 6), 0xEA), w7 = _mm512_or_si512(UPPER_FOUR(a3), TOP_BIT(top, 7));
        } else if (KIND == FOUR) {
            const __m512i low = _mm512_set1_epi8(15), a0 = _mm512_load_si512(w), a1 = _mm512_load_si512(w + 64), a2 = _mm512_load_si512(w + 128), a3 = _mm512_load_si512(w + 192); w0 = _mm512_and_si512(a0, low), w2 = _mm512_and_si512(a1, low), w4 = _mm512_and_si512(a2, low), w6 = _mm512_and_si512(a3, low);
            w1 = _mm512_and_si512(_mm512_srli_epi16(a0, 4), low), w3 = _mm512_and_si512(_mm512_srli_epi16(a1, 4), low), w5 = _mm512_and_si512(_mm512_srli_epi16(a2, 4), low), w7 = _mm512_and_si512(_mm512_srli_epi16(a3, 4), low);
        } else w0 = _mm512_load_si512(w), w1 = _mm512_load_si512(w + 64), w2 = _mm512_load_si512(w + 128), w3 = _mm512_load_si512(w + 192), w4 = _mm512_load_si512(w + 256), w5 = _mm512_load_si512(w + 320), w6 = _mm512_load_si512(w + 384), w7 = _mm512_load_si512(w + 448);
        __m512i t[N]; for (__m512i &x : t) x = _mm512_setzero_si512();             // position by position in turn, so that no sum waits for itself
#define ALL(j) _Pragma("GCC unroll 8") for (int i = 0; i < N; i++) DOT(t[i], w##j, q + (size_t)i * in + 4 * j);
        ALL(0) ALL(1) ALL(2) ALL(3) ALL(4) ALL(5) ALL(6) ALL(7)
#undef ALL
#define ONE(i) if (N > i) y##i = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(t[N > i ? i : 0], _mm512_slli_epi32(_mm512_set1_epi32(sum[i * blocks + b]), SHIFT))), _mm512_mul_ps(k, _mm512_set1_ps(s[i * blocks + b])), y##i);
        ONE(0) ONE(1) ONE(2) ONE(3) ONE(4) ONE(5) ONE(6) ONE(7)
#undef ONE
        if (b & 1) p += KIND;
    }
#define ONE(i) if (N > i) _mm512_storeu_ps(y + i * ys, y##i);
    ONE(0) ONE(1) ONE(2) ONE(3) ONE(4) ONE(5) ONE(6) ONE(7)
#undef ONE
}
// One panel in BF16: [in / 2][16][2].
template <int KIND> static void open_panel(const uint8_t *p, int in, uint16_t *out) {
    const int H = (KIND - 64) / 2; const __m512i half = _mm512_set1_epi32(0x8000), high = _mm512_set1_epi32(0xFFFF0000), byte = _mm512_set1_epi32(255), zero = _mm512_set1_epi32(KIND == FOUR ? 8 : KIND == FIVE ? 16 : 128);
    for (int b = 0; b < in / 32; b++, out += 512) {
        if (!(b & 1)) for (int l = 0; l < KIND; l += 64) fetch(p + l);
        const uint8_t *w = p + 64 + (b & 1) * H; const __m512 k = half16(p + 32 * (b & 1)); const __m512i top = KIND == FIVE ? _mm512_load_si512(w + 256) : _mm512_setzero_si512();
        for (int v = 0; v < 8; v++) {
            __m512i z; if (KIND == FIVE) { z = _mm512_load_si512(w + v / 2 * 64); z = _mm512_or_si512(v & 1 ? UPPER_FOUR(z) : _mm512_and_si512(z, _mm512_set1_epi8(15)), TOP_BIT(top, v)); } else if (KIND == FOUR) z = _mm512_and_si512(_mm512_srli_epi16(_mm512_load_si512(w + v / 2 * 64), v % 2 * 4), _mm512_set1_epi8(15)); else z = _mm512_load_si512(w + v * 64);
            const auto part = [&](int j) { return _mm512_add_epi32(_mm512_castps_si512(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(_mm512_srl_epi32(z, _mm_cvtsi32_si128(8 * j)), byte), zero)), k)), half); };
            for (int j = 0; j < 4; j += 2) _mm512_store_si512(out + 64 * v + 16 * j, _mm512_ternarylogic_epi64(_mm512_srli_epi32(part(j), 16), part(j + 1), high, 0xF8));
        }
        if (b & 1) p += KIND;
    }
}
// Two panels in BF16 (or one, w1 = 0) times `rows` rows of x, BF16 [rows][in]: y[row][16], y[row][16 + r] for the second. Writes whole groups of 16 rows.
static void many(const uint16_t *w0, const uint16_t *w1, const uint16_t *x, int in, int rows, float *y, size_t ys) {
    BAR;
    for (int r = 0; r < rows; r += 32, x += (size_t)32 * in, y += 32 * ys) {
        const bool two = rows - r > 16; tile_zero<0>(); tile_zero<1>(); tile_zero<2>(); tile_zero<3>();
        for (int k = 0; k < in / 32; k++) {
            tile_load<4>(x + 32 * k, in * 2); tile_load<6>(w0 + 512 * k, 64); tile_floats<0, 4, 6>(); if (w1) { tile_load<7>(w1 + 512 * k, 64); tile_floats<1, 4, 7>(); } tile_free<4>();
            if (two) { tile_load<5>(x + (size_t)16 * in + 32 * k, in * 2); tile_floats<2, 5, 6>(); tile_free<6>(); if (w1) { tile_floats<3, 5, 7>(); tile_free<7>(); } tile_free<5>(); }
        }
        _tile_stored(0, y, ys * 4); if (w1) _tile_stored(1, y + 16, ys * 4); if (two) { _tile_stored(2, y + 16 * ys, ys * 4); if (w1) _tile_stored(3, y + 16 * ys + 16, ys * 4); }
    }
    BAR;
}
// y[i][16 q + r] = row r of panel q times position i, for n positions. With wide inputs y needs room for a multiple of 16 positions.
template <int KIND> static void multiply(const uint8_t *p, int panels, const Acts &a, int n, float *y, size_t ys) {
    const size_t step = (size_t)a.in / 64 * KIND;
    if (a.wide) {
        static thread_local uint16_t *w = (uint16_t *)big(2 * 16 * 32768 * 2);       // at most 32768 inputs
        for (int c = 0; c < n; c += 256) for (int q = 0; q < panels; q += 2) { const bool two = q + 1 < panels; open_panel<KIND>(p + q * step, a.in, w); if (two) open_panel<KIND>(p + (q + 1) * step, a.in, w + (size_t)16 * a.in); many(w, two ? w + (size_t)16 * a.in : 0, a.b + (size_t)c * a.in, a.in, std::min(256, n - c), y + c * ys + 16 * q, ys); }
        return;
    }
    static void (*const run[])(const uint8_t *, const Acts &, int, float *, size_t) = {few<KIND, 1>, few<KIND, 2>, few<KIND, 3>, few<KIND, 4>, few<KIND, 5>, few<KIND, 6>, few<KIND, 7>, few<KIND, 8>};
    for (int q = 0; q < panels; q++) for (int i = 0; i < n; i += 8) run[std::min(8, n - i) - 1](p + q * step, a, i, y + i * ys + 16 * q, ys);
}
struct Matrix {
    const uint8_t *w = 0; int kind = 0, panels = 0, in = 0;
    // panels [from, to) times the first n rows of a: y [n][ys], whose first number belongs to panel `from`
    void times(const Acts &a, int from, int to, int n, float *y, size_t ys) const { const uint8_t *p = w + (size_t)from * (in / 64) * kind; (kind == FOUR ? multiply<FOUR> : kind == FIVE ? multiply<FIVE> : multiply<BYTE>)(p, to - from, a, n, y, ys); }
};
