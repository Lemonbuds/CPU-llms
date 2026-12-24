// Products with matrices of three-value weights in the format TRIPLE (kinds.h): three weights at a time.
//
// Three weights of -1, 0, 1 have 27 values; without their common sign 14 are left. So for every three inputs of a position the 14 sums that they can give are
// made once, in 8 bits. Four such lists fill a register: vpermb takes the right sum for 64 codes at once, and vpdpbusd gives them their signs and adds four of
// them. That is two instructions for 192 weights and a position, where the plain product needs three, and the codes need next to no unpacking.
//
// With more positions it pays to turn the codes back into weights once and to use tiles: up to 16 with the same whole numbers and the same result to the last
// bit (tile_sums), beyond that with a coarser scale and larger blocks (wide_triples).
#pragma once
#include "panels.h"

// The outputs of some panels for all positions of a pass that a thread has worked out and that are not in their place yet. sums: whole numbers in units of unit and of the inputs' scales, or y: [position][128 panels] as they are.
struct Held {
    enum { MOST = 8 }; float *y = 0; int32_t *sums = 0; alignas(64) float unit[MOST][128]; int panels = 0; Held() { const size_t n = (size_t)MOST * (NMAX + 32) * 128 * 4; if (SOFT_TILES) y = (float *)big(n); else sums = (int32_t *)big(n); }
    void put(int n, float *to, size_t ys) const { for (int i = 0; i < n; i++) memcpy(to + i * ys, y + (size_t)i * panels * 128, (size_t)panels * 512); }
    template <class Join> void join(int n, float *to, size_t ys, Join &&join) const { const int half = panels * 64; for (int i = 0; i < n; i++) { const float *a = y + (size_t)i * panels * 128; for (int j = 0; j < half; j += 16) _mm512_storeu_ps(to + i * ys + j, join(_mm512_loadu_ps(a + j), _mm512_loadu_ps(a + half + j))); } }
};

// The tables of x86 hold a sum + 128, because one factor of its products has no sign. So the sum of a row comes out too large by 128 for every plus among the signs of
// its 43 triples, and too small by 128 for every minus. That is made good without an instruction more: the last step has 8 inputs, two triples and two thirds, so its
// fourth place is free. There code c of a row stands for signs that are uneven by 2 c + 1, in a table that is the same for all inputs: 4 c + 2, times a sign of 64 instead of 1. Where the
// signs of a row are more uneven than a code can say, those of triples that are zero change, and triples of one or three equal weights take the other of their two
// names in TRIPLES. In Qwen 3.8 that is so for 614 of 200 million rows, and it was enough for all of them.
enum { UNEVEN = 31 };
static inline void balance(uint8_t *p) {                                          // the 59 lines of 128 inputs, as they are in the file
    for (int r = 0; r < 16; r++) {
        uint32_t signs[TRIPLE_STEPS]; for (int v = 0; v < TRIPLE_STEPS; v++) memcpy(&signs[v], p + 256 + 320 * v + 4 * r, 4); uint8_t *const last = p + 256 + 320 * (TRIPLE_STEPS - 1); signs[TRIPLE_STEPS - 1] &= 0xFFFFFF; last[4 * r + 3] = 0;
        for (int b = 0; b < 8; b++) {
            int more = 4 * TRIPLE_STEPS - 1; for (uint32_t x : signs) more -= 2 * __builtin_popcount(x & 0x01010101u << b); const int up = b % 2 * 4;      // more: how many plus there are more than minus
            for (int name = 0; name < 2; name++) for (int i = 0; i < 4 * TRIPLE_STEPS - 1 && abs(more) > UNEVEN; i++) {
                uint8_t &sign = p[256 + i / 4 * 320 + 4 * r + i % 4], &code = p[256 + i / 4 * 320 + 64 + b / 2 * 64 + 4 * r + i % 4]; const int c = code >> up & 15, other = !name ? (c ? -1 : 0) : c == 1 ? 14 : c == 10 ? 15 : c == 14 ? 1 : c == 15 ? 10 : -1;
                if (other >= 0 && (sign >> b & 1) == (more < 0)) sign ^= 1 << b, code = (uint8_t)((code & ~(15 << up)) | other << up), more += more < 0 ? 2 : -2;
            }
            if (abs(more) > UNEVEN) die("the signs of a row of weights are too uneven"); uint8_t &code = last[64 + b / 2 * 64 + 4 * r + 3]; code = (uint8_t)((code & ~(15 << up)) | abs(more) / 2 << up), last[4 * r + 3] |= (more > 0) << b;      // more plus: something has to be taken off
        }
    }
}
// Prepares a matrix from the file once after loading: every thread does a part of the blocks of 59 lines.
template <class F> static void every_block(uint8_t *w, int rows, int in, const F &f) {
    const size_t blocks = matrix_of(TRIPLE, rows, in) / (TRIPLE_LINES * 64); std::vector<std::thread> th; for (int t = 0; t < T; t++) th.emplace_back([=] { for (size_t g = blocks * t / T; g < blocks * (t + 1) / T; g++) f(w + g * TRIPLE_LINES * 64); }); for (auto &t : th) t.join();
}

#ifndef __AVX512F__
#include "narrow.h"
#else
static inline int code_at(int row, int triple) { return 4 * row + triple; }        // where in a line the codes of a row are, and its signs
static inline int sign_at(int row, int triple) { return 4 * row + triple; }
static void arrange(uint8_t *w, int rows, int in) { every_block(w, rows, in, balance); }

// Tiles take the weights of four inputs together. Those that come out of a register of codes are not neighbours, so the inputs stand in this order: line 3 v + d
// has input d of the four triples of step v; the last step has only 8 inputs, for two lines.
struct Order { alignas(64) uint8_t at[128]; Order() { for (int v = 0; v < 10; v++) for (int d = 0; d < 3; d++) for (int j = 0; j < 4; j++) at[4 * (3 * v + d) + j] = 12 * v + 3 * j + d; const uint8_t last[8] = {120, 123, 126, 122, 121, 124, 127, 125}; memcpy(at + 120, last, 8); } };
// The inputs of a few positions, as whole numbers with a scale for every 128 of them, so small that no sum of three leaves 8 bits: s [rows][in / 128]. For a
// handful of positions the tables of the 14 sums: t [rows][in / 128][TRIPLE_STEPS][64], a sum + 128. For more of them (tiles) the numbers: q [in / 64][rows][64].
struct Sums {
    enum { SIZE = TRIPLE_STEPS * 64, ROWS = 16 }; uint8_t *t; int8_t *q; float *s; int in; bool tiles = false;
    struct Plan {                                                                 // which inputs the 32 + 32 sums of a table have, and with which sign
        __m512i pick[2][3]; __mmask32 plus[2][3], minus[2][3]; __mmask16 first[3]; Order order;
        Plan() {
            for (int h = 0; h < 2; h++) for (int d = 0; d < 3; d++) { alignas(64) uint16_t p[32]; plus[h][d] = minus[h][d] = 0; for (int i = 0; i < 32; i++) { const int j = 2 * h + i / 16, c = i % 16, w = TRIPLES[c][d]; p[i] = 3 * j + d; if (w > 0) plus[h][d] |= 1u << i; if (w < 0) minus[h][d] |= 1u << i; } pick[h][d] = _mm512_load_si512(p); }
            for (int o = 0; o < 3; o++) { first[o] = 0; for (int i = 0; i < 16; i++) if ((o + i) % 3 == 0) first[o] |= 1 << i; }
        }
    };
    void make(Arena &a, int in_, int rows) { in = in_; t = (uint8_t *)big((size_t)rows * (in / 128) * SIZE); q = (int8_t *)big((size_t)ROWS * in); s = a.take<float>((size_t)rows * in / 128); }
    const uint8_t *tables(int row) const { return t + (size_t)row * (in / 128) * SIZE; }
    const float *scales(int row) const { return s + (size_t)row * (in / 128); }
    const int8_t *tile(int block) const { return q + (size_t)block * ROWS * 64; }
    void put(int row, int from, const float *x, int count) {                      // inputs [from, from + count) of a row, both multiples of 128
        static const Plan plan; uint8_t *to = t + (((size_t)row * in + from) / 128) * SIZE; float *k = s + ((size_t)row * in + from) / 128; int8_t *numbers = q + ((size_t)from / 64 * ROWS + row) * 64;
        for (int g = 0; g < count; g += 128, x += 128, to += SIZE, numbers += 2 * ROWS * 64) {
            alignas(64) float a[160]; for (int i = 0; i < 128; i += 16) _mm512_store_ps(a + i, _mm512_loadu_ps(x + i)); _mm512_store_ps(a + 128, _mm512_setzero_ps()); _mm512_store_ps(a + 144, _mm512_setzero_ps());
            __m512 top = _mm512_setzero_ps(); for (int i = 0; i < 128; i += 16) top = _mm512_mask_max_ps(top, plan.first[i % 3], top, _mm512_add_ps(_mm512_add_ps(_mm512_abs_ps(_mm512_load_ps(a + i)), _mm512_abs_ps(_mm512_loadu_ps(a + i + 1))), _mm512_abs_ps(_mm512_loadu_ps(a + i + 2))));
            const float most = _mm512_reduce_max_ps(top); *k++ = most / 126; const __m512 f = _mm512_set1_ps(most > 0 ? 126 / most : 0);      // rounding makes a sum of three larger by 1.5 at most
            if (tiles) {
                alignas(64) int8_t y[128]; for (int i = 0; i < 128; i += 16) _mm_store_si128((__m128i *)(y + i), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(a + i), f)))); const __m512i u = _mm512_load_si512(y), v = _mm512_load_si512(y + 64);
                for (int l = 0; l < 2; l++) _mm512_store_si512(numbers + l * ROWS * 64, _mm512_permutex2var_epi8(u, _mm512_load_si512(plan.order.at + 64 * l), v)); continue;
            }
            alignas(64) int16_t q[160]; for (int i = 0; i < 160; i += 16) _mm256_store_si256((__m256i *)(q + i), _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(a + i), f))));
            for (int v = 0; v < TRIPLE_STEPS; v++) {
                const __m512i z = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(q + 12 * v))); __m256i half[2];
                for (int h = 0; h < 2; h++) { __m512i u = _mm512_setzero_si512(); for (int d = 0; d < 3; d++) { const __m512i w = _mm512_permutexvar_epi16(plan.pick[h][d], z); u = _mm512_mask_add_epi16(u, plan.plus[h][d], u, w), u = _mm512_mask_sub_epi16(u, plan.minus[h][d], u, w); } half[h] = _mm512_cvtepi16_epi8(u); }
                _mm512_store_si512(to + 64 * v, _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(half[0]), half[1], 1), _mm512_set1_epi8((char)0x80)));
            }
            _mm_store_si128((__m128i *)(to + 64 * TRIPLE_STEPS - 16), _mm_setr_epi8(2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62));      // how uneven the signs are, 2 c + 1 for code c, times 2: with a sign of 64 this gives times 128
        }
    }
};
#define LOOK(to, at, p) __asm__("vpermb %2, %1, %0" : "=v"(to) : "v"(at), "m"(*(const __m512i *)(p)))
// One panel, C positions from `row` on, BANDS bands at a time: adds to y[i][128].
template <int B> __attribute__((always_inline)) static inline __m512i sign_of(const __m512i &z) { return _mm512_gf2p8affine_epi64_epi8(z, _mm512_set1_epi64(0x0001010101010101ll << B), 1); }      // bit B: 1 or -1
template <int B> __attribute__((always_inline)) static inline __m512i sign_of_last(const __m512i &z) { return _mm512_mask_gf2p8affine_epi64_epi8(sign_of<B>(z), 0x8888888888888888ull, z, _mm512_set1_epi64(1ll << B), 64); }      // the same, 64 or -64 in the fourth place
template <int C, int BANDS, int H, int V, int B> __attribute__((always_inline)) static inline void few_steps(const uint8_t *p, int g, Fours &ahead, __m512i signs, const __m512i &low, const __m512i &at, const uint8_t *const (&q)[C], __m512i (*a)[C]) {      // bands [H, H + BANDS) from band H + B of step V on
    if constexpr (V < TRIPLE_STEPS) {
        const uint8_t *w = p + 256 + 320 * V; if constexpr (!B) signs = _mm512_load_si512(w); const __m512i line = _mm512_load_si512(w + 64 + (H + B) / 2 * 64), n = _mm512_ternarylogic_epi64((H + B) & 1 ? _mm512_srli_epi32(line, 4) : line, low, at, 0xEA), s = V == TRIPLE_STEPS - 1 ? sign_of_last<H + B>(signs) : sign_of<H + B>(signs);
#pragma GCC unroll 8
        for (int i = 0; i < C; i++) { __m512i u; LOOK(u, n, q[i] + 64 * V); VDOT(a[B][i], u, s); }
        if constexpr (!B) ahead.part<H / BANDS * TRIPLE_STEPS + V, 8 / BANDS * TRIPLE_STEPS>(p, g);
        few_steps<C, BANDS, H, B + 1 < BANDS ? V : V + 1, (B + 1) % BANDS>(p, g, ahead, signs, low, at, q, a);
    }
}
template <int C, int BANDS, int H> __attribute__((always_inline)) static inline void few_bands(const uint8_t *p, int g, Fours &ahead, const __m512i &low, const __m512i &at, const uint8_t *const (&q)[C], const float *const (&s)[C], float *y, size_t ys) {
    if constexpr (H < 8) {
        __m512i a[BANDS][C]; for (auto &b : a) for (__m512i &v : b) v = _mm512_setzero_si512(); few_steps<C, BANDS, H, 0, 0>(p, g, ahead, _mm512_undefined_epi32(), low, at, q, a);
#pragma GCC unroll 8
        for (int b = 0; b < BANDS; b++) {
            const __m512 k = half16(p + 32 * (H + b));
#pragma GCC unroll 8
            for (int i = 0; i < C; i++) { float *to = y + i * ys + 16 * (H + b); _mm512_storeu_ps(to, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a[b][i]), _mm512_mul_ps(k, _mm512_set1_ps(s[i][g])), _mm512_loadu_ps(to))); }
        }
        few_bands<C, BANDS, H + BANDS>(p, g, ahead, low, at, q, s, y, ys);
    }
}
template <int C, int BANDS> static __attribute__((noinline)) void few_sums(const uint8_t *p, int groups, const Sums &x, int row, float *y, size_t ys) {
    const __m512i low = _mm512_set1_epi8(15), at = _mm512_set1_epi32(0x30201000); const uint8_t *q[C]; const float *s[C]; for (int i = 0; i < C; i++) q[i] = x.tables(row + i), s[i] = x.scales(row + i); Fours ahead(p);
    for (int g = 0; g < groups; g++, p += TRIPLE_LINES * 64) { few_bands<C, BANDS, 0>(p, g, ahead, low, at, q, s, y, ys); for (const uint8_t *&t : q) t += Sums::SIZE; }
}
// The weights that codes stand for: a register of codes, four triples of 16 rows, gives three lines [16 rows][4] for tiles. All constants stay in registers: with
// so many stores every load counts.
struct Digits {
    struct Tables { alignas(64) int8_t t[3][64]; Tables() { for (int d = 0; d < 3; d++) for (int c = 0; c < 64; c++) t[d][c] = (c & 16 ? -1 : 1) * TRIPLES[c % 16][d]; } };      // digit d of a code with its sign in bit 4
    static __m512i table(int d) { static const Tables all; return _mm512_load_si512(all.t[d]); }
    static __m512i sign(int b) { return _mm512_set1_epi64((1ll << b) << 24); }
    __m512i low = _mm512_set1_epi8(15), first = table(0), second = table(1), third = table(2), bit[8] = {sign(0), sign(1), sign(2), sign(3), sign(4), sign(5), sign(6), sign(7)}; __mmask64 last = 0x8888888888888888ull;
    // Band b of step v of the 128 inputs at p, `signs` being the first line of the step. The last step has 8 inputs, so two lines take them all.
    __attribute__((always_inline)) void open(const uint8_t *p, int v, int b, const __m512i &signs, __m512i (&w)[3]) const {
        const __m512i n = _mm512_load_si512(p + 256 + v * 320 + 64 + b / 2 * 64), at = _mm512_ternarylogic_epi64(b & 1 ? _mm512_srli_epi16(n, 4) : n, low, _mm512_gf2p8affine_epi64_epi8(signs, bit[b], 0), 0xEA);
        w[0] = _mm512_permutexvar_epi8(at, first), w[1] = _mm512_permutexvar_epi8(at, second), w[2] = _mm512_permutexvar_epi8(at, third); if (v == TRIPLE_STEPS - 1) w[0] = _mm512_mask_mov_epi8(w[0], last, _mm512_slli_epi32(w[2], 24)), w[1] = _mm512_mask_mov_epi8(w[1], last, _mm512_slli_epi32(w[2], 16));
    }
};
// The same sums for one panel and n <= 16 positions with tiles of n rows: the codes become weights again once for all positions, which pays from TILED on. A core
// can open codes, multiply tiles and add up numbers at the same time, but it looks only some 500 instructions ahead. So while one half of a group (128 inputs, 64
// outputs) is multiplied, the weights of the next half are opened and the sums of the half before are added to y, a little of each in turn.
enum { TILED = SOFT_TILES ? 1 << 30 : 6 };
struct Tiled {
    enum { LINE = TRIPLE_LINES * 64 }; Digits digits; const int8_t *x; const float *scale; const int groups, n; float *y; const size_t ys; int8_t (*w)[128][64]; int32_t (*sum)[4][16][16]; Fours ahead; __m512i signs;      // w: the weights of two halves [4 bands][32 lines]; sum: their products with the inputs
    template <int H, int FROM, int TO> __attribute__((always_inline)) void open(const uint8_t *p, int g) {               // registers [FROM, TO) of the 44 of half H of group g
        if constexpr (FROM < TO) {
            enum { V = FROM / 4, I = FROM % 4 }; if constexpr (!I) signs = _mm512_load_si512(p + 256 + V * 320); ahead.part<44 * H + FROM, 88>(p, g); __m512i a[3]; digits.open(p, V, 4 * H + I, signs, a);
            int8_t (*to)[64] = &w[H][32 * I + 3 * V]; _mm512_store_si512(to[0], a[0]), _mm512_store_si512(to[1], a[1]); if (V < TRIPLE_STEPS - 1) _mm512_store_si512(to[2], a[2]); open<H, FROM + 1, TO>(p, g);
        }
    }
    template <int H> __attribute__((always_inline)) void add(const __m512 (&k)[4], int g, int from, int to) {          // rows [from, to) of the sums of half H of group g, k: the scales of its outputs
        const float *s = scale + (size_t)from * groups + g; float *out = y + from * ys + 64 * H;
        for (int i = from; i < to; i++, s += groups, out += ys) { const __m512 z = _mm512_set1_ps(*s); for (int b = 0; b < 4; b++) _mm512_store_ps(out + 16 * b, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(sum[H][b][i])), _mm512_mul_ps(k[b], z), _mm512_load_ps(out + 16 * b))); }
    }
    template <int H> __attribute__((always_inline)) void scales(const uint8_t *p, __m512 (&k)[4]) { for (int b = 0; b < 4; b++) k[b] = half16(p + 32 * (4 * H + b)); }
    template <int C, int A, int W> __attribute__((always_inline)) void times(const void *at) { BAR; tile_load<W>(at, 64); tile_signed<C, A, W>(); tile_free<W>(); BAR; }
    template <int H> __attribute__((always_inline)) void half(const uint8_t *p, int g) {                                  // half H of group g, whose weights are at p
        const uint8_t *next = H ? p + LINE : p; const int8_t (*u)[64] = w[H]; int32_t (*s)[16][16] = sum[H]; const bool more = !H || g + 1 < groups; const int e = H ? g : g - 1, rows = H || g ? n : 0; __m512 k[4]; if (rows) scales<1 - H>(H ? p : p - LINE, k);
#define OPEN(from, to) if (more) open<1 - H, from, to>(next, g + H)
#define ADD(quarter) add<1 - H>(k, e, rows * quarter / 4, rows * (quarter + 1) / 4)
#define STORE(t) BAR; tile_out<t>(s[t]); BAR
        BAR; if (!H) { tile_load<4>(x + g * 2048, 64); tile_load<5>(x + g * 2048 + 1024, 64); } tile_zero<0>(); tile_zero<1>();
        times<0, 4, 6>(u); OPEN(0, 5); ADD(0); times<1, 4, 7>(u + 32); OPEN(5, 11); ADD(1); times<0, 5, 6>(u + 16); OPEN(11, 16); ADD(2); times<1, 5, 7>(u + 48); STORE(0); OPEN(16, 22); ADD(3); BAR; tile_zero<2>(); tile_zero<3>();
        times<2, 4, 6>(u + 64); STORE(1); OPEN(22, 27); times<3, 4, 7>(u + 96); OPEN(27, 33); times<2, 5, 6>(u + 80); OPEN(33, 38); times<3, 5, 7>(u + 112); if (H) { tile_free<4>(); tile_free<5>(); } STORE(2); OPEN(38, 44); STORE(3);
#undef OPEN
#undef ADD
#undef STORE
    }
};
static __attribute__((noinline)) void tile_sums(const uint8_t *p, int groups, const Sums &x, int n, float *y, size_t ys) {
    static thread_local uint8_t *room = (uint8_t *)big(3 * 8192); Tiled t{{}, x.tile(0), x.scales(0), groups, n, y, ys, (int8_t (*)[128][64])room, (int32_t (*)[4][16][16])(room + 2 * 8192), Fours(p)}; t.open<0, 0, 44>(p, 0);
    for (int g = 0; g < groups; g++, p += Tiled::LINE) t.half<0>(p, g), t.half<1>(p, g); __m512 k[4]; t.scales<1>(p - Tiled::LINE, k), t.add<1>(k, groups - 1, 0, n);
}
// y[i][...] = panels [from, to) of a matrix times rows [0, n) of x. A row of y does not depend on how many there are, nor on the way.
static void triples(const uint8_t *p, int from, int to, const Sums &x, int n, float *y, size_t ys) {
    typedef void (*Few)(const uint8_t *, int, const Sums &, int, float *, size_t); static const Few few[8] = {few_sums<1, 8>, few_sums<2, 8>, few_sums<3, 8>, few_sums<4, 4>, few_sums<5, 4>, few_sums<6, 4>, few_sums<7, 2>, few_sums<8, 2>};
    const size_t step = panel_of(TRIPLE, x.in); alignas(64) float sum[Sums::ROWS][128];      // here first: the rows of y lie so far apart that they would push each other out of L1
    for (int q = from; q < to; q++) for (int r = 0; r < n; r += Sums::ROWS) {
        const int c = std::min((int)Sums::ROWS, n - r); memset(sum, 0, (size_t)c * sizeof *sum);
        if (x.tiles) tile_rows(c, c), tile_sums(p + q * step, x.in / 128, x, c, sum[0], 128); else for (int i = 0; i < c; i += 8) few[std::min(8, c - i) - 1](p + q * step, x.in / 128, x, r + i, sum[i], 128);
        for (int i = 0; i < c; i++) memcpy(y + (r + i) * ys + (size_t)(q - from) * 128, sum[i], sizeof *sum);
    }
    if (x.tiles) tile_rows(16, 16);
}

// ---- passes of many positions
// Here a weight gets its scale already when it is unpacked: it becomes a whole number of at most 127 in units of the largest scale of its row. That changes it by
// 0.3 to 0.5%, less than the rounding of the inputs does, and a sum can then run through a whole row without leaving its tile. The inputs of a position have one
// scale. The products go through the weights in blocks of 1024 inputs, so that the weights of two bands stay in L1. The inputs and the sums come from L2 without
// leaving a copy in L1 (TILELOADDT1), where they would push the weights out, the inputs two products before they are needed.
struct Rows {                                                                     // q [in / 64][room / 16][16 positions][64], s [position]
    int8_t *q; float *s; int in, room;
    void make(Arena &a, int in_, int rows) { in = in_, room = (rows + 15) / 16 * 16; q = (int8_t *)big((size_t)room * in); s = a.take<float>(room); }
    const int8_t *tile(int block, int sixteen) const { return q + ((size_t)block * (room / 16) + sixteen) * 1024; }
    void put(int row, const float *x) {
        static const Order order; const __m512i a = _mm512_load_si512(order.at), b = _mm512_load_si512(order.at + 64); __m512 top = _mm512_setzero_ps(); for (int i = 0; i < in; i += 16) top = _mm512_max_ps(top, _mm512_abs_ps(_mm512_loadu_ps(x + i)));
        const float most = _mm512_reduce_max_ps(top); const __m512 k = _mm512_set1_ps(most > 0 ? 127 / most : 0); s[row] = most / 127; int8_t *to = q + (size_t)row * 64; const size_t next = (size_t)room * 64;
        for (int i = 0; i < in; i += 128, to += 2 * next) {
            alignas(64) int8_t y[128]; for (int j = 0; j < 128; j += 16) _mm_store_si128((__m128i *)(y + j), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i + j), k)))); const __m512i u = _mm512_load_si512(y), v = _mm512_load_si512(y + 64);
            _mm512_store_si512(to, _mm512_permutex2var_epi8(u, a, v)); _mm512_store_si512(to + next, _mm512_permutex2var_epi8(u, b, v));
        }
    }
};
// All weights of 128 inputs, in units of unit [128 rows]: w [8 bands][32 * WIDE_GROUPS lines][16 rows][4].
enum { WIDE_GROUPS = 8 };
static void open_scaled(const Digits &digits, const uint8_t *p, const float *unit, int8_t (*w)[64]) {
    __m512i scale[8]; for (int b = 0; b < 8; b++) scale[b] = _mm512_mullo_epi32(_mm512_and_si512(_mm512_cvtps_epi32(_mm512_mul_ps(half16(p + 32 * b), _mm512_loadu_ps(unit + 16 * b))), _mm512_set1_epi32(255)), _mm512_set1_epi32(0x01010101));
    for (int v = 0; v < TRIPLE_STEPS; v++) {
        fetch_part(p, v, TRIPLE_STEPS); const __m512i signs = _mm512_load_si512(p + 256 + v * 320);
#pragma GCC unroll 8
        for (int b = 0; b < 8; b++) { __m512i a[3]; digits.open(p, v, b, signs, a); for (int d = 0; d < (v < TRIPLE_STEPS - 1 ? 3 : 2); d++) _mm512_store_si512(w[b * 32 * WIDE_GROUPS + 3 * v + d], _mm512_mask_sub_epi8(_mm512_maskz_mov_epi8(_mm512_test_epi8_mask(a[d], a[d]), scale[b]), _mm512_movepi8_mask(a[d]), _mm512_setzero_si512(), scale[b])); }
    }
}
// Panels [from, to), and if `apart` is not 0 also the panels that lie so many behind these, at most Held::MOST in all, times rows [0, n) of x: first the whole numbers, with which nothing outside of `held` changes, then y[i][...].
static void wide_sums(const uint8_t *p, int from, int to, const Rows &x, int n, Held &held, int apart = 0) {
    enum { STEPS = 2 * WIDE_GROUPS }; static const Digits digits; const int G = x.in / 128, half = to - from, panels = held.panels = apart ? 2 * half : half, pairs = (n + 31) / 32; const size_t step = panel_of(TRIPLE, x.in), line = TRIPLE_LINES * 64; if (panels > Held::MOST || G % WIDE_GROUPS) die("no such block of panels");
    static thread_local int8_t (*w)[64] = (int8_t (*)[64])big(8 * 32 * WIDE_GROUPS * 64); int32_t *const sums = held.sums; auto &unit = held.unit; const auto place = [&](int q) { return p + (size_t)(from + q + (q < half ? 0 : apart - half)) * step; };
    for (int q = 0; q < panels; q++) {
        const uint8_t *at = place(q); for (int g = 0; g < G; g++) for (int l = 0; l < 4; l++) _mm_prefetch((const char *)at + g * line + 64 * l, _MM_HINT_T0);
        for (int b = 0; b < 8; b++) { __m512 top = _mm512_set1_ps(1e-30f); for (int g = 0; g < G; g++) top = _mm512_max_ps(top, _mm512_abs_ps(half16(at + g * line + 32 * b))); _mm512_store_ps(unit[q] + 16 * b, _mm512_div_ps(_mm512_set1_ps(127), top)); }
    }
    for (int g = 0; g < G; g += WIDE_GROUPS) for (int q = 0; q < panels; q++) {
        const uint8_t *at = place(q) + g * line; for (int k = 0; k < WIDE_GROUPS; k++) open_scaled(digits, at + k * line, unit[q], w + 32 * k); BAR;
        for (int b = 0; b < 4; b++) for (int r = 0; r < pairs; r++) {
            int32_t *c = sums + ((size_t)(4 * q + b) * pairs + r) * 1024; const int8_t *u = w[2 * b * 32 * WIDE_GROUPS], *v = w[(2 * b + 1) * 32 * WIDE_GROUPS]; const bool two = n - 32 * r > 16;
            if (g) { tile_stream<0>(c); tile_stream<1>(c + 256); if (two) { tile_stream<2>(c + 512); tile_stream<3>(c + 768); } } else { tile_zero<0>(); tile_zero<1>(); tile_zero<2>(); tile_zero<3>(); }
            for (int s = 0; s < STEPS; s++) {
                tile_stream<4>(x.tile(2 * g + s, 2 * r)); tile_load<6>(u + 1024 * s, 64); tile_signed<0, 4, 6>(); tile_load<7>(v + 1024 * s, 64); tile_signed<1, 4, 7>(); tile_free<4>();
                if (two) { tile_stream<5>(x.tile(2 * g + s, 2 * r + 1)); tile_signed<2, 5, 6>(); tile_free<6>(); tile_signed<3, 5, 7>(); tile_free<5>(); tile_free<7>(); }
            }
            tile_out<0>(c); tile_out<1>(c + 256); if (two) { tile_out<2>(c + 512); tile_out<3>(c + 768); }
        }
        BAR;
    }
    for (int q = 0; q < panels; q++) for (int b = 0; b < 128; b += 16) _mm512_store_ps(unit[q] + b, _mm512_div_ps(_mm512_set1_ps(1), _mm512_load_ps(unit[q] + b)));
}
// The outputs are far more than the caches hold. Position by position and past the caches: line by line down the positions this took a quarter of the time.
static void wide_put(const Held &held, const Rows &x, int n, float *y, size_t ys) {
    const int pairs = (n + 31) / 32; const auto &unit = held.unit;
    for (int i = 0; i < n; i++) {
        const __m512 k = _mm512_set1_ps(x.s[i]); const int32_t *c = held.sums + (size_t)(i / 32) * 1024 + i / 16 % 2 * 512 + i % 16 * 16;
        for (int b = 0; b < 8 * held.panels; b++) _mm512_stream_ps(y + i * ys + 16 * b, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(c + (size_t)(b / 2) * pairs * 1024 + b % 2 * 256)), _mm512_mul_ps(_mm512_load_ps(unit[0] + 16 * b), k)));
    }
    _mm_sfence();
}
// The same if the second half of the panels is made one with the first half: y = join(first, second).
template <class Join> static void wide_joined(const Held &held, const Rows &x, int n, float *y, size_t ys, Join &&join) {
    const int pairs = (n + 31) / 32, half = 4 * held.panels; const auto &unit = held.unit;
    for (int i = 0; i < n; i++) {
        const __m512 k = _mm512_set1_ps(x.s[i]); const int32_t *c = held.sums + (size_t)(i / 32) * 1024 + i / 16 % 2 * 512 + i % 16 * 16;
        const auto at = [&](int b) { return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(c + (size_t)(b / 2) * pairs * 1024 + b % 2 * 256)), _mm512_mul_ps(_mm512_load_ps(unit[0] + 16 * b), k)); };
        for (int b = 0; b < half; b++) _mm512_stream_ps(y + i * ys + 16 * b, join(at(b), at(half + b)));
    }
    _mm_sfence();
}
static void wide_triples(const uint8_t *p, int from, int to, const Rows &x, int n, float *y, size_t ys) { static thread_local Held *held = new (big(sizeof(Held))) Held; wide_sums(p, from, to, x, n, *held), wide_put(*held, x, n, y, ys); }

#endif

#if defined __aarch64__ && (defined __APPLE__ || defined APPLE_IN_SOFTWARE)
#define APPLE_UNIT
#include "apple.h"
#endif

// The inputs of either kind of pass. Without AMX the tables serve passes of any size, but where Apple's matrix unit is, it takes the long ones.
struct Inputs {
    Sums few; bool wide = false;
#ifdef __AMX_TILE__
    Rows all;
    void make(Arena &a, int in, int rows, int few_rows) { all.make(a, in, rows), few.make(a, in, few_rows); }
    void open(int n, int most) { wide = n > most, few.tiles = n >= TILED; }       // before a pass of n positions; most: those of one that writes
    void put(int row, const float *x) { if (wide) all.put(row, x); else few.put(row, 0, x, few.in); }
    // y[i][...] = panels [from, to) of a matrix times the first n rows; or, for Stages, in two steps: first nothing changes but `held`
    void times(const uint8_t *p, int from, int to, int n, float *y, size_t ys) const { if (wide) wide_triples(p, from, to, all, n, y, ys); else triples(p, from, to, few, n, y, ys); }
    void work_out(const uint8_t *p, int from, int to, int n, Held &held, int apart = 0) const { wide_sums(p, from, to, all, n, held, apart); }
    void put_down(const Held &held, int n, float *y, size_t ys) const { wide_put(held, all, n, y, ys); }
    template <class Join> void put_joined(const Held &held, int n, float *y, size_t ys, Join &&join) const { wide_joined(held, all, n, y, ys, join); }
#elif defined APPLE_UNIT
    apple::Columns all;
    void make(Arena &a, int in, int rows, int few_rows) { if (apple::there()) all.make(a, in, rows); few.make(a, in, apple::there() ? few_rows : rows); }
    void open(int n, int most) { wide = n > most && apple::there(); }
    void put(int row, const float *x) { if (wide) all.put(row, x); else few.put(row, 0, x, few.in); }
    void times(const uint8_t *p, int from, int to, int n, float *y, size_t ys) const { if (wide) apple::triples(p, from, to, all, n, y, ys); else triples(p, from, to, few, n, y, ys); }
    void work_out(const uint8_t *p, int from, int to, int n, Held &held, int apart = 0) const { const int half = to - from, all = held.panels = apart ? 2 * half : half; times(p, from, to, n, held.y, all * 128); if (apart) times(p, from + apart, to + apart, n, held.y + half * 128, all * 128); }
    void put_down(const Held &held, int n, float *y, size_t ys) const { held.put(n, y, ys); }
    template <class Join> void put_joined(const Held &held, int n, float *y, size_t ys, Join &&join) const { held.join(n, y, ys, join); }
#else
    void make(Arena &a, int in, int rows, int) { few.make(a, in, rows); }
    void open(int, int) {}
    void put(int row, const float *x) { few.put(row, 0, x, few.in); }
    void times(const uint8_t *p, int from, int to, int n, float *y, size_t ys) const { triples(p, from, to, few, n, y, ys); }
    void work_out(const uint8_t *p, int from, int to, int n, Held &held, int apart = 0) const { const int half = to - from, all = held.panels = apart ? 2 * half : half; times(p, from, to, n, held.y, all * 128); if (apart) times(p, from + apart, to + apart, n, held.y + half * 128, all * 128); }
    void put_down(const Held &held, int n, float *y, size_t ys) const { held.put(n, y, ys); }
    template <class Join> void put_joined(const Held &held, int n, float *y, size_t ys, Join &&join) const { held.join(n, y, ys, join); }
#endif
};
