// Products with the experts' matrices: weights of three or five values, one scale for every 128 of them (layout.h).
#pragma once
#include "panels.h"
#include "../src/trits.h"

struct Coarse {                                                                   // inputs in 8 bits, each 128 of them with a scale: q [rows][in], s and sum [rows][in / 128]. even: one scale for the whole row
    int8_t *q; float *s; int32_t *sum; int in; bool even = false;
    void put(int row, const float *x) {
        int8_t *to = q + (size_t)row * in;
        if (even) {
            __m512 top = _mm512_setzero_ps(); for (int i = 0; i < in; i += 16) top = _mm512_max_ps(top, _mm512_abs_ps(_mm512_loadu_ps(x + i))); const float most = _mm512_reduce_max_ps(top); const __m512 k = _mm512_set1_ps(most > 0 ? 127 / most : 0);
            for (int i = 0; i < in; i += 16) _mm_storeu_si128((__m128i *)(to + i), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i), k)))); s[row * (in / 128)] = most / 127; return;
        }
        for (int g = 0; g < in / 128; g++, x += 128, to += 128) {
            __m512 top = _mm512_setzero_ps(); for (int i = 0; i < 128; i += 16) top = _mm512_max_ps(top, _mm512_abs_ps(_mm512_loadu_ps(x + i)));
            const float most = _mm512_reduce_max_ps(top); const __m512 k = _mm512_set1_ps(most > 0 ? 127 / most : 0); __m512i z = _mm512_setzero_si512();
            for (int i = 0; i < 128; i += 16) { const __m512i v = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i), k)); z = _mm512_add_epi32(z, v); _mm_storeu_si128((__m128i *)(to + i), _mm512_cvtepi32_epi8(v)); }
            s[row * (in / 128) + g] = most / 127; sum[row * (in / 128) + g] = _mm512_reduce_add_epi32(z);
        }
    }
};
struct Fives {                                                                    // the way back from seven bits to three weights of 0 to 4
    alignas(64) uint8_t t[128];                                                   // bits 0 to 2: a, 3 to 5: b, 6 and 7: the upper two bits of c
    Fives() { memset(t, 0, sizeof t); for (int a = 0; a < 5; a++) for (int b = 0; b < 5; b++) for (int c = 0; c < 5; c++) t[quint_code(a, b, c)] = a | b << 3 | (c >> 1) << 6; }
};
static const trits::Decoder TRITS;
static const Fives FIVES;
AI void unpack5(__m512i z, __m512i t0, __m512i t1, __m512i &a, __m512i &b, __m512i &c) {
    const __m512i t = _mm512_permutex2var_epi8(t0, z, t1); a = _mm512_and_si512(t, _mm512_set1_epi8(7));
    b = _mm512_gf2p8affine_epi64_epi8(t, _mm512_set1_epi64(0x0810200000000000ll), 0);                                                                                  // bits 3 to 5 to the bottom
    c = _mm512_ternarylogic_epi64(_mm512_gf2p8affine_epi64_epi8(t, _mm512_set1_epi64(0x8040800000000000ll), 1), z, _mm512_set1_epi8((char)0xFE), 0xE0);               // bits 6 and 7 to 1 and 2; bit 0: that of the code unless c is 4
}

// One panel, C positions: adds to y[i][rows].
#define EACH_ONE _Pragma("GCC unroll 4") for (int i = 0; i < C; i++)
template <int C> static __attribute__((noinline)) void few3(const uint8_t *p, int groups, const Coarse &x, const int *row, float *y, size_t ys) {
    const uint16_t *scale = (const uint16_t *)p; p += scales_of(THREE, x.in); const trits::Decoder &d = TRITS; const int8_t *q[C]; for (int i = 0; i < C; i++) q[i] = x.q + (size_t)row[i] * x.in;
    const __m512i a0 = d.a0, a1 = d.a1, b0 = d.b0, b1 = d.b1, high = d.high, c0 = d.cut[0], c1 = d.cut[1], c2 = d.cut[2], c3 = d.cut[3], c4 = d.cut[4];
    for (int g = 0; g < groups; g++, scale += 80) {
        __m512i s[C][5]; EACH_ONE for (__m512i &v : s[i]) v = _mm512_setzero_si512();
        for (int l = 0; l < 32; l++, p += 64) {
            fetch(p); const __m512i z = _mm512_load_si512(p), a = _mm512_permutex2var_epi8(a0, z, a1), b = _mm512_ternarylogic_epi64(_mm512_permutex2var_epi8(b0, z, b1), a, _mm512_gf2p8affine_epi64_epi8(z, high, 0), 0xF8);
            const __m512i w0 = _mm512_gf2p8affine_epi64_epi8(a, c0, 0), w1 = _mm512_gf2p8affine_epi64_epi8(a, c1, 0), w2 = _mm512_gf2p8affine_epi64_epi8(b, c2, 0), w3 = _mm512_gf2p8affine_epi64_epi8(b, c3, 0), w4 = _mm512_gf2p8affine_epi64_epi8(b, c4, 0);
            EACH_ONE { const __m512i u = _mm512_set1_epi32(*(const int32_t *)(q[i] + 4 * l)); VDOT(s[i][0], w0, u); VDOT(s[i][1], w1, u); VDOT(s[i][2], w2, u); VDOT(s[i][3], w3, u); VDOT(s[i][4], w4, u); }
        }
        EACH_ONE { const int at = row[i] * (x.in / 128) + g; const __m512i zero = _mm512_set1_epi32(x.sum[at]); const __m512 k = _mm512_set1_ps(x.s[at]); float *to = y + i * ys; for (int b = 0; b < 5; b++) _mm512_storeu_ps(to + 16 * b, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s[i][b], zero)), _mm512_mul_ps(half16(scale + 16 * b), k), _mm512_loadu_ps(to + 16 * b))); q[i] += 128; }
    }
}
template <int C> static __attribute__((noinline)) void few5(const uint8_t *p, int groups, const Coarse &x, const int *row, float *y, size_t ys) {
    const uint16_t *scale = (const uint16_t *)p; p += scales_of(QUINT, x.in); const int8_t *q[C]; for (int i = 0; i < C; i++) q[i] = x.q + (size_t)row[i] * x.in; const __m512i t0 = _mm512_load_si512(FIVES.t), t1 = _mm512_load_si512(FIVES.t + 64);
    for (int g = 0; g < groups; g++, scale += 48) {
        __m512i s[C][3]; EACH_ONE for (__m512i &v : s[i]) v = _mm512_setzero_si512(); int at4 = 0;
        const auto step = [&](__m512i z) __attribute__((always_inline)) { __m512i a, b, c; unpack5(z, t0, t1, a, b, c); EACH_ONE { const __m512i u = _mm512_set1_epi32(*(const int32_t *)(q[i] + at4)); VDOT(s[i][0], a, u); VDOT(s[i][1], b, u); VDOT(s[i][2], c, u); } at4 += 4; };
        for (int k = 0; k < 4; k++) {
            __m512i last = _mm512_setzero_si512();
#pragma GCC unroll 7
            for (int l = 0; l < 7; l++, p += 64) { fetch(p); const __m512i z = _mm512_load_si512(p); last = _mm512_ternarylogic_epi64(_mm512_srli_epi16(last, 1), z, _mm512_set1_epi8((char)0x80), 0xD8); step(z); }
            step(_mm512_srli_epi16(last, 1));
        }
        EACH_ONE { const int at = row[i] * (x.in / 128) + g; const __m512i zero = _mm512_set1_epi32(2 * x.sum[at]); const __m512 k = _mm512_set1_ps(x.s[at]); float *to = y + i * ys; for (int b = 0; b < 3; b++) _mm512_storeu_ps(to + 16 * b, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s[i][b], zero)), _mm512_mul_ps(half16(scale + 16 * b), k), _mm512_loadu_ps(to + 16 * b))); q[i] += 128; }
    }
}
#undef EACH_ONE
// One panel, c positions in rows that follow each other, on tiles. Reads whole groups of 16 rows of x.
template <int KIND> static void tiled(const uint8_t *p, int groups, const Coarse &x, int c, float *y, size_t ys) {
    enum { BANDS = KIND == THREE ? 5 : 3, ROWS = 16 * BANDS }; const uint16_t *scale = (const uint16_t *)p; p += scales_of(KIND, x.in); alignas(64) uint8_t w[BANDS][32][64]; alignas(64) int32_t z[4][16][16]; const int G = x.in / 128;
    const __m512i t0 = _mm512_load_si512(FIVES.t), t1 = _mm512_load_si512(FIVES.t + 64);
    for (int g = 0; g < groups; g++, scale += ROWS) {
        if (KIND == THREE) for (int l = 0; l < 32; l++, p += 64) { fetch(p); __m512i v[5]; TRITS(_mm512_load_si512(p), v); for (int b = 0; b < BANDS; b++) _mm512_store_si512(w[b][l], v[b]); }
        else for (int k = 0; k < 4; k++) {
            __m512i last = _mm512_setzero_si512(); const auto put = [&](__m512i v, int l) { __m512i a, b, c; unpack5(v, t0, t1, a, b, c); _mm512_store_si512(w[0][l], a); _mm512_store_si512(w[1][l], b); _mm512_store_si512(w[2][l], c); };
            for (int l = 0; l < 7; l++, p += 64) { fetch(p); const __m512i v = _mm512_load_si512(p); last = _mm512_ternarylogic_epi64(_mm512_srli_epi16(last, 1), v, _mm512_set1_epi8((char)0x80), 0xD8); put(v, 8 * k + l); }
            put(_mm512_srli_epi16(last, 1), 8 * k + 7);
        }
        BAR;
        for (int r = 0; r < c; r += 32) for (int b = 0; b < BANDS; b += 2) {
            const bool more = c - r > 16, two = b + 1 < BANDS; const int8_t *q = x.q + (size_t)r * x.in + 128 * g; tile_zero<0>(); tile_zero<1>(); tile_zero<2>(); tile_zero<3>();
            for (int k = 0; k < 2; k++) {
                tile_load<4>(q + 64 * k, x.in); tile_load<6>(w[b][16 * k], 64); tile_product<0, 4, 6>(); if (two) { tile_load<7>(w[b + 1][16 * k], 64); tile_product<1, 4, 7>(); } tile_free<4>();
                if (more) { tile_load<5>(q + (size_t)16 * x.in + 64 * k, x.in); tile_product<2, 5, 6>(); tile_free<6>(); if (two) { tile_product<3, 5, 7>(); tile_free<7>(); } tile_free<5>(); }
            }
            tile_out<0>(z[0]); if (two) tile_out<1>(z[1]); if (more) { tile_out<2>(z[2]); if (two) tile_out<3>(z[3]); }
            BAR; const __m512 k0 = half16(scale + 16 * b), k1 = two ? half16(scale + 16 * b + 16) : k0;
            for (int i = 0; i < std::min(32, c - r); i++) {
                const int at = (r + i) * G + g; const __m512i zero = _mm512_set1_epi32((KIND == THREE ? 1 : 2) * x.sum[at]); const __m512 k = _mm512_set1_ps(x.s[at]); float *to = y + (r + i) * ys + 16 * b;
                _mm512_storeu_ps(to, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_load_si512(z[i / 16 * 2][i % 16]), zero)), _mm512_mul_ps(k0, k), _mm512_loadu_ps(to)));
                if (two) _mm512_storeu_ps(to + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_load_si512(z[i / 16 * 2 + 1][i % 16]), zero)), _mm512_mul_ps(k1, k), _mm512_loadu_ps(to + 16)));
            }
            BAR;
        }
    }
}
// The same for the long passes in which a prompt is read: every row of x has one scale, so a sum needs only the scales of the weights on its way.
template <int KIND> static void tiled_even(const uint8_t *p, int groups, const Coarse &x, int c, float *y, size_t ys) {
    enum { BANDS = KIND == THREE ? 5 : 3, ROWS = 16 * BANDS }; const uint16_t *scale = (const uint16_t *)p; p += scales_of(KIND, x.in); alignas(64) int8_t w[BANDS][32][64]; alignas(64) int32_t z[4][16][16]; const int G = x.in / 128;
    static thread_local float *all = (float *)big((size_t)(NMAX + 32) * 5 * 64); memset(all, 0, (size_t)((c + 31) / 32 * 32) * BANDS * 64); const __m512i t0 = _mm512_load_si512(FIVES.t), t1 = _mm512_load_si512(FIVES.t + 64), one = _mm512_set1_epi8(KIND == THREE ? 1 : 2);
    for (int g = 0; g < groups; g++, scale += ROWS) {
        if (KIND == THREE) for (int l = 0; l < 32; l++, p += 64) { fetch(p); __m512i v[5]; TRITS(_mm512_load_si512(p), v); for (int b = 0; b < BANDS; b++) _mm512_store_si512(w[b][l], _mm512_sub_epi8(v[b], one)); }
        else for (int k = 0; k < 4; k++) {
            __m512i last = _mm512_setzero_si512(); const auto put = [&](__m512i v, int l) { __m512i a, b, c; unpack5(v, t0, t1, a, b, c); _mm512_store_si512(w[0][l], _mm512_sub_epi8(a, one)); _mm512_store_si512(w[1][l], _mm512_sub_epi8(b, one)); _mm512_store_si512(w[2][l], _mm512_sub_epi8(c, one)); };
            for (int l = 0; l < 7; l++, p += 64) { fetch(p); const __m512i v = _mm512_load_si512(p); last = _mm512_ternarylogic_epi64(_mm512_srli_epi16(last, 1), v, _mm512_set1_epi8((char)0x80), 0xD8); put(v, 8 * k + l); }
            put(_mm512_srli_epi16(last, 1), 8 * k + 7);
        }
        BAR;
        for (int b = 0; b < BANDS; b += 2) {
            const bool two = b + 1 < BANDS; const __m512 k0 = half16(scale + 16 * b), k1 = two ? half16(scale + 16 * b + 16) : k0; tile_load<4>(w[b][0], 64); tile_load<5>(w[b][16], 64); if (two) { tile_load<6>(w[b + 1][0], 64); }
            for (int r = 0; r < c; r += 16) {
                const int8_t *q = x.q + (size_t)r * x.in + 128 * g; tile_zero<0>(); tile_load<2>(q, x.in); tile_signed<0, 2, 4>(); tile_load<3>(q + 64, x.in); tile_signed<0, 3, 5>();
                if (two) { tile_zero<1>(); tile_signed<1, 2, 6>(); tile_free<2>(); tile_load<7>(w[b + 1][16], 64); tile_signed<1, 3, 7>(); tile_free<3>(); tile_free<7>(); tile_out<1>(z[1]); } tile_out<0>(z[0]); BAR;
                float *f0 = all + (size_t)(r * BANDS + 16 * b) * 16, *f1 = f0 + 256;
                for (int i = 0; i < 16; i++) { _mm512_store_ps(f0 + 16 * i, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(z[0][i])), k0, _mm512_load_ps(f0 + 16 * i))); if (two) _mm512_store_ps(f1 + 16 * i, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(z[1][i])), k1, _mm512_load_ps(f1 + 16 * i))); }
                BAR;
            }
        }
    }
    for (int r = 0; r < c; r++) { const __m512 k = _mm512_set1_ps(x.s[r * G]); for (int b = 0; b < BANDS; b++) _mm512_storeu_ps(y + r * ys + 16 * b, _mm512_mul_ps(k, _mm512_load_ps(all + ((size_t)(r / 16 * 16) * BANDS + 16 * b + r % 16) * 16))); }
}
enum { SINGLE = 4 };                                                              // up to so many positions of an expert are taken from any rows, more must follow each other
// y[i][...] = panels [from, to) of a matrix times the c rows of x that `row` names; they follow each other where there are more than SINGLE. y: whole panels.
static void expert(int kind, const uint8_t *p, int from, int to, const Coarse &x, const int *row, int c, float *y, size_t ys) {
    typedef void (*Few)(const uint8_t *, int, const Coarse &, const int *, float *, size_t); static const Few three[] = {few3<1>, few3<2>, few3<3>, few3<4>}, five[] = {few5<1>, few5<2>, few5<3>, few5<4>};
    const size_t step = panel_of(kind, x.in); const int R = rows_of(kind), groups = x.in / 128; for (int i = 0; i < c; i++) memset(y + i * ys, 0, (size_t)(to - from) * R * 4);
    for (int q = from; q < to; q++) { const uint8_t *w = p + q * step; float *o = y + (size_t)(q - from) * R; if (x.even) kind == THREE ? tiled_even<THREE>(w, groups, x, c, o, ys) : tiled_even<QUINT>(w, groups, x, c, o, ys); else if (c <= SINGLE) (kind == THREE ? three : five)[c - 1](w, groups, x, row, o, ys); else kind == THREE ? tiled<THREE>(w, groups, x, c, o, ys) : tiled<QUINT>(w, groups, x, c, o, ys); }
}
// 4 tanh(g / 4) sigmoid(g) 25 tanh(u / 25)
AI __m512 gate(__m512 g, __m512 u) {
    const auto in = [](__m512 x, float m) { return _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-m)), _mm512_set1_ps(m)); }; const __m512 one = _mm512_set1_ps(1), e = exp512(_mm512_mul_ps(in(g, 40), _mm512_set1_ps(.5f))), f = exp512(_mm512_mul_ps(in(u, 200), _mm512_set1_ps(.08f))), e2 = _mm512_mul_ps(e, e);
    return _mm512_div_ps(_mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(e, one), e2), _mm512_sub_ps(f, one)), _mm512_set1_ps(100)), _mm512_mul_ps(_mm512_mul_ps(_mm512_add_ps(e, one), _mm512_add_ps(e2, one)), _mm512_add_ps(f, one)));
}
