// The keys and values of a layer visit in 8 bits, and attention over them.
//
// Every key and every value has a scale of its own. 64 slots make a unit: HD / 16 tiles of keys, as many of values. Scores are whole numbers that become
// floats; weights are whole numbers of 16 bits, relative to the largest weight of a block of 512 slots, in two planes of bytes. A layer with a window keeps its
// slots in a ring.
#pragma once
#include "common.h"

enum { UNIT = 128 * HD, SPAN = 8, RING = 2 * NMAX };                                  // bytes of a unit; units of a block; slots of a layer with a window
struct KV {                                                                       // one key head: slots [ring]
    int8_t *units = 0; float *ks = 0, *vs = 0; int ring = 0;                       // ks, vs: scales of keys and values
    void make(Arena &a, int slots) { ring = (slots + 63) / 64 * 64; units = (int8_t *)big((size_t)ring / 64 * UNIT); ks = a.take<float>(ring); vs = a.take<float>(ring); }
    // where a number is in its unit. Keys: tiles of 16 slots x 64 dimensions; values: tiles of 64 slots x 16 dimensions, the slots in the order in which weights leave the registers
    void put(int pos, const float *k, const float *v) {
        const int s = pos % ring, j = s % 64; int8_t *u = units + (size_t)(s / 64) * UNIT; const auto top = [](const float *x) { __m512 m = _mm512_setzero_ps(); for (int i = 0; i < HD; i += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(x + i))); return std::max(_mm512_reduce_max_ps(m), 1e-9f) / 127; };
        ks[s] = top(k), vs[s] = top(v); const __m512 a = _mm512_set1_ps(1 / ks[s]), b = _mm512_set1_ps(1 / vs[s]); int8_t *to = u + j / 16 * (16 * HD) + j % 16 * 4, *at = u + UNIT / 2 + (j / 4 % 4 * 4 + j / 16) * 64;
        for (int i = 0; i < HD; i += 16) {
            alignas(16) int32_t x[4]; _mm_store_si128((__m128i *)x, _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(k + i), a)))); for (int c = 0; c < 4; c++) memcpy(to + i / 64 * 1024 + (i % 64 / 4 + c) * 64, x + c, 4);
            _mm512_mask_storeu_epi8(at + i / 16 * 1024, 0x1111111111111111ull << j % 4, _mm512_slli_epi32(_mm512_and_si512(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(v + i), b)), _mm512_set1_epi32(255)), 8 * (j % 4)));
        }
    }
};
static_assert(HD == 128 || HD == 256, "head size"); constexpr float LOG2E = 1.44269504f, SCORE = LOG2E / (HD == 128 ? 11.3137085f : 16);                 // scores count in powers of two: log2(e) / sqrt(HD)
struct Query { int pos; float sink; alignas(64) float near[64 + WINDOW + 64]; };  // near[64 + k]: what is added to the score of position pos - WINDOW + 1 + k; both already in powers of two
struct Batch { alignas(64) int8_t q[HD / 64][16][64]; float scale[16], ref[16], total[16]; int start[16]; const Query *query; const float *from; float *out; int nq, lo, last; };      // up to 16 queries on their way through the blocks; start: their first slot; ref: the largest score so far; total: the sum of the weights, relative to it
struct Room { alignas(64) int32_t x[SPAN][4][16][16]; alignas(64) float y[16][SPAN * 64]; alignas(64) uint8_t w[2][SPAN][16][64]; alignas(64) int32_t sum[HD / 16][2][16][16]; Query query[16]; Batch one; };

// nq (at most 16) queries q [nq][HD] over the last `window` slots up to their own; units: over all slots of the units in which those are. out: [nq][HD].
static void begin(Batch &B, const Query *query, const float *q, int nq, int window, float *out, bool units = false) {
    memset(B.q, 0, sizeof B.q); memset(out, 0, (size_t)nq * HD * 4); int lo = 1 << 30, hi = 0; B.query = query, B.from = q, B.out = out, B.nq = nq;
    for (int r = 0; r < nq; r++) {
        __m512 m = _mm512_setzero_ps(); for (int i = 0; i < HD; i += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(q + r * HD + i))); const float top = std::max(_mm512_reduce_max_ps(m), 1e-9f) / 127; B.scale[r] = top * SCORE; const __m512 k = _mm512_set1_ps(1 / top);
        for (int i = 0; i < HD; i += 16) _mm_store_si128((__m128i *)(B.q[i / 64][r] + i % 64), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(q + r * HD + i), k))));
        const int p = query[r].pos; B.start[r] = std::max(0, p - window + 1) & (units ? -64 : -1), lo = std::min(lo, B.start[r]), hi = std::max(hi, p); B.ref[r] = -1e30f, B.total[r] = 0;
    }
    B.lo = lo / 64, B.last = hi / 64;
}
static void finish(Batch &B) { for (int r = 0; r < B.nq; r++) { float *o = B.out + r * HD; const __m512 k = _mm512_set1_ps(1 / (B.total[r] + two_to(B.query[r].sink - B.ref[r]))); for (int i = 0; i < HD; i += 16) _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_loadu_ps(o + i), k)); } }
AI void ahead(const void *p, int lines) { for (int l = 0; l < lines; l++) _mm_prefetch((const char *)p + 64 * l, _MM_HINT_T1); }

// Some of up to SPAN units in a row, the first of which is unit `first` of the context. For each: its keys and values, its scales, and in mask[r] the units
// that query r looks at. The values of a unit are fetched while its keys are worked on.
struct Units { const int8_t *at[SPAN]; const float *ks[SPAN], *vs[SPAN]; bool fetch; };
static void exact(Room &R, const Units &U, Batch &B, int first, const uint8_t *mask) {
    const int nq = B.nq; int any = 0; for (int r = 0; r < nq; r++) any |= mask[r]; if (!any) return; tile_rows(nq, nq);
    if (HD == 128) { _tile_loadd(4, B.q[0], 64); _tile_loadd(5, B.q[1], 64); }
    for (int left = any; left;) {
        const int u = 31 - __builtin_clz(left); left &= ~(1 << u); const int8_t *k = U.at[u]; if (U.fetch) { ahead(k + UNIT / 2, HD); if (left) ahead(U.at[31 - __builtin_clz(left)], HD); } BAR;
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int d = 0; d < HD / 64; d += 2, k += 2048) {
            enum { S = 16 * HD }; if (HD > 128) { _tile_loadd(4, B.q[d], 64); _tile_loadd(5, B.q[d + 1], 64); }
            _tile_loadd(6, k, 64); _tile_dpbssd(0, 4, 6); _tile_loadd(7, k + S, 64); _tile_dpbssd(1, 4, 7); _tile_loadd(6, k + 2 * S, 64); _tile_dpbssd(2, 4, 6); _tile_loadd(7, k + 3 * S, 64); _tile_dpbssd(3, 4, 7); k += 1024;
            _tile_loadd(6, k, 64); _tile_dpbssd(0, 5, 6); _tile_loadd(7, k + S, 64); _tile_dpbssd(1, 5, 7); _tile_loadd(6, k + 2 * S, 64); _tile_dpbssd(2, 5, 6); _tile_loadd(7, k + 3 * S, 64); _tile_dpbssd(3, 5, 7); k -= 1024;
        }
        _tile_stored(0, R.x[u][0], 64); _tile_stored(1, R.x[u][1], 64); _tile_stored(2, R.x[u][2], 64); _tile_stored(3, R.x[u][3], 64);
    }
    BAR; const __m512 none = _mm512_set1_ps(-1e30f); float part[16], tall[16];     // tall: the largest scale of a value among the slots that the query sees; only those, or guesses would change the rounding of the words before them
    for (int r = 0; r < nq; r++) for (int left = any & ~mask[r]; left; left &= left - 1) { const int u = __builtin_ctz(left); _mm512_store_si512(R.w[0][u][r], _mm512_setzero_si512()); _mm512_store_si512(R.w[1][u][r], _mm512_setzero_si512()); }
    for (int r = 0; r < nq; r++) {
        const Query &Q = B.query[r]; const int from = B.start[r], base = Q.pos - WINDOW + 1; float m = -1e30f; const __m512 k = _mm512_set1_ps(B.scale[r]); __m512 v = _mm512_setzero_ps(); part[r] = 0; if (!mask[r]) continue;
        for (int left = mask[r]; left; left &= left - 1) {
            const int u = __builtin_ctz(left), p0 = (first + u) * 64; float *to = R.y[r] + 64 * u; __m512 y[4]; for (int s = 0; s < 4; s++) y[s] = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(R.x[u][s][r])), k), _mm512_loadu_ps(U.ks[u] + 16 * s));
            const bool near = p0 + 63 >= base || p0 < from; if (!near) for (int s = 0; s < 4; s++) v = _mm512_max_ps(v, _mm512_loadu_ps(U.vs[u] + 16 * s));
            else for (int s = 0; s < 4; s++) {       // near the query: its distances count, and not all slots do
                const int p = p0 + 16 * s, a = p - base; if (a > -16 && a < WINDOW) y[s] = _mm512_add_ps(y[s], _mm512_loadu_ps(Q.near + 64 + a));
                const int i = std::max(0, std::min(16, from - p)), j = std::max(0, std::min(16, Q.pos + 1 - p)); const __mmask16 seen = (1u << j) - 1 & ~((1u << i) - 1); y[s] = _mm512_mask_mov_ps(none, seen, y[s]); v = _mm512_mask_max_ps(v, seen, v, _mm512_loadu_ps(U.vs[u] + 16 * s));
            }
            for (int s = 0; s < 4; s++) _mm512_store_ps(to + 16 * s, y[s]); m = std::max(m, _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(y[0], y[1]), _mm512_max_ps(y[2], y[3]))));
        }
        float *o = B.out + r * HD, &ref = B.ref[r], &total = B.total[r];
        if (m > ref) { if (total > 0) { const float f = two_to(ref - m); total *= f; for (int i = 0; i < HD; i += 16) _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_loadu_ps(o + i), _mm512_set1_ps(f))); } ref = m; }
        part[r] = two_to(m - ref); tall[r] = _mm512_reduce_max_ps(v) * 1.000001f; __m512 sum = _mm512_setzero_ps(); const __m512 z = _mm512_set1_ps(m), full = _mm512_set1_ps(65535 / tall[r]); const __m512i low = _mm512_set1_epi16(255);
        for (int left = mask[r]; left; left &= left - 1) {
            const int u = __builtin_ctz(left); __m512i i[4];
            for (int s = 0; s < 4; s++) { const __m512 e = power2(_mm512_sub_ps(_mm512_load_ps(R.y[r] + 64 * u + 16 * s), z)); sum = _mm512_add_ps(sum, e); i[s] = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_mul_ps(e, full), _mm512_loadu_ps(U.vs[u] + 16 * s))); }
            const __m512i a = _mm512_packus_epi32(i[0], i[1]), b = _mm512_packus_epi32(i[2], i[3]); _mm512_store_si512(R.w[0][u][r], _mm512_packus_epi16(_mm512_and_si512(a, low), _mm512_and_si512(b, low))); _mm512_store_si512(R.w[1][u][r], _mm512_packus_epi16(_mm512_srli_epi16(a, 8), _mm512_srli_epi16(b, 8)));
        }
        total += part[r] * _mm512_reduce_add_ps(sum);
    }
    BAR;
    for (int d = 0; d < HD / 16; d += 2) {
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int left = any; left; left &= left - 1) { const int u = __builtin_ctz(left); const int8_t *v = U.at[u] + UNIT / 2 + d * 1024; _tile_loadd(4, R.w[0][u], 64); _tile_loadd(6, v, 64); _tile_dpbusd(0, 4, 6); _tile_loadd(7, v + 1024, 64); _tile_dpbusd(1, 4, 7); _tile_loadd(5, R.w[1][u], 64); _tile_dpbusd(2, 5, 6); _tile_dpbusd(3, 5, 7); }
        _tile_stored(0, R.sum[d][0], 64); _tile_stored(1, R.sum[d + 1][0], 64); _tile_stored(2, R.sum[d][1], 64); _tile_stored(3, R.sum[d + 1][1], 64);
    }
    BAR; tile_rows(16, 16);
    for (int r = 0; r < nq; r++) if (mask[r]) { const __m512 f = _mm512_set1_ps(part[r] * tall[r] / 65535); for (int d = 0; d < HD / 16; d++) { float *o = B.out + r * HD + 16 * d; _mm512_storeu_ps(o, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_load_si512(R.sum[d][0][r]), _mm512_slli_epi32(_mm512_load_si512(R.sum[d][1][r]), 8))), f, _mm512_loadu_ps(o))); } }
}
// Many batches that are begun, over the slots of a ring. The blocks go from the newest to the oldest, with borders at multiples of SPAN: so a query's result
// does not depend on the others.
static void sweep(Room &R, const KV &c, Batch *b, int count) {
    int lo = 1 << 30, last = 0; for (int i = 0; i < count; i++) lo = std::min(lo, b[i].lo), last = std::max(last, b[i].last); const int units = c.ring / 64;
    for (int from = last / SPAN * SPAN; from + SPAN > lo; from -= SPAN) {
        Units U; U.fetch = true; for (int u = 0; u < SPAN; u++) { const int s = (std::max(from + u, 0)) % units; U.at[u] = c.units + (size_t)s * UNIT, U.ks[u] = c.ks + s * 64, U.vs[u] = c.vs + s * 64; }
        for (int i = 0; i < count; i++) { uint8_t mask[16]; const Batch &B = b[i]; for (int r = 0; r < B.nq; r++) { const int a = B.start[r] / 64 - from, z = B.query[r].pos / 64 - from; mask[r] = z < 0 || a >= SPAN ? 0 : (uint8_t)((2 << std::min(z, SPAN - 1)) - (1 << std::max(a, 0))); } exact(R, U, b[i], from, mask); U.fetch = false; }
    }
}
static void attend(Room &R, const KV &c, Batch *b, int count) { sweep(R, c, b, count); for (int i = 0; i < count; i++) finish(b[i]); }
static void attend(Room &R, const KV &c, const float *q, int nq, int window, float *out) { begin(R.one, R.query, q, nq, window, out); attend(R, c, &R.one, 1); }
