// Attention over the whole of a long context.
//
// After 128K tokens about half of a query's weight lies on the last thousand tokens, and the other half is spread thinly over nearly all the others. None of
// those can be left out, but none of them has to be known well either. So the layers that see everything keep the keys and values of all slots in two halves
// of 4 bits, and besides them the newest ones in 8 bits (attend.h). A query reads the upper halves of all older slots. That gives each score with an error of
// half a nat or so, and the errors of many slots cancel. The few slots that weigh more than 2^-CEILING of what the query has seen so far are heavy: for those
// the lower halves are read too, and they are computed on their own.
//
// The first step works on whole numbers of 16 and 8 bits only: a score becomes the place in a table of powers of two, ten an octave, that holds the weight in 8
// bits, rounded up or down by one of 16 offsets in turn, so that weights far below one count correctly on average. A query's result does not depend on the
// other queries of a batch.
#pragma once
#include "attend.h"

enum { HALF = HD * 32, STEPS = 10, INVERSE = 35, RECENT = WINDOW + NMAX + SPAN * 64, STRIDE = 4 };         // bytes of the upper halves of a unit's keys, or values; table steps in an octave; `inverse` of a value of the usual scale; slots kept in 8 bits besides; blocks after which the heavy slots are computed
constexpr float CEILING = 8; constexpr bool TWICE = HD > 128;                      // TWICE: a step of a score may be worth up to two steps of the table, not just one
struct Far {                                                                       // one key head
    static constexpr float RANGE = 119.9f; float key = 0, value = 0;                                                        // numbers are whole ones up to 119: 16 times -7 to 7, and -8 to 7. Largest scale of a key, usual scale of a value
    // For the first step, in the order in which slots leave the registers: the scales of the keys' upper halves, in units of key / 32768; what the scale of a value's upper half adds to the place in the table; the inverse of that scale.
    // A scale makes the upper half as long as the number itself in that number's own direction. So its error is at a right angle to it, and has no mean.
    struct alignas(64) Side { int16_t k[64], v[64]; uint8_t inverse[64]; };
    uint8_t *high = 0, *low = 0; float *ks = 0, *vs = 0; Side *side = 0; int slots = 0;                                      // high: [unit][keys, values][HALF], low: [slot][keys, values][HD / 2]
    void make(Arena &a, int n, float largest_key = 22.627417f, float usual_value = .03f) { key = largest_key / RANGE, value = usual_value; slots = (n + 511) / 512 * 512; high = (uint8_t *)big((size_t)slots / 64 * 2 * HALF); low = (uint8_t *)big((size_t)slots * HD); ks = a.take<float>(slots); vs = a.take<float>(slots); side = a.take<Side>(slots / 64); }
    // A byte holds two numbers, one of each half of the dimensions; that of the first half has the lower four bits. Only the values of high are packed as a sum: the number of the first half plus 16 times the other one. So such a byte can take part in a
    // product as it is, as 16 times the number of the second half, if what the first one adds is taken off again, and only the first ones have to be unpacked. high lies as the tile products want it.
    static size_t keys(int unit) { return (size_t)unit * 2 * HALF; }
    static size_t values(int unit) { return (size_t)unit * 2 * HALF + HALF; }
    void put(int s, const float *k, const float *v) {
        const int j = s % 64, at = j % 32 / 16 * 4 + j % 4 + j % 16 / 4 * 8 + j / 32 * 32; uint8_t *h = high + keys(s / 64), *o = high + values(s / 64) + (j / 4 % 4 * 4 + j / 16) * 64, *l = low + (size_t)s * HD; Side &S = side[s / 64];
        const auto top = [](const float *x) { __m512 m = _mm512_setzero_ps(); for (int i = 0; i < HD; i += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(x + i))); return std::max(_mm512_reduce_max_ps(m), 1e-9f) / RANGE; };
        const float a = ks[s] = top(k), b = vs[s] = top(v);
        const auto halves = [](const float *x, float scale, __m512i &h, __m512i &l) { const __m512 y = _mm512_mul_ps(_mm512_loadu_ps(x), _mm512_set1_ps(1 / scale)); h = _mm512_cvtps_epi32(_mm512_mul_ps(y, _mm512_set1_ps(.0625f))); l = _mm512_min_epi32(_mm512_cvtps_epi32(_mm512_fnmadd_ps(_mm512_cvtepi32_ps(h), _mm512_set1_ps(16), y)), _mm512_set1_epi32(7)); };
        const auto upper = [](const float *x, float scale) { __m512 xx = _mm512_setzero_ps(), xh = xx; for (int i = 0; i < HD; i += 16) { const __m512 y = _mm512_loadu_ps(x + i), h = _mm512_roundscale_ps(_mm512_mul_ps(y, _mm512_set1_ps(.0625f / scale)), 8); xx = _mm512_fmadd_ps(y, y, xx), xh = _mm512_fmadd_ps(y, h, xh); }
            return (_mm512_reduce_add_ps(xx) + 1e-20f) / (_mm512_reduce_add_ps(xh) + 1e-20f) / 16; };
        const float x = upper(k, a) / key, y = std::min(value * (10 / 3.f), std::max(upper(v, b), value * INVERSE / 126)); S.k[at] = (int16_t)std::min(32767.f, roundf(x * 32768));
        S.v[at] = (int16_t)roundf(-STEPS * same::log2(y / value)); S.inverse[j % 16 / 4 * 16 + j / 16 * 4 + j % 4] = (uint8_t)roundf(INVERSE * value / y);
        const __m512i four = _mm512_set1_epi32(15); const auto join = [&](__m512i x, __m512i y) { return _mm512_or_si512(_mm512_and_si512(x, four), _mm512_slli_epi32(_mm512_and_si512(y, four), 4)); }; const auto sum = [](__m512i x, __m512i y) { return _mm512_and_si512(_mm512_add_epi32(x, _mm512_slli_epi32(y, 4)), _mm512_set1_epi32(255)); }; __m512i h0, l0, h1, l1;
        for (int i = 0; i < HD / 2; i += 16) {
            halves(k + i, a, h0, l0); halves(k + HD / 2 + i, a, h1, l1); alignas(16) int32_t p[4]; _mm_store_si128((__m128i *)p, _mm512_cvtepi32_epi8(join(h0, h1))); _mm_storeu_si128((__m128i *)(l + i), _mm512_cvtepi32_epi8(join(l0, l1)));
            for (int c = 0; c < 4; c++) memcpy(h + j / 16 * (HALF / 4) + (i / 4 + c) * 64 + j % 16 * 4, p + c, 4);
            halves(v + i, b, h0, l0); halves(v + HD / 2 + i, b, h1, l1); _mm_storeu_si128((__m128i *)(l + HD / 2 + i), _mm512_cvtepi32_epi8(join(l0, l1)));
            _mm512_mask_storeu_epi8(o + i / 16 * 1024, 0x1111111111111111ull << j % 4, _mm512_slli_epi32(sum(h0, h1), 8 * (j % 4)));
        }
    }
};
struct Heavy { int slot, x; };                                                    // x: the product of the query with the upper half of the key
struct FarBatch {                                                                  // what up to 16 queries need besides Batch. unit: what a step of a score is worth; sink: its weight and what else is not in the total, relative to ref; ceiling: what a slot may weigh in a block without being heavy, as a power of two; top: the same in steps of a score; share: what a weight of 255 is worth; take: the units of the block that a query sees
    alignas(64) int8_t q[HD / 64][16][64]; alignas(64) uint8_t w[SPAN][16][64]; float scale[16], unit[16], sink[16], ceiling[16], share[16]; int16_t slope[16], top[16]; int sum[16], take[16], n[16]; Heavy heavy[16][STRIDE * SPAN * 64];
};
struct FarRoom {
    alignas(64) int8_t k[16384], v[SPAN * 4096]; alignas(64) int32_t x[2][4][16][16], sum[4][16][16]; alignas(64) int16_t first[2][16][32]; alignas(64) uint8_t table[16][128];
    FarRoom() { for (int k = 0; k < 16; k++) for (int i = 0; i < 128; i++) table[k][i] = i == 127 ? 0 : (uint8_t)std::min(255., floor(255 * exp2(-i / (double)STEPS) + (k + .5) / 16)); }
};
struct Fetch { const char *p[2]; int at, end[2]; void more(int n) { for (; n > 0 && at < end[0] + end[1]; n--, at++) _mm_prefetch(at < end[0] ? p[0] + 64 * at : p[1] + 64 * (at - end[0]), _MM_HINT_T1); } };

// eight bits in, eight bits out: bit i of the result is bit from[i] of the input
constexpr uint64_t choice(std::initializer_list<int> from) { uint64_t m = 0; int i = 0; for (int f : from) m |= (1ull << f) << 8 * (7 - i++); return m; }
constexpr uint64_t LOWER = choice({0, 1, 2, 3, 3, 3, 3, 3}), UPPER = choice({4, 5, 6, 7, 7, 7, 7, 7});                      // four bits as a number from -8 to 7
#ifdef __AVX512F__
AI __m512i raise(__m512i z) { return _mm512_gf2p8affine_epi64_epi8(z, _mm512_set1_epi64(0x01020408), 0); }              // 16 times the number in the lower four bits
AI __m512i four(__m512i z, uint64_t which) { return _mm512_gf2p8affine_epi64_epi8(z, _mm512_set1_epi64((long long)which), 0); }
AI __m512i weights(__m512i at, __m512i t0, __m512i t1) { return _mm512_maskz_permutex2var_epi8(~_mm512_movepi8_mask(at), t0, at, t1); }      // from the table at the places `at`, 0 for places below 0
#else
AI __m512i raise(__m512i z) { return _mm512_and_si512(_mm512_slli_epi16(z, 4), _mm512_set1_epi8((char)0xF0)); }
AI __m512i four(__m512i z, uint64_t which) { const __m512i eight = _mm512_set1_epi8(8); return _mm512_sub_epi8(_mm512_xor_si512(_mm512_and_si512(which == LOWER ? z : _mm512_srli_epi16(z, 4), _mm512_set1_epi8(15)), eight), eight); }
AI __m512i weights(__m512i at, __m512i t0, __m512i t1) { return VECTORS::choose(at, t0, t1); }
#endif

static void begin(FarBatch &F, const Batch &B, const Far &c, const float *before) {
    memset(F.q, 0, sizeof F.q);
    for (int r = 0; r < B.nq; r++) {
        const float *q = B.from + r * HD, norm = sqrtf(squares(q, HD)), scale = F.scale[r] = std::max(std::max(B.scale[r] / SCORE, norm / (HD == 128 ? 386 : 273)), .008f); const __m512 k = _mm512_set1_ps(1 / scale); __m512i s = _mm512_setzero_si512();       // no score can leave the 16 bits
        for (int i = 0; i < HD; i += 16) { const __m512i x = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(q + i), k)); s = _mm512_add_epi32(s, x); _mm_store_si128((__m128i *)(F.q[i / 64][r] + i % 64), _mm512_cvtsepi32_epi8(x)); }
        F.sum[r] = _mm512_reduce_add_epi32(s); F.unit[r] = 16 * scale * SCORE * c.key; F.slope[r] = (int16_t)std::min(32767.f, roundf(F.unit[r] * STEPS * (TWICE ? 16384 : 32768))); F.n[r] = 0; F.sink[r] = same::exp2(B.query[r].sink - B.ref[r]) + (before ? before[r] : 0);
    }
}
// The heavy slots found so far.
static void heavy(const Far &c, Batch &B, FarBatch &F) {
    for (int r = 0; r < B.nq; r++) {
        const int n = F.n[r]; if (!n) continue; alignas(64) float y[STRIDE * SPAN * 64 + 16]; float *o = B.out + r * HD, &ref = B.ref[r], &total = B.total[r]; const Heavy *h = F.heavy[r]; F.n[r] = 0;
        const __m512i low = _mm512_set1_epi8(15), eight = _mm512_set1_epi8(8); const float k = F.scale[r] * SCORE; float m = -1e30f; __m512 s[HD / 16];
        for (int i = 0; i < n; i++) {                                              // the lower halves as 0 to 15, less eight times the sum of the query's numbers
            __m512i x = _mm512_setzero_si512(); for (int d = 0; d < HD / 128; d++) { const __m512i z = _mm512_loadu_si512(c.low + (size_t)h[i].slot * HD + 64 * d); x = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(x, _mm512_xor_si512(_mm512_and_si512(z, low), eight), _mm512_load_si512(F.q[d][r])), _mm512_xor_si512(_mm512_and_si512(_mm512_srli_epi16(z, 4), low), eight), _mm512_load_si512(F.q[HD / 128 + d][r])); }
            y[i] = (16 * h[i].x + _mm512_reduce_add_epi32(x) - 8 * F.sum[r]) * k * c.ks[h[i].slot]; m = std::max(m, y[i]);
        }
        if (m > ref) { const float f = same::exp2(ref - m); total *= f; for (int i = 0; i < HD; i += 16) _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_loadu_ps(o + i), _mm512_set1_ps(f))); ref = m; F.sink[r] *= f; }
        for (int i = 0; i < n; i += 16) { const __m512 e = _mm512_maskz_mov_ps((__mmask16)(n - i >= 16 ? 0xFFFF : (1 << (n - i)) - 1), power2(_mm512_sub_ps(_mm512_load_ps(y + i), _mm512_set1_ps(ref)))); _mm512_store_ps(y + i, e); total += _mm512_reduce_add_ps(e); }
        for (int d = 0; d < HD / 16; d++) s[d] = _mm512_loadu_ps(o + 16 * d);
        for (int i = 0; i < n; i++) {
            const int slot = h[i].slot, j = slot % 64; const uint8_t *v = c.high + Far::values(slot / 64) + (j / 4 % 4 * 4 + j / 16) * 64, *l = c.low + (size_t)slot * HD + HD / 2; const __m512 e = _mm512_set1_ps(y[i] * c.vs[slot]); const __m128i up = _mm_cvtsi32_si128(24 - 8 * (j % 4));
            for (int d = 0; d < HD / 32; d++) {
                const __m512i z = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(l + 16 * d))), y = _mm512_srai_epi32(_mm512_sll_epi32(_mm512_load_si512(v + d * 1024), up), 24);
                const __m512i x0 = _mm512_add_epi32(_mm512_srai_epi32(_mm512_slli_epi32(y, 28), 24), _mm512_srai_epi32(_mm512_slli_epi32(z, 28), 28)), x1 = _mm512_add_epi32(_mm512_and_si512(_mm512_add_epi32(y, _mm512_set1_epi32(8)), _mm512_set1_epi32(-16)), _mm512_srai_epi32(_mm512_slli_epi32(z, 24), 28));
                s[d] = _mm512_fmadd_ps(e, _mm512_cvtepi32_ps(x0), s[d]), s[HD / 32 + d] = _mm512_fmadd_ps(e, _mm512_cvtepi32_ps(x1), s[HD / 32 + d]);
            }
        }
        for (int d = 0; d < HD / 16; d++) _mm512_storeu_ps(o + 16 * d, s[d]);
    }
}
#define STEP(C, A, B, p, KIND) tile_load<B>(p, 64); tile_##KIND<C, A, B>()
#define FOUR(A, a, p0, p1, p2, p3, KIND) tile_load<A>(a, 64); STEP(0, A, 6, p0, KIND); tile_free<6>(); STEP(1, A, 7, p1, KIND); tile_free<7>(); STEP(2, A, 6, p2, KIND); tile_free<6>(); STEP(3, A, 7, p3, KIND); tile_free<7>(); tile_free<A>()
#define PAIR(a, b, p0, p1, KIND) tile_stream<4>(a); STEP(0, 4, 6, p0, KIND); STEP(1, 4, 7, p1, KIND); tile_free<4>(); tile_stream<5>(b); tile_##KIND<2, 5, 6>(); tile_free<6>(); tile_##KIND<3, 5, 7>(); tile_free<7>(); tile_free<5>()
#define ZERO BAR; tile_zero<0>(); tile_zero<1>(); tile_zero<2>(); tile_zero<3>()
#define STORE(a, b, c, d) BAR; tile_out<0>(a); tile_out<1>(b); tile_out<2>(c); tile_out<3>(d); BAR
enum { BLOCK = SPAN * 2 * HALF, SIDES = SPAN * sizeof(Far::Side), WIDE = HD / 128, TILE = 1024 };      // WIDE: tiles of keys for half of the dimensions of 16 slots; TILE: bytes of a tile
AI const uint8_t *key_tile(const Far &c, int unit, int tile) { return c.high + Far::keys(unit) + tile * TILE; }            // tile 16 slots x WIDE: dimensions 64 (tile % WIDE) and the 63 after it, with those HD / 2 further
AI const uint8_t *value_tile(const Far &c, int unit, int tile) { return c.high + Far::values(unit) + tile * TILE; }        // dimensions 16 tile and the 15 after it, with those HD / 2 further
AI void open_keys(const uint8_t *p, int8_t *lower, int8_t *upper) { for (int l = 0; l < TILE; l += 64) { const __m512i z = _mm512_load_si512(p + l); _mm512_store_si512(lower + l, four(z, LOWER)), _mm512_store_si512(upper + l, four(z, UPPER)); } }
// Some scores of query r with the slots of a unit, as places in the table; then the weights at these places.
AI __m512i places(__m512i x0, __m512i x1, __m512i top, __m512i slope, __m512i k, __m512i v) { __m512i y = _mm512_subs_epi16(top, _mm512_mulhrs_epi16(_mm512_packs_epi32(x0, x1), k)); if (TWICE) y = _mm512_adds_epi16(y, y); return _mm512_adds_epi16(_mm512_mulhrs_epi16(y, slope), v); }
AI void weigh(const Far &c, FarBatch &F, int from, int u, int r, __m512i at, const int32_t (*x)[16][16], __m512i t0, __m512i t1) {
    const __mmask64 above = _mm512_movepi8_mask(at); _mm512_store_si512(F.w[u][r], weights(at, t0, t1));
    for (uint64_t m = above; m; m &= m - 1) { const int p = (int)__builtin_ctzll(m), j = p % 16 / 4 * 16 + p / 16 * 4 + p % 4, slot = (from + u) * 64 + j; F.heavy[r][F.n[r]++] = {slot, x[j / 16][r][j % 16]}; for (int d = 0; d < HD; d += 64) _mm_prefetch((const char *)c.low + (size_t)slot * HD + d, _MM_HINT_T0); }
}
static void sum_up(const Far::Side *side, Batch *b, FarBatch *f, int count) { for (int i = 0; i < count; i++) for (int r = 0; r < b[i].nq; r++) { __m512i s = _mm512_setzero_si512(); for (int u = 0; u < SPAN; u++) s = _mm512_dpbusd_epi32(s, _mm512_load_si512(f[i].w[u][r]), _mm512_load_si512(side[u].inverse)); b[i].total[r] += _mm512_reduce_add_epi32(s) * f[i].share[r] * (1.f / INVERSE); } }

// The slots of one block. Tile products are slow, but they leave the rest of the core free. So everything else is done in small pieces between them: while the
// scores of some queries are computed, those of the ones before become weights (rows), and the next numbers are unpacked. Two batches at a time, whose four sums
// need no more loads than products; an odd one alone. With many batches, as when a text is read, their numbers and weights fill L2: they are loaded without
// leaving a copy in L1 (TILELOADDT1), where the keys and values stay.
static void block(FarRoom &Z, const Far &c, Batch *b, FarBatch *f, int count, int from, Fetch &next) {
    enum { PARTS = HD / 64 }; const int share = (BLOCK + SIDES) / 64 / (SPAN * HD / 16 * ((count + 1) / 2)) + 1; const bool ahead = count <= 2; const Far::Side *side = c.side + from; int8_t *const K = Z.k, *const V = Z.v; int32_t (*const X)[4][16][16] = Z.x, (*const SUM)[16][16] = Z.sum;
    struct { int unit, batch, half; } wait = {0, -1, 0};                           // the scores that are not weights yet: of both halves of the unit's slots, for one batch (2), or of one half, for two batches
    const auto rows = [&](int second, int half, int a, int z) __attribute__((always_inline)) {      // queries [a, z) of a batch
        const int u = wait.unit; FarBatch &F = f[wait.batch + second]; z = std::min(z, b[wait.batch + second].nq); if (a >= z) return; const int32_t (*x)[16][16] = X[second]; const Far::Side &S = side[u]; int16_t (*kept)[32] = Z.first[second]; const uint8_t *table = Z.table[(from + u) % 16]; const int16_t *tops = F.top, *slopes = F.slope; const int *take = F.take;
        const __m512i k0 = _mm512_load_si512(S.k), v0 = _mm512_load_si512(S.v); if (!half) { for (int r = a; r < z; r++) _mm512_store_si512(kept[r], places(_mm512_load_si512(x[0][r]), _mm512_load_si512(x[1][r]), _mm512_set1_epi16(tops[r]), _mm512_set1_epi16(slopes[r]), k0, v0)); return; }
        const __m512i k1 = _mm512_load_si512(S.k + 32), v1 = _mm512_load_si512(S.v + 32), t0 = _mm512_load_si512(table), t1 = _mm512_load_si512(table + 64);
        for (int r = a; r < z; r++) {
            if (!(take[r] >> u & 1)) { _mm512_store_si512(F.w[u][r], _mm512_setzero_si512()); continue; } const __m512i top = _mm512_set1_epi16(tops[r]), slope = _mm512_set1_epi16(slopes[r]);
            weigh(c, F, from, u, r, _mm512_packs_epi16(half == 2 ? places(_mm512_load_si512(x[0][r]), _mm512_load_si512(x[1][r]), top, slope, k0, v0) : _mm512_load_si512(kept[r]), places(_mm512_load_si512(x[2][r]), _mm512_load_si512(x[3][r]), top, slope, k1, v1)), x, t0, t1);
        }
    };
    const auto some = [&](int part) __attribute__((always_inline)) { enum { N = 32 / PARTS }; if (wait.batch < 0) return; if (wait.half == 2) rows(0, 2, part * N / 2, (part + 1) * N / 2); else rows(part * N / 16, wait.half, part * N % 16, part * N % 16 + N); if (part == PARTS - 1) wait.batch = -1; };      // the work that waits is done in PARTS parts, one after every four products
    const auto own = [&](int u) __attribute__((always_inline)) { return WIDE == 1 && count == 1 ? K + u % 2 * 8192 : K; };
    const auto keys = [&](int u, int tile) __attribute__((always_inline)) { open_keys(key_tile(c, from + u, tile), own(u) + tile * TILE, own(u) + (4 * WIDE + tile) * TILE); };
    if (ahead) for (int k = 0; k < 4; k++) keys(0, count == 1 ? k * WIDE : k % (2 * WIDE));
    for (int u = 0; u < SPAN; u++) {
        if (!ahead) for (int k = 0; k < 4 * WIDE; k++) keys(u, k);
        for (int i = 0; i < count; i += 2) {
            if (i + 1 < count) for (int half = 0; half < 2; half++) {
                ZERO;
                for (int d = 0; d < 2 * WIDE; d++) {
                    const int8_t *k = K + (d / WIDE * 4 * WIDE + half * 2 * WIDE + d % WIDE) * TILE; BAR; PAIR(f[i].q[d], f[i + 1].q[d], k, k + WIDE * TILE, signed); BAR;
                    some(d); if (ahead && u + half < SPAN) keys(u + half, (1 - half) * 2 * WIDE + d); next.more(share);
                }
                STORE(X[0][2 * half], X[0][2 * half + 1], X[1][2 * half], X[1][2 * half + 1]); wait = {u, i, half};
            } else {
                ZERO;
                for (int d = 0; d < 2 * WIDE; d++) {                               // both numbers of a tile's bytes one after the other: then its place is free for the next ones
                    enum { G = WIDE * TILE }; const int e = d / 2; const int8_t *k = own(u) + (d % 2 * 4 * WIDE + e) * TILE; BAR; if (d % 2) { FOUR(5, f[i].q[WIDE + e], k, k + G, k + 2 * G, k + 3 * G, signed); } else { FOUR(4, f[i].q[e], k, k + G, k + 2 * G, k + 3 * G, signed); } BAR;
                    some(d); if (ahead && u + (e + 1) / WIDE < SPAN) for (int k = 0; k < 2; k++) keys(u + (e + 1) / WIDE, (d % 2 * 2 + k) * WIDE + (e + 1) % WIDE); next.more(2 * share);
                }
                STORE(X[0][0], X[0][1], X[0][2], X[0][3]); wait = {u, i, 2};
            }
        }
    }
    for (int part = 0; part < PARTS; part++) some(part);
    sum_up(side, b, f, count);
    // The values, 16 or 32 dimensions of either half at a time. Those of the first half are unpacked, as 16 times what they are; for the others the bytes serve as they are, and what the first ones add is taken off.
    struct { int batch, kind, at; } sums = {-1, 0, 0};                             // the sums that are not part of the answers yet. at: 16 of the dimensions. kind 0: first, first, bytes, bytes of one batch; 1: first, bytes of one batch and of the next; 2: first, bytes of the even units and of the odd ones
    const auto put = [&](int part, int parts) __attribute__((always_inline)) {
        if (sums.batch < 0) return; const int kind = sums.kind, n = (kind == 2 ? 16 : 32) / parts, which = part * n / 16, batch = sums.batch + (kind == 1 ? which : 0), a = part * n % 16, z = std::min(a + n, b[batch].nq);
        const int32_t (*x)[16] = SUM[kind ? 2 * which : which], (*y)[16] = SUM[kind ? 2 * which + 1 : 2 + which]; float *o = b[batch].out + 16 * (sums.at + (kind ? 0 : which)); const float *each = f[batch].share;
        for (int r = a; r < z; r++) {
            __m512i s = _mm512_load_si512(x[r]), t = _mm512_load_si512(y[r]); if (kind == 2) s = _mm512_add_epi32(s, _mm512_load_si512(x[r + 32])), t = _mm512_add_epi32(t, _mm512_load_si512(y[r + 32])); const __m512 k = _mm512_set1_ps(each[r] * c.value); float *to = o + r * HD;
            _mm512_storeu_ps(to, _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), k, _mm512_loadu_ps(to))); _mm512_storeu_ps(to + HD / 2, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(t, _mm512_srai_epi32(s, 4))), k, _mm512_loadu_ps(to + HD / 2)));
        }
        if (part == parts - 1) sums.batch = -1;
    };
    const auto values = [&](int u, int at, int8_t *to) __attribute__((always_inline)) { if (at < HD / 32) { const uint8_t *p = value_tile(c, from + u, at); for (int l = 0; l < TILE; l += 64) _mm512_store_si512(to + l, raise(_mm512_load_si512(p + l))); } };
    if (count == 1) {
        for (int d = 0; d < 4; d++) values(d / 2, d % 2, V + d * TILE);
        for (int at = 0; at < HD / 32; at += 2) {
            ZERO;
            for (int u = 0; u < SPAN; u++) {
                const int8_t *v = V + u % 4 * 2 * TILE; const uint8_t *y = value_tile(c, from + u, at); BAR; if (u % 2) { FOUR(5, f[0].w[u], v, v + TILE, y, y + TILE, whole); } else { FOUR(4, f[0].w[u], v, v + TILE, y, y + TILE, whole); } BAR;
                put(u, 8); const int then = (u + 2) % SPAN, later = at + (u + 2) / SPAN * 2; for (int d = 0; d < 2; d++) values(then, later + d, V + (then % 4 * 2 + d) * TILE); next.more(2 * share);
            }
            STORE(SUM[0], SUM[1], SUM[2], SUM[3]); sums = {0, 0, at};
        }
    } else {
        if (ahead) for (int u = 0; u < 2; u++) values(u, 0, V + u * TILE);
        for (int at = 0; at < HD / 32; at++) {
            if (!ahead) for (int u = 0; u < SPAN; u++) values(u, at, V + u * TILE);
            for (int i = 0; i < count; i += 2) {
                ZERO;
                if (i + 1 < count) for (int u = 0; u < SPAN; u++) {
                    BAR; PAIR(f[i].w[u], f[i + 1].w[u], V + (ahead ? u % 4 : u) * TILE, value_tile(c, from + u, at), whole); BAR; put(u, 8);
                    if (ahead) { const int then = (u + 2) % SPAN; values(then, at + (u + 2) / SPAN, V + then % 4 * TILE); } next.more(share);
                } else for (int u = 0; u < SPAN; u += 2) { BAR; tile_stream<4>(f[i].w[u]); STEP(0, 4, 6, V + u * TILE, whole); STEP(1, 4, 7, value_tile(c, from + u, at), whole); tile_free<4>(); tile_load<5>(f[i].w[u + 1], 64); STEP(2, 5, 6, V + (u + 1) * TILE, whole); STEP(3, 5, 7, value_tile(c, from + u + 1, at), whole); BAR; put(u / 2, 4); next.more(share); }
                STORE(SUM[0], SUM[1], SUM[2], SUM[3]); sums = {i, i + 1 < count ? 1 : 2, at};
            }
        }
    }
    for (int k = 0; k < 8; k++) put(k, 8);
}
#undef STEP
#undef FOUR
#undef PAIR
#undef ZERO
#undef STORE

// The slots before start[r] of each query, after those from there on have been added up (sweep in attend.h); of these the units [low, high), both multiples of
// STRIDE blocks. before: weights that are not in the total. The blocks go from the newest to the oldest. The next one is fetched in small portions during the
// work on this one; numbers are unpacked into a place in the first cache shortly before their use.
static void far(FarRoom &Z, const Far &c, Batch *b, FarBatch *f, int count, int low = 0, int high = 1 << 30, const float (*before)[16] = 0) {
    int last = 0; for (int i = 0; i < count; i++) { for (int r = 0; r < b[i].nq; r++) last = std::max(last, b[i].start[r] / 64); begin(f[i], b[i], c, before ? before[i] : 0); } last = std::min(last, high); if (last <= low) return; if (count <= 2) tile_rows(b[0].nq, b[count - 1].nq);
    for (int from = (last - 1) / SPAN * SPAN; from >= low; from -= SPAN) {
        Fetch next = {{(const char *)(c.side + from - SPAN), (const char *)c.high + Far::keys(from) - BLOCK}, 0, {from ? (int)SIDES / 64 : 0, from ? (int)BLOCK / 64 : 0}};
        for (int i = 0; i < count; i++) {
            FarBatch &F = f[i]; const Batch &B = b[i]; for (int r = 0; r < B.nq; r++) F.take[r] = (1 << std::max(0, std::min((int)SPAN, B.start[r] / 64 - from))) - 1;
            const __m512 all = _mm512_add_ps(_mm512_loadu_ps(B.total), _mm512_loadu_ps(F.sink)), below = _mm512_sub_ps(_mm512_add_ps(_mm512_getexp_ps(all), _mm512_getmant_ps(all, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero)), _mm512_set1_ps(1 + CEILING)), y = _mm512_add_ps(_mm512_loadu_ps(B.ref), below);      // the logarithm by a straight line between powers of two
            _mm512_storeu_ps(F.ceiling, y); _mm512_storeu_ps(F.share, _mm512_mul_ps(power2(below), _mm512_set1_ps(1 / 255.f))); _mm256_storeu_si256((__m256i *)F.top, _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_div_ps(y, _mm512_loadu_ps(F.unit)))));
        }
        block(Z, c, b, f, count, from, next); next.more(BLOCK / 64);
        if (from / SPAN % STRIDE == 0) for (int i = 0; i < count; i++) heavy(c, b[i], f[i]);
    }
    tile_rows(16, 16);
}

// The search of one key head for few positions, in pieces that any thread can take. Every piece knows the weights of the newest slots and its own, so the
// result does not depend on who computes what.
struct Search {
    enum { PIECE = 256, BATCHES = (FEW * EACH + 15) / 16 }; struct Part { alignas(64) float out[16 * HD]; float ref[16], total[16]; };
    alignas(64) std::atomic<int> open{0}, next{0}, done{0}; int pieces = 0, count = 0; const Far *far_ = 0; Part *part = 0; Batch batch[BATCHES]; Query query[16 * BATCHES]; alignas(64) float q[16 * BATCHES * HD], out[16 * BATCHES * HD];
    void make(int n) { part = (Part *)big((size_t)(n / 64 / PIECE + 2) * BATCHES * sizeof(Part)); }
    void start(const Far &c, int n) { far_ = &c, count = n; int last = 0; for (int i = 0; i < n; i++) for (int r = 0; r < batch[i].nq; r++) last = std::max(last, batch[i].start[r] / 64); pieces = (last + PIECE - 1) / PIECE; open.store(1, std::memory_order_release); }
    void help(FarRoom &Z, FarBatch *f) {
        for (int k; (k = next.fetch_add(1, std::memory_order_relaxed)) < pieces; done.fetch_add(1, std::memory_order_release)) {
            Batch b[BATCHES]; float before[BATCHES][16]; for (int i = 0; i < count; i++) { b[i] = batch[i], b[i].out = part[k * BATCHES + i].out; memset(b[i].out, 0, sizeof part->out); memcpy(before[i], b[i].total, sizeof before[i]); memset(b[i].total, 0, sizeof b[i].total); }
            far(Z, *far_, b, f, count, (pieces - 1 - k) * PIECE, (pieces - k) * PIECE, before); for (int i = 0; i < count; i++) { Part &p = part[k * BATCHES + i]; memcpy(p.ref, b[i].ref, sizeof p.ref), memcpy(p.total, b[i].total, sizeof p.total); }
        }
    }
    void end() {
        while (done.load(std::memory_order_acquire) < pieces) _mm_pause();
        for (int i = 0; i < count; i++) { Batch &B = batch[i]; for (int r = 0; r < B.nq; r++) for (int k = 0; k < pieces; k++) {
            const Part &p = part[k * BATCHES + i]; const float top = std::max(B.ref[r], p.ref[r]), a = same::exp2(B.ref[r] - top), b = same::exp2(p.ref[r] - top); B.ref[r] = top, B.total[r] = a * B.total[r] + b * p.total[r]; float *o = B.out + r * HD; const float *x = p.out + r * HD;
            for (int d = 0; d < HD; d += 16) _mm512_storeu_ps(o + d, _mm512_fmadd_ps(_mm512_loadu_ps(x + d), _mm512_set1_ps(b), _mm512_mul_ps(_mm512_loadu_ps(o + d), _mm512_set1_ps(a)))); }
            finish(B); }
    }
};
