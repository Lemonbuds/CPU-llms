// Attention over the older slots of a long context, by a sample of them.
//
// After 128K tokens about half of a query's weight lies on the last thousand tokens, and the other half is spread thinly over nearly all the others. None of
// those can be left out, but they need not all be looked at. Here every slot takes part with odds in proportion to its weight and to the size of its value, and
// what takes part counts for what was left out: it is divided by its odds. So the sums come out right on average, up to rounding, and some 550 slots of 131,000 are enough for
// answers that are 2.5% off (3,072 queries that Qwen asked in 14 tasks; checks/older.cpp has made-up ones).
//
// The odds come from the upper halves of all keys, 4 bits a number, which lie together and are read as fast as the memory gives them. They know a score within
// half a nat or so. A slot whose odds are one or more is looked at closely: its weight and its value are worked out from both halves, 384 bytes. All others that
// take part count the same, because their weight times their size over their odds is the same number. So the upper halves of their values, 128 bytes each, are
// just added up as whole numbers of 4 bits. Who takes part is settled by a number that every slot has for good, low for one in a thousand: it takes part if its
// odds are higher. So a query's result does not depend on the other queries of a pass. The numbers of 64 slots in a row are spread evenly, and where each 64 start in
// the table is scrambled (OlderRoom::start). Otherwise the same few places would take part again and again, and a text that repeats in step with them would be misjudged.
#pragma once
#include "../inkling/attend.h"

enum { HALF = HD * 32, RECENT = WINDOW + NMAX + SPAN * 64, STRIDE = 4, STRETCH = STRIDE * SPAN, LOTS = 1024, TURNS = 64, EVERY = 128, SAMPLES = 256, FINE = 2048 };      // bytes of the upper halves of a unit's keys; slots kept in 8 bits besides (attend.h); blocks after which the slots that take part are added up, and their units; units whose numbers the table holds; steps of logarithms in an octave
struct Older {                                                                     // one key head
    static constexpr float RANGE = 119.9f; float key = 0; int slots = 0, turn = 0;  // the numbers of a key and of a value are whole ones up to 119: 16 times -7 to 7, and -8 to 7. key: the largest scale of a key; turn: tells the numbers of this head's slots from those of others
    // k: the scale of the upper half of a key in units of key / 32768, in the order in which scores leave the registers. It makes the upper half as long as the key itself in the key's own direction, so that the error is at a right angle to it and has no
    // mean. size: the logarithm of the scale of the value, in the same order. ks: the scale of the key in the units of k; vs: 1 / scale of the value, the upper half of a float.
    struct alignas(64) Side { int16_t k[64], size[64]; uint16_t ks[64], vs[64]; };
    struct alignas(64) Slot { uint8_t v[HD / 2], k[HD / 2], rest[HD / 2]; };       // the upper halves of the value; the lower ones of the key and of the value. All plus 8, two in a byte. A key: dimension i and that HD / 2 further. Values: 128 dimensions in 64 bytes, dimension i and i + 64 in byte i / 16 of number i % 16
    uint8_t *high = 0; Side *side = 0; Slot *slot = 0;                             // high: [unit][HALF]
    void make(int n, float largest_key, int head) { key = largest_key / RANGE, turn = head; slots = (n + 511) / 512 * 512; high = (uint8_t *)big((size_t)slots / 64 * HALF), side = (Side *)big((size_t)slots / 64 * sizeof(Side)), slot = (Slot *)big((size_t)slots * sizeof(Slot)); }
    static int place(int j) { return j % 16 / 4 * 16 + j / 16 * 4 + j % 4; }        // of slot j of a unit in ks, vs and slot: that of its bit once the scores are compared
    static int order(int p) { return (p & 8) * 4 + (p >> 4) * 8 + (p & 7); }        // where in k and size that is
    static float number(uint16_t upper) { union { uint32_t u; float f; } b; b.u = (uint32_t)upper << 16; return b.f; }
    void put(int s, const float *k, const float *v) {
        const int j = s % 64, p = place(j); uint8_t *h = high + (size_t)(s / 64) * HALF + j / 16 * (HALF / 4) + j % 16 * 4; Slot &O = slot[s / 64 * 64 + p]; Side &S = side[s / 64];
        const auto top = [](const float *x) { __m512 m = _mm512_setzero_ps(); for (int i = 0; i < HD; i += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(x + i))); return std::max(_mm512_reduce_max_ps(m), 1e-9f); };
        const int m = std::max(1, std::min(32767, (int)ceilf(top(k) / RANGE / key * 32768))); S.ks[p] = (uint16_t)m; __m512 xx = _mm512_setzero_ps(), xh = xx;      // the scales are numbers that need no rounding
        union { float f; uint32_t u; } b; b.f = RANGE / top(v); S.vs[p] = (uint16_t)(b.u >> 16); S.size[order(p)] = (int16_t)std::max(-32768.f, std::min(32767.f, roundf(-FINE * same::log2(number(S.vs[p])))));
        alignas(64) int32_t u[HD], l[HD]; const auto halves = [&](const float *x, float scale) {      // both halves of its numbers, plus 8
            const __m512 a = _mm512_set1_ps(scale); xx = xh = _mm512_setzero_ps(); for (int i = 0; i < HD; i += 16) {
                const __m512 y = _mm512_mul_ps(_mm512_loadu_ps(x + i), a), z = _mm512_roundscale_ps(_mm512_mul_ps(y, _mm512_set1_ps(.0625f)), 8); const __m512i eight = _mm512_set1_epi32(8); xx = _mm512_fmadd_ps(y, y, xx), xh = _mm512_fmadd_ps(y, z, xh); _mm512_store_si512(u + i, _mm512_add_epi32(_mm512_cvtps_epi32(z), eight));
                _mm512_store_si512(l + i, _mm512_add_epi32(_mm512_max_epi32(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_fnmadd_ps(z, _mm512_set1_ps(16), y)), _mm512_set1_epi32(7)), _mm512_set1_epi32(-8)), eight)); } };
        halves(v, number(S.vs[p])); for (int i = 0; i < HD; i += 128) for (int e = 0; e < 64; e++) { const int to = i / 2 + e % 16 * 4 + e / 16; O.v[to] = (uint8_t)(u[i + e] | u[i + 64 + e] << 4), O.rest[to] = (uint8_t)(l[i + e] | l[i + 64 + e] << 4); }
        halves(k, 32768 / (key * m)); for (int i = 0; i < HD / 2; i++) h[i / 4 * 64 + i % 4] = (uint8_t)(u[i] - 8 + 16 * (u[HD / 2 + i] - 8)), O.k[i] = (uint8_t)(l[i] | l[HD / 2 + i] << 4);
        S.k[order(p)] = (int16_t)std::min(32767.f, roundf(m * (_mm512_reduce_add_ps(xx) + 1e-20f) / (_mm512_reduce_add_ps(xh) + 1e-20f) / 16));
    }
};
enum { BLOCK = SPAN * HALF, SIDES = SPAN * sizeof(Older::Side), LINES = (BLOCK + SIDES) / 64, MOST = STRETCH * 64, WIDE = HD / 128, TILE = 1024 };      // of a block: bytes of its keys and of its sides, lines of both; slots of a group; WIDE: tiles of keys for half of the dimensions of 16 slots; TILE: bytes of a tile
struct Taken { int x, place; };                                                   // a slot that takes part. x: the product of the query with the upper half of its key; place: 64 times its unit in the group, and its place there
struct Hope { float all[16], size[16], less[16], low[16]; };                               // what is guessed of the older slots of each query (foresee). all: the weights of all slots together, relative to ref; size: the usual logarithm of a value's scale; less: 2^x is this much too large on average if x is a score from the upper half of a key; low: by how many steps such a score is too low on average, because it is rounded down
struct OlderBatch {                                                                // what up to 16 queries need besides Batch. unit: what a step of a score is worth, slope: 16 steps in it; sink: the weights that are not in the total, relative to ref; least: the logarithm of weight times size of a slot whose odds are one, top: the same in steps; these and slope as two equal numbers of 16 bits; see: the units of the block that a query sees; norm: its length, squared; n: how many slots take part, and taken: which; sure: how many of them are looked at closely, and place: which are not
    alignas(64) int8_t q[HD / 64][16][64], own[HD / 64][16][64]; float scale[16], unit[16], sink[16], least[16], norm[16]; int32_t top[16], slope[16]; int sum[16], see[16], n[16], sure[16]; Taken taken[16][MOST + 4]; int32_t place[16][MOST];
};
#ifndef OWN_LOOK
#ifdef __aarch64__
#define OWN_LOOK 1                                                                    // look.h instead of block() below
#else
#define OWN_LOOK 0
#endif
#endif
#if OWN_LOOK
#include "look.h"
#endif
struct OlderRoom {
#if OWN_LOOK
    Looked looked;
#endif
    alignas(64) int8_t k[16384]; alignas(64) int32_t x[2][4][16][16]; alignas(64) int16_t kept[2][16][32], lots[TURNS * 64 + 64]; struct Some { uint64_t slots; int64_t query; } some[2][17]; float sums[32][16][SAMPLES + 1]; int64_t sizes[SAMPLES + 2], steps[SAMPLES + 2];
    // The number of a slot, as the logarithm of 1 / number in steps: multiples of the golden section, whose fractions are spread evenly wherever one starts. The 64 slots of a unit take
    // 64 in a row, in the order in which scores leave the registers. start: from where on, one of 4,096 places, as good as drawn for every unit of every head, in whole numbers and so the same on every processor.
    OlderRoom() { for (int s = 0; s < TURNS * 64 + 64; s++) { const double x = (s + .5) * 0.6180339887498949; lots[s] = (int16_t)std::min(32767., round(-FINE * log2(std::max(x - floor(x), 1e-5)))); } }
    static int start(int turn, int unit) { uint64_t x = ((uint64_t)(uint32_t)turn << 32 | (uint32_t)unit) * 0x9E3779B97F4A7C15ull; x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ull; x = (x ^ x >> 27) * 0x94D049BB133111EBull; return (int)((x ^ x >> 31) % (TURNS * 64)); }
};
// Asks for the lines that come next at an even pace, so that the memory never waits for the core: the sides of a block, its keys, and those of the older block beside it, down to the block at `to`. Always four lines at once from four places,
// which the memory gives a fifth faster than one after the other.
struct Ahead {
    const Older &c; int from, to; bool keys = true; const char *p = 0; int left = 0; size_t step = 0; float owed = 0;      // from: the block it is at; keys: it is at its keys; left: fours of lines there, step: bytes between the four
    bool turn() { if (keys) { if (from - SPAN < to) return false; from -= SPAN, p = (const char *)(c.side + from), step = SIDES / 4; } else p = (const char *)c.high + (size_t)from * HALF, step = BLOCK / 4; left = (int)(step / 64), keys = !keys; return true; }
    __attribute__((always_inline)) void more(int fours) { while (fours > 0) { if (!left && !turn()) return; const int n = std::min(fours, left); fours -= n, left -= n; for (int i = 0; i < n; i++, p += 64) _mm_prefetch(p, _MM_HINT_T1), _mm_prefetch(p + step, _MM_HINT_T1), _mm_prefetch(p + 2 * step, _MM_HINT_T1), _mm_prefetch(p + 3 * step, _MM_HINT_T1); } }
    int all() const { return left + (keys ? 0 : (int)BLOCK / 256) + std::max(0, from - to) / SPAN * (LINES / 4); }
    void part(float n) { owed += n; const int k = (int)owed; owed -= k; more(k); }
};

// A byte of the keys is 16 b + a with a and b from -7 to 7. As a whole number of 8 bits it goes into the product with the query's numbers for b, and 16 a, the lower four bits moved up, into that with its numbers for a. Then the sum is 16 times
// the one that is wanted, and a counts too much by its product with the query's number for b, a sixteenth: this has been taken off the query's numbers for a before (begin).
#ifdef __AVX512F__
AI __m512i sixteen(__m512i z) { return _mm512_gf2p8affine_epi64_epi8(z, _mm512_set1_epi64(0x0000000001020408), 0); }
#else
AI __m512i sixteen(__m512i z) { return _mm512_slli_epi16(_mm512_and_si512(z, _mm512_set1_epi8(15)), 4); }
#endif

AI __m128i sums(__m512i a, __m512i b, __m512i c, __m512i d) {                          // of each of the four
    const __m512i s = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b)), t = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d)), u = _mm512_add_epi32(_mm512_unpacklo_epi64(s, t), _mm512_unpackhi_epi64(s, t));
    const __m512i v = _mm512_add_epi32(u, _mm512_castps_si512(_mm512_shuffle_f32x4(_mm512_castsi512_ps(u), _mm512_castsi512_ps(u), 0x4E))); return _mm512_castsi512_si128(_mm512_add_epi32(v, _mm512_castps_si512(_mm512_shuffle_f32x4(_mm512_castsi512_ps(v), _mm512_castsi512_ps(v), 0xB1))));
}

static void begin(OlderBatch &F, const Batch &B, const Older &c, const float *before = 0) {
    memset(F.q, 0, sizeof F.q), memset(F.own, 0, sizeof F.own);
    for (int r = 0; r < B.nq; r++) {
        const float *q = B.from + r * HD, scale = F.scale[r] = std::max(B.scale[r] / SCORE * (127 / 119.f), .003f); const __m512 k = _mm512_set1_ps(1 / scale); __m512i s = _mm512_setzero_si512();       // no score can leave the 16 bits
        const auto put = [r](int8_t (*to)[16][64], int i, __m512i x) { _mm_store_si128((__m128i *)(to[i / 64][r] + i % 64), _mm512_cvtsepi32_epi8(x)); }; for (int i = 0; i < HD / 2; i += 16) {
            const __m512i x = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(q + i), k)), y = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(q + HD / 2 + i), k)); s = _mm512_add_epi32(s, _mm512_add_epi32(x, y)); put(F.own, i, x), put(F.own, HD / 2 + i, y), put(F.q, HD / 2 + i, y);
            put(F.q, i, _mm512_srai_epi32(_mm512_add_epi32(_mm512_sub_epi32(_mm512_slli_epi32(x, 4), y), _mm512_set1_epi32(8)), 4)); }
        F.sum[r] = _mm512_reduce_add_epi32(s); F.unit[r] = 16 * scale * SCORE * c.key; F.slope[r] = 0x10001 * (int)std::min(32767.f, roundf(16 / F.unit[r])); F.n[r] = 0, F.norm[r] = squares(q, HD); F.sink[r] = same::exp2(B.query[r].sink - B.ref[r]) + (before ? before[r] : 0);
    }
}
// Adds up the slots of a group that take part. group: its first unit; fours: of lines, that are to be asked for meanwhile.
static void settle(const Older &c, Batch &B, OlderBatch &F, const float *less, int group, Ahead &next, int fours) {
    const Older::Slot *const slots = c.slot + (size_t)group * 64; const Older::Side *const sides = c.side + group; const __m512i low = _mm512_set1_epi8(15); int all = 0;
    for (int r = 0; r < B.nq; r++) {                                               // those whose odds are one even without the number of the slot
        const int n = F.n[r], above = (int16_t)F.top[r], steep = (int16_t)F.slope[r]; Taken *t = F.taken[r], *to = t; int32_t *s = F.place[r];
        for (int i = 0; i < n; i++) { const Taken x = t[i]; const Older::Side &S = sides[x.place / 64]; const int at = Older::order(x.place % 64); const bool sure = ((x.x >> 4) * S.k[at] + 16384 >> 15) + (S.size[at] * steep + 16384 >> 15) > above; *to = x, to += sure, *s = x.place, s += !sure; }
        F.sure[r] = (int)(to - t); for (Taken *x = t; x < to; x++) { const char *p = (const char *)&slots[x->place]; for (int l = HD / 2; l < (int)sizeof(Older::Slot); l += 64) _mm_prefetch(p + l, _MM_HINT_T1); } all += n + 3 * F.sure[r];
    }
    const float pace = fours / (all + 1.f);
    for (int r = 0; r < B.nq; r++) {
        const int n = F.sure[r], some = F.n[r] - n; F.n[r] = 0; if (!(n + some)) continue; float &ref = B.ref[r], &total = B.total[r], *out = B.out + r * HD; __m512 to[HD / 16]; for (int d = 0; d < HD / 16; d++) to[d] = _mm512_loadu_ps(out + 16 * d);
        if (n) {                                                                   // from both halves
            Taken *h = F.taken[r]; for (int i = n; i % 4; i++) h[i] = h[n - 1]; alignas(64) int32_t x[MOST + 16], l[MOST + 16], ks[MOST + 16]; alignas(64) float y[MOST + 16], w[MOST + 16], vs[MOST + 16];
            const __m512i q0 = _mm512_load_si512(F.own[0][r]), q1 = _mm512_load_si512(F.own[1][r]), q2 = _mm512_load_si512(F.own[HD / 64 - 2][r]), q3 = _mm512_load_si512(F.own[HD / 64 - 1][r]);
            for (int i = 0; i < n; i += 4) {                                       // four slots at a time: the products with the lower halves of their keys
                __m512i s[4]; for (int e = 0; e < 4; e++) {
                    const int at = h[i + e].place; const Older::Side &S = sides[at / 64]; const Older::Slot &O = slots[at]; x[i + e] = h[i + e].x, ks[i + e] = S.ks[at % 64], vs[i + e] = Older::number(S.vs[at % 64]);
                    const __m512i a = _mm512_load_si512(O.k); if (HD == 128) { s[e] = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(a, low), q0), _mm512_and_si512(_mm512_srli_epi16(a, 4), low), q1); continue; }
                    const __m512i b = _mm512_load_si512(O.k + HD / 2 - 64); s[e] = _mm512_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(a, low), q0), _mm512_and_si512(_mm512_srli_epi16(a, 4), low), q2), _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(b, low), q1), _mm512_and_si512(_mm512_srli_epi16(b, 4), low), q3));
                }
                _mm_store_si128((__m128i *)(l + i), sums(s[0], s[1], s[2], s[3]));
            }
            const __m512 k = _mm512_set1_ps(F.unit[r] / 32768), part = _mm512_set1_ps(.0625f); const __m512i eight = _mm512_set1_epi32(8 * F.sum[r]); __m512 most = _mm512_set1_ps(-1e30f), sum = _mm512_setzero_ps(), full = sum; const auto have = [&](int i) { return (__mmask16)(n - i >= 16 ? 0xFFFF : (1 << (n - i)) - 1); };
            for (int i = 0; i < n; i += 16) { const __m512 z = _mm512_mul_ps(_mm512_mul_ps(part, _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_sub_epi32(_mm512_load_si512(l + i), eight), _mm512_load_si512(x + i)))), _mm512_mul_ps(k, _mm512_cvtepi32_ps(_mm512_load_si512(ks + i)))); _mm512_store_ps(y + i, z), most = _mm512_mask_max_ps(most, have(i), most, z); }
            const float m = _mm512_reduce_max_ps(most); if (m > ref) { const float f = same::exp2(ref - m); total *= f, F.sink[r] *= f, ref = m; for (int d = 0; d < HD / 16; d++) to[d] = _mm512_mul_ps(to[d], _mm512_set1_ps(f)); }
            for (int i = 0; i < n; i += 16) { const __m512 e = _mm512_maskz_mov_ps(have(i), power2(_mm512_sub_ps(_mm512_load_ps(y + i), _mm512_set1_ps(ref)))), f = _mm512_maskz_mov_ps(have(i), _mm512_div_ps(e, _mm512_load_ps(vs + i))); sum = _mm512_add_ps(sum, e), full = _mm512_add_ps(full, f); _mm512_store_ps(w + i, f); }
            total += _mm512_reduce_add_ps(sum); const __m512i upper = _mm512_set1_epi8(-16), one = _mm512_set1_epi32(255);
            for (int i = 0; i < n; i++) {
                const Older::Slot &O = slots[h[i].place]; const __m512 e = _mm512_set1_ps(w[i]); for (int b = 0; b < HD / 2; b += 64) {
                    const __m512i a = _mm512_load_si512(O.v + b), z = _mm512_load_si512(O.rest + b), v[2] = {_mm512_or_si512(_mm512_slli_epi16(_mm512_and_si512(a, low), 4), _mm512_and_si512(z, low)), _mm512_or_si512(_mm512_and_si512(a, upper), _mm512_and_si512(_mm512_srli_epi16(z, 4), low))};
                    for (int t = 0; t < 2; t++) { __m512 *o = to + b / 8 + 4 * t; const auto add = [&](int j, __m512i numbers) { o[j] = _mm512_fmadd_ps(e, _mm512_cvtepi32_ps(numbers), o[j]); }; add(0, _mm512_and_si512(v[t], one)), add(1, _mm512_and_si512(_mm512_srli_epi32(v[t], 8), one)), add(2, _mm512_and_si512(_mm512_srli_epi32(v[t], 16), one)), add(3, _mm512_srli_epi32(v[t], 24)); }
                }
            }
            const __m512 off = _mm512_set1_ps(136 * _mm512_reduce_add_ps(full)); for (int d = 0; d < HD / 16; d++) to[d] = _mm512_sub_ps(to[d], off);      // 16 times 8, and 8
        }
        if (some) {                                                                // the others count the same
            __m512i sum[HD / 128][4]; for (auto &x : sum) for (__m512i &y : x) y = _mm512_setzero_si512(); float sizes = 0; const int32_t *place = F.place[r]; const __m512i even = _mm512_set1_epi32(0x00FF00FF);
            for (int i = 0; i < some; i += 16) {                                   // 16 numbers of 4 bits fit into a byte, 2,048 into 16 bits
                __m512i a[HD / 128][2]; for (auto &x : a) x[0] = x[1] = _mm512_setzero_si512(); const int end = std::min(some, i + 16);
                for (int k = i; k < end; k++) { const int at = place[k]; const uint8_t *v = slots[at].v; sizes += Older::number(sides[at / 64].vs[at % 64]); for (int b = 0; b < HD / 128; b++) { const __m512i x = _mm512_load_si512(v + 64 * b); a[b][0] = _mm512_add_epi8(a[b][0], _mm512_and_si512(x, low)), a[b][1] = _mm512_add_epi8(a[b][1], _mm512_and_si512(_mm512_srli_epi16(x, 4), low)); } }
                for (int b = 0; b < HD / 128; b++) for (int t = 0; t < 4; t++) sum[b][t] = _mm512_add_epi16(sum[b][t], t % 2 ? _mm512_srli_epi16(a[b][t / 2], 8) : _mm512_and_si512(a[b][t / 2], even));
            }
            const float each = same::exp2(F.least[r] - ref) * less[r]; total += each * sizes; const __m512 e = _mm512_set1_ps(16 * each); const __m512i off = _mm512_set1_epi32(8 * some), half = _mm512_set1_epi32(65535);
            for (int b = 0; b < HD / 128; b++) for (int t = 0; t < 4; t++) for (int u = 0; u < 2; u++) { __m512 &o = to[8 * b + t / 2 * 4 + t % 2 + 2 * u]; o = _mm512_fmadd_ps(e, _mm512_cvtepi32_ps(_mm512_sub_epi32(u ? _mm512_srli_epi32(sum[b][t], 16) : _mm512_and_si512(sum[b][t], half), off)), o); }
        }
        for (int d = 0; d < HD / 16; d++) _mm512_storeu_ps(out + 16 * d, to[d]); next.part((4 * n + some) * pace);
    }
}
#define FOUR(A, a, p0, p1, p2, p3, REST) tile_load<A>(a, 64); STEP(0, A, 6, p0, REST); STEP(1, A, 7, p1, REST); STEP(2, A, 6, p2, REST); STEP(3, A, 7, p3, REST); tile_free<A>()
#define STEP(C, A, B, p, REST) tile_load<B>(p, 64); REST; tile_signed<C, A, B>(); tile_free<B>(); REST
#define ZERO BAR; tile_zero<0>(); tile_zero<1>(); tile_zero<2>(); tile_zero<3>()
#define STORE(a, b, c, d) BAR; tile_out<0>(a); tile_out<1>(b); tile_out<2>(c); tile_out<3>(d); BAR
AI void open_keys(const uint8_t *p, int8_t *to) { for (int l = 0; l < TILE; l += 64) _mm512_store_si512(to + l, sixteen(_mm512_load_si512(p + l))); }
#if !OWN_LOOK
// Which slots of a block take part. Tile products are slow, but they leave the rest of the core free. So while the scores of some queries are computed, those of the ones before are compared with the numbers of the slots, one after each instruction
// for tiles, which are faster with something between them (src/tiles.h). After every four or eight products the next keys are unpacked, and `share` fours of lines are asked for. A batch alone with a whole unit, or two, whose four sums need no more
// loads than products, with half of one; then of an odd number the last has nobody beside it.
static void block(OlderRoom &Z, const Older &c, Batch *b, OlderBatch *f, int count, int from, Ahead &next, int share) {
    typedef OlderRoom::Some Some; const bool ahead = count <= 2; const Older::Side *side = c.side + from; const int group = from % STRETCH; int8_t *const K = Z.k; int32_t (*const X)[4][16][16] = Z.x;
    int unit = 0, batch = -1;                                                      // the scores that nobody has looked at yet, X: of a unit's slots for `batch`, or of half of them for it and the next one
    struct Slots { __m512i k, n; }; const auto slots = [&](int u, int half) __attribute__((always_inline)) { return Slots{_mm512_load_si512(side[u].k + 32 * half), _mm512_adds_epi16(_mm512_loadu_si512(Z.lots + OlderRoom::start(c.turn, from + u) + 32 * half), _mm512_load_si512(side[u].size + 32 * half))}; };
    // below zero where a slot takes part: its score, the size of its value and what its number adds to them are more than `top`
    const auto over = [](const OlderBatch &F, int r, const int32_t (*x)[16][16], const Slots &S) __attribute__((always_inline)) { return _mm512_subs_epi16(_mm512_subs_epi16(_mm512_set1_epi32(F.top[r]), _mm512_mulhrs_epi16(_mm512_packs_epi32(_mm512_srai_epi32(_mm512_load_si512(x[0][r]), 4), _mm512_srai_epi32(_mm512_load_si512(x[1][r]), 4)), S.k)), _mm512_mulhrs_epi16(S.n, _mm512_set1_epi32(F.slope[r]))); };
    const auto note = [](const OlderBatch &F, int u, int r, __m512i y0, __m512i y1, Some *&end) __attribute__((always_inline)) { const uint64_t m = _mm512_movepi8_mask(_mm512_packs_epi16(y0, y1)) & -(uint64_t)(F.see[r] >> u & 1); *end = {m, r}, end += m != 0; };      // Z.some, up to end: the queries that take slots of the unit
    const auto collect = [&](int s, const Some *end) {                             // when all queries of a batch have looked at a unit: notes the slots that take part, and asks for the upper halves of their values
        OlderBatch &F = f[batch + s]; const int32_t (*x)[16][16] = X[s]; const int at = (group + unit) * 64; uint64_t all = 0; for (const Some *i = Z.some[s]; i < end; i++) { uint64_t m = i->slots; const int r = (int)i->query; all |= m; Taken *t = F.taken[r] + F.n[r]; do { const int p = __builtin_ctzll(m); *t++ = {x[p >> 2 & 3][r][p / 16 * 4 + p % 4], at + p}; m &= m - 1; } while (m); F.n[r] = (int)(t - F.taken[r]); }
        const Older::Slot *slots = c.slot + (size_t)(from + unit) * 64; for (; all; all &= all - 1) { const char *s = (const char *)(slots + __builtin_ctzll(all)); for (int l = 0; l < HD / 2; l += 64) _mm_prefetch(s + l, _MM_HINT_T1); }
    };
    const auto at = [&](int u) __attribute__((always_inline)) { return (const int8_t *)c.high + (ptrdiff_t)(from + u) * HALF; }; const auto own = [&](int u) __attribute__((always_inline)) { return WIDE == 1 && count == 1 ? K + u % 2 * 8192 : K; };
    const auto keys = [&](int u, int tile) __attribute__((always_inline)) {        // tile 16 slots x WIDE: dimensions 64 (tile % WIDE) and the 63 after it, with those HD / 2 further
        open_keys((const uint8_t *)at(u) + tile * TILE, own(u) + tile * TILE); const int there = u * HALF + (tile + 4) * TILE; if (!ahead || FETCH_ITSELF || (there >= BLOCK && from < SPAN)) return;      // and the lines 4 KB further come into the first cache: a millisecond less for a pass of one position, nothing for one of many
        const char *p = (const char *)(there < BLOCK ? at(0) + there : at(-SPAN) + there - BLOCK); for (int l = 0; l < TILE; l += 64) _mm_prefetch(p + l, _MM_HINT_T0);
    };

    struct Two { const OlderBatch *f[2]; int nq[2], unit; Slots S; Some *end[2]; }; const auto waiting = [&](int half) __attribute__((always_inline)) { const int i = std::max(batch, 0), j = std::min(i + 1, count - 1); return Two{{f + i, f + j}, {batch < 0 ? 0 : b[i].nq, batch < 0 || j == i ? 0 : b[j].nq}, unit, slots(unit, half), {Z.some[0], Z.some[1]}}; };
    const auto look = [&](Two &W, int q, auto half) __attribute__((always_inline)) {      // query q of the 32 of two batches at half of a unit
        const int s = q / 16, r = q % 16; if (r >= W.nq[s]) return; const __m512i y = over(*W.f[s], r, X[s] + 2 * half, W.S); if (half) note(*W.f[s], W.unit, r, _mm512_load_si512(Z.kept[s][r]), y, W.end[s]); else _mm512_store_si512(Z.kept[s][r], y); };
    const auto both = [&](int u, int i, auto half) __attribute__((always_inline)) {
        constexpr std::integral_constant<int, 1 - half> other; Two W = waiting(other); const OlderBatch &A = f[i], &B = f[std::min(i + 1, count - 1)]; ZERO;
#pragma GCC unroll 4
        for (int d = 0; d < 2 * WIDE; d++) {
            int q = d * 16 / WIDE; const auto some = [&]() __attribute__((always_inline)) { look(W, q++, other); if (WIDE == 1) look(W, q++, other); };
            const int8_t *k = (d < WIDE ? K : at(u)) + (half * 2 * WIDE + d % WIDE) * TILE; BAR; tile_stream<4>(A.q[d]); some(); tile_load<6>(k, 64); some(); tile_signed<0, 4, 6>(); some(); tile_load<7>(k + WIDE * TILE, 64); some(); tile_signed<1, 4, 7>(); tile_free<4>(); some();
            tile_stream<5>(B.q[d]); some(); tile_signed<2, 5, 6>(); tile_free<6>(); some(); tile_signed<3, 5, 7>(); tile_free<7>(); tile_free<5>(); some(); BAR; if (ahead && u + half < SPAN) keys(u + half, other * 2 * WIDE + d); next.more(share);
        }
        if (!half) collect(0, W.end[0]), collect(1, W.end[1]); STORE(X[0][2 * half], X[0][2 * half + 1], X[1][2 * half], X[1][2 * half + 1]); unit = u, batch = i;
    };
    int who[16]; if (count == 1) { for (int &r : who) r = 16; for (int r = 0; r < b[0].nq; r++) who[r * 16 / b[0].nq] = r; }      // the queries of a batch alone, evenly spread
    struct One { int unit; Slots S[2]; __m512i y; Some *end; }; const auto left = [&]() __attribute__((always_inline)) { return One{unit, {slots(unit, 0), slots(unit, 1)}, _mm512_setzero_si512(), Z.some[0]}; };
    const auto look_alone = [&](One &W, int j) __attribute__((always_inline)) { const int r = who[j / 2]; if (r == 16) return; const __m512i y = over(f[0], r, X[0] + j % 2 * 2, W.S[j % 2]); if (j % 2) note(f[0], W.unit, r, W.y, y, W.end); else W.y = y; };
    const auto alone = [&](int u) __attribute__((always_inline)) {
        One W = left(); ZERO;
#pragma GCC unroll 4
        for (int d = 0; d < 2 * WIDE; d++) {                                       // both numbers of a tile's bytes one after the other: then its place is free for the next ones
            enum { G = WIDE * TILE }; int j = d * 16 / WIDE; const auto some = [&]() __attribute__((always_inline)) { if (batch < 0) return; look_alone(W, j++); if (WIDE == 1) look_alone(W, j++); };
            const int e = d / 2, there = u + (e + 1) / WIDE; const int8_t *k = (d % 2 ? at(u) : own(u)) + e * TILE; const auto *q = f[0].q[d % 2 * WIDE + e]; BAR; if (d % 2) { FOUR(5, q, k, k + G, k + 2 * G, k + 3 * G, some()); } else { FOUR(4, q, k, k + G, k + 2 * G, k + 3 * G, some()); } BAR;
            next.more(share); if (there < SPAN) for (int t = 0; t < 2; t++) keys(there, (d % 2 * 2 + t) * WIDE + (e + 1) % WIDE); next.more(share);
        }
        if (batch >= 0) collect(0, W.end); STORE(X[0][0], X[0][1], X[0][2], X[0][3]); unit = u, batch = 0;
    };
    constexpr std::integral_constant<int, 0> lower; constexpr std::integral_constant<int, 1> upper;
    if (ahead) for (int k = 0; k < 4; k++) keys(0, count == 1 ? k * WIDE : k % (2 * WIDE));
    for (int u = 0; u < SPAN; u++) {
        if (count == 1) { alone(u); continue; } if (!ahead) for (int k = 0; k < 4 * WIDE; k++) keys(u, k);
        for (int i = 0; i < count; i += 2) both(u, i, lower), both(u, i, upper);
    }
    if (count == 1) { One W = left(); for (int j = 0; j < 32; j++) look_alone(W, j); collect(0, W.end); } else { Two W = waiting(1); for (int q = 0; q < 32; q++) look(W, q, upper); collect(0, W.end[0]), collect(1, W.end[1]); }
}
#endif

// What can be guessed of the older slots (Hope) from the first unit and the one in the middle of every EVERY. For the sum of the weights those with the largest sums, one in eight, are left out, because a single slot can weigh as much as all
// others. Each query's guess depends only on the units that it sees. begun, with the newest slots in the total.
static void foresee(OlderRoom &Z, const Older &c, const Batch *b, OlderBatch *f, int count, Hope *hope) {
    int last = 0; for (int i = 0; i < count; i++) for (int r = 0; r < b[i].nq; r++) last = std::max(last, b[i].start[r] / 64); int n = 0; const auto unit = [](int n) { return n ? (2 * n - 1) * (EVERY / 2) : 0; }; Z.sizes[0] = Z.steps[0] = 0; const int few = count > 1 ? 16 : b[0].nq; tile_rows(few, few);
    for (int u; (u = unit(n)) < last; n++) {
        if (n > SAMPLES) die("the context is too long"); const uint8_t *k = c.high + (size_t)u * HALF; const Older::Side &S = c.side[u]; const int then = unit(n + 2); const bool more = then < last; if (more) for (size_t l = 0; l < sizeof S; l += 64) _mm_prefetch((const char *)&c.side[then] + l, _MM_HINT_T1);
        for (int tile = 0; tile < 4 * WIDE; tile++) { open_keys(k + tile * TILE, Z.k + tile * TILE); if (more) for (int l = 0; l < TILE; l += 64) _mm_prefetch((const char *)c.high + (size_t)then * HALF + tile * TILE + l, _MM_HINT_T1); }
        int64_t size = 0, step = 0; for (int j = 0; j < 64; j++) size += S.size[j], step += (int64_t)S.ks[j] * S.ks[j]; Z.sizes[n + 1] = Z.sizes[n] + size, Z.steps[n + 1] = Z.steps[n] + step;
        __m512 scale[4]; for (int s = 0; s < 4; s++) { const __m512i x = _mm512_load_si512(S.k + s / 2 * 32); scale[s] = _mm512_cvtepi32_ps(_mm512_srai_epi32(s % 2 ? _mm512_unpackhi_epi16(x, x) : _mm512_unpacklo_epi16(x, x), 16)); }
        for (int i = 0; i < count; i++) {
            ZERO; enum { G = WIDE * TILE }; for (int d = 0; d < 2 * WIDE; d++) { const int8_t *k = (d < WIDE ? Z.k : (const int8_t *)c.high + (size_t)u * HALF) + d % WIDE * TILE; if (d % 2) { FOUR(5, f[i].q[d], k, k + G, k + 2 * G, k + 3 * G, ); } else { FOUR(4, f[i].q[d], k, k + G, k + 2 * G, k + 3 * G, ); } }
            STORE(Z.x[0][0], Z.x[0][1], Z.x[0][2], Z.x[0][3]);
            for (int r = 0; r < b[i].nq; r++) {
                if (u >= b[i].start[r] / 64) continue; const __m512 unit = _mm512_set1_ps(f[i].unit[r] / (16 * 32768)), ref = _mm512_set1_ps(b[i].ref[r]); __m512 sum = _mm512_setzero_ps();
                for (int s = 0; s < 4; s++) sum = _mm512_add_ps(sum, power2(_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Z.x[0][s][r])), _mm512_mul_ps(unit, scale[s]), ref))); Z.sums[i][r][n] = _mm512_reduce_add_ps(sum);
            }
        }
    }
    tile_rows(16, 16);
    for (int i = 0; i < count; i++) for (int r = 0; r < b[i].nq; r++) {
        const int units = b[i].start[r] / 64, have = units ? 1 + (units + EVERY / 2 - 1) / EVERY : 0, keep = have - (have + 7) / 8; Hope &H = hope[i]; H.all[r] = b[i].total[r], H.size[r] = H.low[r] = 0, H.less[r] = 1; if (!have) continue;
        H.size[r] = (float)((double)Z.sizes[have] / (64 * have) / FINE); const double error = SCORE * 16 * (c.key / 32768.), step = (double)Z.steps[have] / (64 * have); H.less[r] = same::exp2((float)(-f[i].norm[r] * error * error * step / 12 * (.5 / LOG2E))), H.low[r] = (float)(15 / 32. * sqrt(step) / 32768);      // half the variance of the error of a score, whose numbers are off by up to half a step of 16
        if (keep) { float *x = Z.sums[i][r], sum = 0; std::nth_element(x, x + keep, x + have); for (int k = 0; k < keep; k++) sum += x[k]; H.all[r] += sum / keep * units; }
    }
}

// The slots before start[r] of each query, after those from there on have been added up (sweep in attend.h); of these the units [low, high), both multiples of
// STRETCH. lots: into how many parts the weight of a query is cut, one slot for each. before: weights that are not in the total. The blocks go from the newest to
// the oldest. Lines are asked for two blocks ahead; numbers are unpacked into a place in the first cache shortly before their use.
static void sample(OlderRoom &Z, const Older &c, Batch *b, OlderBatch *f, int count, float lots, const Hope *hope, int low = 0, int high = 1 << 30, const float (*before)[16] = 0) {
    int last = 0; for (int i = 0; i < count; i++) { for (int r = 0; r < b[i].nq; r++) last = std::max(last, b[i].start[r] / 64); begin(f[i], b[i], c, before ? before[i] : 0); } last = std::min(last, high); if (last <= low) return; float known[32][16]; for (int i = 0; i < count; i++) memcpy(known[i], b[i].ref, sizeof known[i]);
    // What a slot has to reach to take part: from the weight of all slots as far as it is known, or as it was guessed if that is more. Its logarithm is taken by a straight line between powers of two
    const auto aim = [&](int i) {
        OlderBatch &F = f[i]; const Batch &B = b[i]; const auto log = [](__m512 x) { return _mm512_sub_ps(_mm512_add_ps(_mm512_getexp_ps(x), _mm512_getmant_ps(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero)), _mm512_set1_ps(1)); }; const __m512 unit = _mm512_loadu_ps(F.unit), own = _mm512_add_ps(_mm512_loadu_ps(B.ref), log(_mm512_add_ps(_mm512_loadu_ps(B.total), _mm512_loadu_ps(F.sink))));
        const __m512 all = _mm512_max_ps(own, _mm512_add_ps(_mm512_loadu_ps(known[i]), log(_mm512_loadu_ps(hope[i].all)))), y = _mm512_add_ps(_mm512_loadu_ps(hope[i].size), _mm512_sub_ps(all, _mm512_set1_ps(log2f(lots))));
        const __m512i top = _mm512_max_epi32(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_div_ps(y, unit)), _mm512_set1_epi32(32767)), _mm512_set1_epi32(-32768));
        _mm512_storeu_ps(F.least, _mm512_mul_ps(_mm512_add_ps(_mm512_cvtepi32_ps(top), _mm512_loadu_ps(hope[i].low)), unit)); _mm512_storeu_si512(F.top, _mm512_or_si512(_mm512_and_si512(top, _mm512_set1_epi32(65535)), _mm512_slli_epi32(top, 16)));
    };
#if OWN_LOOK
    Ahead none = {c, 0, 0}; for (int from = (last - 1) / STRETCH * STRETCH; from >= low; from -= STRETCH) { for (int i = 0; i < count; i++) aim(i); look(Z, c, b, f, count, from, std::min(last - from, (int)STRETCH)); for (int i = 0; i < count; i++) settle(c, b[i], f[i], hope[i].less, from, none, 0); }
#else
    if (count <= 2) tile_rows(b[0].nq, b[count - 1].nq); bool fresh = true; float owed = .5f; Ahead next = {c, (last - 1) / SPAN * SPAN, 0};
    for (int from = next.from; from >= low; from -= SPAN) {
        next.to = std::max(low, from - 2 * SPAN); for (int i = 0; i < count; i++) { for (int r = 0; r < b[i].nq; r++) f[i].see[r] = (1 << std::max(0, std::min((int)SPAN, b[i].start[r] / 64 - from))) - 1; if (fresh) aim(i); }
        owed += .95f * (LINES / 4) / (SPAN * HD / 32 * ((count + 1) / 2)); const int share = (int)owed; owed -= share; block(Z, c, b, f, count, from, next, share);      // the same number after every step of a block, so that nothing has to be guessed
        if ((fresh = from % STRETCH == 0)) { const int fours = next.all(); for (int i = 0; i < count; i++) settle(c, b[i], f[i], hope[i].less, from, next, fours / count); next.more(fours); }
    }
    tile_rows(16, 16);
#endif
}
#undef STEP
#undef FOUR
#undef ZERO
#undef STORE
