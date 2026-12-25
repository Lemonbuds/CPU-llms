// Attention over the old slots of a long context by a sample of them. Included by far.h; the slots are in halves (halves.h).
//
// Behind a long context the weight of a query on its old slots is spread thinly over nearly all of them, so none can be left out unseen. But they need not all be
// added up. Here every slot takes part with odds in proportion to its weight: the total weight is cut into lots, and a slot of a third of a lot takes part once in
// three times, for a whole lot. The sums are right on average. A slot of a lot or more always takes part, with its exact weight.
//
// The odds come from the upper halves of the keys, 4 bits a number, which know a score within about half a nat. They are a quarter of the bytes, and the only ones
// that are read for all slots. Slots of less than a lot all count the same, so the upper halves of their values are just added up as whole numbers.
//
// Who takes part is settled by a number that each slot has for good: it takes part if its odds are higher. So a query gets the same result in any company, however
// the work is shared out. The numbers are multiples of the golden section, spread evenly wherever one starts, and each unit of 64 slots starts at a scrambled place
// of the table: a text that repeats in step with them would be misjudged otherwise.
//
// The method is that of bonsai/older.h in engines/ternary.
//
// Order of a call: queries [from, to) of a head of keys each go through ask(), then near() of far.h for the newest slots, guess() and cut(). When all are there
// the old slots can be shared out: look() for each part. At last sampled_means().
#pragma once

namespace far_ {
enum { TURNS = 64, UNITS_AT = 1024, GUESS = 16 };                                  // units whose numbers the table has; units of a score in an octave, at most; units of the context that the first guess looks at

// The numbers of the slots, as how far below a lot their weight may be: -log2(number). A unit's 64 can start anywhere.
struct Numbers {
    alignas(64) int16_t of[TURNS * SLOTS + SLOTS], twice[TURNS * SLOTS + SLOTS][2];      // in units of 1 / UNITS_AT octaves; and each two times, for a broadcast of 32 bits
    Numbers() {
        for (int s = 0; s < TURNS * SLOTS + SLOTS; s++) {
            const double x = (s + .5) * 0.6180339887498949, part = std::max(x - floor(x), 1e-5);
            of[s] = twice[s][0] = twice[s][1] = (int16_t)std::min(32767., round(-UNITS_AT * log2(part)));
        }
    }
    static int start(int head, int unit) {                                        // one of 4,096 places, as good as drawn
        uint64_t x = ((uint64_t)(uint32_t)head << 32 | (uint32_t)unit) * 0x9E3779B97F4A7C15ull;
        x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ull, x = (x ^ x >> 27) * 0x94D049BB133111EBull;
        return (int)((x ^ x >> 31) % (TURNS * SLOTS));
    }
};
static inline const Numbers &numbers() { static const Numbers n; return n; }

// Queries go in batches of 32, two groups of 16. _mm512_packs_epi32 of the scores of both groups leaves them in this order: bit b of a row of the batch is query order(b).
constexpr int order(int bit) { return 16 * (bit >> 2 & 1) + 4 * (bit >> 3) + (bit & 3); }
constexpr int place_of(int query) { return query % 16 / 4 * 8 + query / 16 * 4 + query % 4; }                                // the reverse

struct Asked {                                                                    // the queries of a call: each made by the thread that owns it, then read by all
    alignas(64) int8_t q[MAX_Q / 16][2][16][64];                                   // for the byte as it is and for its lower half moved up: four dimensions of 16 queries side by side
    alignas(64) int16_t lot[MAX_Q / 32][32], shift[MAX_Q / 32][32];                // the score of a lot, and how often the units of an octave were halved, in the order of packs
    alignas(64) int16_t exact[MAX_Q][HD];                                          // the queries in 16 bits, in the order of spot()
    alignas(64) float per[MAX_Q], zero[MAX_Q], worth[MAX_Q], guess[MAX_Q], inverse[MAX_Q];      // units of an octave; the score of weight 1; the weight of a lot; a guess of all weights; octaves of a unit of `exact`
    int32_t offset[MAX_Q], lift[MAX_Q];                                           // what 8 steps in every dimension give with `exact`; what 128 in every byte gives with q
    void copy(const Asked &x, int from, int to) {                                  // queries [from, to) of x
        const size_t n = to - from;
        for (int i = from; i < to; i++) {
            for (int half = 0; half < 2; half++) for (int k = 0; k < 16; k++) memcpy(&q[i / 16][half][k][4 * (i % 16)], &x.q[i / 16][half][k][4 * (i % 16)], 4);
            lot[i / 32][place_of(i % 32)] = x.lot[i / 32][place_of(i % 32)], shift[i / 32][place_of(i % 32)] = x.shift[i / 32][place_of(i % 32)];
        }
        memcpy(exact[from], x.exact[from], n * sizeof exact[0]), memcpy(per + from, x.per + from, n * 4), memcpy(zero + from, x.zero + from, n * 4), memcpy(worth + from, x.worth + from, n * 4);
        memcpy(guess + from, x.guess + from, n * 4), memcpy(inverse + from, x.inverse + from, n * 4), memcpy(offset + from, x.offset + from, n * 4), memcpy(lift + from, x.lift + from, n * 4);
    }
    void nobody(int from) { for (int i = from; i % 32; i++) lot[i / 32][place_of(i % 32)] = 32767, shift[i / 32][place_of(i % 32)] = 0; }      // the queries behind the last one, which take no slot
};
struct Taken {                                                                    // the sums of the queries over a part of the slots
    alignas(64) uint16_t few[MAX_Q][HD]; uint32_t light[MAX_Q][HD];                // of the upper halves of the values of slots of less than a lot, the last ones and those before
    alignas(64) float big[MAX_Q][HD];                                              // of the slots of a lot or more: weight times number + 8 steps, in the order of spot()
    alignas(64) int32_t list[MAX_Q][16];                                           // slots of less than a lot that are still to be added
    alignas(64) int next[MAX_Q], count[MAX_Q]; float heavy[MAX_Q];                 // the free place in `list`; slots in few and light; weight of the slots in big
    void clear(int from, int to) {                                                // queries [from, to), multiples of 32
        const size_t n = to - from;
        memset(few[from], 0, n * sizeof few[0]), memset(light[from], 0, n * sizeof light[0]), memset(big[from], 0, n * sizeof big[0]), memset(count + from, 0, n * 4), memset(heavy + from, 0, n * 4);
        for (int i = from; i < to; i++) next[i] = 16 * i;
    }
};
enum { TAKEN = 6144, WHOLE = 1 << 15 };                                            // slots that a thread can note down before it adds them up: a cell takes 2,048 at most
struct Desk {                                                                     // a thread's own
    alignas(64) int32_t x[2][4][2][16][16]; uint8_t up[2][LINES]; int16_t below[SLOTS][32]; uint32_t take[2][SLOTS];      // below: the numbers of the unit in hand
    alignas(64) uint16_t who[TAKEN], who_whole[TAKEN]; int32_t where[TAKEN], where_whole[TAKEN];      // slots that were taken: the query, + WHOLE for a lot or more; the bytes before the line of the key. _whole: these alone
    int many = 0, many_whole = 0, fetched = 0;                                     // fetched: for how many of the latter all lines have been asked for
};

// ---- the queries. Those of a call are in q, [nq][HD]. W gets their products with the grid, and empty sums.
static inline void own_queries(Work &W, const Grid &grid, const float *q, int from, int to) {
    __m512 g[HD / 16];
    for (int j = 0; j < HD; j += 16) g[j / 16] = _mm512_div_ps(_mm512_set1_ps(SCORE), _mm512_loadu_ps(grid.k + j));
    for (int i = from; i < to; i++) {
        for (int j = 0; j < HD; j += 16) _mm512_store_ps(W.qf[i] + j, _mm512_mul_ps(_mm512_loadu_ps(q + (size_t)i * HD + j), g[j / 16])), _mm512_store_ps(W.sum[i] + j, _mm512_setzero_ps());
        W.total[i] = W.near[i] = 0;
    }
}
// Query i for the products. A score is the sum of query times key over all numbers n = s (h - 8) + l of the key, of which only the upper half h is known. The byte of
// two upper halves is multiplied by `one`, and its lower half, moved up, by `two`: 16 one is the query times the steps for the dimensions from 64 on, and
// one + 16 two that for those before. units: of an octave.
static inline void code(Asked &A, const Work &W, const Steps &steps, int i, float units) {
    const __m512 u = _mm512_set1_ps(units), sixteenth = _mm512_set1_ps(1.f / 16);
    __m512 all = _mm512_setzero_ps();
    int sum = 0, sum_two = 0;
    const auto z = [&](int j) { return _mm512_mul_ps(_mm512_load_ps(W.qf[i] + j), _mm512_load_ps(steps.size + j)); };
    for (int j = 0; j < 64; j += 16) {
        const __m512i one = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_mul_ps(z(j + 64), u), sixteenth));
        const __m512 low = _mm512_mul_ps(z(j), u);                                 // units are powers of two: no error
        const __m512i two = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_sub_ps(low, _mm512_cvtepi32_ps(one)), sixteenth));
        alignas(16) int8_t b[2][16];
        _mm_store_si128((__m128i *)b[0], _mm512_cvtsepi32_epi8(one)), _mm_store_si128((__m128i *)b[1], _mm512_cvtsepi32_epi8(two));
        for (int half = 0; half < 2; half++) for (int k = 0; k < 16; k += 4) memcpy(&A.q[i / 16][half][(j + k) / 4][4 * (i % 16)], b[half] + k, 4);
        for (int k = 0; k < 16; k++) sum += b[0][k], sum_two += b[1][k];
        all = _mm512_add_ps(all, _mm512_add_ps(_mm512_load_ps(W.qf[i] + j), _mm512_load_ps(W.qf[i] + j + 64)));
    }
    A.per[i] = units, A.lift[i] = 128 * (sum + sum_two), A.zero[i] = (float)(8 * sum) - .5f * (float)(17 * sum + 16 * sum_two) + .5f * (units * _mm512_reduce_add_ps(all));      // the lower halves count with their mean, (s - 1) / 2
}
static inline void ask(Asked &A, const Work &W, const Steps &steps, int from, int to) {
    for (int i = from; i < to; i++) {
        __m512 top = _mm512_setzero_ps(), most = top;
        for (int j = 0; j < HD; j += 16) {
            const __m512 x = _mm512_abs_ps(_mm512_load_ps(W.qf[i] + j));
            most = _mm512_max_ps(most, x), top = _mm512_max_ps(top, _mm512_mul_ps(x, _mm512_load_ps(steps.size + j)));
        }
        const float largest = std::max(1e-9f, _mm512_reduce_max_ps(most)), step = std::max(1e-9f, _mm512_reduce_max_ps(top));
        int offset = 0;
        for (int j = 0; j < HD; j += 16) {
            alignas(64) int32_t x[16];
            _mm512_store_si512(x, _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(W.qf[i] + j), _mm512_set1_ps(32000 / largest))));
            int16_t *const e = A.exact[i] + (UNPACKED ? j / 64 * 64 + j % 64 / 2 : j), *const f = e + (UNPACKED ? 32 : 8);      // spot() takes dimensions in eights
            for (int k = 0; k < 8; k++) e[k] = (int16_t)x[k], f[k] = (int16_t)x[8 + k];
            for (int k = 0; k < 16; k++) offset += 8 * steps.of[j + k] * x[k];
        }
        A.offset[i] = offset, A.inverse[i] = largest / 32000;
        float units = UNITS_AT;
        while (units * step > 1890) units /= 2;                                    // until `one` and `two` fit in bytes
        code(A, W, steps, i, units);
    }
}
// Of each byte 16 times the lower half less 8, as a signed number; and the upper half.
FAR_AI __m512i moved_up(__m512i x) {
#if defined(__GFNI__) && defined(__AVX512F__)
    return _mm512_gf2p8affine_epi64_epi8(x, _mm512_set1_epi64(0x0000000001020408), 0x80);
#else
    return _mm512_xor_si512(_mm512_slli_epi16(_mm512_and_si512(x, _mm512_set1_epi8(15)), 4), _mm512_set1_epi8((char)0x80));
#endif
}
FAR_AI __m512i upper_halves(__m512i x) {
#if defined(__GFNI__) && defined(__AVX512F__)
    return _mm512_gf2p8affine_epi64_epi8(x, _mm512_set1_epi64(0x1020408000000000), 0);
#else
    return _mm512_and_si512(_mm512_srli_epi16(x, 4), _mm512_set1_epi8(15));
#endif
}
// Scores of 16 queries for the 64 slots of a unit: x[slot][query].
static inline void half_scores(const int8_t (*q)[16][64], const uint8_t *k, int32_t (*x)[16]) {
    alignas(64) uint8_t up[LINES];
    for (int s = 0; s < LINES; s += 64) _mm512_store_si512(up + s, moved_up(_mm512_loadu_si512(k + s)));
    _tile_loadd(6, q[0], 64);
    _tile_loadd(7, q[1], 64);
    for (int s = 0; s < 4; s++) {
        _tile_zero(0);
        _tile_loadd(4, k + 1024 * s, 64);
        TILE_DPBSSD_LOW(0, 4, 6);
        _tile_loadd(5, up + 1024 * s, 64);
        TILE_DPBSSD_LOW(0, 5, 7);
        _tile_stored(0, x[16 * s], 64);
    }
    FAR_BAR;
}
// The first guess of the total weight of queries [from, to): a few of the units [first, first + units), and W.near, what the newest slots have.
static inline void guess(Asked &A, const Work &W, const uint8_t *base, int first, int units, int from, int to) {
    const int some = std::min(units, (int)GUESS);
    alignas(64) int32_t x[SLOTS][16];
    for (int g = from / 16; g < (to + 15) / 16; g++) {
        const int i0 = std::max(from, 16 * g), i1 = std::min(to, 16 * g + 16);
        alignas(64) float one[16] = {}, zero[16] = {}, t[16];
        for (int i = i0; i < i1; i++) one[i % 16] = 1 / A.per[i], zero[i % 16] = A.zero[i];
        __m512 sum = _mm512_setzero_ps();
        for (int u = 0; u < some; u++) {
            half_scores(A.q[g], base + (size_t)(first + (2 * u + 1) * units / (2 * some)) * UNIT, x);
            for (int s = 0; s < SLOTS; s++) sum = _mm512_add_ps(sum, power2(_mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_load_si512(x[s])), _mm512_load_ps(zero)), _mm512_load_ps(one))));
        }
        _mm512_store_ps(t, sum);
        for (int i = i0; i < i1; i++) A.guess[i] = std::fma(t[i % 16], some ? (float)units / some : 0, W.near[i]);
    }
}
// What a lot is worth to queries [from, to), and from which score on a slot has one.
static inline void cut(Asked &A, const Work &W, const Steps &steps, float lots, int from, int to) {
    __m512 error[HD / 16];                                                        // mean square of what the upper half of a key does not know, by dimension
    for (int j = 0; j < HD; j += 16) { const __m512 s = _mm512_load_ps(steps.size + j); error[j / 16] = _mm512_div_ps(_mm512_fmsub_ps(s, s, _mm512_set1_ps(1)), _mm512_set1_ps(12)); }
    for (int i = from; i < to; i++) {
        __m512 var = _mm512_setzero_ps();
        for (int j = 0; j < HD; j += 16) { const __m512 q = _mm512_load_ps(W.qf[i] + j); var = _mm512_fmadd_ps(_mm512_mul_ps(q, q), error[j / 16], var); }
        A.worth[i] = A.guess[i] / lots;
        // A sum of 2^score is too large if the scores have errors: by ln(2) / 2 octaves times their mean square if these did not depend on the scores. 0.6 of that is right on real queries.
        const float level = std::fma(.6f * .34657359f, _mm512_reduce_add_ps(var), same::log2(A.worth[i]));
        while (std::fma(level, A.per[i], A.zero[i]) > 32000 && A.per[i] > 1) code(A, W, steps, i, A.per[i] / 2);
        int16_t &shift = A.shift[i / 32][place_of(i % 32)];
        shift = 0;
        for (float x = UNITS_AT; x > A.per[i]; x /= 2) shift++;
        A.lot[i / 32][place_of(i % 32)] = (int16_t)std::max(-32000.f, std::min(32700.f, roundf(std::fma(level, A.per[i], A.zero[i]))));
    }
}

// ---- the old slots
// Blocks [block, blocks) of BLOCK units from `first` on, for queries [from, to), which are multiples of 32.
struct Look { const Asked *of; Taken *sums; const uint8_t *base; const Steps *steps; int head, first, blocks, block, from, to; };

// What is taken, one slot after the other: a reference for tests. line: of the slot's key.
static inline void take_plainly(const Look &m, int i, const uint8_t *line, bool whole) {
    const Asked &A = *m.of;
    Taken &S = *m.sums;
    const Steps &steps = *m.steps;
    const uint8_t *const v = line + 2 * LINES;
    if (!whole) {
        for (int j = 0; j < 64; j++) S.light[i][j] += v[j] & 15, S.light[i][j + 64] += v[j] >> 4;
        S.count[i]++;
        return;
    }
    const auto number = [](const uint8_t *high, int step, int d, int flip) { const int up = d / 64 * 4; return ((high[d % 64] >> up & 15) ^ (up ? flip : 0)) * step + (high[LINES + d % 64] >> up & 15); };      // + 8 steps
    int score = 0;
    for (int w = 0; w < HD; w++) score += A.exact[i][w] * number(line, steps.of[spot(w)], spot(w), 8);
    const float e = _mm512_cvtss_f32(power2(_mm512_set1_ps((float)(score - A.offset[i]) * A.inverse[i])));
    S.heavy[i] += e;
    for (int w = 0; w < HD; w++) S.big[i][w] = std::fma(e, (float)number(v, steps.of[HD + spot(w)], spot(w), 0), S.big[i][w]);
}
template <class Stop> static void look_plainly(Look &m, Stop &&stop) {
    const Asked &A = *m.of;
    const Numbers &N = numbers();
    alignas(64) int32_t x[2][SLOTS][16];
    const auto fit = [](int x) { return std::max(-32768, std::min(32767, x)); };
    while (m.block < m.blocks) {
        for (int u = m.first + m.block * BLOCK; u < m.first + (m.block + 1) * BLOCK; u++) {
            const uint8_t *const k = m.base + (size_t)u * UNIT;
            const int16_t *const number = N.of + Numbers::start(m.head, u);
            for (int b = m.from / 32; b < m.to / 32; b++) {
                half_scores(A.q[2 * b], k, x[0]), half_scores(A.q[2 * b + 1], k, x[1]);
                for (int s = 0; s < SLOTS; s++) for (int i = 0; i < 32; i++) {
                    const int score = fit(x[i / 16][s][i % 16]), lot = A.lot[b][place_of(i)];
                    if (fit(score + (number[s] >> A.shift[b][place_of(i)])) > lot) take_plainly(m, 32 * b + i, k + 64 * s, score >= lot);
                }
            }
        }
        m.block++;
        if (stop(m)) return;
    }
}

static FAR_AI void widen_few(Taken &S, int i) {
    uint32_t *const to = S.light[i];
    const uint16_t *const from = S.few[i];
    for (int j = 0; j < HD; j++) to[j] += from[j];
    memset(S.few[i], 0, sizeof S.few[i]);
}
#ifdef __AVX512F__
// The first n slots in the list of query i.
static inline void add_light(Taken &S, const uint8_t *base, int i, int n) {
    __m512i a = _mm512_setzero_si512(), b = a;
    const __m512i low = _mm512_set1_epi8(15);
    const int32_t *const at = S.list[i];
#define FAR_ONE(j) { const __m512i x = _mm512_loadu_si512(base + 2 * LINES + at[j]); a = _mm512_add_epi8(a, _mm512_and_si512(x, low)), b = _mm512_add_epi8(b, upper_halves(x)); }
    if (n == 16) { FAR_ONE(0) FAR_ONE(1) FAR_ONE(2) FAR_ONE(3) FAR_ONE(4) FAR_ONE(5) FAR_ONE(6) FAR_ONE(7) FAR_ONE(8) FAR_ONE(9) FAR_ONE(10) FAR_ONE(11) FAR_ONE(12) FAR_ONE(13) FAR_ONE(14) FAR_ONE(15) }
    else for (int j = 0; j < n; j++) FAR_ONE(j)
#undef FAR_ONE
    uint16_t *const s = S.few[i];
    const auto more = [&](int j, __m256i x) { _mm512_store_si512(s + j, _mm512_add_epi16(_mm512_load_si512(s + j), _mm512_cvtepu8_epi16(x))); };
    more(0, _mm512_castsi512_si256(a)), more(32, _mm512_extracti64x4_epi64(a, 1)), more(64, _mm512_castsi512_si256(b)), more(96, _mm512_extracti64x4_epi64(b, 1));
    if (((S.count[i] += n) & 4080) == 4080) widen_few(S, i);                       // 15 * 4096 fit in 16 bits
}
// A slot of a lot or more of query i: weight and values from both halves. k: the line of its key.
static FAR_AI void add_whole(const Look &m, int i, const uint8_t *k) {
    Taken &S = *m.sums;
    const __m512i low = _mm512_set1_epi8(15);
    const auto numbers16 = [&](const uint8_t *line, __m512i flip, int kv, __m512i *x) {      // four vectors of numbers + 8 steps
        const __m512i h = _mm512_loadu_si512(line), l = _mm512_loadu_si512(line + LINES);
        const __m512i h0 = _mm512_and_si512(h, low), h1 = _mm512_xor_si512(upper_halves(h), flip), l0 = _mm512_and_si512(l, low), l1 = upper_halves(l);
        const auto pair = [&](int i) { return _mm512_load_si512(m.steps->pair[kv] + 64 * i); };
        x[0] = _mm512_maddubs_epi16(_mm512_unpacklo_epi8(h0, l0), pair(0)), x[1] = _mm512_maddubs_epi16(_mm512_unpackhi_epi8(h0, l0), pair(1));
        x[2] = _mm512_maddubs_epi16(_mm512_unpacklo_epi8(h1, l1), pair(2)), x[3] = _mm512_maddubs_epi16(_mm512_unpackhi_epi8(h1, l1), pair(3));
    };
    const int16_t *const q = m.of->exact[i];
    float *const s = S.big[i];
    __m512i x[4];
    numbers16(k, _mm512_set1_epi8(8), 0, x);
    const __m512i a = _mm512_dpwssd_epi32(_mm512_madd_epi16(x[0], _mm512_load_si512(q)), x[1], _mm512_load_si512(q + 32));
    const __m512i b = _mm512_dpwssd_epi32(_mm512_madd_epi16(x[2], _mm512_load_si512(q + 64)), x[3], _mm512_load_si512(q + 96));
    const __m512 e = power2(_mm512_set1_ps((float)(_mm512_reduce_add_epi32(_mm512_add_epi32(a, b)) - m.of->offset[i]) * m.of->inverse[i]));
    S.heavy[i] += _mm512_cvtss_f32(e);
    numbers16(k + 2 * LINES, _mm512_setzero_si512(), 1, x);
    for (int v = 0; v < 4; v++) {
        const __m512 y0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(x[v]))), y1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(x[v], 1)));
        _mm512_store_ps(s + 32 * v, _mm512_fmadd_ps(e, y0, _mm512_load_ps(s + 32 * v))), _mm512_store_ps(s + 32 * v + 16, _mm512_fmadd_ps(e, y1, _mm512_load_ps(s + 32 * v + 16)));
    }
}
#endif

#ifdef __AMX_TILE__
// What has been noted down goes to the lists of the queries. The slots of a lot or more wait here once more until their other lines have come: this adds those of the
// time before.
static inline void sort_out(const Look &m, Desk &D) {
    Taken &S = *m.sums;
    int all = 0, whole = D.many_whole;
    for (int j = 0; j < D.many; j += 32) {                                          // the two kinds part; the first one stays in place
        const uint32_t now = D.many - j < 32 ? (1u << (D.many - j)) - 1 : ~0u;
        const __m512i i = _mm512_loadu_si512(D.who + j), a = _mm512_loadu_si512(D.where + j), b = _mm512_loadu_si512(D.where + j + 16);
        const uint32_t w = _cvtmask32_u32(_mm512_movepi16_mask(i)) & now, l = now & ~w;
        const auto to = [&](uint32_t part, __m512i who, uint16_t *q, int32_t *at) {
            _mm512_storeu_si512(q, _mm512_maskz_compress_epi16(part, who)), _mm512_storeu_si512(at, _mm512_maskz_compress_epi32((__mmask16)part, a));
            _mm512_storeu_si512(at + __builtin_popcount(part & 0xffff), _mm512_maskz_compress_epi32((__mmask16)(part >> 16), b));
        };
        to(l, i, D.who + all, D.where + all), all += __builtin_popcount(l);
        if (w) to(w, _mm512_and_si512(i, _mm512_set1_epi16(WHOLE - 1)), D.who_whole + whole, D.where_whole + whole), whole += __builtin_popcount(w);
    }
    D.many = 0;
    for (int j = 0; j < all; j++) {
        const int i = D.who[j], n = S.next[i] + 1;
        S.list[0][n - 1] = D.where[j];
        if (__builtin_expect(n % 16 == 0, 0)) add_light(S, m.base, i, 16), S.next[i] = n - 16; else S.next[i] = n;
    }
    for (int j = 0; j < D.fetched; j++) add_whole(m, D.who_whole[j], m.base + D.where_whole[j]);
    int n = 0;
    for (int j = D.fetched; j < whole; j++, n++) {
        const int at = D.where_whole[j];
        D.who_whole[n] = D.who_whole[j], D.where_whole[n] = at;
        _mm_prefetch(m.base + at + LINES, _MM_HINT_T0), _mm_prefetch(m.base + at + 3 * LINES, _MM_HINT_T0);
    }
    D.many_whole = D.fetched = n;
}
// A cell: a batch of queries against the 64 slots of a unit. unit: of the context; from: where its slots start in the table of numbers.
struct SampleCell { int batch, unit, from; };
// Writes down what a cell takes, from its scores and the masks of its slots.
static FAR_AI void note(const Look &m, Desk &D, int P, const SampleCell &cell) {
    const uint32_t *const take = D.take[P];
    const int32_t (*const x)[2][16][16] = D.x[P];
    const __m512i under = _mm512_sub_epi16(_mm512_load_si512(m.of->lot[cell.batch]), _mm512_set1_epi16(1));
    uint64_t any = 0;
    for (int j = 0; j < 4; j++) { const __m512i t = _mm512_load_si512(take + 16 * j); any |= (uint64_t)_cvtmask16_u32(_mm512_test_epi32_mask(t, t)) << 16 * j; }
    static constexpr struct Order { alignas(64) uint16_t of[32]; constexpr Order() : of() { for (int i = 0; i < 32; i++) of[i] = (uint16_t)order(i); } } to;
    const __m512i ids = _mm512_add_epi16(_mm512_load_si512(to.of), _mm512_set1_epi16((short)(32 * cell.batch))), mark = _mm512_set1_epi16((short)WHOLE);
    int n = D.many;
    for (; any; any &= any - 1) {
        const int s = (int)__builtin_ctzll(any), at = cell.unit * UNIT + 64 * s;
        const uint32_t t = take[s];
        const __m512i a = _mm512_set1_epi32(at);
        _mm_prefetch(m.base + at + 2 * LINES, _MM_HINT_T1);
        const __m512i y = _mm512_packs_epi32(_mm512_load_si512(x[s / 16][0][s % 16]), _mm512_load_si512(x[s / 16][1][s % 16]));
        _mm512_storeu_si512(D.who + n, _mm512_maskz_compress_epi16(t, _mm512_ternarylogic_epi32(ids, _mm512_subs_epi16(under, y), mark, 0xf8)));      // ids | (y >= lot ? WHOLE : 0)
        _mm512_storeu_si512(D.where + n, a), _mm512_storeu_si512(D.where + n + 16, a), n += __builtin_popcount(t);
    }
    D.many = n;
}
static FAR_AI void numbers_below(Desk &D, int from) {                             // of a unit, a vector for each slot
    const Numbers &N = numbers();
    for (int s = 0; s < SLOTS; s++) { int32_t two; memcpy(&two, N.twice[from + s], 4), _mm512_store_si512(D.below[s], _mm512_set1_epi32(two)); }
}
// Which of the queries take slot r of a cell: a bit for each, in the order of packs.
template <bool EVEN> static FAR_AI __mmask32 decide(const Desk &D, const int32_t (*x)[2][16][16], int r, const __m512i &lot, const __m512i &shift) {
    const __m512i y = _mm512_packs_epi32(_mm512_load_si512(x[r / 16][0][r % 16]), _mm512_load_si512(x[r / 16][1][r % 16])), e = _mm512_load_si512(D.below[r]);
    return _mm512_cmpgt_epi16_mask(_mm512_adds_epi16(y, EVEN ? e : _mm512_srlv_epi16(e, shift)), lot);
}
static inline bool even(const Asked &A, int batch) { const __m512i x = _mm512_load_si512(A.shift[batch]); return !_cvtmask16_u32(_mm512_test_epi32_mask(x, x)); }      // no units halved in the batch

// A cell with its products, and side by side with them other work. The two products of a sum are four apart, because a product must not wait for one of the three
// before it. A tile is loaded right before its first product and set to zero right after its last. On a core that nobody else uses, loading two or three products
// ahead is up to 2% faster, but beside another program on the other half of the core this order is: by 10% with 8 or more positions. The queries go past the first
// cache, which has no room for them. Meanwhile the slots of the cell `one` before are decided, eight products after their scores were stored or later, and those
// that the cell `two` before that one takes are noted down.
// k: the upper halves of the keys, up: moved_up() of them, q: the queries.
// AT_ONCE: how many lines of the next unit's keys are moved up, and how many of a later one's asked for, beside each product. EDGE: where one of the three
// cells is missing. EVEN: no units halved in the batch of `one`.
template <bool EDGE, bool EVEN, int AT_ONCE> static FAR_AI void sample_cell(const Look &m, Desk &D, int P, const uint8_t *__restrict k, const uint8_t *__restrict up, const int8_t *__restrict q,
        const SampleCell &one, const SampleCell &two, const uint8_t *next, uint8_t *next_up, const char *soon, bool is, bool had, bool old) {
    const bool IS = !EDGE || is, HAD = !EDGE || had, OLD = !EDGE || old;
    int32_t (*const x)[2][16][16] = D.x[P], (*const before)[2][16][16] = D.x[P ^ 1];
    uint32_t *const take = D.take[P ^ 1];
    const __m512i lot = _mm512_load_si512(m.of->lot[one.batch]), shift = _mm512_load_si512(m.of->shift[one.batch]);
#define FAR_ROW(r) _store_mask32((__mmask32 *)take + (r), decide<EVEN>(D, before, r, lot, shift));
#define FAR_VEC(p) { \
        if (HAD) { FAR_ROW(4 * p) FAR_ROW(4 * p + 1) FAR_ROW(4 * p + 2) FAR_ROW(4 * p + 3) } \
        for (int i = p * AT_ONCE; i < (p + 1) * AT_ONCE; i++) { _mm512_store_si512(next_up + 64 * i, moved_up(_mm512_loadu_si512(next + 64 * i))); _mm_prefetch(soon + 64 * i, _MM_HINT_T1); } \
        FAR_BAR; }
    if (HAD) _tile_stored(0, before[2][0], 64);
    if (IS) { _tile_zero(0); _tile_loadd(6, k, 64); _tile_stream_loadd(4, q, 64); _tile_dpbssd(0, 6, 4); } FAR_VEC(0)
    if (HAD) _tile_stored(1, before[2][1], 64);
    if (IS) { _tile_zero(1); _tile_stream_loadd(5, q + 2048, 64); _tile_dpbssd(1, 6, 5); _tile_zero(6); } FAR_VEC(1)
    if (HAD) _tile_stored(2, before[3][0], 64);
    if (IS) { _tile_zero(2); _tile_loadd(7, k + 1024, 64); _tile_dpbssd(2, 7, 4); _tile_zero(4); } FAR_VEC(2)
    if (HAD) _tile_stored(3, before[3][1], 64);
    if (IS) { _tile_zero(3); _tile_dpbssd(3, 7, 5); _tile_zero(5); _tile_zero(7); } FAR_VEC(3)
    if (IS) { _tile_loadd(6, up, 64); _tile_stream_loadd(4, q + 1024, 64); _tile_dpbssd(0, 6, 4); } FAR_VEC(4)
    if (IS) { _tile_stream_loadd(5, q + 3072, 64); _tile_dpbssd(1, 6, 5); _tile_zero(6); } FAR_VEC(5)
    if (IS) { _tile_loadd(7, up + 1024, 64); _tile_dpbssd(2, 7, 4); } FAR_VEC(6)
    if (IS) { _tile_dpbssd(3, 7, 5); _tile_zero(7); } FAR_VEC(7)
    if (OLD) note(m, D, P, two);
    if (IS) { _tile_stored(0, x[0][0], 64); _tile_zero(0); _tile_loadd(6, up + 2048, 64); _tile_dpbssd(0, 6, 4); } FAR_VEC(8)
    if (IS) { _tile_stored(1, x[0][1], 64); _tile_zero(1); _tile_dpbssd(1, 6, 5); _tile_zero(6); } FAR_VEC(9)
    if (IS) { _tile_stored(2, x[1][0], 64); _tile_zero(2); _tile_loadd(7, up + 3072, 64); _tile_dpbssd(2, 7, 4); _tile_zero(4); } FAR_VEC(10)
    if (IS) { _tile_stored(3, x[1][1], 64); _tile_zero(3); _tile_dpbssd(3, 7, 5); _tile_zero(5); _tile_zero(7); } FAR_VEC(11)
    if (IS) { _tile_loadd(6, k + 2048, 64); _tile_stream_loadd(4, q, 64); _tile_dpbssd(0, 6, 4); } FAR_VEC(12)
    if (IS) { _tile_stream_loadd(5, q + 2048, 64); _tile_dpbssd(1, 6, 5); _tile_zero(6); } FAR_VEC(13)
    if (IS) { _tile_loadd(7, k + 3072, 64); _tile_dpbssd(2, 7, 4); _tile_zero(4); } FAR_VEC(14)
    if (IS) { _tile_dpbssd(3, 7, 5); _tile_zero(5); _tile_zero(7); } FAR_VEC(15)
#undef FAR_VEC
#undef FAR_ROW
}
// Units outside, batches inside. After the last cell two more steps finish the cells under way.
template <class Stop> static void look_cells(Look &m, Desk &D, Stop &&stop) {
    enum { AHEAD = 8, ROOM = TAKEN - 2048 - 64 };                                  // units between the one in hand and the one that is asked for
    const Asked &A = *m.of;
    const int b0 = m.from / 32, b1 = m.to / 32, start = m.first + m.block * BLOCK, units = (m.blocks - m.block) * BLOCK, at_once = b1 - b0 == 1 ? 4 : b1 - b0 < 4 ? 2 : 1;
    if (!units || b0 == b1) { m.block = m.blocks; return; }
    const auto unit = [&](int u) { return m.base + (size_t)(start + std::min(u, units - 1)) * UNIT; };
    bool flat[MAX_Q / 32];
    for (int b = b0; b < b1; b++) flat[b] = even(A, b);
    for (int l = 0; l < LINES; l += 64) _mm512_store_si512(D.up[0] + l, moved_up(_mm512_loadu_si512(unit(0) + l)));
    const int8_t *q = A.q[2 * b0][0][0];
    const uint8_t *k = unit(0);
    SampleCell one = {b0, start, 0}, two = one, now = one;
    for (int c = 0, u = 0, b = b0, cells = units * (b1 - b0); c < cells + 2; c++) {
        const bool is = c < cells;
        const int P = c & 1, line = (b - b0) * 16 * at_once * 64;
        const uint8_t *const next = unit(u + 1);
        if (is) k = unit(u), q = A.q[2 * b][0][0], now = {b, start + u, Numbers::start(m.head, start + u)};
        const bool edge = c < 2 || !is, ahead = u + 1 < units && line < LINES;
#define FAR_CELL(...) sample_cell<__VA_ARGS__>(m, D, P, k, D.up[u & 1], q, one, two, next + line, D.up[~u & 1] + line, (const char *)unit(u + AHEAD) + line, is, c >= 1 && c <= cells, c >= 2)
#define FAR_CELLS(EDGE, AT_ONCE) { if (flat[one.batch]) FAR_CELL(EDGE, true, AT_ONCE); else FAR_CELL(EDGE, false, AT_ONCE); }
        if (edge) { if (!ahead) FAR_CELLS(true, 0) else if (at_once == 1) FAR_CELLS(true, 1) else if (at_once == 2) FAR_CELLS(true, 2) else FAR_CELLS(true, 4) }
        else { if (!ahead) FAR_CELLS(false, 0) else if (at_once == 1) FAR_CELLS(false, 1) else if (at_once == 2) FAR_CELLS(false, 2) else FAR_CELLS(false, 4) }
#undef FAR_CELLS
#undef FAR_CELL
        if (c >= 2 && (two.batch == b1 - 1 || D.many + D.many_whole > ROOM)) do sort_out(m, D); while (D.many_whole > ROOM);
        if (is && b == b0) numbers_below(D, now.from);                             // the next cell decides the first one of this unit
        two = one, one = now;
        if (is && ++b == b1) {
            b = b0, u++;
            if (u % BLOCK == 0) { m.block++; if (stop(m)) cells = c + 1; }
        }
    }
    sort_out(m, D), sort_out(m, D);
}
#else
}
#include "sample_plain.h"
namespace far_ {
#endif

// Works on m until it is done, or until stop(m) says so at the end of a block. The one that ends it (m.block == m.blocks) also ends the sums of its queries.
template <class Stop> static void look(Look &m, Desk &D, Stop &&stop) {
    look_cells(m, D, stop);
    if (m.block < m.blocks) return;
    Taken &S = *m.sums;
    for (int i = m.from; i < m.to; i++) {
        if (S.next[i] % 16) add_light(S, m.base, i, S.next[i] % 16), S.next[i] = 16 * i;
        widen_few(S, i);
    }
}
// out[i] = the mean of the values for queries [from, to): the sums over the newest slots in W, those over the old ones in the parts that shared them.
static inline void sampled_means(const Grid &grid, const Steps &steps, const Asked &A, const Work &W, const Taken *const *part, int parts, float *out, int from, int to) {
    for (int i = from; i < to; i++) {
        alignas(64) float big[HD] = {};
        float heavy = 0;
        int count = 0;
        for (int p = 0; p < parts; p++) {
            count += part[p]->count[i], heavy += part[p]->heavy[i];
            for (int w = 0; w < HD; w++) big[spot(w)] += part[p]->big[i][w];
        }
        const float n = (float)count, total = std::fma(A.worth[i], n, W.total[i]) + heavy;
        for (int j = 0; j < HD; j += 16) {
            __m512i light = _mm512_setzero_si512();
            for (int p = 0; p < parts; p++) light = _mm512_add_epi32(light, _mm512_load_si512(part[p]->light[i] + j));
            const __m512 step = _mm512_load_ps(steps.size + HD + j);
            __m512 x = _mm512_fnmadd_ps(_mm512_set1_ps(7.5f), _mm512_set1_ps(n), _mm512_cvtepi32_ps(light));      // an upper half h stands for s (h - 8) + (s - 1) / 2
            x = _mm512_fmsub_ps(step, x, _mm512_set1_ps(.5f * n));
            x = _mm512_fmadd_ps(_mm512_set1_ps(A.worth[i]), x, _mm512_load_ps(W.sum[i] + j));
            x = _mm512_fnmadd_ps(_mm512_set1_ps(8 * heavy), step, _mm512_add_ps(x, _mm512_load_ps(big + j)));
            _mm512_storeu_ps(out + (size_t)i * HD + j, _mm512_div_ps(x, _mm512_mul_ps(_mm512_set1_ps(total), _mm512_loadu_ps(grid.v + j))));
        }
    }
}
}
