// The search of far.h on processors without tile instructions. Included by far.h.
//
// There every product takes its time, so this leaves out those that do not count:
//   - Nine of ten weights are 0 behind a long context, and only a fifth of the steps of four slots have one for a query. Every query gets a list of those, and
//     the values of the others are not even looked at.
//   - Tiles work on 16 queries. A pass with few positions fills them up with queries that nobody asks. Here work ends with the last real one.
// On Apple's processors the scores, half of all products, come from the matrix unit beside the cores (apple_unit.h).
// The whole numbers are those of the kernel for tiles, and the few floats are added in the same order, so all results are the same bit for bit.
#pragma once
#include <memory>
#include <utility>

namespace far_ { namespace plain {
template <int... I, class F> FAR_AI void each(std::integer_sequence<int, I...>, F &&f) { (f(std::integral_constant<int, I>()), ...); }
template <int N, class F> FAR_AI void times(F &&f) { each(std::make_integer_sequence<int, N>(), f); }                    // f(0) ... f(N - 1), numbers that the compiler knows: what they choose from an array can stay in registers
#define FAR_IN __attribute__((always_inline))

// The indices of the bits of a byte, in order, one in every byte of a number, and how many there are.
struct Orders {
    uint64_t of[256] = {};
    uint8_t count[256] = {};
    constexpr Orders() { for (int m = 0; m < 256; m++) for (int i = 0; i < 8; i++) if (m >> i & 1) of[m] |= (uint64_t)i << 8 * count[m]++; }
};

// What the processors have in different ways:
//   V                 a register of bytes or of LANES sums. WIDE of them side by side hold the scores of a query for WIDE * LANES slots
//   ROWS              queries whose scores are worked out together: enough sums that a product need not wait for the one before it, and not more than registers
//   Key, Query        what a register of keys and four bytes of a query are for the products. dot_key adds the products of four bytes to every sum
//   Weight            the weights of a step for all lanes. dot_value adds their products with a register of values to its sums
//   LARGEST           the largest weight that a product takes. It is a signed byte for some
//   LIFT_KEYS         128 if the keys have to be unsigned: that much is added to them in a copy, and taken from the sums at the end
//   DEEP, TURNS       registers with sums of a query for the values, and how many sets of them take turns, for the same reason
//   low               does one of N queries have an index below LIMIT?
//   some              a bit for every step of four weights that are not all 0
#if defined(__aarch64__)
typedef int8x16_t V; typedef V Key;
enum { LANES = 4, WIDE = 4, ROWS = 4, LIFT_KEYS = 0, LARGEST = 127, DEEP = 16, TURNS = 1 };
#else
#ifdef __AVX512F__
typedef __m512i V;
enum { LANES = 16, WIDE = 4, ROWS = 4, DEEP = 4, TURNS = 3 };
#else
typedef __m256i V;
enum { LANES = 8, WIDE = 2 };
#endif
#if defined(__AVX512F__) || defined(__AVXVNNI__)
enum { LIFT_KEYS = 128, LARGEST = 255 };                                          // the first factor of VPDPBUSD is unsigned, the second one signed
#else
enum { LIFT_KEYS = 0, LARGEST = 127 };                                            // VPMADDUBSW: no sum of two products may leave 16 bits
#endif
#ifndef __AVX512F__
#ifdef __AVXVNNI__
enum { ROWS = 6, DEEP = 4, TURNS = 3 };
#else
enum { ROWS = 4, DEEP = 8, TURNS = 1 };                                                     // the sums themselves take only one cycle
#endif
#endif
#endif
enum { PART = WIDE * LANES, DIMS = DEEP * LANES };                                // slots, or dimensions, whose sums are in registers together
enum { LIMIT = LARGEST < 255 ? FREE + STEPS + 1 : (int)FREE };                    // indices below it are for rare(): the table has more than 127 for the first octave and may round up to it for one step more

#if defined(__aarch64__)
FAR_AI V zero() { return vdupq_n_s8(0); }
FAR_AI V get(const void *p) { return vld1q_s8((const int8_t *)p); }
FAR_AI void put(void *p, V x) { vst1q_s8((int8_t *)p, x); }
FAR_AI V plus(V x, V y) { return vreinterpretq_s8_s32(vaddq_s32(vreinterpretq_s32_s8(x), vreinterpretq_s32_s8(y))); }
FAR_AI V less(V x, int y) { return vreinterpretq_s8_s32(vsubq_s32(vreinterpretq_s32_s8(x), vdupq_n_s32(y))); }
FAR_AI Key key(const int8_t *p) { return get(p); }
struct Query { V x; FAR_AI Query(const void *p) : x(vcombine_s8(vld1_s8((const int8_t *)p), vdup_n_s8(0))) {} };                    // eight bytes are read, the first four count
struct Weight { V x; FAR_AI Weight(const uint32_t *p) : x(vreinterpretq_s8_u32(vld1q_dup_u32(p))) {} };
FAR_AI void dot_key(V &s, const Key &k, const Query &q) { __asm__ volatile("sdot %0.4s, %1.16b, %2.4b[0]" : "+w"(s) : "w"(k), "w"(q.x)); }       // in assembly, or the compiler changes their order so that each waits for the last one
FAR_AI void dot_value(V &s, const int8_t *v, const Weight &w) { const V x = get(v); __asm__ volatile("sdot %0.4s, %1.16b, %2.16b" : "+w"(s) : "w"(x), "w"(w.x)); }
template <int N> FAR_AI bool low(const __m512i (&x)[N]) { V y = x[0].a; for (int i = 1; i < 4 * N; i++) y = vminq_s8(y, (&x[0].a)[i]); return vminvq_s8(y) < LIMIT; }
FAR_AI unsigned some(const __m512i &w) {
    const auto half = [](V x) FAR_IN { const uint32x4_t y = vreinterpretq_u32_s8(x); return vreinterpretq_u16_u32(vtstq_u32(y, y)); };
    uint8x16_t m = vuzp1q_u8(vreinterpretq_u8_u16(vuzp1q_u16(half(w.a), half(w.b))), vreinterpretq_u8_u16(vuzp1q_u16(half(w.c), half(w.d))));                    // a byte for every step
    m = vandq_u8(m, (uint8x16_t){1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128});
    m = vpaddq_u8(m, m), m = vpaddq_u8(m, m), m = vpaddq_u8(m, m);
    return vgetq_lane_u16(vreinterpretq_u16_u8(m), 0);
}
#else
#ifdef __AVX512F__
#define FAR_X86(name) _mm512_##name
#define FAR_SI(name) _mm512_##name##_si512
#else
#define FAR_X86(name) _mm256_##name
#define FAR_SI(name) _mm256_##name##_si256
#endif
FAR_AI V zero() { return FAR_SI(setzero)(); }
FAR_AI V get(const void *p) { return FAR_SI(loadu)((const V *)p); }
FAR_AI void put(void *p, V x) { FAR_SI(storeu)((V *)p, x); }
FAR_AI V plus(V x, V y) { return FAR_X86(add_epi32)(x, y); }
FAR_AI V less(V x, int y) { return FAR_X86(sub_epi32)(x, FAR_X86(set1_epi32)(y)); }
FAR_AI V four(const void *p) { int32_t x; memcpy(&x, p, 4); return FAR_X86(set1_epi32)(x); }
struct Weight { V x; FAR_AI Weight(const uint32_t *p) : x(four(p)) {} };
#if defined(__AVX512F__) || defined(__AVXVNNI__)
typedef V Key;
FAR_AI Key key(const int8_t *p) { return get(p); }
struct Query { V x; FAR_AI Query(const void *p) : x(four(p)) {} };
#ifdef __AVX512F__
FAR_AI void dot_key(V &s, const Key &k, const Query &q) { __asm__("vpdpbusd %2, %1, %0" : "+v"(s) : "v"(k), "v"(q.x)); }
FAR_AI void dot_value(V &s, const int8_t *v, const Weight &w) { __asm__("vpdpbusd %2, %1, %0" : "+v"(s) : "v"(w.x), "m"(*(const V *)v)); }
#else
FAR_AI void dot_key(V &s, const Key &k, const Query &q) { __asm__("%{vex%} vpdpbusd %2, %1, %0" : "+x"(s) : "x"(k), "x"(q.x)); }
FAR_AI void dot_value(V &s, const int8_t *v, const Weight &w) { __asm__("%{vex%} vpdpbusd %2, %1, %0" : "+x"(s) : "x"(w.x), "m"(*(const V *)v)); }
#endif
#else
struct Key { V x, size; };                                                        // one factor without its sign, which goes to the other one
FAR_AI Key key(const int8_t *p) { const V x = get(p); return {x, _mm256_abs_epi8(x)}; }
struct Query { V x; FAR_AI Query(const void *p) : x(four(p)) {} };
FAR_AI void dot(V &s, V size, V y) { const V z = _mm256_madd_epi16(_mm256_maddubs_epi16(size, y), _mm256_set1_epi16(1)); __asm__("vpaddd %1, %0, %0" : "+x"(s) : "x"(z)); }
FAR_AI void dot_key(V &s, const Key &k, const Query &q) { dot(s, k.size, _mm256_sign_epi8(q.x, k.x)); }
FAR_AI void dot_value(V &s, const int8_t *v, const Weight &w) { dot(s, w.x, get(v)); }
#endif
#ifdef __AVX512F__
template <int N> FAR_AI bool low(const __m512i (&x)[N]) { V y = x[0]; for (int r = 1; r < N; r++) y = _mm512_min_epi8(y, x[r]); return _mm512_cmplt_epi8_mask(y, _mm512_set1_epi8(LIMIT)) != 0; }
FAR_AI unsigned some(const __m512i &w) { return _cvtmask16_u32(_mm512_test_epi32_mask(w, w)); }
#else
template <int N> FAR_AI bool low(const __m512i (&x)[N]) { V y = _mm256_min_epi8(x[0].a, x[0].b); for (int r = 1; r < N; r++) y = _mm256_min_epi8(y, _mm256_min_epi8(x[r].a, x[r].b)); return _mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(LIMIT), y)) != 0; }
FAR_AI unsigned some(const __m512i &w) {
    const auto half = [](V x) FAR_IN { return 255 ^ (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x, _mm256_setzero_si256()))); };
    return half(w.a) | half(w.b) << 8;
}
#endif
#undef FAR_X86
#undef FAR_SI
#endif

static FAR_AI const int8_t *row(const Work &S, int i) { return S.q8 + (size_t)(i / 16) * 2048 + i % 16 * 64; }       // the integers of query i: 64 here and 64 a kilobyte behind them
// x[query][slot]: the scores of N queries for a unit. off: what the copy of the keys adds to them.
template <int N> static FAR_AI void scores(const int8_t *keys, const int8_t *const *q, const int32_t *off, int32_t (*x)[SLOTS]) {
    for (int slot = 0; slot < SLOTS; slot += PART) {
        const int8_t *k = keys + slot / 16 * 2048;
        V sum[N][WIDE];
        times<N>([&](auto r) FAR_IN { times<WIDE>([&](auto j) FAR_IN { sum[r][j] = zero(); }); });
        for (int half = 0; half < 2048; half += 1024) for (int step = 0; step < 16; step++) {
            Key y[WIDE];
            times<WIDE>([&](auto j) FAR_IN { y[j] = key(k + half + 64 * step + (LANES == 16 ? 2048 : 4 * LANES) * j); });
            times<N>([&](auto r) FAR_IN { const Query z(q[r] + half + 4 * step); times<WIDE>([&](auto j) FAR_IN { dot_key(sum[r][j], y[j], z); }); });
        }
        times<N>([&](auto r) FAR_IN { times<WIDE>([&](auto j) FAR_IN { put(x[r] + slot + LANES * j, LIFT_KEYS ? less(sum[r][j], off[r]) : sum[r][j]); }); });
    }
}
// The slots of a unit have two orders: their own, and that of their values, steps of four slots in the order in which the weights leave the registers in far.h.
// swap() makes of the number of a step in one order that in the other one.
constexpr int swap(int step) { return step % 4 * 4 + step / 4; }
// The weights of a query for a block, and which steps of four slots have one.
struct Weights {
    alignas(64) uint8_t of[BLOCK + 1][16][4];                                     // the last 64 stay 0
    uint16_t some[BLOCK];
};
// The bits [part, part + PIECE) of `some` as numbers, in order. Returns how many there are.
#ifdef __AVX512VBMI2__
enum { PIECE = 64 };
static FAR_AI int list(const uint16_t *some, int part, uint8_t *to) {
    alignas(64) static constexpr auto all = [] { struct { uint8_t x[16 * BLOCK]; } y{}; for (int i = 0; i < 16 * BLOCK; i++) y.x[i] = (uint8_t)i; return y; }();
    uint64_t bits;
    memcpy(&bits, some + part / 16, 8);
    _mm512_storeu_si512(to, _mm512_maskz_compress_epi8(bits, _mm512_load_si512(all.x + part)));
    return (int)_mm_popcnt_u64(bits);
}
#else
enum { PIECE = 8 };
static FAR_AI int list(const uint16_t *some, int part, uint8_t *to) {
    static constexpr Orders orders;
    const unsigned bits = some[part / 16] >> part % 16 & 255;
    const uint64_t x = orders.of[bits] + 0x0101010101010101ull * (unsigned)part;
    memcpy(to, &x, 8);
    return orders.count[bits];
}
#endif
// Adds values times weights to the sums of a query for DIMS dimensions. steps[0 ... n), and up to TURNS - 1 more: numbers of steps of four slots; w, places: their
// weights, and where their values are, from v on.
static FAR_AI void add(const uint8_t *steps, int n, const uint8_t (*w)[4], const int32_t *places, const int8_t *v, int32_t *acc) {
    constexpr auto place = [](int j) { return LANES * j / 16 * 1024 + LANES * j % 16 * 4; };                    // of the values for the sums of register j
    V sum[TURNS][DEEP];
    times<DEEP>([&](auto j) FAR_IN { sum[0][j] = get(acc + LANES * j); });
    times<TURNS - 1>([&](auto k) FAR_IN { times<DEEP>([&](auto j) FAR_IN { sum[k + 1][j] = zero(); }); });
    for (int e = 0; e < n; e += TURNS) times<TURNS>([&](auto k) FAR_IN {
        const int step = steps[e + k];
        const Weight z((const uint32_t *)w[step]);
        const int8_t *const x = v + places[step];
        times<DEEP>([&](auto j) FAR_IN { dot_value(sum[k][j], x + place(j), z); });
    });
    times<DEEP>([&](auto j) FAR_IN { times<TURNS - 1>([&](auto k) FAR_IN { sum[0][j] = plus(sum[0][j], sum[k + 1][j]); }); put(acc + LANES * j, sum[0][j]); });
}
// Weights of query i for a unit that are not for the table or not for the products. above: a bit for every one above the reference; large: for every one that may be
// larger than LARGEST. OWN: the weights are in the order of the slots themselves, not of their values.
template <bool OWN> static __attribute__((noinline)) void rare(const int8_t *unit, Work &S, int i, uint64_t above, uint64_t large, uint8_t (*w)[4]) {
    if (OWN) { uint64_t x = 0; for (; above; above &= above - 1) { const int n = (int)__builtin_ctzll(above); x |= 1ull << (4 * swap(n / 4) + n % 4); } above = x; }
    for (; above; above &= above - 1) {                                           // exactly, and in the order of their values, as exact() in far.h
        const int n = (int)__builtin_ctzll(above), slot = 4 * swap(n / 4) + n % 4;
        alignas(64) int8_t k[HD];
        for (int j = 0; j < HD; j += 4) memcpy(k + j, unit + key_place(slot, j), 4);
        __m512 t = _mm512_setzero_ps();
        for (int j = 0; j < HD; j += 16) t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i *)(k + j)))), _mm512_load_ps(S.qf[i] + j), t);
        const float score = _mm512_reduce_add_ps(t);
        const __m512 e = power2(_mm512_set1_ps(score));
        S.total[i] += _mm512_cvtss_f32(e), S.best[i] = std::max(S.best[i], score), S.over[i]++, w[OWN ? slot / 4 : n / 4][n % 4] = 0;
        for (int j = 0; j < HD; j += 16) _mm512_store_ps(S.sum[i] + j, _mm512_fmadd_ps(e, value16(unit, slot, j), _mm512_load_ps(S.sum[i] + j)));
    }
    for (; large; large &= large - 1) {                                           // too large for a product: a part goes to the sums right away
        const int n = (int)__builtin_ctzll(large), place = 64 * (OWN ? swap(n / 4) : n / 4);
        const uint8_t only[TURNS] = {};
        while (w[n / 4][n % 4] > LARGEST) {
            uint8_t part[1][4];
            for (int j = 0; j < 4; j++) part[0][j] = std::min(w[n / 4][j], (uint8_t)LARGEST), w[n / 4][j] = (uint8_t)(w[n / 4][j] - part[0][j]), S.n[i][j] += part[0][j];
            for (int d = 0; d < HD; d += DIMS) add(only, 1, part, &place, unit + HALF + d / 16 * 1024, S.acc + (size_t)i * HD + d);
        }
    }
}
// The weights of N queries from i on for unit u of the block. y: their indices, the distances of the scores from the reference; as weigh() in far.h.
template <bool OWN, int N> static FAR_AI void weigh(const int8_t *unit, Work &S, Weights *to, int u, int i, const __m512i (&y)[N], const __m512i &table) {
    __m512i w[N];
    times<N>([&](auto r) FAR_IN { w[r] = _mm512_permutexvar_epi8(y[r], table), _mm512_store_si512(to[r].of[u], w[r]); });
    if (__builtin_expect(low(y), 0)) for (int r = 0; r < N; r++) {
        const __m512i top = _mm512_set1_epi8((char)0xc0);
        const uint64_t above = (uint64_t)_mm512_test_epi8_mask(_mm512_xor_si512(y[r], _mm512_set1_epi8(FREE)), top), large = LARGEST < 255 ? (uint64_t)_mm512_test_epi8_mask(w[r], _mm512_set1_epi8(-128)) : 0;      // an index below FREE = 64 or negative; a weight from 128 on
        if (above | large) rare<OWN>(unit, S, i + r, above, large, to[r].of[u]), w[r] = _mm512_load_si512(to[r].of[u]);
    }
    times<N>([&](auto r) FAR_IN { to[r].some[u] = (uint16_t)some(w[r]); });
}
struct Room {                                                                     // of a thread
    alignas(64) int8_t lifted[HALF];                                              // keys plus 128
    Weights weights[MAX_Q] = {};
    uint8_t steps[MAX_Q][16 * BLOCK + 64];                                        // of every query: those with a weight
#if APPLE_UNIT
    alignas(128) int8_t keys[3][HD][SLOTS];                                       // of a unit, by dimension: those in use, the next ones, and the last ones, which Apple's unit may not have read yet
    uint32_t length[3][2];                                                        // the largest sum of squares that one of its slots has for each half of the dimensions
    alignas(128) int16_t scores[2][2][32][2][SLOTS / 2];                          // of 32 queries for a unit, and those before them: [half of the dimensions][query][slot % 2][slot / 2]
#endif
};
#ifdef __APPLE__
enum { TOGETHER = 2 };                                                            // lines of 64 bytes that one hint brings
#else
enum { TOGETHER = 1 };
#endif
// Asks for the lines of the next block, at every one of `calls` calls for a few. The numbers stay in registers meanwhile, because a store and a load for every line add up
// on processors that do not pass a stored number on for free.
struct Ahead {
    Work &W;
    const int each;
    Ahead(Work &W_, int calls) : W(W_), each(((W_.to_come + calls - 1) / calls + TOGETHER - 1) / TOGETHER * TOGETHER) {}
    FAR_AI void operator()() {
        int asked = W.asked;
        const int end = std::min(W.to_come, asked + each), lines = W.each;
        while (asked < end) {
            const int line = asked % lines, stop = std::min(lines, line + end - asked);
            const char *const unit = (const char *)W.soon[asked / lines];
            for (int l = line; l < stop; l += TOGETHER) _mm_prefetch(unit + 64 * l, _MM_HINT_T1);
            asked += stop - line;
        }
        W.asked = asked;
    }
};
// The weights of the queries [from, to) of S for the units of a block.
static void by_core(Work &W, Work &S, Room &R, int from, int to, const int *phase) {
    int32_t off[MAX_Q];
    if (LIFT_KEYS) for (int i = from; i < to; i++) { int sum = 0; for (int j = 0; j < 64; j++) sum += row(S, i)[j] + row(S, i)[1024 + j]; off[i] = LIFT_KEYS * sum; }
    Ahead ahead(W, BLOCK * ((to - from + ROWS - 1) / ROWS));
    for (int u = 0; u < BLOCK; u++) {
        const int8_t *keys = W.at[u];
        if (LIFT_KEYS) {
            const __m512i top = _mm512_set1_epi8(-128);
            for (int i = 0; i < HALF; i += 64) _mm512_store_si512(R.lifted + i, _mm512_xor_si512(_mm512_load_si512(keys + i), top));
            keys = R.lifted;
        }
        const __m512i table = _mm512_load_si512(W.table[phase[u] & 15]);
        const auto some = [&](auto rows, int i) FAR_IN {
            constexpr int N = decltype(rows)::value;
            alignas(64) int32_t x[N][SLOTS];
            const int8_t *q[N];
            __m512i y[N];
            ahead();
            for (int r = 0; r < N; r++) q[r] = row(S, i + r);
            scores<N>(keys, q, off + i, x);
            times<N>([&](auto r) FAR_IN {
                const __m512i ref = _mm512_set1_epi32((int)S.ref[i + r]), f = _mm512_set1_epi32((int)S.factor[i + r]);
                const __m512i a = _mm512_packs_epi32(_mm512_load_si512(x[r]), _mm512_load_si512(x[r] + 16)), b = _mm512_packs_epi32(_mm512_load_si512(x[r] + 32), _mm512_load_si512(x[r] + 48));
                y[r] = _mm512_packs_epi16(_mm512_mulhrs_epi16(_mm512_subs_epi16(ref, a), f), _mm512_mulhrs_epi16(_mm512_subs_epi16(ref, b), f));
            });
            weigh<false>(W.at[u], S, &R.weights[i], u, i, y, table);
        };
        for (int i = from; i < to;)                                               // their number is a multiple of 16, so some groups of four make up for what ROWS does not divide
            if ((to - i) % ROWS) some(std::integral_constant<int, 4>(), i), i += 4;
            else some(std::integral_constant<int, ROWS>(), i), i += ROWS;
    }
}
#if APPLE_UNIT
// The keys of a unit by dimension, slots in their own order, and the largest sum of squares of a slot for each half of the dimensions.
static void turned(const int8_t *keys, int8_t (*to)[SLOTS], uint32_t *length) {
    for (int half = 0; half < 2; half++) {
        int32x4_t most = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {                                             // 16 slots
            int32x4_t sum[4] = {most, most, most, most};
            times<4>([&](auto j) FAR_IN { sum[j] = vdupq_n_s32(0); });
            for (int step = 0; step < 16; step++) {
                const int8_t *const k = keys + 2048 * g + 1024 * half + 64 * step;
                int8_t *const o = to[64 * half + 4 * step] + 16 * g;
                int8x16_t x[4];
                times<4>([&](auto j) FAR_IN { x[j] = vld1q_s8(k + 16 * j), sum[j] = vdotq_s32(sum[j], x[j], x[j]); });
                const int8x16_t a = vuzp1q_s8(x[0], x[1]), b = vuzp2q_s8(x[0], x[1]), c = vuzp1q_s8(x[2], x[3]), d = vuzp2q_s8(x[2], x[3]);
                vst1q_s8(o, vuzp1q_s8(a, c)), vst1q_s8(o + 64, vuzp1q_s8(b, d)), vst1q_s8(o + 128, vuzp2q_s8(a, c)), vst1q_s8(o + 192, vuzp2q_s8(b, d));
            }
            times<4>([&](auto j) FAR_IN { most = vmaxq_s32(most, sum[j]); });
        }
        length[half] = (uint32_t)vmaxvq_s32(most);
    }
}
// As by_core(), with the scores from Apple's matrix unit and the weights in the order of the slots. A score of 128 products can leave 16 bits, the halves of it
// hardly ever do: by the inequality of Cauchy and Schwarz the square of such a sum is at most the sum of the squares of the keys times that of the query. Where that
// bound is too large the core works out the scores. As in apple.h, 32 queries and a unit are handed over in one go, and the core's own work is that on the ones before.
static void by_unit(Work &W, Work &S, Room &R, int from, int to, const int *phase) {
    const int sets = (to - from + 31) / 32;
    Ahead ahead(W, BLOCK * ((to - from) / 4));
    const auto weights = [&](int made) {
        const int u = made / sets, first = from + made % sets * 32;
        const int16_t *const x = R.scores[made % 2][0][0][0];
        const __m512i table = _mm512_load_si512(W.table[phase[u] & 15]);
        for (int i = first; i < std::min(to, first + 32); i += 4) {
            __m512i y[4];
            ahead();
            times<4>([&](auto r) FAR_IN {
                const int16x8_t ref = vdupq_n_s16((int16_t)S.ref[i + r]), f = vdupq_n_s16((int16_t)S.factor[i + r]);
                const int16_t *const p = x + SLOTS * (i + r - first);
                times<4>([&](auto g) FAR_IN {
                    const auto index = [&](const int16_t *a) FAR_IN { return vcombine_s8(vqmovn_s16(vqrdmulhq_s16(vqsubq_s16(ref, vqaddq_s16(vld1q_s16(a), vld1q_s16(a + 32 * SLOTS))), f)), vdup_n_s8(0)); };
                    (&y[r].a)[g] = vzip1q_s8(index(p + 8 * g), index(p + SLOTS / 2 + 8 * g));
                });
            });
            weigh<true>(W.at[u], S, &R.weights[i], u, i, y, table);
        }
    };
    apple::begin();
    turned(W.at[0], R.keys[0], R.length[0]);
    int made = 0;
    for (int u = 0; u < BLOCK; u++) for (int s = 0; s < sets; s++, made++) {
        const int first = from + 32 * s, set = first / 32;
        int16_t (*const x)[32][2][SLOTS / 2] = R.scores[made % 2];
        const auto fits = [&](int half) { return (uint64_t)S.length[set][half] * R.length[u % 3][half] <= (uint64_t)apple::LARGEST_SUM * apple::LARGEST_SUM; };
        if (fits(0) && fits(1)) apple::product(x[0][0][0], 2, HD / 2, R.keys[u % 3][0], S.turned[set / 2][0], set % 2);
        else for (int i = first; i < std::min(to, first + 32); i += 4) {
            int32_t y[4][SLOTS];
            const int8_t *const q[4] = {row(S, i), row(S, i + 1), row(S, i + 2), row(S, i + 3)};
            scores<4>(W.at[u], q, 0, y);
            for (int r = 0; r < 4; r++) for (int j = 0; j < SLOTS; j++) x[0][i + r - first][j % 2][j / 2] = (int16_t)std::max(-32768, std::min(32767, y[r][j])), x[1][i + r - first][j % 2][j / 2] = 0;
        }
        if (!s && u + 1 < BLOCK) turned(W.at[u + 1], R.keys[(u + 1) % 3], R.length[(u + 1) % 3]);
        if (made) weights(made - 1);
    }
    weights(made - 1);
    apple::end();
}
#endif
// Queries [from, to) of S and the units of a block: scores, weights and their sums. W: memory of this thread.
static void block(Work &W, Work &S, int from, int to, const int *phase) {
    static thread_local std::unique_ptr<Room> room(new Room);
    Room &R = *room;
    to = std::min(to, S.nq);
    if (from >= to) return;
    bool own = false;                                                             // are the weights in the order of the slots?
#if APPLE_UNIT
    own = apple::there();
    if (own) by_unit(W, S, R, from, to, phase); else
#endif
    by_core(W, S, R, from, to, phase);
    int32_t places[16 * BLOCK + 1], n[MAX_Q];
    for (int u = 0; u < BLOCK; u++) for (int k = 0; k < 16; k++) places[16 * u + k] = (int32_t)(W.at[u] - W.at[0]) + 64 * (own ? swap(k) : k);
    places[16 * BLOCK] = 0;
    for (int i = from; i < to; i++) {
        const Weights &w = R.weights[i];
        uint8_t *const steps = R.steps[i];
        __m512i sum = _mm512_load_si512(S.n[i]);
        int found = 0;
        for (int u = 0; u < BLOCK; u++) sum = _mm512_dpbusd_epi32(sum, _mm512_load_si512(w.of[u]), _mm512_set1_epi8(1));
        for (int part = 0; part < 16 * BLOCK; part += PIECE) found += list(w.some, part, steps + found);
        _mm512_store_si512(S.n[i], sum);
        memset(steps + found, 16 * BLOCK, 8), n[i] = found;                        // steps of the weights that stay 0, for add()
    }
    // All queries take a part of the dimensions before the next part comes, so its values stay in the first-level cache.
    for (int d = 0; d < HD; d += DIMS) for (int i = from; i < to; i++) if (n[i]) add(R.steps[i], n[i], R.weights[i].of[0], places, W.at[0] + HALF + d / 16 * 1024, S.acc + (size_t)i * HD + d);
}
}}
