// PACKED, COARSE and BOOK weights times up to 16 positions, on processors without tile instructions. The kernel in sweep.h unpacks a quarter of a double block to
// memory and multiplies it there, because tiles want it so. Usual registers can do without: a vector of symbols is loaded from where it lies, taken apart
// and used at once, for as many positions as there are registers for their sums. Bit for bit the same results. Included by sweep.h.
#pragma once
#ifdef __AMX_TILE__
#define DIRECT 0
#else
#define DIRECT 1
#include <utility>

namespace direct {
template <int... I, class F> AI void each(std::integer_sequence<int, I...>, F &&f) { (f(Int<I>()), ...); }
template <int N, class F> AI void times(F &&f) { each(std::make_integer_sequence<int, N>(), f); }                        // f(0) ... f(N - 1), numbers that the compiler knows
#define DIRECT_AI __attribute__((always_inline))

// What the processors have in different ways:
//   V, F      vectors of bytes or sums, and of floats, for LANES outputs
//   In        the activations of a position for four rows, 16 bytes
//   apart     loads the symbols of row R out of four and gives the weights of the lower and of the upper outputs. `rest` goes from row to row: COARSE and BOOK have a part
//             of row 3 in each of the others
//   Book      BOOK's tables. OFFSET: they have the values as they are, so ZERO times the sum of the activations comes off at the end, as in the other codes
//   add       sums of the lower and the upper outputs += products of l and h with the four activations of row R
//   whole     two symbols can stay in one byte: l + 16 h (or l + 8 h) goes into the product as it is, and what the lower outputs have comes off at the end (`upper`).
//             That saves two of the three steps that take a vector of PACKED apart. It needs a product with weights of 8 bits: unsigned ones, or on ARM signed ones,
//             for which the byte is l + 16 (h - 8) in memory (TURN in codes.h)
//   narrow    the sums have 16 bits. They have room for eight rows of PACKED or sixteen of COARSE, then `widen` adds them to the full ones
//   LIMIT     the most positions for which BOOK is multiplied here. With AVX2 the search in its tables takes long, so more than one part does not always pay
// The products are written in assembly because the compiler changes their order otherwise. Then each one waits for the one before it.
#if defined(__aarch64__)
enum { LANES = 4, OFFSET = !SIGNED, LIMIT = 16 }; constexpr bool narrow(int) { return false; }
constexpr bool whole(int code) { return code != BOOK; }
typedef int8x16_t V; typedef float32x4_t F; typedef int8x16_t In;
AI V zero() { return vdupq_n_s8(0); }
AI V all(int x) { return vdupq_n_s8((int8_t)x); }
AI In inputs(const int8_t *a) { return vld1q_s8(a); }
struct Book { int8x16x4_t low, high; Book(const uint8_t *t) : low(vld1q_s8_x4((const int8_t *)t)), high(vld1q_s8_x4((const int8_t *)t + 64)) {} };
template <int CODE, int R> AI void apart(const uint8_t *p, V mask, const Book *book, V &rest, V &l, V &h) {
    const auto byte = [](uint8x16_t x) { return vreinterpretq_s8_u8(x); };
    if (CODE == BOOK) {
        const auto look = [&](uint8x16_t x) DIRECT_AI { l = vqtbl4q_s8(book->low, x), h = vqtbl4q_s8(book->high, x); };
        if (R == 3) return look(vshrq_n_u8(vreinterpretq_u8_s8(rest), 2));
        const uint8x16_t x = vld1q_u8(p); rest = byte(R ? vsriq_n_u8(x, vreinterpretq_u8_s8(rest), 2) : x); return look(vandq_u8(x, vreinterpretq_u8_s8(mask)));
    }
    if (CODE == COARSE && R == 3) {
        h = byte(vshrq_n_u8(vreinterpretq_u8_s8(rest), 2)), l = vandq_s8(h, mask);
        return;
    }
    const uint8x16_t x = vld1q_u8(p); l = vandq_s8(byte(x), mask);
    if (CODE == PACKED) { h = byte(x); return; }
    h = vandq_s8(byte(x), vdupq_n_s8(63)); rest = byte(R ? vsriq_n_u8(x, vreinterpretq_u8_s8(rest), 2) : x);                                    // after row 2: its top bits, then those of rows 1 and 0
}
template <int CODE, int R> AI void add(V &low, V &high, V l, V h, In a) {
    __asm__ volatile("sdot %0.4s, %1.16b, %2.4b[%c3]" : "+w"(low) : "w"(l), "w"(a), "i"(R));
    __asm__ volatile("sdot %0.4s, %1.16b, %2.4b[%c3]" : "+w"(high) : "w"(h), "w"(a), "i"(R));
}
template <int CODE> AI V upper(V both, V l, F sum) {                                // sum: of the activations
    const int32x4_t x = vsubq_s32(vreinterpretq_s32_s8(both), vreinterpretq_s32_s8(l));
    return vreinterpretq_s8_s32(CODE == PACKED ? vsraq_n_s32(vshlq_n_s32(vcvtq_s32_f32(sum), 3), x, 4) : vshrq_n_s32(x, 3));
}
AI F real(V s) { return vcvtq_f32_s32(vreinterpretq_s32_s8(s)); }
AI F get(const float *p) { return vld1q_f32(p); }
AI F same(float x) { return vdupq_n_f32(x); }
AI F times_plus(F x, F y, F z) { return vfmaq_f32(z, x, y); }
AI F times_only(F x, F y) { return vmulq_f32(x, y); }
AI void put(float *p, F x) { vst1q_f32(p, x); }
constexpr int most(int code) { return code == PACKED ? 9 : code == COARSE ? 8 : 6; }      // positions at a time: 32 registers
constexpr int columns(int code, int n) { return code == BOOK ? n < 4 ? 2 : 1 : n < 3 ? 4 : n < (code == PACKED ? 6 : 5) ? 2 : 1; }
#elif defined(__AVX512F__)
enum { LANES = 16, OFFSET = 1, LIMIT = 16 }; constexpr bool narrow(int) { return false; }
constexpr bool whole(int code) { return code != BOOK; }
typedef __m512i V; typedef __m512 F; typedef const int8_t *In;
AI V zero() { return _mm512_setzero_si512(); }
AI V all(int x) { return _mm512_set1_epi8((char)x); }
AI In inputs(const int8_t *a) { return a; }
struct Book { V low, high; Book(const uint8_t *t) : low(_mm512_loadu_si512(t)), high(_mm512_loadu_si512(t + 64)) {} };
template <int CODE, int R> AI void apart(const uint8_t *p, V mask, const Book *book, V &rest, V &l, V &h) {
    const auto give = [&](V x) DIRECT_AI {                                        // the search in a table takes no notice of the two bits at the top
        if (CODE == BOOK) l = _mm512_permutexvar_epi8(x, book->low), h = _mm512_permutexvar_epi8(x, book->high);
        else l = _mm512_and_si512(x, mask), h = CODE == PACKED || R == 3 ? x : _mm512_and_si512(x, _mm512_set1_epi8(63));
    };
    if (CODE != PACKED && R == 3) return give(rest);
    const V x = _mm512_loadu_si512(p); give(x); if (CODE == PACKED) return;
    const V top = _mm512_srli_epi16(x, 6 - 2 * R), part = _mm512_set1_epi8((char)(3 << 2 * R)); rest = R ? _mm512_ternarylogic_epi64(rest, top, part, 0xF8) : _mm512_and_si512(top, part);
}
template <int CODE, int R> AI void add(V &low, V &high, V l, V h, In a) { soft::dot<false>(low, l, a + 4 * R); soft::dot<false>(high, h, a + 4 * R); }
template <int CODE> AI V upper(V both, V l, F) { return _mm512_srai_epi32(_mm512_sub_epi32(both, l), CODE == PACKED ? 4 : 3); }
AI F real(V s) { return _mm512_cvtepi32_ps(s); }
AI F get(const float *p) { return _mm512_loadu_ps(p); }
AI F same(float x) { return _mm512_set1_ps(x); }
AI F times_plus(F x, F y, F z) { return _mm512_fmadd_ps(x, y, z); }
AI F times_only(F x, F y) { return _mm512_mul_ps(x, y); }
AI void put(float *p, F x) { _mm512_storeu_ps(p, x); }
constexpr int most(int code) { return code == PACKED ? 14 : 12; }
constexpr int columns(int, int) { return 1; }
#else
#ifdef __AVXVNNI__
enum { LANES = 8, OFFSET = 1, LIMIT = 10 }; constexpr bool whole(int code) { return code != BOOK; }
#else
enum { LANES = 8, OFFSET = 0, LIMIT = 16 }; constexpr bool whole(int) { return false; }
#endif
typedef __m256i V; typedef __m256 F; typedef const int8_t *In;
AI V zero() { return _mm256_setzero_si256(); }
AI V all(int x) { return _mm256_set1_epi8((char)x); }
AI In inputs(const int8_t *a) { return a; }
struct Book {                                                                    // a table of 64 in four of 16: the first, and what changes from each to the next
    V low[4], high[4];
    Book(const uint8_t *t) {
        const auto sixteen = [&](int i) { return _mm256_sub_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(t + 16 * i))), all(OFFSET ? 0 : ZERO)); };
        for (int i = 0; i < 4; i++) low[i] = i ? _mm256_xor_si256(sixteen(i), sixteen(i - 1)) : sixteen(0), high[i] = i ? _mm256_xor_si256(sixteen(4 + i), sixteen(3 + i)) : sixteen(4);
    }
};
template <int CODE, int R> AI void apart(const uint8_t *p, V mask, const Book *book, V &rest, V &l, V &h) {
    if (CODE == BOOK) {
        V x = rest;
        if (R < 3) {
            const V z = _mm256_loadu_si256((const V *)p), top = _mm256_and_si256(_mm256_srli_epi16(z, 6 - 2 * R), _mm256_set1_epi8((char)(3 << 2 * R)));
            x = _mm256_and_si256(z, mask); rest = R ? _mm256_or_si256(rest, top) : top;
        }
        l = _mm256_shuffle_epi8(book->low[0], x), h = _mm256_shuffle_epi8(book->high[0], x);
        times<3>([&](auto i) DIRECT_AI {                                          // a negative index gives zero
            x = _mm256_add_epi8(x, _mm256_set1_epi8(-16));
            l = _mm256_xor_si256(l, _mm256_shuffle_epi8(book->low[i.value + 1], x)), h = _mm256_xor_si256(h, _mm256_shuffle_epi8(book->high[i.value + 1], x));
        });
        return;
    }
    const auto give = [&](V x) DIRECT_AI {
        l = _mm256_and_si256(x, mask);
        if (whole(CODE)) h = CODE == PACKED || R == 3 ? x : _mm256_and_si256(x, _mm256_set1_epi8(63));
        else h = _mm256_and_si256(_mm256_srli_epi16(x, CODE == PACKED ? 4 : 3), mask);
    };
    if (CODE == COARSE && R == 3) return give(rest);
    const V x = _mm256_loadu_si256((const V *)p); give(x);
    if (CODE == PACKED) return;
    const V top = _mm256_and_si256(_mm256_srli_epi16(x, 6 - 2 * R), _mm256_set1_epi8((char)(3 << 2 * R))); rest = R ? _mm256_or_si256(rest, top) : top;
}
AI V four(In a) { return _mm256_castps_si256(_mm256_broadcast_ss((const float *)a)); }
#ifdef __AVXVNNI__
constexpr bool narrow(int) { return false; }
template <int CODE, int R> AI void add(V &low, V &high, V l, V h, In a) {
    const V x = four(a + 4 * R);
    __asm__("%{vex%} vpdpbusd %2, %1, %0" : "+x"(low) : "x"(l), "x"(x)); __asm__("%{vex%} vpdpbusd %2, %1, %0" : "+x"(high) : "x"(h), "x"(x));
}
constexpr int most(int code) { return code == PACKED ? 6 : code == COARSE ? 5 : 10; }    // 16 registers. BOOK: moving some sums to memory and back costs less than a second search
constexpr int columns(int code, int n) { return code != BOOK && n < 4 ? 2 : 1; }
#else
constexpr bool narrow(int code) { return code != BOOK; }
template <int CODE, int R> AI void add(V &low, V &high, V l, V h, In a) {
    const V x = four(a + 4 * R);
    if (CODE == BOOK) {                                                           // the sign of the weight goes to the activation, so two products fit in 16 bits
        const auto products = [&](V w) DIRECT_AI { return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)), _mm256_set1_epi16(1)); };
        const V p = products(l), q = products(h); __asm__("vpaddd %1, %0, %0" : "+x"(low) : "x"(p)); __asm__("vpaddd %1, %0, %0" : "+x"(high) : "x"(q));
        return;
    }
    const V p = _mm256_maddubs_epi16(l, x), q = _mm256_maddubs_epi16(h, x);
    __asm__("vpaddw %1, %0, %0" : "+x"(low) : "x"(p)); __asm__("vpaddw %1, %0, %0" : "+x"(high) : "x"(q));
}
constexpr int most(int code) { return code == PACKED ? 5 : code == COARSE ? 4 : 12; }
constexpr int columns(int, int) { return 1; }
#endif
template <int CODE> AI V upper(V both, V l, F) { return _mm256_srai_epi32(_mm256_sub_epi32(both, l), CODE == PACKED ? 4 : 3); }
AI V widen(V total, V s) { return _mm256_add_epi32(total, _mm256_madd_epi16(s, _mm256_set1_epi16(1))); }
AI F real(V s) { return _mm256_cvtepi32_ps(s); }
AI F get(const float *p) { return _mm256_loadu_ps(p); }
AI F same(float x) { return _mm256_set1_ps(x); }
AI F times_plus(F x, F y, F z) { return _mm256_fmadd_ps(x, y, z); }
AI F times_only(F x, F y) { return _mm256_mul_ps(x, y); }
AI void put(float *p, F x) { _mm256_storeu_ps(p, x); }
#endif
#if defined(__aarch64__) || defined(__AVX512F__)
AI V widen(V, V s) { return s; }                                                  // never needed
#endif

// The lines of a later block that a part of the work asks for, at an even pace: then they arrive while the core multiplies. If all are asked for at once a block takes
// 4% to 13% longer (bench/fetch_speed.cpp, on the Xeon with AVX-512, 1 to 8 positions).
// On an M1 Max hints to the first level take away what the pace gives, those to the second level do not, from further ahead (4 and 8 positions, one to eight threads).
struct Lines { const uint8_t *q; int from, count; };                              // q: that block. LINE: the bytes that come at once; AHEAD: blocks from here to there
#ifdef __APPLE__
enum { LINE = 128, AHEAD = 8 }; constexpr auto LEVEL = _MM_HINT_T1;
#else
enum { LINE = 64, AHEAD = 2 }; constexpr auto LEVEL = _MM_HINT_T0;
#endif
constexpr int lines(int code) { return streams(code) * stream_bytes(code) / LINE; }

// A double block for N positions, C vectors of outputs at a time. a: the activations of its group, f: their scales and, 32 further, their sums; y: [2][16][16],
// the running sums of outputs 0 .. 15 and of 16 .. 31 by position. a, f and y point to the first of the N positions.
template <int CODE, int N, int C> static __attribute__((noinline)) void positions(const Book *tables, const uint8_t *q, size_t gap, const Lines &later, const int8_t *a, const float *f, const Side &m, float *y) {
    enum { STREAMS = CODE == PACKED ? 4 : 3, NARROW = narrow(CODE), FULL = NARROW ? C : 1, STEPS = 16 * (16 / LANES / C) }; const V mask = all(CODE == PACKED ? 15 : CODE == COARSE ? 7 : 63);        // streams of four rows
    int step = 0, line = 0;
    for (int column = 0; column < 16 / LANES; column += C) {
        V low[C][N], high[C][N], all_low[FULL][N], all_high[FULL][N];
        const auto every = [](auto &&g) DIRECT_AI { times<C>([&](auto c) DIRECT_AI { times<N>([&](auto n) DIRECT_AI { g(c.value, n.value); }); }); };
        every([&](int c, int n) DIRECT_AI { low[c][n] = high[c][n] = zero(); if (NARROW) all_low[c][n] = all_high[c][n] = zero(); });
        for (int quarter = 0; quarter < 4; quarter++) {
            const uint8_t *w = q + 64 * quarter + 4 * LANES * column; const int8_t *x = a + 1024 * quarter;
            for (int j = 0; j < 4; j++, w += STREAMS * gap, x += 16) {
                for (step++; line * STEPS < step * later.count; line++) { const int i = later.from + line; _mm_prefetch((const char *)later.q + i % streams(CODE) * gap + i / streams(CODE) * LINE, LEVEL); }
                In in[N]; times<N>([&](auto n) DIRECT_AI { in[n.value] = inputs(x + 64 * n.value); }); V rest[C];
                times<4>([&](auto r) DIRECT_AI {
                    times<C>([&](auto c) DIRECT_AI {
                        V l, h; apart<CODE, r.value>(w + r.value * gap + 4 * LANES * c.value, mask, tables, rest[c.value], l, h);
                        times<N>([&](auto n) DIRECT_AI { add<CODE, r.value>(low[c.value][n.value], high[c.value][n.value], l, h, in[n.value]); });
                    });
                });
                if (NARROW && (j == 3 || (CODE == PACKED && j == 1))) every([&](int c, int n) DIRECT_AI {
                    all_low[c][n] = widen(all_low[c][n], low[c][n]), all_high[c][n] = widen(all_high[c][n], high[c][n]); low[c][n] = high[c][n] = zero();
                });
            }
        }
        times<C>([&](auto c) DIRECT_AI {                                           // as add_row() in sweep.h
            const int at = LANES * (column + c.value); const float *const s = (const float *)&m + at; const F d0 = get(s), o0 = get(s + 16), d1 = get(s + 32), o1 = get(s + 48);
            const auto &sums = NARROW ? all_low[c.value % FULL] : low[c.value], &high_sums = NARROW ? all_high[c.value % FULL] : high[c.value];
            times<N>([&](auto n) DIRECT_AI {
                float *const to = y + 16 * n.value + at; const F scale = same(f[n.value]), sum = same(f[32 + n.value]); V upper_sum = high_sums[n.value];
                if (whole(CODE)) upper_sum = upper<CODE>(upper_sum, sums[n.value], sum);
                F l = real(sums[n.value]), h = real(upper_sum);
                if (CODE != BOOK || OFFSET) l = times_plus(o0, sum, l), h = times_plus(o1, sum, h);
                put(to, times_plus(l, times_only(d0, scale), get(to))); put(to + 256, times_plus(h, times_only(d1, scale), get(to + 256)));
            });
        });
    }
}
typedef void Positions(const Book *, const uint8_t *, size_t, const Lines &, const int8_t *, const float *, const Side &, float *);
template <int CODE, class I> struct Table;
template <int CODE, int... I> struct Table<CODE, std::integer_sequence<int, I...>> { static constexpr Positions *some[sizeof...(I)] = {positions<CODE, I + 1, columns(CODE, I + 1)>...}; };

// As sweep() in sweep.h, for M <= 16. table: that of BOOK.
template <int CODE> static void rows(const uint8_t *table, const Weights &w, long first, long strips, const Acts &A, int M, float *y, long ldy) {
    const Book book(CODE == BOOK ? table : BOOK_VALUES.of); enum { DEEP = SET / 2 }; const size_t step = block_step(CODE, w); alignas(64) float sums[DEEP][2][16][16]; const int kb = A.groups, parts = (M + most(CODE) - 1) / most(CODE);
    const uint8_t *side = w.side + w.at[first / SET], *q = w.q + first / SET * DEEP * kb * step;
    for (long strip = 0; strip < strips; strip += SET) {
        const int deep = (int)std::min(strips - strip, (long)SET) / 2; memset(sums, 0, sizeof(float) * deep * 512);
        for (int b = 0; b < kb; b++) for (int d = 0; d < deep; d++, q += step, side += side_bytes(CODE, side)) {
            _mm_prefetch((const char *)side + 1024, _MM_HINT_T0); _mm_prefetch((const char *)side + 1088, _MM_HINT_T0);
            const Side m = side_record<CODE, false>(side); const int8_t *const a = A.q + (size_t)b * 8192; const float *const f = A.f + (size_t)b * 64;
            for (int n = 0, line = 0, left = parts; left; left--) {
                const int now = (M - n + left - 1) / left; const Lines later = {q + AHEAD * step, line, (lines(CODE) - line) / left};
                Table<CODE, std::make_integer_sequence<int, most(CODE)>>::some[now - 1](&book, q, w.gap, later, a + 64 * n, f + n, m, sums[d][0][n]); n += now, line += later.count;
            }
        }
        for (int m = 0; m < M; m++) for (int d = 0; d < deep; d++) for (int h = 0; h < 2; h++) memcpy(y + m * ldy + 16 * strip + 32 * d + 16 * h, sums[d][h][m], 64);
    }
}
}
#endif
