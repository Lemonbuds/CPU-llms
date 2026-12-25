// All codes but TABLED times up to 16 positions, on processors without tile instructions. The kernel in sweep.h unpacks a quarter of a double block to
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
//   apart     loads the symbols of row R out of four and gives the weights of the lower and of the upper outputs. `rest` goes from row to row: COARSE, BOOK and TRELLIS3
//             have a part of row 3 in each of the others. So does `above`, for the trellis codes: the numbers that the row before adds to the weights (next)
//   Book      the tables of BOOK and of the trellis codes. OFFSET: their values are zero_of(CODE) larger, so that times the sum of the activations comes off at the end, as in the
//             other codes
//   add       sums of the lower and the upper outputs += products of l and h with the four activations of row R
//   whole     two symbols can stay in one byte: l + 16 h (or l + 8 h) goes into the product as it is, and what the lower outputs have comes off at the end (`upper`).
//             That saves two of the three steps that take a vector of PACKED apart. It needs a product with weights of 8 bits: unsigned ones, or on ARM signed ones,
//             for which the byte is l + 16 (h - 8) in memory (TURN in codes.h)
//   narrow    the sums have 16 bits. They have room for eight rows of PACKED or sixteen of COARSE, then `widen` adds them to the full ones
//   LIMIT     the most positions for which BOOK and TRELLIS3 are multiplied here. With AVX2 the search in their tables takes long, so more than one part does not always pay
//   kept      0, or how many positions at a time are multiplied with weights that were looked up before. That is for more than `most` positions: then the weights of a
//             block are looked up once and stay in the first-level cache, and are not looked up again for every part of the positions. On ARM a search in a table of 64
//             numbers takes three operations, so TRELLIS3 needs 18 for 16 symbols, whose products take two a position (bench/kernel_speed.cpp, on an M3). On the Xeon
//             the trellis codes take 10% to 20% less time with 12 to 16 positions in AVX-512, all codes 6% to 12% less in AVX2. With VNNI TRELLIS4 took a quarter more
// The products are written in assembly because the compiler changes their order otherwise. Then each one waits for the one before it.
#if defined(__aarch64__)
enum { LANES = 4, OFFSET = !SIGNED, LIMIT = 16 }; constexpr bool narrow(int) { return false; }
constexpr bool whole(int code) { return !from_tables(code); }
typedef int8x16_t V; typedef float32x4_t F; typedef int8x16_t In;
AI V zero() { return vdupq_n_s8(0); }
AI V all(int x) { return vdupq_n_s8((int8_t)x); }
AI In inputs(const int8_t *a) { return vld1q_s8(a); }
struct Book { int8x16x4_t low, high, then_low, then_high; Book(const uint8_t *t) : low(vld1q_s8_x4((const int8_t *)t)), high(vld1q_s8_x4((const int8_t *)t + 64)), then_low(vld1q_s8_x4((const int8_t *)t + 128)), then_high(vld1q_s8_x4((const int8_t *)t + 192)) {} };
typedef Book Own;                                                                 // for clang any product in assembly may have changed the memory: it would load a table again after each
struct Above { V low = vdupq_n_s8(0), high = vdupq_n_s8(0); };
template <int CODE, int R> AI void apart(const uint8_t *p, V mask, const Book *book, V &rest, Above &above, V &l, V &h) {
    const auto byte = [](uint8x16_t x) { return vreinterpretq_s8_u8(x); };
    if (CODE == TRELLIS4) {
        const uint8x16_t x = vld1q_u8(p), low = vandq_u8(x, vreinterpretq_u8_s8(mask)), high = vshrq_n_u8(x, 4); const V now = book->low.val[0], then = book->then_low.val[0];
        l = vaddq_s8(vqtbl1q_s8(now, low), above.low), h = vaddq_s8(vqtbl1q_s8(now, high), above.high), above = {vqtbl1q_s8(then, low), vqtbl1q_s8(then, high)};
        return;
    }
    if (CODE == BOOK || CODE == TRELLIS3) {
        const auto look = [&](uint8x16_t x) DIRECT_AI {
            l = vqtbl4q_s8(book->low, x), h = vqtbl4q_s8(book->high, x);
            if (CODE == TRELLIS3) l = vaddq_s8(l, above.low), h = vaddq_s8(h, above.high), above = {vqtbl4q_s8(book->then_low, x), vqtbl4q_s8(book->then_high, x)};
        };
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
constexpr int most(int code) { return code == PACKED ? 9 : code == COARSE || code == TRELLIS4 ? 8 : code == BOOK ? 6 : 3; }      // positions at a time: 32 registers
constexpr int columns(int code, int n) { return code == TRELLIS3 ? 1 : from_tables(code) ? n < 4 ? 2 : 1 : n < 3 ? 4 : n < (code == PACKED ? 6 : 5) ? 2 : 1; }
constexpr int kept(int code) { return from_tables(code) ? 8 : 0; }
constexpr int kept_columns(int n) { return n < 6 ? 2 : 1; }
AI void keep(int8_t *p, V x) { vst1q_s8(p, x); }
AI V give(const int8_t *p) { return vld1q_s8(p); }
#elif defined(__AVX512F__)
enum { LANES = 16, OFFSET = 1, LIMIT = 16 }; constexpr bool narrow(int) { return false; }
constexpr bool whole(int code) { return !from_tables(code); }
typedef __m512i V; typedef __m512 F; typedef const int8_t *In;
AI V zero() { return _mm512_setzero_si512(); }
AI V all(int x) { return _mm512_set1_epi8((char)x); }
AI In inputs(const int8_t *a) { return a; }
struct Book { V t[4]; Book(const uint8_t *p) { for (int i = 0; i < 4; i++) t[i] = _mm512_loadu_si512(p + 64 * i); } };
typedef const Book &Own;
struct Above : Before { Above() : Before{_mm512_setzero_si512(), _mm512_setzero_si512()} {} };
template <int CODE, int R> AI void apart(const uint8_t *p, V mask, const Book *book, V &rest, Above &above, V &l, V &h) {
    const auto give = [&](V x) DIRECT_AI {                                        // the search in a table takes no notice of the two bits at the top
        if constexpr (trellis(CODE)) next_row<CODE>(x, book->t, above, l, h);
        else if (CODE == BOOK) l = _mm512_permutexvar_epi8(x, book->t[0]), h = _mm512_permutexvar_epi8(x, book->t[1]);
        else l = _mm512_and_si512(x, mask), h = CODE == PACKED || R == 3 ? x : _mm512_and_si512(x, _mm512_set1_epi8(63));
    };
    if (four_rows(CODE) && R == 3) return give(rest);
    const V x = _mm512_loadu_si512(p); give(x); if (!four_rows(CODE)) return;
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
constexpr int most(int code) { return code == PACKED ? 14 : trellis(code) ? 10 : 12; }
constexpr int columns(int, int) { return 1; }
constexpr int kept(int code) { return trellis(code) ? 14 : 0; }
constexpr int kept_columns(int) { return 1; }
AI void keep(int8_t *p, V x) { _mm512_store_si512(p, x); }
AI V give(const int8_t *p) { return _mm512_load_si512(p); }
#else
#ifdef __AVXVNNI__
enum { LANES = 8, OFFSET = 1, LIMIT = 10 }; constexpr bool whole(int code) { return !from_tables(code); }
#else
enum { LANES = 8, OFFSET = 0, LIMIT = 16 }; constexpr bool whole(int) { return false; }
#endif
typedef __m256i V; typedef __m256 F; typedef const int8_t *In;
AI V zero() { return _mm256_setzero_si256(); }
AI V all(int x) { return _mm256_set1_epi8((char)x); }
AI In inputs(const int8_t *a) { return a; }
struct Book {                                                                    // each table of 64 in four of 16: the first, and what changes from each to the next
    V t[4][4];
    Book(const uint8_t *p, int zero) {
        const auto sixteen = [&](int k, int i) { return _mm256_sub_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 64 * k + 16 * i))), all(OFFSET || k > 1 ? 0 : zero)); };
        for (int k = 0; k < 4; k++) for (int i = 0; i < 4; i++) t[k][i] = i ? _mm256_xor_si256(sixteen(k, i), sixteen(k, i - 1)) : sixteen(k, 0);
    }
};
typedef const Book &Own;
struct Above { V low = _mm256_setzero_si256(), high = _mm256_setzero_si256(); };
template <int CODE, int R> AI void apart(const uint8_t *p, V mask, const Book *book, V &rest, Above &above, V &l, V &h) {
    if (CODE == TRELLIS4) {
        const V x = _mm256_loadu_si256((const V *)p), low = _mm256_and_si256(x, mask), high = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask), now = book->t[0][0], then = book->t[2][0];
        l = _mm256_add_epi8(_mm256_shuffle_epi8(now, low), above.low), h = _mm256_add_epi8(_mm256_shuffle_epi8(now, high), above.high);
        above = {_mm256_shuffle_epi8(then, low), _mm256_shuffle_epi8(then, high)};
        return;
    }
    if (CODE == BOOK || CODE == TRELLIS3) {
        V x = rest;
        if (R < 3) {
            const V z = _mm256_loadu_si256((const V *)p), top = _mm256_and_si256(_mm256_srli_epi16(z, 6 - 2 * R), _mm256_set1_epi8((char)(3 << 2 * R)));
            x = _mm256_and_si256(z, mask); rest = R ? _mm256_or_si256(rest, top) : top;
        }
        enum { TABLES = CODE == TRELLIS3 ? 4 : 2 }; V y[TABLES]; times<TABLES>([&](auto k) DIRECT_AI { y[k.value] = _mm256_shuffle_epi8(book->t[k.value][0], x); });
        times<3>([&](auto i) DIRECT_AI {                                          // a negative index gives zero
            x = _mm256_add_epi8(x, _mm256_set1_epi8(-16));
            times<TABLES>([&](auto k) DIRECT_AI { y[k.value] = _mm256_xor_si256(y[k.value], _mm256_shuffle_epi8(book->t[k.value][i.value + 1], x)); });
        });
        l = y[0], h = y[1]; if (CODE == TRELLIS3) l = _mm256_add_epi8(l, above.low), h = _mm256_add_epi8(h, above.high), above = {y[TABLES - 2], y[TABLES - 1]};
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
constexpr int most(int code) { return code == PACKED ? 6 : code == COARSE || code == TRELLIS4 ? 5 : 10; }    // 16 registers. BOOK and TRELLIS3: moving some sums to memory and back costs less than a second search
constexpr int columns(int code, int n) { return !from_tables(code) && n < 4 ? 2 : 1; }
#else
constexpr bool narrow(int code) { return !from_tables(code); }
template <int CODE, int R> AI void add(V &low, V &high, V l, V h, In a) {
    const V x = four(a + 4 * R);
    if (from_tables(CODE)) {                                                      // the sign of the weight goes to the activation, so two products fit in 16 bits
        const auto products = [&](V w) DIRECT_AI { return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)), _mm256_set1_epi16(1)); };
        const V p = products(l), q = products(h); __asm__("vpaddd %1, %0, %0" : "+x"(low) : "x"(p)); __asm__("vpaddd %1, %0, %0" : "+x"(high) : "x"(q));
        return;
    }
    const V p = _mm256_maddubs_epi16(l, x), q = _mm256_maddubs_epi16(h, x);
    __asm__("vpaddw %1, %0, %0" : "+x"(low) : "x"(p)); __asm__("vpaddw %1, %0, %0" : "+x"(high) : "x"(q));
}
constexpr int most(int code) { return code == PACKED ? 5 : code == COARSE || code == TRELLIS4 ? 4 : 12; }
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
#else
#ifdef __AVXVNNI__
constexpr int kept(int) { return 0; }
#else
constexpr int kept(int code) { return from_tables(code) ? 5 : 0; }
#endif
constexpr int kept_columns(int) { return 1; }
AI void keep(int8_t *p, V x) { _mm256_store_si256((__m256i *)p, x); }
AI V give(const int8_t *p) { return _mm256_load_si256((const __m256i *)p); }
#endif

#if defined(__aarch64__) || defined(__AVX512F__)
template <int CODE> static Book book_of() { return Book(VALUES<CODE>.of); }
#else
template <int CODE> static Book book_of() { return Book(VALUES<CODE>.of, zero_of(CODE)); }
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

// They are asked for in STEPS steps of the work.
template <int CODE, int STEPS> AI void ask(const Lines &later, size_t gap, int step, int &line) {
    for (; line * STEPS < step * later.count; line++) { const int i = later.from + line; _mm_prefetch((const char *)later.q + i % streams(CODE) * gap + i / streams(CODE) * LINE, LEVEL); }
}
constexpr int rows_at_once(int code) { return four_rows(code) ? 3 : 4; }          // streams that hold four rows
template <int CODE> AI V symbols_mask() { return all(!four_rows(CODE) ? 15 : CODE == COARSE ? 7 : 63); }

// The weights of a double block, for positions<..., true>: [vector of outputs][row of 64][lower, upper outputs], 8 KB.
enum { VECTOR = 4 * LANES };
template <int CODE> static __attribute__((noinline)) void look_up(const Book *tables, const uint8_t *q, size_t gap, const Lines &later, int8_t *to) {
    const V mask = symbols_mask<CODE>(); const Own own = *tables;
    int step = 0, line = 0;
    for (int column = 0; column < 16 / LANES; column++) {
        Above above;
        for (int quarter = 0; quarter < 4; quarter++) {
            const uint8_t *w = q + 64 * quarter + VECTOR * column;
            for (int j = 0; j < 4; j++, w += rows_at_once(CODE) * gap) {
                ask<CODE, 16 * (16 / LANES)>(later, gap, ++step, line);
                V rest;
                times<4>([&](auto r) DIRECT_AI { V l, h; apart<CODE, r.value>(w + r.value * gap, mask, &own, rest, above, l, h); keep(to, l), keep(to + VECTOR, h), to += 2 * VECTOR; });
            }
        }
    }
}

// A double block for N positions, C vectors of outputs at a time. a: the activations of its group, f: their scales and, 32 further, their sums; y: [2][16][16],
// the running sums of outputs 0 .. 15 and of 16 .. 31 by position. a, f and y point to the first of the N positions. READY: q is what look_up() has made.
template <int CODE, int N, int C, bool READY = false> static __attribute__((noinline)) void positions(const Book *tables, const uint8_t *q, size_t gap, const Lines &later, const int8_t *a, const float *f, const Side &m, float *y) {
    enum { NARROW = narrow(CODE), FULL = NARROW ? C : 1, STEPS = 16 * (16 / LANES / C) }; const V mask = symbols_mask<CODE>(); const Own own = *tables;
    int step = 0, line = 0;
    for (int column = 0; column < 16 / LANES; column += C) {
        V low[C][N], high[C][N], all_low[FULL][N], all_high[FULL][N]; Above above[C];
        const auto every = [](auto &&g) DIRECT_AI { times<C>([&](auto c) DIRECT_AI { times<N>([&](auto n) DIRECT_AI { g(c.value, n.value); }); }); };
        every([&](int c, int n) DIRECT_AI { low[c][n] = high[c][n] = zero(); if (NARROW) all_low[c][n] = all_high[c][n] = zero(); });
        for (int quarter = 0; quarter < 4; quarter++) {
            const uint8_t *w = q + 64 * quarter + VECTOR * column; const int8_t *x = a + 1024 * quarter, *made = (const int8_t *)q + 2 * VECTOR * (64 * column + 16 * quarter);
            for (int j = 0; j < 4; j++, w += rows_at_once(CODE) * gap, x += 16, made += 8 * VECTOR) {
                ask<CODE, STEPS>(later, gap, ++step, line);
                In in[N]; times<N>([&](auto n) DIRECT_AI { in[n.value] = inputs(x + 64 * n.value); }); V rest[C];
                times<4>([&](auto r) DIRECT_AI {
                    times<C>([&](auto c) DIRECT_AI {
                        V l, h; if constexpr (READY) l = give(made + 2 * VECTOR * (64 * c.value + r.value)), h = give(made + 2 * VECTOR * (64 * c.value + r.value) + VECTOR);
                        else apart<CODE, r.value>(w + r.value * gap + VECTOR * c.value, mask, &own, rest[c.value], above[c.value], l, h);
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
                if (!from_tables(CODE) || OFFSET) l = times_plus(o0, sum, l), h = times_plus(o1, sum, h);
                put(to, times_plus(l, times_only(d0, scale), get(to))); put(to + 256, times_plus(h, times_only(d1, scale), get(to + 256)));
            });
        });
    }
}
typedef void Positions(const Book *, const uint8_t *, size_t, const Lines &, const int8_t *, const float *, const Side &, float *);
template <int CODE, bool READY, class I> struct Table;
template <int CODE, bool READY, int... I> struct Table<CODE, READY, std::integer_sequence<int, I...>> { static constexpr Positions *some[sizeof...(I)] = {positions<CODE, I + 1, READY ? kept_columns(I + 1) : columns(CODE, I + 1), READY>...}; };

// As sweep() in sweep.h, for M <= 16.
template <int CODE> static void rows(const uint8_t *, const Weights &w, long first, long strips, const Acts &A, int M, float *y, long ldy) {
    const Book book = book_of<from_tables(CODE) ? CODE : (int)BOOK>(); enum { DEEP = SET / 2 }; const size_t step = block_step(CODE, w); alignas(64) float sums[DEEP][2][16][16]; const int kb = A.groups;
    const bool ready = kept(CODE) && M > most(CODE); const int each = ready ? kept(CODE) : most(CODE), parts = (M + each - 1) / each; alignas(64) int8_t made[kept(CODE) ? 8192 : 1];
    const uint8_t *side = w.side + w.at[first / SET], *q = w.q + first / SET * DEEP * kb * step;
    for (long strip = 0; strip < strips; strip += SET) {
        const int deep = (int)std::min(strips - strip, (long)SET) / 2; memset(sums, 0, sizeof(float) * deep * 512);
        for (int b = 0; b < kb; b++) for (int d = 0; d < deep; d++, q += step, side += side_bytes(CODE, side)) {
            _mm_prefetch((const char *)side + 1024, _MM_HINT_T0); _mm_prefetch((const char *)side + 1088, _MM_HINT_T0);
            const Side m = side_record<CODE, false>(side); const int8_t *const a = A.q + (size_t)b * 8192; const float *const f = A.f + (size_t)b * 64;
            int line = 0;
            if constexpr (kept(CODE) > 0) if (ready) {
                const Lines later = {q + AHEAD * step, 0, lines(CODE) / (parts + 1)};
                look_up<CODE>(&book, q, w.gap, later, made), line = later.count;
            }
            for (int n = 0, left = parts; left; left--) {
                const int now = (M - n + left - 1) / left; const Lines later = {q + AHEAD * step, line, (lines(CODE) - line) / left};
                if constexpr (kept(CODE) > 0) if (ready) Table<CODE, true, std::make_integer_sequence<int, kept(CODE)>>::some[now - 1](&book, (const uint8_t *)made, w.gap, later, a + 64 * n, f + n, m, sums[d][0][n]);
                if (!ready) Table<CODE, false, std::make_integer_sequence<int, most(CODE)>>::some[now - 1](&book, q, w.gap, later, a + 64 * n, f + n, m, sums[d][0][n]);
                n += now, line += later.count;
            }
        }
        for (int m = 0; m < M; m++) for (int d = 0; d < deep; d++) for (int h = 0; h < 2; h++) memcpy(y + m * ldy + 16 * strip + 32 * d + 16 * h, sums[d][h][m], 64);
    }
}
}
#endif
