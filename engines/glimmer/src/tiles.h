// The tile instructions of AMX and a few others in software, for processors that lack them: every AVX-512 processor with VNNI can run the engine then (Ice
// Lake and later, Zen 4 and later; Cascade Lake too), and with avx2.h those that have only AVX2. Where the processor has an instruction, the compiler uses it
// and nothing here applies.
//
// The results are the same bit for bit. The products of integers are exact, and those of BF16 are added up in the order of TDPBF16PS: even and odd ones apart,
// from zero, then both to what the tile had. A tile product takes 128 cycles or more instead of 16, with AVX2 256 or more.
#pragma once
#ifdef __aarch64__
#include "neon.h"
#else
#include <immintrin.h>
#endif
#include <stdint.h>
#include <string.h>
#include <utility>
#ifdef __AMX_TILE__
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if !defined(__AVX512F__) && !defined(__aarch64__)
#include "avx2.h"
#endif
#define TILES_AI static inline __attribute__((always_inline))

#ifdef __AMX_TILE__
enum { SOFT_TILES = 0, SIGNED_IS_FAST = 1 };                                      // SIGNED_IS_FAST: a product of two signed factors takes no longer than one of a signed and an unsigned
#else
#ifdef __aarch64__
enum { SOFT_TILES = 1, SIGNED_IS_FAST = 1 };
#else
enum { SOFT_TILES = 1, SIGNED_IS_FAST = 0 };
#endif
namespace soft {
// A tile has 16 rows of 64 bytes, as all code here configures them. After a load it is only a note where its rows lie: nobody here changes that memory before
// the tile is used for the last time. The first sum that goes to a tile puts it into memory of its own.
struct Tile {
    const uint8_t *at; size_t stride; int apart; alignas(64) uint8_t own[16][64]; alignas(64) float half[2][16][16];
    __m512i row(int i) const { return _mm512_loadu_si512(at + i * stride); }
    void mine() { at = own[0], stride = 64; }
    // The even and the odd BF16 numbers of the first n rows as floats, for products. They are kept until the next load.
    void split(int n) {
        const __m512i high = _mm512_set1_epi32(0xFFFF0000); int i = apart; if (i >= n) return;
        for (; i < n; i++) { const __m512i x = row(i); _mm512_store_si512(half[0][i], _mm512_slli_epi32(x, 16)); _mm512_store_si512(half[1][i], _mm512_and_si512(x, high)); }
        apart = n;
    }
};
static thread_local Tile *tiles = 0;                                              // eight, of this thread, from its first configuration on
static void configure() {
    if (!tiles) { tiles = new Tile[8](); for (int t = 0; t < 8; t++) tiles[t].mine(); }
#ifdef __aarch64__                                                                // tile products take denormal numbers as zero
    uint64_t c; __asm__ volatile("mrs %0, fpcr" : "=r"(c)); __asm__ volatile("msr fpcr, %0" : : "r"(c | 1 << 24));
#else
    _mm_setcsr(_mm_getcsr() | 0x8040);
#endif
}
TILES_AI void load(int t, const void *p, size_t stride) { tiles[t].at = (const uint8_t *)p, tiles[t].stride = stride, tiles[t].apart = 0; }
TILES_AI void store(int t, void *p, size_t stride) { const Tile &x = tiles[t]; for (int i = 0; i < 16; i++) _mm512_storeu_si512((char *)p + i * stride, x.row(i)); }
TILES_AI void zero(int t) { memset(tiles[t].own, 0, 1024); tiles[t].mine(); }
static thread_local int rows = 16;                                                // of the sums, that products have to work out: here every row takes time

#ifdef __AVX512F__
// s += the products of x with four bytes or a float at p, for every element. Written in assembly because the compiler moves and spills sums between these.
template <bool SIGNED_W> TILES_AI void dot(__m512i &s, __m512i x, const void *p) {
    const int32_t &y = *(const int32_t *)p;
    if (SIGNED_W) __asm__("vpdpbusd %2, %1, %0" : "+v"(s) : "v"(_mm512_set1_epi32(y)), "v"(x)); else __asm__("vpdpbusd %2%{1to16%}, %1, %0" : "+v"(s) : "v"(x), "m"(y));
}
TILES_AI void dot(__m512 &s, __m512 x, const float &y) { __asm__("vfmadd231ps %2%{1to16%}, %1, %0" : "+v"(s) : "v"(x), "m"(y)); }

// c += a * w for bytes. SIGNED_A: a is signed; SIGNED_W: w is. VPDPBUSD takes unsigned times signed, so for two signed ones 128 is added to a and 128 times
// the sums over w are taken away.
template <bool SIGNED_A, bool SIGNED_W, int N> static __attribute__((noinline)) void bytes(Tile &C, const Tile &A, const Tile &W) {      // the first N rows
    static_assert(SIGNED_A || SIGNED_W, "");
    const uint8_t *p = A.at; size_t stride = A.stride; alignas(64) uint8_t shifted[N][64]; __m512i s[N], less = _mm512_setzero_si512();
#pragma GCC unroll 16
    for (int m = 0; m < N; m++) s[m] = C.row(m);
    if (SIGNED_A && SIGNED_W) {
        const __m512i top = _mm512_set1_epi8(-128);
        for (int m = 0; m < N; m++) _mm512_store_si512(shifted[m], _mm512_xor_si512(A.row(m), top));
        for (int k = 0; k < 16; k++) less = _mm512_dpbusd_epi32(less, top, W.row(k));
        p = shifted[0], stride = 64;
    }
    for (int k = 0; k < 16; k++) {
        const __m512i x = W.row(k);
#pragma GCC unroll 16
        for (int m = 0; m < N; m++) dot<SIGNED_W>(s[m], x, p + m * stride + 4 * k);
    }
    C.mine();
#pragma GCC unroll 16
    for (int m = 0; m < N; m++) _mm512_store_si512(C.own[m], SIGNED_A && SIGNED_W ? _mm512_sub_epi32(s[m], less) : s[m]);
}
template <bool SIGNED_A, bool SIGNED_W> TILES_AI void bytes(int c, int a, int w) {
    Tile &C = tiles[c]; const Tile &A = tiles[a], &W = tiles[w];
    typedef void Rows(Tile &, const Tile &, const Tile &);
#define SOFT_ROWS(n) bytes<SIGNED_A, SIGNED_W, n>
    static Rows *const some[17] = {0, SOFT_ROWS(1), SOFT_ROWS(2), SOFT_ROWS(3), SOFT_ROWS(4), SOFT_ROWS(5), SOFT_ROWS(6), SOFT_ROWS(7), SOFT_ROWS(8), SOFT_ROWS(9), SOFT_ROWS(10), SOFT_ROWS(11), SOFT_ROWS(12), SOFT_ROWS(13), SOFT_ROWS(14), SOFT_ROWS(15), SOFT_ROWS(16)};
#undef SOFT_ROWS
    some[rows](C, A, W);
}
template <int N> static __attribute__((noinline)) void part(float (*c)[16], const float (*x)[16][16], const float (*y)[16][16]) {      // N rows: even and odd products apart, from zero
    __m512 s[2][N];
#pragma GCC unroll 16
    for (int m = 0; m < N; m++) s[0][m] = s[1][m] = _mm512_setzero_ps();
    for (int k = 0; k < 16; k++) {
        const __m512 even = _mm512_load_ps(y[0][k]), odd = _mm512_load_ps(y[1][k]);
#pragma GCC unroll 16
        for (int m = 0; m < N; m++) dot(s[0][m], even, x[0][m][k]), dot(s[1][m], odd, x[1][m][k]);
    }
#pragma GCC unroll 16
    for (int m = 0; m < N; m++) _mm512_store_ps(c[m], _mm512_add_ps(_mm512_load_ps(c[m]), _mm512_add_ps(s[0][m], s[1][m])));
}
enum { PART = 12 };                                                               // rows at a time: 32 registers

#elif defined(__aarch64__)
// Up to five rows of the sums stay in 20 registers at a time. A factor of 4 bytes comes from a register that holds four of them.
template <int KIND> void dot(int32x4_t &s, int8x16_t w, int8x16_t a, int lane);                    // KIND 0: both signed, 1: w unsigned, 2: a unsigned
#define SOFT_LANES(CALL) switch (lane) { case 0: s = CALL(0); break; case 1: s = CALL(1); break; case 2: s = CALL(2); break; default: s = CALL(3); }
// Written in assembly because the compiler changes the order of these otherwise, so that each one waits for the one before it.
#define SOFT_CALL(i) s; __asm__ volatile("sdot %0.4s, %1.16b, %2.4b[" #i "]" : "+w"(s) : "w"(w), "w"(a))
template <> inline __attribute__((always_inline)) void dot<0>(int32x4_t &s, int8x16_t w, int8x16_t a, int lane) { SOFT_LANES(SOFT_CALL) }
#undef SOFT_CALL
#ifdef __ARM_FEATURE_MATMUL_INT8
enum { MIXED = 1 };                                                               // products of unsigned and signed bytes
#define SOFT_CALL(i) vusdotq_laneq_s32(s, vreinterpretq_u8_s8(w), a, i)
template <> inline __attribute__((always_inline)) void dot<1>(int32x4_t &s, int8x16_t w, int8x16_t a, int lane) { SOFT_LANES(SOFT_CALL) }
#undef SOFT_CALL
#define SOFT_CALL(i) vsudotq_laneq_s32(s, w, vreinterpretq_u8_s8(a), i)
template <> inline __attribute__((always_inline)) void dot<2>(int32x4_t &s, int8x16_t w, int8x16_t a, int lane) { SOFT_LANES(SOFT_CALL) }
#undef SOFT_CALL
#else
enum { MIXED = 0 };
#endif
#undef SOFT_LANES
template <int KIND, int R> static __attribute__((noinline)) void few_rows(int32_t *c, const uint8_t *a, size_t stride, const uint8_t *w, size_t w_stride) {
    int32x4_t s[R][4]; const int8_t *const p = (const int8_t *)a;
#pragma GCC unroll 5
    for (int m = 0; m < R; m++)
#pragma GCC unroll 4
        for (int i = 0; i < 4; i++) s[m][i] = vld1q_s32(c + 16 * m + 4 * i);
#pragma GCC unroll 4
    for (int q = 0; q < 4; q++) {
        int8x16_t x[R];
#pragma GCC unroll 5
        for (int m = 0; m < R; m++) x[m] = vld1q_s8(p + m * stride + 16 * q);
#pragma GCC unroll 4
        for (int k = 0; k < 4; k++, w += w_stride) {
            const int8x16x4_t y = {{vld1q_s8((const int8_t *)w), vld1q_s8((const int8_t *)w + 16), vld1q_s8((const int8_t *)w + 32), vld1q_s8((const int8_t *)w + 48)}};
#pragma GCC unroll 5
            for (int m = 0; m < R; m++)
#pragma GCC unroll 4
                for (int i = 0; i < 4; i++) dot<KIND>(s[m][i], y.val[i], x[m], k);
        }
    }
#pragma GCC unroll 5
    for (int m = 0; m < R; m++)
#pragma GCC unroll 4
        for (int i = 0; i < 4; i++) vst1q_s32(c + 16 * m + 4 * i, s[m][i]);
}
template <bool SIGNED_A, bool SIGNED_W> static __attribute__((noinline)) void bytes(int c, int a, int w) {
    static_assert(SIGNED_A || SIGNED_W, "");
    // Without instructions for mixed signs 128 is taken from the unsigned factor, and 128 times the sums over the other one is added at the end.
    enum { KIND = SIGNED_A && SIGNED_W ? 0 : !MIXED ? 0 : SIGNED_A ? 1 : 2, LIFT_A = !MIXED && !SIGNED_A, LIFT_W = !MIXED && !SIGNED_W }; const int n = rows; const int8x16_t top = vdupq_n_s8(-128), one = vdupq_n_s8(1);
    Tile &C = tiles[c]; const Tile &A = tiles[a], &W = tiles[w]; const uint8_t *p = A.at, *q = W.at; size_t p_stride = A.stride, q_stride = W.stride; alignas(64) uint8_t lifted[16][64];
    if (C.at != C.own[0]) { for (int m = 0; m < 16; m++) _mm512_store_si512(C.own[m], C.row(m)); C.mine(); }
    int32_t *const sum = (int32_t *)C.own[0];
    if (LIFT_A) {
        int32x4_t s[4] = {}; for (int k = 0; k < 16; k++) for (int i = 0; i < 4; i++) s[i] = vdotq_s32(s[i], one, vld1q_s8((const int8_t *)q + k * q_stride + 16 * i));
        for (int m = 0; m < n; m++) for (int i = 0; i < 4; i++) { vst1q_s8((int8_t *)lifted[m] + 16 * i, veorq_s8(vld1q_s8((const int8_t *)p + m * p_stride + 16 * i), top)); int32_t *const x = sum + 16 * m + 4 * i; vst1q_s32(x, vaddq_s32(vld1q_s32(x), vshlq_n_s32(s[i], 7))); }
        p = lifted[0], p_stride = 64;
    }
    if (LIFT_W) {
        for (int m = 0; m < n; m++) {
            const int8_t *const x = (const int8_t *)p + m * p_stride; const int32x4_t more = vdupq_n_s32(128 * vaddvq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), one, vld1q_s8(x)), one, vld1q_s8(x + 16)), one, vld1q_s8(x + 32)), one, vld1q_s8(x + 48))));
            for (int i = 0; i < 4; i++) vst1q_s32(sum + 16 * m + 4 * i, vaddq_s32(vld1q_s32(sum + 16 * m + 4 * i), more));
        }
        for (int k = 0; k < 16; k++) for (int i = 0; i < 4; i++) vst1q_s8((int8_t *)lifted[k] + 16 * i, veorq_s8(vld1q_s8((const int8_t *)q + k * q_stride + 16 * i), top));
        q = lifted[0], q_stride = 64;
    }
    typedef void Rows(int32_t *, const uint8_t *, size_t, const uint8_t *, size_t); static Rows *const some[6] = {0, few_rows<KIND, 1>, few_rows<KIND, 2>, few_rows<KIND, 3>, few_rows<KIND, 4>, few_rows<KIND, 5>};
    for (int m = 0, parts = (n + 4) / 5; parts; parts--) { const int r = (n - m + parts - 1) / parts; some[r](sum + 16 * m, p + m * p_stride, p_stride, q, q_stride); m += r; }                // parts of nearly the same size
}
template <int N> static __attribute__((noinline)) void part(float (*c)[16], const float (*x)[16][16], const float (*y)[16][16]) {      // N rows: even and odd products apart, from zero
    float32x4_t s[N][2][4]; for (auto &u : s) for (auto &v : u) for (auto &z : v) z = vdupq_n_f32(0);
    for (int k = 0; k < 16; k += 4) {
        float32x4_t g[N][2]; for (int m = 0; m < N; m++) for (int odd = 0; odd < 2; odd++) g[m][odd] = vld1q_f32(x[odd][m] + k);
#define SOFT_STEP(l) \
        for (int odd = 0; odd < 2; odd++) for (int i = 0; i < 4; i++) { \
            const float32x4_t v = vld1q_f32(y[odd][k + l] + 4 * i); \
            for (int m = 0; m < N; m++) __asm__ volatile("fmla %0.4s, %1.4s, %2.s[" #l "]" : "+w"(s[m][odd][i]) : "w"(v), "w"(g[m][odd])); \
        }
        SOFT_STEP(0) SOFT_STEP(1) SOFT_STEP(2) SOFT_STEP(3)
#undef SOFT_STEP
    }
    for (int m = 0; m < N; m++) for (int i = 0; i < 4; i++) vst1q_f32(c[m] + 4 * i, vaddq_f32(vld1q_f32(c[m] + 4 * i), vaddq_f32(s[m][0][i], s[m][1][i])));
}
enum { PART = 3 };                                                                // rows at a time: 24 of the 32 registers for the sums, and the chip has something to do while it waits for one
#else
// With 16 registers of 256 bits: six rows of the sums stay in them at a time.
// Without VPDPBUSD the bytes of one factor are taken as they are without their sign, which goes to the other factor (`flip`). So no sum of two products leaves
// 16 bits. For this both factors are signed, `lift` has made them so, and what that changed is taken from the sums at the end.
#ifdef __AVXVNNI__
enum { VNNI = 1 };
#else
enum { VNNI = 0 };
#endif
template <bool A_FIRST> TILES_AI void dot(__m256i &s, __m256i x, __m256i w, __m256i plain) {      // A_FIRST: x, of a, is the unsigned factor. plain: of the unsigned one its bytes without signs
#ifdef __AVXVNNI__
    if (A_FIRST) __asm__("%{vex%} vpdpbusd %2, %1, %0" : "+x"(s) : "x"(x), "x"(w)); else __asm__("%{vex%} vpdpbusd %2, %1, %0" : "+x"(s) : "x"(w), "x"(x));
#else
    const __m256i y = _mm256_madd_epi16(_mm256_maddubs_epi16(plain, A_FIRST ? _mm256_sign_epi8(w, x) : _mm256_sign_epi8(x, w)), _mm256_set1_epi16(1)); __asm__("vpaddd %1, %0, %0" : "+x"(s) : "x"(y));
#endif
}
template <int N, bool A_FIRST> static __attribute__((noinline)) void six(int32_t *c, const uint8_t *a, size_t stride, const uint8_t *w, size_t w_stride) {      // N rows of the sums. Variables with names: an array would go to memory every time
    __m256i *const to = (__m256i *)c;
#define SOFT_ROW(m) __m256i s##m = to[2 * m < 2 * N ? 2 * m : 0], t##m = to[2 * m < 2 * N ? 2 * m + 1 : 0];
    SOFT_ROW(0) SOFT_ROW(1) SOFT_ROW(2) SOFT_ROW(3) SOFT_ROW(4) SOFT_ROW(5)
#undef SOFT_ROW
    for (int k = 0; k < 16; k++, a += 4, w += w_stride) {
        const __m256i w0 = _mm256_loadu_si256((const __m256i *)w), w1 = _mm256_loadu_si256((const __m256i *)(w + 32)), p0 = VNNI || A_FIRST ? w0 : _mm256_abs_epi8(w0), p1 = VNNI || A_FIRST ? w1 : _mm256_abs_epi8(w1);
#define SOFT_ROW(m) const __m256i x = _mm256_castps_si256(_mm256_broadcast_ss((const float *)(a + m * stride))), p = VNNI || !A_FIRST ? x : _mm256_abs_epi8(x); dot<A_FIRST>(s##m, x, w0, A_FIRST ? p : p0); dot<A_FIRST>(t##m, x, w1, A_FIRST ? p : p1);
        { SOFT_ROW(0) } if (N > 1) { SOFT_ROW(1) } if (N > 2) { SOFT_ROW(2) } if (N > 3) { SOFT_ROW(3) } if (N > 4) { SOFT_ROW(4) } if (N > 5) { SOFT_ROW(5) }
#undef SOFT_ROW
    }
#define SOFT_ROW(m) if (N > m) to[2 * m] = s##m, to[2 * m + 1] = t##m;
    SOFT_ROW(0) SOFT_ROW(1) SOFT_ROW(2) SOFT_ROW(3) SOFT_ROW(4) SOFT_ROW(5)
#undef SOFT_ROW
}
template <bool SIGNED_A, bool SIGNED_W, bool LOW_A = false> static __attribute__((noinline)) void bytes(int c, int a, int w) {      // LOW_A: a may hold -128, whose sign cannot be changed
    static_assert(SIGNED_A || SIGNED_W, "");
    // VPDPBUSD wants one factor of either kind, the way without it two signed ones: 128 goes to the unsigned side or away from it.
    enum { LIFT_A = VNNI ? SIGNED_A && SIGNED_W : !SIGNED_A, LIFT_W = !VNNI && !SIGNED_W, A_FIRST = VNNI ? SIGNED_W : !SIGNED_A || LOW_A }; const __m512i top = _mm512_set1_epi8(-128), one = _mm512_set1_epi8(1);
    Tile &C = tiles[c]; const Tile &A = tiles[a], &W = tiles[w]; const uint8_t *p = A.at, *q = W.at; size_t p_stride = A.stride, q_stride = W.stride; alignas(64) uint8_t lifted[16][64];
    if (C.at != C.own[0]) { for (int m = 0; m < 16; m++) _mm512_store_si512(C.own[m], C.row(m)); C.mine(); }
    __m512i less = _mm512_setzero_si512(); alignas(64) int32_t more[16];          // 128 times the sums over w for every column, or over a for every row
    const int n = rows;
    if (LIFT_A) { for (int m = 0; m < n; m++) _mm512_store_si512(lifted[m], _mm512_xor_si512(A.row(m), top)); for (int k = 0; k < 16; k++) less = _mm512_dpbusd_epi32(less, top, W.row(k)); p = lifted[0], p_stride = 64; }
    if (LIFT_W) { for (int k = 0; k < 16; k++) _mm512_store_si512(lifted[k], _mm512_xor_si512(W.row(k), top)); for (int m = 0; m < n; m++) more[m] = 128 * _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), one, A.row(m))); q = lifted[0], q_stride = 64; }
    typedef void Six(int32_t *, const uint8_t *, size_t, const uint8_t *, size_t); static Six *const some[7] = {0, six<1, A_FIRST>, six<2, A_FIRST>, six<3, A_FIRST>, six<4, A_FIRST>, six<5, A_FIRST>, six<6, A_FIRST>};
    for (int m = 0; m < n; m += 6) some[n - m < 6 ? n - m : 6]((int32_t *)C.own[m], p + m * p_stride, p_stride, q, q_stride);
    // The sums over a - 128 are too small by 128 times those of w, the sums over a + 128 too large by as much.
    if (LIFT_A) for (int m = 0; m < n; m++) _mm512_store_si512(C.own[m], SIGNED_A ? _mm512_sub_epi32(C.row(m), less) : _mm512_add_epi32(C.row(m), less));
    if (LIFT_W) for (int m = 0; m < n; m++) _mm512_store_si512(C.own[m], _mm512_add_epi32(C.row(m), _mm512_set1_epi32(more[m])));
}
// The same for weights from 0 to 15. Without VPDPBUSD they are twice as fast: the sums of eight products of pairs fit into 16 bits.
template <int N> static __attribute__((noinline)) void six_small(int32_t *c, const uint8_t *a, size_t stride, const uint8_t *w, size_t w_stride) {
    __m256i *const to = (__m256i *)c; const __m256i one = _mm256_set1_epi16(1);
    for (int half = 0; half < 2; half++) {
#define SOFT_ROW(m) __m256i s##m = _mm256_setzero_si256(), t##m = s##m;
        SOFT_ROW(0) SOFT_ROW(1) SOFT_ROW(2) SOFT_ROW(3) SOFT_ROW(4) SOFT_ROW(5)
#undef SOFT_ROW
        for (int k = 0; k < 8; k++, a += 4, w += w_stride) {
            const __m256i w0 = _mm256_loadu_si256((const __m256i *)w), w1 = _mm256_loadu_si256((const __m256i *)(w + 32));
#define SOFT_ROW(m) const __m256i x = _mm256_castps_si256(_mm256_broadcast_ss((const float *)(a + m * stride))), y = _mm256_maddubs_epi16(w0, x), z = _mm256_maddubs_epi16(w1, x); __asm__("vpaddw %1, %0, %0" : "+x"(s##m) : "x"(y)); __asm__("vpaddw %1, %0, %0" : "+x"(t##m) : "x"(z));
            { SOFT_ROW(0) } if (N > 1) { SOFT_ROW(1) } if (N > 2) { SOFT_ROW(2) } if (N > 3) { SOFT_ROW(3) } if (N > 4) { SOFT_ROW(4) } if (N > 5) { SOFT_ROW(5) }
#undef SOFT_ROW
        }
#define SOFT_ROW(m) if (N > m) to[2 * m] = _mm256_add_epi32(to[2 * m], _mm256_madd_epi16(s##m, one)), to[2 * m + 1] = _mm256_add_epi32(to[2 * m + 1], _mm256_madd_epi16(t##m, one));
        SOFT_ROW(0) SOFT_ROW(1) SOFT_ROW(2) SOFT_ROW(3) SOFT_ROW(4) SOFT_ROW(5)
#undef SOFT_ROW
    }
}
static __attribute__((noinline)) void small(int c, int a, int w) {
    Tile &C = tiles[c]; const Tile &A = tiles[a], &W = tiles[w];
    if (C.at != C.own[0]) { for (int m = 0; m < 16; m++) _mm512_store_si512(C.own[m], C.row(m)); C.mine(); }
    typedef void Six(int32_t *, const uint8_t *, size_t, const uint8_t *, size_t); static Six *const some[7] = {0, six_small<1>, six_small<2>, six_small<3>, six_small<4>, six_small<5>, six_small<6>};
    for (int m = 0; m < rows; m += 6) some[rows - m < 6 ? rows - m : 6]((int32_t *)C.own[m], A.at + m * A.stride, A.stride, W.at, W.stride);
}
template <int N> static __attribute__((noinline)) void part(float (*to)[16], const float (*x)[16][16], const float (*y)[16][16]) {      // N rows: even and odd products apart, from zero
    float *const c = to[0];
#define SOFT_ROW(m) __m256 e##m = _mm256_setzero_ps(), f##m = e##m, o##m = e##m, p##m = e##m;
    SOFT_ROW(0) SOFT_ROW(1) SOFT_ROW(2)
#undef SOFT_ROW
    for (int k = 0; k < 16; k++) {
        const float *const u = y[0][k], *const v = y[1][k];
#define SOFT_ROW(m) const __m256 g = _mm256_broadcast_ss(x[0][m] + k), h = _mm256_broadcast_ss(x[1][m] + k); e##m = _mm256_fmadd_ps(g, _mm256_load_ps(u), e##m); f##m = _mm256_fmadd_ps(g, _mm256_load_ps(u + 8), f##m); o##m = _mm256_fmadd_ps(h, _mm256_load_ps(v), o##m); p##m = _mm256_fmadd_ps(h, _mm256_load_ps(v + 8), p##m);
        { SOFT_ROW(0) } if (N > 1) { SOFT_ROW(1) } if (N > 2) { SOFT_ROW(2) }
#undef SOFT_ROW
    }
#define SOFT_ROW(m) if (N > m) _mm256_store_ps(c + 16 * m, _mm256_add_ps(_mm256_load_ps(c + 16 * m), _mm256_add_ps(e##m, o##m))), _mm256_store_ps(c + 16 * m + 8, _mm256_add_ps(_mm256_load_ps(c + 16 * m + 8), _mm256_add_ps(f##m, p##m)));
    SOFT_ROW(0) SOFT_ROW(1) SOFT_ROW(2)
#undef SOFT_ROW
}
enum { PART = 3 };
#endif
template <int... N> static void parts(float (*c)[16], const float (*x)[16][16], const float (*y)[16][16], int n, std::integer_sequence<int, N...>) {
    typedef void Rows(float (*)[16], const float (*)[16][16], const float (*)[16][16]); static Rows *const some[] = {part<N + 1>...};
    for (int m = 0, left = (n + PART - 1) / PART; left; left--) { const int now = (n - m + left - 1) / left; some[now - 1](c + m, (const float (*)[16][16])x[0][m], y); m += now; }      // parts of nearly the same size
}
static __attribute__((noinline)) void floats(int c, int a, int w) {
    Tile &C = tiles[c], &A = tiles[a], &W = tiles[w]; const int n = rows; A.split(n); W.split(16);
    if (C.at != C.own[0]) { for (int m = 0; m < 16; m++) _mm512_store_si512(C.own[m], C.row(m)); C.mine(); }
    parts((float (*)[16])C.own[0], A.half, W.half, n, std::make_integer_sequence<int, PART>());
}
}
#undef _tile_loadd
#undef _tile_stream_loadd
#undef _tile_stored
#undef _tile_zero
#undef _tile_dpbssd
#undef _tile_dpbusd
#undef _tile_dpbf16ps
#define _tile_loadd(t, p, stride) soft::load(t, p, stride)
#define _tile_stream_loadd(t, p, stride) soft::load(t, p, stride)
#define _tile_stored(t, p, stride) soft::store(t, p, stride)
#define _tile_zero(t) soft::zero(t)
#define _tile_dpbssd(c, a, w) soft::bytes<true, true>(c, a, w)
#define _tile_dpbusd(c, a, w) soft::bytes<false, true>(c, a, w)
#define _tile_dpbf16ps(c, a, w) soft::floats(c, a, w)
#endif

// _tile_dpbssd for an A that may hold -128 and a W that does not.
#if defined(__AMX_TILE__) || defined(__AVX512F__) || defined(__AVXVNNI__) || defined(__aarch64__)
#define TILE_DPBSSD_LOW(c, a, w) _tile_dpbssd(c, a, w)
#else
#define TILE_DPBSSD_LOW(c, a, w) soft::bytes<true, true, true>(c, a, w)
#endif

// The same instructions with tile numbers as template arguments. The compiler has to know that tiles read and write memory.
//
// tile_free, TILE_FREE: nobody needs the numbers of this tile any more. The kernels say so right after the last product with a tile, and they load a tile no sooner than just before
// its first one. On a computer in the cloud a stranger often uses the other half of a core. Then this half seems to have places for the contents of few tiles only, and a tile set to
// zero takes none. With tiles loaded one or two products ahead, as is best on a quiet core by up to 1.5%, and kept until the next load, a double block read for 96 positions took
// 1,340 to 1,720 ns there, this way 930 to 1,150; on a quiet core 600 to 610. (Found with ../../ternary/checks/tiles.cpp.)
#ifdef __AMX_TILE__
template <int T> TILES_AI void tile_load(const void *p, size_t stride) { __asm__ volatile("tileloadd (%0,%1,1), %%tmm%c2" : : "r"(p), "r"(stride), "i"(T) : "memory"); }
template <int T> TILES_AI void tile_stream(const void *p) { __asm__ volatile("tileloaddt1 (%0,%1,1), %%tmm%c2" : : "r"(p), "r"((size_t)64), "i"(T) : "memory"); }      // leaves no copy in the first-level cache
template <int C, int A, int W> TILES_AI void tile_product() { __asm__ volatile("tdpbsud %%tmm%c2, %%tmm%c1, %%tmm%c0" : : "i"(C), "i"(A), "i"(W)); }        // C += A (int8) * W (uint8)
template <int C, int A, int W> TILES_AI void tile_product_signed() { __asm__ volatile("tdpbssd %%tmm%c2, %%tmm%c1, %%tmm%c0" : : "i"(C), "i"(A), "i"(W)); }  // C += A (int8) * W (int8)
template <int T> TILES_AI void tile_zero() { __asm__ volatile("tilezero %%tmm%c0" : : "i"(T)); }
template <int T> TILES_AI void tile_out(void *p) { __asm__ volatile("tilestored %%tmm%c2, (%0,%1,1)" : : "r"(p), "r"((size_t)64), "i"(T) : "memory"); tile_zero<T>(); }
#define TILE_FREE(t) _tile_zero(t)
template <int T> TILES_AI void tile_free() { tile_zero<T>(); }
#else
template <int T> TILES_AI void tile_load(const void *p, size_t stride) { soft::load(T, p, stride); }
template <int T> TILES_AI void tile_stream(const void *p) { soft::load(T, p, 64); }
template <int C, int A, int W> TILES_AI void tile_product() { soft::bytes<true, false>(C, A, W); }
template <int C, int A, int W> TILES_AI void tile_product_signed() { soft::bytes<true, true>(C, A, W); }
template <int T> TILES_AI void tile_zero() { soft::zero(T); }
template <int T> TILES_AI void tile_out(void *p) { soft::store(T, p, 64); soft::zero(T); }
#define TILE_FREE(t) ((void)0)
template <int T> TILES_AI void tile_free() {}
#endif
// C += A (int8) * W (0 .. 15). SMALL_IS_FASTER: on processors without an instruction for four products of an unsigned and a signed byte, and on
// all of ARM, because PACKED's bytes cannot be multiplied as they lie in memory there (TURN in codes.h).
#if !defined(__AMX_TILE__) && defined(__aarch64__)
enum { SMALL_IS_FASTER = 1 };
template <int C, int A, int W> TILES_AI void tile_product_small() { soft::bytes<true, true>(C, A, W); }
#elif !defined(__AMX_TILE__) && !defined(__AVX512F__)
enum { SMALL_IS_FASTER = !soft::VNNI };
template <int C, int A, int W> TILES_AI void tile_product_small() { soft::small(C, A, W); }
#else
enum { SMALL_IS_FASTER = 0 };
template <int C, int A, int W> TILES_AI void tile_product_small() { tile_product<C, A, W>(); }
#endif
// Only the first n rows of the sums are wanted, until this is called again with 16. The unit needs as long for few rows as for many, the software does not.
static inline void tile_rows(int n) {
#ifndef __AMX_TILE__
    soft::rows = n;
#endif
}

// Before the first tile instruction of a thread: all tiles get 16 rows of 64 bytes. False when the kernel does not grant AMX.
static inline bool tiles_on() {
#ifdef __AMX_TILE__
    if (syscall(SYS_arch_prctl, 0x1023, 18)) return false;
    struct alignas(64) { uint8_t palette, start, zero[14]; uint16_t colsb[16]; uint8_t rows[16]; } c; memset(&c, 0, sizeof c); c.palette = 1;
    for (int i = 0; i < 8; i++) c.rows[i] = 16, c.colsb[i] = 64;
    _tile_loadconfig(&c);
#else
    soft::configure();
#endif
    return true;
}

#if defined(__AVX512F__) && !defined(__AVX512BF16__)
namespace soft {
TILES_AI __m512i rounded16(__m512 x) {                                            // to BF16 in the lower halves: to the nearest, to even in the middle, denormal numbers to zero
    const __m512i i = _mm512_castps_si512(x), one = _mm512_set1_epi32(1), y = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(i, _mm512_set1_epi32(0x7FFF)), _mm512_and_si512(_mm512_srli_epi32(i, 16), one)), 16);
    const __mmask16 tiny = _mm512_testn_epi32_mask(i, _mm512_set1_epi32(0x7F800000)); return _mm512_mask_and_epi32(y, tiny, y, _mm512_set1_epi32(0x8000));
}
TILES_AI __m512i to_bf16(__m512 high, __m512 low) {
    const __m512i order = _mm512_set_epi16(62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    return _mm512_permutex2var_epi16(rounded16(low), order, rounded16(high));
}
TILES_AI __m512 sums(__m512 s, __m512i x, __m512i y) {                            // of pairs: the odd products first
    const __m512i high = _mm512_set1_epi32(0xFFFF0000); const auto f = [](__m512i v) { return _mm512_castsi512_ps(v); };
    s = _mm512_fmadd_ps(f(_mm512_and_si512(x, high)), f(_mm512_and_si512(y, high)), s); return _mm512_fmadd_ps(f(_mm512_slli_epi32(x, 16)), f(_mm512_slli_epi32(y, 16)), s);
}
}
#define _mm512_cvtne2ps_pbh(high, low) (__m512bh)soft::to_bf16(high, low)
#define _mm512_dpbf16_ps(s, x, y) soft::sums(s, (__m512i)(x), (__m512i)(y))
#endif

#if defined(__AVX512F__) && !defined(__AVX512VBMI__)
namespace soft {
TILES_AI __m512i choose(__m512i i, __m512i table) {                               // byte i & 63 of the table, for every byte of i
    const __m512i low = _mm512_and_si512(i, _mm512_set1_epi8(15)); const __mmask64 b4 = _mm512_test_epi8_mask(i, _mm512_set1_epi8(16)), b5 = _mm512_test_epi8_mask(i, _mm512_set1_epi8(32));
    __m512i x = _mm512_shuffle_epi8(_mm512_shuffle_i32x4(table, table, 0x00), low);
    x = _mm512_mask_shuffle_epi8(x, b4 & ~b5, _mm512_shuffle_i32x4(table, table, 0x55), low); x = _mm512_mask_shuffle_epi8(x, b5 & ~b4, _mm512_shuffle_i32x4(table, table, 0xAA), low);
    return _mm512_mask_shuffle_epi8(x, b4 & b5, _mm512_shuffle_i32x4(table, table, 0xFF), low);
}
TILES_AI __m512i choose2(__m512i a, __m512i i, __m512i b) { return _mm512_mask_blend_epi8(_mm512_test_epi8_mask(i, _mm512_set1_epi8(64)), choose(i, a), choose(i, b)); }
}
#define _mm512_permutexvar_epi8(i, table) soft::choose(i, table)
#define _mm512_permutex2var_epi8(a, i, b) soft::choose2(a, i, b)
#endif
