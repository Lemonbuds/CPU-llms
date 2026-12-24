// lean.h: the step for 17 to 96 positions of the engine's kernel (sweep.h, Kernel<PACKED, 2, SHARES> and sweep_rows<PACKED, 2, PAIRS>
// of engine/), rewritten to ask less of the core. The arithmetic and its order are theirs, so every
// result has the same bits. What is different:
//   - the tile instructions tell the compiler which memory they read and write, instead of "any memory";
//   - a step copies the four blocks it works on, so that their pointers stay in registers: before, every store made the compiler read them again;
//   - the 16 streams of weights are addressed from four bases with gap, 2 gap and 3 gap, so that no offset is read from the stack;
//   - the scale and the sum of the eight positions that a quarter of a step converts come from two loads and are spread by permutations
//     whose index vectors stay in registers, instead of sixteen loads;
//   - with one pair of position tiles, the weights are not asked for a whole piece ahead, line by line (64 hints a block). The processor's
//     own prefetcher follows the 16 streams inside a 4 KB page, so a block only asks for the four lines with which one stream enters a new
//     page in the block after it.
// Together: 532 instead of 750 lines loaded per block of weights, 915 to 990 instead of 1,053 instructions. Measured on this project's
// 4 vCPU host with busy neighbours: a sweep of 32 positions from memory takes 12% less time, a sweep of
// 64 positions the same time as before or more, so sweep() below uses this step for 17 to 32 positions only.
// Weights that are not PACKED, 16 positions or fewer, and 15-bit activations go to the engine's own sweep.
#pragma once
#include "sweep.h"

namespace lean {
template <int T> AI void load(const void *p, size_t stride) { __asm__ volatile("tileloadd (%0,%1,1), %%tmm%c2" : : "r"(p), "r"(stride), "i"(T), "m"(*(const char (*)[1024])p)); }
template <int T> AI void out(void *p) { __asm__ volatile("tilestored %%tmm%c3, (%1,%2,1)" : "=m"(*(char (*)[1024])p) : "r"(p), "r"((size_t)64), "i"(T)); tile_zero<T>(); }
// add_row of sweep.h with the two numbers of the position already spread over a register each
AI void add_row(const Side &m, const int32_t *p, __m512 a, __m512 s, float *y) {
    const __m512i P = _mm512_load_si512(p), L = _mm512_load_si512(p + 256);
    const __m512 l = _mm512_fmadd_ps(m.o0, s, _mm512_cvtepi32_ps(L)), h = _mm512_fmadd_ps(m.o1, s, _mm512_cvtepi32_ps(_mm512_sub_epi32(P, L)));
    _mm512_store_ps(y, _mm512_fmadd_ps(l, _mm512_mul_ps(m.d0, a), _mm512_load_ps(y))); _mm512_store_ps(y + 256, _mm512_fmadd_ps(h, _mm512_mul_ps(m.d1, a), _mm512_load_ps(y + 256)));
}

// Two tiles of positions, PACKED weights. Tiles: 0, 1 weights and their low halves, 2, 3 activations, 4 .. 7 the sums P and L of the first and of the second tile.
template <int SHARES> struct Kernel {
    enum { NT = 2, QUARTER = 64, STEPS = 3 };
    struct alignas(4096) Local { uint8_t low[4][1024]; int32_t products[2][NT][2][256]; };
    __attribute__((noinline)) static void finish(const Block &b, long ldy) {      // the strips are complete: out with them, and zeros for the next ones
        float *const sums = b.sum - (size_t)(b.deep - 1) * NT * 512;
        for (int m = 0; m < b.rows; m++) for (int d = 0; d < b.deep; d++) for (int h = 0; h < 2; h++) _mm512_storeu_ps(b.out + m * ldy + 32 * d + 16 * h, _mm512_load_ps(sums + (NT * d + (m >> 4)) * 512 + 256 * h + 16 * (m & 15)));
        memset(sums, 0, sizeof(float) * b.deep * NT * 512);
    }
    // Step n unpacks block n and multiplies its quarters 0 and 1 two quarters behind, step n + 1 multiplies quarters 2 and 3 and stores P and L,
    // steps n + 2 and n + 3 turn them to floats, eight positions a quarter: the same schedule as sweep.h.
    template <bool ALL, int SHARE> AI void step(Local &W, size_t gap, const Block *ring, long n, long count, Side &m, long ldy) {
        const Block N0 = ring[n & 3], N1 = ring[(n - 1) & 3], N2 = ring[(n - 2) & 3], N3 = ring[(n - 3) & 3];
        const __m512i mask = _mm512_set1_epi8(15); Side side = m;
        const auto has = [&](long b) __attribute__((always_inline)) { return ALL || (b >= 0 && b < count); };
        const uint8_t *const q0 = N0.q, *const q1 = q0 + 4 * gap, *const q2 = q0 + 8 * gap, *const q3 = q2 + 4 * gap; const size_t gap3 = 3 * gap;
        __m512i i0 = _mm512_setzero_si512(), i1 = _mm512_set1_epi32(1), i2 = _mm512_set1_epi32(2), i3 = _mm512_set1_epi32(3), i4 = _mm512_set1_epi32(4), i5 = _mm512_set1_epi32(5), i6 = _mm512_set1_epi32(6), i7 = _mm512_set1_epi32(7);
        __asm__("" : "+v"(i0), "+v"(i1), "+v"(i2), "+v"(i3), "+v"(i4), "+v"(i5), "+v"(i6), "+v"(i7));      // kept in registers: the compiler would build each of them again at every use
        four([&](auto kk) __attribute__((always_inline)) {
            enum { K = decltype(kk)::value, Q = (K + 2) & 3 }; const long x = n - (K < 2);
            const Block &b = K < 2 ? N1 : N0, &c = K < 2 ? N3 : N2; const bool multiply = has(x), convert = has(x - 2), store = Q == 0 && has(x - 1);
            int32_t *const S = (K < 2 ? N2 : N1).products;
            if (Q == 0 && convert) m = side = side_record<PACKED>(c.record);
            __m512 fa = _mm512_setzero_ps(), fs = fa;
            if (convert) fa = _mm512_castps256_ps512(_mm256_loadu_ps(c.f + 8 * Q)), fs = _mm512_castps256_ps512(_mm256_loadu_ps(c.f + 32 + 8 * Q));      // positions 8 Q .. 8 Q + 7 of the 32
            four([&](auto jj) __attribute__((always_inline)) {
                enum { J = decltype(jj)::value };
                if (has(n)) {
                    const uint8_t *const qj = (J == 0 ? q0 : J == 1 ? q1 : J == 2 ? q2 : q3) + QUARTER * K;       // streams 4 J .. 4 J + 3, line K of this block
                    const __m512i v0 = _mm512_and_si512(_mm512_load_si512(qj), mask), v1 = _mm512_and_si512(_mm512_load_si512(qj + gap), mask);
                    const __m512i v2 = _mm512_and_si512(_mm512_load_si512(qj + 2 * gap), mask), v3 = _mm512_and_si512(_mm512_load_si512(qj + gap3), mask);
                    uint8_t *const low = W.low[K] + 256 * J;
                    _mm512_store_si512(low, v0); _mm512_store_si512(low + 64, v1); _mm512_store_si512(low + 128, v2); _mm512_store_si512(low + 192, v3);
                    if (SHARES == 1) {
                        if (K == 0 && J == 0) {                                   // one of the 16 streams starts a 4 KB page in the next block: its four lines
                            const int star = (int)((4096 - ((uintptr_t)N0.soon & 4095)) >> 8) & 15;
                            for (int i = 0; i < 4; i++) _mm_prefetch((const char *)N0.soon + star * gap + 64 * i, _MM_HINT_T1);
                        }
                    } else if ((4 * K + J) % SHARES == SHARE) for (int i = 0; i < 4; i++) _mm_prefetch((const char *)N0.later + (4 * J + i) * gap + QUARTER * K, _MM_HINT_T1);      // more pairs: the next piece, as sweep.h does
                }
                if (J == 0) { if (multiply) { load<0>(b.q + QUARTER * Q, gap); load<2>(b.a + 1024 * Q, 64); } if (store) out<4>(S); if (multiply) tile_product<4, 2, 0>(); }
                if (J == 1) { if (multiply) load<1>(W.low[Q], 64); if (store) out<5>(S + 256); if (multiply) tile_product<5, 2, 1>(); }
                if (J == 2) { if (multiply) load<3>(b.a + 4096 + 1024 * Q, 64); if (store) out<6>(S + 512); if (multiply) tile_product<6, 3, 0>(); }
                if (J == 3) { if (store) out<7>(S + 768); if (multiply) tile_product<7, 3, 1>(); }
                if (convert) for (int i = 0; i < NT; i++) {
                    enum { FIRST = NT * (4 * Q + J), JI = 2 * J }; const int r = FIRST + i, z = (r >> 4) * 512 + (r & 15) * 16, j = JI + i;
                    const __m512i at = j == 0 ? i0 : j == 1 ? i1 : j == 2 ? i2 : j == 3 ? i3 : j == 4 ? i4 : j == 5 ? i5 : j == 6 ? i6 : i7;
                    add_row(side, c.products + z, _mm512_permutexvar_ps(at, fa), _mm512_permutexvar_ps(at, fs), c.sum + z);
                }
            });
            if (Q == 3 && convert && __builtin_expect(c.out != 0, 0)) finish(c, ldy);
        });
    }
    __attribute__((noinline)) static void edge(Local &W, size_t gap, const Block *ring, long n, long count, Side &m, long ldy) { step<false, 0>(W, gap, ring, n, count, m, ldy); }
    template <class F> AI void run(size_t gap, long count, long ldy, F &&next) {                                                          // next(b) sets up the blocks in their order
        Local W; Block ring[4] = {}; Side m = {};
        tile_zero<4>(); tile_zero<5>(); tile_zero<6>(); tile_zero<7>();
        for (long n = 0; n < count + STEPS; n++) {
            Block &b = ring[n & 3]; if (n < count) next(b), b.products = W.products[n & 1][0][0];
            if (__builtin_expect(n < STEPS || n >= count, 0)) edge(W, gap, ring, n, count, m, ldy);
            else if (SHARES > 1 && b.share == 1) step<true, 1 % SHARES>(W, gap, ring, n, count, m, ldy);
            else if (SHARES > 2 && b.share == 2) step<true, 2 % SHARES>(W, gap, ring, n, count, m, ldy);
            else step<true, 0>(W, gap, ring, n, count, m, ldy);
        }
    }
};

// sweep_rows<PACKED, 2, PAIRS> of sweep.h: a set of strips is cut into pieces of at most 13 groups, which stay in the second-level cache while one
// pair of position tiles after the other goes over them.
template <int PAIRS> __attribute__((noinline)) static void sweep_rows(const uint8_t *, const Weights &w, long first, long strips, const Acts &A, int M, float *y, long ldy) {
    enum { NT = 2, DEEP = SET / 2, PIECE = 13 }; const int kb = A.groups, pitch = A.pitch ? A.pitch : kb, cuts = (kb + PIECE - 1) / PIECE, size = (kb + cuts - 1) / cuts;
    alignas(4096) float sums[PAIRS][DEEP][NT][2][256]; memset(sums, 0, sizeof sums); const uint8_t *records[DEEP * PIECE];
    const uint8_t *side = w.side + w.at[first / SET], *q = w.q + first / SET * DEEP * kb * stream_bytes(PACKED);
    long strip = 0; int deep = (int)std::min(strips / 2, (long)DEEP), from = 0, to = size, u = 0, b = 0, d = 0;
    Kernel<PAIRS>::run(w.gap, strips / 2 * kb * PAIRS, ldy, [&](Block &x) __attribute__((always_inline)) {
        const int k = (b - from) * deep + d;                                      // number of the double block in the piece
        x.q = q + 256 * k; x.soon = x.q + 256; x.later = x.q + 256 * size * deep;
        if (u) x.record = records[k];
        else { x.record = side; records[k] = side; side += side_bytes(PACKED, side); _mm_prefetch((const char *)side + 1024, _MM_HINT_T0); _mm_prefetch((const char *)side + 1088, _MM_HINT_T0); }
        x.a = A.q + ((size_t)u * pitch + b) * 8192; x.f = A.f + ((size_t)u * pitch + b) * 64; x.sum = sums[u][d][0][0]; x.fresh = d == 0; x.share = u;
        x.out = b == kb - 1 && d == deep - 1 ? y + 32 * u * ldy + 16 * strip : 0; x.deep = deep; x.rows = std::min(M - 32 * u, 32);
        if (++d < deep) return;
        d = 0; if (++b < to) return;
        b = from; if (++u < PAIRS) return;
        u = 0; q += 256 * (to - from) * deep; from = to; if (from == kb) from = 0, strip += 2 * deep, deep = (int)std::min((strips - strip) / 2, (long)DEEP);
        b = from; to = std::min(kb, from + size);
    });
}
// The engine's sweep(), with this step where it applies: for 17 to `most` positions. With more than one pair of position tiles it was not faster
// than the engine's, so `most` is 32 unless the caller sets it.
static int most = 32;
static void sweep(const uint8_t *table, const Weights &w, long first, long strips, const Acts &A, int M, float *y, long ldy) {
    if (w.code != PACKED || M <= 16 || M > most || M > 96 || (A.fine && *A.fine && M <= FINE)) { ::sweep(table, w, first, strips, A, M, y, ldy); return; }
    static Sweep *const f[3] = {sweep_rows<1>, sweep_rows<2>, sweep_rows<3>};
    f[(M + 31) / 32 - 1](table, w, first, strips, A, M, y, ldy);
}
}
