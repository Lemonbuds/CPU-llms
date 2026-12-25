// Weights whose values come from tables (BOOK, TRELLIS4, TRELLIS3) times 33 to 96 positions: bit for bit the numbers of sweep_rows, sooner. Included by sweep.h.
//
// A double block is unpacked once, to bytes in the first-level cache, and all pairs of position tiles go over it there with 16 tile products each.
// So only the activations come from the second-level cache, 8 lines a product. TILELOADDT1 reads them without leaving a copy in the first level, where they
// would push out the weights and the sums: with plain loads or prefetches a product takes 58 ticks instead of 34. Beside the products run, in small portions,
//      the conversion of the sums of the pair before, two positions a product, from the tenth product after their stores on: sooner it would wait for them,
//      the unpacking of the next double block, and the prefetches for the one after that.
// A tile product leaves a core 16 cycles, and in those everything else has to fit: one 512-bit store, one table lookup and one conversion or multiplication a cycle. So every
// place is known when this is compiled, and pointers, tables and scales stay in registers.
//
// The activations stay in the second-level cache only if there are few enough. So a wide matrix is done in stretches of about SOME groups of inputs: all strips of the call
// over the first stretch, then over the next one, while their running sums wait. A group's place in the order of the sums stays what it was. The more strips a call has, the
// less often the activations come from the shared cache. The last strips of a stretch ask for those of the next one, if the call has more than one set: two lines a product,
// which would cost a single set more than it gains.
//
// Nanoseconds a double block, TRELLIS3, 96 positions, four threads, weights from memory: 583, of which the tile instructions alone need 403. The version before, with the same steps
// in loops: 713. A matrix of 78 groups: another 8% less by the stretches. With 32 positions sweep_rows is faster, and more than 96 bring nothing.
// 104 strips of a matrix with 78 groups, TRELLIS3 and TRELLIS4 in another hour: 13 calls of 8 strips 907 and 1,080, a call of 56 strips and six of 8 731 and 941, calls of 56
// and 48 707 and 811, with the next stretch asked for another 6 to 14% less. One of 104: 791 and 855, its running sums leave the activations too little room.
#pragma once
#include <utility>

namespace wide {
enum { UNPACKED = 8192, SOME = 26 };                                              // bytes of a double block when unpacked; groups of inputs in a stretch, about
constexpr int lines(int code) { return streams(code) * stream_bytes(code) / 64; } // of a double block in memory
template <int N> using Number = std::integral_constant<int, N>;
template <class F, int... I> AI void each_(F &&f, std::integer_sequence<int, I...>) { (f(Number<I>()), ...); }
template <int N, class F> AI void each(F &&f) { each_(f, std::make_integer_sequence<int, N>()); }                                       // f(0) .. f(N - 1), the numbers known to the compiler

// Part I of 16 of a double block: four rows of a quarter, to [quarter][outputs n + 16, outputs n][row][64]. The parts of a trellis code have to come in their order.
// p: where the part starts in the first of its streams in memory, the others lie `gap` further on each.
template <int CODE, int I> AI void unpack(const uint8_t *p, size_t gap, const __m512i (&t)[4], Before &before, int8_t *to) {
    if (I == 0 && trellis(CODE)) before = {_mm512_setzero_si512(), _mm512_setzero_si512()};
    const auto row = [&](int r, __m512i x) __attribute__((always_inline)) {
        __m512i l, h; if constexpr (trellis(CODE)) next_row<CODE>(x, t, before, l, h); else l = _mm512_permutexvar_epi8(x, t[0]), h = _mm512_permutexvar_epi8(x, t[1]);
        int8_t *const o = to + 2048 * (I / 4) + 256 * (I % 4) + 64 * r; _mm512_store_si512(o, h); _mm512_store_si512(o + 1024, l);
    };
    const __m512i z0 = _mm512_load_si512(p), z1 = _mm512_load_si512(p + gap), z2 = _mm512_load_si512(p + 2 * gap); row(0, z0), row(1, z1), row(2, z2);
    if (CODE == TRELLIS4) { row(3, _mm512_load_si512(p + 3 * gap)); return; }
    row(3, _mm512_ternarylogic_epi64(_mm512_ternarylogic_epi64(_mm512_srli_epi64(z0, 6), _mm512_srli_epi64(z1, 4), _mm512_set1_epi8(12), 0xD8), _mm512_srli_epi64(z2, 2), _mm512_set1_epi8(48), 0xD8));      // the index of row 3 is in the top bits of the others
}
// Position R of a pair of position tiles: its sums s times the scales of outputs and position onto the running sums y[R][32].
template <int CODE, int R> AI void add(const int32_t *s, const float *f, float *y, __m512 d0, __m512 d1) {
    const __m512 a = _mm512_set1_ps(f[R]); s += R / 16 * 512 + R % 16 * 16, y += 32 * R;
    const auto sum = [&](const int32_t *p) __attribute__((always_inline)) { const __m512 v = _mm512_cvtepi32_ps(_mm512_load_si512(p)); return SIGNED ? v : _mm512_fmadd_ps(_mm512_set1_ps(-zero_of(CODE)), _mm512_set1_ps(f[32 + R]), v); };
    _mm512_store_ps(y, _mm512_fmadd_ps(sum(s + 256), _mm512_mul_ps(d0, a), _mm512_load_ps(y))); _mm512_store_ps(y + 16, _mm512_fmadd_ps(sum(s), _mm512_mul_ps(d1, a), _mm512_load_ps(y + 16)));
}

struct Room {                                                                      // of a thread, for the calls with many strips
    std::vector<const uint8_t *> records;
    float *totals = nullptr; size_t held = 0;
    float *of(size_t n) { if (n > held) free(totals), totals = (float *)aligned_alloc(4096, (n * sizeof(float) + 4095) & ~(size_t)4095), held = n; return totals; }
    ~Room() { free(totals); }
};
// The arguments are those of sweep().
template <int CODE, int PAIRS> __attribute__((noinline)) static void rows(const uint8_t *, const Weights &w, long first, long strips, const Acts &A, int M, float *y, long ldy) {
    constexpr int DEEP = SET / 2, LATER = 10, LINES = lines(CODE), STREAMS = streams(CODE), ROWS = CODE == TRELLIS4 ? 4 : 3; const size_t step = block_step(CODE, w), gap = w.gap;      // ROWS: streams of a part
    alignas(4096) int8_t unpacked[2][UNPACKED]; alignas(4096) int32_t sums[2][4][256];
    const int kb = A.groups, pairs = (int)strips / 2, cuts = std::max(1, (kb + SOME / 2) / SOME); if (pairs * kb <= 0) return;
    const bool asks = cuts > 1 && pairs > DEEP; static thread_local Room room; constexpr size_t TOTAL = PAIRS * 1024; float *const totals = room.of(TOTAL * (cuts > 1 ? pairs : (int)DEEP));      // TOTAL: running sums of a pair of strips
    const size_t next_pair = (size_t)(A.pitch ? A.pitch : kb) * 8192, next_scales = next_pair / 128;      // from one pair of position tiles to the next: bytes of activations, floats of their scales
    const uint8_t *const q = w.q + (size_t)first / 2 * kb * step;
    const uint8_t *const values = VALUES<CODE>.of; const __m512i t[4] = {_mm512_load_si512(values), _mm512_load_si512(values + 64), _mm512_load_si512(values + 128), _mm512_load_si512(values + 192)}; Before above;
    // The double blocks in the order of this function: group by group through a stretch, for one pair of strips after the other, then the next stretch.
    struct Spot { int set, cut, d, b; } at = {0, 0, 0, 0};
    const auto start = [&](int cut) { return kb * cut / cuts; };
    const auto deep_of = [&](int set) { return std::min(pairs - set, (int)DEEP); };
    const auto after = [&](Spot x) { if (++x.b < start(x.cut + 1)) return x; if (++x.d == deep_of(x.set)) { x.d = 0; if ((x.set += DEEP) >= pairs) x.set = 0, x.cut++; } x.b = start(x.cut); return x; };
    const auto place = [&](const Spot &x, const uint8_t *otherwise) { return x.cut < cuts ? q + (size_t)(x.set * kb + x.b * deep_of(x.set) + x.d) * step : otherwise; };
    room.records.resize((size_t)pairs * kb); const uint8_t **const records = room.records.data();
    for (int set = 0; set < pairs; set += DEEP) {                                  // they lie in the order of the file: all strips of a group
        const uint8_t *record = w.side + w.at[first / SET + set / DEEP];
        for (int b = 0; b < kb; b++) for (int e = 0; e < deep_of(set); e++) records[(size_t)(set + e) * kb + b] = record, record += side_bytes(CODE, record);
    }

    int8_t *W = unpacked[0], *next = unpacked[1]; int32_t *now = sums[0][0], *other = sums[1][0]; __m512 d0 = _mm512_setzero_ps(), d1 = d0;
    tile_zero<4>(); tile_zero<5>(); tile_zero<6>(); tile_zero<7>();
    each<16>([&](auto i) __attribute__((always_inline)) { constexpr int I = decltype(i)::value; unpack<CODE, I>(q + 64 * (I / 4) + ROWS * (I % 4) * gap, gap, t, above, W); });
    while (at.cut < cuts) {
        const int begin = at.b, end = start(at.cut + 1), strip = at.set + at.d, last = strip - (pairs - DEEP); const Spot begun = at;      // strip: a pair of them; last: its number among the last DEEP pairs, if it is not negative
        float *const total = totals + TOTAL * (cuts > 1 ? strip : at.d); if (at.cut == 0) memset(total, 0, TOTAL * sizeof(float));
        const int8_t *acts = A.q + (size_t)begin * 8192; const float *scales = A.f + (size_t)begin * 64;
        // One double block, unpacked before, with its record. coming: the next one, later: the one after that. FIRST: of a stretch, so there are no sums of another one yet.
        // ASK: for activations of the next stretch, from soon on.
        const auto block = [&](auto first_, auto ask_, const uint8_t *coming, const uint8_t *later, const uint8_t *own, const int8_t *soon) __attribute__((always_inline)) {
            constexpr bool FIRST = decltype(first_)::value, ASK = decltype(ask_)::value; const uint8_t *from = coming, *line = later;
            each<PAIRS>([&](auto pair) __attribute__((always_inline)) {
                constexpr int U = decltype(pair)::value, V = (U + PAIRS - 1) % PAIRS, X = (U + 2 * PAIRS - 2) % PAIRS;      // V: the pair before, X: the one before that
                const int8_t *const a = acts + U * next_pair; int32_t *const s = U % 2 ? other : now, *const z = U % 2 ? now : other;      // the sums of V and of X
                const float *f = scales + X * next_scales - (U < 2 ? 64 : 0);
                each<16>([&](auto product) __attribute__((always_inline)) {
                    constexpr int J = decltype(product)::value, Q = J / 4, K = J % 4, STEP = 16 * U + J;
                    // Tiles: 0, 1 the weights of outputs n + 16 and n; 2, 3 the activations of the pair; 4 .. 7 the sums. Why they are loaded late and freed early: tiles.h.
                    if (K == 0) tile_stream<2>(a + 1024 * Q), tile_load<0>(W + 2048 * Q, 64);
                    if (K == 1) tile_load<1>(W + 2048 * Q + 1024, 64);
                    if (K == 2) tile_stream<3>(a + 4096 + 1024 * Q);
                    if (Q == 0) { if (FIRST && U == 0) tile_zero<4 + K>(); else tile_out<4 + K>(s + 256 * K); }
                    tile_times<CODE, 4 + K, 2 + K / 2, K % 2>();
                    if (K == 1) tile_free<2>();
                    if (K == 2) tile_free<0>();
                    if (K == 3) tile_free<1>(), tile_free<3>();

                    if (STEP == 16 + LATER) { const Side m = side_record<CODE>(own); d0 = m.d0, d1 = m.d1; }                 // from here on the sums of this block, up to then those of the one before
                    if (J == LATER) f = scales + V * next_scales - (U < 1 ? 64 : 0);
                    if constexpr (J < LATER) { if (!FIRST || U > 1) add<CODE, 32 - 2 * LATER + 2 * J>(z, f, total + 1024 * X, d0, d1), add<CODE, 33 - 2 * LATER + 2 * J>(z, f, total + 1024 * X, d0, d1); }
                    else if (!FIRST || U > 0) add<CODE, 2 * (J - LATER)>(s, f, total + 1024 * V, d0, d1), add<CODE, 2 * (J - LATER) + 1>(s, f, total + 1024 * V, d0, d1);
                    if constexpr (STEP % PAIRS == 0) { constexpr int I = STEP / PAIRS; unpack<CODE, I>(from, gap, t, above, next); if (I % 4 < 3) from += ROWS * gap; else from = coming + 64 * (I / 4 + 1); }
                    if (ASK) _mm_prefetch((const char *)soon + U * next_pair + 128 * J, _MM_HINT_T1), _mm_prefetch((const char *)soon + U * next_pair + 128 * J + 64, _MM_HINT_T1);
                    constexpr int DONE = STEP * LINES / (16 * PAIRS);
                    each<(STEP + 1) * LINES / (16 * PAIRS) - DONE>([&](auto i) __attribute__((always_inline)) {
                        constexpr int L = DONE + decltype(i)::value; _mm_prefetch((const char *)line, _MM_HINT_T0); if (L % STREAMS < STREAMS - 1) line += gap; else line = later + 64 * (L / STREAMS + 1); });
                });
            });
            if (PAIRS % 2) std::swap(now, other);
            std::swap(W, next); acts += 8192, scales += 64;
        };
        for (int b = begin; b < end; b++) {                                       // after the last block there is none to unpack, so that one stands in for it
            const uint8_t *const self = place(at, q), *const *const r = &records[(size_t)strip * kb + b]; if (b + 4 < end) _mm_prefetch((const char *)r[4], _MM_HINT_T0), _mm_prefetch((const char *)r[4] + 64, _MM_HINT_T0);
            at = after(at); const uint8_t *const coming = place(at, self), *const later = place(after(at), self);
            if (b == begin) block(std::true_type(), std::false_type(), coming, later, *r, nullptr);
            else if (asks && last >= 0) block(std::false_type(), std::true_type(), coming, later, *r, A.q + (size_t)start((begun.cut + 1) % cuts) * 8192 + (size_t)(last * (end - begin) + b - begin) * 2048);
            else block(std::false_type(), std::false_type(), coming, later, *r, nullptr);
        }
        // The pipeline ends with every stretch: what is left of the last two pairs of position tiles, and after the last stretch the outputs.
        const float *const f = scales - 64 + (PAIRS - 2) * next_scales; float *const o = total + 1024 * (PAIRS - 2);
        each<2 * LATER>([&](auto r) __attribute__((always_inline)) { add<CODE, 32 - 2 * LATER + decltype(r)::value>(other, f, o, d0, d1); });
        each<4>([&](auto i) __attribute__((always_inline)) { constexpr int I = decltype(i)::value; tile_out<4 + I>(now + 256 * I); });
        each<32>([&](auto r) __attribute__((always_inline)) { add<CODE, decltype(r)::value>(now, f + next_scales, o + 1024, d0, d1); });
        if (begun.cut == cuts - 1) for (int m = 0; m < M; m++) { float *const to = y + m * ldy + 32 * strip; const float *const v = total + 32 * m; _mm512_storeu_ps(to, _mm512_load_ps(v)); _mm512_storeu_ps(to + 16, _mm512_load_ps(v + 16)); }
    }
}
}
