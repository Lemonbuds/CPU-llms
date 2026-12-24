// BOOK times 33 to 96 positions: bit for bit the numbers of sweep_rows, sooner. Included by sweep.h.
//
// A double block is unpacked once, to bytes in the first-level cache, and all pairs of position tiles go over it there with 16 tile products each.
// So only the activations come from the second-level cache, 8 lines a product. TILELOADDT1 reads them without leaving a copy in the first level, where they
// would push out the weights and the sums: with plain loads or prefetches a product takes 58 ticks instead of 34. Beside the products run, in small portions,
//      the conversion of the sums of the pair before, two positions a product, from the eighth product after their stores on: sooner it would wait for them,
//      the unpacking of the next double block, and the prefetches for the one after that.
// The scales stay in registers. The tile loads and the conversion need nearly all 512-bit loads that a core can do, and this saves four of them a product.
//
// Ticks of 2.1 GHz a tile product with 96 positions, median, core quiet / shared with somebody: 34 / 75, sweep_rows 58 / 99. 64 positions: 37 / 80.
// With 32 positions sweep_rows is faster, and more than 96 bring nothing.
#pragma once

namespace wide {
enum { UNPACKED = 8192, LINES = streams(BOOK) * stream_bytes(BOOK) / 64 };        // of a double block: bytes when unpacked, lines in memory

// Part i of 16 of the double block at q: four rows of a quarter, to [quarter][outputs n + 16, outputs n][row][64].
AI void unpack(const uint8_t *q, size_t gap, int i, __m512i values0, __m512i values1, int8_t *to) {
    const int j = i % 4; q += 64 * (i / 4); to += 2048 * (i / 4) + 256 * j;
    const __m512i z0 = _mm512_load_si512(q + 3 * j * gap), z1 = _mm512_load_si512(q + (3 * j + 1) * gap), z2 = _mm512_load_si512(q + (3 * j + 2) * gap);
    const __m512i z3 = _mm512_ternarylogic_epi64(_mm512_ternarylogic_epi64(_mm512_srli_epi64(z0, 6), _mm512_srli_epi64(z1, 4), _mm512_set1_epi8(12), 0xD8), _mm512_srli_epi64(z2, 2), _mm512_set1_epi8(48), 0xD8), z[4] = {z0, z1, z2, z3};      // the index of row 3 is in the top bits of the others
    for (int r = 0; r < 4; r++) _mm512_store_si512(to + 64 * r, _mm512_permutexvar_epi8(z[r], values1)), _mm512_store_si512(to + 1024 + 64 * r, _mm512_permutexvar_epi8(z[r], values0));
}

// What one pair of position tiles has got from one double block, and where it goes.
struct Sums { const uint8_t *record = 0; const int32_t *s = 0; const float *f = 0; float *y = 0; };
// Position r of the pair: s times the scales of outputs and position onto the running sums y[r][32].
AI void add(const Sums &x, __m512 d0, __m512 d1, int r) {
    const int32_t *const s = x.s + r / 16 * 512 + r % 16 * 16; float *const y = x.y + 32 * r; const __m512 a = _mm512_set1_ps(x.f[r]);
    const auto sum = [&](const int32_t *p) __attribute__((always_inline)) { const __m512 v = _mm512_cvtepi32_ps(_mm512_load_si512(p)); return SIGNED ? v : _mm512_fmadd_ps(_mm512_set1_ps(-ZERO), _mm512_set1_ps(x.f[32 + r]), v); };
    _mm512_store_ps(y, _mm512_fmadd_ps(sum(s + 256), _mm512_mul_ps(d0, a), _mm512_load_ps(y))); _mm512_store_ps(y + 16, _mm512_fmadd_ps(sum(s), _mm512_mul_ps(d1, a), _mm512_load_ps(y + 16)));
}

// The arguments are those of sweep(). Strips two by two, each pair through all groups; the running sums of a pair of strips stay in the first-level cache.
template <int PAIRS> __attribute__((noinline)) static void rows(const uint8_t *, const Weights &w, long first, long strips, const Acts &A, int M, float *y, long ldy) {
    constexpr int DEEP = SET / 2, LATER = 8; const size_t step_ = block_step(BOOK, w);
    alignas(4096) int8_t unpacked[2][UNPACKED]; alignas(4096) int32_t sums[2][4][256]; alignas(4096) float total[PAIRS][32][32];
    const int kb = A.groups, pitch = A.pitch ? A.pitch : kb, pairs = (int)strips / 2, blocks = pairs * kb; const size_t gap = w.gap; const uint8_t *const q = w.q + (size_t)first / 2 * kb * step_, *record = w.side + w.at[first / SET];
    const __m512i values0 = _mm512_load_si512(BOOK_VALUES.of), values1 = _mm512_load_si512(BOOK_VALUES.of + 64);
    std::vector<const uint8_t *> records(DEEP * kb); int turn = 0, half = 0;
    const auto place = [&](int i) { const int d = i / kb, set = d / DEEP * DEEP, deep = std::min(pairs - set, (int)DEEP); return q + (size_t)(set * kb + i % kb * deep + d - set) * step_; };        // of double block i in the order of this function

    tile_zero<4>(); tile_zero<5>(); tile_zero<6>(); tile_zero<7>();
    for (int k = 0; k < 16 && blocks; k++) unpack(q, gap, k, values0, values1, unpacked[0]);
    for (int i = 0; i < blocks; ) {
        const int d = i / kb % DEEP, deep = std::min(pairs - (i / kb - d), (int)DEEP);
        if (d == 0) for (int b = 0; b < kb; b++) for (int e = 0; e < deep; e++) records[e * kb + b] = record, record += side_bytes(BOOK, record);      // they lie in the order of the file: group by group
        memset(total, 0, sizeof total); Sums before, last; __m512 d0 = _mm512_setzero_ps(), d1 = d0;
        const auto scales = [&](const Sums &x) __attribute__((always_inline)) { if (x.record) { const Side m = side_record<BOOK>(x.record); d0 = m.d0; d1 = m.d1; } };
        for (int b = 0; b < kb; b++, i++, turn ^= 1) {
            const int8_t *const W = unpacked[turn]; int8_t *const next = unpacked[turn ^ 1]; const uint8_t *const coming = i + 1 < blocks ? place(i + 1) : 0, *const later = i + 2 < blocks ? place(i + 2) : 0; int line = 0;
            const uint8_t *const *const r = &records[d * kb + b]; if (b + 4 < kb) _mm_prefetch((const char *)r[4], _MM_HINT_T0), _mm_prefetch((const char *)r[4] + 64, _MM_HINT_T0);
            for (int u = 0; u < PAIRS; u++) {
                const size_t tile = ((size_t)u * pitch + b) * 2; const int8_t *const a = A.q + 4096 * tile; int32_t *const s = sums[half][0];
                four([&](auto quarter) __attribute__((always_inline)) { four([&](auto product) __attribute__((always_inline)) {
                    constexpr int Q = decltype(quarter)::value, K = decltype(product)::value, J = 4 * Q + K;
                    // Tiles: 0, 1 the weights of outputs n + 16 and n; 2, 3 the activations of the pair, loaded two products ahead; 4 .. 7 the sums.
                    if (K == 0) { if (Q == 0) tile_stream<2>(a), tile_load<0>(W, 64); tile_load<1>(W + 2048 * Q + 1024, 64); tile_stream<3>(a + 4096 + 1024 * Q); }
                    if (K == 2 && Q < 3) tile_stream<2>(a + 1024 * (Q + 1));
                    if (Q == 0) { if (last.record) tile_out<4 + K>(s + 256 * K); else tile_zero<4 + K>(); }                                 // the sums of the pair before
                    tile_times<BOOK, 4 + K, 2 + K / 2, K % 2>();
                    if (K == 2 && Q < 3) tile_load<0>(W + 2048 * (Q + 1), 64);

                    const Sums &x = J < LATER ? before : last; if (J % LATER == 0) scales(x);
                    if (x.record) { constexpr int ROW = 2 * ((J + LATER) % 16); add(x, d0, d1, ROW); add(x, d0, d1, ROW + 1); }
                    const int step = 16 * u + J; if (coming && step % PAIRS == 0) unpack(coming, gap, step / PAIRS, values0, values1, next);
                    if (later) for (; line < (step + 1) * LINES / (16 * PAIRS); line++) _mm_prefetch((const char *)later + line % streams(BOOK) * gap + line / streams(BOOK) * 64, _MM_HINT_T0);
                }); });
                half ^= 1; before = last; last = {*r, sums[half][0], A.f + 32 * tile, total[u][0]};
            }
        }
        // The pipeline ends with every pair of strips: what is left of the last two pairs of position tiles, then the outputs.
        int32_t *const s = sums[half][0]; if (before.record) { scales(before); for (int r = 2 * LATER; r < 32; r++) add(before, d0, d1, r); }
        four([&](auto t) __attribute__((always_inline)) { constexpr int T = decltype(t)::value; tile_out<4 + T>(s + 256 * T); });
        scales(last); for (int r = 0; r < 32; r++) add(last, d0, d1, r);
        for (int m = 0; m < M; m++) { float *const to = y + m * ldy + 32 * (i / kb - 1); const float *const v = total[m / 32][m % 32]; _mm512_storeu_ps(to, _mm512_load_ps(v)); _mm512_storeu_ps(to + 16, _mm512_load_ps(v + 16)); }
    }
}
}
