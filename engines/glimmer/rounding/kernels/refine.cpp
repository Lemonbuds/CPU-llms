// Coordinate descent after error feedback: every weight is chosen once more, now for the errors of all the others.
//
// The error of an output on its inputs' texts is e H e^T, e = rounded - wanted weights, H the second moment of the inputs. Error feedback goes through the inputs
// once; what it has decided stays, and nothing makes up for the errors of the last inputs. A change d of weight j changes the error by 2 d g_j + d^2 H_jj,
// g = e H. So the best value of this weight alone is (wanted + e_j) - g_j / H_jj, and the nearest value that the format has is taken: the error can only fall.
//
// Both functions work on a group of 256 inputs, 16 outputs (or 16 pairs of outputs) side by side. G[N][256] = E H for the group's inputs is followed within the
// group; `slopes` makes it again for the next group. At the end the scales are fitted again in the same way.
#include <algorithm>
#include <atomic>
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
#define AI static inline __attribute__((always_inline))
template <class F> static void each(long n, int threads, F f) {                    // numbers near zero count as zero: they would only cost time
    std::atomic<long> next{0}; const auto run = [&] { const unsigned was = _mm_getcsr(); _mm_setcsr(was | 0x8040); for (long i; (i = next++) < n;) f(i); _mm_setcsr(was); }; std::vector<std::thread> t; for (int i = 1; i < threads; i++) t.emplace_back(run);
    run(); for (auto &x : t) x.join();
}
AI void transpose(__m512 *r) {                                                    // 16 x 16
    __m512 t[16]; for (int i = 0; i < 8; i++) t[2 * i] = _mm512_unpacklo_ps(r[2 * i], r[2 * i + 1]), t[2 * i + 1] = _mm512_unpackhi_ps(r[2 * i], r[2 * i + 1]);
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) { const __m512d a = _mm512_castps_pd(t[4 * i + j]), b = _mm512_castps_pd(t[4 * i + 2 + j]); r[4 * i + 2 * j] = _mm512_castpd_ps(_mm512_unpacklo_pd(a, b)), r[4 * i + 2 * j + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(a, b)); }
    for (int i = 0; i < 4; i++) t[i] = _mm512_shuffle_f32x4(r[i], r[4 + i], 0x88), t[4 + i] = _mm512_shuffle_f32x4(r[i], r[4 + i], 0xDD), t[8 + i] = _mm512_shuffle_f32x4(r[8 + i], r[12 + i], 0x88), t[12 + i] = _mm512_shuffle_f32x4(r[8 + i], r[12 + i], 0xDD);
    for (int i = 0; i < 4; i++) r[i] = _mm512_shuffle_f32x4(t[i], t[8 + i], 0x88), r[8 + i] = _mm512_shuffle_f32x4(t[i], t[8 + i], 0xDD), r[4 + i] = _mm512_shuffle_f32x4(t[4 + i], t[12 + i], 0x88), r[12 + i] = _mm512_shuffle_f32x4(t[4 + i], t[12 + i], 0xDD);
}
enum { K = 256 };
struct Columns { __m512 v[K]; };                                                  // [input][16 outputs]
AI void gather(const float *x, long ld, const long *row, Columns &c) { for (int j = 0; j < K; j += 16) { for (int i = 0; i < 16; i++) c.v[j + i] = _mm512_loadu_ps(x + row[i] * ld + j); transpose(c.v + j); } }
AI void scatter(Columns &c, float *x, long ld, const long *row) { for (int j = 0; j < K; j += 16) { transpose(c.v + j); for (int i = 0; i < 16; i++) _mm512_storeu_ps(x + row[i] * ld + j, c.v[j + i]); } }
AI void add(Columns &g, __m512 d, const float *h) { for (int i = 0; i < K; i++) g.v[i] = _mm512_fmadd_ps(d, _mm512_set1_ps(h[i]), g.v[i]); }
AI __m512 half(__m512 x) { return _mm512_cvtph_ps(_mm512_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); }      // what FP16 can store of x
// The best scale for the chosen values in units of the scale, b: s, e and g change with it. It changes only if that lowers the error.
AI __m512 scaled(__m512 s, const Columns &b, Columns &e, Columns &g, const float *H) {
    Columns y; __m512 bb = _mm512_setzero_ps(), gb = bb; for (auto &x : y.v) x = bb;
    for (int j = 0; j < K; j++) add(y, b.v[j], H + K * j);
    for (int j = 0; j < K; j++) bb = _mm512_fmadd_ps(b.v[j], y.v[j], bb), gb = _mm512_fmadd_ps(b.v[j], g.v[j], gb);
    const __m512 want = half(_mm512_sub_ps(s, _mm512_div_ps(gb, bb))), change = _mm512_sub_ps(want, s), less = _mm512_mul_ps(change, _mm512_fmadd_ps(change, bb, _mm512_add_ps(gb, gb)));
    const __m512 to = _mm512_mask_mov_ps(s, _mm512_cmp_ps_mask(want, _mm512_setzero_ps(), _CMP_GT_OQ) & _mm512_cmp_ps_mask(less, _mm512_setzero_ps(), _CMP_LT_OQ), want), d = _mm512_sub_ps(to, s); for (int j = 0; j < K; j++) e.v[j] = _mm512_fmadd_ps(d, b.v[j], e.v[j]), g.v[j] = _mm512_fmadd_ps(d, y.v[j], g.v[j]);
    return to;
}
// W[N][ld], E[N][ld]: wanted weights and errors, the group's columns first. H[256][256]. 16 even levels: value = (code + offset) * scale; code[N][256], scale[N], offset[N] as levels.cpp made them
extern "C" void refine_levels(const float *W, float *E, long ld, float *G, const float *H, long N, uint8_t *code, uint16_t *scale, const uint16_t *offset, int rounds, int threads) {
    each(N / 16, threads, [&](long q) {
        long row[16]; for (int i = 0; i < 16; i++) row[i] = 16 * q + i;
        Columns w, e, g, b; gather(W, ld, row, w); gather(E, ld, row, e); gather(G, K, row, g); alignas(64) int32_t c[K][16];
        __m512 s = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i *)(scale + 16 * q))); const __m512 o = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(offset + 16 * q))), top = _mm512_set1_ps(15);
        for (int round = 0; round < rounds; round++) {
            const __m512 r = _mm512_rcp14_ps(s), unit = _mm512_mul_ps(r, _mm512_fnmadd_ps(s, r, _mm512_set1_ps(2)));       // 1 / s
            for (int j = 0; j < K; j++) {
                const __m512 have = _mm512_add_ps(w.v[j], e.v[j]), want = _mm512_fnmadd_ps(g.v[j], _mm512_set1_ps(1 / H[(K + 1) * j]), have);
                const __m512 k = _mm512_min_ps(top, _mm512_max_ps(_mm512_setzero_ps(), _mm512_roundscale_ps(_mm512_fmsub_ps(want, unit, o), 8))); b.v[j] = _mm512_add_ps(k, o); _mm512_store_si512(c[j], _mm512_cvtps_epi32(k));
                const __m512 d = _mm512_sub_ps(_mm512_mul_ps(b.v[j], s), have); e.v[j] = _mm512_add_ps(e.v[j], d); add(g, d, H + K * j);
            }
            s = scaled(s, b, e, g, H);
        }
        for (int i = 0; i < 16; i++) for (int j = 0; j < K; j++) code[row[i] * K + j] = c[j][i];
        _mm256_storeu_si256((__m256i *)(scale + 16 * q), _mm512_cvtps_ph(s, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); scatter(e, E, ld, row);
    });
}
// The same for pairs from a book: the values of the outputs n and n + apart are scale * (table[k] + offset) for one index k; index[N / 2][256], scale[N / 2][2], offset[N / 2][2] as pairs.cpp made them
extern "C" void refine_pairs(const float *W, float *E, long ld, float *G, const float *H, const uint8_t *tables, long N, long apart, uint8_t *index, uint16_t *scale, const uint16_t *offset, int rounds, int threads) {
    enum { BOOK = 64 }; alignas(64) float book[2][BOOK]; for (int i = 0; i < 2 * BOOK; i++) book[i / BOOK][i % BOOK] = tables[i];
    each(N / 32, threads, [&](long q) {
        long row[2][16]; for (int i = 0; i < 16; i++) { const long x = 16 * q + i; row[0][i] = x / apart * 2 * apart + x % apart, row[1][i] = row[0][i] + apart; }
        Columns w[2], e[2], g[2], b[2]; __m512 s[2], o[2], p[2][BOOK]; alignas(64) int32_t c[K][16];
        for (int r = 0; r < 2; r++) {
            gather(W, ld, row[r], w[r]); gather(E, ld, row[r], e[r]); gather(G, K, row[r], g[r]);
            alignas(32) uint16_t a[16], z[16]; for (int i = 0; i < 16; i++) a[i] = scale[2 * (16 * q + i) + r], z[i] = offset[2 * (16 * q + i) + r]; s[r] = _mm512_cvtph_ps(_mm256_load_si256((__m256i *)a)), o[r] = _mm512_cvtph_ps(_mm256_load_si256((__m256i *)z));
        }
        for (int round = 0; round < rounds; round++) {
            for (int r = 0; r < 2; r++) for (int k = 0; k < BOOK; k++) p[r][k] = _mm512_mul_ps(s[r], _mm512_add_ps(_mm512_set1_ps(book[r][k]), o[r]));
            for (int j = 0; j < K; j++) {
                const __m512 inv = _mm512_set1_ps(1 / H[(K + 1) * j]); __m512 have[2], want[2]; for (int r = 0; r < 2; r++) have[r] = _mm512_add_ps(w[r].v[j], e[r].v[j]), want[r] = _mm512_fnmadd_ps(g[r].v[j], inv, have[r]);
                __m512 least = _mm512_set1_ps(1e30f); __m512i k = _mm512_setzero_si512();
                for (int i = 0; i < BOOK; i++) { const __m512 x = _mm512_sub_ps(want[0], p[0][i]), y = _mm512_sub_ps(want[1], p[1][i]), z = _mm512_fmadd_ps(x, x, _mm512_mul_ps(y, y)); const __mmask16 m = _mm512_cmp_ps_mask(z, least, _CMP_LT_OQ); least = _mm512_min_ps(least, z); k = _mm512_mask_mov_epi32(k, m, _mm512_set1_epi32(i)); }
                _mm512_store_si512(c[j], k);
                for (int r = 0; r < 2; r++) {
                    b[r].v[j] = _mm512_add_ps(_mm512_i32gather_ps(k, book[r], 4), o[r]);
                    const __m512 d = _mm512_sub_ps(_mm512_mul_ps(b[r].v[j], s[r]), have[r]); e[r].v[j] = _mm512_add_ps(e[r].v[j], d); add(g[r], d, H + K * j);
                }
            }
            for (int r = 0; r < 2; r++) s[r] = scaled(s[r], b[r], e[r], g[r], H);
        }
        for (int i = 0; i < 16; i++) for (int j = 0; j < K; j++) index[(16 * q + i) * K + j] = c[j][i];
        for (int r = 0; r < 2; r++) {
            alignas(32) uint16_t a[16]; _mm256_store_si256((__m256i *)a, _mm512_cvtps_ph(s[r], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); for (int i = 0; i < 16; i++) scale[2 * (16 * q + i) + r] = a[i];
            scatter(e[r], E, ld, row[r]);
        }
    });
}
// G = E H costs N K^2 products for one round over the matrix, so it runs on AMX in BF16. What error feedback leaves lies where H is small: large terms cancel in
// the sum. One BF16 number for each side is not exact enough for that, but the sum of two is: E = A0 + A1, H = P0 + P1, and A1 P1 is left out.
struct alignas(64) Tiles { uint8_t palette = 1, start = 0, r[14] = {}; uint16_t colsb[16] = {}; uint8_t rows[16] = {}; Tiles() { for (int i = 0; i < 8; i++) colsb[i] = 64, rows[i] = 16; } };
static void tiles() { static thread_local bool on = false; if (on) return; syscall(SYS_arch_prctl, 0x1023, 18); static const Tiles c; _tile_loadconfig(&c); on = true; }
// The columns from a to e of E[N][ld] into A[2][N / 32][ld / 32][32 rows][32 columns]; all numbers multiples of 32
extern "C" void errors_to_tiles(const float *E, long N, long ld, long a, long e, uint16_t *A, int threads) {
    each(N / 32, threads, [&](long q) { for (long b = a / 32; b < e / 32; b++) for (int r = 0; r < 32; r++) {
        const float *x = E + (32 * q + r) * ld + 32 * b; uint16_t *to = A + (q * (ld / 32) + b) * 1024 + 32 * r; const __m512 x0 = _mm512_loadu_ps(x), x1 = _mm512_loadu_ps(x + 16);
        const __m512i high = (__m512i)_mm512_cvtne2ps_pbh(x1, x0); _mm512_storeu_si512(to, high);
        const auto back = [](__m256i v) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16)); };
        _mm512_storeu_si512(to + N * ld, (__m512i)_mm512_cvtne2ps_pbh(_mm512_sub_ps(x1, back(_mm512_extracti64x4_epi64(high, 1))), _mm512_sub_ps(x0, back(_mm512_castsi512_si256(high)))));
    } });
}
// G[N][256] = E H for the columns of H from a on. P[2][K / 32][K / 32][2][16][32]: H in the order of products.cpp's pack
extern "C" void slopes(const uint16_t *A, long N, long K_, const uint16_t *P, long a, float *G, int threads) {
    enum { ROWS = 8, STRIPS = 8, DEEP = 8 };                                       // 256 rows, 256 columns and 256 inputs at a time: both sides stay in the second-level cache
    const long D = K_ / 32;
    each((N / 32 + ROWS - 1) / ROWS, threads, [&](long t) {
        tiles(); alignas(64) static thread_local float C[ROWS][STRIPS][4][256]; memset(C, 0, sizeof C); const long q0 = t * ROWS, many = std::min<long>(ROWS, N / 32 - q0);
        for (long d = 0; d < D; d += DEEP) for (int p = 0; p < STRIPS; p++) for (long q = 0; q < many; q++) {
            const long n = std::min<long>(DEEP, D - d); float *c = C[q][p][0]; _tile_loadd(0, c, 64); _tile_loadd(1, c + 256, 64); _tile_loadd(2, c + 512, 64); _tile_loadd(3, c + 768, 64);
            for (int part = 0; part < 3; part++) {
                const uint16_t *x = A + (part == 2) * N * K_ + ((q0 + q) * D + d) * 1024, *h = P + (part == 1) * K_ * K_ + ((a / 32 + p) * D + d) * 1024;
                const auto fetch = [&](int j) __attribute__((always_inline)) { for (int i = 8 * j; i < 8 * j + 8; i++) _mm_prefetch((const char *)(x + 1024) + 64 * i, _MM_HINT_T0), _mm_prefetch((const char *)(h + 1024) + 64 * i, _MM_HINT_T0); };      // the next tiles
                for (long b = 0; b < n; b++, x += 1024, h += 1024) {
                    _tile_loadd(4, x, 64); _tile_loadd(6, h, 64); fetch(0); _tile_dpbf16ps(0, 4, 6); _tile_loadd(7, h + 512, 64); fetch(1); _tile_dpbf16ps(1, 4, 7);
                    _tile_loadd(5, x + 512, 64); fetch(2); _tile_dpbf16ps(2, 5, 6); fetch(3); _tile_dpbf16ps(3, 5, 7);
                }
            }
            _tile_stored(0, c, 64); _tile_stored(1, c + 256, 64); _tile_stored(2, c + 512, 64); _tile_stored(3, c + 768, 64);
        }
        for (long q = 0; q < many; q++) for (int r = 0; r < 32; r++) for (int p = 0; p < STRIPS; p++) for (int h = 0; h < 2; h++) _mm512_storeu_ps(G + ((q0 + q) * 32 + r) * K + 32 * p + 16 * h, _mm512_load_ps(C[q][p][r / 16 * 2 + h] + 16 * (r % 16)));
    });
}
