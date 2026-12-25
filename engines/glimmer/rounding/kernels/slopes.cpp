// G = E H, what the rounding errors E of all other groups of inputs do to the choice for one group: the slope of the error e H e^T (feedback.py, `refined`).
#include <algorithm>
#include <atomic>
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
template <class F> static void each(long n, int threads, F f) {
    std::atomic<long> next{0}; const auto run = [&] { for (long i; (i = next++) < n;) f(i); }; std::vector<std::thread> t; for (int i = 1; i < threads; i++) t.emplace_back(run);
    run(); for (auto &x : t) x.join();
}
enum { K = 256 };                                                                 // inputs of a group
// It costs N K^2 products for one round over the matrix, so it runs on AMX in BF16. What error feedback leaves lies where H is small: large terms cancel in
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
