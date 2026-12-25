// Y = X W^T for the calibration runs in 8 bits: activations int8 with a scale per row and group of 256 inputs, as in the engine, and weights int8 with a
// scale per output and group. Three times as fast as the products in BF16. K a multiple of 256, N of 32. At the end second moments in 8 bits.
//
// The inputs of a matrix in a trellis code are mixed before they are rounded to 8 bits: in every group of 256 a Hadamard transform of the inputs that lie 16
// apart, times 1/4. It is its own inverse and symmetric, so the weights are mixed in the same way.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
#define AI static inline __attribute__((always_inline))
struct alignas(64) Tiles { uint8_t palette = 1, start = 0, r[14] = {}; uint16_t colsb[16] = {}; uint8_t rows[16] = {}; Tiles() { for (int i = 0; i < 8; i++) colsb[i] = 64, rows[i] = 16; } };
static void tiles() { static thread_local bool on = false; if (on) return; syscall(SYS_arch_prctl, 0x1023, 18); static const Tiles c; _tile_loadconfig(&c); on = true; }
template <class F> static void each(long n, int threads, F f) { std::atomic<long> next{0}; const auto run = [&] { for (long i; (i = next++) < n;) f(i); }; std::vector<std::thread> t; for (int i = 1; i < threads; i++) t.emplace_back(run); run(); for (auto &x : t) x.join(); }
template <class V> struct Room { V *p = 0; size_t n = 0; ~Room() { free(p); } V *get(size_t want) { if (want > n) { free(p); const size_t big = 2 << 20, bytes = (want * sizeof(V) + big - 1) & ~(big - 1); p = (V *)aligned_alloc(big, bytes); madvise(p, bytes, MADV_HUGEPAGE); n = want; } return p; } };
AI __m512 up(const uint16_t *p) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p)), 16)); }
AI void mix(__m512 *v) {
    for (int step = 8; step; step /= 2) for (int i = 0; i < 16; i++) if (!(i & step)) { const __m512 a = v[i], b = v[i + step]; v[i] = _mm512_add_ps(a, b), v[i + step] = _mm512_sub_ps(a, b); }
    for (int i = 0; i < 16; i++) v[i] = _mm512_mul_ps(v[i], _mm512_set1_ps(.25f));
}
AI void group(const uint16_t *x, bool mixed, __m512 *v) { for (int i = 0; i < 16; i++) v[i] = up(x + 16 * i); if (mixed) mix(v); }
AI float largest(const __m512 *v) { __m512 m = _mm512_setzero_ps(); for (int i = 0; i < 16; i++) m = _mm512_max_ps(m, _mm512_abs_ps(v[i])); return _mm512_reduce_max_ps(m); }
AI __m128i eight(__m512 x, __m512 k) { return _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(x, k))); }
// P[N / 32][K / 256][4][2][16][64], S[N / 32][K / 256][32]
extern "C" void pack8(const uint16_t *W, long N, long K, int8_t *P, float *S, int threads) {
    each(N / 32, threads, [&](long p) { for (long g = 0; g < K / 256; g++) for (int n = 0; n < 32; n++) {
        __m512 w[16]; group(W + (32 * p + n) * K + 256 * g, false, w); const float top = largest(w); int8_t *q = P + (p * (K / 256) + g) * 8192 + n / 16 * 1024 + n % 16 * 4; S[(p * (K / 256) + g) * 32 + n] = top / 127; const __m512 k = _mm512_set1_ps(top > 0 ? 127 / top : 0); alignas(16) int32_t v[4];
        for (int i = 0; i < 256; i += 16) { _mm_store_si128((__m128i *)v, eight(w[i / 16], k)); for (int j = 0; j < 4; j++) memcpy(q + i / 64 * 2048 + (i % 64 / 4 + j) * 64, v + j, 4); }
    } });
}
// What a block of 16 tile products leaves: the sums of 32 rows with 32 outputs over a group of 256 inputs, as four tiles, and the scales they still need.
struct Block { const float *rows, *outputs; float *to; const int32_t *sums; };
// Vectors from..to-1 of the 64 of a block. They are added from the middle of the next block to the middle of the one after it: right after the stores of the tiles
// they would wait for them.
AI void add(const Block &b, int from, int to) {
    for (int i = from; i < to; i++) {
        const int half = i / 16 % 2, row = i / 32 * 16 + i % 16;
        float *const o = b.to + 512 * half + 16 * row;
        const __m512 scale = _mm512_mul_ps(_mm512_set1_ps(b.rows[row]), _mm512_loadu_ps(b.outputs + 16 * half));
        _mm512_store_ps(o, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(b.sums + 16 * i)), scale, _mm512_load_ps(o)));
    }
}
AI void fetch8(const int8_t *p, int j) { for (int i = 0; i < 8; i++) _mm_prefetch((const char *)p + 512 * j + 64 * i, _MM_HINT_T0); }      // part j of 16 of a block

enum { ROWS = 96, GROUPS = 26 };       // rows at a time, and groups of inputs: so many that the codes of X stay in the L2 cache
// The codes A[group][32 rows][4][2][16][64] and scales s[group][row] of rows of X, from its group g0 on; the rows after the last one are zero.
static void codes(const uint16_t *X, long K, long rows, long g0, long groups, bool mixed, int8_t *A, float *s) {
    const long blocks = (rows + 31) / 32;
    for (long r = 0; r < blocks * 32; r++) for (long g = 0; g < groups; g++) {
        int8_t *const a = A + (g * blocks + r / 32) * 8192 + r % 32 / 16 * 1024 + r % 16 * 64;
        if (r >= rows) { for (int i = 0; i < 4; i++) memset(a + 2048 * i, 0, 64); s[g * ROWS + r] = 0; continue; }
        __m512 x[16];
        group(X + r * K + 256 * (g0 + g), mixed, x);
        const float top = largest(x);
        const __m512 k = _mm512_set1_ps(top > 0 ? 127 / top : 0);
        s[g * ROWS + r] = top / 127;
        for (int i = 0; i < 256; i += 16) _mm_store_si128((__m128i *)(a + i / 64 * 2048 + i % 64), eight(x[i / 16], k));
    }
}

// mixed: P is for mixed inputs, and X has them as they are
extern "C" void mm8(const uint16_t *X, long n, long K, int mixed, const int8_t *P, const float *S, long N, uint16_t *Y, int threads) {
    const long G = K / 256, parts = (G + GROUPS - 1) / GROUPS;
    each((n + ROWS - 1) / ROWS, threads, [&](long q) {
        tiles();
        static thread_local Room<int8_t> room_a;
        static thread_local Room<float> room_s, room_c;
        alignas(4096) static thread_local float one[ROWS / 32 * 1024];
        alignas(4096) static thread_local int32_t sums[2][1024];
        int8_t *const A = room_a.get(ROWS * GROUPS * 256 + 8192);
        float *const s = room_s.get(GROUPS * ROWS), *const all = parts > 1 ? room_c.get(N * ROWS) : nullptr;
        const long rows = std::min<long>(n - q * ROWS, ROWS), blocks = (rows + 31) / 32;
        const uint16_t *const x = X + q * ROWS * K;
        uint16_t *const y = Y + q * ROWS * N;
        for (long part = 0; part < parts; part++) {
            const long g0 = part * GROUPS, groups = std::min<long>(G - g0, GROUPS);
            codes(x, K, rows, g0, groups, mixed, A, s);
            for (long p = 0; p < N / 32; p++) {                                   // 32 outputs; C: their sums
                float *const C = parts > 1 ? all + p * ROWS * 32 : one;
                if (!part) memset(C, 0, blocks * 4096);
                Block last = {}, old = {};                                        // the block before, whose tiles are stored at the first products of this one, and the one before that
                int turn = 0;
                _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                for (long g = 0; g < groups; g++) {
                    const int8_t *const w = P + (p * G + g0 + g) * 8192, *ahead = w + 2 * 8192;
                    int lines = 128;                                              // of the weights two groups ahead, from memory to the L2 cache
                    for (long r = 0; r < blocks; r++) {
                        const int8_t *const a = A + (g * blocks + r) * 8192;
                        const bool end = r == blocks - 1;
                        int32_t *const t = sums[turn];
                        const auto beside = [&](int j) __attribute__((always_inline)) {
                            if (end) fetch8(w + 8192, j);
                            if (lines) { _mm_prefetch((const char *)ahead, _MM_HINT_T1); _mm_prefetch((const char *)ahead + 64, _MM_HINT_T1); ahead += 128; lines -= 2; }
                            if (j < 8) { if (old.sums) add(old, 4 * j + 32, 4 * j + 36); } else if (last.sums) add(last, 4 * j - 32, 4 * j - 28);
                        };
                        // The codes of X go from the L2 cache straight into the tiles, so that they do not push the weights and the sums out of the first level.
                        _tile_stream_loadd(4, a, 64); _tile_loadd(6, w, 64);
                        for (int b = 0; b < 4; b++) {
                            _tile_stream_loadd(5, a + 2048 * b + 1024, 64);
                            if (!b) { _tile_stored(0, t, 64); _tile_zero(0); }
                            _tile_dpbssd(0, 4, 6); beside(4 * b);
                            _tile_loadd(7, w + 2048 * b + 1024, 64);
                            if (!b) { _tile_stored(1, t + 256, 64); _tile_zero(1); }
                            _tile_dpbssd(1, 4, 7); beside(4 * b + 1);
                            if (b < 3) _tile_stream_loadd(4, a + 2048 * b + 2048, 64);
                            if (!b) { _tile_stored(2, t + 512, 64); _tile_zero(2); }
                            _tile_dpbssd(2, 5, 6); beside(4 * b + 2);
                            if (b < 3) _tile_loadd(6, w + 2048 * b + 2048, 64);
                            if (!b) { _tile_stored(3, t + 768, 64); _tile_zero(3); }
                            _tile_dpbssd(3, 5, 7); beside(4 * b + 3);
                        }
                        turn ^= 1;
                        old = last;
                        last = {s + g * ROWS + 32 * r, S + (p * G + g0 + g) * 32, C + r * 1024, sums[turn]};
                    }
                }
                if (old.sums) add(old, 32, 64);
                _tile_stored(0, sums[turn], 64); _tile_stored(1, sums[turn] + 256, 64); _tile_stored(2, sums[turn] + 512, 64); _tile_stored(3, sums[turn] + 768, 64);
                add(last, 0, 64);
                if (part == parts - 1) for (long r = 0; r < rows; r++) {
                    const float *const c = C + r / 32 * 1024 + r % 32 * 16;
                    _mm512_storeu_si512(y + r * N + 32 * p, (__m512i)_mm512_cvtne2ps_pbh(_mm512_load_ps(c + 512), _mm512_load_ps(c)));
                }
            }
        }
    });
}

AI void transpose(const int8_t *a, int8_t *to) {                                   // 16 x 16 numbers of 32 bits
    __m512i r[16], t[16];
    for (int i = 0; i < 16; i++) r[i] = _mm512_load_si512(a + 64 * i);
    for (int i = 0; i < 8; i++) t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]), t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) {
        r[4 * i + 2 * j] = _mm512_unpacklo_epi64(t[4 * i + j], t[4 * i + 2 + j]);
        r[4 * i + 2 * j + 1] = _mm512_unpackhi_epi64(t[4 * i + j], t[4 * i + 2 + j]);
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) {
        t[8 * j + i] = _mm512_shuffle_i32x4(r[8 * j + i], r[8 * j + 4 + i], 0x88);
        t[8 * j + 4 + i] = _mm512_shuffle_i32x4(r[8 * j + i], r[8 * j + 4 + i], 0xDD);
    }
    for (int i = 0; i < 8; i++) {
        _mm512_store_si512(to + 64 * i, _mm512_shuffle_i32x4(t[i], t[8 + i], 0x88));
        _mm512_store_si512(to + 64 * (8 + i), _mm512_shuffle_i32x4(t[i], t[8 + i], 0xDD));
    }
}

enum { DEEP = 2048, WIDE = 384 };       // rows and columns at a time for second moments: twice so many numbers stay in the L2 cache
// Columns of X in 8 bits, P[16 columns][64 rows][4 rows][column][4]: rounded to 1 / 127 of the largest value of the column among these 64 m rows, its step.
static void columns(const uint16_t *X, long m, long K, int8_t *P, float *step, int threads) {
    each(K / 64, threads, [&](long q) {
        __m512 top[4] = {}, k[4];
        for (long r = 0; r < 64 * m; r++) for (int i = 0; i < 4; i++) top[i] = _mm512_max_ps(top[i], _mm512_abs_ps(up(X + r * K + 64 * q + 16 * i)));
        for (int i = 0; i < 4; i++) {
            k[i] = _mm512_maskz_div_ps(_mm512_cmp_ps_mask(top[i], _mm512_setzero_ps(), _CMP_GT_OQ), _mm512_set1_ps(127), top[i]);
            _mm512_store_ps(step + 64 * q + 16 * i, _mm512_div_ps(top[i], _mm512_set1_ps(127)));
        }
        for (long r = 0; r < 16 * m; r++) for (int i = 0; i < 4; i++) {
            __m512i four = _mm512_setzero_si512();
            for (int j = 0; j < 4; j++) {
                const __m512i v = _mm512_cvtps_epi32(_mm512_mul_ps(up(X + (4 * r + j) * K + 64 * q + 16 * i), k[i]));
                four = _mm512_or_si512(four, _mm512_slli_epi32(_mm512_and_si512(v, _mm512_set1_epi32(255)), 8 * j));
            }
            _mm512_store_si512(P + (64 * q + 16 * i) * DEEP + 64 * r, four);
        }
    });
}

// H += X^T Y for BF16 states X [n][K] and Y [n][N]; n, K and N multiples of 64. If Y is X, only the upper triangle in blocks. The rounding adds about a
// thousandth to the diagonal of X^T X, far less than the damping, and nothing on average to the rest. Twice as fast as in BF16.
extern "C" void moments8(const uint16_t *X, const uint16_t *Y, long n, long K, long N, float *H, int threads) {
    static Room<int8_t> room_x, room_y;
    static Room<float> room_sx, room_sy;
    const bool same = X == Y;
    int8_t *const Q = room_y.get(DEEP * N), *const P = same ? Q : room_x.get(DEEP * K);
    float *const step_y = room_sy.get(N), *const step_x = same ? step_y : room_sx.get(K);
    for (long r0 = 0; r0 < n; r0 += DEEP) {
        const long m = std::min<long>(DEEP, n - r0) / 64;
        columns(Y + r0 * N, m, N, Q, step_y, threads);
        if (!same) columns(X + r0 * K, m, K, P, step_x, threads);
        each((K + WIDE - 1) / WIDE, threads, [&](long part) {
            tiles();
            static thread_local Room<int8_t> own;
            int8_t *const A = own.get(DEEP * WIDE);                                // [16 columns][64 rows][column][row]
            alignas(64) int32_t t[4][256];
            const long i0 = part * WIDE, i1 = std::min(K, i0 + WIDE);
            for (long i = i0; i < i1; i += 16) for (long r = 0; r < m; r++) transpose(P + i * DEEP + 1024 * r, A + (i - i0) * DEEP + 1024 * r);
            for (long j0 = same ? i0 : 0; j0 < N; j0 += WIDE) for (long i = i0; i < i1; i += 32) for (long j = j0; j < std::min(N, j0 + WIDE); j += 32) {
                const int8_t *a = A + (i - i0) * DEEP, *b = Q + j * DEEP;
                const auto fetch = [&](const int8_t *p) __attribute__((always_inline)) { for (int k = 0; k < 16; k++) _mm_prefetch((const char *)p + 1024 + 64 * k, _MM_HINT_T0); };      // the next tile
                _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                for (long r = 0; r < m; r++, a += 1024, b += 1024) {
                    const int8_t *const a1 = a + 16 * DEEP, *const b1 = b + 16 * DEEP;
                    _tile_loadd(4, a, 64); _tile_loadd(6, b, 64); fetch(a); _tile_dpbssd(0, 4, 6); _tile_loadd(7, b1, 64); fetch(b); _tile_dpbssd(1, 4, 7);
                    _tile_loadd(5, a1, 64); fetch(b1); _tile_dpbssd(2, 5, 6); fetch(a1); _tile_dpbssd(3, 5, 7);
                }
                _tile_stored(0, t[0], 64); _tile_stored(1, t[1], 64); _tile_stored(2, t[2], 64); _tile_stored(3, t[3], 64);
                for (int u = 0; u < 4; u++) for (int r = 0; r < 16; r++) {
                    const long row = i + u / 2 * 16 + r, column = j + u % 2 * 16;
                    const __m512 scale = _mm512_mul_ps(_mm512_set1_ps(step_x[row]), _mm512_load_ps(step_y + column));
                    float *const h = H + row * N + column;
                    _mm512_storeu_ps(h, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(t[u] + 16 * r)), scale, _mm512_loadu_ps(h)));
                }
            }
        });
    }
}
// The lower triangle from the upper one, in blocks.
extern "C" void mirror(float *H, long K, int threads) {
    enum { B = 128 };
    each((K + B - 1) / B, threads, [&](long q) {
        for (long I = q * B, J = I; J < K; J += B) for (long i = I; i < std::min(K, I + B); i++) for (long j = std::max(J, i + 1); j < std::min(K, J + B); j++) H[j * K + i] = H[i * K + j];
    });
}

// Mixed in place: the rows of X[n][K], numbers of 32 bits or BF16
extern "C" void mix_rows(float *X, long n, long K, int threads) {
    each(n, threads, [&](long r) { for (float *x = X + r * K; x < X + (r + 1) * K; x += 256) { __m512 v[16]; for (int i = 0; i < 16; i++) v[i] = _mm512_loadu_ps(x + 16 * i); mix(v); for (int i = 0; i < 16; i++) _mm512_storeu_ps(x + 16 * i, v[i]); } });
}
extern "C" void mix_rows16(uint16_t *X, long n, long K, int threads) {
    each(n, threads, [&](long r) { for (uint16_t *x = X + r * K; x < X + (r + 1) * K; x += 256) {
        __m512 v[16];
        group(x, true, v);
        for (int i = 0; i < 16; i++) _mm256_storeu_si256((__m256i *)(x + 16 * i), (__m256i)_mm512_cvtneps_pbh(v[i]));
    } });
}
// The columns of X[K][n]
extern "C" void mix_columns(float *X, long K, long n, int threads) {
    each(K / 16, threads, [&](long q) {                                           // row 16 a + b of a group, for one b
        const long first = q / 16, b = q % 16;
        for (long j = 0; j < n; j += 16) { __m512 v[16]; const auto at = [&](int a) { return X + (first * 256 + 16 * a + b) * n + j; }; for (int a = 0; a < 16; a++) v[a] = _mm512_loadu_ps(at(a)); mix(v); for (int a = 0; a < 16; a++) _mm512_storeu_ps(at(a), v[a]); }
    });
}
