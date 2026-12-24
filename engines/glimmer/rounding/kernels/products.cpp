// Y = X W^T for the calibration runs: BF16 activations [n][K] times BF16 weights [N][K] on AMX; K and N multiples of 32. And the row-wise steps around it.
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
AI void transpose(const uint16_t *a, long ld, __m512i *o) {                        // 16 rows of 32 values to 16 rows of 16 pairs, one from each row
    __m512i r[16], t[16]; for (int i = 0; i < 16; i++) r[i] = _mm512_loadu_si512(a + i * ld);
    for (int i = 0; i < 8; i++) t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]), t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) r[4 * i + 2 * j] = _mm512_unpacklo_epi64(t[4 * i + j], t[4 * i + 2 + j]), r[4 * i + 2 * j + 1] = _mm512_unpackhi_epi64(t[4 * i + j], t[4 * i + 2 + j]);
    for (int i = 0; i < 4; i++) { t[i] = _mm512_shuffle_i32x4(r[i], r[4 + i], 0x88), t[4 + i] = _mm512_shuffle_i32x4(r[i], r[4 + i], 0xDD), t[8 + i] = _mm512_shuffle_i32x4(r[8 + i], r[12 + i], 0x88), t[12 + i] = _mm512_shuffle_i32x4(r[8 + i], r[12 + i], 0xDD); }
    for (int i = 0; i < 4; i++) { o[i] = _mm512_shuffle_i32x4(t[i], t[8 + i], 0x88), o[8 + i] = _mm512_shuffle_i32x4(t[i], t[8 + i], 0xDD), o[4 + i] = _mm512_shuffle_i32x4(t[4 + i], t[12 + i], 0x88), o[12 + i] = _mm512_shuffle_i32x4(t[4 + i], t[12 + i], 0xDD); }
}
// P[N / 32][K / 32][2][16][32]
extern "C" void pack(const uint16_t *W, long N, long K, uint16_t *P, int threads) { each(N / 32, threads, [&](long p) { for (long b = 0; b < K / 32; b++) for (int h = 0; h < 2; h++) transpose(W + (32 * p + 16 * h) * K + 32 * b, K, (__m512i *)(P + (p * (K / 32) + b) * 1024 + 512 * h)); }); }
template <class V> struct Room { V *p = 0; long n = 0; ~Room() { free(p); } V *get(long want) { if (want > n) { free(p); const size_t big = 2 << 20, bytes = (want * sizeof(V) + big - 1) & ~(big - 1); p = (V *)aligned_alloc(big, bytes); madvise(p, bytes, MADV_HUGEPAGE); n = want; } return p; } };      // freed with its thread
enum { M = 256, KB = 80, L1 = 8 };                                                 // rows of a task; pieces of 32 inputs that are packed at a time, and that stay in the first-level cache
extern "C" void mm(const uint16_t *X, long n, long K, const uint16_t *P, long N, uint16_t *Y, int threads) {
    each((n + M - 1) / M, threads, [&](long q) {
        tiles(); static thread_local Room<uint16_t> room_a; static thread_local Room<float> room_c; uint16_t *const A = room_a.get(M * KB * 32); float *const C = room_c.get(M * N);
        const long r0 = q * M, rows = std::min<long>(n - r0, M), R = (rows + 31) / 32;
        for (long k = 0; k < K / 32; k += KB) {
            const long e = std::min<long>(K / 32 - k, KB);
            for (long r = 0; r < R * 32; r++) for (long b = 0; b < e; b++) { const __m512i v = r < rows ? _mm512_loadu_si512(X + (r0 + r) * K + 32 * (k + b)) : _mm512_setzero_si512(); _mm512_store_si512(A + ((r / 32) * e + b) * 1024 + 32 * (r % 32), v); }
            for (long p = 0; p < N / 32; p++) for (long b0 = 0; b0 < e; b0 += L1) for (long r = 0; r < R; r++) {                              // L1 pieces of the weights stay in the first-level cache for all rows
                const long b1 = std::min<long>(e, b0 + L1); float *c = C + (p * R + r) * 1024; const uint16_t *a = A + (r * e + b0) * 1024, *w = P + (p * (K / 32) + k + b0) * 1024;
                if (k + b0) { _tile_loadd(0, c, 64); _tile_loadd(1, c + 256, 64); _tile_loadd(2, c + 512, 64); _tile_loadd(3, c + 768, 64); } else { _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3); }
                const uint16_t *soon = P + (p * (K / 32) + k + b0 + L1) * 1024 + L1 * 1024 / R * r; const long each_ = (L1 * 32 / R + b1 - b0 - 1) / (b1 - b0);      // lines of the next piece to ask for with every step
                for (long i = 0; i < 64; i += 1) _mm_prefetch((const char *)(c + 1024 * R) + 64 * i, _MM_HINT_T1);
                for (long b = b0; b < b1; b++, a += 1024, w += 1024) { for (long i = 0; i < each_; i++, soon += 32) _mm_prefetch((const char *)soon, _MM_HINT_T0);  _tile_loadd(4, a, 64); _tile_loadd(6, w, 64); _tile_dpbf16ps(0, 4, 6); _tile_loadd(7, w + 512, 64); _tile_dpbf16ps(1, 4, 7); _tile_loadd(5, a + 512, 64); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
                _tile_stored(0, c, 64); _tile_stored(1, c + 256, 64); _tile_stored(2, c + 512, 64); _tile_stored(3, c + 768, 64);
            }
        }
        for (long r = 0; r < rows; r++) for (long p = 0; p < N / 32; p++) { const float *c = C + (p * R + r / 32) * 1024 + (r % 32 / 16) * 512 + r % 16 * 16; _mm512_storeu_si512(Y + (r0 + r) * N + 32 * p, (__m512i)_mm512_cvtne2ps_pbh(_mm512_load_ps(c + 256), _mm512_load_ps(c))); }
    });
}
AI __m512 up(const uint16_t *p) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p)), 16)); }
AI void down(uint16_t *p, __m512 v) { _mm256_storeu_si256((__m256i *)p, (__m256i)_mm512_cvtneps_pbh(v)); }
// Y = add + X / rms(X) * w (add may be 0); w: float, 1 + the stored weight
extern "C" void norms(const uint16_t *X, long n, long D, const float *w, float eps, const uint16_t *add, uint16_t *Y, int threads) {
    each((n + 63) / 64, threads, [&](long q) { for (long r = q * 64; r < std::min(n, q * 64 + 64); r++) {
        const uint16_t *x = X + r * D; __m512 s = _mm512_setzero_ps(), t = s; for (long i = 0; i < D; i += 32) { const __m512 a = up(x + i), b = up(x + i + 16); s = _mm512_fmadd_ps(a, a, s); t = _mm512_fmadd_ps(b, b, t); }
        const __m512 f = _mm512_set1_ps(1 / sqrtf(_mm512_reduce_add_ps(_mm512_add_ps(s, t)) / D + eps));
        for (long i = 0; i < D; i += 16) { __m512 y = _mm512_mul_ps(_mm512_mul_ps(up(x + i), f), _mm512_loadu_ps(w + i)); if (add) y = _mm512_add_ps(y, up(add + r * D + i)); down(Y + r * D + i, y); }
    } });
}
// Y = (X - less) * f, with a factor for every row; less may be 0
extern "C" void scale(const uint16_t *X, const uint16_t *less, const float *f, long n, long D, uint16_t *Y, int threads) {
    each((n + 63) / 64, threads, [&](long q) { for (long r = q * 64; r < std::min(n, q * 64 + 64); r++) { const __m512 k = _mm512_set1_ps(f[r]); for (long i = r * D; i < r * D + D; i += 16) { __m512 x = up(X + i); if (less) x = _mm512_sub_ps(x, up(less + i)); down(Y + i, _mm512_mul_ps(x, k)); } } });
}
// Y = (A - B) * w - C * f: w for every column, f for every row
extern "C" void missing(const uint16_t *A, const uint16_t *B, const float *w, const uint16_t *C, const float *f, long n, long D, uint16_t *Y, int threads) {
    each((n + 63) / 64, threads, [&](long q) { for (long r = q * 64; r < std::min(n, q * 64 + 64); r++) { const __m512 k = _mm512_set1_ps(f[r]); for (long d = 0; d < D; d += 16) { const long i = r * D + d; down(Y + i, _mm512_fnmadd_ps(up(C + i), k, _mm512_mul_ps(_mm512_sub_ps(up(A + i), up(B + i)), _mm512_loadu_ps(w + d)))); } } });
}
// f = 1 / rms of every row
extern "C" void inverse_rms(const uint16_t *X, long n, long D, float *f, int threads) {
    each((n + 63) / 64, threads, [&](long q) { for (long r = q * 64; r < std::min(n, q * 64 + 64); r++) { __m512 s = _mm512_setzero_ps(); for (long i = 0; i < D; i += 16) { const __m512 a = up(X + r * D + i); s = _mm512_fmadd_ps(a, a, s); } f[r] = 1 / sqrtf(_mm512_reduce_add_ps(s) / D + 1e-8f); } });
}
AI __m512 exp512(__m512 x) {                                                      // relative error below 2e-7 on [-87, 88]
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)), _mm512_set1_ps(88.f)); const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), 8);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x); r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r); __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, n);
}
AI __m512 sigmoid512(__m512 x) { return _mm512_div_ps(_mm512_set1_ps(1), _mm512_add_ps(_mm512_set1_ps(1), exp512(_mm512_sub_ps(_mm512_setzero_ps(), x)))); }
extern "C" void swiglu(const uint16_t *G, const uint16_t *U, long all, uint16_t *Y, int threads) { each((all + 65535) / 65536, threads, [&](long q) { for (long i = q * 65536; i < std::min(all, q * 65536 + 65536); i += 16) { const __m512 g = up(G + i); down(Y + i, _mm512_mul_ps(_mm512_mul_ps(g, sigmoid512(g)), up(U + i))); } }); }
// Sums over the rows of G and U, the gates and the other factors of D hidden units, each row times f. For every unit the squares of: what noise in its gate
// and in its up does to its value (their derivatives), gate, up, and the value itself. sum[5][D] grows.
extern "C" void units(const uint16_t *G, const uint16_t *U, const float *f, long n, long D, float *sum, int threads) {
    enum { B = 512 }; const __m512 one = _mm512_set1_ps(1);
    each(D / B, threads, [&](long q) {
        alignas(64) float t[5][B] = {}; const auto add = [&](int k, long i, __m512 v) { _mm512_store_ps(t[k] + i, _mm512_fmadd_ps(v, v, _mm512_load_ps(t[k] + i))); };
        for (long r = 0; r < n; r++) { const __m512 k = _mm512_set1_ps(f[r]); for (long i = 0; i < B; i += 16) {
            const __m512 g = up(G + r * D + q * B + i), u = _mm512_mul_ps(up(U + r * D + q * B + i), k), open = sigmoid512(g), v = _mm512_mul_ps(g, open);
            add(0, i, _mm512_mul_ps(_mm512_fmadd_ps(v, _mm512_sub_ps(one, open), open), u)); add(1, i, _mm512_mul_ps(v, k)); add(2, i, _mm512_mul_ps(g, k)); add(3, i, u); add(4, i, _mm512_mul_ps(v, u));
        } }
        for (int k = 0; k < 5; k++) for (long i = 0; i < B; i++) sum[k * D + q * B + i] += t[k][i];
    });
}
// Gated attention of one text, or of a part of a long one: O = sigmoid(G) * attention for n positions that follow `before` earlier ones, whose K and V are given
// too. K, V: [before + n][2 * 128], Q, G, O: [n][32 * 128]. Layers with a rope see `window` positions, themselves included. On AMX: queries, keys, values and
// weights are BF16, as in the engine. Every |score| is below 44 because queries and keys are normed, so the weights are exp(score), and their sum divides at the end.
extern "C" void attend(const uint16_t *Q, const uint16_t *K, const uint16_t *V, const uint16_t *G, long before, long n, int rope, long window, uint16_t *O, int threads) {
    enum { H = 128, BLOCK = 512, BATCH = 128, C = 32 * H }; const long from = rope ? std::max(0l, before - window + 1) / 32 * 32 : 0, chunks = (before + n - from + 31) / 32;
    float freq[64]; for (int d = 0; d < 64; d++) freq[d] = 1.0 / pow(500000.0, 2 * d / 128.0);
    const auto turned = [&](const uint16_t *x, long t, float f, uint16_t *y) {    // unit mean square, times f, turned by the position
        alignas(64) float a[H]; __m512 s = _mm512_setzero_ps(); for (int d = 0; d < H; d += 16) { const __m512 v = up(x + d); s = _mm512_fmadd_ps(v, v, s); _mm512_store_ps(a + d, v); }
        f /= sqrtf(_mm512_reduce_add_ps(s) / H + 1e-5f); for (int d = 0; d < H; d++) a[d] *= f;
        if (rope) for (int d = 0; d < 64; d++) { const float c = cosf(t * freq[d]), w = sinf(t * freq[d]), u = a[d], v = a[d + 64]; a[d] = u * c - v * w; a[d + 64] = v * c + u * w; }
        for (int d = 0; d < H; d += 16) down(y + d, _mm512_load_ps(a + d));
    };
    static std::vector<uint16_t> kb, vb; kb.assign(2 * chunks * C + 64, 0); vb.assign(2 * chunks * C + 64, 0); uint16_t *const k = (uint16_t *)(((uintptr_t)kb.data() + 63) & ~63ul), *const v = (uint16_t *)(((uintptr_t)vb.data() + 63) & ~63ul);
    each(2 * chunks, threads, [&](long j) {                                       // k: [head][chunk][16 slots][pair of dims][slot][2], v: [head][chunk][pair of slots][dim][2]
        const long head = j / chunks, c = j % chunks; uint16_t *const kk = k + j * C, *const vv = v + j * C; alignas(64) uint16_t y[H];
        for (long s = 0; s < 32 && from + 32 * c + s < before + n; s++) {
            const long t = from + 32 * c + s; turned(K + t * 256 + head * H, t, 1, y); for (int d = 0; d < 64; d++) memcpy(kk + s / 16 * 2048 + d * 32 + s % 16 * 2, y + 2 * d, 4);
            const uint16_t *x = V + t * 256 + head * H; for (int d = 0; d < H; d++) vv[s / 2 * 256 + 2 * d + s % 2] = x[d];
        }
    });
    const __m512 scale = _mm512_set1_ps(1 / sqrtf(H)); const __m512i step = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    each((n + BATCH - 1) / BATCH * 32, threads, [&](long job) {
        tiles(); struct Work { alignas(64) uint16_t q[BATCH][H], w[BLOCK / 32][32][32]; alignas(64) float s[32][32], a[BATCH / 32][4][4][256]; __m512 sum[BATCH]; }; static thread_local std::vector<char> room(sizeof(Work) + 64); Work &W = *(Work *)(((uintptr_t)room.data() + 63) & ~63ul);
        const long h = job % 32, t0 = job / 32 * BATCH, m = std::min<long>(BATCH, n - t0), first = before + t0, begin = rope ? std::max(from, (first - window + 1) / 32 * 32) : 0; const uint16_t *const kk = k + h / 16 * chunks * C, *const vv = v + h / 16 * chunks * C;
        memset(W.q, 0, sizeof W.q); memset(W.a, 0, sizeof W.a); for (auto &x : W.sum) x = _mm512_setzero_ps(); for (long i = 0; i < m; i++) turned(Q + (t0 + i) * 4096 + h * H, first + i, 3.87f, W.q[i]);
        for (long b = begin; b < first + m; b += BLOCK) for (long g = 0; g < m; g += 32) {
            const long last = std::min(std::min(b + BLOCK, first + g + 32), before + n), parts = (last - b + 31) / 32; if (last <= b) continue;       // slots after all of these queries
            for (long p = 0; p < parts; p++) {
                const long s = b + 32 * p; const uint16_t *x = kk + (s - from) / 32 * C; _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                for (int j = 0; j < 4; j++) { _tile_loadd(4, W.q[g] + 32 * j, 2 * H); _tile_loadd(5, W.q[g + 16] + 32 * j, 2 * H); _tile_loadd(6, x + 512 * j, 64); _tile_loadd(7, x + 2048 + 512 * j, 64); _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
                _tile_stored(0, W.s[0], 128); _tile_stored(1, W.s[0] + 16, 128); _tile_stored(2, W.s[16], 128); _tile_stored(3, W.s[16] + 16, 128);
                for (int i = 0; i < 32; i++) {
                    const long t = first + g + i; __m512 e[2];
                    for (int u = 0; u < 2; u++) { e[u] = exp512(_mm512_mul_ps(_mm512_load_ps(W.s[i] + 16 * u), scale)); const __m512i at = _mm512_add_epi32(step, _mm512_set1_epi32(s + 16 * u)); __mmask16 see = _mm512_cmple_epi32_mask(at, _mm512_set1_epi32(t)); if (rope) see &= _mm512_cmpgt_epi32_mask(at, _mm512_set1_epi32(t - window)); e[u] = _mm512_maskz_mov_ps(see, e[u]); }
                    const __m512i r = (__m512i)_mm512_cvtne2ps_pbh(e[1], e[0]); _mm512_store_si512(W.w[p][i], r); W.sum[g + i] = _mm512_dpbf16_ps(W.sum[g + i], (__m512bh)r, (__m512bh)_mm512_set1_epi16(0x3F80));
                }
            }
            for (int d = 0; d < 4; d++) {
                float (*a)[256] = W.a[g / 32][d]; _tile_loadd(0, a[0], 64); _tile_loadd(1, a[1], 64); _tile_loadd(2, a[2], 64); _tile_loadd(3, a[3], 64);
                for (long p = 0; p < parts; p++) { const uint16_t *x = vv + ((b - from) / 32 + p) * C + 64 * d; _tile_loadd(4, W.w[p][0], 64); _tile_loadd(5, W.w[p][16], 64); _tile_loadd(6, x, 512); _tile_loadd(7, x + 32, 512); _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
                _tile_stored(0, a[0], 64); _tile_stored(1, a[1], 64); _tile_stored(2, a[2], 64); _tile_stored(3, a[3], 64);
            }
        }
        for (long i = 0; i < m; i++) { const __m512 f = _mm512_set1_ps(1 / _mm512_reduce_add_ps(W.sum[i])); for (int j = 0; j < 8; j++) down(O + (t0 + i) * 4096 + h * H + 16 * j, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(W.a[i / 32][j / 2][i % 32 / 16 * 2 + j % 2] + 16 * (i % 16)), f), sigmoid512(up(G + (t0 + i) * 4096 + h * H + 16 * j)))); }
    });
}
// Rows of BF16 states: Y[i] = X[at[i]], and the other way round X[at[i]] = Y[i]
extern "C" void take(const uint16_t *X, const long *at, long n, long D, uint16_t *Y, int threads) { each((n + 63) / 64, threads, [&](long q) { for (long r = q * 64; r < std::min(n, q * 64 + 64); r++) memcpy(Y + r * D, X + at[r] * D, 2 * D); }); }
extern "C" void put(const uint16_t *Y, const long *at, long n, long D, uint16_t *X, int threads) { each((n + 63) / 64, threads, [&](long q) { for (long r = q * 64; r < std::min(n, q * 64 + 64); r++) memcpy(X + at[r] * D, Y + r * D, 2 * D); }); }
