// Rounds a matrix to a trellis code (TRELLIS4 and TRELLIS3 in src/codes.h). The value of a weight is scale * (now[a] + before[b]), a its own symbol and b that of
// the weight four inputs earlier. So the values that a weight can have depend on the choice before it, and of the many ways through a group of 256 inputs a good
// one is looked for: for every symbol that the last weight may have the best way there is kept, with the error feedback of its own past (Viterbi's algorithm).
//
// The error of an output on its inputs' texts is e M e^T, e = wanted - rounded weights. With M^-1 = V^T V, V upper triangular, that is the sum of z_i^2,
// z_i = e_i / V_ii, if every e_j, j > i, is first lessened by z_i V_ij. The inputs of a group come in the order 0, 4, 8 ... 252, 1, 5, 9 ...: four chains, one
// after the other. A chain begins as if the symbol before it had been 0, so only the feedback goes from one to the next.
//
// The same search serves twice. Error feedback goes through the groups once; M is then what the later groups cannot make up for. Afterwards every group is
// searched again, with the errors of all others as they are; M is then the second moment of the group's inputs, and a new way is taken only if it is better.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <immintrin.h>
#include <memory>
#include <stdint.h>
#include <string.h>
#include <thread>
#include <vector>
#define AI static inline __attribute__((always_inline))
enum { G = 256, CHAIN = 64 };
AI float dot(const float *x, const float *y) { __m512 s = _mm512_setzero_ps(); for (int i = 0; i < G; i += 16) s = _mm512_fmadd_ps(_mm512_load_ps(x + i), _mm512_load_ps(y + i), s); return _mm512_reduce_add_ps(s); }
AI float half(float x) { return _cvtsh_ss(_cvtss_sh(x, 0)); }                     // what FP16 can store of x

// A table with K entries of 32 bits at 16 places
template <int K> AI __m512 entries(const float *table, __m512i k) {
    if (K == 16) return _mm512_permutexvar_ps(k, _mm512_load_ps(table));
    const auto half_ = [&](int from) __attribute__((always_inline)) { return _mm512_permutex2var_ps(_mm512_load_ps(table + from), k, _mm512_load_ps(table + from + 16)); };
    return _mm512_mask_blend_ps(_mm512_test_epi32_mask(k, _mm512_set1_epi32(32)), half_(0), half_(K > 32 ? 32 : 0));
}

alignas(64) static const int32_t NUMBER[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

// The factor of a group's error, and the tables of the code. D outputs share their symbols, of which there are K. B vectors of 16 survivors.
template <int D, int K, int B> struct Coder {
    enum { M = 16 * B, RING = 16, PART = 8 };
    alignas(64) float now[D][K], before[D][K], at[D][K], back[D][K], square[K];   // the tables, and the same times the scales
    alignas(64) float V[G][G], W[G][G];                                           // W = V^-1
    float inverse[G], weight[G], spread = 100;                                    // 1 / V_ii and its square; how far behind the best a way may be, in squared units of the tables
    float usual[D] = {};                                                          // the root mean square of all values
    uint8_t symbol[CHAIN][M], parent[CHAIN][M];

    Coder(const float *factor, const float *tables) {
        memcpy(V, factor, sizeof V), memcpy(now, tables, sizeof now), memcpy(before, tables + D * K, sizeof before);
        for (int i = 0; i < G; i++) inverse[i] = 1 / V[i][i], weight[i] = inverse[i] * inverse[i];
        for (int i = G - 1; i >= 0; i--) {                                        // V W = 1, the last row first
            alignas(64) double row[G] = {};
            row[i] = 1;
            for (int k = i + 1; k < G; k++) for (int j = k; j < G; j++) row[j] -= (double)V[i][k] * W[k][j];
            for (int j = 0; j < G; j++) W[i][j] = row[j] / V[i][i];
        }
        for (int r = 0; r < D; r++) { for (float a : now[r]) for (float b : before[r]) usual[r] += (a + b) * (a + b); usual[r] = sqrtf(usual[r] / (K * K)); }
    }

    // left -= z V for the errors z of the inputs `first` to `first` + n - 1, from input `from` on
    AI void lessen(float *left, const float *z, const float (*V)[G], int first, int n, int from) {
        for (int j = from & -16; j < G; j += 16) {
            __m512 x = _mm512_load_ps(left + j);
            for (int i = 0; i < n; i++) x = _mm512_fnmadd_ps(_mm512_set1_ps(z[i]), _mm512_load_ps(V[first + i] + j), x);
            _mm512_store_ps(left + j, x);
        }
    }

    // A good way for the wanted weights with these scales, and its error. A survivor remembers the errors z of its last 8 to 16 steps. What lies further back is
    // that of the best survivor, and those that have come another way are given up.
    float search(const float (*want)[G], const float *scale, uint8_t *path) {
        alignas(64) float left[D][G];                                             // what the weights have still to reach
        memcpy(left, want, sizeof left);
        float unit = 0, error = 0;
        for (int r = 0; r < D; r++) unit += scale[r] * scale[r];
        for (int k = 0; k < K; k++) {
            square[k] = 0;
            for (int r = 0; r < D; r++) at[r][k] = scale[r] * now[r][k], back[r][k] = scale[r] * before[r][k], square[k] += at[r][k] * at[r][k];
        }
        const float FAR = 1e30f;
        const __m512i low = _mm512_set1_epi32(M - 1), count = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        for (int first = 0; first < G; first += CHAIN) {
            __m512 cost[B], last[D][B], z[D][RING][B];
            for (int b = 0; b < B; b++) { cost[b] = _mm512_set1_ps(FAR); for (int r = 0; r < D; r++) last[r][b] = _mm512_setzero_ps(); }
            cost[0] = _mm512_mask_mov_ps(cost[0], 1, _mm512_setzero_ps());
            int begin = 0;                                                        // the first step that the survivors remember
            const auto lane = [&](const __m512 *v, int m) __attribute__((always_inline)) { return ((const float *)v)[m]; };
            const auto best_of_all = [&]() __attribute__((always_inline)) {
                float least = FAR; int m = 0;
                for (int b = 0; b < B; b++) { const float x = _mm512_reduce_min_ps(cost[b]); if (x < least) least = x, m = 16 * b + __builtin_ctz(_mm512_cmp_ps_mask(cost[b], _mm512_set1_ps(x), _CMP_EQ_OQ)); }
                return m;
            };
            for (int t = 0; t < CHAIN; t++) {
                const int i = first + t;
                if (t - begin == RING) {
                    const int m = best_of_all(), newest = (begin + PART - 1) % RING;
                    const __m512 same = _mm512_set1_ps(lane(z[0][newest], m));
                    for (int b = 0; b < B; b++) cost[b] = _mm512_mask_mov_ps(cost[b], _mm512_cmp_ps_mask(z[0][newest][b], same, _CMP_NEQ_UQ), _mm512_set1_ps(FAR));
                    for (int r = 0; r < D; r++) { float gone[PART]; for (int k = 0; k < PART; k++) gone[k] = lane(z[r][(begin + k) % RING], m); lessen(left[r], gone, V, first + begin, PART, i); }
                    begin += PART;
                }
                // What the survivors want here, less the part of the symbol before
                const float w = weight[i];
                __m512 x[D][B], all[B], slope[D][B];
                for (int b = 0; b < B; b++) {
                    all[b] = cost[b];
                    for (int r = 0; r < D; r++) {
                        __m512 even = _mm512_sub_ps(_mm512_set1_ps(left[r][i]), last[r][b]), odd = _mm512_setzero_ps();
                        int k = begin;
                        for (; k + 1 < t; k += 2) even = _mm512_fnmadd_ps(z[r][k % RING][b], _mm512_set1_ps(V[first + k][i]), even), odd = _mm512_fnmadd_ps(z[r][(k + 1) % RING][b], _mm512_set1_ps(V[first + k + 1][i]), odd);
                        if (k < t) even = _mm512_fnmadd_ps(z[r][k % RING][b], _mm512_set1_ps(V[first + k][i]), even);
                        x[r][b] = _mm512_add_ps(even, odd);
                        slope[r][b] = _mm512_mul_ps(x[r][b], _mm512_set1_ps(-2 * w));
                        all[b] = _mm512_fmadd_ps(_mm512_mul_ps(x[r][b], x[r][b]), _mm512_set1_ps(w), all[b]);
                    }
                }
                // The costs of all symbols after all survivors. The number of the survivor takes the last bits of a cost, so that the least one knows it.
                __m512 best[K / 16];
                const auto after = [&](int m, int k) __attribute__((always_inline)) {
                    __m512 c = _mm512_fmadd_ps(_mm512_set1_ps(w), _mm512_load_ps(square + 16 * k), _mm512_set1_ps(lane(all, m)));
                    for (int r = 0; r < D; r++) c = _mm512_fmadd_ps(_mm512_set1_ps(lane(slope[r], m)), _mm512_load_ps(at[r] + 16 * k), c);
                    return _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_castps_si512(c), _mm512_set1_epi32(NUMBER[m]), low, 0xDC));
                };
                if (K == 16) {
                    __m512 a = after(0, 0), b = after(1, 0), c = after(2, 0), d = after(3, 0);
#pragma GCC unroll 4
                    for (int m = 4; m < M; m += 4) a = _mm512_min_ps(a, after(m, 0)), b = _mm512_min_ps(b, after(m + 1, 0)), c = _mm512_min_ps(c, after(m + 2, 0)), d = _mm512_min_ps(d, after(m + 3, 0));
                    best[0] = _mm512_min_ps(_mm512_min_ps(a, b), _mm512_min_ps(c, d));
                } else {
                    __m512 a = after(0, 0), b = after(0, 1), c = after(0, 2), d = after(0, 3);
                    for (int m = 1; m < M; m++) a = _mm512_min_ps(a, after(m, 0)), b = _mm512_min_ps(b, after(m, 1)), c = _mm512_min_ps(c, after(m, 2)), d = _mm512_min_ps(d, after(m, 3));
                    best[0] = a, best[1] = b, best[2] = c, best[3] = d;
                }
                // The new survivors: every symbol, or those whose best way is not far behind the best of all
                __m512i chosen[B];
                if (K == M) for (int b = 0; b < B; b++) chosen[b] = _mm512_add_epi32(count, _mm512_set1_epi32(16 * b)), cost[b] = best[b];
                else {
                    __m512 least = best[0];
                    for (int k = 1; k < K / 16; k++) least = _mm512_min_ps(least, best[k]);
                    const float top = _mm512_reduce_min_ps(least);
                    __mmask16 stay[K / 16];
                    int many;
                    for (;; spread *= .85f) {
                        const __m512 bound = _mm512_set1_ps(top + spread * w * unit);
                        many = 0;
                        for (int k = 0; k < K / 16; k++) stay[k] = _mm512_cmp_ps_mask(best[k], bound, _CMP_LE_OQ), many += _mm_popcnt_u32(stay[k]);
                        if (many <= M) break;
                    }
                    if (4 * many < 3 * M) spread *= 1.05f;
                    alignas(64) float c[M + 16];
                    alignas(64) int32_t s[M + 16];
                    for (int b = 0; b <= B; b++) _mm512_store_ps(c + 16 * b, _mm512_set1_ps(FAR)), _mm512_store_si512(s + 16 * b, _mm512_setzero_si512());
                    int n = 0;
                    for (int k = 0; k < K / 16; k++) {
                        _mm512_mask_storeu_ps(c + n, _bzhi_u32(0xFFFF, _mm_popcnt_u32(stay[k])), _mm512_maskz_compress_ps(stay[k], best[k]));
                        _mm512_storeu_si512(s + n, _mm512_maskz_compress_epi32(stay[k], _mm512_add_epi32(count, _mm512_set1_epi32(16 * k))));
                        n += _mm_popcnt_u32(stay[k]);
                    }
                    for (int b = 0; b < B; b++) cost[b] = _mm512_load_ps(c + 16 * b), chosen[b] = _mm512_load_si512(s + 16 * b);
                }
                // Each takes over what its parent remembers
                __m512i from[B];
                for (int b = 0; b < B; b++) from[b] = _mm512_and_si512(_mm512_castps_si512(cost[b]), low);
                const auto inherit = [&](__m512 *v) __attribute__((always_inline)) {
                    if (B == 1) v[0] = _mm512_permutexvar_ps(from[0], v[0]);
                    else { const __m512 v0 = v[0], v1 = v[B - 1]; for (int b = 0; b < B; b++) v[b] = _mm512_permutex2var_ps(v0, from[b], v1); }
                };
                for (int r = 0; r < D; r++) {
                    for (int k = begin; k < t; k++) inherit(z[r][k % RING]);
                    inherit(x[r]);
                    for (int b = 0; b < B; b++) z[r][t % RING][b] = _mm512_mul_ps(_mm512_sub_ps(x[r][b], entries<K>(at[r], chosen[b])), _mm512_set1_ps(inverse[i])), last[r][b] = entries<K>(back[r], chosen[b]);
                }
                for (int b = 0; b < B; b++) _mm_store_si128((__m128i *)(symbol[t] + 16 * b), _mm512_cvtepi32_epi8(chosen[b])), _mm_store_si128((__m128i *)(parent[t] + 16 * b), _mm512_cvtepi32_epi8(from[b]));
            }
            int m = best_of_all();
            error += lane(cost, m);
            if (first + CHAIN < G) for (int r = 0; r < D; r++) { float gone[RING]; for (int k = begin; k < CHAIN; k++) gone[k - begin] = lane(z[r][k % RING], m); lessen(left[r], gone, V, first + begin, CHAIN - begin, first + CHAIN); }
            for (int t = CHAIN - 1; t >= 0; t--) path[first + t] = symbol[t][m], m = parent[t][m];
        }
        return error;
    }

    // The values of a way in units of the scale
    void values(const uint8_t *path, int r, float *x) const { for (int i = 0; i < G; i++) x[i] = now[r][path[i]] + (i % CHAIN ? before[r][path[i - 1]] : 0); }

    // x -> x V^-1: the error is a plain sum of squares then
    void whiten(float *x) const {
        __m512 sum[16];
        for (int half_ = 0; half_ < 2; half_++) {
            __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int i = 0; i < 128 * (half_ + 1); i++) {
                const __m512 y = _mm512_set1_ps(x[i]);
                const float *const w = W[i] + 128 * half_;
                a0 = _mm512_fmadd_ps(y, _mm512_load_ps(w), a0), a1 = _mm512_fmadd_ps(y, _mm512_load_ps(w + 16), a1), a2 = _mm512_fmadd_ps(y, _mm512_load_ps(w + 32), a2), a3 = _mm512_fmadd_ps(y, _mm512_load_ps(w + 48), a3);
                a4 = _mm512_fmadd_ps(y, _mm512_load_ps(w + 64), a4), a5 = _mm512_fmadd_ps(y, _mm512_load_ps(w + 80), a5), a6 = _mm512_fmadd_ps(y, _mm512_load_ps(w + 96), a6), a7 = _mm512_fmadd_ps(y, _mm512_load_ps(w + 112), a7);
            }
            const __m512 all[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            memcpy(sum + 8 * half_, all, sizeof all);
        }
        memcpy(x, sum, sizeof sum);
    }

    // One row of symbols: the wanted weights become the rounded ones. known: `path` and `scale` are a choice already, which stays if none better is found.
    // tries: scales to begin with, as multiples of the one that gives the values the energy of the weights, or of the known one. Returns the error.
    double row(float (*want)[G], float *scale, uint8_t *path, bool known, const float *tries, int many) {
        alignas(64) float goal[D][G], x[G];
        float whole[D], begin[D];
        memcpy(goal, want, sizeof goal);
        for (int r = 0; r < D; r++) whiten(goal[r]), whole[r] = dot(goal[r], goal[r]);
        // The error of a way with the best scales for it, or with the ones given if FP16 has none better.
        const auto fitted = [&](const uint8_t *way, float *s) {
            double error = 0;
            for (int r = 0; r < D; r++) {
                values(way, r, x), whiten(x);
                const float xx = dot(x, x), gx = dot(goal[r], x), other = half(std::max(gx / xx, 0.f));
                const auto cost = [&](float k) { return whole[r] + k * (k * xx - 2 * gx); };
                if (cost(other) < cost(s[r])) s[r] = other;
                error += cost(s[r]);
            }
            return error;
        };
        double error = known ? fitted(path, scale) : INFINITY;
        for (int r = 0; r < D; r++) begin[r] = known ? scale[r] : sqrtf(dot(want[r], want[r]) / G) / usual[r];
        for (int k = 0; k < many; k++) {
            alignas(16) uint8_t other[G];
            float s[D];
            for (int r = 0; r < D; r++) s[r] = half(begin[r] * tries[k]);
            if (search(want, s, other) > error * 1.01) continue;
            const double e = fitted(other, s);
            if (e < error) error = e, memcpy(path, other, G), memcpy(scale, s, sizeof s);
        }
        for (int r = 0; r < D; r++) { values(path, r, x); for (int i = 0; i < G; i++) want[r][i] = scale[r] * x[i]; }
        return error;
    }
};

template <int D, int K, int B> static double run(float *X, long ld, long N, const float *V, const float *tables, long apart, const float *tries, int many, bool known, uint8_t *symbol, uint16_t *scale, int threads) {
    const long all = N / D;
    std::atomic<long> next{0};
    std::vector<double> error(threads);
    const auto work = [&](int thread) {
        const unsigned was = _mm_getcsr();
        _mm_setcsr(was | 0x8040);                                                 // numbers near zero count as zero: they would only cost time
        const std::unique_ptr<Coder<D, K, B>> coder(new Coder<D, K, B>(V, tables));
        for (long from; (from = next.fetch_add(16)) < all;) for (long q = from; q < std::min(all, from + 16); q++) {
            const long first = D == 1 ? q : q / apart * 2 * apart + q % apart;    // the outputs of these symbols: first, and first + apart
            alignas(64) float want[D][G];
            float s[D];
            uint8_t path[G];
            for (int i = 0; i < G; i++) {
                const int j = i % CHAIN * 4 + i / CHAIN;
                path[i] = known ? symbol[q * G + j] : 0;
                for (int r = 0; r < D; r++) want[r][i] = X[(first + r * apart) * ld + j];
            }
            for (int r = 0; r < D; r++) s[r] = known ? _cvtsh_ss(scale[q * D + r]) : 0;
            error[thread] += coder->row(want, s, path, known, tries, many);
            for (int i = 0; i < G; i++) {
                const int j = i % CHAIN * 4 + i / CHAIN;
                symbol[q * G + j] = path[i];
                for (int r = 0; r < D; r++) X[(first + r * apart) * ld + j] = want[r][i];
            }
            for (int r = 0; r < D; r++) scale[q * D + r] = _cvtss_sh(s[r], 0);
        }
        _mm_setcsr(was);
    };
    std::vector<std::thread> others;
    for (int i = 1; i < threads; i++) others.emplace_back(work, i);
    work(0);
    for (auto &t : others) t.join();
    double sum = 0;
    for (double e : error) sum += e;
    return sum;
}

// X[N][ld]: the wanted weights of a group's 256 inputs, which become the rounded ones. V[256][256]: see above, in the order of the chains. tables: now, then
// before. bits 4: a symbol for every weight, now[16]. bits 3: 64 symbols for the outputs n and n + apart together, now[2][64]. survivors: 16 or 32, only for 3
// bits. tries[many]: scales, see row(). symbol[N or N / 2][256] in the order of the inputs; scale[N] or scale[N / 2][2] in FP16. known: symbols and scales are a
// choice already. Returns the error, summed over the outputs.
extern "C" double trellis(float *X, long ld, long N, const float *V, const float *tables, int bits, long apart, int survivors, const float *tries, int many, int known, uint8_t *symbol, uint16_t *scale, int threads) {
    return (bits == 4 ? run<1, 16, 1> : survivors == 16 ? run<2, 64, 1> : run<2, 64, 2>)(X, ld, N, V, tables, apart, tries, many, known, symbol, scale, threads);
}
