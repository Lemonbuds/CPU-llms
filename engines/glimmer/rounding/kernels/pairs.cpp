// Rounds a float matrix to a codebook of pairs of values, 3 bits a weight, and hands the error of every weight on to the later weights of its output.
//
// Two outputs share one index per input: (w1, w2) ~ (s1 * (b1[k] + o1), s2 * (b2[k] + o2)), k = 0 .. 63, with a scale s and an offset o per output and
// group of 256 inputs. With H the second moment of the inputs and H^-1 = U^T U, U upper triangular, the error of an output on the inputs' texts is
// sum of z_i^2, z_i = (w_i - rounded w_i) / U_ii, if each w_j, j > i, is first moved by - z_i U_ij. Always taking the nearest pair is good, following
// several choices side by side (the M algorithm) is better, because an error also moves the later weights to better or worse places.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <thread>
#include <vector>
#define AI static inline __attribute__((always_inline))
enum { K = 64, MOST = 32, UNIT = 32, MIDDLE = 96 };                               // the tables hold round(UNIT * x) + MIDDLE for a pair of values x with deviation 1
struct Pairs { alignas(64) float b[2][K]; };
struct Fit { float s[2], t[2]; };                                                 // value = s * b + t
AI __m512 distance(const float p[2][K], int j, __m512 a, __m512 b) { const __m512 u = _mm512_sub_ps(a, _mm512_load_ps(p[0] + j)), v = _mm512_sub_ps(b, _mm512_load_ps(p[1] + j)); return _mm512_fmadd_ps(u, u, _mm512_mul_ps(v, v)); }
AI int where(__m512 least, __m512i at, float e) { alignas(64) int i[16]; _mm512_store_si512(i, at); return i[__builtin_ctz(_mm512_cmp_ps_mask(least, _mm512_set1_ps(e), _CMP_EQ_OQ))]; }
AI int nearest(const float p[2][K], float a, float b) {
    const __m512 A = _mm512_set1_ps(a), C = _mm512_set1_ps(b); __m512 least = distance(p, 0, A, C); __m512i now = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), at = now;
    for (int j = 16; j < K; j += 16) { now = _mm512_add_epi32(now, _mm512_set1_epi32(16)); const __m512 d = distance(p, j, A, C); const __mmask16 m = _mm512_cmp_ps_mask(d, least, _CMP_LT_OQ); least = _mm512_mask_mov_ps(least, m, d); at = _mm512_mask_mov_epi32(at, m, now); }
    return where(least, at, _mm512_reduce_min_ps(least));
}
// the two nearest pairs and their squared distances
AI void nearest_two(const float p[2][K], float a, float b, int id[2], float e[2]) {
    const __m512 A = _mm512_set1_ps(a), C = _mm512_set1_ps(b), inf = _mm512_set1_ps(INFINITY); __m512 l1 = distance(p, 0, A, C), l2 = inf; __m512i now = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), i1 = now, i2 = now;
    for (int j = 16; j < K; j += 16) {
        now = _mm512_add_epi32(now, _mm512_set1_epi32(16)); const __m512 d = distance(p, j, A, C); const __mmask16 m = _mm512_cmp_ps_mask(d, l1, _CMP_LT_OQ);
        const __m512 loser = _mm512_mask_mov_ps(d, m, l1); const __m512i who = _mm512_mask_mov_epi32(now, m, i1); l1 = _mm512_mask_mov_ps(l1, m, d); i1 = _mm512_mask_mov_epi32(i1, m, now);      // per lane: the least two
        const __mmask16 n = _mm512_cmp_ps_mask(loser, l2, _CMP_LT_OQ); l2 = _mm512_mask_mov_ps(l2, n, loser); i2 = _mm512_mask_mov_epi32(i2, n, who);
    }
    e[0] = _mm512_reduce_min_ps(l1); const __mmask16 m = _mm512_cmp_ps_mask(l1, _mm512_set1_ps(e[0]), _CMP_EQ_OQ), one = m & -m; alignas(64) int q[16]; _mm512_store_si512(q, i1); id[0] = q[__builtin_ctz(one)];
    const __m512 rest = _mm512_mask_mov_ps(l1, one, l2); e[1] = _mm512_reduce_min_ps(rest); id[1] = where(rest, _mm512_mask_mov_epi32(i1, one, i2), e[1]);
}
AI void points(const Pairs &B, const Fit &f, float p[2][K]) { for (int r = 0; r < 2; r++) for (int i = 0; i < K; i += 16) _mm512_store_ps(p[r] + i, _mm512_fmadd_ps(_mm512_load_ps(B.b[r] + i), _mm512_set1_ps(f.s[r]), _mm512_set1_ps(f.t[r]))); }
// Scales and offsets with little error over the 256 columns with weights c, without feedback: the best of some common starting scales, then least squares.
static Fit fit(const Pairs &B, const float w[2][256], const float *c, bool offsets) {
    float C = 0, mean[2] = {}, dev[2]; for (int i = 0; i < 256; i++) C += c[i], mean[0] += c[i] * w[0][i], mean[1] += c[i] * w[1][i];
    for (int r = 0; r < 2; r++) { mean[r] = offsets ? mean[r] / C : 0; float v = 0; for (int i = 0; i < 256; i++) v += c[i] * (w[r][i] - mean[r]) * (w[r][i] - mean[r]); dev[r] = std::max(sqrtf(v / C), 1e-8f); }
    Fit best = {}, start = {}; float least = INFINITY, first = INFINITY; alignas(64) float p[2][K];
    const auto once = [&](const Fit &f, Fit &next) {                              // error of f, and the least-squares fit for its choice of pairs
        points(B, f, p); float e = 0, sb[2] = {}, sbb[2] = {}, swb[2] = {};
        for (int i = 0; i < 256; i++) { const int k = nearest(p, w[0][i], w[1][i]); for (int r = 0; r < 2; r++) { const float b = B.b[r][k], x = w[r][i], d = x - p[r][k]; e += c[i] * d * d; sb[r] += c[i] * b; sbb[r] += c[i] * b * b; swb[r] += c[i] * x * b; } }
        for (int r = 0; r < 2; r++) { if (!offsets) { next.s[r] = sbb[r] > 0 && swb[r] > 0 ? swb[r] / sbb[r] : f.s[r]; next.t[r] = 0; continue; } const float v = C * sbb[r] - sb[r] * sb[r]; next.s[r] = v > 0 ? (C * swb[r] - sb[r] * mean[r] * C) / v : f.s[r]; if (!(next.s[r] > 0)) next.s[r] = f.s[r]; next.t[r] = mean[r] - next.s[r] * sb[r] / C; }
        if (e < least) least = e, best = f;
        return e;
    };
    for (float g : {.86f, 1.f, 1.16f}) { Fit f, n; for (int r = 0; r < 2; r++) f.s[r] = g * dev[r], f.t[r] = mean[r]; const float e = once(f, n); if (e < first) first = e, start = n; }
    for (int step = 0; step < 3; step++) { Fit n; once(start, n); start = n; }
    { Fit n; once(start, n); }
    return best;
}
// What the format can store: FP16 scales per unit of the tables, offsets in steps of 1/16 of that unit.
static void storable(Fit &f, uint16_t scale[2], uint16_t offset[2]) {
    for (int r = 0; r < 2; r++) {
        scale[r] = _cvtss_sh(std::max(f.s[r] / UNIT, 1e-7f), 0); const float s = _cvtsh_ss(scale[r]), o = std::min(-1.f, std::max(-127.f, roundf((f.t[r] / s - MIDDLE) * 16) / 16)); offset[r] = _cvtss_sh(o, 0);
        f.s[r] = s; f.t[r] = o * s;                                               // value = s * table entry + t
    }
}
struct Path { float cost; int from, q; };
// W[N][ld]: the 256 columns of the group come first in each row and are changed to the rounded values. Rows n and n + apart make a pair, n / apart even.
// U[256][256]: this group's part of U, or 0 for plain rounding. tables[2][64]: the two tables. index[N / 2][256], scale[N / 2][2], offset[N / 2][2]: the result
// (FP16). E[N][256]: the z_i. keep: how many choices are followed side by side. Returns the error of the group.
extern "C" double pairs(float *W, long N, long ld, const float *U, const uint8_t *tables, long apart, int keep, uint8_t *index, uint16_t *scale, uint16_t *offset, float *E, int threads, int offsets, int tries, int refits) {
    Pairs units, raw; for (int r = 0; r < 2; r++) for (int i = 0; i < K; i++) raw.b[r][i] = tables[r * K + i], units.b[r][i] = (tables[r * K + i] - (float)MIDDLE) / UNIT;
    alignas(64) float c[256], inv[256]; for (int i = 0; i < 256; i++) inv[i] = U ? 1 / U[257 * i] : 1, c[i] = inv[i] * inv[i];
    keep = U ? std::max(1, std::min(keep, (int)MOST)) : 1; const long all = N / 2; std::atomic<long> next{0}; std::vector<double> total(threads);
    const auto work = [&](int t) {
        struct alignas(64) State { float w[2][256]; }; std::vector<State> store(2 * MOST + 1); alignas(64) float p[2][K]; Path cand[2 * MOST]; std::vector<uint8_t> q(256 * MOST), from(256 * MOST); float costs[MOST], fresh[MOST]; double sum = 0;
        // the pairs for the rows in store[0] with fit f, following `keep` choices; returns the error
        const auto search = [&](const Fit &f, int keep, uint8_t *path) {
            State *now = store.data() + 1, *then = now + MOST; now[0] = store[0]; points(raw, f, p); int have = 1; costs[0] = 0;
            for (int i = 0; i < 256; i++) {
                int many = 0;
                for (int m = 0; m < have; m++) { int id[2]; float e[2]; nearest_two(p, now[m].w[0][i], now[m].w[1][i], id, e); cand[many++] = {costs[m] + e[0] * c[i], m, id[0]}; if (keep > 1) cand[many++] = {costs[m] + e[1] * c[i], m, id[1]}; }
                const int want = std::min(many, keep); if (many > want) std::nth_element(cand, cand + want, cand + many, [](const Path &x, const Path &y) { return x.cost < y.cost; });
                for (int m = 0; m < want; m++) {
                    const Path &z = cand[m]; q[i * MOST + m] = z.q; from[i * MOST + m] = z.from; fresh[m] = z.cost;
                    if (U) for (int r = 0; r < 2; r++) {
                        const float *s = now[z.from].w[r]; float *o = then[m].w[r]; const __m512 Z = _mm512_set1_ps((s[i] - p[r][z.q]) * inv[i]);
                        for (int j = i & ~15; j < 256; j += 16) _mm512_store_ps(o + j, _mm512_fnmadd_ps(Z, _mm512_loadu_ps(U + 256 * i + j), _mm512_load_ps(s + j)));
                    }
                }
                if (U) std::swap(now, then);
                have = want; memcpy(costs, fresh, sizeof costs);
            }
            int m = 0; for (int j = 1; j < have; j++) if (costs[j] < costs[m]) m = j;
            const float least = costs[m]; for (int i = 255; i >= 0; i--) path[i] = q[i * MOST + m], m = from[i * MOST + m];
            return least;
        };
        // least squares for scales and offsets when the pairs are given: x -> U^-T x turns the error into a plain sum of squares
        const auto white = [&](float *x) { for (int i = 0; i < 256; i++) { x[i] *= inv[i]; const __m512 Z = _mm512_set1_ps(x[i]); const float keep_ = x[i]; for (int j = i & ~15; j < 256; j += 16) _mm512_store_ps(x + j, _mm512_fnmadd_ps(Z, _mm512_loadu_ps(U + 256 * i + j), _mm512_load_ps(x + j))); x[i] = keep_; } };
        const auto dot = [](const float *x, const float *y) { __m512 v = _mm512_setzero_ps(); for (int i = 0; i < 256; i += 16) v = _mm512_fmadd_ps(_mm512_load_ps(x + i), _mm512_load_ps(y + i), v); return _mm512_reduce_add_ps(v); };
        alignas(64) float one[256]; if (U) { for (float &x : one) x = 1; white(one); }
        const auto refit = [&](const uint8_t *path, Fit f) {
            for (int r = 0; r < 2; r++) {
                alignas(64) float b[256], w[256]; for (int i = 0; i < 256; i++) b[i] = raw.b[r][path[i]]; memcpy(w, store[0].w[r], 1024); white(b); white(w); const float bb = dot(b, b), wb = dot(w, b), b1 = dot(b, one), w1 = dot(w, one), oo = dot(one, one);
                if (offsets) { const float v = bb * oo - b1 * b1; if (v > 0) f.s[r] = (wb * oo - w1 * b1) / v, f.t[r] = (w1 - f.s[r] * b1) / oo; }
                else { const float m = MIDDLE, B = bb - 2 * m * b1 + m * m * oo, A = wb - m * w1; if (A > 0) f.s[r] = A / B, f.t[r] = -m * f.s[r]; }
            }
            return f;
        };
        for (long a; (a = next.fetch_add(16)) < all;) for (long x = a; x < std::min(all, a + 16); x++) {
            const long n0 = x / apart * 2 * apart + x % apart, n[2] = {n0, n0 + apart}; for (int r = 0; r < 2; r++) memcpy(store[0].w[r], W + n[r] * ld, 1024);
            const Fit first = fit(units, store[0].w, c, offsets); Fit f = first, best_fit; uint16_t sc[2], of[2]; uint8_t path[256], *const best = index + x * 256; float least = INFINITY;
            const auto attempt = [&](Fit g, int keep) { if (!offsets) for (int r = 0; r < 2; r++) g.t[r] = 0; storable(g, sc, of); const float e = search(g, keep, path); if (e < least) least = e, best_fit = g, memcpy(best, path, 256), memcpy(scale + 2 * x, sc, 4), memcpy(offset + 2 * x, of, 4); return e; };
            if (tries > 1 && U) { for (int i = 0; i < tries; i++) { Fit g = first; const float z = 1 + .04f * i; for (int r = 0; r < 2; r++) g.s[r] *= z, g.t[r] = offsets ? g.t[r] : 0; attempt(g, std::min(keep, 2)); } f = best_fit; for (int r = 0; r < 2; r++) f.s[r] *= UNIT, f.t[r] += MIDDLE * f.s[r] / UNIT; }
            for (int i = 0; i <= refits; i++) { if (i) { f = refit(best, best_fit); for (int r = 0; r < 2; r++) f.s[r] *= UNIT, f.t[r] += MIDDLE * f.s[r] / UNIT; } attempt(f, keep); if (!U) break; }
            points(raw, best_fit, p); alignas(64) float w[2][256]; memcpy(w, store[0].w, sizeof w);
            for (int i = 0; i < 256; i++) for (int r = 0; r < 2; r++) {           // once more along the best path
                const float v = p[r][best[i]], z = (w[r][i] - v) * inv[i]; W[n[r] * ld + i] = v; sum += (double)z * z; if (!U) continue;
                E[n[r] * 256 + i] = z; const __m512 Z = _mm512_set1_ps(z); for (int j = i & ~15; j < 256; j += 16) _mm512_store_ps(w[r] + j, _mm512_fnmadd_ps(Z, _mm512_loadu_ps(U + 256 * i + j), _mm512_load_ps(w[r] + j)));
            }
        }
        total[t] = sum;
    };
    std::vector<std::thread> t; for (int i = 0; i < threads; i++) t.emplace_back(work, i);
    for (auto &x : t) x.join();
    double s = 0; for (double x : total) s += x;
    return s;
}
