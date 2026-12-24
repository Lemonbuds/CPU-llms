// Rounds a float matrix to 16 even levels, 4 bits a weight, with error feedback and several choices followed side by side, as pairs.cpp does for pairs of values.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <thread>
#include <vector>
enum { TOP = 15, MOST = 32 };
struct Fit { float s, o; };                                                        // value = (c + o) * s, c = 0 .. TOP
static void storable(Fit &f, uint16_t &s, uint16_t &o) { s = _cvtss_sh(std::max(f.s, 1e-7f), 0); f.s = _cvtsh_ss(s); o = _cvtss_sh(std::min(-1 / 256.f, std::max(-15.f, roundf(f.o * 256) / 256)), 0); f.o = _cvtsh_ss(o); }
static Fit fit(const float *w, const float *c) {                                   // least squares with weights c from several starting ranges
    float lo = 0, hi = 0, C = 0, sw = 0; for (int i = 0; i < 256; i++) lo = std::min(lo, w[i]), hi = std::max(hi, w[i]), C += c[i], sw += c[i] * w[i];
    const float u = (hi - lo) / TOP; Fit best = {std::max(u, 1e-7f), lo / std::max(u, 1e-7f)}; float least = INFINITY; if (!(u > 0)) return best;
    for (int x = 0; x < 4; x++) for (int y = 0; y < 4; y++) {
        float t = lo + .5f * u * x, r = (hi - .5f * u * y - t) / TOP;
        for (int step = 0; step < 5 && r > 0; step++) {
            float e = 0, k1 = 0, k2 = 0, kw = 0; for (int i = 0; i < 256; i++) { const float k = std::min<float>(TOP, std::max(0.f, nearbyintf((w[i] - t) / r))), d = w[i] - t - k * r; e += c[i] * d * d; k1 += c[i] * k; k2 += c[i] * k * k; kw += c[i] * k * w[i]; }
            if (e < least) least = e, best = {r, t / r};
            const float v = C * k2 - k1 * k1; if (v <= 0) break;
            r = (C * kw - k1 * sw) / v; t = (sw - r * k1) / C;
        }
    }
    return best;
}
struct Path { float cost; int from, q; };
// W[N][ld]: the group's columns first, changed to the rounded values. code[N][256], scale[N], offset[N] (FP16): the result. The rest as in pairs4.cpp
extern "C" double singles(float *W, long N, long ld, const float *U, int keep, uint8_t *code, uint16_t *scale, uint16_t *offset, float *E, int threads, int refits) {
    alignas(64) float c[256], inv[256]; for (int i = 0; i < 256; i++) inv[i] = 1 / U[257 * i], c[i] = inv[i] * inv[i];
    keep = std::max(1, std::min(keep, (int)MOST)); std::atomic<long> next{0}; std::vector<double> total(threads);
    const auto work = [&](int t) {
        struct alignas(64) State { float w[256]; }; std::vector<State> store(2 * MOST + 1); Path cand[2 * MOST]; std::vector<uint8_t> q(256 * MOST), from(256 * MOST); float costs[MOST], fresh[MOST]; double sum = 0;
        const auto step = [&](const float *s, float z, int i, float *o) { const __m512 Z = _mm512_set1_ps(z); for (int j = i & ~15; j < 256; j += 16) _mm512_store_ps(o + j, _mm512_fnmadd_ps(Z, _mm512_loadu_ps(U + 256 * i + j), _mm512_load_ps(s + j))); };
        const auto search = [&](const Fit &f, uint8_t *path) {
            State *now = store.data() + 1, *then = now + MOST; now[0] = store[0]; int have = 1; costs[0] = 0;
            for (int i = 0; i < 256; i++) {
                int many = 0; const float r = 1 / f.s;
                for (int m = 0; m < have; m++) {
                    const float x = now[m].w[i] * r - f.o; const int a = std::min<int>(TOP, std::max(0, (int)nearbyintf(x))), b = std::min<int>(TOP, std::max(0, x > a ? a + 1 : a - 1)); const float k = f.s * f.s * c[i];
                    cand[many++] = {costs[m] + (x - a) * (x - a) * k, m, a}; if (keep > 1 && b != a) cand[many++] = {costs[m] + (x - b) * (x - b) * k, m, b};
                }
                const int want = std::min(many, keep); if (many > want) std::nth_element(cand, cand + want, cand + many, [](const Path &x, const Path &y) { return x.cost < y.cost; });
                for (int m = 0; m < want; m++) { const Path &z = cand[m]; q[i * MOST + m] = z.q; from[i * MOST + m] = z.from; fresh[m] = z.cost; step(now[z.from].w, (now[z.from].w[i] - (z.q + f.o) * f.s) * inv[i], i, then[m].w); }
                std::swap(now, then); have = want; memcpy(costs, fresh, sizeof costs);
            }
            int m = 0; for (int j = 1; j < have; j++) if (costs[j] < costs[m]) m = j;
            const float least = costs[m]; for (int i = 255; i >= 0; i--) path[i] = q[i * MOST + m], m = from[i * MOST + m];
            return least;
        };
        const auto white = [&](float *x) { for (int i = 0; i < 256; i++) { const float z = x[i] * inv[i]; step(x, z, i, x); x[i] = z; } };
        const auto dot = [](const float *x, const float *y) { __m512 v = _mm512_setzero_ps(); for (int i = 0; i < 256; i += 16) v = _mm512_fmadd_ps(_mm512_load_ps(x + i), _mm512_load_ps(y + i), v); return _mm512_reduce_add_ps(v); };
        alignas(64) float one[256]; for (float &x : one) x = 1; white(one); const float oo = dot(one, one);
        for (long a; (a = next.fetch_add(16)) < N;) for (long n = a; n < std::min(N, a + 16); n++) {
            memcpy(store[0].w, W + n * ld, 1024); Fit f = fit(store[0].w, c), best = f; float least = INFINITY; uint8_t path[256], *const mine = code + n * 256; uint16_t s, o;
            for (int i = 0; i <= refits; i++) {
                if (i) { alignas(64) float b[256], w[256]; for (int j = 0; j < 256; j++) b[j] = mine[j]; memcpy(w, store[0].w, 1024); white(b); white(w); const float bb = dot(b, b), wb = dot(w, b), b1 = dot(b, one), w1 = dot(w, one), v = bb * oo - b1 * b1; if (!(v > 0)) break; const float k = (wb * oo - w1 * b1) / v; if (!(k > 0)) break; f = {k, (w1 - k * b1) / oo / k}; }
                storable(f, s, o); const float e = search(f, path); if (e < least) least = e, best = f, memcpy(mine, path, 256), scale[n] = s, offset[n] = o; else break;
            }
            alignas(64) float w[256]; memcpy(w, store[0].w, 1024);
            for (int i = 0; i < 256; i++) { const float v = (mine[i] + best.o) * best.s, z = (w[i] - v) * inv[i]; W[n * ld + i] = v; E[n * 256 + i] = z; sum += (double)z * z; step(w, z, i, w); }
        }
        total[t] = sum;
    };
    std::vector<std::thread> t; for (int i = 0; i < threads; i++) t.emplace_back(work, i);
    for (auto &x : t) x.join();
    double s = 0; for (double x : total) s += x;
    return s;
}
