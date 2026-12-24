// The memory of a DeltaNet layer: 48 matrices of 128 x 128, three for each of the 16 keys of a position.
//
// A position first lets a matrix S fade, then corrects what S answers to its key k towards its value v, and then asks S with its query q:
//     S = c S,  d = b (v - S'k),  S = S + k d',  answer = S'q
// A pass that reads a text asks S only once, with all keys and queries of up to ROOM positions, and works out what the positions do to each other from the
// products of their keys and queries, which are small. What the positions add to S is kept as k and d, and the next block adds it on its way through S.
//
// A pass that writes goes from position to position (walk). Its first position is certain and changes S; the others are guesses, so they change a copy, and the
// next pass brings those that were right into S in the same order. So every number of S is rounded in the same way with and without guesses.
#pragma once
#include "../inkling/common.h"

#ifdef __AVX512F__
enum { WIDE_REGISTERS = 1 };
#else
enum { WIDE_REGISTERS = 0 };
#endif
struct Delta {
    enum { ROOM = 16 };
    float *s[VALUES], *k = 0, *d = 0, *c = 0; int first = 0, waiting = 0;          // s: matrices [SIZE of a key][SIZE of a value]; the last block of positions, of which [first, waiting) are not in s yet: k [ROOM][KEYS][SIZE], d [ROOM][VALUES][SIZE], c [ROOM][VALUES]
    void make(Arena &a) { float *all = (float *)big((size_t)VALUES * SIZE * SIZE * 4); for (float *&x : s) x = all, all += SIZE * SIZE; k = a.take<float>(ROOM * KEYS * SIZE); d = a.take<float>(ROOM * VALUES * SIZE); c = a.take<float>(ROOM * VALUES); }
    void clear() { first = waiting = 0; for (float *x : s) memset(x, 0, SIZE * SIZE * 4); }
};
// to(n)[at ...] = keep to(n)[at ...] + the sum over p < terms of f(n, p) from(p)[at ...], N rows of J registers. The terms come in order, so N and J change no number.
template <int N, int J, class To, class F, class From> AI void gather(int at, int terms, const To &to, const F &f, const From &from, float keep) {
    __m512 v[N][J]; const __m512 k = _mm512_set1_ps(keep);
#pragma GCC unroll 8
    for (int n = 0; n < N; n++)
#pragma GCC unroll 8
        for (int j = 0; j < J; j++) v[n][j] = keep == 1 ? _mm512_loadu_ps(to(n) + at + 16 * j) : _mm512_mul_ps(_mm512_loadu_ps(to(n) + at + 16 * j), k);
    for (int p = 0; p < terms; p++) {
        __m512 w[J]; const float *x = from(p) + at;
#pragma GCC unroll 8
        for (int j = 0; j < J; j++) w[j] = _mm512_loadu_ps(x + 16 * j);
#pragma GCC unroll 8
        for (int n = 0; n < N; n++) {
            const __m512 g = _mm512_set1_ps(f(n, p));
#pragma GCC unroll 8
            for (int j = 0; j < J; j++) v[n][j] = _mm512_fmadd_ps(g, w[j], v[n][j]);
        }
    }
#pragma GCC unroll 8
    for (int n = 0; n < N; n++)
#pragma GCC unroll 8
        for (int j = 0; j < J; j++) _mm512_storeu_ps(to(n) + at + 16 * j, v[n][j]);
}
template <int N, class To, class F, class From> AI void gather_rows(int terms, const To &to, const F &f, const From &from, float keep) {
    enum { V = SIZE / 16, J = WIDE_REGISTERS ? 3 : 1, REST = V % J }; int j = 0; for (; j + J <= V; j += J) gather<N, J>(16 * j, terms, to, f, from, keep); if constexpr (REST != 0) gather<N, REST>(16 * j, terms, to, f, from, keep);
}
// S = keep S + the sum over j < m of a[j] d[j]', then y[i] = S'x[i] for i < count. All rows have SIZE numbers.
static void through(float *S, float keep, const float *a, const float *const *d, int m, const float *const *x, int count, float *const *y) {
    enum { ROWS = 8, N = WIDE_REGISTERS ? 8 : 4 }; for (int i = 0; i < count; i++) memset(y[i], 0, SIZE * 4);
    for (int r0 = 0; r0 < SIZE; r0 += ROWS) {
        float *s = S + r0 * SIZE; for (int r = 0; r < ROWS; r += 2) _mm_prefetch((const char *)(s + (ROWS + r) * SIZE), _MM_HINT_T0);
        if (m) for (int r = 0; r < ROWS; r += N) gather_rows<N>(m, [&](int n) { return s + (r + n) * SIZE; }, [&](int n, int p) { return a[p * SIZE + r0 + r + n]; }, [&](int p) { return d[p]; }, keep);
        const auto row = [&](int p) { return s + p * SIZE; }; int i = 0; for (; i + N <= count; i += N) gather_rows<N>(ROWS, [&](int n) { return y[i + n]; }, [&](int n, int p) { return x[i + n][r0 + p]; }, row, 1);
        for (; i < count; i++) gather_rows<1>(ROWS, [&](int) { return y[i]; }, [&](int, int p) { return x[i][r0 + p]; }, row, 1);
    }
}
AI void add(float *y, const float *x, float f) { const __m512 k = _mm512_set1_ps(f); for (int j = 0; j < SIZE; j += 16) _mm512_storeu_ps(y + j, _mm512_fmadd_ps(_mm512_loadu_ps(x + j), k, _mm512_loadu_ps(y + j))); }
// Brings what waits into the three matrices of key g, then asks them with the keys and queries of the next n positions (n = 0: nothing). k, q: of length one,
// q divided by the root of SIZE. fade, trust: c and b of the equations, [n][3]. v and out: [n][3], rows of SIZE.
static void step(Delta &D, int first, int waiting, int g, int n, const float (*q)[SIZE], const float (*k)[SIZE], const float *const (*v)[3], const float (*fade)[3], const float (*trust)[3], float *const (*out)[3]) {
    enum { R = Delta::ROOM }; alignas(64) float a[R][SIZE], ask[2 * R][SIZE], kk[R][R], kq[R][R]; const float *x[2 * R], *d[R]; float *y[2 * R]; for (int i = 0; i < n; i++) x[i] = k[i], x[n + i] = q[i], y[i] = ask[i], y[n + i] = ask[n + i];
    for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) kk[i][j] = dot(k[i], k[j], SIZE), kq[i][j] = dot(q[i], k[j], SIZE);
    for (int h = 0; h < 3; h++) {
        const int e = 16 * h + g; float keep = 1; const int m = waiting - first; for (int p = m - 1; p >= 0; p--) { const int j = first + p; for (int i = 0; i < SIZE; i += 16) _mm512_store_ps(a[p] + i, _mm512_mul_ps(_mm512_loadu_ps(D.k + (size_t)(j * KEYS + g) * SIZE + i), _mm512_set1_ps(keep))); keep *= D.c[j * VALUES + e]; d[p] = D.d + (size_t)(j * VALUES + e) * SIZE; }
        if (m || n) through(D.s[e], keep, a[0], d, m, x, 2 * n, y);
        for (int i = 0; i < n; i++) {
            float *z = D.d + (size_t)(i * VALUES + e) * SIZE, *o = out[i][h], whole = 1; D.c[i * VALUES + e] = fade[i][h]; alignas(64) float seen[SIZE] = {}, told[SIZE] = {};
            for (int j = i - 1; j >= 0; j--) { whole *= fade[j + 1][h]; const float *w = D.d + (size_t)(j * VALUES + e) * SIZE; add(seen, w, whole * kk[i][j]), add(told, w, whole * kq[i][j]); } whole *= fade[0][h];          // whole: how much of what position j added is left
            const __m512 f = _mm512_set1_ps(whole), b = _mm512_set1_ps(trust[i][h]), s = _mm512_set1_ps(kq[i][i]);
            for (int c = 0; c < SIZE; c += 16) { const __m512 u = _mm512_mul_ps(b, _mm512_sub_ps(_mm512_loadu_ps(v[i][h] + c), _mm512_fmadd_ps(_mm512_load_ps(ask[i] + c), f, _mm512_load_ps(seen + c)))); _mm512_storeu_ps(z + c, u); _mm512_storeu_ps(o + c, _mm512_fmadd_ps(u, s, _mm512_fmadd_ps(_mm512_load_ps(ask[n + i] + c), f, _mm512_load_ps(told + c)))); }
        }
    }
    for (int i = 0; i < n; i++) memcpy(D.k + (size_t)(i * KEYS + g) * SIZE, k[i], SIZE * 4);
}

// What step() changes of a key, in a copy (Stages): nothing else changes until keep_copy() puts it into its place.
struct Copied {
    Delta work; float *own[3]; void make() { Arena a; work.k = (float *)big((size_t)Delta::ROOM * KEYS * SIZE * 4), work.d = (float *)big((size_t)Delta::ROOM * VALUES * SIZE * 4), work.c = a.take<float>(Delta::ROOM * VALUES); float *all = (float *)big((size_t)3 * SIZE * SIZE * 4); for (float *&x : own) x = all, all += SIZE * SIZE; }
};
static void copy_rows(const Delta &from, Delta &to, int g, int first, int end) {
    for (int j = first; j < end; j++) { const size_t k = (size_t)(j * KEYS + g) * SIZE; memcpy(to.k + k, from.k + k, SIZE * 4); for (int h = 0; h < 3; h++) { const int e = j * VALUES + 16 * h + g; to.c[e] = from.c[e], memcpy(to.d + (size_t)e * SIZE, from.d + (size_t)e * SIZE, SIZE * 4); } }
}
static Delta &copy(const Delta &D, Copied &C, int g, int first, int waiting) { for (int h = 0; h < 3; h++) C.work.s[16 * h + g] = C.own[h], memcpy(C.own[h], D.s[16 * h + g], SIZE * SIZE * 4); copy_rows(D, C.work, g, first, waiting); return C.work; }
static void keep_copy(Delta &D, Copied &C, int g, int waiting) { for (int h = 0; h < 3; h++) std::swap(D.s[16 * h + g], C.own[h]); copy_rows(C.work, D, g, 0, waiting); }

// to = from after the positions p < m, one after the other: S = c S + k d'; then y[i] = S'x[i] for i < COUNT. to = 0: nobody needs the new S.
template <int COUNT> static void pass_over(const float *from, float *to, int m, const float *const *k, const float *const *d, const float *c, const float *const *x, float *const *y) {
    enum { V = SIZE / 16 }; __m512 s[COUNT][V]; for (auto &r : s) for (__m512 &v : r) v = _mm512_setzero_ps();
    for (int r = 0; r < SIZE; r++, from += SIZE) {
        __m512 v[V]; for (int j = 0; j < V; j++) v[j] = _mm512_load_ps(from + 16 * j); _mm_prefetch((const char *)(from + 16 * SIZE), _MM_HINT_T0); _mm_prefetch((const char *)(from + 16 * SIZE + 64), _MM_HINT_T0);
        for (int p = 0; p < m; p++) { const __m512 f = _mm512_set1_ps(k[p][r]), g = _mm512_set1_ps(c[p]); for (int j = 0; j < V; j++) v[j] = _mm512_fmadd_ps(f, _mm512_loadu_ps(d[p] + 16 * j), _mm512_mul_ps(v[j], g)); }
        if (to) for (int j = 0; j < V; j++) _mm512_store_ps(to + r * SIZE + 16 * j, v[j]);
        for (int i = 0; i < COUNT; i++) { const __m512 f = _mm512_set1_ps(x[i][r]); for (int j = 0; j < V; j++) s[i][j] = _mm512_fmadd_ps(f, v[j], s[i][j]); }
    }
    for (int i = 0; i < COUNT; i++) for (int j = 0; j < V; j++) _mm512_storeu_ps(y[i] + 16 * j, s[i][j]);
}
// What step does, position by position, for at most ROOM of them, of which only the first is certain. It changes nothing but `made`, which keep_walk puts into
// its place afterwards. S: the three matrices as they will be; k, d, c: as in Delta, for the new positions; copy: what the guesses change.
struct Walked { float *S[3], *copy; alignas(64) float k[Delta::ROOM][SIZE], d[Delta::ROOM][3][SIZE]; float c[Delta::ROOM][3]; void make() { copy = (float *)big((size_t)4 * SIZE * SIZE * 4); for (int h = 0; h < 3; h++) S[h] = copy + (h + 1) * SIZE * SIZE; } };
static void walk(const Delta &D, Walked &made, int g, int n, const float (*q)[SIZE], const float (*k)[SIZE], const float *const (*v)[3], const float (*fade)[3], const float (*trust)[3], float *const (*out)[3]) {
    enum { R = Delta::ROOM }; alignas(64) float seen[SIZE]; memcpy(made.k, k, (size_t)n * SIZE * 4);
    for (int h = 0; h < 3; h++) {
        const int e = 16 * h + g; const float *S = D.s[e], *ks[R], *ds[R]; float *to_S = made.S[h], c[R]; int m = 0; for (int p = D.first; p < D.waiting; p++, m++) ks[m] = D.k + (size_t)(p * KEYS + g) * SIZE, ds[m] = D.d + (size_t)(p * VALUES + e) * SIZE, c[m] = D.c[p * VALUES + e];
        { const float *x[1] = {k[0]}; float *y[1] = {seen}; pass_over<1>(S, m ? to_S : 0, m, ks, ds, c, x, y); if (m) S = to_S; }
        for (int i = 0; i < n; i++, S = i < 2 ? to_S : made.copy) {
            float *z = made.d[i][h]; const float f = made.c[i][h] = fade[i][h]; for (int j = 0; j < SIZE; j += 16) _mm512_storeu_ps(z + j, _mm512_mul_ps(_mm512_set1_ps(trust[i][h]), _mm512_fnmadd_ps(_mm512_set1_ps(f), _mm512_load_ps(seen + j), _mm512_loadu_ps(v[i][h] + j))));
            const float *key[1] = {k[i]}, *add[1] = {z}, *x[2] = {q[i], i + 1 < n ? k[i + 1] : 0}; float *to = i ? i + 1 < n ? made.copy : 0 : to_S, *y[2] = {out[i][h], seen}; if (i + 1 < n) pass_over<2>(S, to, 1, key, add, &f, x, y); else pass_over<1>(S, to, 1, key, add, &f, x, y);
        }
    }
}
static void keep_walk(Delta &D, Walked &made, int g, int n) {
    for (int h = 0; h < 3; h++) { const int e = 16 * h + g; std::swap(D.s[e], made.S[h]); for (int i = 0; i < n; i++) memcpy(D.d + (size_t)(i * VALUES + e) * SIZE, made.d[i][h], SIZE * 4), D.c[i * VALUES + e] = made.c[i][h]; }
    for (int i = 0; i < n; i++) memcpy(D.k + (size_t)(i * KEYS + g) * SIZE, made.k[i], SIZE * 4);
}
