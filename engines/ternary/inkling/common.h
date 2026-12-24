// Small things that all parts of the engine use: memory, threads, vector functions.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#ifdef MODEL_LAYOUT                                                              // the sizes of another model
#include MODEL_LAYOUT
#else
#include "layout.h"
#endif
#include "../src/same.h"
#include "../src/system.h"
#include "../src/tiles.h"
#define AI static inline __attribute__((always_inline))
#define BAR __asm__ volatile("" ::: "memory")                                    // GCC moves vector code across tile instructions

#ifndef THREADS
#define THREADS 4
#endif
enum { T = THREADS };                                                             // of the pool, one for each processor core
[[noreturn]] static void die(const char *s) { fprintf(stderr, "inkling: %s\n", s); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void *big(size_t n) {                                                      // zeroed, on huge pages, taken when first touched
    const size_t P = 2 << 20; n = (n + P - 1) / P * P; char *p = (char *)mmap(0, n + P, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) die("out of memory"); p = (char *)(((uintptr_t)p + P - 1) / P * P); system_::large_pages(p, n); return p;
}
// Arrays that need no huge page of their own, one after the other.
struct Arena {
    char *p = 0; size_t left = 0;
    template <class X> X *take(size_t n) { n = (n * sizeof(X) + 63) / 64 * 64 + 64; if (n > left) { left = std::max(n, (size_t)64 << 20); p = (char *)big(left); } X *x = (X *)p; p += n, left -= n; return x; }
};

// ---- threads: all run the same function and meet at barriers
struct Pool {
    std::vector<std::thread> th; alignas(64) std::atomic<uint32_t> seq{0}; alignas(64) std::atomic<int> left{0}; alignas(64) std::atomic<uint32_t> in{0}, epoch{0};
    void (*job)(void *, int) = 0; void *ctx = 0;
    void start() {
        const std::vector<int> processors = system_::processors(); for (int t = 0; t < T; t++) th.emplace_back([this, t, own = processors[t % processors.size()]] {
            system_::stay_on(own); if (!tiles_on()) die("the kernel does not grant AMX");
            for (uint32_t seen = 0;; seen++) {
                while (seq.load(std::memory_order_acquire) == seen) system_::sleep_while(seq, seen);
                job(ctx, t); if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) system_::wake(left, 1);
            }
        });
    }
    void run(void (*f)(void *, int), void *c) {
        job = f; ctx = c; left.store(T, std::memory_order_relaxed); seq.fetch_add(1, std::memory_order_release); system_::wake(seq, T);
        for (int v; (v = left.load(std::memory_order_acquire));) system_::sleep_while(left, v);
    }
    template <class F> void barrier(F &&last) {                                   // the last thread to arrive runs last() before the others go on
        const uint32_t e = epoch.load(std::memory_order_relaxed);
        if (in.fetch_add(1, std::memory_order_acq_rel) + 1 == T) { last(); in.store(0, std::memory_order_relaxed); epoch.store(e + 1, std::memory_order_release); return; }
        for (int i = 0; epoch.load(std::memory_order_acquire) == e; i++) if (i > 32) _mm_pause();
    }
    void barrier() { barrier([] {}); }
};
// Pieces of work: every thread starts with its own quarter and then helps the others.
struct Shares { struct { alignas(64) std::atomic<int> next; } at[T]; void open() { for (auto &x : at) x.next.store(0, std::memory_order_relaxed); } };
template <class F> AI void share(Shares &S, int t, int count, F &&f) { for (int k = 0; k < T; k++) { const int u = (t + k) % T, a = count * u / T, z = count * (u + 1) / T; for (int c; (c = a + S.at[u].next.fetch_add(1, std::memory_order_relaxed)) < z;) f(c); } }

// ---- vectors
AI __m512 exp512(__m512 x) {                                                      // relative error below 2e-7 on [-87, 88]
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)), _mm512_set1_ps(88.f)); const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), 8);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x); r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r); __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, n);
}
AI __m512 power2(__m512 y) {                                                      // 2^y, relative error below 8e-5
    const __m512 n = _mm512_roundscale_ps(y, 8), f = _mm512_sub_ps(y, n); __m512 p = _mm512_set1_ps(0.055170949548482895f);
    for (float c : {0.2426096349954605f, 0.6932609677314758f, 0.9999281764030457f}) p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, n);
}
AI float two_to(float x) { return x < -120 ? 0 : same::exp2(x); }                 // 2^x for x < 120, the same bits with every C library
AI __m512 tanh512(__m512 x) { const __m512 one = _mm512_set1_ps(1), e = exp512(_mm512_add_ps(x, x)); return _mm512_div_ps(_mm512_sub_ps(e, one), _mm512_add_ps(e, one)); }      // absolute error below 1e-6
AI __m512 sigmoid512(__m512 x) { const __m512 one = _mm512_set1_ps(1); return _mm512_div_ps(one, _mm512_add_ps(one, exp512(_mm512_sub_ps(_mm512_setzero_ps(), x)))); }
AI __m512 half16(const void *p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)p)); }
AI __m512i bf16(const float *x) { return (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + 16), _mm512_loadu_ps(x)); }
AI float squares(const float *x, int n) { __m512 s = _mm512_setzero_ps(); for (int i = 0; i < n; i += 16) { const __m512 v = _mm512_loadu_ps(x + i); s = _mm512_fmadd_ps(v, v, s); } return _mm512_reduce_add_ps(s); }
AI float dot(const float *x, const float *y, int n) { __m512 a = _mm512_setzero_ps(), b = a; for (int i = 0; i < n; i += 32) a = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i), a), b = _mm512_fmadd_ps(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16), b); return _mm512_reduce_add_ps(_mm512_add_ps(a, b)); }
static void rms(const float *x, float *y, int n, const float *w = 0) {            // y = w x / root mean square of x
    const __m512 k = _mm512_set1_ps(1 / sqrtf(squares(x, n) / n + 1e-6f)); if (w) for (int i = 0; i < n; i += 16) _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), k), _mm512_loadu_ps(w + i)));
    else for (int i = 0; i < n; i += 16) _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), k));
}
static void clip(float *x, int n, float most, float gain = 1) { const float k = gain * std::min(1.f, most / (sqrtf(squares(x, n)) + 1e-6f)); if (k != 1) for (int i = 0; i < n; i += 16) _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), _mm512_set1_ps(k))); }
// x times signs, then the normalised Walsh-Hadamard transform of every `block` values (128 or 256).
static void hadamard(const float *x, const float *signs, float *y, int n, int block) {
    const __m512 k = _mm512_set1_ps(1 / sqrtf(block)); const int B = block / 16;
    for (int b = 0; b < n; b += block) {
        __m512 v[16]; for (int i = 0; i < B; i++) {
            __m512 a = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + b + 16 * i), _mm512_loadu_ps(signs + b + 16 * i)), k), s;
            s = _mm512_permute_ps(a, 0xB1); a = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xAAAA, s, a); s = _mm512_permute_ps(a, 0x4E); a = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xCCCC, s, a);
            s = _mm512_shuffle_f32x4(a, a, 0xB1); a = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xF0F0, s, a); s = _mm512_shuffle_f32x4(a, a, 0x4E); v[i] = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xFF00, s, a);
        }
        for (int step = 1; step < B; step *= 2) for (int i = 0; i < B; i += 2 * step) for (int j = i; j < i + step; j++) { const __m512 a = v[j], c = v[j + step]; v[j] = _mm512_add_ps(a, c), v[j + step] = _mm512_sub_ps(a, c); }
        for (int i = 0; i < B; i++) _mm512_storeu_ps(y + b + 16 * i, v[i]);
    }
}
