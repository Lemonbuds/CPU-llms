/* Shared pieces of the x86 engine: memory, thread pool, ternary row and column kernels. AVX-512 F/BW/VL/VNNI/VBMI. */
#ifndef ENGINE_H
#define ENGINE_H
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <time.h>

#define INL static inline __attribute__((always_inline))

static inline double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

/* Zeroed memory on 2 MB pages where the kernel allows it. Never freed: a model lives as long as the process. */
static void *big_alloc(size_t n) {
    const size_t H = 2u << 20; n = (n + H - 1) & ~(H - 1);
    char *p = mmap(0, n + H, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    p = (char *)(((uintptr_t)p + H - 1) & ~(uintptr_t)(H - 1));
    madvise(p, n, MADV_HUGEPAGE);
    return p;
}

/* ------------------------------------------------------------------ thread pool: one job at a time
 * Workers are pinned to CPUs 1..n-1, spin between jobs and go to sleep after some 50 ms without one. The caller runs part
 * 0 and is not pinned, so threads it starts later (BLAS, torch) do not inherit a one-CPU mask. */
typedef void (*job_fn)(void *ctx, int tid, int nth);
typedef struct {
    int n; pthread_t id[64]; job_fn f; void *ctx; atomic_int stop;
    _Alignas(64) atomic_uint seq; atomic_int asleep; _Alignas(64) atomic_int left; _Alignas(64) atomic_int in; _Alignas(64) atomic_uint epoch;
} pool;
typedef struct { pool *p; int tid; } pool_arg;

static void pin(int cpu) { cpu_set_t c; CPU_ZERO(&c); CPU_SET(cpu, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c); }
static void *pool_main(void *v) {
    pool_arg a = *(pool_arg *)v; free(v); pin(a.tid);
    unsigned seen = 0;
    for (;;) {
        unsigned s; int spins = 0;
        while ((s = atomic_load_explicit(&a.p->seq, memory_order_acquire)) == seen) {
            _mm_pause();
            if (++spins > 1000000) { atomic_fetch_add(&a.p->asleep, 1); syscall(SYS_futex, &a.p->seq, FUTEX_WAIT_PRIVATE, seen, 0, 0, 0); atomic_fetch_sub(&a.p->asleep, 1); spins = 0; }
        }
        seen = s;
        if (atomic_load_explicit(&a.p->stop, memory_order_relaxed)) return 0;
        a.p->f(a.p->ctx, a.tid, a.p->n);
        atomic_fetch_sub_explicit(&a.p->left, 1, memory_order_acq_rel);
    }
}
static pool *pool_new(int n) {
    pool *p = aligned_alloc(64, (sizeof(pool) + 63) & ~(size_t)63); memset(p, 0, sizeof *p); p->n = n;
    for (int i = 1; i < n; i++) { pool_arg *a = malloc(sizeof *a); a->p = p; a->tid = i; pthread_create(&p->id[i], 0, pool_main, a); }
    return p;
}
static void pool_wake(pool *p) { atomic_fetch_add(&p->seq, 1); if (atomic_load(&p->asleep)) syscall(SYS_futex, &p->seq, FUTEX_WAKE_PRIVATE, 64, 0, 0, 0); }
static void pool_run(pool *p, job_fn f, void *ctx) {
    if (p->n > 1) { p->f = f; p->ctx = ctx; atomic_store_explicit(&p->left, p->n - 1, memory_order_relaxed); pool_wake(p); }
    f(ctx, 0, p->n);
    if (p->n > 1) while (atomic_load_explicit(&p->left, memory_order_acquire)) _mm_pause();
}
/* Inside a job: wait until every part has arrived. */
static __attribute__((unused)) void pool_barrier(pool *p) {
    unsigned e = atomic_load_explicit(&p->epoch, memory_order_relaxed);
    if (atomic_fetch_add_explicit(&p->in, 1, memory_order_acq_rel) + 1 == p->n) { atomic_store_explicit(&p->in, 0, memory_order_relaxed); atomic_store_explicit(&p->epoch, e + 1, memory_order_release); return; }
    for (int i = 0; atomic_load_explicit(&p->epoch, memory_order_acquire) == e; i++) if (i > 64) _mm_pause();
}
static __attribute__((unused)) void pool_free(pool *p) {
    atomic_store(&p->stop, 1); pool_wake(p);
    for (int i = 1; i < p->n; i++) pthread_join(p->id[i], 0);
    free(p);
}

/* ------------------------------------------------------------------ ternary records
 * A record holds 2560 weights along the direction that is read together (a row for q,k,v,o,gate,up; a column for down).
 *   TWO    2 bits per weight,   640 bytes: 64-byte block k, byte l, field p (bits 2p) is weight 256k + 64p + l, code w+1
 *   THREE  1.6 bits per weight, 512 bytes: 64-byte block k, byte l, base-3 digit p is weight 320k + 64p + l
 * A product returns sum (w+1) a - sum a, which is the exact integer dot product for |a| <= 127. */
enum { TWO = 0, THREE = 1 };
static uint8_t T81[128] __attribute__((aligned(64)));       /* v in 0..80 -> its four base-3 digits as 2-bit fields */
#define INV81 2014922929u                                   /* 81 * INV81 = 1 mod 2^32 */
static void ternary_init(void) {
    for (int u = 0; u < 128; u++) { int v = u < 81 ? u : 0; T81[u] = (uint8_t)((v % 3) | (v / 3 % 3) << 2 | (v / 9 % 3) << 4 | (v / 27 % 3) << 6); }
}
static int rec_bytes(int fmt, int n) { return fmt == TWO ? (n + 255) / 256 * 64 : (n + 319) / 320 * 64; }
static void rec_pack(int fmt, const int8_t *w, int stride, int n, uint8_t *out) {
    static const int p3[5] = {1, 3, 9, 27, 81}; int per = fmt == TWO ? 256 : 320, full = (n + per - 1) / per * per;
    memset(out, 0, rec_bytes(fmt, n));
    for (int j = 0; j < full; j++) {                        /* padding is weight 0, stored as code 1; its input is always 0 */
        int c = j < n ? w[(size_t)j * stride] + 1 : 1, p = j % per / 64;
        out[j / per * 64 + j % 64] += (uint8_t)(fmt == TWO ? c << (2 * p) : c * p3[p]);
    }
}

typedef struct { __m512i m0, m1, m2, m3, c81, lo, hi, inv; } tconst;
INL tconst tconsts(void) {
    return (tconst){_mm512_set1_epi8(3), _mm512_set1_epi8(12), _mm512_set1_epi8(48), _mm512_set1_epi8((char)192), _mm512_set1_epi8(81),
                    _mm512_load_si512(T81), _mm512_load_si512(T81 + 64), _mm512_set1_epi32((int)INV81)};
}
/* Base-3 byte b -> v (four 2-bit fields) and d = 81 * fifth digit. */
INL void dec3(__m512i b, const tconst *c, __m512i *v, __m512i *d) {
    __m512i u = _mm512_min_epu8(b, _mm512_sub_epi8(b, c->c81));
    u = _mm512_min_epu8(u, _mm512_sub_epi8(u, c->c81));
    *v = _mm512_permutex2var_epi8(c->lo, u, c->hi); *d = _mm512_sub_epi8(b, u);
}
#define LD(p) _mm512_loadu_si512((const void *)(p))
/* `far` is the software prefetch distance in bytes, 0 for none. The hardware prefetcher runs about 20 lines ahead, which
 * is too close once a line takes 10 or more cycles to use and memory answers in about 230 ns. */
INL int32_t dot_rec(int fmt, const uint8_t *w, const int8_t *a, int nb, int far, const tconst *c) {
    __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0, s4 = s0;
    for (int k = 0; k < nb; k++, w += 64, a += fmt == TWO ? 256 : 320) {
        if (far) _mm_prefetch((const char *)w + far, _MM_HINT_T0);
        __m512i v = LD(w), d = s0;
        if (fmt == THREE) dec3(v, c, &v, &d);
        s0 = _mm512_dpbusd_epi32(s0, _mm512_and_si512(v, c->m0), LD(a)); s1 = _mm512_dpbusd_epi32(s1, _mm512_and_si512(v, c->m1), LD(a + 64));
        s2 = _mm512_dpbusd_epi32(s2, _mm512_and_si512(v, c->m2), LD(a + 128)); s3 = _mm512_dpbusd_epi32(s3, _mm512_and_si512(v, c->m3), LD(a + 192));
        if (fmt == THREE) s4 = _mm512_dpbusd_epi32(s4, d, LD(a + 256));
    }
    s0 = _mm512_add_epi32(_mm512_add_epi32(s0, _mm512_srai_epi32(s1, 2)), _mm512_add_epi32(_mm512_srai_epi32(s2, 4), _mm512_srai_epi32(s3, 6)));
    if (fmt == THREE) s0 = _mm512_add_epi32(s0, _mm512_mullo_epi32(s4, c->inv));
    return _mm512_reduce_add_epi32(s0);
}

/* out[i] = row_i . a for rows r0..r1 of a dense block; `bytes` is the record size, `a` is padded to whole blocks. */
INL void rows_dense_(int fmt, const uint8_t *W, int bytes, int r0, int r1, const int8_t *a, int32_t sa, int32_t *out) {
    tconst c = tconsts();
    for (int r = r0; r < r1; r++) out[r] = dot_rec(fmt, W + (size_t)r * bytes, a, bytes / 64, fmt == TWO ? 1024 : 2048, &c) - sa;
}
static void rows_dense(int fmt, const uint8_t *W, int bytes, int r0, int r1, const int8_t *a, int32_t sa, int32_t *out) {
    if (fmt == TWO) { if (bytes == 640) rows_dense_(TWO, W, 640, r0, r1, a, sa, out); else rows_dense_(TWO, W, bytes, r0, r1, a, sa, out); }
    else { if (bytes == 512) rows_dense_(THREE, W, 512, r0, r1, a, sa, out); else rows_dense_(THREE, W, bytes, r0, r1, a, sa, out); }
}
/* Rows r0..r1 of A times a, and at once the rows of B whose A product is positive. Both matrices have 2560 columns. list gets
 * those rows, pa and pb their two products; returns how many. A row of B is prefetched when it is found and used `fifo`
 * finds later. */
INL int gated_rows_(int fmt, const uint8_t *A, const uint8_t *B, int bytes, int r0, int r1, int fifo, const int8_t *a, int32_t sa, int *list, int32_t *pa, int32_t *pb) {
    tconst c = tconsts(); int n = 0, done = 0;
    for (int r = r0; r < r1; r++) {
        int32_t s = dot_rec(fmt, A + (size_t)r * bytes, a, bytes / 64, fmt == TWO ? 1024 : 2048, &c) - sa;
        if (s <= 0) continue;
        const char *q = (const char *)B + (size_t)r * bytes; for (int k = 0; k < bytes; k += 64) _mm_prefetch(q + k, _MM_HINT_T0);
        list[n] = r; pa[n++] = s;
        if (n - done > fifo) { pb[done] = dot_rec(fmt, B + (size_t)list[done] * bytes, a, bytes / 64, 0, &c) - sa; done++; }
    }
    for (; done < n; done++) pb[done] = dot_rec(fmt, B + (size_t)list[done] * bytes, a, bytes / 64, 0, &c) - sa;
    return n;
}
static int gated_rows(int fmt, const uint8_t *A, const uint8_t *B, int r0, int r1, int fifo, const int8_t *a, int32_t sa, int *list, int32_t *pa, int32_t *pb) {
    return fmt == TWO ? gated_rows_(TWO, A, B, 640, r0, r1, fifo, a, sa, list, pa, pb) : gated_rows_(THREE, A, B, 512, r0, r1, fifo, a, sa, list, pa, pb);
}

/* acc += sum over columns list[i0..i1) of (w+1) * h[column]. acc is kept split by field and in the lane order of the
 * byte interleave; cols_finish undoes both. acc must hold 2560 int32 and start at zero. */
INL void cols_list_(int fmt, const uint8_t *W, const int *list, int i0, int i1, int ahead, const int8_t *h, int32_t *acc) {
    tconst c = tconsts(); const int bytes = fmt == TWO ? 640 : 512, fields = fmt == TWO ? 4 : 5;
    for (int i = i0; i < i1; i += 4) {
        const uint8_t *w[4]; uint8_t av[4];
        for (int q = 0; q < 4; q++) { int j = list[i + q < i1 ? i + q : i]; w[q] = W + (size_t)j * bytes; av[q] = i + q < i1 ? (uint8_t)h[j] : 0; }
        if (i + ahead + 3 < i1) for (int q = 0; q < 4; q++) { const char *z = (const char *)W + (size_t)list[i + ahead + q] * bytes; for (int k = 0; k < bytes; k += 64) _mm_prefetch(z + k, _MM_HINT_T0); }
        int32_t ai; memcpy(&ai, av, 4); __m512i A = _mm512_set1_epi32(ai);
        for (int k = 0; k < bytes; k += 64) {
            __m512i v[4], d[4];
            for (int q = 0; q < 4; q++) { v[q] = LD(w[q] + k); if (fmt == THREE) dec3(v[q], &c, &v[q], &d[q]); }
            __m512i *y = (__m512i *)(acc + (size_t)(k / 64) * (fields * 64));
            for (int part = 0; part < (fmt == TWO ? 1 : 2); part++) {
                __m512i *s = part ? d : v;
                __m512i a0 = _mm512_unpacklo_epi8(s[0], s[1]), a1 = _mm512_unpackhi_epi8(s[0], s[1]), b0 = _mm512_unpacklo_epi8(s[2], s[3]), b1 = _mm512_unpackhi_epi8(s[2], s[3]);
                __m512i r[4] = {_mm512_unpacklo_epi16(a0, b0), _mm512_unpackhi_epi16(a0, b0), _mm512_unpacklo_epi16(a1, b1), _mm512_unpackhi_epi16(a1, b1)};
                for (int z = 0; z < 4; z++) {
                    if (part) { y[16 + z] = _mm512_dpbusd_epi32(y[16 + z], r[z], A); continue; }
                    y[z] = _mm512_dpbusd_epi32(y[z], _mm512_and_si512(r[z], c.m0), A); y[4 + z] = _mm512_dpbusd_epi32(y[4 + z], _mm512_and_si512(r[z], c.m1), A);
                    y[8 + z] = _mm512_dpbusd_epi32(y[8 + z], _mm512_and_si512(r[z], c.m2), A); y[12 + z] = _mm512_dpbusd_epi32(y[12 + z], _mm512_and_si512(r[z], c.m3), A);
                }
            }
        }
    }
}
static void cols_list(int fmt, const uint8_t *W, const int *list, int i0, int i1, int ahead, const int8_t *h, int32_t *acc) {
    if (fmt == TWO) cols_list_(TWO, W, list, i0, i1, ahead, h, acc); else cols_list_(THREE, W, list, i0, i1, ahead, h, acc);
}
/* out[o0..o1) = decoded sum of the threads' accumulators minus the activation sum; o0 and o1 are multiples of 64. */
static void cols_finish(int fmt, int32_t *const *acc, int nth, int32_t sa, int o0, int o1, int32_t *out) {
    const int fields = fmt == TWO ? 4 : 5; const __m512i S = _mm512_set1_epi32(sa), inv = _mm512_set1_epi32((int)INV81);
    for (int o = o0; o < o1; o += 64) {
        __m512i r[4]; int f = o / 64 % fields;
        for (int z = 0; z < 4; z++) {
            r[z] = LD(acc[0] + o + 16 * z); for (int t = 1; t < nth; t++) r[z] = _mm512_add_epi32(r[z], LD(acc[t] + o + 16 * z));
            r[z] = _mm512_sub_epi32(f == 4 ? _mm512_mullo_epi32(r[z], inv) : _mm512_sra_epi32(r[z], _mm_cvtsi32_si128(2 * f)), S);
        }
        __m512i a = _mm512_shuffle_i32x4(r[0], r[1], 0x44), b = _mm512_shuffle_i32x4(r[2], r[3], 0x44), e = _mm512_shuffle_i32x4(r[0], r[1], 0xEE), g = _mm512_shuffle_i32x4(r[2], r[3], 0xEE);
        _mm512_storeu_si512(out + o, _mm512_shuffle_i32x4(a, b, 0x88)); _mm512_storeu_si512(out + o + 16, _mm512_shuffle_i32x4(a, b, 0xDD));
        _mm512_storeu_si512(out + o + 32, _mm512_shuffle_i32x4(e, g, 0x88)); _mm512_storeu_si512(out + o + 48, _mm512_shuffle_i32x4(e, g, 0xDD));
    }
}
#endif
