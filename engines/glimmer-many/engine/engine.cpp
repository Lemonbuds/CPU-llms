// Muse Glimmer 1.5 (INT4) and its DFlash-2 drafter on one x86 socket with AMX. C interface for glimmer.py; four threads.
//
// Target pass: up to 96 new positions (nodes) at once. Nodes may form a tree: each sees the committed context, its ancestors and itself.
// Weights stay in their coded form and are unpacked on the fly (codes.h, sweep.h). Attention runs on AMX: in BF16, and in 8 bits over a long context (far.h).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <linux/futex.h>
#include <map>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "sweep.h"
#include "far.h"

enum { D = 6656, F = 19968, HD = 128, QH = 32, VOCAB = 202048, T = 4, TOP = 64, BLOCK = 16, DL = 5, DRAFT_TOP = 16, RANK = 256, MASK_TOKEN = 201818,
       DG = D / 256, FG = F / 256, EMBED_ROW = D / 2 + 4 * DG, EMBED8_ROW = D + 64 };
static const int FEATURE_LAYER[DL] = {2, 14, 26, 38, 50};                        // the drafter reads the inputs of these layers
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
[[noreturn]] static void die(const char *what, const char *name = "") { fprintf(stderr, "engine: %s %s\n", what, name); exit(1); }

// ---- memory ------------------------------------------------------------------------------------------------------------------------
static void *huge(size_t n) {                                                     // zeroed, 2 MB pages where the kernel gives them, touched lazily
    const size_t H = 2u << 20; n = (n + H - 1) & ~(H - 1);
    char *p = (char *)mmap(0, n + H, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) die("mmap");
    p = (char *)(((uintptr_t)p + H - 1) & ~(uintptr_t)(H - 1)); madvise(p, n, MADV_HUGEPAGE); return p;
}
// Everything but the weights comes from one region, so that small arrays do not cost a huge page each. Pages are taken when first touched.
static char *arena = 0; static size_t arena_used = 0, arena_size = 0;
template <class X> static X *block(size_t n) {
    n = (n * sizeof(X) + 4095) & ~(size_t)4095; if (arena_used + n + 192 > arena_size) die("arena is full");
    X *p = (X *)(arena + arena_used); arena_used += n + 192; return p;             // 192: arrays start at different offsets in their 4 KB pages
}

// ---- threads: workers spin inside a job and sleep between jobs ---------------------------------------------------------------------------
struct Pool {
    std::vector<std::thread> th; alignas(64) std::atomic<uint32_t> seq{0}; alignas(64) std::atomic<int> left{0}; alignas(64) std::atomic<uint32_t> in{0}, epoch{0};
    void (*job)(void *, int) = 0; void *ctx = 0; double wait[T][8] = {};         // wait: seconds spent in barriers, for profiling
    static void setup(int cpu) {
        cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s);
        if (syscall(SYS_arch_prctl, 0x1023, 18)) die("the kernel does not grant AMX");
        struct alignas(64) { uint8_t palette, start, zero[14]; uint16_t colsb[16]; uint8_t rows[16]; } c; memset(&c, 0, sizeof c); c.palette = 1;
        for (int i = 0; i < 8; i++) c.rows[i] = 16, c.colsb[i] = 64;
        _tile_loadconfig(&c);
    }
    void start() {
        for (int t = 0; t < T; t++) th.emplace_back([this, t] {
            setup(t);
            for (uint32_t seen = 0;;) {
                while (seq.load(std::memory_order_acquire) == seen) syscall(SYS_futex, &seq, FUTEX_WAIT_PRIVATE, seen, 0, 0, 0);
                seen++; job(ctx, t);
                if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) syscall(SYS_futex, &left, FUTEX_WAKE_PRIVATE, 1, 0, 0, 0);
            }
        });
    }
    void run(void (*f)(void *, int), void *c) {
        job = f; ctx = c; left.store(T, std::memory_order_relaxed); seq.fetch_add(1, std::memory_order_release); syscall(SYS_futex, &seq, FUTEX_WAKE_PRIVATE, T, 0, 0, 0);
        for (int v; (v = left.load(std::memory_order_acquire));) syscall(SYS_futex, &left, FUTEX_WAIT_PRIVATE, v, 0, 0, 0);
    }
    template <class F> void barrier(F &&last) {                                   // the last thread to arrive runs last() before the others go on
        const uint32_t e = epoch.load(std::memory_order_relaxed);
        if (in.fetch_add(1, std::memory_order_acq_rel) + 1 == T) { last(); in.store(0, std::memory_order_relaxed); epoch.store(e + 1, std::memory_order_release); return; }
        for (int i = 0; epoch.load(std::memory_order_acquire) == e; i++) if (i > 32) _mm_pause();
    }
};

// ---- float kernels --------------------------------------------------------------------------------------------------------------------
AI __m512 exp512(__m512 x) {                                                      // relative error below 2e-7 on [-87, 88]
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)), _mm512_set1_ps(88.f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), 8);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x); r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, n);
}
AI __m512 exp512_small(__m512 x) {                                                // the same for x <= 0, and zero below -50; with fewer and cheaper steps
    const __m512 big = _mm512_set1_ps(12582912.f), y = _mm512_add_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), big), n = _mm512_sub_ps(y, big);       // the last bits of y are the whole number n
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x); r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    return _mm512_castsi512_ps(_mm512_maskz_add_epi32(_mm512_cmp_ps_mask(x, _mm512_set1_ps(-50.f), _CMP_GT_OQ), _mm512_castps_si512(p), _mm512_slli_epi32(_mm512_castps_si512(y), 23)));
}
AI __m512 sigmoid512(__m512 x) { return _mm512_div_ps(_mm512_set1_ps(1), _mm512_add_ps(_mm512_set1_ps(1), exp512(_mm512_sub_ps(_mm512_setzero_ps(), x)))); }
AI float squares(const float *x, int n) { __m512 s = _mm512_setzero_ps(); for (int i = 0; i < n; i += 16) { const __m512 v = _mm512_loadu_ps(x + i); s = _mm512_fmadd_ps(v, v, s); } return _mm512_reduce_add_ps(s); }

// ---- attention ------------------------------------------------------------------------------------------------------------------------
// One KV head of one layer. Slots are positions of the context, followed by the nodes of the current pass.
// k: [slot / 16][pair of dims][slot % 16][2] BF16, v: [slot / 2][dim][slot % 2] BF16: both are AMX operand layouts.
// stride: elements from one chunk of 32 slots to the next. There are two regions. The local layers and the drafter see a window, so theirs is a ring:
// position p is in slot p % (32 * chunks), and a chunk is used again once no query can see it; the chunks of all heads are stored together. The global
// layers see the whole context: each of their heads has one run of memory, keys and values of 32 slots in turn, which a pass reads from end to end.
struct KV { uint16_t *k = 0, *v = 0; size_t stride = 0; int chunks = 0; };
enum { K16 = 64 * 32, V2 = HD * 2 };
AI uint16_t *k_at(const KV &c, int slot) { return c.k + (size_t)(slot / 32 % c.chunks) * c.stride + (slot % 32 / 16) * K16; }      // the 16 slots that hold `slot`
AI uint16_t *v_at(const KV &c, int slot) { return c.v + (size_t)(slot / 32 % c.chunks) * c.stride + (slot % 32 / 2) * V2; }        // the 2 slots that hold `slot`
static void kv_put(const KV &c, int slot, const float *k, const float *v) {
    alignas(64) uint16_t kb[HD], vb[HD];
    for (int i = 0; i < HD; i += 32) { _mm512_store_si512(kb + i, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(k + i + 16), _mm512_loadu_ps(k + i))); _mm512_store_si512(vb + i, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(v + i + 16), _mm512_loadu_ps(v + i))); }
    uint16_t *p = k_at(c, slot) + 2 * (slot % 16), *q = v_at(c, slot) + slot % 2;
    for (int i = 0; i < HD; i += 2, p += 32) memcpy(p, kb + i, 4);
    for (int i = 0; i < HD; i++) q[2 * i] = vb[i];
}
static void kv_move(const KV &c, int from, int to) {
    uint16_t *p = k_at(c, from) + 2 * (from % 16), *q = k_at(c, to) + 2 * (to % 16);
    for (int i = 0; i < 64; i++, p += 32, q += 32) memcpy(q, p, 4);
    p = v_at(c, from) + from % 2; q = v_at(c, to) + to % 2;
    for (int i = 0; i < HD; i++) q[2 * i] = p[2 * i];
}
// One 32-slot step of the AMX product below for a single query, bit for bit: even and odd slots in two sums from zero, then both added to out.
// Products of two BF16 numbers are exact in FP32, so the fused sums round as TDPBF16PS does; the cut in the softmax keeps denormals away.
// slot[j] >= 0: where the value of the chunk's j-th position is.
static void weigh(const KV &c, const uint16_t *w, const int *slot, int count, float *out) {
    __m512 e[8], o[8]; for (auto &x : e) x = _mm512_setzero_ps(); for (auto &x : o) x = _mm512_setzero_ps();
    const __m512i high = _mm512_set1_epi32(0xFFFF0000);
    for (int j = 0; j < count; j++) {
        const uint16_t *v = v_at(c, slot[j]); const int odd = slot[j] % 2; const __m512 k = _mm512_castsi512_ps(_mm512_set1_epi32((int)w[j] << 16)); __m512 *t = j % 2 ? o : e;
#pragma GCC unroll 8
        for (int i = 0; i < 8; i++) { const __m512i x = _mm512_loadu_si512(v + 32 * i); t[i] = _mm512_fmadd_ps(k, _mm512_castsi512_ps(odd ? _mm512_and_si512(x, high) : _mm512_slli_epi32(x, 16)), t[i]); }
    }
    for (int i = 0; i < 8; i++) _mm512_storeu_ps(out + 16 * i, _mm512_add_ps(_mm512_loadu_ps(out + 16 * i), _mm512_add_ps(e[i], o[i])));
}
// Up to 32 queries (rows of HD floats) against slots [first, n), first a multiple of 32 and not above any lo. Query i sees slots lo[i] <= s < base
// and base + j for the set bits j of see[i][0..1]. out: weighted means of the values. All sums run in the order of the positions, wherever a node's
// slot is, so the result does not depend on how many nodes a pass has or on the shape of their tree. Slots that no query sees have the weight zero,
// and adding zeros changes no sum: the result does not depend on `first` either. S: scores, then weights in their place, [32][cap], cap at least
// n - first + 31. fresh: this is the first call for these keys and values, which are not in the cache yet: they are asked for while it works.
static void attend(const KV &c, int first, int base, int n, const float *q, int nq, const int *lo, const uint64_t (*see)[2], float *out, float *S, int cap, bool fresh) {
    enum { LINES = 2 * HD }; alignas(64) uint16_t qb[32][HD]; alignas(64) float C[4][256];                              // LINES: cache lines of a chunk of 32 slots, keys and values
    const int n32 = (n + 31) & ~31, whole = base & ~31, chunk0 = first / 32 % c.chunks, chunks = (n32 - first) / 32; const bool two = nq > 16; const size_t row = (size_t)cap * 4;      // [0, whole): the same slots for every query, on AMX
    const auto after = [&](int i) { return i + 1 == c.chunks ? 0 : i + 1; };
    // the lines of the keys, chunk by chunk, then those of the values, some at a time
    int asked = fresh ? 0 : chunks * LINES, soon = chunk0; const uint16_t *from = c.k;
    const auto ask = [&](int k) { for (; k && asked < chunks * LINES; k--, asked++) { const int l = asked % HD; _mm_prefetch((const char *)(from + (size_t)soon * c.stride) + 64 * l, _MM_HINT_T1); if (l == HD - 1 && (soon = after(soon), asked == chunks * HD - 1)) soon = chunk0, from = c.v; } };
    ask(HD);
    memset(qb, 0, sizeof qb);
    for (int i = 0; i < nq; i++) for (int j = 0; j < HD; j += 32) _mm512_store_si512(qb[i] + j, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + i * HD + j + 16), _mm512_loadu_ps(q + i * HD + j)));
    const float none = -1e30f; __m512 top[32]; for (__m512 &x : top) x = _mm512_set1_ps(none);
    const int early = std::max(first, std::min(whole, (*std::max_element(lo, lo + nq) + 31) & ~31));                   // [early, whole): every query sees all of it
    for (int p = first, chunk = chunk0; p < n32; p += 32, chunk = after(chunk)) {
        const uint16_t *k0 = c.k + (size_t)chunk * c.stride, *k1 = k0 + K16; float *s = S + p - first;
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int j = 0; j < 4; j++) {
            _tile_loadd(4, qb[0] + 32 * j, HD * 2); _tile_loadd(6, k0 + 512 * j, 64); _tile_dpbf16ps(0, 4, 6); _tile_loadd(7, k1 + 512 * j, 64); _tile_dpbf16ps(1, 4, 7);
            if (two) { _tile_loadd(5, qb[16] + 32 * j, HD * 2); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
            ask(HD / 4);
        }
        _tile_stored(0, s, row); _tile_stored(1, s + 16, row); if (two) { _tile_stored(2, s + (size_t)16 * cap, row); _tile_stored(3, s + (size_t)16 * cap + 16, row); }
        __asm__ volatile("" ::: "memory");
        if (p >= early && p < whole) for (int i = 0; i < nq; i++) top[i] = _mm512_max_ps(top[i], _mm512_max_ps(_mm512_loadu_ps(s + (size_t)i * cap), _mm512_loadu_ps(s + (size_t)i * cap + 16)));
    }
    const __m512 scale = _mm512_set1_ps(1.f / sqrtf((float)HD)); int slot[32][MAX_POS + 32], end[32]; const int share = HD / nq + 1;                     // slot[i][j]: of position whole + j
    for (int i = 0; i < nq; i++) {
        float *s = S + (size_t)i * cap - first; uint16_t *w = (uint16_t *)(S + (size_t)i * cap) - first; int e = base;                  // rows are indexed by slot
        for (int j = first; j < lo[i] && j < base; j++) s[j] = none;             // outside the window
        for (int j = whole; j < base; j++) slot[i][j - whole] = j;
        for (int u = 0; u < 2; u++) for (uint64_t b = see[i][u]; b; b &= b - 1, e++) { const int a = base + 64 * u + __builtin_ctzll(b); slot[i][e - whole] = a; s[e] = s[a]; }     // e <= a: ancestors come in order
        end[i] = e; const int e32 = (e + 31) & ~31; for (int j = e; j < n32; j++) s[j] = none;
        __m512 t = top[i], sum = _mm512_setzero_ps();
        for (int j = first; j < e32; j += 16) { if (j == early && early < whole) j = whole; if (j < e32) t = _mm512_max_ps(t, _mm512_loadu_ps(s + j)); }
        const __m512 m = _mm512_set1_ps(_mm512_reduce_max_ps(t));
        for (int j = first; j < e32; j += 32) {
            const __m512 a = exp512_small(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(s + j), m), scale)), b = exp512_small(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(s + j + 16), m), scale));
            _mm512_storeu_ps(s + j, a); _mm512_storeu_ps(s + j + 16, b); sum = _mm512_add_ps(_mm512_add_ps(sum, a), b); ask(share);
        }
        const __m512 z = _mm512_set1_ps(1.f / _mm512_reduce_add_ps(sum));
        for (int j = first; j < e32; j += 32) _mm512_storeu_si512(w + j, (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(_mm512_loadu_ps(s + j + 16), z), _mm512_mul_ps(_mm512_loadu_ps(s + j), z)));     // over the first half of the row
    }
    for (int i = nq; i < (two ? 32 : 16); i++) memset(S + (size_t)i * cap, 0, (size_t)(whole - first) * 2);
    for (int d = 0; d < HD; d += 32) {
        const uint16_t *w0 = (const uint16_t *)S, *w1 = (const uint16_t *)(S + (size_t)16 * cap);
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int p = first, chunk = chunk0; p < whole; p += 32, w0 += 32, w1 += 32, chunk = after(chunk)) {
            const uint16_t *v = c.v + (size_t)chunk * c.stride + 2 * d;
            _tile_loadd(4, w0, row); _tile_loadd(6, v, V2 * 2); _tile_dpbf16ps(0, 4, 6); _tile_loadd(7, v + 32, V2 * 2); _tile_dpbf16ps(1, 4, 7);
            if (two) { _tile_loadd(5, w1, row); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
        }
        _tile_stored(0, C[0], 64); _tile_stored(1, C[1], 64); _tile_stored(2, C[2], 64); _tile_stored(3, C[3], 64);
        for (int i = 0; i < nq; i++) { memcpy(out + i * HD + d, C[2 * (i / 16)] + 16 * (i % 16), 64); memcpy(out + i * HD + d + 16, C[2 * (i / 16) + 1] + 16 * (i % 16), 64); }
    }
    for (int i = 0; i < nq; i++) for (int p = whole; p < end[i]; p += 32) weigh(c, (const uint16_t *)(S + (size_t)i * cap) + p - first, slot[i] + p - whole, std::min(32, end[i] - p), out + i * HD);
}

// The same for a long context, for the layers that see all of it: every query of a thread in one call, the context in blocks that stay in the cache, and
// keys and values read once. The old slots are not held as scores for all queries (too much memory), so there is no maximum to subtract before the
// exponential. It is not needed: keys and queries are normed, so |score| / sqrt(HD) < 44 and exp stays in range. Weights are exp(score / sqrt(HD))
// rounded to BF16, and the sum of the values is divided by the sum of those rounded weights. In exact arithmetic this is the same softmax; in floating
// point it differs from attend() in the last bits, by no more than attend() differs from exact arithmetic. Sums run in the order of the positions.
enum { LONG_Q = 8 * MAX_POS, LONG_BLOCK = 512, LONG_TAIL = 32 + MAX_POS + 32 };
AI __m512 exp2_weight(__m512 y) {                                                 // 2^y for |y| < 100, relative error below 8e-5: the result is rounded to 8 bits
    const __m512 n = _mm512_roundscale_ps(y, 8), f = _mm512_sub_ps(y, n);
    __m512 p = _mm512_set1_ps(0.055170949548482895f);
    for (float c : {0.2426096349954605f, 0.6932609677314758f, 0.9999281764030457f}) p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, n);
}
AI __m512 exp_weight(__m512 x) { return exp2_weight(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f))); }
static int long_from = 0;                                                         // a measurement only: the global layers do not look at positions before it
struct Long { uint16_t *qb, *w, *tw; float *acc, *ts, *s; __m512 *sum; };             // per thread: queries, weights of a block and of the tail, tile sums, scores of tail and block
static void attend_long(const KV &c, int base, int n, const float *q, int nq, int M, const uint64_t (*see)[2], float *out, const Long &S) {
    // query i is of node i % M
    const int n32 = (n + 31) & ~31, whole = base & ~31, nb = (nq + 31) / 32, tail = n32 - whole; const float scale = 1.f / sqrtf((float)HD), none = -1e30f;
    const __m512 k = _mm512_set1_ps(scale), gone = _mm512_set1_ps(-1e29f);
    memset(S.qb + (size_t)nq * HD, 0, (size_t)(nb * 32 - nq) * HD * 2);
    for (int i = 0; i < nq; i++) for (int j = 0; j < HD; j += 32) _mm512_storeu_si512(S.qb + (size_t)i * HD + j, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + (size_t)i * HD + j + 16), _mm512_loadu_ps(q + (size_t)i * HD + j)));
    for (int i = 0; i < nb * 32; i++) S.sum[i] = _mm512_setzero_ps();
    memset(S.acc, 0, (size_t)nb * 16 * 256 * 4);
    const auto scores = [&](int b, int p, float *to, long ld) {                    // 32 queries of batch b against the 32 slots from p
        const uint16_t *k0 = k_at(c, p), *k1 = k0 + K16, *qq = S.qb + (size_t)b * 32 * HD;
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int j = 0; j < 4; j++) {
            _tile_loadd(4, qq + 32 * j, HD * 2); _tile_loadd(5, qq + 16 * HD + 32 * j, HD * 2); _tile_loadd(6, k0 + 512 * j, 64); _tile_loadd(7, k1 + 512 * j, 64);
            _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7);
        }
        _tile_stored(0, to, ld * 4); _tile_stored(1, to + 16, ld * 4); _tile_stored(2, to + 16 * ld, ld * 4); _tile_stored(3, to + 16 * ld + 16, ld * 4);
    };
    // weights of 32 slots of one query from their scores; adds them to the query's sum
    const auto weights = [&](const float *s, uint16_t *w, __m512 &sum, bool masked) {
        __m512 a = exp_weight(_mm512_mul_ps(_mm512_loadu_ps(s), k)), b = exp_weight(_mm512_mul_ps(_mm512_loadu_ps(s + 16), k));
        if (masked) a = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(_mm512_loadu_ps(s), gone, _CMP_GT_OQ), a), b = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(_mm512_loadu_ps(s + 16), gone, _CMP_GT_OQ), b);
        const __m256i x = (__m256i)_mm512_cvtneps_pbh(a), y = (__m256i)_mm512_cvtneps_pbh(b);
        _mm256_storeu_si256((__m256i *)w, x); _mm256_storeu_si256((__m256i *)(w + 16), y);
        sum = _mm512_add_ps(sum, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(x), 16))); sum = _mm512_add_ps(sum, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(y), 16)));
    };
    for (int first = std::min(whole, long_from) / LONG_BLOCK * LONG_BLOCK; first < whole; first += LONG_BLOCK) {
        const int len = std::min((int)LONG_BLOCK, whole - first);
        if (first + LONG_BLOCK < whole) { const char *next = (const char *)k_at(c, first + LONG_BLOCK); for (int i = 0; i < LONG_BLOCK / 32 * 64 * HD * 2; i += 64) _mm_prefetch(next + i, _MM_HINT_T1); }
        for (int b = 0; b < nb; b++) {
            const int rows = std::min(32, nq - 32 * b); alignas(64) float s[32][32];
            for (int p = 0; p < len; p += 32) {                                   // S.w: [chunk][query][32 slots], so that every tile is one run of memory
                uint16_t *w = S.w + p * 32;
                scores(b, first + p, s[0], 32); for (int i = 0; i < rows; i++) weights(s[i], w + 32 * i, S.sum[32 * b + i], false);
                if (rows < 32) memset(w + 32 * rows, 0, (32 - rows) * 64);
            }
            float *acc = S.acc + (size_t)b * 16 * 256;
            for (int d = 0; d < 4; d++) {
                _tile_loadd(0, acc + d * 1024, 64); _tile_loadd(1, acc + d * 1024 + 256, 64); _tile_loadd(2, acc + d * 1024 + 512, 64); _tile_loadd(3, acc + d * 1024 + 768, 64);
                for (int p = 0; p < len; p += 32) {
                    const uint16_t *v = v_at(c, first + p) + 64 * d;
                    _tile_loadd(4, S.w + p * 32, 64); _tile_loadd(5, S.w + p * 32 + 512, 64); _tile_loadd(6, v, V2 * 2); _tile_loadd(7, v + 32, V2 * 2);
                    _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7);
                }
                _tile_stored(0, acc + d * 1024, 64); _tile_stored(1, acc + d * 1024 + 256, 64); _tile_stored(2, acc + d * 1024 + 512, 64); _tile_stored(3, acc + d * 1024 + 768, 64);
            }
        }
    }
    // the last positions of the context that do not fill a chunk, and the nodes of the pass
    for (int b = 0; b < nb; b++) for (int p = 0; p < tail; p += 32) scores(b, whole + p, S.ts + (size_t)b * 32 * LONG_TAIL + p, LONG_TAIL);
    int slot[MAX_POS][LONG_TAIL], end[MAX_POS];
    for (int m = 0; m < M; m++) {
        int e = base; for (int j = whole; j < base; j++) slot[m][j - whole] = j;
        for (int u = 0; u < 2; u++) for (uint64_t x = see[m][u]; x; x &= x - 1, e++) slot[m][e - whole] = base + 64 * u + __builtin_ctzll(x);
        end[m] = e;
    }
    for (int i = 0; i < nq; i++) {
        const int m = i % M, e = end[m], e32 = (e + 31) & ~31; float *s = S.ts + (size_t)i * LONG_TAIL; uint16_t *w = S.tw + (size_t)i * LONG_TAIL;
        for (int j = base; j < e; j++) s[j - whole] = s[slot[m][j - whole] - whole];                                           // ancestors come in order
        for (int j = e; j < e32; j++) s[j - whole] = none;
        for (int j = 0; j < e32 - whole; j += 32) weights(s + j, w + j, S.sum[i], true);
        float *o = out + (size_t)i * HD; const float *acc = S.acc + (size_t)(i / 32) * 16 * 256 + (i % 32 / 16) * 512 + 16 * (i % 16);
        for (int d = 0; d < 4; d++) { memcpy(o + 32 * d, acc + d * 1024, 64); memcpy(o + 32 * d + 16, acc + d * 1024 + 256, 64); }
        for (int p = whole; p < e; p += 32) weigh(c, w + p - whole, slot[m] + p - whole, std::min(32, e - p), o);
        const __m512 z = _mm512_set1_ps(1.f / _mm512_reduce_add_ps(S.sum[i]));
        for (int j = 0; j < HD; j += 16) _mm512_storeu_ps(o + j, _mm512_mul_ps(_mm512_loadu_ps(o + j), z));
    }
}

// ---- top k over the vocabulary ----------------------------------------------------------------------------------------------------------
struct Best {                                                                      // the k largest logits of one position seen by one thread
    enum { ROOM = 1024 }; int n = 0, k = TOP; float low = -INFINITY; float v[ROOM + 16]; int id[ROOM + 16];
    void reset(int k_) { n = 0; k = k_; low = -INFINITY; }
    static bool before(float a, int i, float b, int j) { return a > b || (a == b && i < j); }                 // ties go to the lower id
    void shrink() {
        if (n <= k) return;
        int o[ROOM + 16]; for (int i = 0; i < n; i++) o[i] = i;
        std::nth_element(o, o + k - 1, o + n, [&](int a, int b) { return before(v[a], id[a], v[b], id[b]); });
        float tv[ROOM]; int ti[ROOM]; for (int i = 0; i < k; i++) tv[i] = v[o[i]], ti[i] = id[o[i]];
        memcpy(v, tv, 4 * k); memcpy(id, ti, 4 * k); n = k; low = tv[k - 1];
    }
    void add(const float *x, int first, int count) {
        for (int i = 0; i < count; i += 16) {
            const __m512 a = _mm512_loadu_ps(x + i); const __mmask16 m = _mm512_cmp_ps_mask(a, _mm512_set1_ps(low), _CMP_GE_OQ);
            if (!m) continue;
            _mm512_mask_compressstoreu_ps(v + n, m, a);
            _mm512_mask_compressstoreu_epi32(id + n, m, _mm512_add_epi32(_mm512_set1_epi32(first + i), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)));
            if ((n += _mm_popcnt_u32(m)) > ROOM - 16) shrink();
        }
    }
};

// ---- the engine -------------------------------------------------------------------------------------------------------------------------
struct Matrix { Weights w; int n_out = 0, n_in = 0, disk = -1, from = 0; long strips() const { return n_out / 16; } };          // disk: number in the stream; from: the first group of inputs it takes
// The matrix products between two barriers, cut into pieces. A thread takes the pieces of its own part from the front, which keeps its streams of
// weights unbroken, and when it runs out it takes one from the back of the fullest part. So no core waits long for a slower one.
struct Piece { const Matrix *a; int first, strips, at, ldy, shared; };            // some strips of a matrix; output i of position m goes to y[at + m * ldy + i]
struct Step {
    std::vector<Piece> part[T]; bool disk = false; int shared = 0;
    // Pieces of `cut` strips. At the end of every part the last `fine` of them are cut again, into sets of eight strips, so that the threads finish
    // together; `shared` numbers the pieces that were cut, for steps that need them whole (swiglu).
    void add(const Matrix &a, int cut, int fine, int ldy, int at = 0) {
        const long all = a.strips(), n = (all + cut - 1) / cut; if (a.disk >= 0) { if (disk) die("two matrices of a step on disk"); disk = true; }
        for (int t = 0; t < T; t++) for (long i = n * t / T, end = n * (t + 1) / T; i < end; i++) {
            const bool small = end - i <= fine && cut > SET; const long first = i * cut, stop = std::min(all, first + cut), size = small ? (long)SET : (long)cut;
            for (long s = first; s < stop; s += size) part[t].push_back({&a, (int)s, (int)std::min(size, stop - s), at, ldy, small ? shared : -1});
            shared += small;
        }
    }
};
struct Queue {
    enum { SHARED = 2 * T }; struct alignas(64) Range { std::atomic<uint64_t> r{0}; } q[T]; const Step *s = 0; std::atomic<int> done[SHARED];     // low half: next piece, high half: end
    void fill(const Step &step) { s = &step; for (auto &x : done) x.store(0, std::memory_order_relaxed); for (int t = 0; t < T; t++) q[t].r.store((uint64_t)step.part[t].size() << 32, std::memory_order_relaxed); }
    const Piece *take(int t) {
        for (uint64_t v = q[t].r.load(std::memory_order_relaxed); (uint32_t)v < v >> 32;) if (q[t].r.compare_exchange_weak(v, v + 1, std::memory_order_relaxed)) return &s->part[t][(uint32_t)v];
        for (;;) {
            int from = -1; uint64_t v = 0, most = 0;
            for (int u = 0; u < T; u++) { const uint64_t x = q[u].r.load(std::memory_order_relaxed), n = (x >> 32) - (uint32_t)x; if (n > most) most = n, from = u, v = x; }
            if (from < 0) return 0;
            if (q[from].r.compare_exchange_strong(v, v - (1ull << 32), std::memory_order_relaxed)) return &s->part[from][(v >> 32) - 1];
        }
    }
};
// Matrices that memory has no room for. Every pass uses them in the same order, so a reader goes around their list for ever and fills a few slots in
// turn: while a pass works on one matrix, the next ones arrive. The disk has to deliver all of them once per pass.
// It asks for small pieces and has many of them under way: a virtual disk gives a quarter more than for one large read after the other.
struct Stream {
    enum { SLOTS = 4, PIECE = 512 << 10, DEPTH = 16 }; struct Item { int fd; size_t at, n; uint8_t *to; };        // file, offset, bytes, slot; all in whole pages
    std::vector<Item> items; alignas(64) std::atomic<uint32_t> ready{0}; alignas(64) std::atomic<uint32_t> used{0};      // since the start
    static void read(const iocb &c, size_t p = 0) { while (p < c.aio_nbytes) { const ssize_t r = pread(c.aio_fildes, (char *)c.aio_buf + p, c.aio_nbytes - p, c.aio_offset + p); if (r <= 0) die("cannot read the weights"); p += r; } }
    void work() {
        aio_context_t aio = 0; const bool wait_here = syscall(SYS_io_setup, DEPTH, &aio); iocb asked[DEPTH]; int idle[DEPTH], n_idle = DEPTH; for (int i = 0; i < DEPTH; i++) idle[i] = i;
        uint32_t next = 0, whole = 0; size_t p = 0; int missing[SLOTS] = {};       // the first item with pieces that have not been asked for, from piece p on; items before `whole` are there; missing: pieces under way
        const auto publish = [&] { while (whole != next && !missing[whole % SLOTS]) ready.store(++whole, std::memory_order_release); };
        for (;;) {
            const uint32_t u = used.load(std::memory_order_acquire);
            while (n_idle && next - u < SLOTS) {
                const Item &i = items[next % items.size()]; iocb &c = asked[idle[--n_idle]], *list = &c; const int slot = next % SLOTS; memset(&c, 0, sizeof c);
                c.aio_data = slot; c.aio_lio_opcode = IOCB_CMD_PREAD; c.aio_fildes = i.fd; c.aio_buf = (uintptr_t)(i.to + p); c.aio_nbytes = std::min((size_t)PIECE, i.n - p); c.aio_offset = i.at + p;
                if ((p += c.aio_nbytes) == i.n) next++, p = 0;
                if (wait_here || syscall(SYS_io_submit, aio, 1, &list) != 1) read(c), idle[n_idle++] = &c - asked, publish(); else missing[slot]++;
            }
            if (n_idle == DEPTH) { syscall(SYS_futex, &used, FUTEX_WAIT_PRIVATE, u, 0, 0, 0); continue; }
            io_event e[DEPTH]; const int n = syscall(SYS_io_getevents, aio, 1, DEPTH, e, 0);
            for (int i = 0; i < n; i++) { const iocb &c = *(const iocb *)e[i].obj; if (e[i].res != (long long)c.aio_nbytes) read(c, e[i].res > 0 ? e[i].res : 0); missing[c.aio_data]--; idle[n_idle++] = &c - asked; }
            publish();
        }
    }
    void start() { std::thread([this] { work(); }).detach(); }
    void wait() { while (ready.load(std::memory_order_acquire) == used.load(std::memory_order_relaxed)) _mm_pause(); }       // until the next matrix is there
    void done() { used.fetch_add(1, std::memory_order_release); syscall(SYS_futex, &used, FUTEX_WAKE_PRIVATE, 1, 0, 0, 0); }
};
// A matrix in the files, and what the plan makes of it: it stays as it is, or it is unpacked from TABLED to PACKED, or every pass reads it again.
struct Stored {
    std::string name, file; int code, n_out, n_in; size_t at, bytes, gap, side, records; bool may_stream, streamed = false, unpacked = false; size_t to = 0;       // records: bytes of the table and records of PACKED
    long blocks() const { return (long)(n_out / 32) * (n_in / 256); }
    size_t unpacked_bytes() const { return stream_gap(PACKED, blocks()) * streams(PACKED) + records; }
};
// gu2 and d2, if a layer has them: the hidden units after those of gu, and the inputs after those of d. So units that matter more can have finer weights.
struct Layer { Matrix q, g, k, v, o, gu, gu2, d, d2; Step in, gate, out, up, down; bool own_gate = false; const float *n1, *n2, *n3, *n4; bool local; KV kv[2]; far_::Cache far[2]; far_::Grid start[2]; };      // far: a global layer in a long context, in place of kv; start: its grids for a new context
struct DraftLayer { Matrix q, k, v, o, gu, d; Step kv_only, in, out, up, down; Matrix ca1, ca2, cm1, cm2; const float *n1, *n2, *qn, *kn, *ba, *bm; KV kv[8]; };

#ifdef TIMED
#define START released = __rdtsc();
// Time of every thread between barriers, by the line of the barrier that ends it: at work, and waiting for the others.
enum { LINES = 1024 }; static uint64_t spent[T][LINES][2]; static long passed[LINES]; static thread_local uint64_t released;
#define bar(...) bar_(__LINE__, __VA_ARGS__)
#else
#define START
#endif
static void file_io(const std::string &path, void *p, size_t at, size_t n, bool write) {
    const int fd = open(path.c_str(), write ? O_WRONLY | O_CREAT : O_RDONLY, 0644); if (fd < 0) die("cannot open", path.c_str());
    for (size_t i = 0; i < n;) { const size_t m = std::min(n - i, (size_t)64 << 20); const ssize_t r = write ? pwrite(fd, (char *)p + i, m, at + i) : pread(fd, (char *)p + i, m, at + i); if (r <= 0) die("cannot read or write", path.c_str()); i += r;
        if (write) fdatasync(fd);
        posix_fadvise(fd, at, i, POSIX_FADV_DONTNEED);                             // the page cache shares the memory limit with the weights
    }
    close(fd);
}
struct Engine {                                                                    // heads_step: the 16 pairs of query heads, work for the queue like the pieces of a matrix
    Pool pool; std::map<std::string, Matrix> mat; std::map<std::string, const float *> vec; int layers = 0, cap = 0, window = 2048;
    std::vector<Layer> L; DraftLayer dl[DL]; Matrix head, fc, hp1, hp2; Step head_step, fc_step, heads_step; Queue queue; Stream stream; const float *norm, *hnorm, *dnorm; const uint8_t *embed, *embed8 = 0; const int8_t *book[2]; const float *bscale[2];
    float rope_f[HD / 2];
    // state
    bool fine = false, compact = false; int n_ctx = 0, n_draft = 0, draft_lo = 0, high = 0, ring = 0, span = 0, exact = 0; long long long_calls = 0;   // draft_lo: first position whose features the drafter got; high: slots ever written; ring: slots of the window region; span: row length of the scratch; exact: old arithmetic at any length
                                                     // committed positions; positions whose features the drafter has
    int border = 0, coarse = 0, fresh = 0;                                         // of the long-context cache: slots before `border` are in 8 bits; since the border `coarse` its grids are what they are; slots of its BF16 ring
    float *feat;                                                                   // [slot - feat0][DL][D] inputs of the feature layers for positions not yet injected
    int feat0 = 0;
    // current pass
    int M = 0, want = 0; const int *tok = 0; int pos[MAX_POS]; uint64_t see[MAX_POS][2]; int lo[MAX_POS]; const uint8_t *need = 0; int need_row[MAX_POS], n_need = 0;
    float *X, *Y, *Z, *H; Long lng[T]; float *lq[T], *lo_[T]; float *wide[T] = {}, *scratch[T]; Acts A, O, W, N; alignas(64) float part[T][MAX_POS][16]; alignas(64) float turn[MAX_POS][2][HD / 2]; Best (*best)[MAX_POS]; double clock[16] = {}, mark = 0;
    const int *next = 0; double mass[T][MAX_POS]; float next_z[MAX_POS];         // scoring a text: sum of exp(final logit) per thread, raw logit of the given next token
    // drafter pass
    int anchor = 0; float *HP, *CV; int *lat_id; float *lat_u, *lat_s;

    Acts acts(int groups, int rows = MAX_POS) { Acts a; a.groups = groups; a.fine = &fine; a.q = block<int8_t>(Acts::codes(rows, groups)); a.f = block<float>(Acts::floats(rows, groups)); return a; }
    static int g0(int t, int n) { return n * t / T; }                             // first group of thread t out of n
    void tick(int t, int k) { if (!t) { const double x = now(); clock[k] += x - mark; mark = x; } }
    void finish() { if (queue.s && queue.s->disk) stream.done(); queue.s = 0; help.open(); }      // the step before this barrier
#ifdef TIMED
    template <class F> void timed(int line, int t, F &&f) { const uint64_t a = __rdtsc(); spent[t][line][0] += a - released; f(); released = __rdtsc(); spent[t][line][1] += released - a; if (!t) passed[line]++; }
    void bar_(int line, int t) { timed(line, t, [&] { pool.barrier([&] { finish(); }); }); }
    void bar_(int line, int t, const Step &next) { timed(line, t, [&] { pool.barrier([&] { finish(); if (next.disk) { const double x = now(); stream.wait(); clock[13] += now() - x; } queue.fill(next); }); }); }
#else
    void bar(int) { pool.barrier([&] { finish(); }); }
    void bar(int, const Step &next) {                                              // after it the pieces of `next` can be taken
        pool.barrier([&] { finish(); if (next.disk) { const double x = now(); stream.wait(); clock[13] += now() - x; } queue.fill(next); });
    }
#endif

    // ---- rows of the embedding table
    void embed_row(int id, float *x, bool normed) const {
        if (embed8) {
            const uint8_t *r = embed8 + (size_t)id * EMBED8_ROW; const uint16_t *s = (const uint16_t *)(r + D);
            for (int i = 0; i < D; i += 16) _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(r + i)))), _mm512_set1_ps(_cvtsh_ss(s[i / 256]))));
        } else {
            const uint8_t *r = embed + (size_t)id * EMBED_ROW; const uint16_t *s = (const uint16_t *)(r + D / 2), *o = s + DG;
            for (int g = 0; g < DG; g++) {
                const float d = _cvtsh_ss(s[g]), z = _cvtsh_ss(o[g]);
                for (int i = 0; i < 256; i += 2) { const uint8_t c = r[128 * g + i / 2]; x[256 * g + i] = ((c & 15) + z) * d; x[256 * g + i + 1] = ((c >> 4) + z) * d; }
            }
        }
        if (!normed) return;
        const __m512 k = _mm512_set1_ps(1.f / sqrtf(squares(x, D) / D + 1e-5f));
        for (int i = 0; i < D; i += 16) _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), k));
    }
    // ---- RMS norms over D columns: every thread adds up its columns, then scales and uses its own
    void squares_part(int t, int k, const float *x, int rows) { const int a = g0(t, DG) * 256, b = g0(t + 1, DG) * 256; for (int m = 0; m < rows; m++) part[t][m][k] = squares(x + (size_t)m * D + a, b - a); }
    float rms_inv(int m, int k, float eps) const { float s = 0; for (int t = 0; t < T; t++) s += part[t][m][k]; return 1.f / sqrtf(s / D + eps); }
    void norm_quant(int t, const float *x, int rows, const float *w, float one, float eps, const Acts &to, int k) {              // x / rms * (one + w), quantised
        alignas(64) float y[256];
        for (int m = 0; m < rows; m++) { const float s = rms_inv(m, k, eps); for (int g = g0(t, DG); g < g0(t + 1, DG); g++) {
            const float *a = x + (size_t)m * D + 256 * g, *b = w + 256 * g;
            for (int i = 0; i < 256; i += 16) _mm512_store_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_set1_ps(s)), _mm512_add_ps(_mm512_set1_ps(one), _mm512_loadu_ps(b + i))));
            quantize(y, to, m, g); } }
    }
    void add_normed(int t, const float *y, int rows, const float *w, float eps, int k, int k2) {                                 // X += y / rms * (1 + w); squares of X to part k2
        const int a = g0(t, DG) * 256, b = g0(t + 1, DG) * 256;
        for (int m = 0; m < rows; m++) {
            const __m512 s = _mm512_set1_ps(rms_inv(m, k, eps)); float *x = X + (size_t)m * D; const float *z = y + (size_t)m * D; __m512 q = _mm512_setzero_ps();
            for (int i = a; i < b; i += 16) { const __m512 v = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(z + i), s), _mm512_add_ps(_mm512_set1_ps(1), _mm512_loadu_ps(w + i)), _mm512_loadu_ps(x + i)); _mm512_storeu_ps(x + i, v); q = _mm512_fmadd_ps(v, v, q); }
            part[t][m][k2] = _mm512_reduce_add_ps(q);
        }
    }
    void products(int t, const Acts &in, int rows, float *y) { while (const Piece *p = queue.take(t)) { const int n = p->a->w.groups; sweep(SYMBOLS, p->a->w, p->first, p->strips, n == in.groups ? in : in.part(p->a->from, n), rows, y + p->at + 16 * p->first, p->ldy); } }
    void set_turn(int m, int p) { for (int i = 0; i < HD / 2; i++) turn[m][0][i] = cosf(p * rope_f[i]), turn[m][1][i] = sinf(p * rope_f[i]); }     // row m of the pass is position p
    void rope(float *x, int m) const {                                             // half-split order: dims i and i + 64 rotate together
        for (int i = 0; i < 64; i += 16) { const __m512 u = _mm512_loadu_ps(x + i), v = _mm512_loadu_ps(x + i + 64), C = _mm512_load_ps(turn[m][0] + i), S = _mm512_load_ps(turn[m][1] + i);
            _mm512_storeu_ps(x + i, _mm512_fmsub_ps(u, C, _mm512_mul_ps(v, S))); _mm512_storeu_ps(x + i + 64, _mm512_fmadd_ps(v, C, _mm512_mul_ps(u, S))); }
    }
    static void head_norm(float *x, float gain, const float *w) {                  // RMS norm of one head
        const __m512 k = _mm512_set1_ps(gain / sqrtf(squares(x, HD) / HD + 1e-5f));
        for (int i = 0; i < HD; i += 16) _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), k), w ? _mm512_loadu_ps(w + i) : _mm512_set1_ps(1)));
    }
    // SwiGLU: gate and up strips alternate, so 32 strips give one group of the down matrix's input. Where a group is cut into four pieces, whoever finishes
    // the last of them quantises it.
    void swiglu(int t, const Acts &in, int rows, const Acts &to) {
        alignas(64) float y[MAX_POS][512], h[256];
        while (const Piece *p = queue.take(t)) {
            const int c = p->at + p->first * 8, n = p->strips / 2; const bool whole = p->shared < 0; float *const parts = H + (size_t)p->shared * MAX_POS * 256;
            sweep(SYMBOLS, p->a->w, p->first, p->strips, in, rows, y[0], 512);
            for (int m = 0; m < rows; m++) {
                float *o = whole ? h : parts + m * 256 + c % 256;
                for (int s = 0; s < n; s++) { const __m512 g = _mm512_load_ps(y[m] + 32 * s); _mm512_storeu_ps(o + 16 * s, _mm512_mul_ps(_mm512_mul_ps(g, sigmoid512(g)), _mm512_load_ps(y[m] + 32 * s + 16))); }
                if (whole) quantize(h, to, m, c / 256);
            }
            if (!whole && queue.done[p->shared].fetch_add(1, std::memory_order_acq_rel) == 3) for (int m = 0; m < rows; m++) quantize(parts + m * 256, to, m, c / 256);
        }
    }

    // ---- attention of a global layer over the 8-bit cache --------------------------------------------------------------------------------
    // The two threads of a key/value head share its slots: each takes all queries, 16 heads x up to 16 nodes at a time, over one half of the old slots.
    // The slots from the last multiple of FAR on, and the nodes of the pass, are in BF16: a thread does them for 8 of the heads. No result depends on the
    // number of nodes of a pass or on the shape of their tree, so drafts give the numbers of plain decoding; only no node may stand beyond the next
    // multiple of FAR, where plain decoding would begin to count FAR slots more as old (see generate).
    enum { FAR = far_::FAR, AT_ONCE = far_::MAX_Q / 16 }; far_::Work *work[T] = {}; far_::Help<T> help;
    void empty() { border = coarse = 0; for (Layer &a : L) for (int h = 0; h < 2; h++) a.far[h].grid = a.start[h]; }
    void recent(const std::string &path, bool write) {                              // the grids and the BF16 ring of a saved context
        size_t at = 0; if (!compact) return;
        for (Layer &a : L) if (!a.local) for (far_::Cache &x : a.far) file_io(path, &x.grid, at, sizeof x.grid, write), at += sizeof x.grid;
        file_io(path, kv_f, 4096 * (at / 4096 + 1), (size_t)fresh * stride_g * 2 * HD * 2, write);
    }
    void age() { for (; compact && border + FAR <= n_ctx; border += FAR) { bool c = false; for (Layer &a : L) if (!a.local) for (far_::Cache &x : a.far) c |= far_::age(x, border); if (c) coarse = border + FAR; } }
    template <class F> void far_heads(int t, const Layer &a, const F &gated) {
        enum { LY = 8704, SLOTS = far_::SLOTS, STEP = far_::BLOCK }; const int kv = t / 2, side = t % 2, units = border / SLOTS, from = std::min(units, long_from / FAR * STEP), half = from + (units - from) / STEP / 2 * STEP; const far_::Cache &c = a.far[kv];
        float *Q = lq[t], *P = lo_[t], *R = Z + (size_t)t * MAX_POS * 1024; const far_::Work *const both[2] = {work[2 * kv], work[2 * kv + 1]}; far_::Work &W = *work[t];             // R: [pair of heads][m][2][HD]
        bar(t);
        for (int m0 = 0; m0 < M; m0 += AT_ONCE) {
            const int w = std::min((int)AT_ONCE, M - m0), i0 = 8 * side * w, i1 = i0 + 8 * w; uint64_t bits[AT_ONCE];
            for (int i = 0; i < 16 * w; i++) { memcpy(Q + (size_t)i * HD, Y + (size_t)(m0 + i % w) * LY + (16 * kv + i / w) * HD, HD * 4); head_norm(Q + (size_t)i * HD, 3.87f, 0); }
            far_::queries(W, c.grid, Q, 16 * w);
            for (int u = units; u * SLOTS < n_ctx + m0 + w; u++) {
                const int old = std::max(0, std::min((int)SLOTS, n_ctx - u * SLOTS)), node = u * SLOTS + old - n_ctx, hide = std::max(0, std::min(old, long_from - u * SLOTS));      // slots of the context in this unit; the first node in it
                for (int m = 0; m < w; m++) { const uint64_t *x = see[m0 + m]; bits[m] = (old > hide ? ~0ull >> (64 - old) & ~0ull << hide : 0) | (old == SLOTS ? 0 : (node < 64 ? x[0] >> node | (node ? x[1] << (64 - node) : 0) : node < 128 ? x[1] >> (node - 64) : 0) << old); }
                far_::near(W, c, u, bits, w, i0, i1);
            }
            far_::Share m = far_::begin(W, c.units, side ? from : half, side ? half - from : units - half);
            do far_::run(W, m, [&](far_::Share &x, float pace) { help.between(t, x, pace); }), help.close(t); while (help.take(t, m));
            bar(t);
            far_::finish(c.grid, both, 2, P, i0, i1); if (m0 + w < M) bar(t);
            for (int i = i0; i < i1; i++) { const int h = i / w - 8 * side; memcpy(R + ((size_t)(h / 2) * MAX_POS + m0 + i % w) * 256 + h % 2 * HD, P + (size_t)i * HD, HD * 4); }
        }
        for (int b = 0; b < 4; b++) gated(4 * t + b, R + (size_t)b * MAX_POS * 256);
        if (!t) long_calls++;
    }

    // ---- one pass of the target ---------------------------------------------------------------------------------------------------------
    void target(int t) {
        START if (!t) mark = now();
        for (int m = t; m < M; m += T) embed_row(tok[m], X + (size_t)m * D, true), set_turn(m, pos[m]);
        bar(t); squares_part(t, 0, X, M); bar(t); tick(t, 0);
        for (int l = 0; l < layers; l++) {
            const Layer &a = L[l];
            for (int f = 0; f < DL; f++) if (FEATURE_LAYER[f] == l)
                for (int m = 0; m < M; m++) { const int c = g0(t, DG) * 256, e = g0(t + 1, DG) * 256; memcpy(feat + ((size_t)(n_ctx - feat0 + m) * DL + f) * D + c, X + (size_t)m * D + c, (e - c) * 4); }
            norm_quant(t, X, M, a.n1, 1, 1e-5f, A, 0); bar(t, a.in); tick(t, 1);
            // Y: q 0..4095, gate 4096..8191, k 8192.., v 8448..8703
            enum { LY = 8704 };
            products(t, A, M, Y); if (a.own_gate) { bar(t, a.gate); products(t, A, M, Y); }
            tick(t, 2); bar(t); tick(t, 3);
            if (t % 2 == 0) for (int m = 0; m < M; m++) {
                float *k = Y + (size_t)m * LY + 8192 + HD * (t / 2); head_norm(k, 1, 0);
                if (a.local) rope(k, m);
                if (compact && !a.local) far_::put(a.far[t / 2], n_ctx + m, k, k + 256); else kv_put(a.kv[t / 2], n_ctx + m, k, k + 256);
            }
            // Local layers and short contexts: the queue hands out pairs of query heads. Global layers of a long context: every thread has 8 heads, all their
            // queries in one call.
            const int n32 = (n_ctx + M + 31) & ~31, first = a.local ? std::max(long_from, n_ctx - window + 1) & ~31 : 0; const bool far = n32 - first > span;
            const auto gated = [&](int pair, const float *r) {                     // [m][2][HD] times the gate of the two heads, which make up one group of o's input
                alignas(64) float x[256];
                for (int m = 0; m < M; m++) {
                    const float *g = Y + (size_t)m * LY + 4096 + 256 * pair;
                    for (int i = 0; i < 256; i += 16) _mm512_store_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(r + (size_t)m * 256 + i), sigmoid512(_mm512_loadu_ps(g + i))));
                    quantize(x, O, m, pair);
                }
            };
            if (compact && !a.local) far_heads(t, a, gated);
            else if (far && !exact) {
                bar(t); const int h0 = QH / T * t; float *Q = lq[t], *P = lo_[t], *R = Z + (size_t)t * MAX_POS * 1024;
                for (int i = 0; i < 8 * M; i++) { const int h = i / M, m = i % M; memcpy(Q + (size_t)i * HD, Y + (size_t)m * LY + (h0 + h) * HD, HD * 4); head_norm(Q + (size_t)i * HD, 3.87f, 0); }
                attend_long(a.kv[t / 2], n_ctx, n_ctx + M, Q, 8 * M, M, see, P, lng[t]);
                for (int b = 0; b < 4; b++) { for (int i = 0; i < 2 * M; i++) memcpy(R + (size_t)(i % M * 2 + i / M) * HD, P + (size_t)(2 * b * M + i) * HD, HD * 4); gated(4 * t + b, R); }
                if (!t) long_calls++;
            } else {
                bar(t, heads_step); int last = -1;                                 // KV head of the piece before
                while (const Piece *p = queue.take(t)) {
                    const int pair = p->first; float *R = Z + (size_t)pair * MAX_POS * 256;         // [m][2][HD]
                    for (int from = 0; from < 2 * M; from += 32) {
                        alignas(64) float q[32][HD], o[32][HD]; int w[32]; uint64_t s[32][2]; const int k = std::min(32, 2 * M - from);
                        for (int i = 0; i < k; i++) {
                            const int h = (from + i) / M, m = (from + i) % M; memcpy(q[i], Y + (size_t)m * LY + (2 * pair + h) * HD, HD * 4); head_norm(q[i], 3.87f, 0);
                            if (a.local) rope(q[i], m);
                            w[i] = a.local ? std::max(long_from, pos[m] - window + 1) : 0; s[i][0] = see[m][0]; s[i][1] = see[m][1];
                        }
                        attend(a.kv[pair / 8], first, n_ctx, n_ctx + M, q[0], k, w, s, o[0], far ? wide[t] : scratch[t], far ? cap + 32 : span, pair / 8 != last); last = pair / 8;
                        for (int i = 0; i < k; i++) memcpy(R + ((from + i) % M * 2 + (from + i) / M) * HD, o[i], HD * 4);
                    }
                    gated(pair, R);
                }
            }
            tick(t, 4); bar(t, a.out); tick(t, 3);
            products(t, O, M, Y); tick(t, 5); bar(t); tick(t, 3);
            squares_part(t, 1, Y, M); bar(t); add_normed(t, Y, M, a.n2, 1e-8f, 1, 0); bar(t); norm_quant(t, X, M, a.n3, 1, 1e-5f, A, 0); bar(t, a.up); tick(t, 1);
            swiglu(t, A, M, W); tick(t, 6); bar(t, a.down); tick(t, 3);
            products(t, W, M, Y); tick(t, 7); bar(t); tick(t, 3);
            if (a.d2.w.q) for (int m = 0; m < M; m++) for (int i = g0(t, DG) * 256; i < g0(t + 1, DG) * 256; i += 16) { float *y = Y + (size_t)m * D + i; _mm512_storeu_ps(y, _mm512_add_ps(_mm512_loadu_ps(y), _mm512_loadu_ps(y + (size_t)MAX_POS * D))); }
            squares_part(t, 1, Y, M); bar(t); add_normed(t, Y, M, a.n4, 1e-8f, 1, 0); bar(t); tick(t, 1);
        }
        if (n_need) {
            // rows that need logits, packed
            const float *src = X;
            if (n_need < M) { for (int i = 0; i < n_need; i++) if (i % T == t) memcpy(Y + (size_t)i * D, X + (size_t)need_row[i] * D, D * 4); bar(t); squares_part(t, 0, Y, n_need); bar(t); src = Y; }
            norm_quant(t, src, n_need, norm, 0, 1e-5f, A, 0); bar(t, head_step);
            vocabulary(t, A, n_need, TOP, next); tick(t, 8);
        }
        bar(t); tick(t, 3);
    }
    static __m512 final_logit(__m512 z) {                                          // output multiplier and soft cap: 20 tanh(z * multiplier / 20)
        const __m512 one = _mm512_set1_ps(1), e = exp512(_mm512_mul_ps(z, _mm512_set1_ps(0.19611613513818404f / 10)));
        return _mm512_mul_ps(_mm512_set1_ps(20), _mm512_sub_ps(one, _mm512_div_ps(_mm512_set1_ps(2), _mm512_add_ps(one, e))));
    }
    void vocabulary(int t, const Acts &in, int rows, int k, const int *after = 0) {      // the pieces of head_step
        enum { WORDS = 512 }; alignas(64) static thread_local float y[MAX_POS * WORDS];
        for (int m = 0; m < rows; m++) best[t][m].reset(k), mass[t][m] = 0;
        while (const Piece *p = queue.take(t)) {
            const int first = 16 * p->first, n = 16 * p->strips; sweep(SYMBOLS, head.w, p->first, p->strips, in, rows, y, WORDS);
            for (int m = 0; m < rows; m++) best[t][m].add(y + m * WORDS, first, n);
            if (after) for (int m = 0; m < rows; m++) {
                __m512 sum = _mm512_setzero_ps(); for (int i = 0; i < n; i += 16) sum = _mm512_add_ps(sum, exp512(final_logit(_mm512_load_ps(y + m * WORDS + i))));
                mass[t][m] += _mm512_reduce_add_ps(sum); const int i = after[m] - first; if (i >= 0 && i < n) next_z[m] = y[m * WORDS + i];
            }
        }
        for (int m = 0; m < rows; m++) best[t][m].shrink();
    }
    void merge(int m, int k, int *id, float *v) {                                  // the k best over the threads, in order
        std::vector<std::pair<float, int>> a;
        for (int t = 0; t < T; t++) for (int i = 0; i < best[t][m].n; i++) a.push_back({best[t][m].v[i], best[t][m].id[i]});
        std::partial_sort(a.begin(), a.begin() + k, a.end(), [](auto &x, auto &y) { return Best::before(x.first, x.second, y.first, y.second); });
        for (int i = 0; i < k; i++) id[i] = a[i].second, v[i] = a[i].first;
    }

    // ---- the drafter ---------------------------------------------------------------------------------------------------------------------
    void inject(int t) { START                                                      // features of positions n_draft .. n_draft + M - 1 become keys and values
        if (!t) mark = now();
        for (int m = t; m < M; m += T) set_turn(m, n_draft + m);
        const float *f = feat + (size_t)(n_draft - feat0) * DL * D;
        for (int g = g0(t, DL * DG); g < g0(t + 1, DL * DG); g++) for (int m = 0; m < M; m++) quantize(f + (size_t)m * DL * D + 256 * g, N, m, g);
        bar(t, fc_step); products(t, N, M, Y); bar(t); squares_part(t, 0, Y, M); bar(t); norm_quant(t, Y, M, hnorm, 0, 1e-5f, A, 0);
        for (int l = 0; l < DL; l++) { bar(t, dl[l].kv_only); products(t, A, M, Z); bar(t); put_kv(t, dl[l], Z, M, n_draft); }
        bar(t);
        tick(t, 9);
    }
    void put_kv(int t, DraftLayer &a, float *kv, int rows, int slot) {
        for (int h = 2 * t; h < 2 * t + 2; h++) for (int m = 0; m < rows; m++) { float *k = kv + (size_t)m * 2048 + h * HD; head_norm(k, 1, a.kn); rope(k, m); kv_put(a.kv[h], slot + m, k, k + 1024); }
    }
    // Causal convolution over the block, two taps, a learned kernel per channel plus a predicted one per 16 channels. dyn: [m][side][tap][416]
    void conv(int t, const float *x, float *y, const float *base, const float *dyn, int side) {
        for (int m = 0; m < BLOCK; m++) for (int c = g0(t, DG) * 256; c < g0(t + 1, DG) * 256; c += 16) {
            const float *k = dyn + (size_t)m * 1664 + side * 832 + c / 16, *b = base + (size_t)side * 2 * D + c;
            __m512 v = _mm512_mul_ps(_mm512_add_ps(_mm512_loadu_ps(b), _mm512_set1_ps(k[0])), _mm512_loadu_ps(x + (size_t)m * D + c));
            if (m) v = _mm512_fmadd_ps(_mm512_add_ps(_mm512_loadu_ps(b + D), _mm512_set1_ps(k[416])), _mm512_loadu_ps(x + (size_t)(m - 1) * D + c), v);
            _mm512_storeu_ps(y + (size_t)m * D + c, v);
        }
    }
    void normed(int t, const float *x, const float *w, float *y) {                  // x / rms * w
        squares_part(t, 0, x, BLOCK); bar(t);
        for (int m = 0; m < BLOCK; m++) { const __m512 s = _mm512_set1_ps(rms_inv(m, 0, 1e-5f)); for (int i = g0(t, DG) * 256; i < g0(t + 1, DG) * 256; i += 16) _mm512_storeu_ps(y + (size_t)m * D + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + (size_t)m * D + i), s), _mm512_loadu_ps(w + i))); }
    }
    void quant_all(int t, const float *x, int rows, const Acts &to) { for (int g = g0(t, DG); g < g0(t + 1, DG); g++) for (int m = 0; m < rows; m++) quantize(x + (size_t)m * D + 256 * g, to, m, g); }
    void two(int t, const Matrix &a, const Matrix &b, const Acts &in, int rows, float *y, float *z, long ldy) {                 // a matrix kept as the sum of two
        const long sets = a.strips() / SET, s = sets * t / T * SET, n = sets * (t + 1) / T * SET - s; if (!n) return;
        sweep(SYMBOLS, a.w, s, n, in, rows, y + 16 * s, ldy); sweep(SYMBOLS, b.w, s, n, in, rows, z + 16 * s, ldy);
        for (int m = 0; m < rows; m++) for (long i = 16 * s; i < 16 * (s + n); i += 16) _mm512_storeu_ps(y + m * ldy + i, _mm512_add_ps(_mm512_loadu_ps(y + m * ldy + i), _mm512_loadu_ps(z + m * ldy + i)));
    }
    void draft(int t) {
        START if (!t) mark = now();
        float *E = X, *R = Y, *dyn = CV, *tmp = CV + BLOCK * 1664, *S = Z; const int n = n_draft;                                 // n: position of the anchor
        for (int m = t; m < BLOCK; m += T) embed_row(m ? (int)MASK_TOKEN : anchor, E + (size_t)m * D, false), set_turn(m, n + m);
        bar(t);
        for (int l = 0; l < DL; l++) {
            DraftLayer &a = dl[l]; float *P = H;                                    // P: normed input, [16][D]
            normed(t, E, a.n1, P); bar(t); quant_all(t, P, BLOCK, A); bar(t);
            two(t, a.ca1, a.ca2, A, BLOCK, dyn, tmp, 1664); bar(t); conv(t, P, R, a.ba, dyn, 0); bar(t); quant_all(t, R, BLOCK, A); bar(t, a.in);
            products(t, A, BLOCK, S); bar(t);
            put_kv(t, a, S, BLOCK, n); bar(t, heads_step);
            for (int last = -1; const Piece *p = queue.take(t); last = p->first / 2) {                     // two query heads of the same KV head
                const int pair = p->first; alignas(64) float q[32][HD], o[32][HD]; int w[32]; uint64_t s[32][2]; alignas(64) float x[256];
                for (int i = 0; i < 32; i++) { const int m = i % 16; memcpy(q[i], S + BLOCK * 2048 + (size_t)m * 4096 + (2 * pair + i / 16) * HD, HD * 4); head_norm(q[i], 1, a.qn); rope(q[i], m); w[i] = std::max(draft_lo, n + m - window + 1); s[i][0] = 0xFFFF; s[i][1] = 0; }
                attend(a.kv[pair / 2], std::max(draft_lo, n - window + 1) & ~31, n, n + BLOCK, q[0], 32, w, s, o[0], scratch[t], span, pair / 2 != last);
                for (int m = 0; m < BLOCK; m++) { memcpy(x, o[m], HD * 4); memcpy(x + HD, o[16 + m], HD * 4); quantize(x, O, m, pair); }
            }
            bar(t, a.out); products(t, O, BLOCK, R); bar(t); conv(t, R, P, a.ba, dyn, 1); add_plain(t, E, P); bar(t);
            normed(t, E, a.n2, P); bar(t); quant_all(t, P, BLOCK, A); bar(t);
            two(t, a.cm1, a.cm2, A, BLOCK, dyn, tmp, 1664); bar(t); conv(t, P, R, a.bm, dyn, 0); bar(t); quant_all(t, R, BLOCK, A); bar(t, a.up);
            swiglu(t, A, BLOCK, W); bar(t, a.down); products(t, W, BLOCK, R); bar(t); conv(t, R, P, a.bm, dyn, 1); add_plain(t, E, P); bar(t);
        }
        normed(t, E, dnorm, R); bar(t);
        quant_all(t, R + D, BLOCK - 1, A); bar(t, head_step); tick(t, 10);
        two(t, hp1, hp2, A, BLOCK - 1, HP, HP + BLOCK * RANK, RANK); vocabulary(t, A, BLOCK - 1, DRAFT_TOP); bar(t); tick(t, 11);
        for (int i = t; i < BLOCK - 1; i += T) merge(i, DRAFT_TOP, lat_id + i * DRAFT_TOP, lat_u + i * DRAFT_TOP);
        bar(t);
        for (int i = t; i < BLOCK - 1; i += T) for (int j = 0; j < DRAFT_TOP; j++) {    // score of candidate k after candidate j of the position before
            const int before = i ? lat_id[(i - 1) * DRAFT_TOP + j] : anchor; alignas(64) float p[RANK];
            for (int r = 0; r < RANK; r += 16) _mm512_store_ps(p + r, _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(book[0] + (size_t)before * RANK + r)))), _mm512_set1_ps(bscale[0][before])), _mm512_loadu_ps(HP + (size_t)i * RANK + r)));
            for (int k = 0; k < DRAFT_TOP; k++) {
                const int id = lat_id[i * DRAFT_TOP + k]; __m512 s = _mm512_setzero_ps();
                for (int r = 0; r < RANK; r += 16) s = _mm512_fmadd_ps(_mm512_load_ps(p + r), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(book[1] + (size_t)id * RANK + r)))), s);
                lat_s[(i * DRAFT_TOP + j) * DRAFT_TOP + k] = lat_u[i * DRAFT_TOP + k] + bscale[1][id] * _mm512_reduce_add_ps(s);
            }
        }
        tick(t, 12);
    }
    void add_plain(int t, float *x, const float *y) { for (int m = 0; m < BLOCK; m++) for (int i = g0(t, DG) * 256; i < g0(t + 1, DG) * 256; i += 16) _mm512_storeu_ps(x + (size_t)m * D + i, _mm512_add_ps(_mm512_loadu_ps(x + (size_t)m * D + i), _mm512_loadu_ps(y + (size_t)m * D + i))); }

    // ---- loading -------------------------------------------------------------------------------------------------------------------------
    const Matrix &m(const std::string &n) { auto i = mat.find(n); if (i == mat.end()) die("no matrix", n.c_str()); return i->second; }
    const float *v(const std::string &n) { auto i = vec.find(n); if (i == vec.end()) die("no vector", n.c_str()); return i->second; }
    static int direct(const std::string &path) { const int fd = open(path.c_str(), O_RDONLY | O_DIRECT); if (fd < 0) die("cannot open", path.c_str()); return fd; }      // so that the page cache does not hold a second copy
    static size_t pages(size_t n) { return (n + 4095) & ~(size_t)4095; }
    template <class F> static void parallel(F &&f) { std::vector<std::thread> th; for (int t = 0; t < T; t++) th.emplace_back(f); for (auto &x : th) x.join(); }
    static void read(int fd, uint8_t *to, size_t at, size_t n) {                    // `to` has room for whole pages
        const size_t step = 8u << 20; std::atomic<size_t> next{0};
        parallel([&] { for (size_t a; (a = next.fetch_add(step)) < n;) for (size_t i = a, e = std::min(n, a + step); i < e;) { const ssize_t r = pread(fd, to + i, pages(e - i), at + i); if (r <= 0) die("cannot read the weights"); i += r; } });
    }
    static const uint8_t *rows(const std::string &path, size_t n) {                  // tables of which a run uses few rows: only those take memory
        const int fd = open(path.c_str(), O_RDONLY); if (fd < 0) die("cannot open", path.c_str());
        void *p = mmap(0, n, PROT_READ, MAP_SHARED, fd, 0); if (p == MAP_FAILED) die("cannot map", path.c_str());
        madvise(p, n, MADV_RANDOM); close(fd); return (const uint8_t *)p;
    }
    // The speed of the disk when one thread reads the matrices that may be streamed, bytes a second.
    static double measure(const std::string &dir, const std::vector<Stored> &all) {
        uint8_t *const buffer = (uint8_t *)aligned_alloc(4096, 8u << 20); double bytes = 0; const double start = now(); int files = 0;
        for (const Stored &x : all) if (x.may_stream && bytes < 4e8) { const int fd = direct(dir + "/" + x.file); for (size_t i = 0; i < x.bytes;) { const ssize_t r = pread(fd, buffer, std::min((size_t)8 << 20, pages(x.bytes) - i), x.at + i); if (r <= 0) die("cannot read the weights"); i += r; } bytes += x.bytes; files++; close(fd); }
        free(buffer); return files ? bytes / (now() - start) : 0;
    }
    // Weights to memory. Those to be unpacked come first, the largest of them first: the buffer for their coded form is gone before memory is full.
    void load(const std::string &dir, std::vector<Stored> &all) {
        std::map<std::string, int> fd; size_t total = 0, most = 0, blocks = 0, fast = 0; std::vector<Stored *> order; for (Stored &x : all) if (!fd.count(x.file)) fd[x.file] = direct(dir + "/" + x.file);
        for (Stored &x : all) { blocks += x.blocks(); if (x.unpacked || x.code == PACKED) fast += x.blocks(); if (x.streamed) { most = std::max(most, pages(x.bytes)); continue; } x.to = total; total += pages(x.unpacked ? x.unpacked_bytes() : x.bytes); order.push_back(&x); }
        std::stable_sort(order.begin(), order.end(), [](const Stored *a, const Stored *b) { return a->unpacked != b->unpacked ? a->unpacked : a->unpacked && a->bytes > b->bytes; });
        uint8_t *const base = (uint8_t *)huge(total); uint8_t *const buffer = order[0]->unpacked ? (uint8_t *)huge(pages(order[0]->bytes)) : 0; bool full = buffer;
        for (const Stored *p : order) {
            const Stored &x = *p; Matrix a; a.n_out = x.n_out; a.n_in = x.n_in; Weights &w = a.w; w.code = x.code; w.groups = x.n_in / 256; w.q = base + x.to; w.gap = x.gap; w.side = w.q + x.side; w.at = (const uint32_t *)w.side;
            if (full && !x.unpacked) madvise(buffer, pages(order[0]->bytes), MADV_DONTNEED), full = false;
            if (!x.unpacked) read(fd[x.file], base + x.to, x.at, x.bytes);
            else {
                Weights from = w; from.q = buffer; from.side = buffer + x.side; from.at = (const uint32_t *)from.side; read(fd[x.file], buffer, x.at, x.bytes);
                w.code = PACKED; w.gap = stream_gap(PACKED, x.blocks()); w.side = w.q + w.gap * streams(PACKED); uint32_t *const at = (uint32_t *)w.side; w.at = at;
                const long sets = (a.strips() + SET - 1) / SET, deep = SET / 2 * w.groups; const uint8_t *r = from.side + from.at[0]; uint32_t l = 4 * sets;
                for (long i = 0; i < x.blocks(); i++) { if (i % deep == 0) at[i / deep] = l; l += side_bytes(TABLED, r); r = skip(TABLED, r); }
                if (l + TAIL != x.records) die("bad records in", x.name.c_str());
                std::atomic<long> next{0}; parallel([&] { for (long s; (s = next++) < sets;) ::unpack(SYMBOLS, from, w, s, std::min(deep, x.blocks() - s * deep)); });
            }
            mat[x.name] = a;
        }
        if (full) madvise(buffer, pages(order[0]->bytes), MADV_DONTNEED);
        if (most) {
            uint8_t *const slots = (uint8_t *)huge(most * Stream::SLOTS); weights_bytes = most * Stream::SLOTS;
            for (const Stored &x : all) if (x.streamed) {
                uint8_t *const to = slots + most * (stream.items.size() % Stream::SLOTS); Matrix a; a.n_out = x.n_out; a.n_in = x.n_in; a.disk = stream.items.size();
                a.w.code = x.code; a.w.groups = x.n_in / 256; a.w.q = to; a.w.gap = x.gap; a.w.side = to + x.side; a.w.at = (const uint32_t *)a.w.side; mat[x.name] = a; stream.items.push_back({fd[x.file], x.at, pages(x.bytes), to}); stream_bytes += pages(x.bytes);
            }
        }
        weights_bytes += total; unpacked_share = (double)fast / blocks; for (auto &x : fd) if (!most) close(x.second);
    }
    // PACKED is faster and larger than TABLED, so memory is time. room: bytes for the weights. Matrices are streamed until everything else fits unpacked,
    // but not more than the disk delivers in a round of about 0.3 s with a tenth to spare. The head goes first, a round uses it twice.
    void plan(std::vector<Stored> &all, size_t room, int streamed) {
        std::vector<Stored *> can; size_t need = 0, more = 0, slot = 0; for (Stored &x : all) { need += pages(x.bytes); if (x.code == TABLED) more += pages(x.unpacked_bytes()) - pages(x.bytes); if (x.may_stream) can.push_back(&x), slot = std::max(slot, pages(x.bytes)); }
        const int S = Stream::SLOTS, most = std::min((size_t)(disk_rate * .27 / std::max(slot, (size_t)1)), can.size()) / S * S; int n = streamed < 0 ? 0 : std::min(streamed, (int)can.size()) / S * S;
        const auto taken = [&](int n) { return need - n * slot + (n ? S * slot : 0); };
        if (streamed < 0) while (n < most && taken(n) + more > room) n += S;
        // A long context takes the memory of more matrices than that. Then all attention outputs are streamed, then query projections and gates
        // (the same size; a gate from the disk costs its layer one more step), then the largest matrices that a pass can wait for, the down
        // projections; as few as possible, because every pass reads them again and the disk sets the pace.
        size_t now_ = taken(n);
        if (now_ > room && streamed < 0) {
            n = can.size() / S * S; std::vector<Stored *> more_, gates, big; for (Stored &x : all) if (x.name[0] == 'L' && x.name.size() > 2) { const std::string e = x.name.substr(x.name.size() - 2); if (e == ".q") more_.push_back(&x); if (e == ".g") gates.push_back(&x); if (e == ".d") big.push_back(&x); }
            for (Stored *x : gates) more_.push_back(x);                              // gates after all the queries: a gate from the disk costs its layer one more step
            const size_t one = big.empty() ? 0 : pages(big[0]->bytes); size_t q = 0, k = 0;
            const auto with = [&](size_t q, size_t k) { return need - (n + q) * slot - k * one + S * (k ? one : slot); };
            while (q < more_.size() && with(q, 0) > room) q++;
            while (k < big.size() && with(q, k) > room) k++;
            while ((n + q + k) % S) { if (q < more_.size()) q++; else if (k < big.size()) k++; else break; }      // the reader's slots go round: a pass must take a multiple of them
            now_ = with(q, k);
            if (now_ <= room) { const size_t nq_ = std::min(q, gates.size()), ng_ = q - nq_; for (size_t i = 0; i < nq_; i++) more_[i * gates.size() / nq_]->streamed = true; for (size_t i = 0; i < ng_; i++) gates[i * gates.size() / ng_]->streamed = true; for (size_t i = 0; i < k; i++) big[i * big.size() / k]->streamed = true; extra_streamed = q + k; }
        }
        if (now_ > room) { fprintf(stderr, "engine: the weights take %.2f GB and there is room for %.2f GB\n", now_ / 1e9, room / 1e9); exit(1); }
        for (int i = 0; i < n; i++) can[i * can.size() / n]->streamed = true;
        size_t left = room - now_; std::vector<Stored *> order; for (Stored &x : all) if (x.name == "head") order.push_back(&x);
        for (Stored &x : all) if (x.name != "head") order.push_back(&x);
        for (Stored *x : order) if (x->code == TABLED && !x->streamed) { const size_t e = pages(x->unpacked_bytes()) - pages(x->bytes); if (e <= left) x->unpacked = true, left -= e; }
    }
    // What the numbers of the global layers are like, from a run over varied texts. For each layer and key/value head, by dimension: mean of the keys, largest
    // and root mean square of the keys without it, largest and root mean square of the queries, largest value. The grids of a new context come from it.
    void read_grids(const std::string &dir) {
        const std::string path = dir + "/grids.bin"; FILE *f = fopen(path.c_str(), "rb"); float p[6][HD];
        for (Layer &a : L) if (!a.local) for (far_::Grid &g : a.start) { if (!f || fread(p, sizeof p, 1, f) != 1) die("a long context needs", path.c_str()); far_::make_grid(g, p[0], p[1], p[2], p[4], p[5]); }
        fclose(f); empty();
    }
    double disk_rate = 0, weights_bytes = 0, unpacked_share = 0, stream_bytes = 0; size_t extra_streamed = 0; size_t stride_l = 0, stride_g = 0; int grain = 32; enum { GCHUNK = 64 * HD * 2 }; uint16_t *kv_l = 0, *kv_f = 0; uint8_t *kv_g = 0;      // kv_l, kv_f, kv_g: the ring of the window, the ring and the rest of the global layers; stride_g: global heads; grain: slots in a chunk of one of them, GCHUNK bytes: 32 in BF16, 64 in 8 bits
    // room: bytes that the engine may take in all. streamed: how many matrices each pass reads from the disk, -1 for as many as the plan finds useful.
    int format() const { return compact ? grain << 20 | (int)GCHUNK : (int)GCHUNK; }     // of a saved context
    Engine(const std::string &dir, int cap_, size_t room, int streamed, int back, int compact_) {
        cap = (cap_ + 63) & ~63; compact = compact_ < 0 ? cap > 32768 : compact_ > 0; grain = compact ? (int)far_::SLOTS : 32; static_assert(far_::UNIT == 64 * HD * 2, ""); pool.start(); std::vector<Stored> all; std::map<std::string, size_t> vecs; std::string file;
        FILE *f = fopen((dir + "/index.txt").c_str(), "r"); if (!f) die("cannot open index.txt");
        char kind[16], name[64];
        while (fscanf(f, "%15s", kind) == 1) {
            size_t n, o; Stored x;
            if (!strcmp(kind, "layers")) { if (fscanf(f, "%d", &layers) != 1) die("bad index"); }
            else if (!strcmp(kind, "file")) { if (fscanf(f, "%63s", name) != 1) die("bad index"); file = name; }
            else if (!strcmp(kind, "vec")) { if (fscanf(f, "%63s %zu %zu", name, &n, &o) != 3) die("bad index"); vecs[name] = o; }
            else {
                if (fscanf(f, "%63s %d %d %d %zu %zu %zu %zu %zu", name, &x.code, &x.n_out, &x.n_in, &x.at, &x.bytes, &x.gap, &x.side, &x.records) != 9) die("bad index");
                x.name = name; x.file = file; x.may_stream = *kind == 'd'; all.push_back(x);
            }
        }
        fclose(f);
        // The ring holds the window, the nodes of a pass, and `back` more positions: so far a context can be rewound without reading it again.
        int globals = 0; for (int l = 0; l < layers; l++) globals += l % 4 == 3;
        ring = std::min(cap, (window + 32 + MAX_POS + 31 + std::max(back, 0) + 31) & ~31); span = std::min(cap, window + 32 + MAX_POS + 32) + 32;
        if (compact) fresh = (FAR + 2 * MAX_POS + std::max(back, 0) + 63) & ~63;     // enough for every step back that the window allows
        const size_t heads_l = 2 * (layers - globals) + (vecs.count("D.norm") ? 8 * DL : 0), heads_g = 2 * globals;
        stride_l = (heads_l + 1) * 64 * HD - 32 * HD; stride_g = heads_g;                    // stride_l is not a multiple of 128 KB: the chunks of a head spread over the sets of the L2 cache
        const size_t long_bytes = (size_t)T * (compact ? sizeof(far_::Work) + (size_t)far_::MAX_Q * HD * 8 + 5 * 8192 : cap > span ? (size_t)LONG_Q * HD * 2 + 32 * LONG_BLOCK * 6 + (size_t)LONG_Q * LONG_TAIL * 6 + (size_t)LONG_Q / 32 * 16 * 1024 + LONG_Q * 64 + (size_t)LONG_Q * HD * 8 + 16 * 4288 : 0);
        arena_size = (size_t)(ring / 32) * stride_l * 2 + (size_t)(cap / grain) * heads_g * GCHUNK + 8192 + ((size_t)fresh * heads_g * 2 * HD * 2 + 4096) + ((size_t)60 << 20) + (size_t)32 * 4 * T * span + long_bytes; arena = (char *)huge(arena_size);

        struct stat st; const int fd = direct(dir + "/small.bin"); fstat(fd, &st); float *const small = (float *)huge(st.st_size); read(fd, (uint8_t *)small, 0, st.st_size); close(fd); for (auto &x : vecs) vec[x.first] = small + x.second;
        if (streamed < 0) disk_rate = measure(dir, all);
        const size_t others = arena_size + st.st_size; if (others > room) die("no room for the context"); plan(all, room - others, streamed);
        load(dir, all);
        const int8_t *b = (const int8_t *)rows(dir + "/books.bin", 2 * (size_t)VOCAB * (RANK + 4));
        const size_t one = (size_t)VOCAB * RANK; book[0] = b; bscale[0] = (const float *)(b + one); book[1] = b + one + 4 * VOCAB; bscale[1] = (const float *)(book[1] + one);
        if (!access((dir + "/embed8.bin").c_str(), R_OK)) embed8 = rows(dir + "/embed8.bin", (size_t)VOCAB * EMBED8_ROW);       // 8 bits a weight, if the directory has it
        else embed = rows(dir + "/embed.bin", (size_t)VOCAB * EMBED_ROW);
        L.resize(layers);
        size_t used_l = 0, used_g = 0, used_f = 0;
        kv_l = block<uint16_t>((size_t)(ring / 32) * stride_l); kv_g = block<uint8_t>((size_t)(cap / grain) * stride_g * GCHUNK + 4096);
        kv_f = block<uint16_t>((size_t)fresh * heads_g * 2 * HD);
        auto kv = [&](KV &c) { c.k = kv_l + used_l; c.v = c.k + 32 * HD; used_l += 64 * HD; c.stride = stride_l; c.chunks = ring / 32; };
        auto kvg = [&](Layer &a) { for (int i = 0; i < 2; i++) { KV &c = a.kv[i]; c.k = (uint16_t *)(kv_g + used_g); c.v = c.k + 32 * HD; c.stride = 64 * HD; c.chunks = cap / 32; a.far[i].units = (int8_t *)kv_g + used_g; a.far[i].keys = kv_f + used_f; a.far[i].values = a.far[i].keys + (size_t)fresh * HD; a.far[i].ring = fresh; used_g += (size_t)(cap / grain) * GCHUNK; used_f += (size_t)fresh * 2 * HD; } };
        for (int l = 0; l < layers; l++) { Layer &a = L[l]; const std::string p = "L" + std::to_string(l) + "."; a.q = m(p + "q"); a.g = m(p + "g"); a.k = m(p + "k"); a.v = m(p + "v"); a.o = m(p + "o"); a.gu = m(p + "gu"); a.d = m(p + "d");
            if (mat.count(p + "gu2")) a.gu2 = m(p + "gu2");
            if (mat.count(p + "d2")) a.d2 = m(p + "d2"), a.d2.from = a.d.n_in / 256;
            a.n1 = v(p + "n1"); a.n2 = v(p + "n2"); a.n3 = v(p + "n3"); a.n4 = v(p + "n4"); a.local = l % 4 != 3; if (a.local) kv(a.kv[0]), kv(a.kv[1]); else kvg(a); }
        if (compact) read_grids(dir);
        for (Layer &a : L) {
            a.own_gate = a.q.disk >= 0 && a.g.disk >= 0;                           // a step waits for one matrix from the disk: then the gate has its own
            a.in.add(a.q, 32, 1, 8704, 0); (a.own_gate ? a.gate : a.in).add(a.g, 32, 1, 8704, 4096); a.in.add(a.k, 8, 0, 8704, 8192); a.in.add(a.v, 8, 0, 8704, 8448);
            a.out.add(a.o, 8, 0, D);
            if (!a.gu2.w.q) a.up.add(a.gu, 32, 2, 512); else a.up.add(a.gu, 32, 0, 512), a.up.add(a.gu2, 32, 2, 512, a.gu.n_out / 2);
            a.down.add(a.d, 8, 0, D); if (a.d2.w.q) a.down.add(a.d2, 8, 0, D, MAX_POS * D);
        }
        if (stream.items.size()) stream.start();
        norm = v("norm"); head = m("head"); head_step.add(head, 32, 1, 512); for (int p = 0; p < QH / 2; p++) heads_step.part[p * 2 * T / QH].push_back({0, p, 0, 0, 0, -1});
        if (mat.count("D.fc")) {
            fc = m("D.fc"); hp1 = m("D.hp1"); hp2 = m("D.hp2"); hnorm = v("D.hidden_norm"); dnorm = v("D.norm");
            for (int l = 0; l < DL; l++) { DraftLayer &a = dl[l]; const std::string p = "D" + std::to_string(l) + "."; a.q = m(p + "q"); a.k = m(p + "k"); a.v = m(p + "v"); a.o = m(p + "o"); a.gu = m(p + "gu"); a.d = m(p + "d"); a.ca1 = m(p + "ca1"); a.ca2 = m(p + "ca2"); a.cm1 = m(p + "cm1"); a.cm2 = m(p + "cm2");
                a.n1 = v(p + "n1"); a.n2 = v(p + "n2"); a.qn = v(p + "qn"); a.kn = v(p + "kn"); a.ba = v(p + "ba"); a.bm = v(p + "bm"); for (auto &c : a.kv) kv(c); }
        }
        if (mat.count("D.fc")) {
            fc_step.add(fc, 8, 0, D);
            for (DraftLayer &a : dl) {
                for (Step *s : {&a.kv_only, &a.in}) s->add(a.k, 8, 0, 2048, 0), s->add(a.v, 8, 0, 2048, 1024);
                a.in.add(a.q, 32, 1, 4096, BLOCK * 2048); a.out.add(a.o, 8, 0, D); a.up.add(a.gu, 32, 2, 512); a.down.add(a.d, 8, 0, D);
            }
        }
        for (int i = 0; i < HD / 2; i++) rope_f[i] = 1.f / powf(500000.f, (float)(2 * i) / HD);
        X = block<float>((size_t)MAX_POS * D); Y = block<float>((size_t)MAX_POS * 2 * D); Z = block<float>((size_t)MAX_POS * 6144); H = block<float>(std::max((size_t)BLOCK * D, (size_t)Queue::SHARED * MAX_POS * 256));
        HP = block<float>((size_t)T * BLOCK * 1024 + 2 * BLOCK * RANK); CV = block<float>((size_t)2 * BLOCK * 1664); feat = block<float>((size_t)MAX_POS * DL * D);
        A = acts(DG); O = acts(16); W = acts(FG); N = acts(DL * DG); best = (Best(*)[MAX_POS])block<char>(sizeof(Best) * T * MAX_POS);
        for (int t = 0; t < T; t++) scratch[t] = block<float>((size_t)32 * span);
        for (int t = 0; t < T; t++) if (compact) work[t] = new (block<char>(sizeof(far_::Work))) far_::Work, lq[t] = block<float>((size_t)far_::MAX_Q * HD), lo_[t] = block<float>((size_t)far_::MAX_Q * HD);
        else if (cap > span) {
            Long &g = lng[t]; g.qb = block<uint16_t>((size_t)LONG_Q * HD); g.w = block<uint16_t>(32 * LONG_BLOCK); g.tw = block<uint16_t>((size_t)LONG_Q * LONG_TAIL); g.acc = block<float>((size_t)LONG_Q / 32 * 16 * 256);
            g.ts = block<float>((size_t)LONG_Q * LONG_TAIL); g.s = block<float>(32 * LONG_BLOCK); g.sum = block<__m512>(LONG_Q); lq[t] = block<float>((size_t)LONG_Q * HD); lo_[t] = block<float>((size_t)LONG_Q * HD);
        }
    }
};

extern "C" {
#ifdef TIMED
void gx_lines(uint64_t *out) { memcpy(out, spent, sizeof spent); memcpy(out + T * LINES * 2, passed, sizeof passed); memset(spent, 0, sizeof spent); memset(passed, 0, sizeof passed); }
#endif
void gx_fine(Engine *e, int on) { e->fine = on; }                                     // 15-bit activations, up to 48 nodes a pass, target only: a reference for tests
Engine *gx_open(const char *dir, int cap, size_t room, int streamed) { return new Engine(dir, cap, room, streamed, 2048, 0); }
// compact: 1 keeps the keys and values of the global layers in 8 bits, 0 as BF16, -1 chooses 8 bits for more than 32768 positions.
Engine *gx_open2(const char *dir, int cap, size_t room, int streamed, int back, int compact) { return new Engine(dir, cap, room, streamed, back, compact); }
// What the engine made of the memory: streamed matrices, bytes of weights in memory, share of the weights that are PACKED, speed of the disk in bytes a second.
void gx_plan(Engine *e, double *out) { out[0] = e->stream.items.size(); out[1] = e->weights_bytes; out[2] = e->unpacked_share; out[3] = e->disk_rate; out[4] = e->stream_bytes; out[5] = arena_size; }
int gx_context(Engine *e) { return e->n_ctx; }
// Back to the first n positions. Returns 0 if the rings no longer have what the state at position n needs: then the context has to be read again, or loaded.
int gx_rewind(Engine *e, int n) {
    if (n >= e->n_ctx) return 1;
    if (n == 0) e->high = 0, e->empty();
    const int b = n / Engine::FAR * Engine::FAR; const bool aged = e->compact && b < e->border;                        // some of the slots that then were in BF16 are in 8 bits now
    if (std::max(0, n - e->window + 1) + e->ring < e->high || (aged && (b < e->coarse || b + e->fresh < e->high))) return 0;
    if (aged) e->border = b;
    e->n_ctx = n; e->n_draft = std::min(e->n_draft, n); e->draft_lo = std::min(e->draft_lo, n); e->feat0 = e->n_draft; return 1;
}
// The drafter does without the context so far. For long prompts: it sees a window, so only the end of a prompt has to be injected.
void gx_skip_draft(Engine *e) { e->n_draft = e->feat0 = e->draft_lo = e->n_ctx; }
// 1: the long context takes the arithmetic of the short one (slow, a reference for tests).
void gx_exact(Engine *e, int on) {
    e->exact = on;
    if (on && !e->compact && !e->wide[0] && e->cap > e->span) for (int t = 0; t < T; t++) e->wide[t] = (float *)huge((size_t)32 * (e->cap + 32) * 4);
}
long long gx_long_calls(Engine *e) { return e->long_calls; }
void gx_long_from(int slot) { long_from = slot; }
// A measurement only: an empty context whose next position is n (a multiple of 512), to see what the position alone does to the output.
void gx_seek(Engine *e, int n) { long_from = n; if (e->compact) e->empty(), e->border = e->coarse = n; e->n_ctx = e->n_draft = e->draft_lo = e->feat0 = e->high = n; }
// The state of the context to a directory and back. The region of the global layers only grows, so a save writes the chunks from position `from` on;
// from = 0 writes everything. load: what = 1 reads only the ring and the counters (the global region in memory is that of the file, or a longer one).
enum { MAGIC = 0x676c6d32 }; struct Saved { int magic, n_ctx, n_draft, draft_lo, high, ring, feat0, layers, cap, chunk, border, coarse, fresh; };
void gx_save(Engine *e, const char *dir, int from) {
    const std::string d = dir; if (e->compact) from = from / Engine::FAR * Engine::FAR, from = e->coarse > from ? 0 : from;      // a coarser grid has changed the older slots too
    const size_t c0 = from / e->grain, c1 = ((e->compact ? e->border : e->n_ctx) + e->grain - 1) / e->grain, chunk = Engine::GCHUNK, head = (size_t)(e->cap / e->grain) * chunk;
    if (c1 > c0) for (size_t h = 0; h < e->stride_g; h++) file_io(d + "/global.bin", e->kv_g + h * head + c0 * chunk, h * head + c0 * chunk, (c1 - c0) * chunk, true);
    file_io(d + "/local.bin", e->kv_l, 0, (size_t)(e->ring / 32) * e->stride_l * 2, true);
    file_io(d + "/features.bin", e->feat, 0, (size_t)MAX_POS * DL * D * 4, true); e->recent(d + "/recent.bin", true);
    Saved s = {MAGIC, e->n_ctx, e->n_draft, e->draft_lo, e->high, e->ring, e->feat0, e->layers, e->cap, e->format(), e->border, e->coarse, e->fresh}; file_io(d + "/state.tmp", &s, 0, sizeof s, true); rename((d + "/state.tmp").c_str(), (d + "/state.bin").c_str());
}
int gx_load(Engine *e, const char *dir, int what) {
    const std::string d = dir; Saved s; file_io(d + "/state.bin", &s, 0, sizeof s, false);
    if (s.magic != MAGIC || s.ring != e->ring || s.fresh != e->fresh || s.layers != e->layers || s.n_ctx > e->cap || s.chunk != e->format()) return 0;
    const size_t chunk = Engine::GCHUNK;
    if (e->compact && s.coarse != e->coarse) what = 0;                            // the slots in memory have other grids
    if (what != 1) for (size_t h = 0; h < e->stride_g; h++) file_io(d + "/global.bin", e->kv_g + h * (e->cap / e->grain) * chunk, h * (s.cap / e->grain) * chunk, (size_t)(((e->compact ? s.border : s.n_ctx) + e->grain - 1) / e->grain) * chunk, false);
    file_io(d + "/local.bin", e->kv_l, 0, (size_t)(e->ring / 32) * e->stride_l * 2, false); file_io(d + "/features.bin", e->feat, 0, (size_t)MAX_POS * DL * D * 4, false); e->recent(d + "/recent.bin", false);
    e->border = s.border; e->coarse = s.coarse; e->n_ctx = s.n_ctx; e->n_draft = s.n_draft; e->draft_lo = s.draft_lo; e->high = s.high; e->feat0 = s.feat0; return 1;
}
// M nodes after the committed context. parent[m] < m or -1 for the last committed position. need[m]: return the top 64 logits of node m, in node order.
// Logits are the raw products of the head; the output multiplier and soft cap are applied by the caller.
void gx_forward(Engine *e, int M, const int *tok, const int *parent, const uint8_t *need, int *id, float *logit) {
    if (M < 1 || M > (e->fine ? (int)FINE : (int)MAX_POS) || e->n_ctx + M > e->cap) die("bad pass size");
    if (e->n_ctx - e->feat0 + M > MAX_POS) e->feat0 = e->n_ctx;                     // the drafter is not in use: drop its features
    e->M = M; e->tok = tok; e->n_need = 0; e->high = std::max(e->high, e->n_ctx + M);
    for (int m = 0; m < M; m++) {
        const int p = parent ? parent[m] : m - 1; if (p >= m) die("a node comes before its parent");
        e->see[m][0] = p < 0 ? 0 : e->see[p][0]; e->see[m][1] = p < 0 ? 0 : e->see[p][1]; e->see[m][m >> 6] |= 1ull << (m & 63);
        e->pos[m] = p < 0 ? e->n_ctx : e->pos[p] + 1;
        if (!need || need[m]) e->need_row[e->n_need++] = m;
    }
    e->pool.run([](void *c, int t) { ((Engine *)c)->target(t); }, e);
    for (int i = 0; i < e->n_need; i++) e->merge(i, TOP, id + i * TOP, logit + i * TOP);
}
// The same pass over a text, no tree: logp[m] is the log probability of next[m] after token m, over the whole vocabulary.
void gx_score(Engine *e, int M, const int *tok, const int *next, int *id, float *logit, double *logp) {
    e->next = next; gx_forward(e, M, tok, 0, 0, id, logit); e->next = 0;
    for (int m = 0; m < M; m++) { double s = 0; for (int t = 0; t < T; t++) s += e->mass[t][m]; logp[m] = 20 * tanh(e->next_z[m] * 0.19611613513818404 / 20) - log(s); }
}
// Keep n nodes of the last pass, a path from the context, as the next positions of the context.
void gx_commit(Engine *e, int n, const int *node) {
    for (int i = 0; i < n; i++) if (node && node[i] != i) {
        for (auto &a : e->L) for (int h = 0; h < 2; h++) if (e->compact && !a.local) far_::move(a.far[h], e->n_ctx + node[i], e->n_ctx + i); else kv_move(a.kv[h], e->n_ctx + node[i], e->n_ctx + i);
        const size_t b = (size_t)DL * D; memmove(e->feat + (e->n_ctx - e->feat0 + i) * b, e->feat + (e->n_ctx - e->feat0 + node[i]) * b, b * 4);
    }
    e->n_ctx += n; e->age();
}
// Give the drafter the features of all committed positions. A pass that finds no room for its own features (96 positions) drops the older ones, and then
// the drafter's context begins after them.
void gx_inject(Engine *e) {
    if (e->n_draft < e->feat0) e->n_draft = e->draft_lo = e->feat0;
    while (e->n_draft < e->n_ctx) { e->M = std::min(e->n_ctx - e->n_draft, (int)MAX_POS); e->pool.run([](void *c, int t) { ((Engine *)c)->inject(t); }, e); e->n_draft += e->M; }
    e->feat0 = e->n_ctx;
}
// Drafts for the positions after `token`, which is the first one not yet in the context. ids [15][16], unary [15][16], score [15][16 before][16].
void gx_draft(Engine *e, int token, int *ids, float *unary, float *score) {
    gx_inject(e); e->anchor = token; e->lat_id = ids; e->lat_u = unary; e->lat_s = score;
    if (e->n_ctx + BLOCK > e->cap) die("context is full");
    e->high = std::max(e->high, e->n_ctx + BLOCK);
    e->pool.run([](void *c, int t) { ((Engine *)c)->draft(t); }, e);
}
const float *gx_features(Engine *e) { return e->feat; }
void gx_clock(Engine *e, double *out, int reset) { memcpy(out, e->clock, sizeof e->clock); if (reset) memset(e->clock, 0, sizeof e->clock); }
}
