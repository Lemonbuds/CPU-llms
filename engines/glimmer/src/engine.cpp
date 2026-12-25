// Muse Glimmer 1.5 (INT4) and its DFlash-2 drafter on one x86 socket with AMX, or with AVX-512 and tiles in software (tiles.h). C interface for glimmer.py; four threads.
//
// Target pass: up to 96 new positions (nodes) at once. Nodes may form a tree: each sees the committed context, its ancestors and itself.
// Weights stay in their coded form and are unpacked on the fly (codes.h, sweep.h). Attention runs on AMX: in BF16, and in 8 bits over a long context (far.h).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "same.h"
#include "system.h"
#include "balance.h"
#include "sweep.h"
#include "far.h"
#include "words.h"
#include "stream.h"

#ifndef THREADS
#define THREADS 4                                                                // 2, 4, 8 or 16. All measurements are with 4.
#endif
#ifndef EXTRA
#define EXTRA 0                                                                  // more threads, for a processor with 6, 10 or 12 cores: they take part in the passes that go in stages (free_pass.h)
#endif
#ifdef IN_TURN
static bool helped = EXTRA > 0;                                                  // do they? bench/machine.cpp compares passes with and without them
#else
constexpr bool helped = EXTRA > 0;
#endif
enum { D = 6656, F = 19968, HD = 128, QH = 32, VOCAB = 202048, T = THREADS, ALL = T + EXTRA, HEADS = QH / T, SIDES = T / 2, TOP = 64, BLOCK = 16, DL = 5, RANK = 256, TAPS = 4 * D / 16, MASK_TOKEN = 201818,
       DG = D / 256, FG = F / 256, EMBED_ROW = D / 2 + 4 * DG, EMBED8_ROW = D + 64 };
static_assert(T == 2 || T == 4 || T == 8 || T == 16);                            // HEADS: query heads of a thread, SIDES: threads for a head of keys and values
static const int FEATURE_LAYER[DL] = {2, 14, 26, 38, 50};                        // the drafter reads the inputs of these layers
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
[[noreturn]] static void die(const char *what, const char *name = "") { fprintf(stderr, "engine: %s %s\n", what, name); exit(1); }

// ---- memory ------------------------------------------------------------------------------------------------------------------------
static void *huge(size_t n) { void *const p = system_::region(n); if (!p) die("mmap"); return p; }       // zeroed, large pages where the kernel gives them, touched lazily; system_::unmap(p, n)
// Everything but the weights comes from one region, so that small arrays do not cost a huge page each. Pages are taken when first touched.
static char *arena = 0; static size_t arena_used = 0, arena_size = 0;
template <class X> static X *block(size_t n) {
    n = (n * sizeof(X) + 4095) & ~(size_t)4095; if (arena_used + n + 192 > arena_size) die("arena is full");
    X *p = (X *)(arena + arena_used); arena_used += n + 192; return p;             // 192: arrays start at different offsets in their 4 KB pages
}

// ---- threads: workers spin inside a job and sleep between jobs ---------------------------------------------------------------------------
struct Pool {
    typedef void (*Work)(void *, int);
    struct Job { Work f; void *c; int team; } jobs[4] = {};                        // the last ones, by their number modulo four. team: so many threads do it, and it is over when they are; 0: all, who do not wait for each other, and it is over when one of them says so (free_pass.h)
    std::vector<std::thread> th; alignas(64) std::atomic<uint32_t> seq{0}; alignas(64) std::atomic<int> left{0}; alignas(64) std::atomic<uint32_t> in{0}, epoch{0}; alignas(64) std::atomic<uint32_t> over{0};      // over: the last free job that is
    static void setup(int cpu, bool helps) {
        if (helps) system_::help_on(cpu); else system_::stay_on(cpu);
        if (!tiles_on()) die("the kernel does not grant AMX");
    }
    void start() {
        const std::vector<int> cpu = system_::processors(); far_::crowded = cpu.size() < ALL;
        for (int t = 0; t < ALL; t++) th.emplace_back([this, t, on = cpu[t % cpu.size()]] {
            setup(on, t >= T);
            for (uint32_t seen = 0;;) {
                uint32_t n; Job j;
                while ((n = seq.load(std::memory_order_acquire)) == seen) system_::sleep_while(seq, seen);
                j = jobs[n % 4]; std::atomic_thread_fence(std::memory_order_acquire); if (seq.load(std::memory_order_relaxed) - n > 2) continue;      // overwritten meanwhile: free jobs that are over long ago
                seen = n; if (!j.team) { if (t < T || helped) j.f(j.c, t); } else if (t < j.team) { j.f(j.c, t); if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) system_::wake(left, 1); }
            }
        });
    }
    uint32_t next() const { return seq.load(std::memory_order_relaxed) + 1; }      // number of the next job
    void give(Work f, void *c, int team) { jobs[next() % 4] = {f, c, team}; seq.fetch_add(1, std::memory_order_release); system_::wake(seq, ALL); }
    void run(Work f, void *c, int team = T) {
        left.store(team, std::memory_order_relaxed); give(f, c, team);
        for (int v; (v = left.load(std::memory_order_acquire));) system_::sleep_while(left, v);
    }
    void run_free(Work f, void *c) {
        const uint32_t n = next(); give(f, c, 0);
        for (uint32_t v; (v = over.load(std::memory_order_acquire)) != n;) system_::sleep_while(over, v);
    }
    void gather() { run([](void *, int) {}, 0, ALL); }                             // returns when no thread is in a pass any more, not even one that was absent
    void end_free(uint32_t n) { over.store(n, std::memory_order_release); system_::wake(over, 1); }
    template <class F> void barrier(F &&last) {                                   // the last thread to arrive runs last() before the others go on
        const uint32_t e = epoch.load(std::memory_order_relaxed);
        if (in.fetch_add(1, std::memory_order_acq_rel) + 1 == T) { last(); in.store(0, std::memory_order_relaxed); epoch.store(e + 1, std::memory_order_release); return; }
        for (int i = 0; epoch.load(std::memory_order_acquire) == e; i++) if (i > 32) far_::pause(i);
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
    const float none = -1e30f; __m512 top[32]; for (__m512 &x : top) x = _mm512_set1_ps(none); tile_rows(two ? 16 : nq);
    const int early = std::max(first, std::min(whole, (*std::max_element(lo, lo + nq) + 31) & ~31));                   // [early, whole): every query sees all of it
    for (int p = first, chunk = chunk0; p < n32; p += 32, chunk = after(chunk)) {
        const uint16_t *k0 = c.k + (size_t)chunk * c.stride, *k1 = k0 + K16; float *s = S + p - first;
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int j = 0; j < 4; j++) {
            _tile_loadd(4, qb[0] + 32 * j, HD * 2); _tile_loadd(6, k0 + 512 * j, 64); _tile_dpbf16ps(0, 4, 6); _tile_loadd(7, k1 + 512 * j, 64); _tile_dpbf16ps(1, 4, 7); TILE_FREE(4);
            if (two) { _tile_loadd(5, qb[16] + 32 * j, HD * 2); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); TILE_FREE(5); }
            TILE_FREE(6); TILE_FREE(7);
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
            _tile_loadd(4, w0, row); _tile_loadd(6, v, V2 * 2); _tile_dpbf16ps(0, 4, 6); _tile_loadd(7, v + 32, V2 * 2); _tile_dpbf16ps(1, 4, 7); TILE_FREE(4);
            if (two) { _tile_loadd(5, w1, row); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); TILE_FREE(5); }
            TILE_FREE(6); TILE_FREE(7);
        }
        _tile_stored(0, C[0], 64); _tile_stored(1, C[1], 64); _tile_stored(2, C[2], 64); _tile_stored(3, C[3], 64);
        for (int i = 0; i < nq; i++) { memcpy(out + i * HD + d, C[2 * (i / 16)] + 16 * (i % 16), 64); memcpy(out + i * HD + d + 16, C[2 * (i / 16) + 1] + 16 * (i % 16), 64); }
    }
    tile_rows(16);
    for (int i = 0; i < nq; i++) for (int p = whole; p < end[i]; p += 32) weigh(c, (const uint16_t *)(S + (size_t)i * cap) + p - first, slot[i] + p - whole, std::min(32, end[i] - p), out + i * HD);
}

// The same for a long context: all queries of a thread at once, so that keys and values are read from memory once, in blocks of eight chunks, and the
// scratch memory stays small. The scores are not kept until the largest one is known, so there is no maximum to subtract before the exponential. It is
// not needed: keys and queries are normed, so |score| / sqrt(HD) < 44 and the exponential stays in range. Weights are exp(score / sqrt(HD)) rounded to
// BF16, and the sum of the values is divided by the sum of those rounded weights. In exact arithmetic this is the same softmax; in floating point it
// differs from attend() in the last bits, by no more than attend() differs from exact arithmetic. Sums run in the order of the positions.
enum { LONG_Q = 256, LONG_BLOCK = 8, LONG_TAIL = 32 + MAX_POS + 32 };             // queries of a call, chunks of a block, slots that are not in whole chunks
#ifdef FAR_DUMP
#include <mutex>
// Research hooks (long/kvstudy): the BF16 keys and values of slots at the moment they go to 8 bits, and the queries of chosen passes with what the newest slots
// gave them and with the kernel's result. Off in the normal build.
static FILE *dump_kv = 0, *dump_q = 0; static int dump_on = 0; static std::mutex dump_mu;
#endif
static int long_from = 0;                                                         // a measurement only: the global layers do not look at positions before it
struct Tail { alignas(64) float v[MAX_POS][HD], both[2][32][HD], s[32][LONG_TAIL]; alignas(64) uint16_t w[32][LONG_TAIL], w2[2][32][32]; };      // for a tree: values of the nodes; sums over even and odd positions, scores and weights of 32 queries
struct Long { uint16_t *qb, *w; float *acc; __m512 *sum; Tail *tail; };            // per thread: queries, weights of a block, tile sums, sums of the weights
// Queries [from, to) of a thread, in steps of 32, against the chunks of slots in [first, whole), from one block on. There are nq queries;
// query i is of node i % M and sees the slots from lo[i % M] to before hi[i % M]. In slots [every, until) all queries see everything.
struct Flow { const Long *of; const KV *c; const int *lo, *hi; int M, nq, first, whole, every, until, blocks, block, from, to; };
AI void soon(const void *p, size_t bytes) { for (size_t i = 0; i < bytes; i += 64) _mm_prefetch((const char *)p + i, _MM_HINT_ET0); }      // memory that will be written and is in no cache
AI __m512 exp_weight(__m512 x) {                                                  // exp(x / sqrt(HD)), relative error below 1e-4: the result is rounded to 8 bits
    const __m512 k = _mm512_set1_ps(1.44269504f / 11.3137085f), big = _mm512_set1_ps(12582912.f), y = _mm512_fmadd_ps(x, k, big), f = _mm512_fmsub_ps(x, k, _mm512_sub_ps(y, big));      // the last bits of y are the whole part of x k
    __m512 p = _mm512_set1_ps(0.055170949548482895f); for (float c : {0.2426096349954605f, 0.6932609677314758f, 0.9999281764030457f}) p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(c));
    return _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(p), _mm512_slli_epi32(_mm512_castps_si512(y), 23)));
}
AI __m512i long_weights(const float *s, __m512 &sum, __mmask32 seen = ~0u) {       // of 32 slots of one query, and their sum
    __m512i x = (__m512i)_mm512_cvtne2ps_pbh(exp_weight(_mm512_loadu_ps(s + 16)), exp_weight(_mm512_loadu_ps(s))); if (!__builtin_constant_p(seen)) x = _mm512_maskz_mov_epi16(seen, x);
    sum = _mm512_dpbf16_ps(sum, (__m512bh)x, (__m512bh)_mm512_set1_epi16(0x3f80)); return x;
}
AI uint32_t span32(int from, int to) { return (from <= 0 ? ~0u : from < 32 ? ~0u << from : 0) & (to >= 32 ? ~0u : to > 0 ? (1u << to) - 1 : 0); }      // bits [from, to) of 32
// 32 or 16 queries, batch b of S, against a block. The products with the keys of a chunk and the weights of the chunk before are made side by side.
template <bool TWO, class F> static inline void long_batch(const Flow &m, const uint16_t *const *chunk, int p0, int chunks, uint16_t *w, int b, F &&ask) {
    const Long &S = *m.of; const uint16_t *q0 = S.qb + (size_t)b * 32 * HD, *q1 = q0 + 16 * HD; __m512 *sum = S.sum + 32 * b; alignas(64) float s[2][32][32]; enum { STEP = TWO ? 2 : 1 };
    const int all = m.nq - 32 * b, low = std::min(all, 16), high = std::min(all - 16, 16);         // queries of this batch, and how many the lower and the upper tiles have
    for (int j = 0; j <= chunks; j++) {
        const uint16_t *k = j < chunks ? chunk[j] : 0; const float (*old)[32] = s[~j & 1]; const int p = p0 + 32 * (j - 1); uint16_t *const to = j ? w + (j - 1) * 1024 : 0; const bool part = p < m.every || p + 32 > m.until;
        const auto two = [&](int r) {
            if (!to) return;
            for (int i = r; i < std::min(r + 2, all); i++) _mm512_store_si512(to + 32 * i, __builtin_expect(part, 0) ? long_weights(old[i], sum[i], span32(m.lo[(32 * b + i) % m.M] - p, m.hi[(32 * b + i) % m.M] - p)) : long_weights(old[i], sum[i]));
        };
        if (k) { _tile_zero(0); _tile_zero(1); if (TWO) { _tile_zero(2); _tile_zero(3); } }
        for (int d = 0; d < 4; d++) {
            const int r = 4 * STEP * d; tile_rows(low);
            if (k) { _tile_loadd(4, q0 + 32 * d, HD * 2); _tile_loadd(6, k + 512 * d, 64); _tile_dpbf16ps(0, 4, 6); if (!TWO) TILE_FREE(6); } two(r);
            if (k) { _tile_loadd(7, k + K16 + 512 * d, 64); _tile_dpbf16ps(1, 4, 7); TILE_FREE(4); if (!TWO) TILE_FREE(7); } two(r + 2); ask();
            if (TWO) { tile_rows(high); if (k) { _tile_loadd(5, q1 + 32 * d, HD * 2); _tile_dpbf16ps(2, 5, 6); TILE_FREE(6); } two(r + 4); if (k) { _tile_dpbf16ps(3, 5, 7); TILE_FREE(5); TILE_FREE(7); } two(r + 6); }
        }
        FAR_BAR; if (k) { float *x = s[j & 1][0]; _tile_stored(0, x, 128); _tile_stored(1, x + 16, 128); if (TWO) { _tile_stored(2, x + 512, 128); _tile_stored(3, x + 528, 128); } } FAR_BAR;
    }
    float *acc = S.acc + (size_t)b * 16 * 256;
    for (int d = 0; d < 4; d++, acc += 1024) {
        _tile_loadd(0, acc, 64); _tile_loadd(1, acc + 256, 64); if (TWO) { _tile_loadd(2, acc + 512, 64); _tile_loadd(3, acc + 768, 64); }
        for (int j = 0; j < chunks; j++) {
            const uint16_t *v = chunk[j] + 32 * HD + 64 * d;
            tile_rows(low); _tile_loadd(4, w + j * 1024, 64); _tile_loadd(6, v, V2 * 2); _tile_dpbf16ps(0, 4, 6); _tile_loadd(7, v + 32, V2 * 2); _tile_dpbf16ps(1, 4, 7); TILE_FREE(4);
            if (TWO) { tile_rows(high); _tile_loadd(5, w + j * 1024 + 512, 64); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); TILE_FREE(5); }
            TILE_FREE(6); TILE_FREE(7);
            ask();
        }
        _tile_stored(0, acc, 64); _tile_stored(1, acc + 256, 64); if (TWO) { _tile_stored(2, acc + 512, 64); _tile_stored(3, acc + 768, 64); }
    }
    FAR_BAR; tile_rows(16);
}
// query(i, x): writes query i, HD floats. first: a multiple of 32, not above any lo. whole: also one, not above any hi unless the slots up to there are filled.
template <class Q> static Flow long_begin(const KV &c, int first, int whole, int nq, int M, const int *lo, const int *hi, const Long &S, Q &&query) {
    const int all = (nq + 15) & ~15, batches = (nq + 31) / 32; alignas(64) float x[HD]; soon(S.qb, (size_t)all * HD * 2);
    for (int i = 0; i < nq; i++) { query(i, x); for (int j = 0; j < HD; j += 32) _mm512_storeu_si512(S.qb + (size_t)i * HD + j, (__m512i)_mm512_cvtne2ps_pbh(_mm512_load_ps(x + j + 16), _mm512_load_ps(x + j))); }
    memset(S.qb + (size_t)nq * HD, 0, (size_t)(all - nq) * HD * 2); for (int i = 0; i < all; i++) S.sum[i] = _mm512_setzero_ps();
    soon(S.acc, (size_t)batches * 16 * 256 * 4); memset(S.acc, 0, (size_t)batches * 16 * 256 * 4);
    return {&S, &c, lo, hi, M, nq, first, whole, *std::max_element(lo, lo + M), *std::min_element(hi, hi + M), whole > first ? ((whole - first) / 32 + LONG_BLOCK - 1) / LONG_BLOCK : 0, 0, 0, 32 * batches};
}
#include "window_apple.h"
// W: memory of this thread. between(m, pace) after every block may take queries away from m. fresh: the keys and values are not in the cache yet.
template <class H> static void long_run(const Long &W, Flow &m, H &&between, bool fresh = true) {
    const KV &c = *m.c; const int total = (m.whole - m.first) / 32; int at = (m.first / 32 + m.block * LONG_BLOCK) % c.chunks, asked = fresh ? 0 : 1 << 30; long done = 0; const uint64_t t0 = __rdtsc();
    const auto place = [&](int i) { return c.k + (size_t)(at + i < c.chunks ? at + i : at + i - c.chunks) * c.stride; };       // chunk i of this block or the next one; its values lie behind its keys
#if APPLE_UNIT
    OnUnit *const unit = window_on_unit(); if (unit) columns_of(m, *unit);
#endif
    for (; m.block < m.blocks;) {
        const int p0 = m.first + m.block * LONG_BLOCK * 32, left = total - m.block * LONG_BLOCK, chunks = std::min((int)LONG_BLOCK, left), soon = std::min(2 * LONG_BLOCK, left) * 2 * HD, batches = (m.to - m.from) / 32;
        const uint16_t *chunk[2 * LONG_BLOCK]; for (int i = 0; i < std::min(2 * LONG_BLOCK, left); i++) chunk[i] = place(i);
        const int each = (soon - asked) / (64 * batches) + 1; const auto ask = [&] { for (int i = 0; i < each && asked < soon; i++, asked++) _mm_prefetch((const char *)chunk[asked / (2 * HD)] + asked % (2 * HD) * 64, _MM_HINT_T1); };
#if APPLE_UNIT
        if (unit) block_on_unit(m, chunk, p0, chunks, std::min(2 * LONG_BLOCK, left), *unit); else
#endif
        for (int i = m.from; i < m.to; i += 32) if (m.nq - i > 16) long_batch<true>(m, chunk, p0, chunks, W.w, i / 32, ask); else long_batch<false>(m, chunk, p0, chunks, W.w, i / 32, ask);
        at = (at + chunks) % c.chunks; asked -= chunks * 2 * HD; m.block++; done += batches; between(m, (float)(__rdtsc() - t0) / done);
    }
}
// What a query sees behind the whole chunks in a pass that is a tree: the last positions of the context, slots [whole, base), and its ancestors among the
// nodes, wherever they are. Chunks are formed by position, so that the result is that of a pass in which the ancestors are part of the context, bit for
// bit: a tile product adds up even and odd positions apart from each other, from zero, and then adds both to what it had. So the tiles are used twice for
// [whole, base), once for either sum, the ancestors are added to these, and the two go to `out` at the end of a chunk.
static void long_tree(const Flow &m, int whole, int base, int n, int nq, const uint64_t (*see)[2], float *out) {
    Tail &T_ = *m.of->tail; auto &v = T_.v; auto &both = T_.both; auto &w2 = T_.w2;
    const KV &c = *m.c; const Long &S = *m.of; const int M = m.M, n32 = (n + 31) & ~31, shared = base - whole; const __m512i high = _mm512_set1_epi32(0xFFFF0000);
    int node[MAX_POS][MAX_POS], depth[MAX_POS];                                    // ancestors of node k in order
    uint64_t any[2] = {}; for (int k = 0; k < M; k++) { int e = 0; for (int u = 0; u < 2; u++) { any[u] |= see[k][u]; for (uint64_t x = see[k][u]; x; x &= x - 1) node[k][e++] = 64 * u + __builtin_ctzll(x); } depth[k] = e; }
    for (int u = 0; u < 2; u++) for (uint64_t x = any[u]; x; x &= x - 1) { const int j = 64 * u + __builtin_ctzll(x); const uint16_t *p = v_at(c, base + j); for (int i = 0; i < 8; i++) { const __m512i y = _mm512_loadu_si512(p + 32 * i); _mm512_store_si512(v[j] + 16 * i, (base + j) % 2 ? _mm512_and_si512(y, high) : _mm512_slli_epi32(y, 16)); } }
#if APPLE_UNIT
    OnUnit *const unit = window_on_unit(); if (unit) columns_of(m, *unit);
#endif
    for (int b = 0; b < nq; b += 32) {
        const int rows = std::min(32, nq - b); float *const s = T_.s[0];
        for (int half = 0; half < rows; half += 16) for (int p = whole; p < n32; p += 32) {
#if APPLE_UNIT
            if (unit) { scores_on_unit(k_at(c, p), (b + half) / 16, *unit, s + half * LONG_TAIL + p - whole); continue; }
#endif
            const uint16_t *k = k_at(c, p); _tile_zero(0); _tile_zero(1); tile_rows(std::min(rows - half, 16));
            for (int d = 0; d < 4; d++) { _tile_loadd(4, S.qb + (size_t)(b + half) * HD + 32 * d, HD * 2); _tile_loadd(6, k + 512 * d, 64); _tile_dpbf16ps(0, 4, 6); TILE_FREE(6); _tile_loadd(7, k + K16 + 512 * d, 64); _tile_dpbf16ps(1, 4, 7); TILE_FREE(4); TILE_FREE(7); }
            float *x = s + half * LONG_TAIL + p - whole; _tile_stored(0, x, LONG_TAIL * 4); _tile_stored(1, x + 16, LONG_TAIL * 4);
        }
        FAR_BAR;
        for (int i = 0; i < rows; i++) {
            const int k = (b + i) % M, e = shared + depth[k]; float *x = s + i * LONG_TAIL; uint16_t *w = T_.w[i];
            for (int j = shared; j < e; j++) x[j] = x[shared + node[k][j - shared]];                                       // ancestors come in order
            for (int j = 0; j < e; j += 32) _mm512_store_si512(w + j, long_weights(x + j, S.sum[b + i], span32(m.lo[k] - whole - j, e - j)));
            const __m512i z = _mm512_maskz_mov_epi16(shared ? ~0u >> (32 - shared) : 0, _mm512_load_si512(w)); _mm512_store_si512(w2[0][i], _mm512_maskz_mov_epi16(0x55555555, z)); _mm512_store_si512(w2[1][i], _mm512_maskz_mov_epi16(0xAAAAAAAA, z));
        }
        FAR_BAR;
        if (shared) {
            const uint16_t *y = v_at(c, whole);
            for (int half = 0; half < rows; half += 16) {
#if APPLE_UNIT
                if (unit) { values_on_unit(y, T_.w + half, std::min(rows - half, 16), shared, *unit, both[0] + half, both[1] + half); continue; }
#endif
                tile_rows(std::min(rows - half, 16)); _tile_loadd(4, w2[0][half], 64); _tile_loadd(5, w2[1][half], 64);
                for (int d = 0; d < 4; d++) {
                    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                    _tile_loadd(6, y + 64 * d, V2 * 2); _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(2, 5, 6); TILE_FREE(6); _tile_loadd(7, y + 64 * d + 32, V2 * 2); _tile_dpbf16ps(1, 4, 7); _tile_dpbf16ps(3, 5, 7); TILE_FREE(7);
                    for (int o = 0; o < 2; o++) { float *x = both[o][half] + 32 * d; if (o) { _tile_stored(2, x, HD * 4); _tile_stored(3, x + 16, HD * 4); } else { _tile_stored(0, x, HD * 4); _tile_stored(1, x + 16, HD * 4); } }
                }
            }
        }
        FAR_BAR;
        for (int i = 0; i < rows; i++) {
            const int k = (b + i) % M, e = shared + depth[k]; const uint16_t *w = T_.w[i]; float *o = out + (size_t)(b + i) * HD; __m512 t[2][8];
            for (int h = 0; h < 2; h++) for (int d = 0; d < 8; d++) t[h][d] = shared ? _mm512_load_ps(both[h][i] + 16 * d) : _mm512_setzero_ps();
            for (int j = shared; j < e; j++) {
                const __m512 x = _mm512_castsi512_ps(_mm512_set1_epi32((int)w[j] << 16)); const float *y = v[node[k][j - shared]]; __m512 *to = t[j % 2];
#pragma GCC unroll 8
                for (int d = 0; d < 8; d++) to[d] = _mm512_fmadd_ps(x, _mm512_load_ps(y + 16 * d), to[d]);
                if (j % 32 == 31 || j == e - 1) for (int d = 0; d < 8; d++) _mm512_storeu_ps(o + 16 * d, _mm512_add_ps(_mm512_loadu_ps(o + 16 * d), _mm512_add_ps(t[0][d], t[1][d]))), t[0][d] = t[1][d] = _mm512_setzero_ps();
            }
        }
    }
    tile_rows(16);
}
// Asks for what long_tree works with, before the threads wait for each other.
static void long_soon(const Flow &m, int whole, int n) {
    Tail &x = *m.of->tail; const int wide = ((n + 31) & ~31) - whole; soon(x.v, std::min((int)MAX_POS, wide) * sizeof x.v[0]); soon(x.both, sizeof x.both); soon(x.w2, sizeof x.w2);
    for (int i = 0; i < 32; i++) soon(x.s[i], wide * 4), soon(x.w[i], wide * 2);
    for (int p = whole; p < n; p += 32) for (const uint16_t *k : {k_at(*m.c, p), v_at(*m.c, p)}) for (int i = 0; i < 32 * HD; i += 32) _mm_prefetch((const char *)(k + i), _MM_HINT_T0);
}
static void long_sums(const Long &S, int nq, float *out) {                         // the sums over the whole chunks: out [nq][HD]
    for (int i = 0; i < nq; i++) {
        float *o = out + (size_t)i * HD; const float *acc = S.acc + (size_t)(i / 32) * 16 * 256 + (i % 32 / 16) * 512 + 16 * (i % 16);
        for (int d = 0; d < 4; d++) { memcpy(o + 32 * d, acc + d * 1024, 64); memcpy(o + 32 * d + 16, acc + d * 1024 + 256, 64); }
    }
}
static void long_means(const Long &S, int nq, float *out) {
    for (int i = 0; i < nq; i++) { const __m512 z = _mm512_set1_ps(1.f / _mm512_reduce_add_ps(S.sum[i])); float *o = out + (size_t)i * HD; for (int j = 0; j < HD; j += 16) _mm512_storeu_ps(o + j, _mm512_mul_ps(_mm512_loadu_ps(o + j), z)); }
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
    std::vector<Piece> part[T]; int disk = 0, shared = 0;                          // disk: how many of its matrices a pass reads again
    // Pieces of `cut` strips. At the end of every part the last `fine` of them are cut again, into sets of eight strips, so that the threads finish
    // together; `shared` numbers the pieces that were cut, for steps that need them whole (swiglu).
    void add(const Matrix &a, int cut, int fine, int ldy, int at = 0) {
        const long all = a.strips(), n = (all + cut - 1) / cut; disk += a.disk >= 0;
        for (int t = 0; t < T; t++) for (long i = n * t / T, end = n * (t + 1) / T; i < end; i++) {
            const bool small = end - i <= fine && cut > SET; const long first = i * cut, stop = std::min(all, first + cut), size = small ? (long)SET : (long)cut;
            for (long s = first; s < stop; s += size) part[t].push_back({&a, (int)s, (int)std::min(size, stop - s), at, ldy, small ? shared : -1});
            shared += small;
        }
    }
    // For more than 32 positions and a matrix with so many inputs that their activations do not stay in the second-level cache: the first half of a thread's sets is
    // one piece, for which they come only once (wide.h). The other sets are pieces of their own, so that the threads still finish together.
    void add_half(const Matrix &a, int ldy, int at = 0) {
        const long all = a.strips(), n = (all + SET - 1) / SET; disk += a.disk >= 0;
        for (int t = 0; t < T; t++) {
            const long begin = n * t / T, end = n * (t + 1) / T, half = begin + (end - begin + 1) / 2;
            for (long i = begin, next; i < end; i = next) next = std::max(half, i + 1), part[t].push_back({&a, (int)(i * SET), (int)(std::min(all, next * SET) - i * SET), at, ldy, -1});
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
// A matrix in the files, and what the plan makes of it: it stays as it is, or it is unpacked from TABLED to PACKED, or every pass reads it again.
struct Stored {
    std::string name, file; int code, n_out, n_in; size_t at, bytes, gap, side, records; bool may_stream, streamed = false, unpacked = false; uint8_t *home = 0;       // records: bytes of the table and records of PACKED. home: its place in memory
    long blocks() const { return (long)(n_out / 32) * (n_in / 256); }
    size_t turned() const { return TURN && code == PACKED ? gap * streams(PACKED) : 0; }
    bool coming = false;                                                           // a thread brings it home, while the passes still read it from the disk (give.h)
    bool joined() const { return ONE_STREAM && code != TABLED && (!streamed || coming); }
    size_t unpacked_bytes() const { return stream_gap(PACKED, blocks()) * streams(PACKED) + records; }
    size_t held() const { return unpacked ? unpacked_bytes() : bytes; }            // bytes that it takes in memory
    std::vector<uint32_t> starts;                                                  // where the records of each set begin in the file, for Weights::at, if the matrix comes from the disk again and again
    bool fades = false;                                                            // its place is memory that the system may take back between two passes (fading.h)
    std::vector<uint32_t> table;                                                   // and then Weights::at is here, where a thread that comes late finds it whatever happens to the place
    std::vector<uint16_t> lengths;                                                 // of the records, for the matrix unit (apple.h)
};
// down_wide: `down` for more than 32 positions. gu2 and d2, if a layer has them: the hidden units after those of gu, and the inputs after those of d. So units that matter more can have finer weights.
struct Layer { Matrix q, g, k, v, o, gu, gu2, d, d2; Step in, gate, out, up, down, down_wide; bool own_gate = false; const float *n1, *n2, *n3, *n4; bool local; KV kv[2]; far_::Cache far[2]; far_::Grid start[2]; };      // far: a global layer in a long context, in place of kv; start: its grids for a new context
struct DraftLayer { Matrix q, k, v, o, gu, d; Step kv_only, in, out, up, down, taps[2]; Matrix ca1, ca2, cm1, cm2; const float *n1, *n2, *qn, *kn, *ba, *bm; KV kv[8]; };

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
        if (write) system_::to_disk(fd);
        system_::forget(fd, at, i);                             // the page cache shares the memory limit with the weights
    }
    close(fd);
}
#include "calm.h"
struct FreePass; struct FreeDraft; struct Thrift; struct Fading;
#include "sample_pass.h"
struct Engine {                                                                    // heads_step: the 16 pairs of query heads, work for the queue like the pieces of a matrix
    Pool pool; std::map<std::string, Matrix> mat; std::map<std::string, const float *> vec; int layers = 0, cap = 0, window = 2048;
    std::vector<Layer> L; DraftLayer dl[DL]; Matrix head, fc, hp1, hp2; Step head_step, fc_step, heads_step; Queue queue; Stream stream; const float *norm, *hnorm, *dnorm; const uint8_t *embed, *embed8 = 0; const int8_t *book[2]; const float *bscale[2];
    // The output matrix may come in two: head has the words that the model uses most, with 4 bits a weight, and head2 the others, with 3. Their rows, first those
    // of head, are then in an order of their own: row i belongs to the word word[i], and row_of() is the way back.
    Matrix head2; std::vector<int> word, place; int row_of(int w) const { return place.empty() ? w : place[w]; }
    Step last_kv; bool cut_last = false;                                           // a pass without scores needs only the keys and values of the last layer. cut_last: it stops there
    float rope_f[HD / 2];
    // state
    bool fine = false, compact = false; int n_ctx = 0, n_draft = 0, draft_lo = 0, view = 0, high = 0, ring = 0, span = 0, exact = 0; long long long_calls = 0;   // draft_lo: first position whose features the drafter got; view: first one that it shall see; high: slots ever written; ring: slots of the window region; span: row length of the scratch; exact: old arithmetic at any length
                                                     // committed positions; positions whose features the drafter has
    int border = 0, coarse = 0, fresh = 0; size_t undo = (size_t)16 << 20;         // of the long-context cache: slots before `border` are in 8 bits; it can go back, bit for bit, to positions from `coarse` on; slots of its BF16 ring; most bytes that it keeps for that
    float *feat;                                                                   // [slot - feat0][DL][D] inputs of the feature layers for positions not yet injected
    int feat0 = 0;
    // current pass
    // several contexts in one pass (gx_many): the cache is cut into `contexts` parts of `part_slots` positions, and nodes first_of[s] .. first_of[s + 1] - 1 follow base_of[s] positions of part s
    int contexts = 0, part_slots = 0, first_of[MAX_POS + 1], base_of[MAX_POS], owner[MAX_POS];
    KV part_of(const KV &c, int s) const { const int i = part_slots / 32; const size_t at = (size_t)s * i * c.stride; return {c.k + at, c.v + at, c.stride, i}; }
    Sampling *sampling = 0;                                                         // attention over a long context by a sample of its old slots, if that is wanted (sample_pass.h)
    FreePass *stages = 0;                                                          // passes of the target whose threads do not wait for each other, if they are wanted
    Calm *calm = 0;                                                                // only while another program disturbs them (calm.h)
    bool in_stages() const { return stages && (!calm || calm->away); }
    Fading *fading = 0;                                                            // weights that the system may take back between two passes (fading.h)
    FreeDraft *free_draft = 0; int free_parts = 3;                                 // the drafter in stages too (free_draft.h). free_parts: 1 the drafts, 2 the features of a pass
    Thrift *thrift = 0;                                                            // gives up memory when other programs need it, if that is wanted (give.h)
    int M = 0, want = 0; const int *tok = 0; int pos[MAX_POS]; uint64_t see[MAX_POS][2]; bool chain = true; int lo[MAX_POS]; const uint8_t *need = 0; int need_row[MAX_POS], n_need = 0;
    float *X, *Y, *Z, *H; Long lng[ALL]; float *lq[ALL], *lo_[ALL]; float *wide[T] = {}, *scratch[ALL]; Acts A, O, W, N; alignas(64) float part[T][MAX_POS][16]; alignas(64) float turn[MAX_POS][2][HD / 2]; Best (*best)[MAX_POS]; double clock[16] = {}, mark = 0;
    const int *next = 0; double mass[ALL][MAX_POS]; int by = T;                      // by: threads that have found the best words of the last pass
    float next_z[MAX_POS];         // scoring a text: sum of exp(final logit) per thread, raw logit of the given next token
    // drafter pass
    int anchor = 0, ahead = BLOCK; float *HP, *CV; struct Level { alignas(64) int8_t row[TOP][RANK]; float own[TOP], scale[TOP]; int id[TOP]; } *level;       // the best words for a position by themselves, and their rows of the second table of pairs
    // The small output matrix, if the directory has one: a first look at all words. Only the sets of 128 that hold one of the look[level] best get exact scores.
    // 48, 24 and 12 lose 0.4% of the accepted tokens against exact scores for all words (499 recorded rounds after 127,377 tokens).
    words::Head slim; int look[BLOCK] = {48, 48, 48, 48, 24, 24, 24, 24, 12, 12, 12, 12, 12, 12, 12, 12}; Step look_step, some_step; alignas(64) int8_t look_q[words::N][words::LEVELS][64];

    Acts acts(int groups, int rows = MAX_POS) { Acts a; a.groups = groups; a.fine = &fine; a.q = block<int8_t>(Acts::codes(rows, groups)); a.f = block<float>(Acts::floats(rows, groups)); return a; }
    static int g0(int t, int n) { return n * t / T; }                             // first group of thread t out of n
    void tick(int t, int k) { if (!t) { const double x = now(); clock[k] += x - mark; mark = x; } }
    void finish() { if (queue.s && queue.s->disk) stream.done(queue.s->disk); queue.s = 0; help.open(); flows.open(); if (sampling) sampling->help.open(); }      // the step before this barrier
#ifdef TIMED
    template <class F> void timed(int line, int t, F &&f) { const uint64_t a = __rdtsc(); spent[t][line][0] += a - released; f(); released = __rdtsc(); spent[t][line][1] += released - a; if (!t) passed[line]++; }
    void bar_(int line, int t) { timed(line, t, [&] { pool.barrier([&] { finish(); }); }); }
    void bar_(int line, int t, const Step &next) { timed(line, t, [&] { pool.barrier([&] { finish(); if (next.disk) { const double x = now(); stream.wait(next.disk); clock[13] += now() - x; } queue.fill(next); }); }); }
#else
    void bar(int) { pool.barrier([&] { finish(); }); }
    void bar(int, const Step &next) {                                              // after it the pieces of `next` can be taken
        pool.barrier([&] { finish(); if (next.disk) { const double x = now(); stream.wait(next.disk); clock[13] += now() - x; } queue.fill(next); });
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
    void products(int t, const Acts &in, int rows, float *y) { const apple::Same same; while (const Piece *p = queue.take(t)) { const int n = p->a->w.groups; sweep(SYMBOLS, p->a->w, p->first, p->strips, n == in.groups ? in : in.part(p->a->from, n), rows, y + p->at + 16 * p->first, p->ldy); } }
    int rope_shift = 0;                                                              // added to a position before keys and queries are turned by it: positions of a context that was changed in the middle (edit.h)
    void set_turn(int m, int p) { p += rope_shift; for (int i = 0; i < HD / 2; i++) same::turn(p * rope_f[i], turn[m][0][i], turn[m][1][i]); }      // row m of the pass is position p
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
        alignas(64) float y[MAX_POS][512], h[256]; const apple::Same same;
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
    // The threads of a key/value head share its slots: each takes all queries, 16 heads x up to 16 nodes at a time, over its part of the old slots.
    // The slots from the last multiple of FAR on, and the nodes of the pass, are in BF16: a thread does them for its own heads. No result depends on the
    // number of nodes of a pass or on the shape of their tree, so drafts give the numbers of plain decoding; only no node may stand beyond the next
    // multiple of FAR, where plain decoding would begin to count FAR slots more as old (see generate).
    enum { FAR = far_::FAR, AT_ONCE = far_::MAX_Q / 16 }; far_::Work *work[T] = {}; far_::Help<T> help; far_::Help<T, Flow> flows;
    template <class F> void caches(const F &f) { for (Layer &a : L) if (!a.local) for (far_::Cache &x : a.far) f(x); }
    void empty() {
        border = 0; settle(0);
        for (Layer &a : L) for (int h = 0; h < 2; h++) { far_::Cache &x = a.far[h]; x.grid = a.start[h], x.halves.slots = 0, x.halves.tops.clear(); if (!a.local) far_::steps_for(x, 0, x.halves.steps); }
    }
    // The older slots of the global layers in halves (halves.h), which the attention by a sample needs, or in bytes, as everything else wants them.
    void layout(bool halves) {
        std::vector<far_::Cache *> other; caches([&](far_::Cache &x) { if (x.halves.on != halves) other.push_back(&x); });
        if (other.empty()) return;
        std::atomic<size_t> next{0};
        parallel([&] { for (size_t i; (i = next++) < other.size();) if (halves) far_::to_halves(*other[i], border); else far_::to_bytes(*other[i]); });
    }
    // The grids and the older slots stay what they are now: no way back, bit for bit, to positions before n.
    void settle(int n) { coarse = n; caches([](far_::Cache &x) { x.before.clear(); }); }
    // Does the context that was saved to the file `path` have these grids? Then the numbers of its older slots are these too.
    bool same_grids(const std::string &path) {
        FILE *f = fopen(path.c_str(), "rb"); bool same = f != 0; far_::Grid g;
        if (f) caches([&](far_::Cache &x) { same = same && fread(&g, sizeof g, 1, f) == 1 && !memcmp(&g, &x.grid, sizeof g); }), fclose(f);
        return same;
    }
    int last_change() { int n = coarse; caches([&](far_::Cache &x) { if (x.before.size()) n = std::max(n, x.before.back().first + (int)FAR); }); return n; }       // the border at which a grid became coarser last
    // What coarser grids replaced (far_::Before) is kept while the context can still go back that far (back_to), the latest first, up to `undo` bytes.
    void forget_changes() {
        size_t bytes = 0; int oldest = 0; caches([&](far_::Cache &x) { for (const far_::Before &b : x.before) bytes += b.numbers.size(); });
        for (;;) {
            oldest = cap; caches([&](far_::Cache &x) { if (x.before.size()) oldest = std::min(oldest, x.before[0].first); });
            if (oldest == cap || (oldest + fresh >= high && bytes <= undo)) return;
            coarse = oldest + FAR; caches([&](far_::Cache &x) { while (x.before.size() && x.before[0].first == oldest) bytes -= x.before[0].numbers.size(), x.before.erase(x.before.begin()); });
        }
    }
    void recent(const std::string &path, bool write) {                              // the grids and the BF16 ring of a saved context
        size_t at = 0; if (!compact) return;
        for (Layer &a : L) if (!a.local) for (far_::Cache &x : a.far) file_io(path, &x.grid, at, sizeof x.grid, write), at += sizeof x.grid;
        file_io(path, kv_f, 4096 * (at / 4096 + 1), (size_t)fresh * stride_g * 2 * HD * 2, write);
    }
    void age() {
        for (; compact && border + FAR <= n_ctx; border += FAR) {
#ifdef FAR_DUMP
            if (dump_kv) caches([&](far_::Cache &x) { for (int u = 0; u < FAR / far_::SLOTS; u++) { const int s = (border + far_::SLOTS * u) % x.ring; fwrite(x.keys + (size_t)(s / far_::SLOTS) * far_::HALF, 2, far_::HALF, dump_kv); fwrite(x.values + (size_t)s * HD, 2, (size_t)far_::SLOTS * HD, dump_kv); } });
#endif
            caches([&](far_::Cache &x) { if (far_::age(x, border) && x.packed.on()) coarse = border + FAR; });
        }
        forget_changes();
    }
    template <class F> void far_heads(int t, const Layer &a, const F &gated) {
        enum { LY = 8704, SLOTS = far_::SLOTS, STEP = far_::BLOCK }; const int kv = t / SIDES, side = t % SIDES, units = border / SLOTS, from = std::min(units, long_from / FAR * STEP), all = (units - from) / STEP; const far_::Cache &c = a.far[kv];
        const int u0 = from + all * (SIDES - 1 - side) / SIDES * STEP, u1 = from + all * (SIDES - side) / SIDES * STEP;       // its part of the old slots; the first thread has the latest
        float *Q = lq[t], *P = lo_[t], *R = Z + (size_t)t * MAX_POS * HEADS * HD; far_::Work &W = *work[t];             // R: [pair of heads][m][2][HD]
        bar(t);
        for (int m0 = 0; m0 < M; m0 += AT_ONCE) {
            const int w = std::min((int)AT_ONCE, M - m0), i0 = HEADS * side * w, i1 = i0 + HEADS * w; uint64_t bits[AT_ONCE];
            for (int i = 0; i < 16 * w; i++) { memcpy(Q + (size_t)i * HD, Y + (size_t)(m0 + i % w) * LY + (16 * kv + i / w) * HD, HD * 4); head_norm(Q + (size_t)i * HD, 3.87f, 0); }
            far_::queries(W, c.grid, Q, 16 * w);
            for (int u = units; u * SLOTS < n_ctx + m0 + w; u++) {
                const int old = std::max(0, std::min((int)SLOTS, n_ctx - u * SLOTS)), node = u * SLOTS + old - n_ctx, hide = std::max(0, std::min(old, long_from - u * SLOTS));      // slots of the context in this unit; the first node in it
                for (int m = 0; m < w; m++) { const uint64_t *x = see[m0 + m]; bits[m] = (old > hide ? ~0ull >> (64 - old) & ~0ull << hide : 0) | (old == SLOTS ? 0 : (node < 64 ? x[0] >> node | (node ? x[1] << (64 - node) : 0) : node < 128 ? x[1] >> (node - 64) : 0) << old); }
                far_::near(W, c, u, bits, w, i0, i1);
            }
#ifdef FAR_DUMP
            const bool dq = dump_q && dump_on && m0 == 0; static thread_local float dn[HEADS * AT_ONCE][HD + 1];
            if (dq) for (int i = i0; i < i1; i++) { for (int j = 0; j < HD; j++) dn[i - i0][j] = W.sum[i][j] / c.grid.v[j]; dn[i - i0][HD] = W.total[i]; }
#endif
            far_::Share m = far_::begin(W, c.units, u0, u1 - u0, &c.packed);
            do far_::run(W, m, [&](far_::Share &x, float pace) { help.between(t, x, pace); }), help.close(t); while (help.take(t, m));
            bar(t);
            far_::finish(c.grid, work + SIDES * kv, SIDES, P, i0, i1);
#ifdef FAR_DUMP
            if (dq) {
                float tot[HEADS * AT_ONCE]; for (int i = i0; i < i1; i++) { float x = 0; for (int p = 0; p < SIDES; p++) x += work[SIDES * kv + p]->total[i]; tot[i - i0] = x; }
                const int head[8] = {(int)(&a - &L[0]), kv, side, n_ctx, border, w, i0, i1 - i0}; std::lock_guard<std::mutex> lock(dump_mu);
                fwrite(head, 4, 8, dump_q); fwrite(Q + (size_t)i0 * HD, 4, (size_t)(i1 - i0) * HD, dump_q); fwrite(dn, 4, (size_t)(i1 - i0) * (HD + 1), dump_q); fwrite(P + (size_t)i0 * HD, 4, (size_t)(i1 - i0) * HD, dump_q); fwrite(tot, 4, i1 - i0, dump_q);
            }
#endif
            if (m0 + w < M) bar(t);
            for (int i = i0; i < i1; i++) { const int h = i / w - HEADS * side; memcpy(R + ((size_t)(h / 2) * MAX_POS + m0 + i % w) * 256 + h % 2 * HD, P + (size_t)i * HD, HD * 4); }
        }
        for (int b = 0; b < HEADS / 2; b++) gated(HEADS / 2 * t + b, R + (size_t)b * MAX_POS * 256);
        if (!t) long_calls++;
    }

    // The same by a sample of the old slots (sample_pass.h).
    template <class F> void sampled_heads(int t, const Layer &a, const F &gated) {
        enum { LY = 8704, SLOTS = far_::SLOTS, STEP = far_::BLOCK };
        const int kv = t / SIDES, side = t % SIDES, units = border / SLOTS, first = std::min(units, long_from / FAR * STEP), head = 2 * (int)(&a - &L[0]) + kv;
        const far_::Cache &c = a.far[kv];
        far_::Asked &A = *sampling->asked[kv];
        far_::Work &W = *work[t];
        float *const Q = lq[t], *const P = lo_[t], *const R = Z + (size_t)t * MAX_POS * HEADS * HD;                 // R: [pair of heads][m][2][HD]
        bar(t);
        for (int m0 = 0; m0 < M; m0 += AT_ONCE) {
            const int w = std::min((int)AT_ONCE, M - m0), i0 = HEADS * side * w, i1 = i0 + HEADS * w, all = (16 * w + 31) & ~31;
            const Sampling::View v = {c, see, n_ctx, m0, w, first, units};
            for (int i = i0; i < i1; i++) memcpy(Q + (size_t)i * HD, Y + (size_t)(m0 + i % w) * LY + (16 * kv + i / w) * HD, HD * 4), head_norm(Q + (size_t)i * HD, 3.87f, 0);
            sampling->ask(A, W, v, Q, i0, i1);
            if (i1 == 16 * w) A.nobody(i1);
            sampling->taken[t]->clear(0, all);
            bar(t);                                                               // all queries of the head of keys are ready
            far_::Look m = Sampling::part(v, A, *sampling->taken[t], head, side, 0, all);
            do {
                const uint64_t t0 = __rdtsc();
                long done = 0;
                float pace = 1;
                while (m.block < m.blocks) {                                      // look() comes back early if another thread has nothing left to do
                    far_::look(m, *sampling->own[t].desk, [&](far_::Look &x) { done += (x.to - x.from) / 32, pace = (float)(__rdtsc() - t0) / done; return sampling->help.wanted(t, x, pace); });
                    sampling->help.between(t, m, pace);
                }
                sampling->help.close(t);
            } while (sampling->help.take(t, m));
            bar(t);
            far_::sampled_means(c.grid, c.halves.steps, A, W, sampling->taken + SIDES * kv, SIDES, P, i0, i1);
            if (m0 + w < M) bar(t);
            for (int i = i0; i < i1; i++) { const int h = i / w - HEADS * side; memcpy(R + ((size_t)(h / 2) * MAX_POS + m0 + i % w) * 256 + h % 2 * HD, P + (size_t)i * HD, HD * 4); }
        }
        for (int b = 0; b < HEADS / 2; b++) gated(HEADS / 2 * t + b, R + (size_t)b * MAX_POS * 256);
        if (!t) long_calls++;
    }

    // The attention of a pass over several contexts. A piece of work is one context and one of the two heads of keys, with its 16 heads of queries.
    void heads_of_all(int t, const Layer &a, const float *Y, float *Z) {
        enum { LY = 8704 }; alignas(64) float q[32][HD], o[32][HD], x[256]; int lo[32], to[32], n = 0; uint64_t s[32][2];
        bar(t);
        for (int i = t; i < 2 * contexts; i += T) {
            const int u = i / 2, side = i % 2, m0 = first_of[u], m1 = first_of[u + 1]; if (m0 == m1) continue;
            const KV c = part_of(a.kv[side], u); bool fresh = true;
            for (int m = m0; m < m1; m++) for (int h = 0; h < 16; h++) {
                memcpy(q[n], Y + (size_t)m * LY + (16 * side + h) * HD, HD * 4); head_norm(q[n], 3.87f, 0); if (a.local) rope(q[n], m);
                lo[n] = 0; s[n][0] = see[m][0]; s[n][1] = see[m][1]; to[n] = m * QH + 16 * side + h;
                if (++n < 32 && !(m == m1 - 1 && h == 15)) continue;
                attend(c, 0, base_of[u], base_of[u] + m1 - m0, q[0], n, lo, s, o[0], scratch[t], span, fresh); fresh = false;
                for (int k = 0; k < n; k++) memcpy(Z + (size_t)to[k] * HD, o[k], HD * 4);
                n = 0;
            }
            for (int m = m0; m < m1; m++) for (int pair = 8 * side; pair < 8 * side + 8; pair++) {
                const float *r = Z + (size_t)(m * QH + 2 * pair) * HD, *g = Y + (size_t)m * LY + 4096 + 256 * pair;
                for (int k = 0; k < 256; k += 16) _mm512_store_ps(x + k, _mm512_mul_ps(_mm512_loadu_ps(r + k), sigmoid512(_mm512_loadu_ps(g + k))));
                quantize(x, O.for_(a.o.w), m, pair);
            }
        }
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
            const bool only_kv = l == layers - 1 && !n_need && cut_last;
            norm_quant(t, X, M, a.n1, 1, 1e-5f, A.for_(a.q.w), 0); bar(t, only_kv ? last_kv : a.in); tick(t, 1);
            // Y: q 0..4095, gate 4096..8191, k 8192.., v 8448..8703
            enum { LY = 8704 };
            products(t, A, M, Y); if (a.own_gate && !only_kv) { bar(t, a.gate); products(t, A, M, Y); }
            tick(t, 2); bar(t); tick(t, 3);
            if (t < 2) for (int m = 0; m < M; m++) {
                float *k = Y + (size_t)m * LY + 8192 + HD * t; head_norm(k, 1, 0);
                if (a.local) rope(k, m);
                if (contexts) kv_put(part_of(a.kv[t], owner[m]), pos[m], k, k + 256); else if (compact && !a.local) far_::put(a.far[t], n_ctx + m, k, k + 256); else kv_put(a.kv[t], n_ctx + m, k, k + 256);
            }
            if (only_kv) break;
            // Local layers and short contexts: the queue hands out pairs of query heads. Global layers of a long context: every thread has its own heads, all
            // their queries in one call.
            const int n32 = (n_ctx + M + 31) & ~31, first = a.local ? std::max(long_from, n_ctx - window + 1) & ~31 : 0; const bool far = n32 - first > span;
            const Acts out = O.for_(a.o.w);
            const auto gated = [&](int pair, const float *r) {                     // [m][2][HD] times the gate of the two heads, which make up one group of o's input
                alignas(64) float x[256];
                for (int m = 0; m < M; m++) {
                    const float *g = Y + (size_t)m * LY + 4096 + 256 * pair;
                    for (int i = 0; i < 256; i += 16) _mm512_store_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(r + (size_t)m * 256 + i), sigmoid512(_mm512_loadu_ps(g + i))));
                    quantize(x, out, m, pair);
                }
            };
            if (contexts) heads_of_all(t, a, Y, Z);
            else if (compact && !a.local) { if (a.far[0].halves.on) sampled_heads(t, a, gated); else far_heads(t, a, gated); }
            else if (!exact && (far || (compact && a.local))) {
                enum { WIDE = std::min(32, LONG_Q / HEADS) }; const int h0 = HEADS * t; float *P = lo_[t], *R = Z + (size_t)t * MAX_POS * HEADS * HD; int from[MAX_POS], to[MAX_POS]; bar(t);       // R: [pair of heads][m][2][HD]
                for (int m = 0; m < M; m++) from[m] = a.local ? std::max(long_from, pos[m] - window + 1) : long_from, to[m] = n_ctx + m + 1;
                for (int m0 = 0; m0 < M; m0 += WIDE) {
                    const int w = std::min((int)WIDE, M - m0), nq = HEADS * w, whole = n_ctx & ~31;
                    const Flow mine = long_begin(a.kv[t / SIDES], a.local ? first : long_from & ~31, chain ? (n_ctx + m0 + w + 31) & ~31 : whole, nq, w, from + m0, to + m0, lng[t], [&](int i, float *x) {
                        const int m = m0 + i % w; const float *y = Y + (size_t)m * LY + (h0 + i / w) * HD; if (i + 8 < nq) for (int j = 0; j < HD; j += 16) _mm_prefetch((const char *)(Y + (size_t)(m0 + (i + 8) % w) * LY + (h0 + (i + 8) / w) * HD + j), _MM_HINT_T0);
                        memcpy(x, y, HD * 4); head_norm(x, 3.87f, 0); if (a.local) rope(x, m); }); Flow f = mine;
                    do long_run(lng[t], f, [&](Flow &x, float pace) { flows.between(t, x, pace); }), flows.close(t); while (flows.take(t, f));
                    soon(P, (size_t)nq * HD * 4); if (!chain) long_soon(mine, whole, n_ctx + M);
                    bar(t);
                    long_sums(lng[t], nq, P); if (!chain) long_tree(mine, whole, n_ctx, n_ctx + M, nq, see + m0, P);
                    long_means(lng[t], nq, P); if (m0 + w < M) bar(t);
                    for (int i = 0; i < nq; i++) memcpy(R + ((size_t)(i / w / 2) * MAX_POS + m0 + i % w) * 256 + i / w % 2 * HD, P + (size_t)i * HD, HD * 4);
                }
                for (int b = 0; b < HEADS / 2; b++) gated(HEADS / 2 * t + b, R + (size_t)b * MAX_POS * 256);
                if (!t && !a.local) long_calls++;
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
            squares_part(t, 1, Y, M); bar(t); add_normed(t, Y, M, a.n2, 1e-8f, 1, 0); bar(t); norm_quant(t, X, M, a.n3, 1, 1e-5f, A.for_(a.gu.w), 0); bar(t, a.up); tick(t, 1);
            swiglu(t, A, M, W.for_(a.d.w)); tick(t, 6); bar(t, M > 32 ? a.down_wide : a.down); tick(t, 3);
            products(t, W, M, Y); tick(t, 7); bar(t); tick(t, 3);
            if (a.d2.w.q) for (int m = 0; m < M; m++) for (int i = g0(t, DG) * 256; i < g0(t + 1, DG) * 256; i += 16) { float *y = Y + (size_t)m * D + i; _mm512_storeu_ps(y, _mm512_add_ps(_mm512_loadu_ps(y), _mm512_loadu_ps(y + (size_t)MAX_POS * D))); }
            squares_part(t, 1, Y, M); bar(t); add_normed(t, Y, M, a.n4, 1e-8f, 1, 0); bar(t); tick(t, 1);
        }
        if (n_need) {
            // rows that need logits, packed
            const float *src = X;
            if (n_need < M) { for (int i = 0; i < n_need; i++) if (i % T == t) memcpy(Y + (size_t)i * D, X + (size_t)need_row[i] * D, D * 4); bar(t); squares_part(t, 0, Y, n_need); bar(t); src = Y; }
            norm_quant(t, src, n_need, norm, 0, 1e-5f, A.for_(head.w), 0); bar(t, head_step);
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
        const apple::Same same;
        while (const Piece *p = queue.take(t)) {
            const int first = p->at + 16 * p->first, n = 16 * p->strips; sweep(SYMBOLS, p->a->w, p->first, p->strips, in, rows, y, WORDS);
            for (int m = 0; m < rows; m++) best[t][m].add(y + m * WORDS, first, n);
            if (after) for (int m = 0; m < rows; m++) {
                __m512 sum = _mm512_setzero_ps(); for (int i = 0; i < n; i += 16) sum = _mm512_add_ps(sum, exp512(final_logit(_mm512_load_ps(y + m * WORDS + i))));
                mass[t][m] += _mm512_reduce_add_ps(sum); const int i = row_of(after[m]) - first; if (i >= 0 && i < n) next_z[m] = y[m * WORDS + i];
            }
        }
        for (int m = 0; m < rows; m++) best[t][m].shrink();
    }
    void merge(int m, int k, int *id, float *v, int threads = T) {                 // the k best over the threads, in order
        std::vector<std::pair<float, int>> a;
        for (int t = 0; t < threads; t++) for (int i = 0; i < best[t][m].n; i++) a.push_back({best[t][m].v[i], best[t][m].id[i]});
        std::partial_sort(a.begin(), a.begin() + k, a.end(), [](auto &x, auto &y) { return Best::before(x.first, x.second, y.first, y.second); });
        for (int i = 0; i < k; i++) id[i] = word.empty() ? a[i].second : word[a[i].second], v[i] = a[i].first;
    }

    // ---- the drafter ---------------------------------------------------------------------------------------------------------------------
    void inject(int t) { START                                                      // features of positions n_draft .. n_draft + M - 1 become keys and values
        if (!t) mark = now();
        for (int m = t; m < M; m += T) set_turn(m, n_draft + m);
        const float *f = feat + (size_t)(n_draft - feat0) * DL * D; const Acts all = N.for_(fc.w), states = A.for_(dl[0].k.w);
        for (int g = g0(t, DL * DG); g < g0(t + 1, DL * DG); g++) for (int m = 0; m < M; m++) quantize(f + (size_t)m * DL * D + 256 * g, all, m, g);
        bar(t, fc_step); products(t, all, M, Y); bar(t); squares_part(t, 0, Y, M); bar(t); norm_quant(t, Y, M, hnorm, 0, 1e-5f, states, 0);
        for (int l = 0; l < DL; l++) { bar(t, dl[l].kv_only); products(t, states, M, Z); bar(t); put_kv(t, dl[l], Z, M, n_draft); }
        bar(t);
        tick(t, 9);
    }
    void put_kv(int t, DraftLayer &a, float *kv, int rows, int slot) {
        for (int h = 8 * t / T; h < 8 * (t + 1) / T; h++) for (int m = 0; m < rows; m++) { float *k = kv + (size_t)m * 2048 + h * HD; head_norm(k, 1, a.kn); rope(k, m); kv_put(a.kv[h], slot + m, k, k + 1024); }
    }
    // Causal convolution over the block, two taps, a learned kernel per channel plus a predicted one per 16 channels. dyn: [m][side][tap][416], and another
    // such array behind it: the predicted kernel is the sum of the two.
    void conv(int t, const float *x, float *y, const float *base, const float *dyn, int side) {
        for (int m = 0; m < ahead; m++) for (int c = g0(t, DG) * 256; c < g0(t + 1, DG) * 256; c += 16) {
            const float *k = dyn + (size_t)m * TAPS + side * TAPS / 2 + c / 16, *k2 = k + BLOCK * TAPS, *b = base + (size_t)side * 2 * D + c; enum { NEXT = TAPS / 4 };
            __m512 v = _mm512_mul_ps(_mm512_add_ps(_mm512_loadu_ps(b), _mm512_set1_ps(k[0] + k2[0])), _mm512_loadu_ps(x + (size_t)m * D + c));
            if (m) v = _mm512_fmadd_ps(_mm512_add_ps(_mm512_loadu_ps(b + D), _mm512_set1_ps(k[NEXT] + k2[NEXT])), _mm512_loadu_ps(x + (size_t)(m - 1) * D + c), v);
            _mm512_storeu_ps(y + (size_t)m * D + c, v);
        }
    }
    void normed(int t, const float *x, const float *w, float *y) {                  // x / rms * w
        squares_part(t, 0, x, ahead); bar(t);
        for (int m = 0; m < ahead; m++) { const __m512 s = _mm512_set1_ps(rms_inv(m, 0, 1e-5f)); for (int i = g0(t, DG) * 256; i < g0(t + 1, DG) * 256; i += 16) _mm512_storeu_ps(y + (size_t)m * D + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + (size_t)m * D + i), s), _mm512_loadu_ps(w + i))); }
    }
    void quant_all(int t, const float *x, int rows, const Acts &to) { for (int g = g0(t, DG); g < g0(t + 1, DG); g++) for (int m = 0; m < rows; m++) quantize(x + (size_t)m * D + 256 * g, to, m, g); }
    void two(int t, const Matrix &a, const Matrix &b, const Acts &in, int rows, float *y, float *z, long ldy) {                 // a matrix kept as the sum of two
        const long sets = a.strips() / SET, s = sets * t / T * SET, n = sets * (t + 1) / T * SET - s; if (!n) return;
        sweep(SYMBOLS, a.w, s, n, in, rows, y + 16 * s, ldy); sweep(SYMBOLS, b.w, s, n, in, rows, z + 16 * s, ldy);
        for (int m = 0; m < rows; m++) for (long i = 16 * s; i < 16 * (s + n); i += 16) _mm512_storeu_ps(y + m * ldy + i, _mm512_add_ps(_mm512_loadu_ps(y + m * ldy + i), _mm512_loadu_ps(z + m * ldy + i)));
    }
    // Every thread has its part of the channels, so only the matrices, the attention and the sums of squares need the work of the other threads.
    void draft(int t) {
        START if (!t) mark = now();
        float *E = X, *R = Y, *P = H, *dyn = CV, *S = Z, *const o = lo_[t]; const int n = n_draft, low = std::max(draft_lo, std::min(view, n));      // n: position of the anchor
        for (int m = t; m < ahead; m += T) embed_row(m ? (int)MASK_TOKEN : anchor, E + (size_t)m * D, false), set_turn(m, n + m);
        int from[BLOCK], to[BLOCK]; for (int m = 0; m < ahead; m++) from[m] = std::max(low, n + m - window + 1), to[m] = n + ahead;                      // the block sees all of itself
        bar(t);
        for (int l = 0; l < DL; l++) {
            DraftLayer &a = dl[l];
            normed(t, E, a.n1, P); quant_all(t, P, ahead, A.for_(a.ca1.w)); bar(t, a.taps[0]);
            products(t, A, ahead, dyn); bar(t); conv(t, P, R, a.ba, dyn, 0); quant_all(t, R, ahead, A.for_(a.q.w)); bar(t, a.in);
            products(t, A, ahead, S); bar(t);
            put_kv(t, a, S, ahead, n); bar(t, heads_step);
            for (int last = -1; const Piece *p = queue.take(t); last = p->first / 2) {                     // two query heads of the same KV head
                const int pair = p->first;
                Flow f = long_begin(a.kv[pair / 2], from[0] & ~31, (n + ahead + 31) & ~31, 2 * ahead, ahead, from, to, lng[t], [&](int i, float *x) {
                    const int m = i % ahead; memcpy(x, S + BLOCK * 2048 + (size_t)m * 4096 + (2 * pair + i / ahead) * HD, HD * 4); head_norm(x, 1, a.qn); rope(x, m); });
                long_run(lng[t], f, [](Flow &, float) {}, pair / 2 != last); long_sums(lng[t], 2 * ahead, o); long_means(lng[t], 2 * ahead, o);
                for (int m = 0; m < ahead; m++) { alignas(64) float x[2 * HD]; memcpy(x, o + m * HD, HD * 4); memcpy(x + HD, o + (ahead + m) * HD, HD * 4); quantize(x, O.for_(a.o.w), m, pair); }
            }
            bar(t, a.out); products(t, O, ahead, R); bar(t); conv(t, R, P, a.ba, dyn, 1); add_plain(t, E, P);
            normed(t, E, a.n2, P); quant_all(t, P, ahead, A.for_(a.cm1.w)); bar(t, a.taps[1]);
            products(t, A, ahead, dyn); bar(t); conv(t, P, R, a.bm, dyn, 0); quant_all(t, R, ahead, A.for_(a.gu.w)); bar(t, a.up);
            swiglu(t, A, ahead, W.for_(a.d.w)); bar(t, a.down); products(t, W, ahead, R); bar(t); conv(t, R, P, a.bm, dyn, 1); add_plain(t, E, P);
        }
        normed(t, E, dnorm, R); bar(t);
        tick(t, 10); find_words(t, R + D); tick(t, 12);
    }
    void find_words(int t, const float *R) {                                       // the best words of every level, from the drafter's normed states
        const bool alike = trellis(head.w.code) == trellis(hp1.w.code);           // the output matrix and the table of pairs take the states in the same form: mixed, or as they are
        const Acts pairs = A.for_(hp1.w), words = alike ? pairs : W.part(0, DG).for_(head.w);
        quant_all(t, R, ahead - 1, pairs); if (!alike) quant_all(t, R, ahead - 1, words);
        if (slim.n && look[0]) first_look(t, R); else bar(t, head_step);
        two(t, hp1, hp2, pairs, ahead - 1, HP, HP + BLOCK * RANK, RANK); vocabulary(t, words, ahead - 1, TOP); bar(t); tick(t, 11);
        for (int i = t; i < ahead - 1; i += T) {
            Level &a = level[i]; merge(i, TOP, a.id, a.own);
            for (int k = 0; k < TOP; k++) _mm_prefetch((const char *)book[1] + (size_t)a.id[k] * RANK, _MM_HINT_T0);
            for (int k = 0; k < TOP; k++) memcpy(a.row[k], book[1] + (size_t)a.id[k] * RANK, RANK), a.scale[k] = bscale[1][a.id[k]];
        }
    }
    void first_look(int t, const float *R) {                                       // ends with the barrier after which the pieces of some_step can be taken
        uint16_t *const x = (uint16_t *)scratch[t]; float *const y = H; alignas(64) float z[words::LEVELS][words::WORDS];
        for (int m = 0; m < ahead - 1; m++) for (int i = 0; i < D; i += 32) _mm512_store_si512(x + m * D + i, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(R + (size_t)m * D + i + 16), _mm512_loadu_ps(R + (size_t)m * D + i)));
        memset(x + (size_t)(ahead - 1) * D, 0, (size_t)(BLOCK - ahead + 1) * D * 2); words::project(slim, x, y, g0(t, words::PANELS), g0(t + 1, words::PANELS)); bar(t);
        for (int m = t; m < BLOCK; m += T) words::codes(y + m * words::R, look_q[0][0], m);
        bar(t, look_step); for (int m = 0; m < ahead - 1; m++) best[t][m].reset(look[m]);
        tile_rows(ahead - 1);
        while (const Piece *p = queue.take(t)) for (int s = p->first; s < p->first + p->strips; s++) { words::scores(slim, look_q[0][0], s, z[0]); for (int m = 0; m < ahead - 1; m++) best[t][m].add(z[m], s * words::WORDS, words::WORDS); }
        tile_rows(16); for (int m = 0; m < ahead - 1; m++) best[t][m].shrink();
        bar(t); if (!t) choose(); bar(t, some_step);
    }
    void choose() {
        const int sets = (head.strips() + SET - 1) / SET; std::vector<uint8_t> in(sets + (head2.strips() + SET - 1) / SET); std::vector<float> v; int n = 0, k = 0;      // the sets of head, then those of head2
        for (int m = 0; m < ahead - 1; m++) {
            v.clear(); for (int t = 0; t < T; t++) v.insert(v.end(), best[t][m].v, best[t][m].v + best[t][m].n);
            std::nth_element(v.begin(), v.begin() + look[m] - 1, v.end(), std::greater<float>()); const float low = v[look[m] - 1];
            for (int t = 0; t < T; t++) for (int i = 0; i < best[t][m].n; i++) if (best[t][m].v[i] >= low) {
                const int r = row_of(best[t][m].id[i]); uint8_t &x = in[r < head.n_out ? r / (16 * SET) : sets + (r - head.n_out) / (16 * SET)]; n += !x; x = 1;
            }
        }
        for (auto &p : some_step.part) p.clear();
        for (int s = 0; s < (int)in.size(); s++) if (in[s]) {
            const bool second = s >= sets; const Matrix &a = second ? head2 : head; const int first = (second ? s - sets : s) * SET;
            some_step.part[k++ * T / n].push_back({&a, first, (int)std::min((long)SET, a.strips() - first), second ? head.n_out : 0, 512, -1});
        }
    }
    // The `keep` best words of a level after the word `before`, best first, with their log probabilities at a temperature.
    void children(int l, int before, float temperature, int keep, int *id, float *lp) const {
        const Level &a = level[l]; alignas(64) float p[RANK], s[TOP]; int o[TOP]; __m512 top = _mm512_set1_ps(-INFINITY), sum = _mm512_setzero_ps(); const __m512 scale = _mm512_set1_ps(bscale[0][before]), cold = _mm512_set1_ps(1 / temperature);
        for (int r = 0; r < RANK; r += 16) _mm512_store_ps(p + r, _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(book[0] + (size_t)before * RANK + r)))), scale), _mm512_loadu_ps(HP + (size_t)l * RANK + r)));
        for (int k = 0; k < TOP; k++) {
            __m512 x = _mm512_setzero_ps(); for (int r = 0; r < RANK; r += 16) x = _mm512_fmadd_ps(_mm512_load_ps(p + r), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i *)(a.row[k] + r)))), x);
            s[k] = std::fma(a.scale[k], _mm512_reduce_add_ps(x), a.own[k]); o[k] = k;
        }
        for (int k = 0; k < TOP; k += 16) top = _mm512_max_ps(top, _mm512_load_ps(s + k)); const float most = _mm512_reduce_max_ps(top);
        for (int k = 0; k < TOP; k += 16) { const __m512 x = _mm512_mul_ps(_mm512_sub_ps(_mm512_load_ps(s + k), _mm512_set1_ps(most)), cold); sum = _mm512_add_ps(sum, exp512_small(x)); _mm512_store_ps(s + k, x); }
        const float all = same::log(_mm512_reduce_add_ps(sum)); std::partial_sort(o, o + keep, o + TOP, [&](int i, int j) { return s[i] > s[j] || (s[i] == s[j] && i < j); });
        for (int i = 0; i < keep; i++) id[i] = a.id[o[i]], lp[i] = s[o[i]] - all;
    }
    void add_plain(int t, float *x, const float *y) { for (int m = 0; m < ahead; m++) for (int i = g0(t, DG) * 256; i < g0(t + 1, DG) * 256; i += 16) _mm512_storeu_ps(x + (size_t)m * D + i, _mm512_add_ps(_mm512_loadu_ps(x + (size_t)m * D + i), _mm512_loadu_ps(y + (size_t)m * D + i))); }

    // ---- loading -------------------------------------------------------------------------------------------------------------------------
    const Matrix &m(const std::string &n) { auto i = mat.find(n); if (i == mat.end()) die("no matrix", n.c_str()); return i->second; }
    const float *v(const std::string &n) { auto i = vec.find(n); if (i == vec.end()) die("no vector", n.c_str()); return i->second; }
    static int direct(const std::string &path) { const int fd = system_::open_direct(path.c_str()); if (fd < 0) die("cannot open", path.c_str()); return fd; }      // so that the page cache does not hold a second copy
    static size_t pages(size_t n) { return (n + 4095) & ~(size_t)4095; }
    static int &helpers() { static thread_local int n = T; return n; }              // threads that parallel() starts for the thread that asks: fewer beside a pass
    template <class F> static void parallel(F &&f) { std::vector<std::thread> th; for (int t = helpers(); t > 0; t--) th.emplace_back(f); for (auto &x : th) x.join(); }
    static void read(int fd, uint8_t *to, size_t at, size_t n, size_t turned = 0) {    // `to` has room for whole pages. turned: bytes at the start for turn_over() in codes.h
        const size_t step = 8u << 20; std::atomic<size_t> next{0};
        parallel([&] { for (size_t a; (a = next.fetch_add(step)) < n;) for (size_t i = a, e = std::min(n, a + step); i < e;) { const ssize_t r = pread(fd, to + i, pages(e - i), at + i); if (r <= 0) die("cannot read the weights"); i += r; if (i >= e && a < turned) turn_over(to + a, std::min(e, turned) - a); } });
    }
    static void read_joined(int fd, const Stored &x, uint8_t *to) {                  // all streams of the matrix to one
        const size_t step = 8u << 20; std::atomic<size_t> next{0};
        parallel([&] {
            uint8_t *const piece = (uint8_t *)aligned_alloc(4096, step);
            for (size_t a; (a = next.fetch_add(step)) < x.bytes;) {
                const size_t n = std::min(x.bytes - a, step);
                for (size_t i = 0; i < n;) { const ssize_t r = pread(fd, piece + i, pages(n - i), x.at + a + i); if (r <= 0) die("cannot read the weights"); i += r; }
                join(x.code, x.gap, x.blocks(), piece, a, a + n, to);
            }
            free(piece);
        });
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
    std::vector<Stored> stored; std::string folder; std::map<std::string, int> files; uint8_t *slots = 0; size_t slot = 0;      // the matrices in the order of the index, which is that of a pass; open files; the reader's slots and their size
    int file(const std::string &name) { auto i = files.find(name); return i != files.end() ? i->second : files[name] = direct(folder + "/" + name); }
    // How a matrix lies at home.
    static Weights lying(const Stored &x) {
        Weights w; w.groups = x.n_in / 256; w.q = x.home; const size_t gap = stream_gap(PACKED, x.blocks());
        if (x.unpacked) w.code = PACKED, w.lie(gap, ONE_STREAM), w.side = w.q + gap * streams(PACKED); else w.code = x.code, w.lie(x.gap, x.joined()), w.side = w.q + x.side;
        w.at = (const uint32_t *)w.side; return w;
    }
    // Its numbers from the disk to that place. buffer: room for the coded form of one that is to be unpacked.
    void fill(const Stored &x, uint8_t *buffer = 0) {
        if (x.joined()) read_joined(file(x.file), x, x.home);
        else if (!x.unpacked) read(file(x.file), x.home, x.at, x.bytes, x.turned());
        else {
            const bool own = !buffer; if (own) buffer = (uint8_t *)huge(pages(x.bytes));
            Weights from, w = lying(x); from.code = x.code; from.groups = w.groups; from.q = buffer; from.lie(x.gap, x.joined()); from.side = buffer + x.side; from.at = (const uint32_t *)from.side; read(file(x.file), buffer, x.at, x.bytes);
            uint32_t *const at = (uint32_t *)w.side;
            const long sets = (x.n_out / 16 + SET - 1) / SET, deep = SET / 2 * w.groups; const uint8_t *r = from.side + from.at[0]; uint32_t l = 4 * sets;
            for (long i = 0; i < x.blocks(); i++) { if (i % deep == 0) at[i / deep] = l; l += side_bytes(TABLED, r); r = skip(TABLED, r); }
            if (l + TAIL != x.records) die("bad records in", x.name.c_str());
            std::atomic<long> next{0}; parallel([&] { for (long s; (s = next++) < sets;) ::unpack(SYMBOLS, from, w, s, std::min(deep, x.blocks() - s * deep)); });
            if (own) system_::unmap(buffer, pages(x.bytes));
        }
    }
    // A matrix to its place in memory: its numbers, and what kernels want to know about them. Passes may go on meanwhile. settle: they use it there from now on.
    void prepare(Stored &x, uint8_t *buffer = 0) {
        fill(x, buffer);
        const Weights w = lying(x); const long strips = x.n_out / 16, sets = (strips + SET - 1) / SET;
        if (x.fades) x.table.assign(w.at, w.at + sets);
#if APPLE_UNIT
        if (apple::there() && w.code == PACKED) {
            x.lengths.resize(sets * w.groups * 2); std::atomic<long> next{0};
            parallel([&] { for (long s; (s = next++) < sets;) apple::lengths(w, s, (int)std::min((long)SET, strips - s * SET) / 2, x.lengths.data()); });
        }
#endif
    }
    void settle(const Stored &x) {
        Matrix a; a.n_out = x.n_out; a.n_in = x.n_in; a.w = lying(x);
        if (x.fades) a.w.at = x.table.data();
#if APPLE_UNIT
        if (x.lengths.size()) a.w.length = x.lengths.data();
#endif
        mat[x.name] = a;
        keep(x.home, pages(x.held()));
    }
    void bring(Stored &x, uint8_t *buffer = 0) { prepare(x, buffer); settle(x); }
    // Memory that the system cannot take for other programs (gx_hold, give.h): the matrices at home, the reader's slots, the work space, and of the long context what
    // is filled.
    enum Hold { LOOSE, HELD, ENOUGH } hold = LOOSE;                                // ENOUGH: the system did not allow more than what is held by now
    std::vector<std::pair<const void *, size_t>> lasting;                          // tables that every pass reads
    size_t filled = 0;                                                             // bytes that are held of every head of the long context
    void keep(const void *p, size_t n) {
        if (hold != HELD || system_::hold(p, n, true)) return;
        fprintf(stderr, "engine: the system does not let more than this be held in memory\n");
        hold = ENOUGH;
    }
    void let_go(const void *p, size_t n) { if (hold != LOOSE) system_::hold(p, n, false); }
    size_t head_bytes() const { return (size_t)(cap / grain) * gchunk; }
    void keep_context() {                                                          // before every pass
        const size_t want = std::min((size_t)((n_ctx + MAX_POS) / grain + 1) * gchunk, head_bytes());
        if (hold != HELD || want <= filled) return;
        for (size_t h = 0; h < stride_g; h++) keep(kv_g + h * head_bytes() + filled, want - filled);
        filled = want;
    }
    void hold_all(bool on) {
        if (on && hold != LOOSE) return;
        if (on) hold = HELD;
        const auto change = [&](const void *p, size_t n) { on ? keep(p, n) : let_go(p, n); };
        const char *const context = (const char *)kv_g, *const behind = context + stride_g * head_bytes();
        for (const Stored &x : stored) if (!x.streamed) change(x.home, pages(x.held()));
        if (slots) change(slots, slot * Stream::SLOTS);
        for (const auto &x : lasting) change(x.first, x.second);
        change(arena, context - arena), change(behind, arena + arena_used - behind);
        if (on) return keep_context();
        for (size_t h = 0; h < stride_g; h++) let_go(kv_g + h * head_bytes(), filled);
        filled = 0, hold = LOOSE;
    }
    // Where the records of each set begin, from the file, for a matrix that stays there.
    const uint32_t *starts(Stored &x) {
        if (x.starts.empty()) {
            const size_t n = (x.n_out / 16 + SET - 1) / SET, at = x.at + x.side, page = at & ~(size_t)4095, bytes = pages(at + 4 * n - page);
            uint8_t *const p = (uint8_t *)aligned_alloc(4096, bytes);
            if (pread(file(x.file), p, bytes, page) < (ssize_t)(at + 4 * n - page)) die("cannot read the weights");
            x.starts.resize(n), memcpy(x.starts.data(), p + (at - page), 4 * n);
            free(p);
        }
        return x.starts.data();
    }
    // The matrices that every pass reads again get numbers in the order of the pass, and the slots that they come to. A thread that comes back late to a stage that is over
    // (stages.h) may find another matrix in the slot. What it computes is thrown away, but its way through the weights must not lead out of the slots: so the starts of the
    // records do not come from there, and there is room behind the last slot.
    static_assert(32 / 2 * (D / 256) * ANY_RECORD <= BEYOND && SET / 2 * (F / 256) * ANY_RECORD <= BEYOND, "");      // double blocks of a lot
    size_t largest_streamed() const { size_t most = 0; for (const Stored &x : stored) if (x.streamed) most = std::max(most, pages(x.bytes)); return most; }
    void number() {
        const size_t most = largest_streamed();
        if (most != slot) { if (slots) system_::unmap(slots, slot * Stream::SLOTS + BEYOND); slots = most ? (uint8_t *)huge(most * Stream::SLOTS + BEYOND) : 0; keep(slots, most * Stream::SLOTS); weights_bytes += ((double)most - slot) * Stream::SLOTS; slot = most; }
        stream.items.clear(); stream_bytes = 0;
        for (Stored &x : stored) if (x.streamed) {
            uint8_t *const to = slots + slot * (stream.items.size() % Stream::SLOTS); Matrix a; a.n_out = x.n_out; a.n_in = x.n_in; a.disk = stream.items.size();
            a.w.code = x.code; a.w.groups = x.n_in / 256; a.w.q = to; a.w.lie(x.gap); a.w.side = to + x.side; a.w.at = starts(x); mat[x.name] = a; stream.items.push_back({file(x.file), x.at, pages(x.bytes), to, x.turned()}); stream_bytes += pages(x.bytes);
        }
    }
    // Where the matrices lie at home. Those from the disk get no more than addresses, for the day when there is room. One that may leave has a region of its own if its memory
    // does not come free otherwise, or if the system may take it back (fading.h), with room behind it for a thread that comes late, as behind the reader's slots.
    static bool apart(const Stored &x) { return x.fades || (system_::WHOLE_REGIONS && rank(x) >= 0); }
    static size_t place_bytes(const Stored &x) { return pages(x.held()) + (apart(x) ? (size_t)BEYOND : 0); }
    void places() {
        const auto has = [&](const Stored &x) { return !x.streamed || later; };
        size_t joint = 0;
        for (Stored &x : stored) {
            x.fades = system_::FADES && may_fade && x.name[0] == 'L' && rank(x) >= 0;
            if (!has(x)) continue;
            if (!apart(x)) { joint += place_bytes(x); continue; }
            x.home = (uint8_t *)(x.fades ? system_::fading(place_bytes(x)) : huge(place_bytes(x)));
            if (!x.home) die("no memory that fades");
        }
        uint8_t *base = (uint8_t *)huge(joint); for (const bool streamed : {false, true}) for (Stored &x : stored) if (has(x) && !apart(x) && x.streamed == streamed) x.home = base, base += place_bytes(x);
    }
    // Weights to memory. Those to be unpacked come first, the largest of them first: the buffer for their coded form is gone before memory is full.
    void load() {
        size_t total = 0, blocks = 0, fast = 0; std::vector<Stored *> order; places();
        for (Stored &x : stored) { blocks += x.blocks(); if (x.unpacked || x.code == PACKED) fast += x.blocks(); if (!x.streamed) total += pages(x.held()), order.push_back(&x); }
        std::stable_sort(order.begin(), order.end(), [](const Stored *a, const Stored *b) { return a->unpacked != b->unpacked ? a->unpacked : a->unpacked && a->bytes > b->bytes; });
        uint8_t *const buffer = order[0]->unpacked ? (uint8_t *)huge(pages(order[0]->bytes)) : 0; bool full = buffer; const auto drop = [&] { if (full) system_::unmap(buffer, pages(order[0]->bytes)), full = false; };
        for (Stored *x : order) { if (!x->unpacked) drop(); bring(*x, buffer); }
        drop(); weights_bytes = total; unpacked_share = (double)fast / blocks; number();
        if (std::any_of(stored.begin(), stored.end(), [](const Stored &x) { return x.fades; })) return;      // whatever fades is read again from its file
        for (auto f = files.begin(); f != files.end();) if (std::any_of(stream.items.begin(), stream.items.end(), [&](const Stream::Item &i) { return i.fd == f->second; })) f++; else close(f->second), f = files.erase(f);
    }
    // The layers' matrices, where they are now, and the steps of a pass.
    void link() {
        for (int l = 0; l < layers; l++) { Layer &a = L[l]; const std::string p = "L" + std::to_string(l) + "."; a.q = m(p + "q"); a.g = m(p + "g"); a.k = m(p + "k"); a.v = m(p + "v"); a.o = m(p + "o"); a.gu = m(p + "gu"); a.d = m(p + "d");
            if (mat.count(p + "gu2")) a.gu2 = m(p + "gu2");
            if (mat.count(p + "d2")) a.d2 = m(p + "d2"), a.d2.from = a.d.n_in / 256;
            for (Step *s : {&a.in, &a.gate, &a.out, &a.up, &a.down, &a.down_wide}) *s = Step(); }
        last_kv = Step();
        for (Layer &a : L) {
            for (const Matrix *x : {&a.g, &a.k, &a.v}) alike(a.q, *x);
            alike(a.gu, a.gu2), alike(a.d, a.d2);
            a.own_gate = a.q.disk >= 0 && a.g.disk >= 0;                           // the gate has its own step then, so that the queries need not wait for it
            a.in.add(a.q, 32, 1, 8704, 0); (a.own_gate ? a.gate : a.in).add(a.g, 32, 1, 8704, 4096); a.in.add(a.k, 8, 0, 8704, 8192); a.in.add(a.v, 8, 0, 8704, 8448);
            a.out.add(a.o, 8, 0, D);
            if (!a.gu2.w.q) a.up.add(a.gu, 32, 2, 512); else a.up.add(a.gu, 32, 0, 512), a.up.add(a.gu2, 32, 2, 512, a.gu.n_out / 2);
            a.down.add(a.d, 8, 0, D); if (a.d2.w.q) a.down.add(a.d2, 8, 0, D, MAX_POS * D);
            a.down_wide.add_half(a.d, D); if (a.d2.w.q) a.down_wide.add_half(a.d2, D, MAX_POS * D);
        }
        // Not if a matrix after them comes from the disk: its reader counts on every pass to use it.
        { Layer &a = L.back(); last_kv.add(a.k, 8, 0, 8704, 8192); last_kv.add(a.v, 8, 0, 8704, 8448); cut_last = !(a.in.disk || a.gate.disk || a.out.disk || a.up.disk || a.down.disk); }
    }
    static void alike(const Matrix &a, const Matrix &b) { if (b.n_out && trellis(b.w.code) != trellis(a.w.code)) die("a trellis code beside another one: they want the same input in different ways"); }
    // Which matrices leave the memory first if it is too small for all of them. 0: outputs of the attention, and what the index marks for the disk; 1: queries and gates; 2: the
    // matrices behind gate and up; 3: gate and up, the largest; -1: stays. What stays, with the context, takes less than 4 GB: keys and values, the output matrix, the drafter.
    static int rank(const Stored &x) {
        const std::string part = x.name[0] == 'L' ? x.name.substr(x.name.find('.') + 1) : "";
        return x.may_stream || part == "o" ? 0 : part == "q" || part == "g" ? 1 : part == "d" || part == "d2" ? 2 : part == "gu" || part == "gu2" ? 3 : -1;
    }
    // PACKED is faster and larger than TABLED, so memory is time. room: bytes for the weights. Matrices are streamed until everything else fits unpacked,
    // but not more than the disk delivers in a round of about 0.3 s with a tenth to spare. The head goes first, a round uses it twice.
    // later: bytes for the weights that there may be in the end, where the system lets the engine take memory from programs that rest (give.h); 0: it has to do with
    // room. Then it begins with as many matrices as have room now, unpacked if all of them can be that in the end, and the others come home step by step. keeps: bytes that
    // such a system keeps free. An engine that took them all at once would make it squeeze the other programs for half a minute, and would be slow meanwhile, so it opens with less.
    void plan(std::vector<Stored> &all, const size_t free, size_t later, size_t keeps, int streamed) {
        const size_t room = free - std::min(free, keeps);
        enum { RANKS = 4 }; typedef std::vector<Stored *> List; const size_t S = Stream::SLOTS; size_t need = 0, more = 0, largest = 0; List of[RANKS], gates;
        size_t all_unpacked = 0; for (const Stored &x : all) all_unpacked += pages(x.code == TABLED ? x.unpacked_bytes() : x.bytes);
        if (all_unpacked <= later) for (Stored &x : all) x.unpacked = x.code == TABLED;
        for (Stored &x : all) {
            need += pages(x.held()); if (x.code == TABLED && !x.unpacked) more += pages(x.unpacked_bytes()) - pages(x.bytes);
            const int r = rank(x); if (r == 0) largest = std::max(largest, pages(x.bytes));
            if (r == 1 && x.name.back() == 'g') gates.push_back(&x); else if (r >= 0) of[r].push_back(&x);
        }
        // n[r] matrices of rank r, evenly over the layers; of rank 1 first queries, then gates: a gate from the disk beside the queries costs its layer one more step
        struct Counts { size_t n[RANKS]; };
        const auto choice = [&](const Counts &c) {
            List v; const auto spread = [&](const List &from, size_t n) { for (size_t i = 0; i < n; i++) v.push_back(from[i * from.size() / n]); };
            for (int r = 0; r < RANKS; r++) { spread(of[r], std::min(c.n[r], of[r].size())); if (r == 1) spread(gates, c.n[1] - std::min(c.n[1], of[1].size())); }
            return v;
        };
        const auto taken = [&](const List &v) { size_t sum = need, most = 0; for (const Stored *x : v) sum -= pages(x->held()), most = std::max(most, pages(x->bytes)); return sum + S * most; };       // with the reader's slots
        Counts c = {};
        if (streamed >= 0) c.n[0] = std::min((size_t)streamed, of[0].size()) / S * S;
        else {
            const size_t most = std::min((size_t)(disk_rate * .27 / std::max(largest, (size_t)1)), of[0].size()) / S * S;
            while (c.n[0] < most && taken(choice(c)) + more > room) c.n[0] += S;
            // A long context, or a computer with little memory, takes the memory of more matrices than that: one rank after the other, as few as possible, because every pass
            // reads them again and the disk sets the pace. The reader's slots go round, so a pass must take a multiple of them.
            if (taken(choice(c)) > room) {
                const auto there = [&](int r) { return of[r].size() + (r == 1 ? gates.size() : 0); }; size_t sum = c.n[0] = of[0].size() / S * S;
                const auto one_more = [&] { for (int r = 1; r < RANKS; r++) if (c.n[r] < there(r)) return c.n[r]++, sum++, true; return false; };
                while (sum % S || taken(choice(c)) > room) if (!one_more()) break;
                for (int r = RANKS; sum % S;) if (c.n[r - 1]) c.n[r - 1]--, sum--; else r--;
            }
        }
        const List v = choice(c); const size_t now_ = taken(v);
        // Even that may be more than is free. Where the system says when it is short of memory (later), one step more does no harm: the engine would ask for it in its first calm
        // minute. Much more does: on a Mac with 16 GB and other programs, before it could do with so little, the system wrote 300 GB to the disk in 16 minutes, for 0.4 tokens a second.
        if (now_ > std::max(free, std::min(later, free + Balance::STEP))) {
            fprintf(stderr, "engine: %.2f GB of memory are missing: %.2f GB are free, and the context and the weights that have to stay in memory take %.2f GB. Close other programs, or ask for a shorter context\n",
                    (now_ - free) / 1e9, (free + other_bytes) / 1e9, (now_ + other_bytes) / 1e9);
            exit(1);
        }
        for (Stored *x : v) x->streamed = true;
        size_t left = room - std::min(now_, room); std::vector<Stored *> order; for (Stored &x : all) if (x.name == "head" || x.name == "head2") order.push_back(&x);
        for (Stored &x : all) if (x.name != "head" && x.name != "head2") order.push_back(&x);
        for (Stored *x : order) if (x->code == TABLED && !x->streamed && !x->unpacked) { const size_t e = pages(x->unpacked_bytes()) - pages(x->bytes); if (e <= left) x->unpacked = true, left -= e; }
    }
    // What the numbers of the global layers are like, from a run over varied texts. For each layer and key/value head, by dimension: mean of the keys, largest
    // and root mean square of the keys without it, largest and root mean square of the queries, largest value. The grids of a new context come from it.
    void read_grids(const std::string &dir) {
        const std::string path = dir + "/grids.bin"; FILE *f = fopen(path.c_str(), "rb"); float p[6][HD];
        for (Layer &a : L) if (!a.local) for (far_::Grid &g : a.start) { if (!f || fread(p, sizeof p, 1, f) != 1) die("a long context needs", path.c_str()); far_::make_grid(g, p[0], p[1], p[2], p[4], p[5]); float *const most = a.far[&g - a.start].halves.most; memcpy(most, p[1], HD * 4), memcpy(most + HD, p[5], HD * 4); }
        fclose(f); empty();
    }
    size_t later = 0;                                                              // bytes that the engine may take in the end, if that can be more than at the start; else 0
    bool may_fade = false;                                                         // the weights lie where the system may take them back between two passes (fading.h), if it has such memory
    double disk_rate = 0, weights_bytes = 0, unpacked_share = 0, stream_bytes = 0, other_bytes = 0; size_t stride_l = 0, stride_g = 0; int grain = 32; enum { GCHUNK = 64 * HD * 2 }; size_t gchunk = GCHUNK; far_::Packed packed;      // gchunk: bytes of a chunk as it is kept, less than GCHUNK for packed units
     uint16_t *kv_l = 0, *kv_f = 0; uint8_t *kv_g = 0;      // kv_l, kv_f, kv_g: the ring of the window, the ring and the rest of the global layers; stride_g: global heads; grain: slots in a chunk of one of them, GCHUNK bytes: 32 in BF16, 64 in 8 bits
    // room: bytes that the engine may take at the start. later_: in the end, where the system says whether it is calm; 0 elsewhere. streamed: how many matrices each pass reads from the disk, -1 for as many as the plan finds useful, SHORTER for
    // the same after the context has given up the memory that they need, down to 32,768 positions.
    enum { SHORTER = -2 };
    int format() const { return compact ? grain << 20 | (packed.on() ? ((packed.kb - 4) * 3 + packed.vb - 3) << 15 : 0) | (int)gchunk : (int)GCHUNK; }     // of a saved context
    Engine(const std::string &dir, int cap_, size_t room, size_t later_, int streamed, int back, int compact_, bool fading_ = false) {
        cap = (cap_ + 63) & ~63; compact = compact_ < 0 ? cap > 32768 : compact_ > 0; grain = compact ? (int)far_::SLOTS : 32;
        if (compact_ >= 44) { const int kb = compact_ / 10, vb = compact_ % 10; if (kb < 4 || kb > 6 || vb < 4 || vb > 6) die("compact: 1 for 8 bits, or the bits of keys and values, 44 to 66"); packed.set(kb, vb); gchunk = packed.bytes; }      // packed units (far.h)
        static_assert(far_::UNIT == 64 * HD * 2, ""); pool.start(); std::vector<Stored> &all = stored; std::map<std::string, size_t> vecs; std::string file; folder = dir;
        FILE *f = fopen((dir + "/index.txt").c_str(), "r"); if (!f) die("cannot open index.txt");
        char kind[16], name[64];
        while (fscanf(f, "%15s", kind) == 1) {
            size_t n, o; Stored x;
            if (!strcmp(kind, "layers")) { if (fscanf(f, "%d", &layers) != 1) die("bad index"); }
            else if (!strcmp(kind, "file")) { if (fscanf(f, "%63s", name) != 1) die("bad index"); file = name; }
            else if (!strcmp(kind, "vec")) { if (fscanf(f, "%63s %zu %zu", name, &n, &o) != 3) die("bad index"); vecs[name] = o; }
            else {
                if (fscanf(f, "%63s %d %d %d %zu %zu %zu %zu %zu", name, &x.code, &x.n_out, &x.n_in, &x.at, &x.bytes, &x.gap, &x.side, &x.records) != 9) die("bad index");
                if (x.code < PACKED || x.code > TRELLIS3) die("these weights need a newer version of this engine: it does not know the format of", name);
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
        const bool by_blocks = compact || cap > span || vecs.count("D.norm");        // attention that goes block by block: over a long context, and that of the drafter always
        const size_t long_bytes = (size_t)ALL * ((compact ? sizeof(far_::Work) + 128 : 0) + (by_blocks ? (size_t)LONG_Q * HD * 10 + LONG_BLOCK * 2048 + sizeof(Tail) + (size_t)LONG_Q * 2048 + LONG_Q * 64 + 16 * 4288 : 0));
        const auto arena_bytes = [&] { return (size_t)(ring / 32) * stride_l * 2 + (size_t)(cap / grain) * heads_g * gchunk + 8192 + ((size_t)fresh * heads_g * 2 * HD * 2 + 4096) + ((size_t)60 << 20) + std::max((size_t)32 * span, (size_t)BLOCK * D / 2) * 4 * ALL + long_bytes; };

        struct stat st; const int fd = direct(dir + "/small.bin"); fstat(fd, &st); const std::string slim_file = dir + "/draft_head.bin"; const size_t slim_bytes = vecs.count("D.norm") && !access(slim_file.c_str(), R_OK) ? words::Head::bytes(VOCAB) : 0;
        later = later_, may_fade = fading_; const size_t most = std::max(room, later);                 // a context takes memory only as it grows: it need not be shorter than there will be room for
        if (streamed == SHORTER) {
            enum { LEAST = 32768, STEP = 4096 }; size_t all_of_it = arena_bytes() + st.st_size + pages(slim_bytes); for (const Stored &x : all) all_of_it += pages(x.bytes);
            const size_t each = (size_t)(STEP / grain) * heads_g * gchunk; if (all_of_it > most && cap > LEAST) cap = (int)std::max((long)LEAST, cap / STEP * (long)STEP - (long)((all_of_it - most + each - 1) / each) * STEP);
            streamed = -1;
        }
        arena_size = arena_bytes(); arena = (char *)huge(arena_size);
        float *const small = (float *)huge(st.st_size); read(fd, (uint8_t *)small, 0, st.st_size); lasting.push_back({small, st.st_size}); close(fd); for (auto &x : vecs) vec[x.first] = small + x.second;
        if (streamed < 0) disk_rate = measure(dir, all);
        const size_t others = arena_size + st.st_size + pages(slim_bytes); other_bytes = others; if (others > most) die("no room for the context"); plan(all, room - std::min(others, room), later - std::min(others, later), later ? (size_t)Balance::base(system_::memory()) : 0, streamed);
        load();
        if (slim_bytes) {
            uint8_t *const p = (uint8_t *)huge(pages(slim_bytes)); const int f = direct(slim_file); read(f, p, 0, slim_bytes); close(f); if (!slim.open(p, VOCAB)) die("not a small output matrix:", slim_file.c_str());
            lasting.push_back({p, slim_bytes});
            enum { CUT = 16 }; for (int i = 0, n = (slim.n + CUT - 1) / CUT; i < n; i++) look_step.part[(long)i * T / n].push_back({0, i * CUT, std::min((int)CUT, slim.n - i * CUT), 0, 0, -1});
        }
        const int8_t *b = (const int8_t *)rows(dir + "/books.bin", 2 * (size_t)VOCAB * (RANK + 4));
        const size_t one = (size_t)VOCAB * RANK; lasting.push_back({b, 2 * (size_t)VOCAB * (RANK + 4)}); book[0] = b; bscale[0] = (const float *)(b + one); book[1] = b + one + 4 * VOCAB; bscale[1] = (const float *)(book[1] + one);
        if (!access((dir + "/embed8.bin").c_str(), R_OK)) embed8 = rows(dir + "/embed8.bin", (size_t)VOCAB * EMBED8_ROW);       // 8 bits a weight, if the directory has it
        else embed = rows(dir + "/embed.bin", (size_t)VOCAB * EMBED_ROW);
        L.resize(layers);
        size_t used_l = 0, used_g = 0, used_f = 0;
        kv_l = block<uint16_t>((size_t)(ring / 32) * stride_l); kv_g = block<uint8_t>((size_t)(cap / grain) * stride_g * gchunk + 4096);
        kv_f = block<uint16_t>((size_t)fresh * heads_g * 2 * HD);
        auto kv = [&](KV &c) { c.k = kv_l + used_l; c.v = c.k + 32 * HD; used_l += 64 * HD; c.stride = stride_l; c.chunks = ring / 32; };
        auto kvg = [&](Layer &a) { for (int i = 0; i < 2; i++) { KV &c = a.kv[i]; c.k = (uint16_t *)(kv_g + used_g); c.v = c.k + 32 * HD; c.stride = 64 * HD; c.chunks = cap / 32; a.far[i].units = (int8_t *)kv_g + used_g; a.far[i].keys = kv_f + used_f; a.far[i].values = a.far[i].keys + (size_t)fresh * HD; a.far[i].ring = fresh; a.far[i].packed = packed; used_g += (size_t)(cap / grain) * gchunk; used_f += (size_t)fresh * 2 * HD; } };
        for (int l = 0; l < layers; l++) { Layer &a = L[l]; const std::string p = "L" + std::to_string(l) + "."; a.n1 = v(p + "n1"); a.n2 = v(p + "n2"); a.n3 = v(p + "n3"); a.n4 = v(p + "n4"); a.local = l % 4 != 3; if (a.local) kv(a.kv[0]), kv(a.kv[1]); else kvg(a); }
        if (compact) read_grids(dir);
        link(); if (stream.items.size()) stream.start();
        norm = v("norm"); head = m("head"); head_step.add(head, 32, mat.count("head2") ? 0 : 1, 512);
        if (mat.count("head2")) {
            head2 = m("head2"); alike(head, head2); head_step.add(head2, 32, 1, 512, head.n_out); if (head.n_out + head2.n_out != VOCAB) die("the parts of the output matrix do not fit");
            word.resize(VOCAB); place.assign(VOCAB, -1); const float *x = v("words"); for (int i = 0; i < VOCAB; i++) { const int w = word[i] = (int)x[i]; if (w < 0 || w >= VOCAB || place[w] >= 0) die("bad order of the words"); place[w] = i; }
        }
        for (int p = 0; p < QH / 2; p++) heads_step.part[p * 2 * T / QH].push_back({0, p, 0, 0, 0, -1});
        if (mat.count("D.fc")) {
            fc = m("D.fc"); hp1 = m("D.hp1"); hp2 = m("D.hp2"); hnorm = v("D.hidden_norm"); dnorm = v("D.norm");
            for (int l = 0; l < DL; l++) { DraftLayer &a = dl[l]; const std::string p = "D" + std::to_string(l) + "."; a.q = m(p + "q"); a.k = m(p + "k"); a.v = m(p + "v"); a.o = m(p + "o"); a.gu = m(p + "gu"); a.d = m(p + "d"); a.ca1 = m(p + "ca1"); a.ca2 = m(p + "ca2"); a.cm1 = m(p + "cm1"); a.cm2 = m(p + "cm2");
                a.n1 = v(p + "n1"); a.n2 = v(p + "n2"); a.qn = v(p + "qn"); a.kn = v(p + "kn"); a.ba = v(p + "ba"); a.bm = v(p + "bm"); for (auto &c : a.kv) kv(c);
                alike(a.ca1, a.ca2); alike(a.q, a.k); alike(a.q, a.v); alike(dl[0].k, a.k); alike(a.cm1, a.cm2); }
            alike(hp1, hp2);
        }
        if (mat.count("D.fc")) {
            fc_step.add(fc, 8, 0, D);
            for (DraftLayer &a : dl) {
                for (Step *s : {&a.kv_only, &a.in}) s->add(a.k, 8, 0, 2048, 0), s->add(a.v, 8, 0, 2048, 1024);
                a.taps[0].add(a.ca1, 8, 0, TAPS, 0); a.taps[0].add(a.ca2, 8, 0, TAPS, BLOCK * TAPS); a.taps[1].add(a.cm1, 8, 0, TAPS, 0); a.taps[1].add(a.cm2, 8, 0, TAPS, BLOCK * TAPS);
                a.in.add(a.q, 32, 1, 4096, BLOCK * 2048); a.out.add(a.o, 8, 0, D); a.up.add(a.gu, 32, 2, 512); a.down.add(a.d, 8, 0, D);
            }
        }
        for (int i = 0; i < HD / 2; i++) rope_f[i] = same::frequency(i, HD / 2);
        X = block<float>((size_t)MAX_POS * D); Y = block<float>((size_t)MAX_POS * 2 * D); Z = block<float>((size_t)MAX_POS * 6144); H = block<float>(std::max((size_t)BLOCK * D, (size_t)Queue::SHARED * MAX_POS * 256));
        HP = block<float>((size_t)T * BLOCK * 1024 + 2 * BLOCK * RANK); CV = block<float>((size_t)2 * BLOCK * TAPS); feat = block<float>((size_t)MAX_POS * DL * D);
        level = block<Level>(BLOCK - 1); A = acts(DG); O = acts(16); W = acts(FG); N = acts(DL * DG); best = (Best(*)[MAX_POS])block<char>(sizeof(Best) * ALL * MAX_POS);
        for (int t = 0; t < ALL; t++) scratch[t] = block<float>(std::max((size_t)32 * span, (size_t)BLOCK * D / 2));
        for (int t = 0; t < ALL; t++) if (by_blocks) {
            static_assert((int)LONG_Q >= (int)far_::MAX_Q); if (compact && t < T) work[t] = new ((void *)(((uintptr_t)block<char>(sizeof(far_::Work) + 128) + 127) & ~(uintptr_t)127)) far_::Work;
            Long &g = lng[t]; g.qb = block<uint16_t>((size_t)LONG_Q * HD); g.w = block<uint16_t>(LONG_BLOCK * 1024); g.acc = block<float>((size_t)LONG_Q * 512);
            g.tail = block<Tail>(1); g.sum = block<__m512>(LONG_Q); lq[t] = block<float>((size_t)LONG_Q * HD); lo_[t] = block<float>((size_t)LONG_Q * HD);
        }
    }
};

#include "edit.h"
#include "fading.h"
#include "free_pass.h"
#include "free_draft.h"
#include "give.h"

extern "C" {
#ifdef TIMED
void gx_lines(uint64_t *out) { memcpy(out, spent, sizeof spent); memcpy(out + T * LINES * 2, passed, sizeof passed); memset(spent, 0, sizeof spent); memset(passed, 0, sizeof passed); }
#endif
void gx_fine(Engine *e, int on) { e->fine = on; }                                     // 15-bit activations, up to 48 nodes a pass, target only: a reference for tests
#ifndef STAGES
#define STAGES (SOFT_TILES ? 1 : 2)
#endif
// The passes of the target in stages, in which no thread waits for one that another program has pushed off its core. The numbers are the same.
void gx_thrift(Engine *e, int on);
void gx_fading(Engine *e, int on);
// on: 0 barriers, 1 stages, 2 stages while another program disturbs the threads (calm.h).
void gx_stages(Engine *e, int on) {
    if (!on) e->stages = 0, e->free_draft = 0; else if (!e->stages) e->stages = new FreePass(*e), e->free_draft = e->fc.w.q ? new FreeDraft(*e->stages) : 0;
    delete e->calm; e->calm = on == 2 ? new Calm : 0;
}
int gx_calm(Engine *e, double *share) { if (share) *share = e->calm ? e->calm->share : -1; return e->in_stages(); }      // did the last pass go in stages, or will the next one? share: of the last pass (calm.h)
// The drafter in stages or with barriers, where the passes go in stages (the default there: stages). on: 1 the drafts, 2 the features of a pass, 3 both. The numbers are the same.
void gx_draft_stages(Engine *e, int on) { e->free_parts = on; }
static bool free_drafts(const Engine *e, int part) { return e->free_draft && e->in_stages() && (e->free_parts & part) && !e->fine; }      // is this part of the drafter's work done in stages?
static Engine *opened(Engine *e) { gx_stages(e, STAGES), gx_thrift(e, 1), gx_fading(e, 1); return e; }
#ifdef FADING
enum { TEST_FADING = 1 };                                                          // every engine of such a build
#else
enum { TEST_FADING = 0 };
#endif
Engine *gx_open(const char *dir, int cap, size_t room, int streamed) { return opened(new Engine(dir, cap, room, 0, streamed, 2048, 0, TEST_FADING)); }
// compact: 1 keeps the keys and values of the global layers in 8 bits, 0 as BF16, -1 chooses 8 bits for more than 32768 positions.
// later: bytes that it may take in the end, from programs that rest, where the system says whether it is calm (macOS); 0: no more than room.
Engine *gx_open3(const char *dir, int cap, size_t room, size_t later, int streamed, int back, int compact) { return opened(new Engine(dir, cap, room, later, streamed, back, compact, TEST_FADING)); }
// fading: the system may take back weights between two passes, if it has memory for that (macOS), and the pass reads them again from the disk (fading.h).
Engine *gx_open4(const char *dir, int cap, size_t room, size_t later, int fading, int streamed, int back, int compact) { return opened(new Engine(dir, cap, room, later, streamed, back, compact, fading || TEST_FADING)); }
Engine *gx_open2(const char *dir, int cap, size_t room, int streamed, int back, int compact) { return gx_open3(dir, cap, room, 0, streamed, back, compact); }
// What the engine made of the memory: streamed matrices, bytes of weights in memory, share of the weights that are PACKED, speed of the disk in bytes a second.
void gx_plan(Engine *e, double *out) { out[0] = e->stream.items.size(); out[1] = e->weights_bytes; out[2] = e->unpacked_share; out[3] = e->disk_rate; out[4] = e->stream_bytes; out[5] = e->other_bytes; }
// Memory for other programs (give.h). gx_thrift: whether the engine gives it up by itself when the system takes it. gx_give, gx_home: at least so many bytes of
// matrices leave the memory, or come home, now; returns the bytes. gx_hold: the weights stay in memory whatever other programs need, until the system says that this is
// critical, or no longer. gx_pretend: for tests, one look at made-up numbers of the system (level: as in system.h) and a made-up time.
void gx_thrift(Engine *e, int on) { if (!on && e->thrift) e->thrift->cancel(); if (!on) e->thrift = 0; else if (!e->thrift) e->thrift = new Thrift(*e); }
void gx_hold(Engine *e, int on) { if (e->fading) e->fading->all(); e->hold_all(on); }
// Whether weights that lie in such memory may go (gx_open4). gx_again: bytes that had to be read again since the last call.
void gx_fading(Engine *e, int on) {
    if (on ? e->fading || !e->stages || !Fading::any(*e) : !e->fading) return;
    e->pool.gather();
    if (on) e->fading = new Fading(*e); else e->fading->all(), delete e->fading, e->fading = 0;
}
#ifdef FADING
void gx_takes(int n) { system_::takes() = n; }                                    // for tests: the pretended system takes every nth matrix that may go
#endif
double gx_again(Engine *e) { return e->fading ? (double)e->fading->told.exchange(0) : 0; }
static size_t change(Engine *e, size_t bytes, bool home) { if (e->thrift) e->thrift->cancel(); return Thrift(*e).move(bytes, home); }
size_t gx_give(Engine *e, size_t bytes) { return change(e, bytes, false); }
size_t gx_home(Engine *e, size_t bytes) { return change(e, bytes, true); }
void gx_pretend(Engine *e, size_t taken, size_t back, size_t free, int level, double waited, double time) { static Thrift *t = new Thrift(*e); e->clock[13] += waited; t->look({taken, back, free, level, (size_t)1 << 40}, time, false); }
int gx_context(Engine *e) { return e->n_ctx; }
int gx_cap(Engine *e) { return e->cap; }                                          // positions that the context can have
int gx_amx() { return !SOFT_TILES; }                                              // are the tile instructions the processor's own?
// Back to the first n positions. Returns 0 if the rings no longer have what the state at position n needs: then the context has to be read again, or loaded.
static int back_to(Engine *e, int n, bool same_bits) {
    if (n >= e->n_ctx) return 1;
    if (n == 0) e->high = 0, e->empty();
    const int b = n / Engine::FAR * Engine::FAR; const bool aged = e->compact && b < e->border;                        // some of the slots that then were in BF16 are in 8 bits now
    if (std::max(0, n - e->window + 1) + e->ring < e->high || (same_bits && b && b < e->coarse) || (aged && b + e->fresh < e->high)) return 0;
    if (aged && b) e->border = b, e->caches([&](far_::Cache &x) { far_::finer(x, b); });
    else if (e->compact && !b) e->empty();                                        // without slots in 8 bits the grids are those of a new context
    e->n_ctx = n; e->n_draft = std::min(e->n_draft, n); e->draft_lo = std::min(e->draft_lo, n); e->feat0 = e->n_draft; return 1;
}
int gx_rewind(Engine *e, int n) { return back_to(e, n, true); }                   // to the state that reading n positions gives, bit for bit
// The same also if a number that came after position n was too large for its 8-bit grid and the engine no longer has what the coarser grid replaced: the
// slots before n stay rounded to that grid. gx_undo: for tests, how many bytes of what was replaced it keeps.
int gx_back(Engine *e, int n) { return back_to(e, n, false); }
void gx_undo(Engine *e, size_t bytes) { e->undo = bytes; e->forget_changes(); }
// The drafter does without the context so far. For long prompts: it sees a window, so only the end of a prompt has to be injected.
void gx_skip_draft(Engine *e) { e->n_draft = e->feat0 = e->draft_lo = e->n_ctx; }
// 1: the long context takes the arithmetic of the short one (slow, a reference for tests).
void gx_exact(Engine *e, int on) {
    e->exact = on;
    if (on && !e->compact && !e->wide[0] && e->cap > e->span) for (int t = 0; t < T; t++) e->wide[t] = (float *)huge((size_t)32 * (e->cap + 32) * 4);
}
long long gx_long_calls(Engine *e) { return e->long_calls; }
// The attention over the slots in 8 bits by a sample of them, in lots of a share 1 / lots of a query's total weight, once there are `least` of them (sample.h). 0:
// all slots again. Returns 0 if the engine keeps its context in a form that this cannot read.
int gx_sample(Engine *e, int lots, int least) {
    bool bytes = e->compact;
    e->caches([&](far_::Cache &x) { bytes = bytes && !x.packed.on(); });
    if (lots && !bytes) return 0;
    delete e->sampling;
    e->sampling = lots ? new Sampling(lots, least) : 0;
    return 1;
}
void gx_long_from(int slot) { long_from = slot; }
// A measurement only: an empty context whose next position is n (a multiple of 512), to see what the position alone does to the output.
void gx_seek(Engine *e, int n) { long_from = n; e->layout(false); if (e->compact) e->empty(), e->settle(e->border = n); e->n_ctx = e->n_draft = e->draft_lo = e->feat0 = e->high = n; }
// The state of the context to a directory and back. The region of the global layers only grows, so a save writes the chunks from position `from` on;
// from = 0 writes everything. load: what = 1 reads only the ring and the counters (the global region in memory is that of the file, or a longer one).
enum { MAGIC = 0x676c6d32 }; struct Saved { int magic, n_ctx, n_draft, draft_lo, high, ring, feat0, layers, cap, chunk, border, coarse, fresh; };
void gx_save(Engine *e, const char *dir, int from) {
    const std::string d = dir; if (e->compact) from = e->same_grids(d + "/recent.bin") ? from / Engine::FAR * Engine::FAR : 0;      // another grid: the older slots have changed too
    e->layout(false);
    const size_t c0 = from / e->grain, c1 = ((e->compact ? e->border : e->n_ctx) + e->grain - 1) / e->grain, chunk = e->gchunk, head = (size_t)(e->cap / e->grain) * chunk;
    if (c1 > c0) for (size_t h = 0; h < e->stride_g; h++) file_io(d + "/global.bin", e->kv_g + h * head + c0 * chunk, h * head + c0 * chunk, (c1 - c0) * chunk, true);
    file_io(d + "/local.bin", e->kv_l, 0, (size_t)(e->ring / 32) * e->stride_l * 2, true);
    file_io(d + "/features.bin", e->feat, 0, (size_t)MAX_POS * DL * D * 4, true); e->recent(d + "/recent.bin", true);
    Saved s = {MAGIC, e->n_ctx, e->n_draft, e->draft_lo, e->high, e->ring, e->feat0, e->layers, e->cap, e->format(), e->border, e->last_change(), e->fresh}; file_io(d + "/state.tmp", &s, 0, sizeof s, true); rename((d + "/state.tmp").c_str(), (d + "/state.bin").c_str());
}
int gx_load(Engine *e, const char *dir, int what) {
    const std::string d = dir; Saved s; file_io(d + "/state.bin", &s, 0, sizeof s, false);
    if (s.magic != MAGIC || s.ring != e->ring || s.fresh != e->fresh || s.layers != e->layers || s.n_ctx > e->cap || s.chunk != e->format()) return 0;
    const size_t chunk = e->gchunk;
    if (e->compact && what == 1) {                                                // do the slots in memory have the grids of the file?
        bool same = true;
        e->caches([&](far_::Cache &x) { far_::finer(x, s.border); same = same && (!x.halves.on || s.border <= x.halves.slots); });      // units in halves behind these slots may have other steps
        if (!same || !e->same_grids(d + "/recent.bin")) what = 0;
    }
    if (what != 1) e->caches([](far_::Cache &x) { x.halves.on = false, x.halves.slots = 0; });
    if (what != 1) for (size_t h = 0; h < e->stride_g; h++) file_io(d + "/global.bin", e->kv_g + h * (e->cap / e->grain) * chunk, h * (s.cap / e->grain) * chunk, (size_t)(((e->compact ? s.border : s.n_ctx) + e->grain - 1) / e->grain) * chunk, false);
    file_io(d + "/local.bin", e->kv_l, 0, (size_t)(e->ring / 32) * e->stride_l * 2, false); file_io(d + "/features.bin", e->feat, 0, (size_t)MAX_POS * DL * D * 4, false); e->recent(d + "/recent.bin", false);
    e->border = s.border; e->settle(s.coarse); e->n_ctx = s.n_ctx; e->n_draft = s.n_draft; e->draft_lo = s.draft_lo; e->high = s.high; e->feat0 = s.feat0; return 1;
}
#ifdef FAR_DUMP
// For the study of key and value formats (long/kvstudy): a context that an engine with 8-bit units saved, in the format of this engine, without reading the
// text again. The old slots come from the recording of their BF16 keys and values (gx_dump while the text was read) through age(), as this engine would have
// made them; the ring and the counters come from the saved context.
int gx_convert(Engine *e, const char *dir, const char *kv) {
    const std::string d = dir; Saved s; file_io(d + "/state.bin", &s, 0, sizeof s, false);
    if (!e->compact || s.magic != MAGIC || s.ring != e->ring || s.fresh != e->fresh || s.layers != e->layers || s.n_ctx > e->cap) return 0;
    FILE *f = fopen(kv, "rb"); if (!f) return 0;
    e->layout(false), e->empty(); bool ok = true; int last = 0;
    for (int border = 0; ok && border + Engine::FAR <= s.border; border += Engine::FAR) {
        for (Layer &a : e->L) if (!a.local) for (far_::Cache &x : a.far) for (int u = 0; u < Engine::FAR / far_::SLOTS; u++) { const int at = (border + far_::SLOTS * u) % x.ring; ok &= fread(x.keys + (size_t)(at / far_::SLOTS) * far_::HALF, 2, far_::HALF, f) == far_::HALF && fread(x.values + (size_t)at * HD, 2, far_::SLOTS * HD, f) == far_::SLOTS * HD; }
        if (ok) e->caches([&](far_::Cache &x) { if (far_::age(x, border)) last = border + Engine::FAR; });
        e->settle(last);
    }
    fclose(f); if (!ok) return 0;
    std::vector<far_::Grid> grids; for (Layer &a : e->L) if (!a.local) for (far_::Cache &x : a.far) grids.push_back(x.grid);
    file_io(d + "/local.bin", e->kv_l, 0, (size_t)(e->ring / 32) * e->stride_l * 2, false); file_io(d + "/features.bin", e->feat, 0, (size_t)MAX_POS * DL * D * 4, false); e->recent(d + "/recent.bin", false);
    size_t n = 0; for (Layer &a : e->L) if (!a.local) for (far_::Cache &x : a.far) x.grid = grids[n++];
    e->border = s.border; e->n_ctx = s.n_ctx; e->n_draft = s.n_draft; e->draft_lo = s.draft_lo; e->high = s.high; e->feat0 = s.feat0; return 1;
}
#endif
// M nodes after the committed context. parent[m] < m or -1 for the last committed position. need[m]: return the top 64 logits of node m, in node order.
// Logits are the raw products of the head; the output multiplier and soft cap are applied by the caller.
void gx_forward(Engine *e, int M, const int *tok, const int *parent, const uint8_t *need, int *id, float *logit) {
    if (M < 1 || M > (e->fine ? (int)FINE : (int)MAX_POS) || e->n_ctx + M > e->cap) die("bad pass size");
    if (e->n_ctx - e->feat0 + M > MAX_POS) e->feat0 = e->n_ctx;                     // the drafter is not in use: drop its features
    if (e->thrift) e->thrift->look(system_::memory(), now());
    e->M = M; e->tok = tok; e->n_need = 0; e->chain = true; e->high = std::max(e->high, e->n_ctx + M);
    for (int m = 0; m < M; m++) {
        const int p = parent ? parent[m] : m - 1; if (p >= m) die("a node comes before its parent");
        e->chain &= p == m - 1;
        e->see[m][0] = p < 0 ? 0 : e->see[p][0]; e->see[m][1] = p < 0 ? 0 : e->see[p][1]; e->see[m][m >> 6] |= 1ull << (m & 63);
        e->pos[m] = p < 0 ? e->n_ctx : e->pos[p] + 1;
        if (!need || need[m]) e->need_row[e->n_need++] = m;
    }
    e->layout(e->sampling && e->border >= e->sampling->least);
    const bool free = e->in_stages() && !e->exact && !e->fine; const double lost = e->clock[13]; e->by = free ? ALL : T;
    if (e->fading && !free) e->fading->all();
    if (e->calm) e->calm->begin(now());
    if (free) e->stages->run(); else e->pool.run([](void *c, int t) { ((Engine *)c)->target(t); }, e);
    if (e->calm && e->clock[13] - lost < .001) e->calm->end(now(), free ? ALL : T);     // threads that wait for the disk sleep, which says nothing
    for (int i = 0; i < e->n_need; i++) e->merge(i, TOP, id + i * TOP, logit + i * TOP, e->by);
    if (e->thrift) e->thrift->ended = now();
}
// Several contexts in one pass, to record many replies at once: the cache is cut into S equal parts, at most a window each, and part s gets the next count[s]
// tokens after its first base[s] positions. need, id and logit as above; the features of node m are in row m. The engine has no context of its own meanwhile;
// it needs a ring as long as the cache (back = cap) and BF16 keys and values (compact = 0).
void gx_many(Engine *e, int S, const int *count, const int *base, const int *tok, const uint8_t *need, int *id, float *logit) {
    e->part_slots = e->cap / S / 32 * 32; if (S > MAX_POS || e->compact || e->ring < e->cap || e->part_slots > e->window) die("this engine was not opened for several contexts");
    if (e->thrift) e->thrift->look(system_::memory(), now());
    int M = 0; e->n_need = 0; e->n_ctx = e->n_draft = e->draft_lo = e->feat0 = 0;
    for (int s = 0; s < S; s++) {
        e->first_of[s] = M; e->base_of[s] = base[s]; if (base[s] + count[s] > e->part_slots || M + count[s] > MAX_POS) die("a context or the pass is full");
        for (int i = 0; i < count[s]; i++, M++) {
            e->owner[M] = s; e->pos[M] = base[s] + i; e->see[M][0] = i ? e->see[M - 1][0] : 0; e->see[M][1] = i ? e->see[M - 1][1] : 0; e->see[M][i >> 6] |= 1ull << (i & 63);
            if (need[M]) e->need_row[e->n_need++] = M;
        }
    }
    if (e->fading) e->fading->all();
    e->first_of[S] = M; e->M = M; e->tok = tok; e->contexts = S; if (M) e->pool.run([](void *c, int t) { ((Engine *)c)->target(t); }, e); e->contexts = 0;
    for (int i = 0; i < e->n_need; i++) e->merge(i, TOP, id + i * TOP, logit + i * TOP);
    if (e->thrift) e->thrift->ended = now();
}
// The first n positions of part `from` also become those of part `to`.
void gx_copy(Engine *e, int S, int from, int to, int n) {
    e->part_slots = e->cap / S / 32 * 32;
    for (auto &a : e->L) for (const KV &c : a.kv) { const KV x = e->part_of(c, from), y = e->part_of(c, to); for (int i = 0; i < n; i += 32) memcpy(k_at(y, i), k_at(x, i), (size_t)64 * HD * 2); }
}
// The same pass over a text, no tree: logp[m] is the log probability of next[m] after token m, over the whole vocabulary.
void gx_score(Engine *e, int M, const int *tok, const int *next, int *id, float *logit, double *logp) {
    e->next = next; gx_forward(e, M, tok, 0, 0, id, logit); e->next = 0;
    for (int m = 0; m < M; m++) { double s = 0; for (int t = 0; t < e->by; t++) s += e->mass[t][m]; logp[m] = std::fma(20, tanh(e->next_z[m] * 0.19611613513818404 / 20), -log(s)); }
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
    while (e->n_draft < e->n_ctx) { e->M = std::min(e->n_ctx - e->n_draft, (int)MAX_POS); if (free_drafts(e, 2)) e->free_draft->run(true); else e->pool.run([](void *c, int t) { ((Engine *)c)->inject(t); }, e); e->n_draft += e->M; }
    e->feat0 = e->n_ctx;
}
// Drafts for the positions after `token`, which is the first one not yet in the context. ids [15][16], unary [15][16], score [15][16 before][16].
// The drafter's words for the positions after `token`, which is the last one of the text so far. ids, own: the TOP best of every level by themselves, [positions of gx_ahead - 1][TOP], if asked for.
void gx_draft(Engine *e, int token, int *ids, float *own) {
    gx_inject(e); e->anchor = token;
    if (e->n_ctx + BLOCK > e->cap) die("context is full");
    e->high = std::max(e->high, e->n_ctx + BLOCK);
    if (free_drafts(e, 1)) e->free_draft->run(false); else e->pool.run([](void *c, int t) { ((Engine *)c)->draft(t); }, e);
    for (int i = 0; i < e->ahead - 1; i++) { if (ids) memcpy(ids + i * TOP, e->level[i].id, TOP * 4); if (own) memcpy(own + i * TOP, e->level[i].own, TOP * 4); }
}
void gx_ahead(Engine *e, int positions) { e->ahead = std::min(std::max(positions, 2), (int)BLOCK); }                       // for the next drafts: the drafter fills only so many positions of its block, the token and the words after it
void gx_view(Engine *e, int first) { e->view = first; }                             // for the next drafts: the drafter does not look at positions before it
void gx_children(Engine *e, int level, int before, float temperature, int keep, int *ids, float *lp) { e->children(level, before, temperature, keep, ids, lp); }
void gx_look(Engine *e, const int *k) { memcpy(e->look, k, sizeof(int) * (BLOCK - 1)); }                                  // 0: the exact scores of all words}
const float *gx_features(Engine *e) { return e->feat; }
#ifdef FAR_DUMP
void gx_dump(Engine *, const char *kv, const char *q) { if (dump_kv) fclose(dump_kv); if (dump_q) fclose(dump_q); dump_kv = kv ? fopen(kv, "ab") : 0; dump_q = q ? fopen(q, "ab") : 0; }
void gx_dump_on(Engine *, int on) { dump_on = on; if (dump_q) fflush(dump_q); if (dump_kv) fflush(dump_kv); }
#endif
void gx_clock(Engine *e, double *out, int reset) { memcpy(out, e->clock, sizeof e->clock); if (reset) memset(e->clock, 0, sizeof e->clock); }
}
