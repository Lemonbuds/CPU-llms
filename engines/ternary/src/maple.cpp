// An engine for Maple-Preview 20B-A1B, a mixture of experts whose weights are -1, 0 and 1, on x86 processors with AVX-512 and AMX. See ../README.md.
#include "layout.h"
#include "tiles.h"
#include "trits.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/futex.h>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
#define AI static inline __attribute__((always_inline))
#define BAR __asm__ volatile("" ::: "memory")                                    // GCC moves vector code across tile instructions

enum { T = 4, NMAX = 512, PL = D + 64, PH = FF + 64, PLANES = 2 };                // threads; positions a pass; bytes of a plane of activations, with room for the last line
static void die(const char *s) { fprintf(stderr, "maple: %s\n", s); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void *big(size_t n) {                                                      // zeroed, on huge pages
    const size_t P = 2 << 20; n = (n + P - 1) / P * P; char *p = (char *)mmap(0, n + P, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) die("out of memory"); p = (char *)(((uintptr_t)p + P - 1) / P * P); madvise(p, n, MADV_HUGEPAGE); return p;
}

// ---- threads: all run the same function and meet at barriers ------------------------------------------------------------------------------
struct Pool {
    std::vector<std::thread> th; alignas(64) std::atomic<uint32_t> seq{0}; alignas(64) std::atomic<int> left{0}; alignas(64) std::atomic<uint32_t> in{0}, epoch{0};
    void (*job)(void *, int) = 0; void *ctx = 0;
    void start() {
        for (int t = 0; t < T; t++) th.emplace_back([this, t] {
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(t % std::thread::hardware_concurrency(), &s); sched_setaffinity(0, sizeof s, &s); if (!tiles_on()) die("the kernel does not grant AMX");
            for (uint32_t seen = 0;; seen++) {
                while (seq.load(std::memory_order_acquire) == seen) syscall(SYS_futex, &seq, FUTEX_WAIT_PRIVATE, seen, 0, 0, 0);
                job(ctx, t); if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) syscall(SYS_futex, &left, FUTEX_WAKE_PRIVATE, 1, 0, 0, 0);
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

// ---- small float kernels --------------------------------------------------------------------------------------------------------------------
AI __m512 exp512(__m512 x) {                                                      // relative error below 2e-7 on [-87, 88]
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)), _mm512_set1_ps(88.f)); const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), 8);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x); r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r); __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, n);
}
AI float squares(const float *x, int n) { __m512 s = _mm512_setzero_ps(); for (int i = 0; i < n; i += 16) { const __m512 v = _mm512_loadu_ps(x + i); s = _mm512_fmadd_ps(v, v, s); } return _mm512_reduce_add_ps(s); }
static void rms(const float *x, const float *w, float *y, int n) {                // y = w x / root mean square of x
    const __m512 k = _mm512_set1_ps(1 / sqrtf(squares(x, n) / n + 1e-6f)); for (int i = 0; i < n; i += 16) _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), k), _mm512_loadu_ps(w + i)));
}

// ---- activations: 15 bits in two planes, x = scale * (128 high + low), low in -64..63 -----------------------------------------------------
struct Act { float scale; int32_t sum; };                                         // sum: of 128 high + low over all inputs
static Act quantize(const float *x, int n, int8_t *q, int plane) {                // q: the high plane, `plane` bytes further the low one
    __m512 top = _mm512_setzero_ps(); for (int i = 0; i < n; i += 16) top = _mm512_max_ps(top, _mm512_abs_ps(_mm512_loadu_ps(x + i)));
    const float most = _mm512_reduce_max_ps(top); if (!(most > 0)) { memset(q, 0, n); memset(q + plane, 0, n); return {0, 0}; }
    const __m512 k = _mm512_set1_ps(16256 / most); __m512i sum = _mm512_setzero_si512();
    for (int i = 0; i < n; i += 16) {
        const __m512i v = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i), k)), h = _mm512_srai_epi32(_mm512_add_epi32(v, _mm512_set1_epi32(64)), 7); sum = _mm512_add_epi32(sum, v);
        _mm_storeu_si128((__m128i *)(q + i), _mm512_cvtepi32_epi8(h)); _mm_storeu_si128((__m128i *)(q + plane + i), _mm512_cvtepi32_epi8(_mm512_sub_epi32(v, _mm512_slli_epi32(h, 7))));
    }
    return {most / 16256, _mm512_reduce_add_epi32(sum)};
}

// ---- products with three-value matrices -----------------------------------------------------------------------------------------------------
static const trits::Decoder DECODER;
#define DOT(s, w, p) __asm__("vpdpbusd %2%{1to16%}, %1, %0" : "+v"(s) : "v"(w), "m"(*(const int32_t *)(p)))      // in assembly: GCC spills such sums otherwise
enum { AHEAD = 8192 };
// One position, one panel: 128 times the sums of the high plane plus those of the low one.
static __attribute__((noinline)) __m512i single(const uint8_t *p, int lines, const int8_t *x, int plane) {
    const __m512i zero = _mm512_setzero_si512(); __m512i s0 = zero, s1 = zero, s2 = zero, s3 = zero, s4 = zero, t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero; const trits::Decoder &d = DECODER;
    const __m512i a0 = d.a0, a1 = d.a1, b0 = d.b0, b1 = d.b1, high = d.high, c0 = d.cut[0], c1 = d.cut[1], c2 = d.cut[2], c3 = d.cut[3], c4 = d.cut[4]; const int8_t *y = x + plane;
    for (int l = 0; l < lines; l++, p += 64, x += 20, y += 20) {
        _mm_prefetch((const char *)p + AHEAD, _MM_HINT_T1); const __m512i z = _mm512_load_si512(p), a = _mm512_permutex2var_epi8(a0, z, a1);
        const __m512i b = _mm512_ternarylogic_epi64(_mm512_permutex2var_epi8(b0, z, b1), a, _mm512_gf2p8affine_epi64_epi8(z, high, 0), 0xF8);
        const __m512i w0 = _mm512_gf2p8affine_epi64_epi8(a, c0, 0), w1 = _mm512_gf2p8affine_epi64_epi8(a, c1, 0), w2 = _mm512_gf2p8affine_epi64_epi8(b, c2, 0), w3 = _mm512_gf2p8affine_epi64_epi8(b, c3, 0), w4 = _mm512_gf2p8affine_epi64_epi8(b, c4, 0);
        DOT(s0, w0, x); DOT(s1, w1, x + 4); DOT(s2, w2, x + 8); DOT(s3, w3, x + 12); DOT(s4, w4, x + 16); DOT(t0, w0, y); DOT(t1, w1, y + 4); DOT(t2, w2, y + 8); DOT(t3, w3, y + 12); DOT(t4, w4, y + 16);
    }
    const auto sum = [](__m512i a, __m512i b, __m512i c, __m512i d, __m512i e) { return _mm512_add_epi32(_mm512_add_epi32(_mm512_add_epi32(a, b), _mm512_add_epi32(c, d)), e); };
    return _mm512_add_epi32(_mm512_slli_epi32(sum(s0, s1, s2, s3, s4), 7), sum(t0, t1, t2, t3, t4));
}
// Many positions, one panel on tiles. x: [rows][plane], rows of both planes in turn; c: [rows, rounded up to 16][16].
struct Unpacked { alignas(64) uint8_t w[(D / 4 + 8) * 64]; };
static void unpack(const uint8_t *p, int lines, Unpacked &u) {
    for (int l = 0; l < lines; l++) { _mm_prefetch((const char *)p + 64 * l + AHEAD, _MM_HINT_T1); __m512i w[5]; DECODER(_mm512_load_si512(p + 64 * l), w); for (int i = 0; i < 5; i++) _mm512_store_si512(u.w + (5 * l + i) * 64, w[i]); }
}
static void several(const Unpacked &u, int in, const int8_t *x, size_t plane, int rows, int32_t *c) {
    BAR;
    for (int r = 0; r < rows; r += 64) {
        const int n = std::min(4, (rows - r + 15) / 16); const int8_t *a = x + r * plane; tile_zero<0>(); tile_zero<1>(); tile_zero<2>(); tile_zero<3>();
        for (int k = 0; k < in / 64; k++) {
            tile_load<7>(u.w + k * 1024, 64); tile_load<4>(a + 64 * k, plane); tile_product<0, 4, 7>(); if (n > 1) { tile_load<5>(a + 16 * plane + 64 * k, plane); tile_product<1, 5, 7>(); }
            if (n > 2) { tile_load<6>(a + 32 * plane + 64 * k, plane); tile_product<2, 6, 7>(); } if (n > 3) { tile_load<4>(a + 48 * plane + 64 * k, plane); tile_product<3, 4, 7>(); }
        }
        tile_out<0>(c + r * 16); if (n > 1) tile_out<1>(c + (r + 16) * 16); if (n > 2) tile_out<2>(c + (r + 32) * 16); if (n > 3) tile_out<3>(c + (r + 48) * 16);
    }
    BAR;
}
AI __m512 half16(const uint16_t *p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)p)); }
// y[n][stride]: n positions times `panels` panels. a: their scales and sums. add: y += k[n] times the products instead of y = products.
template <bool ADD> static void multiply(const uint8_t *p, const uint16_t *scale, int in, int panels, const int8_t *x, size_t plane, const Act *a, int n, float *y, size_t stride, const float *k = 0) {
    const int lines = lines_of(in); const size_t step = panel_bytes(in);
    const auto put = [&](int i, int q, __m512i s, __m512 rows) {
        const __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s, _mm512_set1_epi32(a[i].sum))), _mm512_set1_ps(ADD ? a[i].scale * k[i] : a[i].scale)), rows); float *to = y + i * stride + 16 * q;
        _mm512_storeu_ps(to, ADD ? _mm512_add_ps(_mm512_loadu_ps(to), v) : v);
    };
    if (n == 1) { for (int q = 0; q < panels; q++) put(0, q, single(p + q * step, lines, x, plane), half16(scale + 16 * q)); return; }
    static thread_local Unpacked u; static thread_local std::vector<int32_t> sums; sums.resize((size_t)(2 * n + 16) * 16 + 16); int32_t *c = (int32_t *)(((uintptr_t)sums.data() + 63) & ~(uintptr_t)63);
    for (int q = 0; q < panels; q++) {
        unpack(p + q * step, lines, u); several(u, in, x, plane, 2 * n, c); const __m512 rows = half16(scale + 16 * q);
        for (int i = 0; i < n; i++) put(i, q, _mm512_add_epi32(_mm512_slli_epi32(_mm512_load_si512(c + 32 * i), 7), _mm512_load_si512(c + 32 * i + 16)), rows);
    }
}

// ---- attention ------------------------------------------------------------------------------------------------------------------------------
// One KV head of one layer. k: [slot / 16][pair of dims][slot % 16][2], v: [slot / 2][dim][slot % 2], both BF16. A layer with a window keeps the last positions
// only: position p is in slot p - base, and when the slots run out the last KEEP of them move to the front.
enum { LOCAL = 2048, KEEP = 640 };
struct KV { uint16_t *k, *v; };
AI uint16_t *key_at(const KV &c, int s) { return c.k + (size_t)(s / 16) * 16 * HD + 2 * (s % 16); }
AI uint16_t *value_at(const KV &c, int s) { return c.v + (size_t)(s / 2) * 2 * HD + s % 2; }
AI __m512i bf16(const float *x) { return (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + 16), _mm512_loadu_ps(x)); }
static void put(const KV &c, int s, const float *k, const float *v) {
    alignas(64) uint16_t a[HD], b[HD]; for (int i = 0; i < HD; i += 32) _mm512_store_si512(a + i, bf16(k + i)), _mm512_store_si512(b + i, bf16(v + i));
    uint16_t *p = key_at(c, s), *q = value_at(c, s); for (int i = 0; i < HD / 2; i++) memcpy(p + 32 * i, a + 2 * i, 4); for (int i = 0; i < HD; i++) q[2 * i] = b[i];
}
// rows (at most 16) queries q: [16][HD] BF16; row r sees the slots from[r] to to[r], both included. y: [rows][HD].
static void attend(const KV &c, const uint16_t *q, int rows, const int *from, const int *to, float *y) {
    enum { BLOCK = 1024 }; alignas(64) static thread_local float s[16][BLOCK], o[16][HD]; alignas(64) static thread_local uint16_t w[16][BLOCK];
    int lo = from[0], hi = to[0]; for (int r = 1; r < rows; r++) lo = std::min(lo, from[r]), hi = std::max(hi, to[r]);
    float ref[16], total[16]; for (int r = 0; r < rows; r++) ref[r] = -1e30f, total[r] = 0; memset(y, 0, rows * HD * 4);
    for (int b = lo / 64 * 64; b <= hi; b += BLOCK) {
        const int n = std::min((int)BLOCK, (hi - b) / 64 * 64 + 64); BAR;
        for (int j = 0; j < n; j += 64) {
            tile_zero<0>(); tile_zero<1>(); tile_zero<2>(); tile_zero<3>();
            for (int d = 0; d < 4; d++) {
                const uint16_t *k = c.k + (size_t)(b + j) * HD + d * 512; tile_load<4>(q + 32 * d, HD * 2);
                tile_load<5>(k, 64); tile_floats<0, 4, 5>(); tile_load<6>(k + 16 * HD, 64); tile_floats<1, 4, 6>(); tile_load<7>(k + 32 * HD, 64); tile_floats<2, 4, 7>(); tile_load<5>(k + 48 * HD, 64); tile_floats<3, 4, 5>();
            }
            _tile_stored(0, s[0] + j, BLOCK * 4); _tile_stored(1, s[0] + j + 16, BLOCK * 4); _tile_stored(2, s[0] + j + 32, BLOCK * 4); _tile_stored(3, s[0] + j + 48, BLOCK * 4);
        }
        BAR;
        for (int r = 0; r < rows; r++) {
            const int a = std::max(from[r] - b, 0), z = std::min(to[r] - b + 1, n); if (a >= z) { memset(w[r], 0, n * 2); continue; }          // this row sees nothing of the block
            const auto seen = [&](int i) { return (__mmask16)((i + 16 <= z ? 0xFFFF : i >= z ? 0 : (1 << (z - i)) - 1) & (i >= a ? 0xFFFF : i + 16 <= a ? 0 : 0xFFFF << (a - i))); };
            __m512 top = _mm512_set1_ps(-1e30f); for (int i = a / 16 * 16; i < z; i += 16) top = _mm512_mask_max_ps(top, seen(i), top, _mm512_load_ps(s[r] + i));
            const float m = _mm512_reduce_max_ps(top);
            if (m > ref[r]) { if (total[r] > 0) { const float f = expf(ref[r] - m); total[r] *= f; for (int i = 0; i < HD; i += 16) _mm512_storeu_ps(y + r * HD + i, _mm512_mul_ps(_mm512_loadu_ps(y + r * HD + i), _mm512_set1_ps(f))); } ref[r] = m; }
            const __m512 k = _mm512_set1_ps(ref[r]); __m512 sum = _mm512_setzero_ps();
            for (int i = 0; i < n; i += 32) {
                const __m512 e = _mm512_maskz_mov_ps(seen(i), exp512(_mm512_sub_ps(_mm512_load_ps(s[r] + i), k))), f = _mm512_maskz_mov_ps(seen(i + 16), exp512(_mm512_sub_ps(_mm512_load_ps(s[r] + i + 16), k)));
                sum = _mm512_add_ps(sum, _mm512_add_ps(e, f)); _mm512_store_si512(w[r] + i, (__m512i)_mm512_cvtne2ps_pbh(f, e));
            }
            total[r] += _mm512_reduce_add_ps(sum);
        }
        BAR;
        for (int h = 0; h < 2; h++) {
            tile_zero<0>(); tile_zero<1>(); tile_zero<2>(); tile_zero<3>();
            for (int j = 0; j < n; j += 32) {
                const uint16_t *v = c.v + (size_t)(b + j) * HD + h * 128; tile_load<4>(w[0] + j, BLOCK * 2);
                tile_load<5>(v, HD * 4); tile_floats<0, 4, 5>(); tile_load<6>(v + 32, HD * 4); tile_floats<1, 4, 6>(); tile_load<7>(v + 64, HD * 4); tile_floats<2, 4, 7>(); tile_load<5>(v + 96, HD * 4); tile_floats<3, 4, 5>();
            }
            _tile_stored(0, o[0] + 64 * h, HD * 4); _tile_stored(1, o[0] + 64 * h + 16, HD * 4); _tile_stored(2, o[0] + 64 * h + 32, HD * 4); _tile_stored(3, o[0] + 64 * h + 48, HD * 4);
        }
        BAR;
        for (int r = 0; r < rows; r++) for (int i = 0; i < HD; i += 16) _mm512_storeu_ps(y + r * HD + i, _mm512_add_ps(_mm512_loadu_ps(y + r * HD + i), _mm512_load_ps(o[r] + i)));
    }
    for (int r = 0; r < rows; r++) { const __m512 k = _mm512_set1_ps(1 / total[r]); for (int i = 0; i < HD; i += 16) _mm512_storeu_ps(y + r * HD + i, _mm512_mul_ps(_mm512_loadu_ps(y + r * HD + i), k)); }
}

// ---- the model --------------------------------------------------------------------------------------------------------------------------------
struct Pair { int pos, expert; float weight; };
struct Layer { const float *attn_norm, *q_norm, *k_norm, *ffn_norm; const uint16_t *router; const uint8_t *w; KV kv[KV_HEADS]; int base; };
struct Maple {
    Pool pool; Layer layer[LAYERS]; const uint8_t *w; const float *out_norm; const uint16_t *embeddings, *head; uint8_t *head8; float *head_scale; int n_ctx, pos = 0; double spent[8] = {};
    // of the current pass
    const int *tokens; int n, want; float *logits; float *x, *att, *hidden, *normed; int8_t *q, *qh; Act act[NMAX], acth[NMAX * CHOSEN]; float cosine[NMAX][32], sine[NMAX][32], frequency[32];
    float *trace = 0; float gates[NMAX][EXPERTS]; Pair pair[NMAX * CHOSEN]; int first[EXPERTS + 1], used[EXPERTS], n_used; std::atomic<int> task; uint16_t *qbf[T]; float *qkv[T];
};
AI uint16_t to16(float x) { uint32_t u; memcpy(&u, &x, 4); return (u + 0x7FFF + (u >> 16 & 1)) >> 16; }

static void choose(Maple &m) {                                                    // the eight experts of every position; then the pairs sorted by expert
    static thread_local std::vector<Pair> all; all.clear();
    for (int i = 0; i < m.n; i++) {
        const float *g = m.gates[i]; int best[CHOSEN], n = 0;
        for (int e = 0; e < EXPERTS; e++) { if (n == CHOSEN && g[e] <= g[best[n - 1]]) continue; int j = n < CHOSEN ? n++ : n - 1; for (; j && g[e] > g[best[j - 1]]; j--) best[j] = best[j - 1]; best[j] = e; }
        float s = 0, w[CHOSEN]; for (int j = 0; j < CHOSEN; j++) s += w[j] = expf(g[best[j]] - g[best[0]]); for (int j = 0; j < CHOSEN; j++) all.push_back({i, best[j], w[j] / s});
    }
    int count[EXPERTS + 1] = {}; for (auto &p : all) count[p.expert + 1]++; m.n_used = 0; m.first[0] = 0;
    for (int e = 0; e < EXPERTS; e++) { if (count[e + 1]) m.used[m.n_used++] = e; m.first[e + 1] = m.first[e] + count[e + 1]; }
    int at[EXPERTS]; memcpy(at, m.first, sizeof at); for (auto &p : all) m.pair[at[p.expert]++] = p;
}

static void pass(Maple &m, int t) {
    const int n = m.n, p0 = m.pos; auto &P = m.pool; const auto mine = [&](int count, int &a, int &z) { a = count * t / T, z = count * (t + 1) / T; };
    const auto nothing = [] {}; int a, z; mine(n, a, z);
    for (int i = a; i < z; i++) {
        const uint16_t *e = m.embeddings + (size_t)m.tokens[i] * D; for (int j = 0; j < D; j += 16) _mm512_store_ps(m.x + (size_t)i * D + j, half16(e + j));
        for (int j = 0; j < 32; j++) m.cosine[i][j] = cos((double)(p0 + i) * m.frequency[j]), m.sine[i][j] = sin((double)(p0 + i) * m.frequency[j]);
    }
    P.barrier([&] {
        for (int l = 0; l < LAYERS; l++) if (!global_layer(l)) {
            Layer &L = m.layer[l]; const int s = p0 - L.base; if (s + n <= LOCAL) continue;
            const int by = (s - KEEP) / 16 * 16; for (KV &c : L.kv) { memmove(c.k, c.k + (size_t)by * HD, (size_t)(s - by + 16) * HD * 2); memmove(c.v, c.v + (size_t)by * HD, (size_t)(s - by + 16) * HD * 2); } L.base += by;
        }
    });
    for (int l = 0; l < LAYERS; l++) {
        const Layer &L = m.layer[l]; const bool global = global_layer(l); mine(n, a, z); const double t0 = t ? 0 : now();
        for (int i = a; i < z; i++) { alignas(64) float y[D]; rms(m.x + (size_t)i * D, L.attn_norm, y, D); m.act[i] = quantize(y, D, m.q + (size_t)i * 2 * PL, PL); }
        P.barrier([&] { m.task = 0; });
        for (int g; (g = m.task++) < KV_HEADS;) {                                 // one KV head: its queries, key and value of all positions, then their attention
            float *y = m.qkv[t]; multiply<false>(L.w + ATT_SCALES + (size_t)g * GROUP_ROWS / 16 * panel_bytes(D), (const uint16_t *)L.w + g * GROUP_ROWS, D, GROUP_ROWS / 16, m.q, PL, m.act, n, y, GROUP_ROWS);
            for (int i = 0; i < n; i++) {
                float *q = y + (size_t)i * GROUP_ROWS, *k = q + 4 * HD; const auto turn = [&](float *v) { const __m512 a = _mm512_loadu_ps(v), b = _mm512_loadu_ps(v + 32), c = _mm512_loadu_ps(v + 16), d = _mm512_loadu_ps(v + 48);
                    const __m512 ca = _mm512_loadu_ps(m.cosine[i]), sa = _mm512_loadu_ps(m.sine[i]), cc = _mm512_loadu_ps(m.cosine[i] + 16), sc = _mm512_loadu_ps(m.sine[i] + 16);
                    _mm512_storeu_ps(v, _mm512_fmsub_ps(a, ca, _mm512_mul_ps(b, sa))); _mm512_storeu_ps(v + 32, _mm512_fmadd_ps(b, ca, _mm512_mul_ps(a, sa))); _mm512_storeu_ps(v + 16, _mm512_fmsub_ps(c, cc, _mm512_mul_ps(d, sc))); _mm512_storeu_ps(v + 48, _mm512_fmadd_ps(d, cc, _mm512_mul_ps(c, sc))); };
                for (int h = 0; h < 4; h++) { rms(q + h * HD, L.q_norm, q + h * HD, HD); if (!global) turn(q + h * HD); } rms(k, L.k_norm, k, HD); if (!global) turn(k);
                put(L.kv[g], p0 + i - L.base, k, k + HD); const __m512 s = _mm512_set1_ps(1 / sqrtf(HD));
                for (int h = 0; h < 4; h++) for (int j = 0; j < HD; j += 32) _mm512_store_si512(m.qbf[t] + (size_t)(4 * i + h) * HD + j, (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(_mm512_loadu_ps(q + h * HD + j + 16), s), _mm512_mul_ps(_mm512_loadu_ps(q + h * HD + j), s)));
            }
            for (int i = 0; i < n; i += 4) {
                const int rows = 4 * std::min(4, n - i); int from[16], to[16]; alignas(64) float o[16 * HD]; for (int r = 0; r < rows; r++) to[r] = p0 + i + r / 4 - L.base, from[r] = global ? 0 : std::max(0, p0 + i + r / 4 - WINDOW) - L.base;
                attend(L.kv[g], m.qbf[t] + (size_t)4 * i * HD, rows, from, to, o); for (int r = 0; r < rows; r++) memcpy(m.att + (size_t)(i + r / 4) * D + (g * 4 + r % 4) * HD, o + r * HD, HD * 4);
            }
        }
        P.barrier(nothing); const double t1 = t ? 0 : now();
        for (int i = a; i < z; i++) m.act[i] = quantize(m.att + (size_t)i * D, D, m.q + (size_t)i * 2 * PL, PL);
        P.barrier(nothing); static const std::vector<float> ones(NMAX * CHOSEN, 1.f); mine(D / 16, a, z);
        multiply<true>(L.w + ATT_SCALES + (size_t)(QKV_ROWS / 16 + a) * panel_bytes(D), (const uint16_t *)L.w + QKV_ROWS + 16 * a, D, z - a, m.q, PL, m.act, n, m.x + 16 * a, D, ones.data());
        P.barrier(nothing); mine(n, a, z);
        for (int i = a; i < z; i++) { float *y = m.normed + (size_t)i * D; rms(m.x + (size_t)i * D, L.ffn_norm, y, D); m.act[i] = quantize(y, D, m.q + (size_t)i * 2 * PL, PL); }
        P.barrier(nothing); mine(EXPERTS / 16, a, z);
        for (int g = a; g < z; g++) for (int i = 0; i < n; i++) {                 // the router, FP32 times BF16
            const uint16_t *r = L.router + (size_t)g * 16 * D; const float *y = m.normed + (size_t)i * D; __m512 s[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
            for (int j = 0; j < D; j += 4) for (int u = 0; u < 4; u++) s[u] = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(r + (j + u) * 16))), 16)), _mm512_set1_ps(y[j + u]), s[u]);
            _mm512_storeu_ps(m.gates[i] + 16 * g, _mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
        }
        P.barrier([&] { choose(m); m.task = 0; if (m.trace) memcpy(m.trace + (size_t)(2 * l) * n * D, m.x, (size_t)n * D * 4); }); const double t2 = t ? 0 : now();
        for (int j; (j = m.task++) < m.n_used;) {                                 // the experts' hidden values
            const int e = m.used[j], from = m.first[e], c = m.first[e + 1] - from; const uint8_t *w = L.w + ATTENTION + (size_t)e * EXPERT; static thread_local std::vector<int8_t> buffer; const int8_t *x; Act act[NMAX];
            if (c == 1) x = m.q + (size_t)m.pair[from].pos * 2 * PL, act[0] = m.act[m.pair[from].pos];
            else { buffer.resize((size_t)(c + 8) * 2 * PL + 64); int8_t *b = (int8_t *)(((uintptr_t)buffer.data() + 63) & ~(uintptr_t)63); for (int i = 0; i < c; i++) memcpy(b + (size_t)i * 2 * PL, m.q + (size_t)m.pair[from + i].pos * 2 * PL, 2 * PL), act[i] = m.act[m.pair[from + i].pos]; x = b; }
            float *h = m.hidden + (size_t)from * 2 * FF; multiply<false>(w + EXP_SCALES, (const uint16_t *)w, D, 2 * FF / 16, x, PL, act, c, h, 2 * FF);
            for (int i = 0; i < c; i++, h += 2 * FF) {
                const __m512 top = _mm512_set1_ps(7), low = _mm512_set1_ps(-7), one = _mm512_set1_ps(1);
                for (int k = 0; k < FF; k += 16) { const __m512 g = _mm512_min_ps(_mm512_loadu_ps(h + k), top), u = _mm512_max_ps(_mm512_min_ps(_mm512_loadu_ps(h + FF + k), top), low); _mm512_storeu_ps(h + k, _mm512_mul_ps(_mm512_div_ps(g, _mm512_add_ps(one, exp512(_mm512_sub_ps(_mm512_setzero_ps(), g)))), u)); }
                m.acth[from + i] = quantize(h, FF, m.qh + (size_t)(from + i) * 2 * PH, PH);
            }
        }
        P.barrier([&] { m.task = 0; }); enum { STEP = 8 };
        for (int j; (j = m.task++) < D / 16 / STEP;) {                            // and what they add to 128 of the 2048 outputs, in the order of the experts
            static thread_local std::vector<float> sums; sums.assign((size_t)n * STEP * 16, 0.f); static thread_local std::vector<float> part;
            for (int u = 0; u < m.n_used; u++) {
                const int e = m.used[u], from = m.first[e], c = m.first[e + 1] - from; const uint8_t *w = L.w + ATTENTION + (size_t)e * EXPERT; const uint8_t *p = w + EXP_SCALES + 2 * FF / 16 * panel_bytes(D) + (size_t)j * STEP * panel_bytes(FF); const uint16_t *s = (const uint16_t *)w + 2 * FF + j * STEP * 16;
                if (c == 1) multiply<true>(p, s, FF, STEP, m.qh + (size_t)from * 2 * PH, PH, m.acth + from, 1, sums.data() + (size_t)m.pair[from].pos * STEP * 16, 0, &m.pair[from].weight);
                else { part.resize((size_t)c * STEP * 16); multiply<false>(p, s, FF, STEP, m.qh + (size_t)from * 2 * PH, PH, m.acth + from, c, part.data(), STEP * 16);
                    for (int i = 0; i < c; i++) { float *to = sums.data() + (size_t)m.pair[from + i].pos * STEP * 16; const __m512 k = _mm512_set1_ps(m.pair[from + i].weight); for (int o = 0; o < STEP * 16; o += 16) _mm512_storeu_ps(to + o, _mm512_fmadd_ps(_mm512_loadu_ps(part.data() + (size_t)i * STEP * 16 + o), k, _mm512_loadu_ps(to + o))); } }
            }
            for (int i = 0; i < n; i++) { float *x = m.x + (size_t)i * D + j * STEP * 16; const float *s = sums.data() + (size_t)i * STEP * 16; for (int o = 0; o < STEP * 16; o += 16) _mm512_store_ps(x + o, _mm512_add_ps(_mm512_load_ps(x + o), _mm512_loadu_ps(s + o))); }
        }
        P.barrier([&] { if (m.trace) memcpy(m.trace + (size_t)(2 * l + 1) * n * D, m.x, (size_t)n * D * 4); }); if (!t) { const double t3 = now(); m.spent[global] += t1 - t0; m.spent[2] += t2 - t1; m.spent[3] += t3 - t2; }
    }
    // the output matrix in 8 bits, for the last `want` positions
    const double t0 = t ? 0 : now(); const int f = n - m.want;
    if (m.want) {
        mine(m.want, a, z); for (int i = a; i < z; i++) { float *y = m.normed + (size_t)i * D; rms(m.x + (size_t)(f + i) * D, m.out_norm, y, D); m.act[i] = quantize(y, D, m.q + (size_t)i * 2 * PL, PL); }
        P.barrier([&] { m.task = 0; });
        for (int c; (c = m.task++) < VOCAB / 16 / 8;) for (int g = c * 8; g < c * 8 + 8; g++) {
            const uint8_t *w = m.head8 + (size_t)g * 16 * D; const __m512 scale = _mm512_loadu_ps(m.head_scale + 16 * g);
            if (m.want == 1) {
                const int8_t *x = m.q; __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0, t0 = s0, t1 = s0, t2 = s0, t3 = s0;
                for (int l = 0; l < D / 4; l += 4, w += 256, x += 16) {
                    for (int k = 0; k < 256; k += 64) _mm_prefetch((const char *)w + 8192 + k, _MM_HINT_T1); const __m512i a = _mm512_load_si512(w), b = _mm512_load_si512(w + 64), c = _mm512_load_si512(w + 128), d = _mm512_load_si512(w + 192);
                    DOT(s0, a, x); DOT(s1, b, x + 4); DOT(s2, c, x + 8); DOT(s3, d, x + 12); DOT(t0, a, x + PL); DOT(t1, b, x + PL + 4); DOT(t2, c, x + PL + 8); DOT(t3, d, x + PL + 12);
                }
                const __m512i s = _mm512_add_epi32(_mm512_slli_epi32(_mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3)), 7), _mm512_add_epi32(_mm512_add_epi32(t0, t1), _mm512_add_epi32(t2, t3)));
                _mm512_storeu_ps(m.logits + 16 * g, _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s, _mm512_set1_epi32(128 * m.act[0].sum))), _mm512_set1_ps(m.act[0].scale)), scale));
            } else {
                alignas(64) static thread_local int32_t c[(2 * NMAX + 16) * 16]; several(*(const Unpacked *)w, D, m.q, PL, 2 * m.want, c);
                for (int i = 0; i < m.want; i++) _mm512_storeu_ps(m.logits + (size_t)i * VOCAB + 16 * g, _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_add_epi32(_mm512_slli_epi32(_mm512_load_si512(c + 32 * i), 7), _mm512_load_si512(c + 32 * i + 16)), _mm512_set1_epi32(128 * m.act[i].sum))), _mm512_set1_ps(m.act[i].scale)), scale));
            }
        }
        P.barrier(nothing);
    }
    if (!t) m.spent[4] += now() - t0;
}

static void step(Maple &m, const int *tokens, int n, int want, float *logits) {   // appends n tokens; the logits of the last `want` of them
    if (m.pos + n > m.n_ctx) die("the context is full"); if (n > NMAX) die("too many tokens in a pass");
    m.tokens = tokens, m.n = n, m.want = want, m.logits = logits; m.pool.run([](void *c, int t) { pass(*(Maple *)c, t); }, &m); m.pos += n;
}

// ---- the next token ---------------------------------------------------------------------------------------------------------------------------
static float exact(const Maple &m, const float *h, int word) {                    // the score of one word with its row in FP16; h: the state after the last norm
    const uint16_t *r = m.head + (size_t)word * D; __m512 a = _mm512_setzero_ps(), b = a; for (int j = 0; j < D; j += 32) a = _mm512_fmadd_ps(half16(r + j), _mm512_loadu_ps(h + j), a), b = _mm512_fmadd_ps(half16(r + j + 16), _mm512_loadu_ps(h + j + 16), b);
    return _mm512_reduce_add_ps(_mm512_add_ps(a, b));
}
struct Random { uint64_t s; double next() { uint64_t z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull; z = (z ^ z >> 27) * 0x94D049BB133111EBull; return ((z ^ z >> 31) >> 11) * 0x1p-53; } };
struct Taste { float temperature, top_p; int top_k; };                            // temperature 0: always the likeliest word
// The words within REACH of the best score get exact scores. All others only count in the sum of the probabilities, with their 8-bit scores.
static int pick(Maple &m, const float *logits, const float *h, Taste s, Random &dice) {
    static std::vector<std::pair<float, int>> c; c.clear(); __m512 top = _mm512_set1_ps(-1e30f); for (int i = 0; i < VOCAB; i += 16) top = _mm512_max_ps(top, _mm512_loadu_ps(logits + i));
    const float most = _mm512_reduce_max_ps(top), warm = s.temperature > 0 ? s.temperature : 1, reach = s.temperature > 0 ? std::max(1.f, 7 * warm) : 1.f; const __m512 edge = _mm512_set1_ps(most - reach), k = _mm512_set1_ps(1 / warm), z = _mm512_set1_ps(most); __m512 rest = _mm512_setzero_ps();
    for (int i = 0; i < VOCAB; i += 16) {
        const __m512 x = _mm512_loadu_ps(logits + i); const __mmask16 in = _mm512_cmp_ps_mask(x, edge, _CMP_GE_OQ); for (unsigned b = in; b; b &= b - 1) c.push_back({0, i + __builtin_ctz(b)});
        if (s.temperature > 0) rest = _mm512_mask_add_ps(rest, ~in, rest, exp512(_mm512_mul_ps(_mm512_sub_ps(x, z), k)));
    }
    for (auto &w : c) w.first = exact(m, h, w.second); std::sort(c.begin(), c.end(), [](auto &a, auto &b) { return a.first > b.first || (a.first == b.first && a.second < b.second); }); if (s.temperature <= 0) return c[0].second;
    double all = _mm512_reduce_add_ps(rest); for (auto &w : c) all += w.first = exp((w.first - most) / warm); double kept = 0; size_t n = 0; while (n < c.size() && (n == 0 || (kept < s.top_p * all && (int)n < s.top_k))) kept += c[n++].first;
    double u = dice.next() * kept; for (size_t i = 0; i < n; i++) if ((u -= c[i].first) < 0) return c[i].second; return c[n - 1].second;
}

// ---- for Python -------------------------------------------------------------------------------------------------------------------------------
static const uint8_t *map_file(const std::string &path, size_t need) {
    const int f = open(path.c_str(), O_RDONLY); struct stat st; if (f < 0 || fstat(f, &st) || (size_t)st.st_size != need) die(("missing or of a wrong size: " + path).c_str());
    void *p = mmap(0, need, PROT_READ, MAP_SHARED, f, 0); if (p == MAP_FAILED) die("mmap"); close(f); return (const uint8_t *)p;
}
extern "C" {
Maple *maple_open(const char *dir, int n_ctx) {
    Maple *m = new Maple; const std::string d = std::string(dir) + "/"; m->n_ctx = n_ctx; uint8_t *w = (uint8_t *)big(LAYER * LAYERS); m->w = w;
    { std::vector<std::thread> th; const int f = open((d + "weights.bin").c_str(), O_RDONLY); if (f < 0) die("no weights.bin"); const size_t all = LAYER * LAYERS; std::atomic<size_t> next{0};
      for (int t = 0; t < T; t++) th.emplace_back([&] { const size_t S = 16 << 20; for (size_t a; (a = next.fetch_add(S)) < all;) for (size_t i = a; i < std::min(all, a + S);) { const ssize_t r = pread(f, w + i, std::min(all, a + S) - i, i); if (r <= 0) die("weights.bin is too short"); i += r; } });
      for (auto &t : th) t.join(); close(f); }
    enum { SMALL = 2 * D + 2 * HD + EXPERTS * D }; const float *s = (const float *)map_file(d + "small.bin", ((size_t)SMALL * LAYERS + D) * 4); m->embeddings = (const uint16_t *)map_file(d + "embeddings.f16", (size_t)VOCAB * D * 2); m->head = (const uint16_t *)map_file(d + "head.f16", (size_t)VOCAB * D * 2);
    uint16_t *routers = (uint16_t *)big((size_t)EXPERTS * D * 2 * LAYERS); const size_t slots = LOCAL + 64;
    for (int l = 0; l < LAYERS; l++, s += SMALL) {
        Layer &L = m->layer[l]; L.attn_norm = s, L.q_norm = s + D, L.k_norm = s + D + HD, L.ffn_norm = s + D + 2 * HD, L.w = w + LAYER * l, L.base = 0; uint16_t *r = routers + (size_t)l * EXPERTS * D; const float *g = s + 2 * D + 2 * HD; L.router = r;
        for (int e = 0; e < EXPERTS; e++) for (int j = 0; j < D; j++) r[(size_t)(e / 16) * 16 * D + j * 16 + e % 16] = to16(g[(size_t)e * D + j]);
        const size_t c = global_layer(l) ? (size_t)n_ctx + 128 : slots; for (KV &k : L.kv) k.k = (uint16_t *)big(c * HD * 2), k.v = (uint16_t *)big(c * HD * 2);
    }
    m->out_norm = s; m->head8 = (uint8_t *)big((size_t)VOCAB * D); m->head_scale = (float *)big(VOCAB * 4);
    { std::vector<std::thread> th; for (int t = 0; t < T; t++) th.emplace_back([=] {
        std::vector<float> row(D); for (int v = VOCAB / T * t; v < VOCAB / T * (t + 1); v++) {
            float most = 1e-9f; for (int j = 0; j < D; j += 16) { const __m512 x = half16(m->head + (size_t)v * D + j); _mm512_storeu_ps(&row[j], x); most = std::max(most, _mm512_reduce_max_ps(_mm512_abs_ps(x))); }
            m->head_scale[v] = most / 127; for (int j = 0; j < D; j++) m->head8[(size_t)(v / 16) * 16 * D + j / 4 * 64 + v % 16 * 4 + j % 4] = (int)lrintf(row[j] * 127 / most) + 128;
        } }); for (auto &t : th) t.join(); }
    m->x = (float *)big((size_t)NMAX * D * 4); m->att = (float *)big((size_t)NMAX * D * 4); m->normed = (float *)big((size_t)NMAX * D * 4); m->q = (int8_t *)big((size_t)(NMAX + 8) * 2 * PL); m->qh = (int8_t *)big((size_t)(NMAX * CHOSEN + 8) * 2 * PH); m->hidden = (float *)big((size_t)NMAX * CHOSEN * 2 * FF * 4);
    for (int t = 0; t < T; t++) m->qbf[t] = (uint16_t *)big((size_t)(NMAX * 4 + 16) * HD * 2), m->qkv[t] = (float *)big((size_t)NMAX * GROUP_ROWS * 4);
    for (int j = 0; j < 32; j++) m->frequency[j] = pow(10000., -2. * j / 64); m->pool.start(); return m;
}
void maple_step(Maple *m, const int *tokens, int n, int want, float *logits) { step(*m, tokens, n, want, logits); }
// Appends `n` tokens and then its own words until one of `stops` (it is part of the result, but not appended) or `most` words. when: seconds since the start for every word.
int maple_write(Maple *m, const int *tokens, int n, int most, float temperature, float top_p, int top_k, uint64_t seed, const int *stops, int n_stops, int *out, double *when) {
    static std::vector<float> logits(VOCAB); static float h[D]; Random dice{seed}; const double t0 = now();
    for (int i = 0; i < n; i += NMAX) step(*m, tokens + i, std::min((int)NMAX, n - i), i + NMAX >= n, logits.data());
    for (int c = 0;; c++) {
        if (c == most) return c; rms(m->x + (size_t)(m->n - 1) * D, m->out_norm, h, D); out[c] = pick(*m, logits.data(), h, {temperature, top_p, top_k}, dice); if (when) when[c] = now() - t0;
        if (std::find(stops, stops + n_stops, out[c]) != stops + n_stops || m->pos == m->n_ctx) return c + 1; if (c + 1 < most) step(*m, out + c, 1, 1, logits.data());
    }
}
void maple_cut(Maple *m, int pos) { if (pos > m->pos || pos < 0) die("cut"); m->pos = pos; for (Layer &L : m->layer) if (L.base && pos - WINDOW < L.base) { if (pos) die("cut too far back for the layers with a window"); L.base = 0; } }
int maple_pos(Maple *m) { return m->pos; }
void maple_trace(Maple *m, float *to) { m->trace = to; }                           // [2 LAYERS][n][D]: the states after the attention and after the experts of every layer
const float *maple_states(Maple *m) { return m->x; }                            // [positions of the last pass][D]: what goes into the last norm
void maple_spent(Maple *m, double *s, int clear) { memcpy(s, m->spent, sizeof m->spent); if (clear) memset(m->spent, 0, sizeof m->spent); }
}
