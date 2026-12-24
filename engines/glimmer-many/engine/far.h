// Attention of many queries over a long context whose keys and values are kept in 8 bits. Needs AMX-INT8, AVX512-VBMI, VNNI and BF16.
//
//   sum[i] = sum over j of 2^score(i, j) * value_j,   total[i] = sum over j of 2^score(i, j),   score = q_i . (key_j - mean) * log2(e) / sqrt(HD)
//
// The softmax does not see the mean: it changes all scores of a query by the same amount. Two threads can share the slots; their sums are added.
//
// The newest slots, up to FAR and the nodes of a pass, are kept in BF16 and computed in float. All others go through integers. The usual path turns every
// integer score into a float, takes its exponential, rounds that to 16 bits and multiplies 16-bit values. Here a score stays an integer until it is an 8-bit
// weight: the reference of the query minus the score, times a constant, is the index into a table of 64 powers of two, five an octave. A weight above the
// reference (about ten a query, whatever the length) is computed exactly instead. All other work is integer sums.
//
// Precision. Keys and values have one grid for each dimension, the same for all slots of a head, so scores of all slots compare without a scale for every
// slot. No number is ever cut off: when a slot does not fit the grid of a dimension, that grid becomes coarser and the older slots follow (age). A query that
// does not fit gets a scale of its own. The error of a score is about 0.07 nats. Weights are rounded with one of 16 offsets in turn, so that weights far
// below one unit count correctly on average.
//
// Every query gets the same result in any company: nothing depends on the other queries of the call or on their number.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>
#define FAR_AI inline __attribute__((always_inline))
#define FAR_BAR asm volatile("" ::: "memory")                                       // GCC moves vector code across tile instructions

namespace far_ {
enum { HD = 128, SLOTS = 64, HALF = SLOTS * HD, UNIT = 2 * HALF, BLOCK = 8, FAR = BLOCK * SLOTS, MAX_Q = 256 };       // a unit: the keys of 64 slots, then their values
enum { STEPS = 5, FREE = 64, FACTOR = 280 };                                        // table steps an octave; distance of the reference from the lower end of the index; score units to steps, of 32768
constexpr float SCORE = 1.44269504f / 11.3137085f, FINEST = SCORE * 32768 * STEPS / FACTOR;                 // log2(e) / sqrt(HD); a query's integers are at most round(q * FINEST / grid.k)
struct Grid { float k[HD], v[HD], mean[HD]; };                                      // integers: round((key - mean) * grid.k), round(value * grid.v)
// Grids to begin with, from what a layer's numbers are like, by dimension: mean of the keys; largest and root mean square of the keys without it; root mean
// square of the queries; largest value. The first of the two bounds for the keys gives the product of key and query its least error.
static inline void make_grid(Grid &g, const float *k_mean, const float *k_top, const float *k_rms, const float *q_rms, const float *v_top) {
    for (int i = 0; i < HD; i++) g.mean[i] = k_mean[i], g.k[i] = std::min(sqrtf(FINEST * q_rms[i] / k_rms[i]), 127 / (1.2f * k_top[i])), g.v[i] = 127 / (2 * v_top[i]);
}
// The keys and values of one head: the slots before the last multiple of FAR in 8 bits, `units`, the others in BF16 in a ring of `ring` slots (a multiple
// of SLOTS): keys [unit][HD][SLOTS], values [unit][SLOTS][HD].
struct Cache { int8_t *units = 0; uint16_t *keys = 0, *values = 0; int ring = 0; Grid grid; };
// Where a number of a slot is in its unit. Keys: tiles of 16 slots x 64 dimensions, four dimensions side by side. Values: tiles of 64 slots x 16
// dimensions, four slots side by side, in the order in which the weights leave the registers.
constexpr int key_place(int slot, int i) { return slot / 16 * 2048 + i / 64 * 1024 + i % 64 / 4 * 64 + slot % 16 * 4 + i % 4; }
constexpr int value_place(int slot, int i) { return HALF + i / 16 * 1024 + (slot / 4 % 4 * 4 + slot / 16) * 64 + i % 16 * 4 + slot % 4; }
static FAR_AI __m128i grid8(__m512 x, __m512 g) { return _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(x, g))); }
static FAR_AI __m512 wide(__m256i x) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(x), 16)); }                     // BF16 to float
static FAR_AI __m512i bf16(const float *x) { return (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + 16), _mm512_loadu_ps(x)); }
// ---- the cache. A new slot goes to the ring.
static inline void put(const Cache &c, int slot, const float *k, const float *v) {
    const int s = slot % c.ring; alignas(64) uint16_t b[HD]; uint16_t *p = c.keys + (size_t)(s / SLOTS) * HALF + s % SLOTS;
    for (int i = 0; i < HD; i += 32) _mm512_store_si512(b + i, bf16(k + i)), _mm512_storeu_si512(c.values + (size_t)s * HD + i, bf16(v + i));
    for (int i = 0; i < HD; i++, p += SLOTS) *p = b[i];
}
static inline void move(const Cache &c, int from, int to) {
    from %= c.ring; to %= c.ring; const uint16_t *p = c.keys + (size_t)(from / SLOTS) * HALF + from % SLOTS; uint16_t *q = c.keys + (size_t)(to / SLOTS) * HALF + to % SLOTS;
    for (int i = 0; i < HD; i++, p += SLOTS, q += SLOTS) *q = *p;
    memmove(c.values + (size_t)to * HD, c.values + (size_t)from * HD, 2 * HD);
}
static inline void put8(int8_t *unit, int slot, const float *k, const float *v, const Grid &g) {        // k without the mean
    for (int i = 0; i < HD; i += 16) {
        alignas(16) int32_t a[4]; _mm_store_si128((__m128i *)a, grid8(_mm512_loadu_ps(k + i), _mm512_loadu_ps(g.k + i))); for (int j = 0; j < 4; j++) memcpy(unit + key_place(slot, i + 4 * j), a + j, 4);
        _mm512_mask_storeu_epi8(unit + value_place(slot & ~3, i), 0x1111111111111111ull << slot % 4, _mm512_slli_epi32(_mm512_and_si512(_mm512_cvtepi8_epi32(grid8(_mm512_loadu_ps(v + i), _mm512_loadu_ps(g.v + i))), _mm512_set1_epi32(255)), 8 * (slot % 4)));
    }
}
// The FAR slots from `first` on, a multiple of FAR, go from the ring to 8 bits. Returns whether they did not fit the grid: then it is coarser now, and the
// older units have been rounded to it.
static bool age(Cache &c, int first) {
    Grid &g = c.grid; std::vector<float> x((size_t)2 * FAR * HD); float *const k = x.data(), *const v = k + (size_t)FAR * HD; float top[2 * HD] = {}, change[2 * HD]; std::vector<int> coarser;
    for (int n = 0; n < FAR; n++) {
        const int s = (first + n) % c.ring; const uint16_t *p = c.keys + (size_t)(s / SLOTS) * HALF + s % SLOTS; alignas(64) uint16_t b[HD]; for (int i = 0; i < HD; i++, p += SLOTS) b[i] = *p;
        float *a = k + (size_t)n * HD, *w = v + (size_t)n * HD;
        for (int i = 0; i < HD; i += 16) _mm512_storeu_ps(a + i, _mm512_sub_ps(wide(_mm256_load_si256((const __m256i *)(b + i))), _mm512_loadu_ps(g.mean + i))), _mm512_storeu_ps(w + i, wide(_mm256_loadu_si256((const __m256i *)(c.values + (size_t)s * HD + i))));
        for (int i = 0; i < HD; i++) top[i] = std::max(top[i], fabsf(a[i])), top[HD + i] = std::max(top[HD + i], fabsf(w[i]));
    }
    for (int i = 0; i < 2 * HD; i++) { float &s = i < HD ? g.k[i] : g.v[i - HD]; if (top[i] * s > 127) { const float next = 127 / ((i < HD ? 1.2f : 1.5f) * top[i]); change[i] = next / s; s = next; coarser.push_back(i); } }
    if (coarser.size()) for (int u = 0; u < first / SLOTS; u++) for (int i : coarser) for (int s = 0; s < SLOTS; s++) { int8_t &b = c.units[(size_t)u * UNIT + (i < HD ? key_place(s, i) : value_place(s, i - HD))]; b = (int8_t)lrintf(b * change[i]); }
    for (int n = 0; n < FAR; n++) put8(c.units + (size_t)((first + n) / SLOTS) * UNIT, n % SLOTS, k + (size_t)n * HD, v + (size_t)n * HD, g);
    return coarser.size() > 0;
}
static FAR_AI __m512 value16(const int8_t *unit, int slot, int i) { return _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_sll_epi32(_mm512_loadu_si512(unit + value_place(slot & ~3, i)), _mm_cvtsi32_si128(24 - 8 * (slot % 4))), 24)); }     // times grid.v
static FAR_AI __m512 power2(__m512 y) {                                           // 2^y, relative error below 8e-5
    const __m512 n = _mm512_roundscale_ps(y, 8), f = _mm512_sub_ps(y, n); __m512 p = _mm512_set1_ps(0.055170949548482895f);
    for (float c : {0.2426096349954605f, 0.6932609677314758f, 0.9999281764030457f}) p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, n);
}
struct Work {                                                                      // of one thread, about 1 MB; most of it is used only with MAX_Q queries
    alignas(64) uint8_t table[16][64]; alignas(64) int8_t x[2][4][16][64]; alignas(64) uint32_t ref[MAX_Q], factor[MAX_Q]; alignas(64) int32_t n[MAX_Q][16]; alignas(64) uint8_t w[MAX_Q / 32][BLOCK][32][64];
    alignas(64) int32_t acc[MAX_Q * HD]; alignas(64) int8_t q8[MAX_Q * HD]; alignas(64) float qf[MAX_Q][HD], sum[MAX_Q][HD], total[MAX_Q]; float near[MAX_Q], best[MAX_Q], one[MAX_Q], octave[MAX_Q]; int over[MAX_Q]; long exceptions = 0;     // octave: score units an octave; factor: units to steps
    alignas(64) float k[HD][SLOTS], v[SLOTS][HD];                                   // a unit of the ring
    const int8_t *at[BLOCK], *soon[BLOCK]; int nq = 0, to_come = 0, asked = 0, rate = 1;     // units of this block and of the next one; lines of the next one, how many of them have been asked for, and how many at a time
    Work() { for (int k = 0; k < 16; k++) for (int d = 0; d < 64; d++) table[k][d] = d == 63 ? 0 : (uint8_t)std::min(255., floor(255 * exp2(-d / (double)STEPS) + (k + .5) / 16)); }
    FAR_AI void fetch(int lines) { for (int i = lines * rate; i > 0 && asked < to_come; i--, asked++) _mm_prefetch((const char *)soon[asked / (UNIT / 64)] + asked % (UNIT / 64) * 64, _MM_HINT_T1); }      // spread over the work
};
// ---- the queries of a call: [nq][HD]. Clears the sums.
static inline void queries(Work &W, const Grid &grid, const float *q, int nq) {
    const int all = (nq + 31) & ~31; __m512 g[HD / 16]; for (int j = 0; j < HD; j += 16) g[j / 16] = _mm512_div_ps(_mm512_set1_ps(SCORE), _mm512_loadu_ps(grid.k + j));
    for (int i = 0; i < all; i++) {
        alignas(64) int8_t z[HD] = {}; W.factor[i] = FACTOR * 0x10001; W.octave[i] = 32768.f * STEPS / FACTOR;
        if (i < nq) {
            __m512 top = _mm512_setzero_ps(); for (int j = 0; j < HD; j += 16) { const __m512 x = _mm512_mul_ps(_mm512_loadu_ps(q + (size_t)i * HD + j), g[j / 16]); _mm512_store_ps(W.qf[i] + j, x); top = _mm512_max_ps(top, _mm512_abs_ps(x)); }
            const int f = std::max((int)FACTOR, (int)ceilf(32768.f * STEPS / 127 * _mm512_reduce_max_ps(top))); W.factor[i] = (uint32_t)f * 0x10001; W.octave[i] = 32768.f * STEPS / f;      // the least factor with which the integers fit
            for (int j = 0; j < HD; j += 16) _mm_store_si128((__m128i *)(z + j), grid8(_mm512_load_ps(W.qf[i] + j), _mm512_set1_ps(W.octave[i])));
        }
        int8_t *t = W.q8 + (size_t)(i / 16) * 2048 + i % 16 * 64; memcpy(t, z, 64); memcpy(t + 1024, z + 64, 64);
    }
    memset(W.sum, 0, (size_t)all * HD * 4); memset(W.total, 0, (size_t)all * 4); memset(W.near, 0, (size_t)all * 4); W.nq = nq; W.exceptions = 0;
}
static FAR_AI void integers(const int8_t *q, const int8_t *k, int32_t (*x)[16][16]) {            // scores of 16 queries for the 64 slots of a unit: x[slot / 16][query][slot % 16]
    _tile_loadd(4, q, 64); _tile_loadd(6, q + 1024, 64); _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    _tile_loadd(5, k, 64); _tile_dpbssd(0, 4, 5); _tile_loadd(5, k + 2048, 64); _tile_dpbssd(1, 4, 5); _tile_loadd(5, k + 4096, 64); _tile_dpbssd(2, 4, 5); _tile_loadd(5, k + 6144, 64); _tile_dpbssd(3, 4, 5);
    _tile_loadd(5, k + 1024, 64); _tile_dpbssd(0, 6, 5); _tile_loadd(5, k + 3072, 64); _tile_dpbssd(1, 6, 5); _tile_loadd(5, k + 5120, 64); _tile_dpbssd(2, 6, 5); _tile_loadd(5, k + 7168, 64); _tile_dpbssd(3, 6, 5);
    _tile_stored(0, x[0], 64); _tile_stored(1, x[1], 64); _tile_stored(2, x[2], 64); _tile_stored(3, x[3], 64); FAR_BAR;
}
// ---- the newest slots, in float: for the queries [from, to) those slots of unit `u` of the context that they see, bits of see[i % nodes]. Units in their
// order, all before far(). Sums run from slot to slot, so they do not depend on the slot numbers: the ancestors of a node of a draft tree are not in a row.
static inline void near(Work &W, const Cache &c, int u, const uint64_t *see, int nodes, int from, int to) {
    u %= c.ring / SLOTS; const uint16_t *k = c.keys + (size_t)u * HALF, *v = c.values + (size_t)u * HALF; uint64_t any = 0; for (int m = 0; m < nodes; m++) any |= see[m];
    for (int j = 0; j < HD; j++) { const __m512 m = _mm512_set1_ps(c.grid.mean[j]), g = _mm512_set1_ps(c.grid.k[j]); for (int s = 0; s < SLOTS; s += 16) _mm512_store_ps(W.k[j] + s, _mm512_mul_ps(_mm512_sub_ps(wide(_mm256_loadu_si256((const __m256i *)(k + j * SLOTS + s))), m), g)); }
    for (uint64_t m = any; m; m &= m - 1) { const int s = (int)__builtin_ctzll(m); for (int j = 0; j < HD; j += 16) _mm512_store_ps(W.v[s] + j, _mm512_mul_ps(wide(_mm256_loadu_si256((const __m256i *)(v + s * HD + j))), _mm512_loadu_ps(c.grid.v + j))); }
    for (int i = from; i < to; i += 2) {                                             // two queries at a time
        const int two = std::min(2, to - i); const float *q0 = W.qf[i], *q1 = W.qf[i + two - 1]; __m512 a[2][4]; for (auto &x : a) for (auto &y : x) y = _mm512_setzero_ps();
        for (int j = 0; j < HD; j++) { const __m512 x = _mm512_set1_ps(q0[j]), y = _mm512_set1_ps(q1[j]); for (int s = 0; s < 4; s++) { const __m512 z = _mm512_load_ps(W.k[j] + 16 * s); a[0][s] = _mm512_fmadd_ps(x, z, a[0][s]); a[1][s] = _mm512_fmadd_ps(y, z, a[1][s]); } }
        for (int h = 0; h < two; h++) {
            alignas(64) float w[SLOTS]; for (int s = 0; s < 4; s++) _mm512_store_ps(w + 16 * s, power2(a[h][s])); float *sum = W.sum[i + h], t = W.total[i + h]; __m512 s[8]; for (int j = 0; j < 8; j++) s[j] = _mm512_load_ps(sum + 16 * j);
            for (uint64_t m = see[(i + h) % nodes]; m; m &= m - 1) { const int n = (int)__builtin_ctzll(m); const __m512 e = _mm512_set1_ps(w[n]); t += w[n]; for (int j = 0; j < 8; j++) s[j] = _mm512_fmadd_ps(e, _mm512_load_ps(W.v[n] + 16 * j), s[j]); }
            for (int j = 0; j < 8; j++) _mm512_store_ps(sum + 16 * j, s[j]);
            W.total[i + h] = W.near[i + h] = t;
        }
    }
}
// ---- all older slots
static __attribute__((noinline)) void exact(Work &W, Work &S, const int8_t (*x)[16][64], int u, int g) {      // the weights above the reference: 16 queries from 16 g of S, unit u of the block
    const __m512i c = _mm512_set1_epi8(FREE), high = _mm512_set1_epi8((char)0xc0); const int8_t *unit = W.at[u];
    for (int r = 0; r < 16; r++) {
        const int i = 16 * g + r; const __m512i ref = _mm512_set1_epi32((int)S.ref[i]), f = _mm512_set1_epi32((int)S.factor[i]), a = _mm512_packs_epi32(_mm512_load_si512(x[0][r]), _mm512_load_si512(x[1][r])), b = _mm512_packs_epi32(_mm512_load_si512(x[2][r]), _mm512_load_si512(x[3][r]));
        const __m512i y = _mm512_packs_epi16(_mm512_mulhrs_epi16(_mm512_subs_epi16(ref, a), f), _mm512_mulhrs_epi16(_mm512_subs_epi16(ref, b), f));
        uint64_t m = _mm512_test_epi8_mask(_mm512_xor_si512(y, c), high); if (!m) continue;
        _mm512_mask_storeu_epi8(W.w[i / 32][u][i % 32], m, _mm512_setzero_si512()); S.over[i] += (int)_mm_popcnt_u64(m); float *s = S.sum[i];
        for (; m; m &= m - 1) {
            const int p = (int)__builtin_ctzll(m), slot = p / 4 % 4 * 16 + p / 16 * 4 + p % 4; alignas(64) int8_t k[HD]; __m512 t = _mm512_setzero_ps();
            for (int j = 0; j < HD; j += 64) _mm512_store_si512(k + j, _mm512_i32gather_epi32(_mm512_setr_epi32(0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960), unit + key_place(slot, j), 1));
            for (int j = 0; j < HD; j += 16) t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i *)(k + j)))), _mm512_load_ps(S.qf[i] + j), t);       // the score with the query as it was
            const float score = _mm512_reduce_add_ps(t); const __m512 e = power2(_mm512_set1_ps(score)); S.total[i] += _mm512_cvtss_f32(e); S.best[i] = std::max(S.best[i], score);
            for (int j = 0; j < HD; j += 16) _mm512_store_ps(s + j, _mm512_fmadd_ps(e, value16(unit, slot, j), _mm512_load_ps(s + j)));
        }
    }
}
static FAR_AI void weigh(const int8_t (*x)[16][64], const uint32_t *ref_, uint8_t (*w)[64], const __m512i &t, int r, __m512i &bad) {      // 64 weights of query r; its factor lies MAX_Q behind its reference
    const __m512i ref = _mm512_set1_epi32((int)ref_[r]), f = _mm512_set1_epi32((int)ref_[MAX_Q + r]), c = _mm512_set1_epi8(FREE);
    const __m512i a = _mm512_packs_epi32(_mm512_load_si512(x[0][r]), _mm512_load_si512(x[1][r])), b = _mm512_packs_epi32(_mm512_load_si512(x[2][r]), _mm512_load_si512(x[3][r]));
    const __m512i y = _mm512_packs_epi16(_mm512_mulhrs_epi16(_mm512_subs_epi16(ref, a), f), _mm512_mulhrs_epi16(_mm512_subs_epi16(ref, b), f));      // 64 to 126: index into the table; 127: no weight; below 64: too large for it
    _mm512_store_si512(w[r], _mm512_permutexvar_epi8(y, t)); bad = _mm512_ternarylogic_epi32(bad, y, c, 0xf6);                                         // bad | (y ^ c)
}
// One step of scores(): 16 queries q against the 64 slots of k. The products of a cell stretch over two steps, because a product must not wait for one of
// the three before it. Between them the weights of the cell two steps before are made from its scores `old`.
template <bool IS, bool HAD, bool OLD> static FAR_AI void cell(Work &W, Work &S, const int8_t *__restrict k, const int8_t *__restrict pk, const int8_t *__restrict q, int8_t *__restrict px, const int8_t (*old)[16][64], const uint32_t *__restrict ref, uint8_t (*__restrict w)[64], int phase, int ou, int og) {
    const __m512i t = _mm512_load_si512(W.table[phase & 15]); __m512i bad = _mm512_setzero_si512();
#define FAR_VEC(r) if (OLD) weigh(old, ref, w, t, 2 * r, bad), weigh(old, ref, w, t, 2 * r + 1, bad); W.fetch(1); FAR_BAR;
    if (HAD) _tile_stored(0, px, 64);
    if (IS) { _tile_zero(0); _tile_loadd(4, q, 64); _tile_loadd(5, k, 64); _tile_dpbssd(0, 4, 5); } FAR_VEC(0)
    if (HAD) { _tile_loadd(7, pk + 7168, 64); _tile_dpbssd(3, 6, 7); } FAR_VEC(1)
    if (HAD) _tile_stored(1, px + 1024, 64);
    if (IS) { _tile_zero(1); _tile_loadd(5, k + 2048, 64); _tile_dpbssd(1, 4, 5); } FAR_VEC(2)
    if (IS) { _tile_loadd(6, q + 1024, 64); _tile_loadd(7, k + 1024, 64); _tile_dpbssd(0, 6, 7); } FAR_VEC(3)
    if (HAD) _tile_stored(2, px + 2048, 64);
    if (IS) { _tile_zero(2); _tile_loadd(5, k + 4096, 64); _tile_dpbssd(2, 4, 5); } FAR_VEC(4)
    if (IS) { _tile_loadd(7, k + 3072, 64); _tile_dpbssd(1, 6, 7); } FAR_VEC(5)
    if (HAD) _tile_stored(3, px + 3072, 64);
    if (IS) { _tile_zero(3); _tile_loadd(5, k + 6144, 64); _tile_dpbssd(3, 4, 5); } FAR_VEC(6)
    if (IS) { _tile_loadd(7, k + 5120, 64); _tile_dpbssd(2, 6, 7); } FAR_VEC(7)
#undef FAR_VEC
    if (OLD) { const __mmask64 m = _mm512_test_epi8_mask(bad, _mm512_set1_epi8((char)0xc0)); if (__builtin_expect(!_kortestz_mask64_u8(m, m), 0)) { exact(W, S, old, ou, og); FAR_BAR; } }
}
static inline void scores(Work &W, Work &S, int first, int groups, const int *phase) {      // the weights of a block: units outside, groups of 16 queries of S inside, [first, groups)
    const int cells = BLOCK * (groups - first); const int8_t *pk = 0; int8_t *px = 0, *before = 0; int u = 0, g = first, ou = 0, og = first;
    for (int c = 0; c < cells + 2; c++) {
        const int8_t *k = c < cells ? W.at[u] : 0, *q = S.q8 + (size_t)g * 2048; int8_t *x = W.x[c & 1][0][0]; const auto *old = (const int8_t (*)[16][64])before; auto *w = W.w[og / 2][ou & (BLOCK - 1)] + og % 2 * 16; const uint32_t *ref = S.ref + 16 * og; const int f = phase[ou & (BLOCK - 1)];
        if (c >= 2 && c < cells) cell<true, true, true>(W, S, k, pk, q, px, old, ref, w, f, ou, og);
        else if (c == 0) cell<true, false, false>(W, S, k, pk, q, px, old, ref, w, f, 0, 0); else if (c == 1) cell<true, true, false>(W, S, k, pk, q, px, old, ref, w, f, 0, 0);
        else if (c == cells) cell<false, true, true>(W, S, k, pk, q, px, old, ref, w, f, ou, og); else cell<false, false, true>(W, S, k, pk, q, px, old, ref, w, f, ou, og);
        if (c >= 2 && ++og == groups) og = first, ou++;
        if (++g == groups) g = first, u++;
        before = px; px = x; pk = k;
    }
}
static inline void values(Work &W, Work &S, int first, int batches) {             // adds a block's values times weights, and on the way its weights, for batches [first, batches) of 32 queries of S
    const __m512i ones = _mm512_set1_epi8(1);
    for (int b = first; b < batches; b++) for (int d = 0; d < 4; d++) {             // 32 queries, 32 dimensions; the weights of 8 of the queries
        int32_t *a = S.acc + (size_t)b * 4096 + d * 1024; __m512i s[8]; int32_t (*n)[16] = S.n + 32 * b + 8 * d;
        _tile_loadd(0, a, 64); _tile_loadd(1, a + 256, 64); _tile_loadd(2, a + 512, 64); _tile_loadd(3, a + 768, 64);
        for (int u = 0; u < BLOCK; u++) {
            const int8_t *v = W.at[u] + HALF + d * 2048; const uint8_t *w = W.w[b][u][0];
            _tile_loadd(4, w, 64); _tile_loadd(6, v, 64); _tile_dpbusd(0, 4, 6); _tile_loadd(7, v + 1024, 64); _tile_dpbusd(1, 4, 7); _tile_loadd(5, w + 1024, 64); _tile_dpbusd(2, 5, 6); _tile_dpbusd(3, 5, 7); FAR_BAR; W.fetch(4); FAR_BAR;
        }
        for (int i = 0; i < 8; i++) s[i] = _mm512_load_si512(n[i]);
        for (int u = 0; u < BLOCK; u++) for (int i = 0; i < 8; i++) s[i] = _mm512_dpbusd_epi32(s[i], _mm512_load_si512(W.w[b][u][8 * d + i]), ones);
        for (int i = 0; i < 8; i++) _mm512_store_si512(n[i], s[i]);
        FAR_BAR; _tile_stored(0, a, 64); _tile_stored(1, a + 256, 64); _tile_stored(2, a + 512, 64); _tile_stored(3, a + 768, 64);
    }
}
// A new reference for query i: 1/64 of the total as far as it can be told, but no more than the largest weight seen. far: the sum so far of the weights of
// older slots; more: slots still to come for each one in it.
static inline void refer(Work &W, int i, float far, float more) {
    const float level = std::max(-40.f, std::min(std::min(log2f(W.near[i] + far * std::max(1.f, .5f * (1 + more))) - 6, W.best[i]), 32767 / W.octave[i] - (float)FREE / STEPS)); const int ref = (int)lrintf((level + (float)FREE / STEPS) * W.octave[i]);
    W.ref[i] = (uint32_t)ref << 16 | (uint32_t)(ref & 0xffff); W.one[i] = exp2f(ref / W.octave[i] - (float)FREE / STEPS) / (255 * 1.0008f);          // 1.0008: mean of 2^x over a step
}
static inline void flush(Work &W, int i) {                                         // the integer sums of query i go to its float sums
    const __m512 one = _mm512_set1_ps(W.one[i]); int32_t *a = W.acc + (size_t)(i / 32) * 4096 + i % 32 / 16 * 512 + 16 * (i % 16); float *s = W.sum[i];
    for (int d = 0; d < 4; d++) for (int h = 0; h < 2; h++) { int32_t *x = a + d * 1024 + h * 256; float *y = s + 32 * d + 16 * h; _mm512_store_ps(y, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(x)), one, _mm512_load_ps(y))); _mm512_store_si512(x, _mm512_setzero_si512()); }
    W.total[i] += (float)_mm512_reduce_add_epi32(_mm512_load_si512(W.n[i])) * W.one[i]; _mm512_store_si512(W.n[i], _mm512_setzero_si512()); W.exceptions += W.over[i]; W.over[i] = 0;
}
// Some queries of a thread's work, [from, to) in steps of 32, from one block of its slots on.
struct Share { Work *of; const int8_t *base; int first, blocks, block, next, from, to; };      // blocks: all of them; next: how many must be done when all queries get new references
// The threads work on one head and one half of the slots each, and other tenants of the machine can slow any of them down for a while. A thread that has
// finished asks the one with the most work left, which then gives it a part of its queries between two blocks. The queries keep their sums and references,
// so the numbers are the same whoever works them out.
template <int T> struct Help {
    enum { NOBODY = -1, CLOSED = -2, LEAST = 8 };                                  // LEAST: blocks times batches of queries for which asking is worth the time
    struct alignas(64) Slot { std::atomic<int> ask{CLOSED}; alignas(64) std::atomic<int> left{0}; std::atomic<float> pace{1}; alignas(64) std::atomic<int> answer{0}; Share share; } slot[T];
    void open() { for (Slot &x : slot) x.left.store(1 << 30, std::memory_order_relaxed), x.ask.store(NOBODY, std::memory_order_relaxed); }     // before the work, by one thread
    void between(int t, Share &m, float pace) {                                    // thread t after a block; pace: its time for a block and batch
        Slot &me = slot[t]; const int n = (m.to - m.from) / 32; me.left.store(n > 1 ? n * (m.blocks - m.block) : 0, std::memory_order_relaxed); me.pace.store(pace, std::memory_order_relaxed);
        const int h = me.ask.load(std::memory_order_acquire); if (h < 0) return;
        const int k = std::min(n - 1, std::max(1, (int)lrintf(n * pace / (pace + slot[h].pace.load(std::memory_order_relaxed))))); const bool yes = k > 0 && m.block < m.blocks;
        if (yes) { slot[h].share = m; slot[h].share.from = m.to -= 32 * k; }
        me.ask.store(NOBODY, std::memory_order_relaxed); slot[h].answer.store(yes ? 1 : 2, std::memory_order_release);
    }
    void close(int t) { const int h = slot[t].ask.exchange(CLOSED, std::memory_order_acq_rel); if (h >= 0) slot[h].answer.store(2, std::memory_order_release); }
    bool take(int t, Share &m) {                                                   // thread t has nothing left: a part of another one's work, if there is enough
        for (;;) {
            int from = -1, most = LEAST - 1;
            for (int u = 0; u < T; u++) if (u != t && slot[u].ask.load(std::memory_order_relaxed) != CLOSED) { const int n = slot[u].left.load(std::memory_order_relaxed); if (n > most) most = n, from = u; }
            if (from < 0) return false;
            int free = NOBODY; slot[t].answer.store(0, std::memory_order_relaxed); if (!slot[from].ask.compare_exchange_strong(free, t, std::memory_order_acq_rel)) { _mm_pause(); continue; }
            int a; while (!(a = slot[t].answer.load(std::memory_order_acquire))) _mm_pause();
            if (a == 1) { m = slot[t].share; slot[t].left.store(0, std::memory_order_relaxed); slot[t].ask.store(NOBODY, std::memory_order_release); return true; }
        }
    }
};
// The units of a block: 8 places far apart, so that a few blocks already tell how large the total will be.
static inline void pick(const Share &m, int b, const int8_t **at, int *phase) { for (int u = 0; u < BLOCK; u++) { const int n = m.first + b + u * m.blocks; at[u] = m.base + (size_t)n * UNIT; if (phase) phase[u] = 5 * n; } }
// Work on units [first, first + units) of the context at `base`, all of them visible to every query. units is a multiple of BLOCK.
static Share begin(Work &W, const int8_t *base, int first, int units) {
    const int nq = W.nq, groups = (nq + 31) / 32 * 2; const Share m = {&W, base, first, units / BLOCK, 0, 1, 0, 16 * groups}; if (!m.blocks) return m;
    memset(W.acc, 0, (size_t)groups * 16 * HD * 4); memset(W.n, 0, (size_t)groups * 16 * 64); memset(W.over, 0, (size_t)groups * 16 * 4); memset(W.ref, 0x7f, (size_t)groups * 16 * 4);      // the queries that fill up the last group: no slot gets a weight, or every one of them would go to exact()
    pick(m, 0, W.at, 0);                                                             // a first idea of totals and largest weights from the first block, which is counted later like all others
    for (int g = 0; 16 * g < nq; g++) {
        __m512 s[16], m[16]; for (int r = 0; r < 16; r++) s[r] = _mm512_setzero_ps(), m[r] = _mm512_set1_ps(-1e9f);
        for (int u = 0; u < BLOCK; u++) { alignas(64) int32_t x[4][16][16]; integers(W.q8 + (size_t)g * 2048, W.at[u], x); for (int r = 0; r < 16; r++) for (int t = 0; t < 4; t++) { const __m512 y = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(x[t][r])), _mm512_set1_ps(1 / W.octave[16 * g + r])); s[r] = _mm512_add_ps(s[r], power2(y)); m[r] = _mm512_max_ps(m[r], y); } }
        for (int i = 16 * g; i < std::min(nq, 16 * g + 16); i++) W.best[i] = _mm512_reduce_max_ps(m[i % 16]), refer(W, i, _mm512_reduce_add_ps(s[i % 16]), units / BLOCK - 1);
    }
    return m;
}
template <class H> static void run(Work &W, Share &m, H &&between) {                // W: memory of this thread. between(m, pace) after every block may take queries away from m
    Work &S = *m.of; int phase[BLOCK]; long done = 0; const uint64_t t0 = __rdtsc();
    while (m.block < m.blocks) {                                                     // all queries get new references after 1, 2, 4, 8 ... blocks (their sums never overflow); one with many exceptions gets it at once
        const int b = m.block; pick(m, b, W.at, phase); W.asked = W.to_come = 0; if (b + 1 < m.blocks) pick(m, b + 1, W.soon, 0), W.to_come = BLOCK * UNIT / 64, W.rate = (MAX_Q - 1) / (m.to - m.from) + 1;
        scores(W, S, m.from / 16, m.to / 16, phase); values(W, S, m.from / 32, m.to / 32); const bool all = b + 1 == m.next || b + 1 == m.blocks; if (all) m.next += std::min(m.next, 64);
        for (int i = m.from; i < std::min(m.to, S.nq); i++) if (all || S.over[i] > 24) flush(S, i), refer(S, i, S.total[i] - S.near[i], (float)(m.blocks - 1 - b) / (b + 1));
        m.block++; done += (m.to - m.from) / 32; between(m, (float)(__rdtsc() - t0) / done);
    }
}
static void far(Work &W, const int8_t *base, int first, int units) { Share m = begin(W, base, first, units); run(W, m, [](Share &, float) {}); }      // by one thread alone
// ---- the end: out[i] = the values' mean, from the work of the threads that shared the slots
static inline void finish(const Grid &grid, const Work *const *part, int parts, float *out, int from, int to) {
    for (int i = from; i < to; i++) {
        float t = 0; for (int p = 0; p < parts; p++) t += part[p]->total[i];
        for (int j = 0; j < HD; j += 16) { __m512 s = _mm512_setzero_ps(); for (int p = 0; p < parts; p++) s = _mm512_add_ps(s, _mm512_load_ps(part[p]->sum[i] + j)); _mm512_storeu_ps(out + (size_t)i * HD + j, _mm512_div_ps(s, _mm512_mul_ps(_mm512_set1_ps(t), _mm512_loadu_ps(grid.v + j)))); }
    }
}
}
