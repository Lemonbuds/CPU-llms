// Attention of many queries over a long context whose keys and values are kept in 8 bits. Needs AVX-512 with VNNI, and runs best with AMX.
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
#include <sched.h>
#include <vector>
#include "same.h"
#include "tiles.h"
#include "apple_unit.h"
#define FAR_AI inline __attribute__((always_inline))
#define FAR_BAR asm volatile("" ::: "memory")                                       // GCC moves vector code across tile instructions

namespace far_ {
#ifdef __AVX512F__
static FAR_AI void keep(__m512i &x) { __asm__("" : "+v"(x)); }                      // in a register
#else
static FAR_AI void keep(__m512i &) {}
#endif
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
// ---- old slots in fewer bits (long/kvstudy). A packed unit holds, for the keys and then for the values of its 64 slots, a code of 4 bits a number and up
// to two more bits in planes of their own, and then for every dimension the least number of the 64 and a step, both on the grid of the head, the step in
// sixteenths: number = least + (code * step + 8) / 16. decode() makes of it the unit of bytes that the kernel reads, so the kernel does not change and a
// query still gets the same result in any company. kb, vb: bits of a key and of a value, 4 to 6.
struct Packed {
    int kb = 0, vb = 0, bytes = UNIT; bool on() const { return kb > 0; }
    void set(int k, int v) { kb = k; vb = v; bytes = k ? HALF + (k - 4 + v - 4) * (HALF / 8) + 4 * HD : (int)UNIT; }
    const uint8_t *keys(const uint8_t *p) const { return p; } const uint8_t *values(const uint8_t *p) const { return p + HALF / 2 + (kb - 4) * (HALF / 8); } const uint8_t *tables(const uint8_t *p) const { return p + bytes - 4 * HD; }
};
// What dimension i (of the values: HD + i) was before its grid became coarser: the step, and the numbers of the slots below `first`.
struct Before { int first, i; float step; std::vector<int8_t> numbers; };
// Where a number of a slot is in its unit. Keys: tiles of 16 slots x 64 dimensions, four dimensions side by side. Values: tiles of 64 slots x 16
// dimensions, four slots side by side, in the order in which the weights leave the registers.
constexpr int key_place(int slot, int i) { return slot / 16 * 2048 + i / 64 * 1024 + i % 64 / 4 * 64 + slot % 16 * 4 + i % 4; }
constexpr int value_place(int slot, int i) { return HALF + i / 16 * 1024 + (slot / 4 % 4 * 4 + slot / 16) * 64 + i % 16 * 4 + slot % 4; }
}
#include "halves.h"
namespace far_ {
struct Cache { int8_t *units = 0; uint16_t *keys = 0, *values = 0; int ring = 0; Grid grid; Packed packed; Halves halves; std::vector<Before> before; };      // units: bytes, or packed units of packed.bytes each, or halves; before: the latest changes of the grid, oldest first
// Where the integer sums of query i for 16 dimensions from d on are in Work::acc: rows of tiles, or one behind the other.
#ifdef __AMX_TILE__
constexpr size_t sum_place(int i, int d) { return (size_t)(i / 32) * 4096 + i % 32 / 16 * 512 + 16 * (i % 16) + d / 32 * 1024 + d % 32 / 16 * 256; }
#else
constexpr size_t sum_place(int i, int d) { return (size_t)i * HD + d; }
#endif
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
enum { LIMIT_PACKED = 119 };                                                        // the grid's reach for packed units: 16 codes of 4 bits must span every range, 15 * 255 / 16 = 239
// Where the code of a slot's number is among the codes of the keys or of the values: 64 for each packed row and 16 for each lane of it, as unpack() reads them.
constexpr int key_code(int s, int i) { return 64 * (4 * (i / 4) + s / 16) + 16 * (i % 4) + s % 16; }
constexpr int value_code(int s, int i) { return 64 * ((4 * (i / 16) + s / 16) * 4 + i % 16 / 4) + 16 * (i % 4) + s % 16; }
struct Part { uint8_t *half, *planes; int8_t *least; uint8_t *step; int bits; bool keys; int code(int s, int i) const { return keys ? key_code(s, i) : value_code(s, i); } };
static inline Part part(const Packed &f, uint8_t *p, bool keys) { uint8_t *t = (uint8_t *)f.tables(p), *h = (uint8_t *)(keys ? f.keys(p) : f.values(p)); return {h, h + HALF / 2, (int8_t *)t + (keys ? 0 : 2 * HD), t + (keys ? HD : 3 * HD), keys ? f.kb : f.vb, keys}; }
static inline int packed_number(const Part &t, int s, int i) {                    // what decode() makes of it
    const int n = t.code(s, i); int c = t.half[n / 2] >> 4 * (n & 1) & 15, x = t.least[i] + ((c * t.step[i] + 8) >> 4);
    for (int b = 0; b < t.bits - 4; b++) x += (t.planes[(size_t)b * (HALF / 8) + n / 8] >> n % 8 & 1) * (t.step[i] << b);
    return (int8_t)x;
}
#ifdef __AVX512F__
// A row of 64 codes of four dimensions (lanes of 16) from 32 bytes of half bytes, one plane of 8 bytes for each further bit; T: for every lane the 16 numbers
// of the low half bytes, H: its step.
static FAR_AI __m512i unpack(const uint8_t *half, const uint8_t *planes, int more, int row, __m512i T, __m512i H) {
    __m512i y = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(half + 32 * row))); y = _mm512_and_si512(_mm512_or_si512(y, _mm512_slli_epi16(y, 4)), _mm512_set1_epi8(15));
    __m512i t = _mm512_shuffle_epi8(T, y);
    for (int b = 0; b < more; b++, H = _mm512_add_epi8(H, H)) { uint64_t m; memcpy(&m, planes + (size_t)b * (HALF / 8) + 8 * row, 8); t = _mm512_mask_add_epi8(t, _cvtu64_mask64(m), t, H); }
    return t;
}
static FAR_AI void lane_tables(const int8_t *least, const uint8_t *step, __m512i &T, __m512i &H) {      // of four dimensions
    const __m512i lane = _mm512_set_epi64(0x0303030303030303ll, 0x0303030303030303ll, 0x0202020202020202ll, 0x0202020202020202ll, 0x0101010101010101ll, 0x0101010101010101ll, 0, 0);
    int32_t a, b; memcpy(&a, least, 4); memcpy(&b, step, 4); H = _mm512_shuffle_epi8(_mm512_set1_epi32(b), lane);
    const __m512i ramp = _mm512_broadcast_i32x8(_mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)), eight = _mm512_set1_epi16(8);
    const __m512i s01 = _mm512_inserti64x4(_mm512_set1_epi16(step[0]), _mm256_set1_epi16(step[1]), 1), s23 = _mm512_inserti64x4(_mm512_set1_epi16(step[2]), _mm256_set1_epi16(step[3]), 1);
    const __m256i x = _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_add_epi16(_mm512_mullo_epi16(ramp, s01), eight), 4)), y = _mm512_cvtepi16_epi8(_mm512_srli_epi16(_mm512_add_epi16(_mm512_mullo_epi16(ramp, s23), eight), 4));
    T = _mm512_add_epi8(_mm512_inserti64x4(_mm512_castsi256_si512(x), y, 1), _mm512_shuffle_epi8(_mm512_set1_epi32(a), lane));
}
static inline void decode(const Packed &f, const uint8_t *p, int8_t *unit) {
    const uint8_t *kh = f.keys(p), *kp = kh + HALF / 2, *vh = f.values(p), *vp = vh + HALF / 2, *tab = f.tables(p); alignas(64) static const struct Order { uint8_t k[64], v[64]; Order() { for (int s = 0; s < 16; s++) for (int j = 0; j < 4; j++) k[4 * s + j] = (uint8_t)(16 * j + s), v[16 * (s / 4) + 4 * j + s % 4] = (uint8_t)(16 * j + s); } } order;
    const __m512i ko = _mm512_load_si512(order.k), vo = _mm512_load_si512(order.v);
    for (int g = 0; g < HD / 4; g++) {                                               // keys: rows of 16 slots x 4 dimensions
        __m512i T, H; lane_tables((const int8_t *)tab + 4 * g, tab + HD + 4 * g, T, H);
        for (int sg = 0; sg < 4; sg++) _mm512_store_si512(unit + sg * 2048 + g * 64, _mm512_permutexvar_epi8(ko, unpack(kh, kp, f.kb - 4, 4 * g + sg, T, H)));
    }
    for (int dg = 0; dg < HD / 16; dg++) {                                           // values: rows of 16 dimensions x 4 slots
        __m512i T[4], H[4]; for (int a = 0; a < 4; a++) lane_tables((const int8_t *)tab + 2 * HD + 16 * dg + 4 * a, tab + 3 * HD + 16 * dg + 4 * a, T[a], H[a]);
        for (int sg = 0; sg < 4; sg++) {
            __m512i u[4]; for (int a = 0; a < 4; a++) u[a] = _mm512_permutexvar_epi8(vo, unpack(vh, vp, f.vb - 4, (4 * dg + sg) * 4 + a, T[a], H[a]));
            const __m512i t0 = _mm512_shuffle_i32x4(u[0], u[1], 0x44), t1 = _mm512_shuffle_i32x4(u[0], u[1], 0xee), t2 = _mm512_shuffle_i32x4(u[2], u[3], 0x44), t3 = _mm512_shuffle_i32x4(u[2], u[3], 0xee);
            int8_t *o = unit + HALF + dg * 1024 + sg * 64; _mm512_store_si512(o, _mm512_shuffle_i32x4(t0, t2, 0x88)); _mm512_store_si512(o + 256, _mm512_shuffle_i32x4(t0, t2, 0xdd)); _mm512_store_si512(o + 512, _mm512_shuffle_i32x4(t1, t3, 0x88)); _mm512_store_si512(o + 768, _mm512_shuffle_i32x4(t1, t3, 0xdd));
        }
    }
}
#else
static inline void decode(const Packed &f, const uint8_t *p, int8_t *unit) {     // without AVX-512: number by number, the same bytes
    const Part k = part(f, (uint8_t *)p, true), v = part(f, (uint8_t *)p, false);
    for (int s = 0; s < SLOTS; s++) for (int i = 0; i < HD; i++) unit[key_place(s, i)] = (int8_t)packed_number(k, s, i), unit[value_place(s, i)] = (int8_t)packed_number(v, s, i);
}
#endif
// Dimension i of the 64 slots of a unit, y in units of the grid, to codes: the least number below them all, the smallest step with which the codes reach the
// largest, and for every slot the code whose number is nearest.
static inline void pack_one(const Part &t, int i, const float *y) {
    const int most = (1 << t.bits) - 1; float lo = y[0], hi = y[0]; for (int s = 1; s < SLOTS; s++) lo = std::min(lo, y[s]), hi = std::max(hi, y[s]);
    const int l = std::max(-127, std::min(127, (int)floorf(lo))), st = std::max(1, std::min(255, (int)ceilf((hi - l) * 16 / most))); t.least[i] = (int8_t)l; t.step[i] = (uint8_t)st;
    const auto level = [&](int c) { return (float)(l + (((c & 15) * st + 8) >> 4) + (c >> 4) * st); };            // what decode() makes of a code
    for (int s = 0; s < SLOTS; s++) {
        int c = std::max(0, std::min(most, (int)lrintf((y[s] - l) * 16 / st))); float e = fabsf(y[s] - level(c));
        for (int d = -1; d <= 1; d += 2) { const int c2 = std::max(0, std::min(most, c + d)); if (fabsf(y[s] - level(c2)) < e) { e = fabsf(y[s] - level(c2)); c = c2; break; } }      // the nearest of the decoder's levels: a neighbour of the nearest ideal one
        const int n = t.code(s, i); uint8_t &h = t.half[n / 2];
        h = (uint8_t)(n & 1 ? (h & 0x0f) | (c & 15) << 4 : (h & 0xf0) | (c & 15));
        for (int b = 0; b < t.bits - 4; b++) { uint8_t &m = t.planes[(size_t)b * (HALF / 8) + n / 8]; m = (uint8_t)((m & ~(1 << n % 8)) | (c >> (4 + b) & 1) << n % 8); }
    }
}
static inline void pack(const Packed &f, uint8_t *p, const float *k, const float *v, const Grid &g) {     // 64 slots, [slot][HD]; k without the mean
    for (int keys = 1; keys >= 0; keys--) { const Part t = part(f, p, keys); const float *x = keys ? k : v, *gr = keys ? g.k : g.v; for (int i = 0; i < HD; i++) { float y[SLOTS]; for (int s = 0; s < SLOTS; s++) y[s] = x[(size_t)s * HD + i] * gr[i]; pack_one(t, i, y); } }
}
// The grid of dimension i (of the values: HD + i) is coarser by `change`: the numbers of a unit follow it and are packed again.
static inline void repack(const Packed &f, uint8_t *p, int i, float change) {
    const Part t = part(f, p, i < HD); float y[SLOTS]; for (int s = 0; s < SLOTS; s++) y[s] = packed_number(t, s, i % HD) * change; pack_one(t, i % HD, y);
}
static inline float &step(Grid &g, int i) { return i < HD ? g.k[i] : g.v[i - HD]; }
static inline int8_t &number(const Cache &c, int slot, int i) { return c.units[(size_t)(slot / SLOTS) * UNIT + (i < HD ? key_place(slot % SLOTS, i) : value_place(slot % SLOTS, i - HD))]; }
static inline int8_t number_of(const Cache &c, int slot, int i) { return c.halves.on ? (int8_t)half_number((const uint8_t *)c.units + (size_t)(slot / SLOTS) * UNIT, c.halves.steps, i / HD, slot % SLOTS, i % HD) : number(c, slot, i); }
// ---- units in halves. The steps for the first `slots` slots, from the largest numbers in each FAR of them. Returns whether a dimension has another step now.
static inline bool steps_for(const Cache &c, int slots, Steps &steps) {
    int top[2 * HD];
    for (int i = 0; i < 2 * HD; i++) top[i] = std::min(127, (int)(c.halves.most[i] * (i < HD ? c.grid.k[i] : c.grid.v[i - HD])));
    for (int b = 0; b < slots / FAR; b++) for (int i = 0; i < 2 * HD; i++) top[i] = std::max(top[i], (int)c.halves.tops[(size_t)b * 2 * HD + i]);
    steps.set(top);
    return memcmp(steps.of, c.halves.steps.of, sizeof steps.of) != 0;
}
static inline void largest(const int8_t *units, uint8_t *top) {                   // the largest numbers in FAR slots of bytes
    memset(top, 0, 2 * HD);
    for (int s = 0; s < 2 * FAR; s++) {
        int8_t n[HD];
        slot_numbers(units + (size_t)(s / 2 / SLOTS) * UNIT, s % 2, s / 2 % SLOTS, n);
        for (int i = 0; i < HD; i++) top[s % 2 * HD + i] = std::max(top[s % 2 * HD + i], (uint8_t)abs(n[i]));
    }
}
static void to_halves(Cache &c, int slots) {                                       // the first `slots` slots, a multiple of FAR
    Halves &h = c.halves;
    h.tops.resize((size_t)(slots / FAR) * 2 * HD);
    for (int b = 0; b < slots / FAR; b++) largest(c.units + (size_t)b * FAR / SLOTS * UNIT, &h.tops[(size_t)b * 2 * HD]);
    Steps steps;
    steps_for(c, slots, steps), h.steps = steps, h.on = true, h.slots = slots;
    alignas(64) int8_t unit[UNIT];
    for (int u = 0; u < slots / SLOTS; u++) { int8_t *const at = c.units + (size_t)u * UNIT; memcpy(unit, at, UNIT), halve(unit, (uint8_t *)at, h.steps); }
}
static void to_bytes(Cache &c) {
    alignas(64) uint8_t unit[UNIT];
    for (int u = 0; u < c.halves.slots / SLOTS; u++) { int8_t *const at = c.units + (size_t)u * UNIT; memcpy(unit, at, UNIT), unhalve(unit, at, c.halves.steps); }
    c.halves.on = false, c.halves.slots = 0;
}
// The slots below `slots` get the steps that the first `all` slots need. change[i], if it is not 0: their numbers of dimension i are multiplied by it and rounded.
// given[i], if there is one: they become these numbers.
static void restep(Cache &c, int slots, int all, const float *change, const int8_t *const *given) {
    Halves &h = c.halves;
    Steps steps;
    if (steps_for(c, all, steps)) h.slots = std::min(h.slots, slots);              // whatever is behind them keeps the old steps
    for (int i = 0; i < 2 * HD; i++) {
        if (!change[i] && !given[i] && steps.of[i] == h.steps.of[i]) continue;
        for (int n = 0; n < slots; n++) {
            uint8_t *const unit = (uint8_t *)c.units + (size_t)(n / SLOTS) * UNIT;
            const int x = half_number(unit, h.steps, i / HD, n % SLOTS, i % HD);
            set_half_number(unit, steps, i / HD, n % SLOTS, i % HD, given[i] ? given[i][n] : change[i] ? (int)lrintf(x * change[i]) : x);
        }
    }
    h.steps = steps;
}
// The FAR slots from `first` on, a multiple of FAR, go from the ring to 8 bits. Returns whether they did not fit the grid: then it is coarser now, and the
// older units have been rounded to it. c.before has what they were, if they are bytes.
static bool age(Cache &c, int first) {
    Grid &g = c.grid; std::vector<float> x((size_t)2 * FAR * HD); float *const k = x.data(), *const v = k + (size_t)FAR * HD; float top[2 * HD] = {}, change[2 * HD] = {}; std::vector<int> coarser;
    for (int n = 0; n < FAR; n++) {
        const int s = (first + n) % c.ring; const uint16_t *p = c.keys + (size_t)(s / SLOTS) * HALF + s % SLOTS; alignas(64) uint16_t b[HD]; for (int i = 0; i < HD; i++, p += SLOTS) b[i] = *p;
        float *a = k + (size_t)n * HD, *w = v + (size_t)n * HD;
        for (int i = 0; i < HD; i += 16) _mm512_storeu_ps(a + i, _mm512_sub_ps(wide(_mm256_load_si256((const __m256i *)(b + i))), _mm512_loadu_ps(g.mean + i))), _mm512_storeu_ps(w + i, wide(_mm256_loadu_si256((const __m256i *)(c.values + (size_t)s * HD + i))));
        for (int i = 0; i < HD; i++) top[i] = std::max(top[i], fabsf(a[i])), top[HD + i] = std::max(top[HD + i], fabsf(w[i]));
    }
    const float reach = c.packed.on() ? (float)LIMIT_PACKED : 127.f;
    for (int i = 0; i < 2 * HD; i++) {
        float &s = step(g, i); if (top[i] * s <= reach) continue;
        const float next = reach / ((i < HD ? 1.2f : 1.5f) * top[i]); change[i] = next / s;
        if (!c.packed.on()) { c.before.push_back({first, i, s, std::vector<int8_t>(first)}); for (int n = 0; n < first; n++) c.before.back().numbers[n] = number_of(c, n, i); }
        s = next; coarser.push_back(i);
    }
    if (c.packed.on()) {
        uint8_t *p = (uint8_t *)c.units; const size_t each = c.packed.bytes;
        if (coarser.size()) for (int u = 0; u < first / SLOTS; u++) for (int i : coarser) repack(c.packed, p + u * each, i, change[i]);
        for (int u = 0; u < FAR / SLOTS; u++) pack(c.packed, p + (size_t)(first / SLOTS + u) * each, k + (size_t)u * SLOTS * HD, v + (size_t)u * SLOTS * HD, g);
        return coarser.size() > 0;
    }
    if (c.halves.on) {
        Halves &h = c.halves;
        const int8_t *const none[2 * HD] = {};
        std::vector<int8_t> bytes((size_t)FAR * 2 * HD);
        for (int n = 0; n < FAR; n++) put8(&bytes[(size_t)(n / SLOTS) * UNIT], n % SLOTS, k + (size_t)n * HD, v + (size_t)n * HD, g);
        h.tops.resize((size_t)(first / FAR + 1) * 2 * HD);
        for (int i : coarser) for (int b = 0; b < first / FAR; b++) { uint8_t &x = h.tops[(size_t)b * 2 * HD + i]; x = (uint8_t)lrintf(x * change[i]); }
        largest(bytes.data(), &h.tops[(size_t)(first / FAR) * 2 * HD]);
        restep(c, first, first + FAR, change, none);
        for (int u = 0; u < FAR / SLOTS; u++) halve(&bytes[(size_t)u * UNIT], (uint8_t *)c.units + (size_t)(first / SLOTS + u) * UNIT, h.steps);
        h.slots = first + FAR;
        return coarser.size() > 0;
    }
    for (int i : coarser) for (int n = 0; n < first; n++) { int8_t &b = number(c, n, i); b = (int8_t)lrintf(b * change[i]); }
    for (int n = 0; n < FAR; n++) put8(c.units + (size_t)((first + n) / SLOTS) * UNIT, n % SLOTS, k + (size_t)n * HD, v + (size_t)n * HD, g);
    return coarser.size() > 0;
}
// The slots below `border` and the grid become what they were before anything after them was read, as far as c.before goes back.
static inline void finer(Cache &c, int border) {
    std::vector<Before> back;
    for (; c.before.size() && c.before.back().first >= border; c.before.pop_back()) {
        Before &b = c.before.back();
        step(c.grid, b.i) = b.step;
        if (c.halves.on) back.push_back(std::move(b));
        else for (int n = 0; n < border; n++) number(c, n, b.i) = b.numbers[n];
    }
    if (!c.halves.on) return;
    Halves &h = c.halves;
    const float none[2 * HD] = {};
    const int8_t *given[2 * HD] = {};
    for (const Before &b : back) given[b.i] = b.numbers.data();                    // of several changes of a dimension the oldest one counts
    if (back.size()) h.slots = std::min(h.slots, border), h.tops.resize((size_t)(border / FAR) * 2 * HD);
    for (int i = 0; i < 2 * HD; i++) if (given[i]) for (int b = 0; b < border / FAR; b++) {
        int top = 0;
        for (int n = b * FAR; n < (b + 1) * FAR; n++) top = std::max(top, abs(given[i][n]));
        h.tops[(size_t)b * 2 * HD + i] = (uint8_t)top;
    }
    restep(c, border, border, none, given);
}
static FAR_AI __m512 value16(const int8_t *unit, int slot, int i) { return _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_sll_epi32(_mm512_loadu_si512(unit + value_place(slot & ~3, i)), _mm_cvtsi32_si128(24 - 8 * (slot % 4))), 24)); }     // times grid.v
static FAR_AI __m512 power2(__m512 y) {                                           // 2^y, relative error below 8e-5
    const __m512 n = _mm512_roundscale_ps(y, 8), f = _mm512_sub_ps(y, n); __m512 p = _mm512_set1_ps(0.055170949548482895f);
    for (float c : {0.2426096349954605f, 0.6932609677314758f, 0.9999281764030457f}) p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, n);
}
struct Work {                                                                      // of one thread, about 1 MB; most of it is used only with MAX_Q queries
    alignas(64) uint8_t table[16][64]; alignas(64) int8_t x[2][2][4][16][64]; alignas(64) uint32_t ref[MAX_Q], factor[MAX_Q]; alignas(64) int32_t n[MAX_Q][16]; alignas(64) uint8_t w[MAX_Q / 32][BLOCK][32][64];
    alignas(64) int32_t acc[MAX_Q * HD]; alignas(64) int8_t q8[MAX_Q * HD]; alignas(64) float qf[MAX_Q][HD], sum[MAX_Q][HD], total[MAX_Q]; float near[MAX_Q], best[MAX_Q], one[MAX_Q], octave[MAX_Q]; int over[MAX_Q]; long exceptions = 0;     // octave: score units an octave; factor: units to steps
    alignas(64) float k[HD][SLOTS], v[SLOTS][HD];                                   // a unit of the ring
    const int8_t *at[BLOCK], *soon[BLOCK]; int nq = 0, to_come = 0, asked = 0, rate = 1, each = UNIT / 64;     // units of this block and of the next one; lines of the next one, how many of them have been asked for, and how many at a time; lines of a unit as it is kept
    alignas(64) int8_t dec[BLOCK][UNIT];                                             // packed units: the block as bytes
#if APPLE_UNIT
    alignas(128) int8_t turned[MAX_Q / 64][HD][64]; uint32_t length[MAX_Q / 32][2];  // far_apple.h: the integers of 64 queries for a dimension side by side, the first 32 at the even places; the largest sum of squares of 32 queries for each half of the dimensions
    alignas(128) int32_t own[MAX_Q / 64][2][2][32][64];                               // and the sums that come from the matrix unit, beside those in acc: by_unit::own_sums()
#endif
    Work() {                                                                      // 255 * 2^(-d / STEPS), rounded down after 1/32, 3/32, ... 31/32: some sums are whole numbers, so the powers must be exact
        const double part[STEPS] = {1, .870550563296124139, .757858283255198998, .659753955386447143, .574349177498517439};
        for (int k = 0; k < 16; k++) for (int d = 0; d < 64; d++) table[k][d] = d == 63 ? 0 : (uint8_t)std::min(255., floor(ldexp(255 * part[d % STEPS], -(d / STEPS)) + (k + .5) / 16));
    }
    FAR_AI const char *lines(int steps) {                                         // where the lines of the next block lie that are asked for in the next steps, `rate` in each
        if (asked >= to_come) return (const char *)this; const char *p = (const char *)soon[asked / each] + asked % each * 64; asked += steps * rate; return p;
    }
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
#if APPLE_UNIT
    if (apple::there()) {
        const auto of = [&](int i, int j) { return W.q8 + (size_t)(i / 16) * 2048 + i % 16 * 64 + j / 64 * 1024 + j % 64; };
        for (int i = 0; i < all; i += 64) for (int j = 0; j < HD; j += 16) { const int8_t *from[64]; for (int r = 0; r < 64; r++) from[r] = i + r < all ? of(i + r, j) : 0; apple::turn(from, W.turned[i / 64][j]); }
        memset(W.length, 0, sizeof W.length);
        for (int i = 0; i < nq; i++) for (int half = 0; half < 2; half++) { uint32_t n = 0; for (int j = 0; j < 64; j++) n += (uint32_t)(of(i, 64 * half)[j] * of(i, 64 * half)[j]); W.length[i / 32][half] = std::max(W.length[i / 32][half], n); }
    }
#endif
}
static FAR_AI void integers(const int8_t *q, const int8_t *k, int32_t (*x)[16][16]) {            // scores of 16 queries for the 64 slots of a unit: x[slot / 16][query][slot % 16]
    _tile_loadd(4, q, 64); _tile_loadd(6, q + 1024, 64); _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    _tile_loadd(5, k, 64); _tile_dpbssd(0, 4, 5); _tile_loadd(5, k + 2048, 64); _tile_dpbssd(1, 4, 5); _tile_loadd(5, k + 4096, 64); _tile_dpbssd(2, 4, 5); _tile_loadd(5, k + 6144, 64); _tile_dpbssd(3, 4, 5); TILE_FREE(4);
    _tile_loadd(5, k + 1024, 64); _tile_dpbssd(0, 6, 5); _tile_loadd(5, k + 3072, 64); _tile_dpbssd(1, 6, 5); _tile_loadd(5, k + 5120, 64); _tile_dpbssd(2, 6, 5); _tile_loadd(5, k + 7168, 64); _tile_dpbssd(3, 6, 5); TILE_FREE(5); TILE_FREE(6);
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
// The scores of a cell, 16 slots of one tile for 16 queries: group g, slots 16 s to 16 s + 15. Two buffers serve four cells, whose number modulo four is P: a cell's
// scores are read two cells later, while that cell's own ones come into the places that are read already. For this the tiles of a buffer change their order.
static FAR_AI int8_t (*place(Work &W, int P, int g, int s))[64] { return P & 2 ? W.x[P & 1][s >> 1][2 * g + (s & 1)] : W.x[P & 1][g][s]; }
// The weights above the reference, from the scores as they are: 16 queries from 16 g of S, unit u of the block. slots: where one of them has such a weight, a bit for
// each byte of a row of weights. The queries of a group are positions of one head and often look at the same slot.
static __attribute__((noinline)) void exact(Work &W, Work &S, uint64_t slots, int P, int u, int g) {
    const __m512i ref = _mm512_srai_epi32(_mm512_load_si512(S.ref + 16 * g), 16), f = _mm512_srai_epi32(_mm512_load_si512(S.factor + 16 * g), 16), least = _mm512_set1_epi32(-32768), most = _mm512_set1_epi32(32767); const int8_t *unit = W.at[u];
    const auto fit = [&](__m512i x) { return _mm512_min_epi32(_mm512_max_epi32(x, least), most); };
    for (; slots; slots &= slots - 1) {
        const int p = (int)__builtin_ctzll(slots), slot = p / 4 % 4 * 16 + p / 16 * 4 + p % 4; alignas(64) int8_t k[HD]; __m512 key[HD / 16], value[HD / 16];
        const __m512i step = _mm512_setr_epi32(0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960), x = _mm512_i32gather_epi32(step, place(W, P, g & 1, slot / 16)[0] + slot % 16 * 4, 1);
        uint32_t rows = _mm512_cmplt_epi32_mask(_mm512_mullo_epi32(fit(_mm512_sub_epi32(ref, fit(x))), f), _mm512_set1_epi32(63 * 32768 + 16384));                                  // as in weigh(): an index below 64
        for (int j = 0; j < HD; j += 64) _mm512_store_si512(k + j, _mm512_i32gather_epi32(step, unit + key_place(slot, j), 1));
        for (int j = 0; j < HD; j += 16) key[j / 16] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i *)(k + j)))), value[j / 16] = value16(unit, slot, j);
        for (; rows; rows &= rows - 1) {
            const int i = 16 * g + (int)__builtin_ctz(rows); W.w[i / 32][u][i % 32][p] = 0; S.over[i]++; float *s = S.sum[i]; __m512 t = _mm512_setzero_ps();
            for (int j = 0; j < HD / 16; j++) t = _mm512_fmadd_ps(key[j], _mm512_load_ps(S.qf[i] + 16 * j), t);                                                                   // the score with the query as it was
            const float score = _mm512_reduce_add_ps(t); const __m512 e = power2(_mm512_set1_ps(score)); S.total[i] += _mm512_cvtss_f32(e); S.best[i] = std::max(S.best[i], score);
            for (int j = 0; j < HD / 16; j++) _mm512_store_ps(s + 16 * j, _mm512_fmadd_ps(e, value[j], _mm512_load_ps(s + 16 * j)));
        }
    }
}
static FAR_AI void ask(const char *soon, int step, int rate) { _mm_prefetch(soon + 64 * step, _MM_HINT_T1); if (__builtin_expect(rate > 1, 0)) for (int i = 1; i < rate; i++) _mm_prefetch(soon + 1024 * i + 64 * step, _MM_HINT_T1); }      // spread over the work
static FAR_AI void weigh(const int8_t (*x0)[64], const int8_t (*x1)[64], const int8_t (*x2)[64], const int8_t (*x3)[64], const uint32_t *ref_, uint8_t (*w)[64], const __m512i &t, const __m512i &none, int r, __m512i &bad) {      // 64 weights of query r; its factor lies MAX_Q behind its reference
    const __m512i ref = _mm512_set1_epi32((int)ref_[r]), f = _mm512_set1_epi32((int)ref_[MAX_Q + r]);
    const __m512i a = _mm512_packs_epi32(_mm512_load_si512(x0[r]), _mm512_load_si512(x1[r])), b = _mm512_packs_epi32(_mm512_load_si512(x2[r]), _mm512_load_si512(x3[r]));
    const __m512i y = _mm512_packs_epi16(_mm512_mulhrs_epi16(_mm512_subs_epi16(ref, a), f), _mm512_mulhrs_epi16(_mm512_subs_epi16(ref, b), f));      // 64 to 126: index into the table; 127: no weight; below 64: too large for it
    _mm512_store_si512(w[r], _mm512_permutexvar_epi8(y, t)); bad = _mm512_ternarylogic_epi32(bad, y, none, 0xf6);                                      // bad | (y ^ none)
}
// The scores of a cell, 32 queries from 16 g on for unit u of a block, and where its weights go.
struct Cell { const uint32_t *ref; uint8_t (*w)[64]; const uint8_t *table; int u, g; };
// One step of scores(): 32 queries, two groups of 16 at q, against the 64 slots of k. A tile of keys serves both groups. The two products of a sum are four apart,
// because a product must not wait for one of the three before it, and a sum is stored when its tile is needed again. A tile is loaded just before its first product
// and set free right after its last one (tiles.h says why). Between the products the weights are made from the scores of the cell before the last one, `two`: later
// than possible, so that none of these instructions waits for a score. P: the number of this cell modulo four. soon: lines to ask for on the way.
template <int P, bool IS, bool HAD, bool OLD> static FAR_AI void cell(Work &W, Work &S, const int8_t *__restrict k, const int8_t *__restrict q, const Cell &two, const char *soon, int rate) {
    const __m512i table = OLD ? _mm512_load_si512(two.table) : _mm512_setzero_si512(); __m512i bad = _mm512_setzero_si512(), none = _mm512_set1_epi8(FREE); keep(none);
    const uint32_t *const ref = two.ref; uint8_t (*const w)[64] = two.w;            // in registers: the barriers make the compiler read memory again
    const auto check = [&](int group) { const __mmask64 m = _mm512_test_epi8_mask(bad, _mm512_set1_epi8((char)0xc0)); if (__builtin_expect(!_kortestz_mask64_u8(m, m), 0)) { exact(W, S, _cvtmask64_u64(m), P ^ 2, two.u, two.g + group); FAR_BAR; } bad = _mm512_setzero_si512(); };
#define FAR_X(r, s) ((const int8_t (*)[64])place(W, P ^ 2, (r) / 16, s))
#define FAR_ROW(r) weigh(FAR_X(r, 0), FAR_X(r, 1), FAR_X(r, 2), FAR_X(r, 3), ref + (r) / 16 * 16, w + (r) / 16 * 16, table, none, (r) % 16, bad)
#define FAR_VEC(p) { if (OLD) FAR_ROW(2 * p), FAR_ROW(2 * p + 1); ask(soon, p, rate); FAR_BAR; }
#define FAR_PUT(t, P, g, s) _tile_stored(t, place(W, (P) & 3, g, s), 64)
    if (IS) { _tile_loadd(4, q, 64); _tile_loadd(6, k, 64); } if (HAD) FAR_PUT(0, P + 3, 0, 2);
    _tile_zero(0); if (IS) _tile_dpbssd(0, 4, 6); FAR_VEC(0)
    if (IS) _tile_loadd(5, q + 2048, 64); if (HAD) FAR_PUT(1, P + 3, 1, 2);
    _tile_zero(1); if (IS) { _tile_dpbssd(1, 5, 6); TILE_FREE(6); } FAR_VEC(1)
    if (IS) _tile_loadd(7, k + 2048, 64); if (HAD) FAR_PUT(2, P + 3, 0, 3);
    _tile_zero(2); if (IS) { _tile_dpbssd(2, 4, 7); TILE_FREE(4); } FAR_VEC(2)
    if (HAD) FAR_PUT(3, P + 3, 1, 3);
    _tile_zero(3); if (IS) { _tile_dpbssd(3, 5, 7); TILE_FREE(5); TILE_FREE(7); } FAR_VEC(3)
    if (IS) { _tile_loadd(4, q + 1024, 64); _tile_loadd(6, k + 1024, 64); _tile_dpbssd(0, 4, 6); } FAR_VEC(4)
    if (IS) { _tile_loadd(5, q + 3072, 64); _tile_dpbssd(1, 5, 6); TILE_FREE(6); } FAR_VEC(5)
    if (IS) { _tile_loadd(7, k + 3072, 64); _tile_dpbssd(2, 4, 7); } FAR_VEC(6)
    if (IS) { _tile_dpbssd(3, 5, 7); TILE_FREE(7); } FAR_VEC(7)
    if (OLD) check(0);
    if (IS) { _tile_loadd(6, k + 5120, 64); FAR_PUT(0, P, 0, 0); _tile_zero(0); _tile_dpbssd(0, 4, 6); } FAR_VEC(8)
    if (IS) { FAR_PUT(1, P, 1, 0); _tile_zero(1); _tile_dpbssd(1, 5, 6); TILE_FREE(6); } FAR_VEC(9)
    if (IS) { _tile_loadd(7, k + 7168, 64); FAR_PUT(2, P, 0, 1); _tile_zero(2); _tile_dpbssd(2, 4, 7); TILE_FREE(4); } FAR_VEC(10)
    if (IS) { FAR_PUT(3, P, 1, 1); _tile_zero(3); _tile_dpbssd(3, 5, 7); TILE_FREE(5); TILE_FREE(7); } FAR_VEC(11)
    if (IS) { _tile_loadd(4, q, 64); _tile_loadd(6, k + 4096, 64); _tile_dpbssd(0, 4, 6); } FAR_VEC(12)
    if (IS) { _tile_loadd(5, q + 2048, 64); _tile_dpbssd(1, 5, 6); TILE_FREE(6); } FAR_VEC(13)
    if (IS) { _tile_loadd(7, k + 6144, 64); _tile_dpbssd(2, 4, 7); TILE_FREE(4); } FAR_VEC(14)
    if (IS) { _tile_dpbssd(3, 5, 7); TILE_FREE(5); TILE_FREE(7); } FAR_VEC(15)
    if (OLD) check(1);
#undef FAR_PUT
#undef FAR_VEC
#undef FAR_ROW
#undef FAR_X
}
static inline void scores(Work &W, Work &S, int first, int groups, const int *phase) {      // the weights of a block: units outside, batches of 32 queries of S inside, groups [first, groups) of 16
    const int from = first / 2, to = groups / 2, cells = BLOCK * (to - from), rate = W.rate; Cell made[3] = {}; int u = 0, b = from; if (!cells) return;
    const int8_t *k = 0, *q = 0;
    for (int c = 0; c < cells + 2; c++) {
        const Cell &two = made[(c + 1) % 3]; const char *soon = W.lines(16);
        if (c < cells) { k = W.at[u], q = S.q8 + (size_t)b * 4096, made[c % 3] = {S.ref + 32 * b, W.w[b][u], W.table[phase[u] & 15], u, 2 * b}; if (++b == to) b = from, u++; }
#define FAR_CELL(...) cell<__VA_ARGS__>(W, S, k, q, two, soon, rate)
        if (c >= 2 && c < cells) { if (c & 2) { if (c & 1) FAR_CELL(3, true, true, true); else FAR_CELL(2, true, true, true); } else if (c & 1) FAR_CELL(1, true, true, true); else FAR_CELL(0, true, true, true); }
        else if (c == 0) FAR_CELL(0, true, false, false); else if (c == 1) FAR_CELL(1, true, true, false); else if (c == cells) FAR_CELL(0, false, true, true); else FAR_CELL(1, false, false, true);      // the number of cells is a multiple of eight
#undef FAR_CELL
    }
}
static inline void values(Work &W, Work &S, int first, int batches) {             // adds a block's values times weights, and on the way its weights, for batches [first, batches) of 32 queries of S
    // The values of a block pass by for every batch: they come from the second-level cache with loads that leave no copy in the first, which has room for the
    // weights of a batch and for the sums. The sums of the next step are asked for ahead.
    const __m512i ones = _mm512_set1_epi8(1); const int rate = W.rate;
    for (int b = first; b < batches; b++) for (int d = 0; d < 4; d++) {             // 32 queries, 32 dimensions; the weights of 8 of the queries
        int32_t *a = S.acc + (size_t)b * 4096 + d * 1024; __m512i s[8]; int32_t (*n)[16] = S.n + 32 * b + 8 * d; const char *next = (const char *)(a + 1024), *soon_ = 0;
        _tile_loadd(0, a, 64); _tile_loadd(1, a + 256, 64); _tile_loadd(2, a + 512, 64); _tile_loadd(3, a + 768, 64);
        for (int i = 0; i < 8; i++) s[i] = _mm512_load_si512(n[i]);
        for (int u = 0; u < BLOCK; u++) {
            const char *soon = u & 3 ? soon_ + 256 * (u & 3) : (soon_ = W.lines(16)); const auto ahead = [&](int k) { FAR_BAR; for (int i = 0; i < 2; i++) _mm_prefetch(next + (8 * u + 2 * k + i) * 64, _MM_HINT_ET0); ask(soon, k, rate); FAR_BAR; };
            const int8_t *const v = W.at[u] + HALF + d * 2048; const uint8_t *const w = W.w[b][u][0];
            _tile_loadd(4, w, 64); _tile_stream_loadd(6, v, 64); _tile_dpbusd(0, 4, 6); ahead(0); _tile_loadd(5, w + 1024, 64); _tile_dpbusd(2, 5, 6); TILE_FREE(6); ahead(1);
            _tile_stream_loadd(7, v + 1024, 64); _tile_dpbusd(1, 4, 7); TILE_FREE(4); ahead(2); _tile_dpbusd(3, 5, 7); TILE_FREE(5); TILE_FREE(7); ahead(3);
            for (int i = 0; i < 8; i++) s[i] = _mm512_dpbusd_epi32(s[i], _mm512_load_si512(W.w[b][u][8 * d + i]), ones);
        }
        for (int i = 0; i < 8; i++) _mm512_store_si512(n[i], s[i]);
        FAR_BAR; _tile_stored(0, a, 64); _tile_stored(1, a + 256, 64); _tile_stored(2, a + 512, 64); _tile_stored(3, a + 768, 64);
    }
}
// A new reference for query i: 1/64 of the total as far as it can be told, but no more than the largest weight seen. far: the sum so far of the weights of
// older slots; more: slots still to come for each one in it. std::fma: rounded once, whatever the compiler would choose, for the graphics processor's kernel must do the same.
static inline void refer(Work &W, int i, float far, float more) {
    const float level = std::max(-40.f, std::min(std::min(same::log2(std::fma(far, std::max(1.f, .5f * (1 + more)), W.near[i])) - 6, W.best[i]), 32767 / W.octave[i] - (float)FREE / STEPS)); const int ref = (int)lrintf((level + (float)FREE / STEPS) * W.octave[i]);
    W.ref[i] = (uint32_t)ref << 16 | (uint32_t)(ref & 0xffff); W.one[i] = same::exp2(ref / W.octave[i] - (float)FREE / STEPS) / (255 * 1.0008f);          // 1.0008: mean of 2^x over a step
}
#if APPLE_UNIT
namespace plain { namespace by_unit { static void gather(Work &S, int i); }}
#endif
static inline void flush(Work &W, int i) {                                         // the integer sums of query i go to its float sums
#if APPLE_UNIT
    if (apple::there()) plain::by_unit::gather(W, i);
#endif
    const __m512 one = _mm512_set1_ps(W.one[i]); float *s = W.sum[i];
    for (int d = 0; d < HD; d += 16) { int32_t *x = W.acc + sum_place(i, d); float *y = s + d; _mm512_store_ps(y, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(x)), one, _mm512_load_ps(y))); _mm512_store_si512(x, _mm512_setzero_si512()); }
    W.total[i] = std::fma((float)_mm512_reduce_add_epi32(_mm512_load_si512(W.n[i])), W.one[i], W.total[i]); _mm512_store_si512(W.n[i], _mm512_setzero_si512()); W.exceptions += W.over[i]; W.over[i] = 0;
}
#ifndef __AMX_TILE__
}
#include "far_plain.h"
namespace far_ {
#endif
// Some queries of a thread's work, [from, to) in steps of 32, from one block of its slots on.
static bool crowded = false;                                                       // more threads than processors: one that waits gives way to the others
static inline void pause(int i) { _mm_pause(); if (__builtin_expect(crowded, 0) && i > 1000) sched_yield(); }
struct Share { Work *of; const int8_t *base; int first, blocks, block, next, from, to; const Packed *packed = 0; };      // blocks: all of them; next: how many must be done when all queries get new references
// The threads work on one head and their part of the slots each, and other tenants of the machine can slow any of them down for a while. A thread that has
// finished asks the one with the most work left, which then gives it a part of its queries between two blocks. The queries keep their sums and references,
// so the numbers are the same whoever works them out.
template <int T, class Share = far_::Share> struct Help {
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
    bool wanted(int t, const Share &m, float pace) {                               // the same without giving: does another thread ask this one? Then between() answers it
        Slot &me = slot[t]; const int n = (m.to - m.from) / 32; me.left.store(n > 1 ? n * (m.blocks - m.block) : 0, std::memory_order_relaxed); me.pace.store(pace, std::memory_order_relaxed);
        return me.ask.load(std::memory_order_relaxed) >= 0;
    }
    void close(int t) { const int h = slot[t].ask.exchange(CLOSED, std::memory_order_acq_rel); if (h >= 0) slot[h].answer.store(2, std::memory_order_release); }
    bool take(int t, Share &m) {                                                   // thread t has nothing left: a part of another one's work, if there is enough
        for (;;) {
            int from = -1, most = LEAST - 1;
            for (int u = 0; u < T; u++) if (u != t && slot[u].ask.load(std::memory_order_relaxed) != CLOSED) { const int n = slot[u].left.load(std::memory_order_relaxed); if (n > most) most = n, from = u; }
            if (from < 0) return false;
            int free = NOBODY; slot[t].answer.store(0, std::memory_order_relaxed); if (!slot[from].ask.compare_exchange_strong(free, t, std::memory_order_acq_rel)) { pause(crowded ? 1001 : 0); continue; }
            int a; for (int i = 0; !(a = slot[t].answer.load(std::memory_order_acquire)); i++) pause(i);
            if (a == 1) { m = slot[t].share; slot[t].left.store(0, std::memory_order_relaxed); slot[t].ask.store(NOBODY, std::memory_order_release); return true; }
        }
    }
};
// The units of a block: 8 places far apart, so that a few blocks already tell how large the total will be.
static inline void pick(const Share &m, int b, const int8_t **at, int *phase) { const size_t each = m.packed && m.packed->on() ? m.packed->bytes : (size_t)UNIT; for (int u = 0; u < BLOCK; u++) { const int n = m.first + b + u * m.blocks; at[u] = m.base + (size_t)n * each; if (phase) phase[u] = 5 * n; } }
// The units of block b for the kernel: packed ones are made into bytes in the thread's own memory.
static inline void fetch(Work &W, const Share &m, int b, int *phase) {
    pick(m, b, W.at, phase); W.each = UNIT / 64; if (!m.packed || !m.packed->on()) return;
    W.each = m.packed->bytes / 64; for (int u = 0; u < BLOCK; u++) decode(*m.packed, (const uint8_t *)W.at[u], W.dec[u]), W.at[u] = W.dec[u];
}
// Work on units [first, first + units) of the context at `base`, all of them visible to every query. units is a multiple of BLOCK.
static Share begin(Work &W, const int8_t *base, int first, int units, const Packed *packed = 0) {
    const int nq = W.nq, groups = (nq + 31) / 32 * 2; const Share m = {&W, base, first, units / BLOCK, 0, 1, 0, 16 * groups, packed}; if (!m.blocks) return m;
#if APPLE_UNIT
    memset(W.own, 0, (size_t)(groups + 3) / 4 * sizeof W.own[0]);
#endif
    memset(W.acc, 0, (size_t)groups * 16 * HD * 4); memset(W.n, 0, (size_t)groups * 16 * 64); memset(W.over, 0, (size_t)groups * 16 * 4); memset(W.ref, 0x7f, (size_t)groups * 16 * 4);      // the queries that fill up the last group: no slot gets a weight, or every one of them would go to exact()
    fetch(W, m, 0, 0);                                                               // a first idea of totals and largest weights from the first block, which is counted later like all others
    for (int g = 0; 16 * g < nq; g++) {
        __m512 s[16], m[16]; for (int r = 0; r < 16; r++) s[r] = _mm512_setzero_ps(), m[r] = _mm512_set1_ps(-1e9f);
        for (int u = 0; u < BLOCK; u++) { alignas(64) int32_t x[4][16][16]; integers(W.q8 + (size_t)g * 2048, W.at[u], x); for (int r = 0; r < 16; r++) for (int t = 0; t < 4; t++) { const __m512 y = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(x[t][r])), _mm512_set1_ps(1 / W.octave[16 * g + r])); s[r] = _mm512_add_ps(s[r], power2(y)); m[r] = _mm512_max_ps(m[r], y); } }
        for (int i = 16 * g; i < std::min(nq, 16 * g + 16); i++) W.best[i] = _mm512_reduce_max_ps(m[i % 16]), refer(W, i, _mm512_reduce_add_ps(s[i % 16]), units / BLOCK - 1);
    }
    return m;
}
// The same work from block `block` on, by a thread with other memory: W becomes what `before` was after the blocks that lie before it. begin(), which is only the start, was given the same.
static Share go_on(Work &W, const Work &before, int nq, const int8_t *base, int first, int units, int block, const Packed *packed = 0) {
    const size_t n = (size_t)(nq + 31) / 32 * 32;
    memcpy(W.q8, before.q8, n * HD), memcpy(W.qf, before.qf, n * sizeof W.qf[0]), memcpy(W.sum, before.sum, n * sizeof W.sum[0]), memcpy(W.acc, before.acc, n * HD * sizeof W.acc[0]), memcpy(W.n, before.n, n * sizeof W.n[0]);
    memcpy(W.ref, before.ref, n * 4), memcpy(W.factor, before.factor, n * 4), memcpy(W.total, before.total, n * 4), memcpy(W.near, before.near, n * 4), memcpy(W.best, before.best, n * 4);
    memcpy(W.one, before.one, n * 4), memcpy(W.octave, before.octave, n * 4), memcpy(W.over, before.over, n * 4);
#if APPLE_UNIT
    memcpy(W.turned, before.turned, (n + 63) / 64 * sizeof W.turned[0]), memcpy(W.length, before.length, n / 32 * sizeof W.length[0]), memcpy(W.own, before.own, (n + 63) / 64 * sizeof W.own[0]);
#endif
    W.nq = nq, W.exceptions = before.exceptions;
    int next = 1;
    while (next <= block) next += std::min(next, 64);                              // as run() counts it
    return {&W, base, first, units / BLOCK, block, next, 0, (int)n, packed};
}
template <class H> static void run(Work &W, Share &m, H &&between) {                // W: memory of this thread. between(m, pace) after every block may take queries away from m
    Work &S = *m.of; int phase[BLOCK]; long done = 0; const uint64_t t0 = __rdtsc();
    while (m.block < m.blocks) {                                                     // all queries get new references after 1, 2, 4, 8 ... blocks (their sums never overflow); one with many exceptions gets it at once
        const int b = m.block; fetch(W, m, b, phase); W.asked = W.to_come = 0; if (b + 1 < m.blocks) pick(m, b + 1, W.soon, 0), W.to_come = BLOCK * W.each;
        for (W.rate = 1; W.rate * std::max(32, m.to - m.from) < MAX_Q;) W.rate *= 2;
#ifdef __AMX_TILE__
        scores(W, S, m.from / 16, m.to / 16, phase); values(W, S, m.from / 32, m.to / 32);
#else
        plain::block(W, S, m.from, m.to, phase);
#endif
        const bool all = b + 1 == m.next || b + 1 == m.blocks; if (all) m.next += std::min(m.next, 64);
        for (int i = m.from; i < std::min(m.to, S.nq); i++) if (all || S.over[i] > 24) flush(S, i), refer(S, i, S.total[i] - S.near[i], (float)(m.blocks - 1 - b) / (b + 1));
        m.block++; done += (m.to - m.from) / 32; between(m, (float)(__rdtsc() - t0) / done);
    }
}
static void far(Work &W, const int8_t *base, int first, int units, const Packed *packed = 0) { Share m = begin(W, base, first, units, packed); run(W, m, [](Share &, float) {}); }      // by one thread alone
// ---- the end: out[i] = the values' mean, from the work of the threads that shared the slots
static inline void finish(const Grid &grid, const Work *const *part, int parts, float *out, int from, int to) {
    for (int i = from; i < to; i++) {
        float t = 0; for (int p = 0; p < parts; p++) t += part[p]->total[i];
        for (int j = 0; j < HD; j += 16) { __m512 s = _mm512_setzero_ps(); for (int p = 0; p < parts; p++) s = _mm512_add_ps(s, _mm512_load_ps(part[p]->sum[i] + j)); _mm512_storeu_ps(out + (size_t)i * HD + j, _mm512_div_ps(s, _mm512_mul_ps(_mm512_set1_ps(t), _mm512_loadu_ps(grid.v + j)))); }
    }
}
}
#include "sample.h"
