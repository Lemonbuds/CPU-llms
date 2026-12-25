// Matrix times up to 96 activation vectors in one pass over the coded weights, on AMX tiles.
//
// Activations are int8 with one scale per position and per group of 256 inputs, so the integer sum C of a group and position is exact and
//   y = sum over groups of ((float)C + o * s) * (d * a),     a = activation scale, s = sum of the group's activation codes,
// in one fixed order. A position's result therefore does not depend on how many positions share the pass, nor on the code of the weights.
#pragma once
#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
#include <vector>
#include "codes.h"
enum { MAX_TILES = 6, MAX_POS = 16 * MAX_TILES };

struct Weights;
struct Acts {                    // u = position / 16, r = position % 16, b = group of 256 inputs. Two tiles of positions lie side by side, as the kernel uses them
    int8_t *q;                   // [u / 2][b][u % 2][4][r][64]
    float *f;                    // [u / 2][b][scale, sum][u % 2][r]
    int groups; const bool *fine = 0;                                            // *fine: 15-bit activations, for measuring what int8 costs
    int pitch = 0;                                                                // groups from one pair of position tiles to the next, 0: as many as there are
    bool mixed = false;                                                           // mix() comes first
    Acts for_(const Weights &w) const;                                            // the same places, for the input of this matrix
    Acts part(int from, int n) const { Acts a = *this; a.q += (size_t)from * 8192; a.f += (size_t)from * 64; a.pitch = pitch ? pitch : groups; a.groups = n; return a; }      // some of the groups
    int8_t *tiles(int u, int b) const { return q + ((size_t)(u >> 1) * groups + b) * 8192 + (u & 1) * 4096; }
    float *scale(int m, int b) const { return f + ((size_t)(m >> 5) * groups + b) * 64 + (m & 31); }
    float *sum(int m, int b) const { return scale(m, b) + 32; }
    static size_t codes(int rows, int groups) { return (size_t)((rows + 31) / 32) * groups * 8192; }                // sizes of q and f
    static size_t floats(int rows, int groups) { return (size_t)((rows + 31) / 32) * groups * 64; }
};
enum { FINE = MAX_POS / 2 };      // a row m of 15-bit activations is kept as two int8 rows, 128 * row[m] + row[m + FINE]
__attribute__((noinline)) static void quantize_fine(const float *x, const Acts &A, int m, int b, float amax) {
    const float k = amax > 0 ? 127 * 128 / amax : 0; int sum[2] = {0, 0};
    for (int i = 0; i < 256; i++) {
        const int q = _mm_cvtss_si32(_mm_set_ss(x[i] * k)), hi = q + 64 >> 7, p[2] = {hi, q - 128 * hi};
        for (int j = 0; j < 2; j++) { const int n = m + j * FINE; A.tiles(n >> 4, b)[1024 * (i >> 6) + 64 * (n & 15) + (i & 63)] = p[j]; sum[j] += p[j]; }
    }
    for (int j = 0; j < 2; j++) *A.scale(m + j * FINE, b) = amax / (j ? 127 * 128 : 127), *A.sum(m + j * FINE, b) = (float)sum[j];
}
// The matrices in trellis codes take their inputs mixed: in every group of 256, each 16 inputs that lie 16 apart have gone through a Hadamard transform. It is orthogonal, and the
// rows of the matrix went through the same one before they were rounded, so the outputs stay what they were. But a large activation is now spread over sixteen, and
// all inputs of a group count about as much, which makes the errors of the rounding smaller, by 7% to 10% for the weights of the output matrix.
AI void mix(const float *x, float *y) {
    __m512 v[16]; for (int i = 0; i < 16; i++) v[i] = _mm512_mul_ps(_mm512_loadu_ps(x + 16 * i), _mm512_set1_ps(.25f));
    const auto step = [&](auto apart) __attribute__((always_inline)) {
        enum { D = decltype(apart)::value };
        for (int i = 0; i < 16; i += 2 * D) for (int j = i; j < i + D; j++) { const __m512 a = v[j], b = v[j + D]; v[j] = _mm512_add_ps(a, b), v[j + D] = _mm512_sub_ps(a, b); }
    };
    step(std::integral_constant<int, 8>()), step(std::integral_constant<int, 4>()), step(std::integral_constant<int, 2>()), step(std::integral_constant<int, 1>());
    for (int i = 0; i < 16; i++) _mm512_store_ps(y + 16 * i, v[i]);
}
AI void quantize(const float *x, const Acts &A, int m, int b) {                  // 256 floats
    alignas(64) float mixed[256]; if (A.mixed) mix(x, mixed), x = mixed;
    __m512 top = _mm512_setzero_ps();
    for (int i = 0; i < 256; i += 16) top = _mm512_max_ps(top, _mm512_abs_ps(_mm512_loadu_ps(x + i)));
    const float amax = _mm512_reduce_max_ps(top);
    if (__builtin_expect(A.fine && *A.fine, 0)) return quantize_fine(x, A, m, b, amax);
    const __m512 inv = _mm512_set1_ps(amax > 0 ? 127.f / amax : 0.f); __m512i sum = _mm512_setzero_si512();
    int8_t *o = A.tiles(m >> 4, b) + 64 * (m & 15);
    for (int t = 0; t < 4; t++, x += 64, o += 1024) for (int j = 0; j < 4; j++) {
        const __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + 16 * j), inv));
        sum = _mm512_add_epi32(sum, q); _mm_store_si128((__m128i *)(o + 16 * j), _mm512_cvtsepi32_epi8(q));
    }
    *A.scale(m, b) = amax / 127.f; *A.sum(m, b) = (float)_mm512_reduce_add_epi32(sum);
}

template <int K> struct Int { enum { value = K }; };
template <class F> AI void four(F &&f) { f(Int<0>()); f(Int<1>()); f(Int<2>()); f(Int<3>()); }
// A matrix in memory. A double block's part in the next stream is `gap` bytes further on, the next block's part in the same stream `step` bytes. at: where the records of
// each set start. length: only for apple.h, and it may be missing.
struct Weights {
    int code = PACKED, groups = 0; const uint8_t *q = 0, *side = 0; size_t gap = 0, step = 0; const uint32_t *at = 0; const uint16_t *length = 0;
    void lie(size_t apart, bool one = false) { gap = one ? stream_bytes(code) : apart, step = one ? block_bytes(code) : stream_bytes(code); }      // one: ONE_STREAM in codes.h, otherwise as in the files
};
inline Acts Acts::for_(const Weights &w) const { Acts a = *this; a.mixed = trellis(w.code); return a; }
AI size_t block_step(int code, const Weights &w) { return ONE_STREAM ? w.step : stream_bytes(code); }

// Weights whose values come from tables are signed bytes for AMX. In software a product of two signed factors takes 40% longer, so there they are zero_of(CODE) larger,
// which is taken from the sums. Either way the integers are exact, because all sums stay below 2^24.
enum { SIGNED = SIGNED_IS_FAST };
// The tables of such a code for the kernels, 64 bytes each: for outputs n, for outputs n + 16, and for a trellis code the numbers that the index in the row before adds to
// both. The sums of a trellis code are bytes that wrap around.
template <int CODE> struct Values {
    alignas(64) uint8_t of[256] = {};
    constexpr Values() {
        for (int i = 0; i < 128; i++) {
            const int half = i / 64, k = i % 64;
            if (CODE == BOOK) of[i] = (uint8_t)(PAIR_VALUES[i] - (SIGNED ? ZERO : 0));
            else for (int row = 0; row < 2; row++) of[128 * row + i] = (uint8_t)((CODE == TRELLIS3 ? TRELLIS_TABLES.three[row][half][k] : TRELLIS_TABLES.four[row][k % 16]) + (row || SIGNED ? 0 : zero_of(CODE)));
        }
    }
};
template <int CODE> static constexpr Values<CODE> VALUES{};
template <int CODE> AI const uint8_t *tables_of(const uint8_t *table) { if constexpr (from_tables(CODE)) return VALUES<CODE>.of; else return table; }
// Where small weights are faster, P becomes H = sum((symbol >> 4) * a), so that both factors stay below 16; 16 * H is the same number as P - L.
template <int CODE> constexpr bool halves() { return SMALL_IS_FASTER && !from_tables(CODE); }
template <int CODE> constexpr int half_bits() { return CODE == COARSE ? 3 : 4; }
template <int CODE, int C, int A, int W> AI void tile_times() { if (from_tables(CODE) && SIGNED) tile_product_signed<C, A, W>(); else if (halves<CODE>()) tile_product_small<C, A, W>(); else tile_product<C, A, W>(); }

// ---- sums to floats
struct Side { __m512 d0, o0, d1, o1; };                                           // LARGE: the second pair is scaled for sums that are 16 (COARSE: 8) times too large
template <int CODE, bool LARGE = true> AI Side side_record(const uint8_t *p) {
    __m512i d, k = _mm512_setzero_si512(); float unit = 1 / 256.f; const float base = LARGE ? symbol_base(CODE) : 1;
    if (__builtin_expect(p[1] & 0x80, 0)) { d = _mm512_loadu_si512(p + 2); if (!from_tables(CODE)) k = _mm512_loadu_si512(p + 66), unit = 1 / 4096.f; }
    else {
        const auto fields = [](const uint8_t *q) {                                // 32 numbers of 12 bits to 16 bits each
            const __m512i next = _mm512_set_epi64(0x2A2A2A2A2A2A2A2Aull, 0x2424242424242424ull, 0x1E1E1E1E1E1E1E1Eull, 0x1818181818181818ull, 0x1212121212121212ull, 0x0C0C0C0C0C0C0C0Cull, 0x0606060606060606ull, 0);
            return _mm512_and_si512(_mm512_srlv_epi16(_mm512_permutexvar_epi8(_mm512_add_epi8(_mm512_set1_epi64(0x0504040302010100ull), next), _mm512_loadu_si512(q)), _mm512_set1_epi32(0x00040000)), _mm512_set1_epi16(0xFFF));
        };
        uint16_t low; memcpy(&low, p, 2); d = fields(p + 2); if (!from_tables(CODE)) k = fields(p + 50);
        if (CODE == TABLED) d = _mm512_ternarylogic_epi32(_mm512_add_epi16(_mm512_and_si512(d, _mm512_set1_epi16(2047)), _mm512_set1_epi16(low)), _mm512_slli_epi16(d, 4), _mm512_set1_epi16(-32768), 0xF8);      // base + 11 bits | sign
        else d = _mm512_add_epi16(d, _mm512_set1_epi16(low));
    }
    if (from_tables(CODE)) return {_mm512_cvtph_ps(_mm512_castsi512_si256(d)), _mm512_set1_ps(-zero_of(CODE)), _mm512_cvtph_ps(_mm512_extracti64x4_epi64(d, 1)), _mm512_set1_ps(-zero_of(CODE))};
    const auto real = [](__m256i x) { return _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(x)); };
    return {_mm512_cvtph_ps(_mm512_castsi512_si256(d)), _mm512_mul_ps(real(_mm512_castsi512_si256(k)), _mm512_set1_ps(-unit)),
            _mm512_mul_ps(_mm512_cvtph_ps(_mm512_extracti64x4_epi64(d, 1)), _mm512_set1_ps(1 / base)), _mm512_mul_ps(real(_mm512_extracti64x4_epi64(k, 1)), _mm512_set1_ps(-base * unit))};
}
// One position of a double block: its sums p[16] = P and p[256 ..] = L onto the running sums y[16] of outputs 0 .. 15 and y[256 ..] of outputs 16 .. 31.
template <int CODE> AI void add_row(const Side &m, const int32_t *p, const float *f, float *y) {
    const __m512i P = _mm512_load_si512(p), L = _mm512_load_si512(p + 256); const __m512 a = _mm512_set1_ps(f[0]); __m512 l = _mm512_cvtepi32_ps(L), h = _mm512_cvtepi32_ps(from_tables(CODE) ? P : halves<CODE>() ? _mm512_slli_epi32(P, half_bits<CODE>()) : _mm512_sub_epi32(P, L));
    if (!from_tables(CODE) || !SIGNED) { const __m512 s = _mm512_set1_ps(f[32]); l = _mm512_fmadd_ps(m.o0, s, l), h = _mm512_fmadd_ps(m.o1, s, h); }
    _mm512_store_ps(y, _mm512_fmadd_ps(l, _mm512_mul_ps(m.d0, a), _mm512_load_ps(y))); _mm512_store_ps(y + 256, _mm512_fmadd_ps(h, _mm512_mul_ps(m.d1, a), _mm512_load_ps(y + 256)));
}

// The numbers of the trellis codes' second table for the rows before: what they add to the weights of outputs n and n + 16 in the next row.
struct Before { __m512i low, high; };
// One row of a trellis code: its symbols x to the weights of outputs n (l) and n + 16 (h).
template <int CODE> AI void next_row(__m512i x, const __m512i (&t)[4], Before &before, __m512i &l, __m512i &h) {
    __m512i now0, now1, then0, then1;
    if (CODE == TRELLIS3) now0 = _mm512_permutexvar_epi8(x, t[0]), now1 = _mm512_permutexvar_epi8(x, t[1]), then0 = _mm512_permutexvar_epi8(x, t[2]), then1 = _mm512_permutexvar_epi8(x, t[3]);      // which takes no notice of the two bits at the top
    else {
        const __m512i low = _mm512_and_si512(x, _mm512_set1_epi8(15)), high = _mm512_and_si512(_mm512_srli_epi16(x, 4), _mm512_set1_epi8(15));
        now0 = _mm512_shuffle_epi8(t[0], low), now1 = _mm512_shuffle_epi8(t[1], high), then0 = _mm512_shuffle_epi8(t[2], low), then1 = _mm512_shuffle_epi8(t[3], high);
    }
    l = _mm512_add_epi8(now0, before.low), h = _mm512_add_epi8(now1, before.high), before = {then0, then1};
}

// ---- unpacking of all codes but PACKED: double blocks one after the other, four rows at a time, so that other work fits in between
template <int CODE> struct Reader {
    enum { NEAR = CODE == TABLED ? 12 : 8 };                                      // lines fetched ahead in every stream
    const __m512i t0, t1, t[4], low = _mm512_set1_epi8(15), top = _mm512_set1_epi8(-128); const size_t gap, step_; const uint8_t *at, *side, *record = 0, *rest = 0, *literal[4]; __m512i eighth[8];      // side: the next record, rest: what TABLED has after the offsets
    alignas(64) uint8_t place[64];                                                // of a row's first literal among those of its quarter
    Before before;

    __attribute__((always_inline)) Reader(const uint8_t *table, const Weights &w, long set) : t0(_mm512_loadu_si512(table)), t1(_mm512_loadu_si512(table + 64)), t{t0, t1, _mm512_loadu_si512(table + (trellis(CODE) ? 128 : 0)), _mm512_loadu_si512(table + (trellis(CODE) ? 192 : 0))}, gap(w.gap), step_(w.step), at(w.q + set * (SET / 2) * w.groups * block_step(CODE, w) - block_step(CODE, w)), side(w.side + w.at[set]) { for (auto &x : eighth) x = _mm512_setzero_si512(); for (auto &x : literal) x = side; }
    size_t step() const { return ONE_STREAM ? step_ : stream_bytes(CODE); }
    size_t ahead() const { return step() == stream_bytes(CODE) ? 64 * NEAR : 2 * step(); }
    // Go to the next double block. Returns its record.
    __attribute__((always_inline)) const uint8_t *open() {
        at += step(); record = side; rest = side + side_bytes(CODE, record);
        if (trellis(CODE)) before = {_mm512_setzero_si512(), _mm512_setzero_si512()};
        if (CODE != TABLED) { side = rest; _mm_prefetch((const char *)record + 1024, _MM_HINT_T0); _mm_prefetch((const char *)record + 1088, _MM_HINT_T0); return record; }
        const __m512i two = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)rest)); __m512i c = _mm512_and_si512(_mm512_or_si512(two, _mm512_slli_epi16(two, 4)), low);
        c = _mm512_add_epi8(c, _mm512_bslli_epi128(c, 1)); c = _mm512_add_epi8(c, _mm512_bslli_epi128(c, 2)); c = _mm512_add_epi8(c, _mm512_bslli_epi128(c, 4)); c = _mm512_add_epi8(c, _mm512_bslli_epi128(c, 8));      // sums of the counts up to each row
        _mm512_store_si512(place, _mm512_bslli_epi128(c, 1));
        const uint8_t *l = rest + LITERAL_BYTES - 4; const auto all = [&](__m128i q) { return (unsigned)_mm_extract_epi8(q, 15); };                        // - 4: they go to bytes 4..15 of a lane
        literal[0] = l; literal[1] = l += all(_mm512_castsi512_si128(c)); literal[2] = l += all(_mm512_extracti32x4_epi32(c, 1)); literal[3] = l += all(_mm512_extracti32x4_epi32(c, 2)); l += all(_mm512_extracti32x4_epi32(c, 3));
        side = l + 4 + 3 * rest[PATCHES];
        for (int i = 0; i < 7; i++) _mm_prefetch((const char *)record + 1280 + 64 * i, _MM_HINT_T0);
        return record;
    }
    // Four rows of quarter K: the symbols to p and their low halves to l, [16][64] each. All of j = 0 .. 3 have to be done, in this order.
    template <int K> __attribute__((always_inline)) void rows(int j, uint8_t *p, uint8_t *l) {
        const auto line = [&](const uint8_t *z) { _mm_prefetch((const char *)z + ahead(), _MM_HINT_T0); return _mm512_loadu_si512(z); };
        if (CODE == TRELLIS4) {
            for (int i = 0; i < 4; i++) { __m512i a, b; next_row<CODE>(line(at + (4 * j + i) * gap + 64 * K), t, before, a, b); _mm512_store_si512(p + 64 * (4 * j + i), b); _mm512_store_si512(l + 64 * (4 * j + i), a); }
            return;
        }
        if (CODE == BOOK || CODE == TRELLIS3) {                                   // the index of row 3 is in the top bits of the others
            const __m512i z0 = line(at + 3 * j * gap + 64 * K), z1 = line(at + (3 * j + 1) * gap + 64 * K), z2 = line(at + (3 * j + 2) * gap + 64 * K);
            const __m512i v = _mm512_ternarylogic_epi64(_mm512_ternarylogic_epi64(_mm512_srli_epi64(z0, 6), _mm512_srli_epi64(z1, 4), _mm512_set1_epi8(12), 0xD8), _mm512_srli_epi64(z2, 2), _mm512_set1_epi8(48), 0xD8), z[4] = {z0, z1, z2, v};      // mask ? second : first
            for (int i = 0; i < 4; i++) {
                __m512i a, b; if constexpr (trellis(CODE)) next_row<CODE>(z[i], t, before, a, b); else a = _mm512_permutexvar_epi8(z[i], t0), b = _mm512_permutexvar_epi8(z[i], t1);
                _mm512_store_si512(p + 64 * (4 * j + i), b); _mm512_store_si512(l + 64 * (4 * j + i), a);
            }
            return;
        }
        if (CODE == COARSE) {
            const __m512i six = _mm512_set1_epi8(63), three = _mm512_set1_epi8(7), z0 = line(at + 3 * j * gap + 64 * K), z1 = line(at + (3 * j + 1) * gap + 64 * K), z2 = line(at + (3 * j + 2) * gap + 64 * K);
            __m512i v = _mm512_and_si512(_mm512_srli_epi64(z0, 6), _mm512_set1_epi8(3)); v = _mm512_ternarylogic_epi64(v, _mm512_srli_epi64(z1, 4), _mm512_set1_epi8(12), 0xF8); v = _mm512_ternarylogic_epi64(v, _mm512_srli_epi64(z2, 2), _mm512_set1_epi8(48), 0xF8);      // v | (z & mask)
            const __m512i r[4] = {_mm512_and_si512(z0, six), _mm512_and_si512(z1, six), _mm512_and_si512(z2, six), v};
            for (int i = 0; i < 4; i++) _mm512_store_si512(p + 64 * (4 * j + i), r[i]), _mm512_store_si512(l + 64 * (4 * j + i), _mm512_and_si512(r[i], three));
            return;
        }
#pragma GCC unroll 4
        for (int i = 4 * j; i < 4 * j + 4; i++) {
            const int s = i & 7, k = 2 * K + (i >> 3), r = 2 * s + (i >> 3); __m512i z;                                                                         // row k of the eight that stream s has
            if (k < 7) { z = line(at + s * gap + 64 * k); eighth[s] = k ? _mm512_ternarylogic_epi64(_mm512_srli_epi64(eighth[s], 1), z, top, 0xD8) : z; } else z = _mm512_srli_epi64(eighth[s], 1);
            const __m512i v = _mm512_permutex2var_epi8(t0, z, _mm512_mask_broadcast_i32x4(t1, 0xE000, _mm_loadu_si128((const __m128i *)(literal[K] + place[16 * K + r]))));
            _mm512_store_si512(p + 64 * r, v); _mm512_store_si512(l + 64 * r, _mm512_and_si512(v, low));
        }
    }
    template <int K> __attribute__((always_inline)) void patch(uint8_t *p, uint8_t *l) const {
        if (CODE == TABLED) for (const uint8_t *z = side - 3 * rest[PATCHES]; z < side; z += 3) { const int i = z[0] | z[1] << 8; if (i >> 10 == K) p[i & 1023] = z[2], l[i & 1023] = z[2] & 15; }
    }
    // All symbols of the next double block, [64][64], for TABLED and COARSE. Returns its record.
    const uint8_t *symbols(uint8_t *p) {
        alignas(64) uint8_t half[1024]; open();
        four([&](auto k) __attribute__((always_inline)) { enum { K = decltype(k)::value }; for (int j = 0; j < 4; j++) rows<K>(j, p + 1024 * K, half); patch<K>(p + 1024 * K, half); });
        return record;
    }
};
template <> struct Reader<PACKED> { Reader(const uint8_t *, const Weights &, long) {} };                                                                      // there is nothing to unpack

// TABLED to PACKED for one set of a matrix, with the kernel's own unpacking. The places of the streams and records of `to` have to be set already.
static void unpack(const uint8_t *table, const Weights &from, const Weights &to, long set, long blocks) {
    Reader<TABLED> in(table, from, set); const long first = set * (SET / 2) * from.groups; uint8_t *side = (uint8_t *)to.side + to.at[set]; alignas(64) uint8_t symbol[4096], flip[64];
    for (long n = 0; n < blocks; n++) {
        Fields f; get_fields(TABLED, in.symbols(symbol), f); for (int i = 0; i < 64; i++) flip[i] = (f.flip[i / 4] * 15 | f.flip[i / 4 + 16] * 240) ^ TURN;                      // 15 - code = code ^ 15
        uint8_t *const q = (uint8_t *)to.q + (first + n) * to.step;
        for (int r = 0; r < 64; r++) _mm512_storeu_si512(q + (r % 16) * to.gap + 64 * (r / 16), _mm512_xor_si512(_mm512_load_si512(symbol + 64 * r), _mm512_load_si512(flip)));
        for (int i = 0; i < 32; i++) if (f.flip[i]) f.k[i] = 15 * 4096 - f.k[i], f.flip[i] = false;
        side = put_fields(PACKED, f, side);
    }
}

// ---- the kernel, for NT tiles of positions at a time
struct Block {                                                                    // one double block and what it is multiplied with
    const uint8_t *q, *record, *soon, *later; const int8_t *a; const float *f;    // symbols, scales and offsets; lines to ask for, to the first and the second level; activations of its group
    float *sum, *out; int32_t *products; int deep, rows, share; bool fresh, last;       // running sums [NT][2][position][output]; where the strips go if this block ends them; P and L [NT][2][position][output]
};
// The work on a double block is spread over four steps, so that the core always has independent things to do while lines arrive and while tiles are busy:
//   step n      unpacks quarters 0 .. 3 of block n and, two quarters behind, multiplies quarters 0 and 1,
//   step n + 1  multiplies quarters 2 and 3, then stores the sums P and L,
//   step n + 2, n + 3   turn them to floats, a quarter of the positions at a time. Reading them earlier would wait for the stores.
// Beside running tile instructions a core does one 512-bit multiplication or conversion per cycle, not two, so these limit the speed as much as the tiles do.
// Only the positions that there are get converted: with 8 of 16 a block in the cache takes 4% to 7% less time, with 4 of 16 8% to 12%.
// Tiles for one tile of positions: 0, 1 weights, 2, 3 P and L, 4 .. 7 the activations of a group, kept for the double blocks that share it.
// Tiles for two: 0, 1 weights, 2, 3 activations, 4 .. 7 P and L of the first and of the second.
// PACKED is multiplied where it lies. The other codes are unpacked on the way if the weights are used once (SHARES 1), and otherwise the caller has done it.
template <int CODE, int NT, int SHARES> struct Kernel {
    enum { CODED = CODE != PACKED && SHARES == 1, HALVES = halves<CODE>(), OWN = CODED || HALVES, QUARTER = CODE == PACKED ? 64 : 1024, STEPS = 3 };
    struct alignas(4096) Local { uint8_t low[4][1024]; int32_t products[2][NT][2][256]; uint8_t symbol[4][OWN ? 1024 : 1]; };        // HALVES: symbol >> 4 in place of the symbols

    __attribute__((noinline)) static void finish(const Block &b, long ldy) {      // the strips are complete: out with them, and zeros for the next ones
        float *const sums = b.sum - (size_t)(b.deep - 1) * NT * 512;
        for (int m = 0; m < b.rows; m++) for (int d = 0; d < b.deep; d++) for (int h = 0; h < 2; h++) _mm512_storeu_ps(b.out + m * ldy + 32 * d + 16 * h, _mm512_load_ps(sums + (NT * d + (m >> 4)) * 512 + 256 * h + 16 * (m & 15)));
        memset(sums, 0, sizeof(float) * b.deep * NT * 512);
    }
    // ALL: every block that the step touches exists. SHARE: which part of the lines for later this step asks for.
    template <bool ALL, int SHARE> AI void step(Local &W, Reader<CODE> &in, size_t gap, const Block *ring, long n, long count, Side &m, long ldy) {
        const __m512i mask = _mm512_set1_epi8(CODE == COARSE ? 7 : 15); const Block &now = ring[n & 3]; Side side = m;
        const auto has = [&](long b) __attribute__((always_inline)) { return ALL || (b >= 0 && b < count); };
        four([&](auto kk) __attribute__((always_inline)) {
            enum { K = decltype(kk)::value, Q = (K + 2) & 3 }; const long x = n - (K < 2);                                                                    // quarter Q of block x is multiplied, part Q of block x - 2 converted
            const Block &b = ring[x & 3], &c = ring[(x - 2) & 3]; const bool multiply = has(x), convert = has(x - 2), store = Q == 0 && has(x - 1); int32_t *const S = ring[(x - 1) & 3].products;
            const uint8_t *const p = OWN ? W.symbol[Q] : b.q + QUARTER * Q; const size_t stride = OWN ? 64 : gap;
            if (Q == 0 && convert) m = side = side_record<CODE>(c.record);
            four([&](auto jj) __attribute__((always_inline)) {
                enum { J = decltype(jj)::value };
                if (has(n)) {
                    if constexpr (CODED) in.template rows<K>(J, W.symbol[K], W.low[K]);
                    else {
                        const auto hint = [&](const uint8_t *q, auto level) __attribute__((always_inline)) { for (int i = 0; i < 4; i++) _mm_prefetch((const char *)q + (4 * J + i) * gap + QUARTER * K, decltype(level)::value ? _MM_HINT_T1 : _MM_HINT_T0); };
                        __m512i v[4]; for (int i = 0; i < 4; i++) v[i] = _mm512_load_si512(now.q + (4 * J + i) * gap + QUARTER * K);
                        if (CODE == PACKED && TURN) for (int i = 0; i < 4; i++) v[i] = _mm512_xor_si512(v[i], _mm512_set1_epi8((char)TURN));
                        if constexpr (HALVES) for (int i = 0; i < 4; i++) _mm512_store_si512(W.symbol[K] + 64 * (4 * J + i), _mm512_and_si512(_mm512_srli_epi16(v[i], half_bits<CODE>()), mask));
                        for (int i = 0; i < 4; i++) v[i] = _mm512_and_si512(v[i], mask);
                        for (int i = 0; i < 4; i++) _mm512_store_si512(W.low[K] + 64 * (4 * J + i), v[i]);
                        if (CODE == PACKED && NT == 1) hint(now.soon, Int<0>());
                        if (CODE == PACKED && (4 * K + J) % SHARES == SHARE) hint(now.later, Int<1>());
                    }
                }
                if constexpr (NT == 1) {
                    if (J == 0) { if (multiply) { if (b.fresh) tile_load<4 + Q>(b.a + 1024 * Q, 64); tile_load<0>(p, stride); } if (store) tile_out<2>(S); if (multiply) tile_times<CODE, 2, 4 + Q, 0>(), tile_free<0>(); }
                    if (J == 2) { if (multiply) tile_load<1>(W.low[Q], 64); if (store) tile_out<3>(S + 256); if (multiply) { tile_times<CODE, 3, 4 + Q, 1>(), tile_free<1>(); if (b.last) tile_free<4 + Q>(); } }
                } else {
                    if (J == 0) { if (multiply) tile_load<0>(p, stride), tile_load<2>(b.a + 1024 * Q, 64); if (store) tile_out<4>(S); if (multiply) tile_times<CODE, 4, 2, 0>(); }
                    if (J == 1) { if (multiply) tile_load<1>(W.low[Q], 64); if (store) tile_out<5>(S + 256); if (multiply) tile_times<CODE, 5, 2, 1>(), tile_free<2>(); }
                    if (J == 2) { if (multiply) tile_load<3>(b.a + 4096 + 1024 * Q, 64); if (store) tile_out<6>(S + 512); if (multiply) tile_times<CODE, 6, 3, 0>(), tile_free<0>(); }
                    if (J == 3) { if (store) tile_out<7>(S + 768); if (multiply) tile_times<CODE, 7, 3, 1>(), tile_free<1>(), tile_free<3>(); }
                }
                if (convert) for (int i = 0; i < NT; i++) { enum { FIRST = NT * (4 * Q + J) }; const int r = FIRST + i, z = (r >> 4) * 512 + (r & 15) * 16; if (r < c.rows) add_row<CODE>(side, c.products + z, c.f + r, c.sum + z); }
            });
            if constexpr (CODED) if (has(n)) in.template patch<K>(W.symbol[K], W.low[K]);
            if constexpr (CODED && HALVES) if (has(n)) for (int i = 0; i < 1024; i += 64) _mm512_store_si512(W.symbol[K] + i, _mm512_and_si512(_mm512_srli_epi16(_mm512_load_si512(W.symbol[K] + i), half_bits<CODE>()), mask));
            if (Q == 3 && convert && __builtin_expect(c.out != 0, 0)) finish(c, ldy);
        });
    }
    __attribute__((noinline)) static void edge(Local &W, Reader<CODE> &in, size_t gap, const Block *ring, long n, long count, Side &m, long ldy) { step<false, 0>(W, in, gap, ring, n, count, m, ldy); }
    template <class F> AI void run(Reader<CODE> &in, size_t gap, long count, long ldy, F &&next) {                                                          // next(b) sets up the blocks in their order
        Local W; Block ring[4] = {}; Side m = {};
        if (NT == 1) { tile_zero<2>(); tile_zero<3>(); } else { tile_zero<4>(); tile_zero<5>(); tile_zero<6>(); tile_zero<7>(); }
        for (long n = 0; n < count + STEPS; n++) {
            Block &b = ring[n & 3]; if (n < count) next(b), b.products = W.products[n & 1][0][0];
            if (__builtin_expect(n < STEPS || n >= count, 0)) edge(W, in, gap, ring, n, count, m, ldy);
            else if (SHARES > 1 && b.share == 1) step<true, 1 % SHARES>(W, in, gap, ring, n, count, m, ldy);
            else if (SHARES > 2 && b.share == 2) step<true, 2 % SHARES>(W, in, gap, ring, n, count, m, ldy);
            else step<true, 0>(W, in, gap, ring, n, count, m, ldy);
        }
    }
};

// Up to 16 positions: once over the weights, one set of strips after the other. The memory sets the pace.
// More positions: a set is cut into pieces of at most PIECE groups, which stay in the second-level cache while one pair of position tiles after the other
// goes over them. Meanwhile the next piece arrives: each of the PAIRS sweeps asks for its share of the lines.
template <int CODE, int NT, int PAIRS> __attribute__((noinline)) static void sweep_rows(const uint8_t *table, const Weights &w, long first, long strips, const Acts &A, int M, float *y, long ldy) {
    enum { DEEP = SET / 2, PIECE = 13, CODED = Kernel<CODE, NT, PAIRS>::CODED, COPY = CODE != PACKED && !CODED }; const int kb = A.groups, pitch = A.pitch ? A.pitch : kb, cuts = NT == 1 ? 1 : (kb + PIECE - 1) / PIECE, size = (kb + cuts - 1) / cuts;
    alignas(4096) float sums[PAIRS][DEEP][NT][2][256]; memset(sums, 0, sizeof sums); alignas(4096) uint8_t copy[2][COPY ? DEEP * PIECE : 1][COPY ? 4096 : 1]; const uint8_t *records[DEEP * PIECE];
    if (NT == 1) tile_rows(M);
    Reader<CODE> in(tables_of<CODE>(table), w, first / SET); const uint8_t *side = w.side + w.at[first / SET], *q = w.q + first / SET * DEEP * kb * block_step(PACKED, w);
    const size_t step = block_step(PACKED, w); long strip = 0; int deep = (int)std::min(strips / 2, (long)DEEP), from = 0, to = size, u = 0, b = 0, d = 0, turn = 0;
    Kernel<CODE, NT, PAIRS>::run(in, COPY ? 64 : w.gap, strips / 2 * kb * PAIRS, ldy, [&](Block &x) __attribute__((always_inline)) {
        const int k = (b - from) * deep + d;                                      // number of the double block in the piece
        if constexpr (COPY) if (u + k == 0) { turn ^= 1; for (int i = 0; i < (to - from) * deep; i++) records[i] = in.symbols(copy[turn][i]); }
        if (CODE == PACKED) { x.q = q + step * k; x.soon = x.q + step; x.later = x.q + step * (NT == 1 ? 3 : size * deep); }
        else x.q = copy[turn][COPY ? k : 0];
        if (CODED) { if constexpr (CODED) x.record = in.open(); }
        else if (NT > 1 && (COPY || u)) x.record = records[k];
        else { x.record = side; if (NT > 1) records[k] = side; side += side_bytes(CODE, side); _mm_prefetch((const char *)side + 1024, _MM_HINT_T0); _mm_prefetch((const char *)side + 1088, _MM_HINT_T0); }
        x.a = A.q + ((size_t)u * pitch + b) * 8192; x.f = A.f + ((size_t)u * pitch + b) * 64; x.sum = sums[u][d][0][0]; x.fresh = d == 0; x.last = d == deep - 1; x.share = u;
        x.out = b == kb - 1 && d == deep - 1 ? y + 32 * u * ldy + 16 * strip : 0; x.deep = deep; x.rows = std::min(M - 32 * u, 32);
        if (++d < deep) return;
        d = 0; if (++b < to) return;
        b = from; if (++u < PAIRS) return;
        u = 0; q += step * (to - from) * deep; from = to; if (from == kb) from = 0, strip += 2 * deep, deep = (int)std::min((strips - strip) / 2, (long)DEEP);
        b = from; to = std::min(kb, from + size);
    });
    if (NT == 1) tile_rows(16);
}
#include "wide.h"                                                                 // weights from tables for more than two tiles of positions
#include "direct.h"                                                               // up to one, without tile instructions
#include "apple.h"                                                                // for more than one on Apple's matrix unit: PACKED,
#include "apple_tables.h"                                                         // and weights from tables

// Strips [first, first + strips) of a matrix; first is a multiple of eight, and so is strips unless they end the matrix. Output 16 * (first + s) + i of
// position m goes to y[m * ldy + 16 * s + i].
typedef void Sweep(const uint8_t *, const Weights &, long, long, const Acts &, int, float *, long);
static void sweep(const uint8_t *table, const Weights &w, long first, long strips, const Acts &A, int M, float *y, long ldy) {
    if (A.fine && *A.fine && M <= FINE) {
        sweep(table, w, first, strips, A, M + FINE, y, ldy);
        for (int m = 0; m < M; m++) for (long i = 0; i < 16 * strips; i++) y[m * ldy + i] += y[(m + FINE) * ldy + i];
        return;
    }
#define KINDS(CODE) {sweep_rows<CODE, 1, 1>, sweep_rows<CODE, 2, 1>, sweep_rows<CODE, 2, 2>, sweep_rows<CODE, 2, 3>}
#if APPLE_UNIT
    if (M >= apple::from && w.code == PACKED && apple::there()) return apple::rows(w, first, strips, A, M, y, ldy);
    if (M >= apple::from && w.code == BOOK && apple::seated) return apple::table_rows<BOOK>(w, first, strips, A, M, y, ldy);
    if (M >= apple::from && w.code == TRELLIS4 && apple::seated) return apple::table_rows<TRELLIS4>(w, first, strips, A, M, y, ldy);
    if (M >= apple::from && w.code == TRELLIS3 && apple::seated) return apple::table_rows<TRELLIS3>(w, first, strips, A, M, y, ldy);
#endif
#if DIRECT
    if (M <= 16 && w.code == PACKED) return direct::rows<PACKED>(table, w, first, strips, A, M, y, ldy);
    if (M <= 16 && w.code == COARSE) return direct::rows<COARSE>(table, w, first, strips, A, M, y, ldy);
    if (M <= direct::LIMIT && w.code == BOOK) return direct::rows<BOOK>(table, w, first, strips, A, M, y, ldy);
    if (M <= 16 && w.code == TRELLIS4) return direct::rows<TRELLIS4>(table, w, first, strips, A, M, y, ldy);
    if (M <= direct::LIMIT && w.code == TRELLIS3) return direct::rows<TRELLIS3>(table, w, first, strips, A, M, y, ldy);
#endif
#define WITH_TABLES(CODE) {sweep_rows<CODE, 1, 1>, sweep_rows<CODE, 2, 1>, wide::rows<CODE, 2>, wide::rows<CODE, 3>}
    static Sweep *const f[6][4] = {KINDS(PACKED), KINDS(TABLED), KINDS(COARSE), WITH_TABLES(BOOK), WITH_TABLES(TRELLIS4), WITH_TABLES(TRELLIS3)};
#undef WITH_TABLES
#undef KINDS
    f[w.code][M <= 16 ? 0 : (M + 31) / 32](table, w, first, strips, A, M, y, ldy);
}
