// The AVX-512 instructions that this engine uses, for processors that have only AVX2, FMA and F16C: a vector of 512 bits is a pair of 256 bits. With the tiles
// in software (tiles.h) the engine then runs on nearly every x86 processor since 2013. The results are the same bit for bit (bench/test_builds.py).
// Included by tiles.h. After it the names of AVX-512 mean the functions below; processors with AVX-512 never see any of this.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#define HALF_AI static inline __attribute__((always_inline))

namespace half {
struct alignas(64) F { __m256 a, b; };
struct alignas(64) I { __m256i a, b; };

// ---- floats
HALF_AI F set1_ps(float x) { return {_mm256_set1_ps(x), _mm256_set1_ps(x)}; }
HALF_AI F setzero_ps() { return {_mm256_setzero_ps(), _mm256_setzero_ps()}; }
HALF_AI F load_ps(const void *p) { return {_mm256_load_ps((const float *)p), _mm256_load_ps((const float *)p + 8)}; }
HALF_AI F loadu_ps(const void *p) { return {_mm256_loadu_ps((const float *)p), _mm256_loadu_ps((const float *)p + 8)}; }
HALF_AI void store_ps(void *p, F x) { _mm256_store_ps((float *)p, x.a); _mm256_store_ps((float *)p + 8, x.b); }
HALF_AI void storeu_ps(void *p, F x) { _mm256_storeu_ps((float *)p, x.a); _mm256_storeu_ps((float *)p + 8, x.b); }
template <class... X> HALF_AI F setr_ps(X... x) { alignas(64) const float v[16] = {(float)x...}; return load_ps(v); }
#define HALF_TWO(name) HALF_AI F name(F x, F y) { return {_mm256_##name(x.a, y.a), _mm256_##name(x.b, y.b)}; }
HALF_TWO(add_ps) HALF_TWO(sub_ps) HALF_TWO(mul_ps) HALF_TWO(div_ps) HALF_TWO(max_ps) HALF_TWO(min_ps)
#undef HALF_TWO
#define HALF_THREE(name) HALF_AI F name(F x, F y, F z) { return {_mm256_##name(x.a, y.a, z.a), _mm256_##name(x.b, y.b, z.b)}; }
HALF_THREE(fmadd_ps) HALF_THREE(fmsub_ps) HALF_THREE(fnmadd_ps)
#undef HALF_THREE
HALF_AI F abs_ps(F x) { const __m256 m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)); return {_mm256_and_ps(x.a, m), _mm256_and_ps(x.b, m)}; }
HALF_AI F round_ps(F x) { return {_mm256_round_ps(x.a, 8), _mm256_round_ps(x.b, 8)}; }                 // to the nearest whole number, to even in the middle
HALF_AI __m256 times2(__m256 x, __m256 n) {                                       // x * 2^n for whole n below 128 and x from 0.5 to 2; zero where that is no normal number
    const __m256i i = _mm256_cvtps_epi32(n), p = _mm256_slli_epi32(_mm256_add_epi32(i, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(x, _mm256_castsi256_ps(_mm256_and_si256(p, _mm256_cmpgt_epi32(i, _mm256_set1_epi32(-127)))));
}
HALF_AI F scalef_ps(F x, F n) { return {times2(x.a, n.a), times2(x.b, n.b)}; }
HALF_AI float reduce_add_ps(F x) {                                                // in the order in which GCC adds up a vector of 512 bits
    const __m256 y = _mm256_add_ps(x.b, x.a); const __m128 z = _mm_add_ps(_mm256_extractf128_ps(y, 1), _mm256_castps256_ps128(y)), w = _mm_add_ps(z, _mm_movehl_ps(z, z)); return _mm_cvtss_f32(_mm_add_ss(w, _mm_movehdup_ps(w)));
}
HALF_AI float reduce_max_ps(F x) { const __m256 y = _mm256_max_ps(x.b, x.a); const __m128 z = _mm_max_ps(_mm256_extractf128_ps(y, 1), _mm256_castps256_ps128(y)), w = _mm_max_ps(z, _mm_movehl_ps(z, z)); return _mm_cvtss_f32(_mm_max_ss(w, _mm_movehdup_ps(w))); }
HALF_AI float cvtss_f32(F x) { return _mm256_cvtss_f32(x.a); }
HALF_AI F cvtph_ps(__m256i x) { return {_mm256_cvtph_ps(_mm256_castsi256_si128(x)), _mm256_cvtph_ps(_mm256_extracti128_si256(x, 1))}; }
template <int HOW> HALF_AI __mmask16 cmp_ps_mask(F x, F y) { return (__mmask16)(_mm256_movemask_ps(_mm256_cmp_ps(x.a, y.a, HOW)) | _mm256_movemask_ps(_mm256_cmp_ps(x.b, y.b, HOW)) << 8); }

// ---- integers
HALF_AI I both(__m256i x) { return {x, x}; }
HALF_AI I set1_epi8(char x) { return both(_mm256_set1_epi8(x)); }
HALF_AI I set1_epi16(short x) { return both(_mm256_set1_epi16(x)); }
HALF_AI I set1_epi32(int x) { return both(_mm256_set1_epi32(x)); }
HALF_AI I set1_epi64(long long x) { return both(_mm256_set1_epi64x(x)); }
HALF_AI I setzero_si512() { return both(_mm256_setzero_si256()); }
HALF_AI I load_si512(const void *p) { return {_mm256_load_si256((const __m256i *)p), _mm256_load_si256((const __m256i *)p + 1)}; }
HALF_AI I loadu_si512(const void *p) { return {_mm256_loadu_si256((const __m256i *)p), _mm256_loadu_si256((const __m256i *)p + 1)}; }
HALF_AI void store_si512(void *p, I x) { _mm256_store_si256((__m256i *)p, x.a); _mm256_store_si256((__m256i *)p + 1, x.b); }
HALF_AI void storeu_si512(void *p, I x) { _mm256_storeu_si256((__m256i *)p, x.a); _mm256_storeu_si256((__m256i *)p + 1, x.b); }
template <class... X> HALF_AI I setr_epi32(X... x) { alignas(64) const int32_t v[16] = {(int32_t)x...}; return load_si512(v); }
HALF_AI I set_epi64(long long h, long long g, long long f, long long e, long long d, long long c, long long b, long long a) { return {_mm256_set_epi64x(d, c, b, a), _mm256_set_epi64x(h, g, f, e)}; }
#define HALF_TWO(name) HALF_AI I name(I x, I y) { return {_mm256_##name(x.a, y.a), _mm256_##name(x.b, y.b)}; }
HALF_TWO(add_epi8) HALF_TWO(add_epi16) HALF_TWO(add_epi32) HALF_TWO(sub_epi8) HALF_TWO(sub_epi32) HALF_TWO(subs_epi16) HALF_TWO(mulhrs_epi16) HALF_TWO(mullo_epi32) HALF_TWO(min_epi32) HALF_TWO(max_epi32)
HALF_TWO(packs_epi32) HALF_TWO(packs_epi16) HALF_TWO(shuffle_epi8) HALF_TWO(unpacklo_epi8) HALF_TWO(unpackhi_epi8) HALF_TWO(unpacklo_epi16) HALF_TWO(unpackhi_epi16)
HALF_TWO(unpacklo_epi32) HALF_TWO(unpackhi_epi32) HALF_TWO(unpacklo_epi64) HALF_TWO(unpackhi_epi64)
#undef HALF_TWO
#define HALF_LOGIC(name) HALF_AI I name##_si512(I x, I y) { return {_mm256_##name##_si256(x.a, y.a), _mm256_##name##_si256(x.b, y.b)}; }
HALF_LOGIC(and) HALF_LOGIC(or) HALF_LOGIC(xor)
#undef HALF_LOGIC
#define HALF_SHIFT(name) HALF_AI I name(I x, int n) { return {_mm256_##name(x.a, n), _mm256_##name(x.b, n)}; }
HALF_SHIFT(slli_epi16) HALF_SHIFT(srli_epi16) HALF_SHIFT(slli_epi32) HALF_SHIFT(srli_epi32) HALF_SHIFT(srai_epi32) HALF_SHIFT(srli_epi64)
#undef HALF_SHIFT
HALF_AI I sll_epi32(I x, __m128i n) { return {_mm256_sll_epi32(x.a, n), _mm256_sll_epi32(x.b, n)}; }
template <int N> HALF_AI I bslli_epi128(I x) { return {_mm256_slli_si256(x.a, N), _mm256_slli_si256(x.b, N)}; }
HALF_AI __m256i srlv16(__m256i x, __m256i n) {
    const __m256i low = _mm256_set1_epi32(0xFFFF);
    return _mm256_or_si256(_mm256_srlv_epi32(_mm256_and_si256(x, low), _mm256_and_si256(n, low)), _mm256_andnot_si256(low, _mm256_srlv_epi32(x, _mm256_srli_epi32(n, 16))));
}
HALF_AI I srlv_epi16(I x, I n) { return {srlv16(x.a, n.a), srlv16(x.b, n.b)}; }
template <int HOW> HALF_AI __m256i logic(__m256i x, __m256i y, __m256i z) {       // the functions of three bits that are used here
    static_assert(HOW == 0xD8 || HOW == 0xF8 || HOW == 0xF6 || HOW == 0xEA || HOW == 0xCA, "");
    return HOW == 0xD8 ? _mm256_or_si256(_mm256_andnot_si256(z, x), _mm256_and_si256(y, z)) : HOW == 0xCA ? _mm256_or_si256(_mm256_and_si256(x, y), _mm256_andnot_si256(x, z)) : HOW == 0xEA ? _mm256_or_si256(_mm256_and_si256(x, y), z) : _mm256_or_si256(x, HOW == 0xF8 ? _mm256_and_si256(y, z) : _mm256_xor_si256(y, z));
}
template <int HOW> HALF_AI I ternarylogic(I x, I y, I z) { return {logic<HOW>(x.a, y.a, z.a), logic<HOW>(x.b, y.b, z.b)}; }
HALF_AI __m256i dot(__m256i s, __m256i x, __m256i y) {                             // VPDPBUSD: s += products of unsigned x and signed y, four at a time
#ifdef __AVXVNNI__
    return _mm256_dpbusd_avx_epi32(s, x, y);
#else                                                                             // the highest bit of x apart, so that no sum of two products leaves 16 bits
    const __m256i top = _mm256_set1_epi8(-128), one = _mm256_set1_epi16(1), h = _mm256_maddubs_epi16(_mm256_and_si256(x, top), y), l = _mm256_maddubs_epi16(_mm256_andnot_si256(top, x), y);
    return _mm256_add_epi32(s, _mm256_add_epi32(_mm256_madd_epi16(h, one), _mm256_madd_epi16(l, one)));
#endif
}
HALF_AI I dpbusd_epi32(I s, I x, I y) { return {dot(s.a, x.a, y.a), dot(s.b, x.b, y.b)}; }
HALF_AI int reduce_add_epi32(I x) { const __m256i y = _mm256_add_epi32(x.a, x.b); __m128i z = _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1)); z = _mm_add_epi32(z, _mm_unpackhi_epi64(z, z)); return _mm_cvtsi128_si32(_mm_add_epi32(z, _mm_shuffle_epi32(z, 1))); }
HALF_AI I i32gather_epi32(I at, const void *p, int) { return {_mm256_i32gather_epi32((const int *)p, at.a, 1), _mm256_i32gather_epi32((const int *)p, at.b, 1)}; }

// ---- from one kind to another
HALF_AI F castsi512_ps(I x) { return {_mm256_castsi256_ps(x.a), _mm256_castsi256_ps(x.b)}; }
HALF_AI I castps_si512(F x) { return {_mm256_castps_si256(x.a), _mm256_castps_si256(x.b)}; }
HALF_AI F cvtepi32_ps(I x) { return {_mm256_cvtepi32_ps(x.a), _mm256_cvtepi32_ps(x.b)}; }
HALF_AI I cvtps_epi32(F x) { return {_mm256_cvtps_epi32(x.a), _mm256_cvtps_epi32(x.b)}; }
HALF_AI __m256i castsi512_si256(I x) { return x.a; }
HALF_AI __m128i castsi512_si128(I x) { return _mm256_castsi256_si128(x.a); }
template <int N> HALF_AI __m256i extracti64x4_epi64(I x) { return N ? x.b : x.a; }
template <int N> HALF_AI __m128i extracti32x4_epi32(I x) { return _mm256_extracti128_si256(N & 2 ? x.b : x.a, N & 1); }
HALF_AI I cvtepi8_epi32(__m128i x) { return {_mm256_cvtepi8_epi32(x), _mm256_cvtepi8_epi32(_mm_srli_si128(x, 8))}; }
HALF_AI I cvtepu8_epi16(__m256i x) { return {_mm256_cvtepu8_epi16(_mm256_castsi256_si128(x)), _mm256_cvtepu8_epi16(_mm256_extracti128_si256(x, 1))}; }
HALF_AI I cvtepu16_epi32(__m256i x) { return {_mm256_cvtepu16_epi32(_mm256_castsi256_si128(x)), _mm256_cvtepu16_epi32(_mm256_extracti128_si256(x, 1))}; }
HALF_AI __m128i cvtsepi32_epi8(I x) { const __m256i y = _mm256_permute4x64_epi64(_mm256_packs_epi32(x.a, x.b), 0xD8); return _mm_packs_epi16(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1)); }

// ---- masks: a bit for every number
HALF_AI __m256i wide8(unsigned m) { const __m256i b = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128); return _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)m), b), b); }      // bits to numbers of 32 bits, all ones or zero
HALF_AI __m256i wide16(unsigned m) { const __m256i b = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768); return _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)m), b), b); }
HALF_AI __mmask64 test_epi8_mask(I x, I y) {
    const __m256i none = _mm256_setzero_si256(); const auto f = [&](__m256i u, __m256i v) { return (uint64_t)(uint32_t)~_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(u, v), none)); };
    return f(x.a, y.a) | f(x.b, y.b) << 32;
}
HALF_AI __mmask16 cmplt_epi32_mask(I x, I y) { const auto f = [](__m256i u, __m256i v) { return _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v, u))); }; return (__mmask16)(f(x.a, y.a) | f(x.b, y.b) << 8); }
HALF_AI I maskz_mov_epi16(__mmask32 m, I x) { return {_mm256_and_si256(x.a, wide16(m)), _mm256_and_si256(x.b, wide16(m >> 16))}; }
HALF_AI I maskz_add_epi32(__mmask16 m, I x, I y) { return {_mm256_and_si256(_mm256_add_epi32(x.a, y.a), wide8(m)), _mm256_and_si256(_mm256_add_epi32(x.b, y.b), wide8(m >> 8))}; }
HALF_AI I mask_broadcast_i32x4(I x, __mmask16 m, __m128i y) { const __m256i z = _mm256_broadcastsi128_si256(y); return {_mm256_blendv_epi8(x.a, z, wide8(m)), _mm256_blendv_epi8(x.b, z, wide8(m >> 8))}; }
static inline void mask_storeu_epi8(void *p, __mmask64 m, I x) { alignas(64) uint8_t v[64]; store_si512(v, x); for (; m; m &= m - 1) { const int i = __builtin_ctzll(m); ((uint8_t *)p)[i] = v[i]; } }
static inline void mask_compressstoreu(void *p, __mmask16 m, I x) { alignas(64) uint32_t v[16]; store_si512(v, x); for (uint32_t *q = (uint32_t *)p; m; m = (__mmask16)(m & (m - 1))) memcpy(q++, v + __builtin_ctz(m), 4); }
HALF_AI void mask_compressstoreu_epi32(void *p, __mmask16 m, I x) { if (m) mask_compressstoreu(p, m, x); }
HALF_AI void mask_compressstoreu_ps(void *p, __mmask16 m, F x) { if (m) mask_compressstoreu(p, m, castps_si512(x)); }

// ---- BF16 and tables of 64 bytes, which not every processor with AVX-512 has either
HALF_AI __m256i rounded16(__m256 x) {                                             // to BF16 in the lower halves: to the nearest, to even in the middle, denormal numbers to zero
    const __m256i i = _mm256_castps_si256(x), y = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(i, _mm256_set1_epi32(0x7FFF)), _mm256_and_si256(_mm256_srli_epi32(i, 16), _mm256_set1_epi32(1))), 16);
    const __m256i tiny = _mm256_cmpeq_epi32(_mm256_and_si256(i, _mm256_set1_epi32(0x7F800000)), _mm256_setzero_si256()); return _mm256_andnot_si256(_mm256_and_si256(tiny, _mm256_set1_epi32(0x7FFF)), y);
}
HALF_AI I cvtne2ps_pbh(F high, F low) {
    const auto f = [](F x) { return _mm256_permute4x64_epi64(_mm256_packus_epi32(rounded16(x.a), rounded16(x.b)), 0xD8); }; return {f(low), f(high)};
}
HALF_AI __m256 sums(__m256 s, __m256i x, __m256i y) {                             // of pairs: the odd products first
    const __m256i high = _mm256_set1_epi32(0xFFFF0000); const auto f = [](__m256i v) { return _mm256_castsi256_ps(v); };
    s = _mm256_fmadd_ps(f(_mm256_and_si256(x, high)), f(_mm256_and_si256(y, high)), s); return _mm256_fmadd_ps(f(_mm256_slli_epi32(x, 16)), f(_mm256_slli_epi32(y, 16)), s);
}
HALF_AI F dpbf16_ps(F s, I x, I y) { return {sums(s.a, x.a, y.a), sums(s.b, x.b, y.b)}; }
// VPSHUFB looks up 16 bytes and gives zero where the index is negative. So the first 16 bytes of the table are looked up with the index i, the next ones with
// i - 16 and so on, each XOR the 16 before them: all parts up to the one of i count, and only that one is left. The compiler takes the first lines out of loops.
struct Table { __m256i part[4]; };
HALF_AI Table parts(I t) {
    const __m256i a = _mm256_permute4x64_epi64(t.a, 0x44), b = _mm256_permute4x64_epi64(t.a, 0xEE), c = _mm256_permute4x64_epi64(t.b, 0x44), d = _mm256_permute4x64_epi64(t.b, 0xEE);
    return {{a, _mm256_xor_si256(a, b), _mm256_xor_si256(b, c), _mm256_xor_si256(c, d)}};
}
HALF_AI __m256i choose(const Table &t, __m256i i) {                               // i: 0 to 63, or lower than 0 for a zero
    const __m256i step = _mm256_set1_epi8(-16), j = _mm256_add_epi8(i, step), k = _mm256_add_epi8(j, step), l = _mm256_add_epi8(k, step);
    return _mm256_xor_si256(_mm256_xor_si256(_mm256_shuffle_epi8(t.part[0], i), _mm256_shuffle_epi8(t.part[1], j)), _mm256_xor_si256(_mm256_shuffle_epi8(t.part[2], k), _mm256_shuffle_epi8(t.part[3], l)));
}
HALF_AI I permutexvar_epi8(I i, I table) { const Table t = parts(table); const __m256i m = _mm256_set1_epi8(63); return {choose(t, _mm256_and_si256(i.a, m)), choose(t, _mm256_and_si256(i.b, m))}; }
HALF_AI I permutex2var_epi8(I x, I i, I y) {
    const Table t = parts(x), u = parts(y); const __m256i m = _mm256_set1_epi8(63), top = _mm256_set1_epi8(64); const auto f = [&](__m256i j) { return _mm256_blendv_epi8(choose(t, _mm256_and_si256(j, m)), choose(u, _mm256_and_si256(j, m)), _mm256_add_epi8(_mm256_and_si256(j, top), top)); };
    return {f(i.a), f(i.b)};
}
// ---- what only the engines for weights of three values need
#define HALF_TWO(name) HALF_AI I name(I x, I y) { return {_mm256_##name(x.a, y.a), _mm256_##name(x.b, y.b)}; }
HALF_TWO(adds_epi16) HALF_TWO(packus_epi32) HALF_TWO(packus_epi16)
#undef HALF_TWO
HALF_AI I srl_epi32(I x, __m128i n) { return {_mm256_srl_epi32(x.a, n), _mm256_srl_epi32(x.b, n)}; }
template <class... X> HALF_AI I set_epi32(X... x) { alignas(64) const int32_t v[16] = {(int32_t)x...}; alignas(64) int32_t w[16]; for (int i = 0; i < 16; i++) w[i] = v[15 - i]; return load_si512(w); }
HALF_AI __m256 pick(unsigned m) { return _mm256_castsi256_ps(wide8(m)); }
HALF_AI F mask_mov_ps(F x, __mmask16 m, F y) { return {_mm256_blendv_ps(x.a, y.a, pick(m)), _mm256_blendv_ps(x.b, y.b, pick(m >> 8))}; }
HALF_AI F maskz_mov_ps(__mmask16 m, F x) { return {_mm256_and_ps(x.a, pick(m)), _mm256_and_ps(x.b, pick(m >> 8))}; }
HALF_AI F maskz_loadu_ps(__mmask16 m, const void *p) { return {_mm256_maskload_ps((const float *)p, wide8(m)), _mm256_maskload_ps((const float *)p + 8, wide8(m >> 8))}; }
#define HALF_MASKED(name) HALF_AI F mask_##name(F x, __mmask16 m, F y, F z) { return mask_mov_ps(x, m, name(y, z)); }
HALF_MASKED(add_ps) HALF_MASKED(sub_ps) HALF_MASKED(mul_ps) HALF_MASKED(max_ps)
#undef HALF_MASKED
template <int HOW> HALF_AI F permute_ps(F x) { return {_mm256_permute_ps(x.a, HOW), _mm256_permute_ps(x.b, HOW)}; }
template <int HOW> HALF_AI F shuffle_f32x4(F x, F) {                             // the quarters of one vector in another order: neighbours or halves change places
    static_assert(HOW == 0xB1 || HOW == 0x4E, ""); return HOW == 0xB1 ? F{_mm256_permute2f128_ps(x.a, x.a, 1), _mm256_permute2f128_ps(x.b, x.b, 1)} : F{x.b, x.a};
}
HALF_AI F cvtepu32_ps(I x) {                                                      // both halves of a number are exact, so their sum is rounded once
    const auto f = [](__m256i x) { return _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(x, 16)), _mm256_set1_ps(65536), _mm256_cvtepi32_ps(_mm256_and_si256(x, _mm256_set1_epi32(0xFFFF)))); }; return {f(x.a), f(x.b)};
}
HALF_AI F getexp_ps(F x) {                                                        // of zero, and of what counts as zero: minus infinity
    const auto f = [](__m256 x) { const __m256i e = _mm256_srli_epi32(_mm256_slli_epi32(_mm256_castps_si256(x), 1), 24); return _mm256_blendv_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(e, _mm256_set1_epi32(127))), _mm256_set1_ps(-INFINITY), _mm256_castsi256_ps(_mm256_cmpeq_epi32(e, _mm256_setzero_si256()))); }; return {f(x.a), f(x.b)};
}
HALF_AI F getmant_ps(F x) { const auto f = [](__m256 x) { return _mm256_or_ps(_mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFF))), _mm256_set1_ps(1)); }; return {f(x.a), f(x.b)}; }      // from 1 to 2, without the sign
HALF_AI I cvtepu8_epi32(__m128i x) { return {_mm256_cvtepu8_epi32(x), _mm256_cvtepu8_epi32(_mm_srli_si128(x, 8))}; }
HALF_AI __m256i cvtsepi32_epi16(I x) { return _mm256_permute4x64_epi64(_mm256_packs_epi32(x.a, x.b), 0xD8); }
HALF_AI __m128i cvtepi32_epi8(I x) { const __m256i m = _mm256_set1_epi32(255), y = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_and_si256(x.a, m), _mm256_and_si256(x.b, m)), 0xD8); return _mm_packus_epi16(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1)); }
HALF_AI __mmask16 cmpge_epi32_mask(I x, I y) { return (__mmask16)~cmplt_epi32_mask(x, y); }
HALF_AI __mmask64 movepi8_mask(I x) { return (uint64_t)(uint32_t)_mm256_movemask_epi8(x.a) | (uint64_t)(uint32_t)_mm256_movemask_epi8(x.b) << 32; }
HALF_AI I choose(I i, I x, I y) {                                                 // from 128 bytes; an index below 0 gives a zero
    const Table t = parts(x), u = parts(y); const auto f = [&](__m256i i) { return _mm256_blendv_epi8(choose(t, i), choose(u, _mm256_sub_epi8(i, _mm256_set1_epi8(64))), _mm256_cmpgt_epi8(i, _mm256_set1_epi8(63))); }; return {f(i.a), f(i.b)};
}
}

#define VECTORS half
#include "names.inc"
