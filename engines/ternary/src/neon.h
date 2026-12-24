// The AVX-512 instructions that this engine uses, for 64-bit ARM processors with dot products (Apple M1 and later, Neoverse N1 and later): a vector of 512 bits is
// four of 128. With the tiles in software (tiles.h) the engine then computes the same bits as on x86. Included by tiles.h in place of immintrin.h.
#pragma once
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#define NEON_AI static inline __attribute__((always_inline))

typedef uint16_t __mmask16; typedef uint32_t __mmask32; typedef uint64_t __mmask64;
typedef int8x16_t __m128i;
struct alignas(32) __m256i { int8x16_t a, b; };

namespace quarter {
struct alignas(64) F { float32x4_t a, b, c, d; };
struct alignas(64) I { int8x16_t a, b, c, d; };
template <class X, class G> NEON_AI X each(X x, G g) { return {g(x.a), g(x.b), g(x.c), g(x.d)}; }
template <class X, class G> NEON_AI X each(X x, X y, G g) { return {g(x.a, y.a), g(x.b, y.b), g(x.c, y.c), g(x.d, y.d)}; }
template <class X, class G> NEON_AI X each(X x, X y, X z, G g) { return {g(x.a, y.a, z.a), g(x.b, y.b, z.b), g(x.c, y.c, z.c), g(x.d, y.d, z.d)}; }
NEON_AI int32x4_t s32(int8x16_t x) { return vreinterpretq_s32_s8(x); }
NEON_AI uint32x4_t u32(int8x16_t x) { return vreinterpretq_u32_s8(x); }
NEON_AI int16x8_t s16(int8x16_t x) { return vreinterpretq_s16_s8(x); }
NEON_AI uint16x8_t u16(int8x16_t x) { return vreinterpretq_u16_s8(x); }
NEON_AI uint8x16_t u8(int8x16_t x) { return vreinterpretq_u8_s8(x); }
NEON_AI int8x16_t raw(int32x4_t x) { return vreinterpretq_s8_s32(x); }
NEON_AI int8x16_t raw(uint32x4_t x) { return vreinterpretq_s8_u32(x); }
NEON_AI int8x16_t raw(int16x8_t x) { return vreinterpretq_s8_s16(x); }
NEON_AI int8x16_t raw(uint16x8_t x) { return vreinterpretq_s8_u16(x); }
NEON_AI int8x16_t raw(uint8x16_t x) { return vreinterpretq_s8_u8(x); }
NEON_AI int8x16_t raw(int64x2_t x) { return vreinterpretq_s8_s64(x); }
NEON_AI int8x16_t raw(uint64x2_t x) { return vreinterpretq_s8_u64(x); }
NEON_AI int8x16_t raw(float32x4_t x) { return vreinterpretq_s8_f32(x); }

// ---- floats
NEON_AI F set1_ps(float x) { const float32x4_t v = vdupq_n_f32(x); return {v, v, v, v}; }
NEON_AI F setzero_ps() { return set1_ps(0); }
NEON_AI F loadu_ps(const void *p) { const float *q = (const float *)p; return {vld1q_f32(q), vld1q_f32(q + 4), vld1q_f32(q + 8), vld1q_f32(q + 12)}; }
NEON_AI F load_ps(const void *p) { return loadu_ps(p); }
NEON_AI void storeu_ps(void *p, F x) { float *q = (float *)p; vst1q_f32(q, x.a); vst1q_f32(q + 4, x.b); vst1q_f32(q + 8, x.c); vst1q_f32(q + 12, x.d); }
NEON_AI void store_ps(void *p, F x) { storeu_ps(p, x); }
template <class... X> NEON_AI F setr_ps(X... x) { alignas(64) const float v[16] = {(float)x...}; return load_ps(v); }
#define NEON_TWO(name, f) NEON_AI F name(F x, F y) { return {f(x.a, y.a), f(x.b, y.b), f(x.c, y.c), f(x.d, y.d)}; }
NEON_TWO(add_ps, vaddq_f32) NEON_TWO(sub_ps, vsubq_f32) NEON_TWO(mul_ps, vmulq_f32) NEON_TWO(div_ps, vdivq_f32) NEON_TWO(max_ps, vmaxq_f32) NEON_TWO(min_ps, vminq_f32)
#undef NEON_TWO
NEON_AI F fmadd_ps(F x, F y, F z) { return each(x, y, z, [](float32x4_t x, float32x4_t y, float32x4_t z) { return vfmaq_f32(z, x, y); }); }
NEON_AI F fnmadd_ps(F x, F y, F z) { return each(x, y, z, [](float32x4_t x, float32x4_t y, float32x4_t z) { return vfmsq_f32(z, x, y); }); }
NEON_AI F fmsub_ps(F x, F y, F z) { return each(x, y, z, [](float32x4_t x, float32x4_t y, float32x4_t z) { return vfmaq_f32(vnegq_f32(z), x, y); }); }
NEON_AI F abs_ps(F x) { return each(x, [](float32x4_t x) { return vabsq_f32(x); }); }
NEON_AI F round_ps(F x) { return each(x, [](float32x4_t x) { return vrndnq_f32(x); }); }                    // to the nearest whole number, to even in the middle
NEON_AI F scalef_ps(F x, F n) {                                                   // x * 2^n for whole n below 128 and x from 0.5 to 2; zero where that is no normal number
    return each(x, n, [](float32x4_t x, float32x4_t n) {
        const int32x4_t i = vcvtnq_s32_f32(n), p = vshlq_n_s32(vaddq_s32(i, vdupq_n_s32(127)), 23); return vmulq_f32(x, vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_s32(p), vcgtq_s32(i, vdupq_n_s32(-127))))); });
}
NEON_AI float reduce_add_ps(F x) {                                                // in the order in which GCC adds up a vector of 512 bits on x86
    const float32x4_t z = vaddq_f32(vaddq_f32(x.d, x.b), vaddq_f32(x.c, x.a)), w = vaddq_f32(z, vextq_f32(z, z, 2)); return vgetq_lane_f32(w, 0) + vgetq_lane_f32(w, 1);
}
NEON_AI float reduce_max_ps(F x) { return vmaxvq_f32(vmaxq_f32(vmaxq_f32(x.a, x.b), vmaxq_f32(x.c, x.d))); }
NEON_AI float cvtss_f32(F x) { return vgetq_lane_f32(x.a, 0); }
NEON_AI F cvtph_ps(__m256i x) {
    const float16x8_t a = vreinterpretq_f16_s8(x.a), b = vreinterpretq_f16_s8(x.b); return {vcvt_f32_f16(vget_low_f16(a)), vcvt_high_f32_f16(a), vcvt_f32_f16(vget_low_f16(b)), vcvt_high_f32_f16(b)};
}
NEON_AI unsigned bits4(uint32x4_t x) { return vaddvq_u32(vandq_u32(x, (uint32x4_t){1, 2, 4, 8})); }                      // of four numbers that are all ones or zero
enum { _CMP_GE_OQ_ = 1, _CMP_GT_OQ_ = 2, _CMP_EQ_OQ_ = 3 };
template <int HOW> NEON_AI __mmask16 cmp_ps_mask(F x, F y) {
    static_assert(HOW == _CMP_GE_OQ_ || HOW == _CMP_GT_OQ_ || HOW == _CMP_EQ_OQ_, ""); const auto f = [](float32x4_t x, float32x4_t y) { return bits4(HOW == _CMP_GE_OQ_ ? vcgeq_f32(x, y) : HOW == _CMP_GT_OQ_ ? vcgtq_f32(x, y) : vceqq_f32(x, y)); };
    return (__mmask16)(f(x.a, y.a) | f(x.b, y.b) << 4 | f(x.c, y.c) << 8 | f(x.d, y.d) << 12);
}

// ---- integers
NEON_AI I all(int8x16_t x) { return {x, x, x, x}; }
NEON_AI I set1_epi8(int x) { return all(vdupq_n_s8((int8_t)x)); }
NEON_AI I set1_epi16(int x) { return all(raw(vdupq_n_s16((int16_t)x))); }
NEON_AI I set1_epi32(int x) { return all(raw(vdupq_n_s32(x))); }
NEON_AI I set1_epi64(long long x) { return all(raw(vdupq_n_u64((uint64_t)x))); }
NEON_AI I setzero_si512() { return set1_epi8(0); }
NEON_AI I loadu_si512(const void *p) { const int8_t *q = (const int8_t *)p; return {vld1q_s8(q), vld1q_s8(q + 16), vld1q_s8(q + 32), vld1q_s8(q + 48)}; }
NEON_AI I load_si512(const void *p) { return loadu_si512(p); }
NEON_AI void storeu_si512(void *p, I x) { int8_t *q = (int8_t *)p; vst1q_s8(q, x.a); vst1q_s8(q + 16, x.b); vst1q_s8(q + 32, x.c); vst1q_s8(q + 48, x.d); }
NEON_AI void store_si512(void *p, I x) { storeu_si512(p, x); }
template <class... X> NEON_AI I setr_epi32(X... x) { alignas(64) const int32_t v[16] = {(int32_t)x...}; return load_si512(v); }
NEON_AI I set_epi64(uint64_t h, uint64_t g, uint64_t f, uint64_t e, uint64_t d, uint64_t c, uint64_t b, uint64_t a) { alignas(64) const uint64_t v[8] = {a, b, c, d, e, f, g, h}; return load_si512(v); }
#define NEON_TWO(name, of, f) NEON_AI I name(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return raw(f(of(x), of(y))); }); }
NEON_TWO(add_epi8, u8, vaddq_u8) NEON_TWO(sub_epi8, u8, vsubq_u8) NEON_TWO(add_epi16, u16, vaddq_u16) NEON_TWO(add_epi32, u32, vaddq_u32) NEON_TWO(sub_epi32, u32, vsubq_u32) NEON_TWO(subs_epi16, s16, vqsubq_s16)
NEON_TWO(mulhrs_epi16, s16, vqrdmulhq_s16) NEON_TWO(mullo_epi32, s32, vmulq_s32) NEON_TWO(min_epi32, s32, vminq_s32) NEON_TWO(max_epi32, s32, vmaxq_s32) NEON_TWO(and_si512, u8, vandq_u8) NEON_TWO(or_si512, u8, vorrq_u8) NEON_TWO(xor_si512, u8, veorq_u8)
#undef NEON_TWO
NEON_AI I packs_epi32(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return raw(vcombine_s16(vqmovn_s32(s32(x)), vqmovn_s32(s32(y)))); }); }
NEON_AI I packs_epi16(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return vcombine_s8(vqmovn_s16(s16(x)), vqmovn_s16(s16(y))); }); }
NEON_AI I unpacklo_epi8(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return vzip1q_s8(x, y); }); }
NEON_AI I unpackhi_epi8(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return vzip2q_s8(x, y); }); }
NEON_AI I unpacklo_epi16(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return raw(vzip1q_s16(s16(x), s16(y))); }); }
NEON_AI I unpackhi_epi16(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return raw(vzip2q_s16(s16(x), s16(y))); }); }
NEON_AI I unpacklo_epi32(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return raw(vzip1q_s32(s32(x), s32(y))); }); }
NEON_AI I unpackhi_epi32(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return raw(vzip2q_s32(s32(x), s32(y))); }); }
NEON_AI I unpacklo_epi64(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return raw(vzip1q_s64(vreinterpretq_s64_s8(x), vreinterpretq_s64_s8(y))); }); }
NEON_AI I unpackhi_epi64(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return raw(vzip2q_s64(vreinterpretq_s64_s8(x), vreinterpretq_s64_s8(y))); }); }
NEON_AI I shuffle_epi8(I x, I i) { return each(x, i, [](int8x16_t x, int8x16_t i) { return vqtbl1q_s8(x, vandq_u8(u8(i), vdupq_n_u8(0x8F))); }); }
// Shifts written with the operators of the compiler, which then knows that the distance is a constant.
NEON_AI I slli_epi16(I x, int n) { return each(x, [n](int8x16_t x) { return raw((uint16x8_t)(u16(x) << n)); }); }
NEON_AI I srli_epi16(I x, int n) { return each(x, [n](int8x16_t x) { return raw((uint16x8_t)(u16(x) >> n)); }); }
NEON_AI I slli_epi32(I x, int n) { return each(x, [n](int8x16_t x) { return raw((uint32x4_t)(u32(x) << n)); }); }
NEON_AI I srli_epi32(I x, int n) { return each(x, [n](int8x16_t x) { return raw((uint32x4_t)(u32(x) >> n)); }); }
NEON_AI I srai_epi32(I x, int n) { return each(x, [n](int8x16_t x) { return raw((int32x4_t)(s32(x) >> n)); }); }
NEON_AI I srli_epi64(I x, int n) { return each(x, [n](int8x16_t x) { return raw((uint64x2_t)(vreinterpretq_u64_s8(x) >> n)); }); }
NEON_AI I sll_epi32(I x, __m128i n) { const int32x4_t by = vdupq_n_s32(vgetq_lane_s32(s32(n), 0)); return each(x, [by](int8x16_t x) { return raw(vshlq_u32(u32(x), by)); }); }
template <int N> NEON_AI I bslli_epi128(I x) { return each(x, [](int8x16_t x) { return vextq_s8(vdupq_n_s8(0), x, 16 - N); }); }
NEON_AI I srlv_epi16(I x, I n) { return each(x, n, [](int8x16_t x, int8x16_t n) { return raw(vshlq_u16(u16(x), vnegq_s16(s16(n)))); }); }
template <int HOW> NEON_AI I ternarylogic(I x, I y, I z) {                       // the functions of three bits that are used here
    static_assert(HOW == 0xD8 || HOW == 0xF8 || HOW == 0xF6 || HOW == 0xEA || HOW == 0xCA, "");
    return each(x, y, z, [](int8x16_t x, int8x16_t y, int8x16_t z) { return HOW == 0xD8 ? vbslq_s8(u8(z), y, x) : HOW == 0xCA ? vbslq_s8(u8(x), y, z) : HOW == 0xEA ? vorrq_s8(vandq_s8(x, y), z) : vorrq_s8(x, HOW == 0xF8 ? vandq_s8(y, z) : veorq_s8(y, z)); });
}
NEON_AI I dpbusd_epi32(I s, I x, I y) {                                           // s += products of unsigned x and signed y, four at a time
    return each(s, x, y, [](int8x16_t s, int8x16_t x, int8x16_t y) {
        return raw(vaddq_s32(vdotq_s32(s32(s), veorq_s8(x, vdupq_n_s8(-128)), y), vshlq_n_s32(vdotq_s32(vdupq_n_s32(0), vdupq_n_s8(1), y), 7))); });      // of x - 128, and 128 times y
}
NEON_AI int reduce_add_epi32(I x) { return vaddvq_s32(vaddq_s32(vaddq_s32(s32(x.a), s32(x.b)), vaddq_s32(s32(x.c), s32(x.d)))); }
NEON_AI I i32gather_epi32(I at, const void *p, int) { alignas(64) int32_t i[16], v[16]; store_si512(i, at); for (int j = 0; j < 16; j++) memcpy(v + j, (const char *)p + i[j], 4); return load_si512(v); }

// ---- from one kind to another
NEON_AI F castsi512_ps(I x) { const auto f = [](int8x16_t x) { return vreinterpretq_f32_s8(x); }; return {f(x.a), f(x.b), f(x.c), f(x.d)}; }
NEON_AI I castps_si512(F x) { return {raw(x.a), raw(x.b), raw(x.c), raw(x.d)}; }
NEON_AI F cvtepi32_ps(I x) { const auto f = [](int8x16_t x) { return vcvtq_f32_s32(s32(x)); }; return {f(x.a), f(x.b), f(x.c), f(x.d)}; }
NEON_AI I cvtps_epi32(F x) { const auto f = [](float32x4_t x) { return raw(vcvtnq_s32_f32(x)); }; return {f(x.a), f(x.b), f(x.c), f(x.d)}; }
NEON_AI __m256i castsi512_si256(I x) { return {x.a, x.b}; }
NEON_AI __m128i castsi512_si128(I x) { return x.a; }
template <int N> NEON_AI __m256i extracti64x4_epi64(I x) { return N ? __m256i{x.c, x.d} : __m256i{x.a, x.b}; }
template <int N> NEON_AI __m128i extracti32x4_epi32(I x) { return N == 0 ? x.a : N == 1 ? x.b : N == 2 ? x.c : x.d; }
NEON_AI I cvtepi8_epi32(__m128i x) { const int16x8_t l = vmovl_s8(vget_low_s8(x)), h = vmovl_high_s8(x); return {raw(vmovl_s16(vget_low_s16(l))), raw(vmovl_high_s16(l)), raw(vmovl_s16(vget_low_s16(h))), raw(vmovl_high_s16(h))}; }
NEON_AI I cvtepu8_epi16(__m256i x) { const auto l = [](int8x16_t x) { return raw(vmovl_u8(vget_low_u8(u8(x)))); }; const auto h = [](int8x16_t x) { return raw(vmovl_high_u8(u8(x))); }; return {l(x.a), h(x.a), l(x.b), h(x.b)}; }
NEON_AI I cvtepu16_epi32(__m256i x) { const auto l = [](int8x16_t x) { return raw(vmovl_u16(vget_low_u16(u16(x)))); }; const auto h = [](int8x16_t x) { return raw(vmovl_high_u16(u16(x))); }; return {l(x.a), h(x.a), l(x.b), h(x.b)}; }
NEON_AI __m128i cvtsepi32_epi8(I x) { return vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(s32(x.a)), vqmovn_s32(s32(x.b)))), vqmovn_s16(vcombine_s16(vqmovn_s32(s32(x.c)), vqmovn_s32(s32(x.d))))); }

// ---- masks: a bit for every number
NEON_AI uint32x4_t wide4(unsigned m) { return vtstq_u32(vdupq_n_u32(m), (uint32x4_t){1, 2, 4, 8}); }                      // bits to numbers of 32 bits, all ones or zero
NEON_AI uint16x8_t wide8(unsigned m) { return vtstq_u16(vdupq_n_u16((uint16_t)m), (uint16x8_t){1, 2, 4, 8, 16, 32, 64, 128}); }
NEON_AI __mmask64 test_epi8_mask(I x, I y) {
    const auto f = [](int8x16_t x, int8x16_t y) { return vandq_u8(vtstq_s8(x, y), (uint8x16_t){1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128}); };
    const uint8x16_t s = vpaddq_u8(vpaddq_u8(f(x.a, y.a), f(x.b, y.b)), vpaddq_u8(f(x.c, y.c), f(x.d, y.d))); return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(s, s)), 0);
}
NEON_AI __mmask16 cmplt_epi32_mask(I x, I y) { const auto f = [](int8x16_t x, int8x16_t y) { return bits4(vcltq_s32(s32(x), s32(y))); }; return (__mmask16)(f(x.a, y.a) | f(x.b, y.b) << 4 | f(x.c, y.c) << 8 | f(x.d, y.d) << 12); }
NEON_AI I maskz_mov_epi16(__mmask32 m, I x) { const auto f = [](int8x16_t x, unsigned m) { return vandq_s8(x, raw(wide8(m & 255))); }; return {f(x.a, m), f(x.b, m >> 8), f(x.c, m >> 16), f(x.d, m >> 24)}; }
NEON_AI I maskz_add_epi32(__mmask16 m, I x, I y) { const I z = add_epi32(x, y); const auto f = [](int8x16_t x, unsigned m) { return vandq_s8(x, raw(wide4(m))); }; return {f(z.a, m), f(z.b, m >> 4), f(z.c, m >> 8), f(z.d, m >> 12)}; }
NEON_AI I mask_broadcast_i32x4(I x, __mmask16 m, __m128i y) { const auto f = [y](int8x16_t x, unsigned m) { return vbslq_s8(vreinterpretq_u8_u32(wide4(m)), y, x); }; return {f(x.a, m), f(x.b, m >> 4), f(x.c, m >> 8), f(x.d, m >> 12)}; }
static inline void mask_storeu_epi8(void *p, __mmask64 m, I x) { alignas(64) uint8_t v[64]; store_si512(v, x); for (; m; m &= m - 1) { const int i = __builtin_ctzll(m); ((uint8_t *)p)[i] = v[i]; } }
static inline void mask_compressstoreu(void *p, __mmask16 m, I x) { alignas(64) uint32_t v[16]; store_si512(v, x); for (uint32_t *q = (uint32_t *)p; m; m = (__mmask16)(m & (m - 1))) memcpy(q++, v + __builtin_ctz(m), 4); }
NEON_AI void mask_compressstoreu_epi32(void *p, __mmask16 m, I x) { if (m) mask_compressstoreu(p, m, x); }
NEON_AI void mask_compressstoreu_ps(void *p, __mmask16 m, F x) { if (m) mask_compressstoreu(p, m, castps_si512(x)); }

// ---- BF16 and tables of 64 bytes
NEON_AI uint16x4_t rounded16(float32x4_t x) {                                     // to BF16: to the nearest, to even in the middle, denormal numbers to zero
    const uint32x4_t i = vreinterpretq_u32_f32(x), y = vaddq_u32(vaddq_u32(i, vdupq_n_u32(0x7FFF)), vandq_u32(vshrq_n_u32(i, 16), vdupq_n_u32(1))), tiny = vceqzq_u32(vandq_u32(i, vdupq_n_u32(0x7F800000)));
    return vshrn_n_u32(vbicq_u32(y, vandq_u32(tiny, vdupq_n_u32(0x7FFFFFFF))), 16);
}
NEON_AI I cvtne2ps_pbh(F high, F low) { const auto f = [](float32x4_t x, float32x4_t y) { return raw(vcombine_u16(rounded16(x), rounded16(y))); }; return {f(low.a, low.b), f(low.c, low.d), f(high.a, high.b), f(high.c, high.d)}; }
NEON_AI F dpbf16_ps(F s, I x, I y) {                                              // of pairs: the odd products first
    const auto f = [](float32x4_t s, int8x16_t x, int8x16_t y) {
        const uint32x4_t high = vdupq_n_u32(0xFFFF0000); const auto g = [](uint32x4_t v) { return vreinterpretq_f32_u32(v); };
        s = vfmaq_f32(s, g(vandq_u32(u32(x), high)), g(vandq_u32(u32(y), high))); return vfmaq_f32(s, g(vshlq_n_u32(u32(x), 16)), g(vshlq_n_u32(u32(y), 16))); };
    return {f(s.a, x.a, y.a), f(s.b, x.b, y.b), f(s.c, x.c, y.c), f(s.d, x.d, y.d)};
}
NEON_AI I permutexvar_epi8(I i, I table) {
    const int8x16x4_t t = {{table.a, table.b, table.c, table.d}}; const uint8x16_t m = vdupq_n_u8(63); return each(i, [&](int8x16_t i) { return vqtbl4q_s8(t, vandq_u8(u8(i), m)); });
}
NEON_AI I permutex2var_epi8(I x, I i, I y) {                                      // a look into a table gives zero where the index is too large
    const int8x16x4_t t = {{x.a, x.b, x.c, x.d}}, u = {{y.a, y.b, y.c, y.d}}; const uint8x16_t m = vdupq_n_u8(127), top = vdupq_n_u8(64);
    return each(i, [&](int8x16_t i) { const uint8x16_t j = vandq_u8(u8(i), m); return vqtbx4q_s8(vqtbl4q_s8(t, j), u, vsubq_u8(j, top)); });
}
// ---- what only the engines for weights of three values need
#define NEON_TWO(name, of, f) NEON_AI I name(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return raw(f(of(x), of(y))); }); }
NEON_TWO(adds_epi16, s16, vqaddq_s16)
#undef NEON_TWO
NEON_AI I packus_epi32(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return raw(vcombine_u16(vqmovun_s32(s32(x)), vqmovun_s32(s32(y)))); }); }
NEON_AI I packus_epi16(I x, I y) { return each(x, y, [](int8x16_t x, int8x16_t y) { return raw(vcombine_u8(vqmovun_s16(s16(x)), vqmovun_s16(s16(y)))); }); }
NEON_AI I srl_epi32(I x, __m128i n) { const int32x4_t by = vdupq_n_s32(-vgetq_lane_s32(s32(n), 0)); return each(x, [by](int8x16_t x) { return raw(vshlq_u32(u32(x), by)); }); }
template <class... X> NEON_AI I set_epi32(X... x) { const int32_t v[16] = {(int32_t)x...}; int32_t w[16]; for (int i = 0; i < 16; i++) w[i] = v[15 - i]; return load_si512(w); }
NEON_AI F mask_mov_ps(F x, __mmask16 m, F y) { const auto f = [](float32x4_t x, float32x4_t y, unsigned m) { return vbslq_f32(wide4(m), y, x); }; return {f(x.a, y.a, m), f(x.b, y.b, m >> 4), f(x.c, y.c, m >> 8), f(x.d, y.d, m >> 12)}; }
NEON_AI F maskz_mov_ps(__mmask16 m, F x) { return mask_mov_ps(setzero_ps(), m, x); }
NEON_AI F maskz_loadu_ps(__mmask16 m, const void *p) { if (m == 0xFFFF) return loadu_ps(p); float v[16] = {}; for (unsigned k = m; k; k &= k - 1) v[__builtin_ctz(k)] = ((const float *)p)[__builtin_ctz(k)]; return loadu_ps(v); }
#define NEON_MASKED(name) NEON_AI F mask_##name(F x, __mmask16 m, F y, F z) { return mask_mov_ps(x, m, name(y, z)); }
NEON_MASKED(add_ps) NEON_MASKED(sub_ps) NEON_MASKED(mul_ps) NEON_MASKED(max_ps)
#undef NEON_MASKED
template <int HOW> NEON_AI F permute_ps(F x) {                                    // in every quarter neighbours or halves change places
    static_assert(HOW == 0xB1 || HOW == 0x4E, ""); return each(x, [](float32x4_t x) { return HOW == 0xB1 ? vrev64q_f32(x) : vextq_f32(x, x, 2); });
}
template <int HOW> NEON_AI F shuffle_f32x4(F x, F) { static_assert(HOW == 0xB1 || HOW == 0x4E, ""); return HOW == 0xB1 ? F{x.b, x.a, x.d, x.c} : F{x.c, x.d, x.a, x.b}; }      // the same with the quarters
NEON_AI F cvtepu32_ps(I x) { const auto f = [](int8x16_t x) { return vcvtq_f32_u32(u32(x)); }; return {f(x.a), f(x.b), f(x.c), f(x.d)}; }
NEON_AI F getexp_ps(F x) {                                                        // of zero, and of what counts as zero: minus infinity
    return each(x, [](float32x4_t x) { const uint32x4_t e = vshrq_n_u32(vshlq_n_u32(vreinterpretq_u32_f32(x), 1), 24); return vbslq_f32(vceqzq_u32(e), vdupq_n_f32(-INFINITY), vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(e), vdupq_n_s32(127)))); });
}
NEON_AI F getmant_ps(F x) { return each(x, [](float32x4_t x) { return vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x7FFFFF)), vdupq_n_u32(0x3F800000))); }); }      // from 1 to 2, without the sign
NEON_AI I cvtepu8_epi32(__m128i x) { const uint16x8_t l = vmovl_u8(vget_low_u8(u8(x))), h = vmovl_high_u8(u8(x)); return {raw(vmovl_u16(vget_low_u16(l))), raw(vmovl_high_u16(l)), raw(vmovl_u16(vget_low_u16(h))), raw(vmovl_high_u16(h))}; }
NEON_AI __m256i cvtsepi32_epi16(I x) { return {raw(vcombine_s16(vqmovn_s32(s32(x.a)), vqmovn_s32(s32(x.b)))), raw(vcombine_s16(vqmovn_s32(s32(x.c)), vqmovn_s32(s32(x.d))))}; }
NEON_AI __m128i cvtepi32_epi8(I x) { return vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(s32(x.a)), vmovn_s32(s32(x.b)))), vmovn_s16(vcombine_s16(vmovn_s32(s32(x.c)), vmovn_s32(s32(x.d))))); }
NEON_AI __mmask16 cmpge_epi32_mask(I x, I y) { return (__mmask16)~cmplt_epi32_mask(x, y); }
NEON_AI __mmask64 movepi8_mask(I x) { return test_epi8_mask(x, set1_epi8(-128)); }
NEON_AI I choose(I i, I x, I y) {                                                 // from 128 bytes; an index below 0 gives a zero
    const int8x16x4_t t = {{x.a, x.b, x.c, x.d}}, u = {{y.a, y.b, y.c, y.d}}; const uint8x16_t top = vdupq_n_u8(64); return each(i, [&](int8x16_t i) { return vqtbx4q_s8(vqtbl4q_s8(t, u8(i)), u, vsubq_u8(u8(i), top)); });
}
}

// ---- the few smaller ones
#define _CMP_GE_OQ quarter::_CMP_GE_OQ_
#define _CMP_GT_OQ quarter::_CMP_GT_OQ_
#define _CMP_EQ_OQ quarter::_CMP_EQ_OQ_
enum { _MM_HINT_T0, _MM_HINT_T1, _MM_HINT_ET0 };                                   // to the first level, to the second, to the first for writing
#define _mm_prefetch(p, hint) ((hint) == _MM_HINT_ET0 ? __builtin_prefetch(p, 1, 3) : (hint) == _MM_HINT_T1 ? __builtin_prefetch(p, 0, 2) : __builtin_prefetch(p, 0, 3))
NEON_AI __m128i _mm_loadu_si128(const __m128i *p) { return vld1q_s8((const int8_t *)p); }
NEON_AI __m128i _mm_load_si128(const __m128i *p) { return _mm_loadu_si128(p); }
NEON_AI void _mm_storeu_si128(__m128i *p, __m128i x) { vst1q_s8((int8_t *)p, x); }
NEON_AI void _mm_store_si128(__m128i *p, __m128i x) { _mm_storeu_si128(p, x); }
NEON_AI __m256i _mm256_loadu_si256(const __m256i *p) { return {vld1q_s8((const int8_t *)p), vld1q_s8((const int8_t *)p + 16)}; }
NEON_AI __m256i _mm256_load_si256(const __m256i *p) { return _mm256_loadu_si256(p); }
NEON_AI void _mm256_storeu_si256(__m256i *p, __m256i x) { vst1q_s8((int8_t *)p, x.a); vst1q_s8((int8_t *)p + 16, x.b); }
NEON_AI __m128i _mm_cvtsi32_si128(int x) { return vreinterpretq_s8_s32(vsetq_lane_s32(x, vdupq_n_s32(0), 0)); }
NEON_AI float _mm_set_ss(float x) { return x; }
NEON_AI int _mm_cvtss_si32(float x) { return vcvtns_s32_f32(x); }
#define _mm_extract_epi8(x, i) vgetq_lane_u8(vreinterpretq_u8_s8(x), i)
NEON_AI int _mm_popcnt_u32(unsigned x) { return __builtin_popcount(x); }
NEON_AI void _mm_pause() { __asm__ volatile("isb"); }
NEON_AI uint64_t __rdtsc() { uint64_t x; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(x)); return x; }                    // another clock than that of x86, but it is only compared with itself
NEON_AI float _cvtsh_ss(uint16_t x) { float16x4_t h = vreinterpret_f16_u16(vdup_n_u16(x)); return vgetq_lane_f32(vcvt_f32_f16(h), 0); }
NEON_AI uint16_t _cvtss_sh(float x, int) { return vget_lane_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(x))), 0); }

#define VECTORS quarter
#include "names.inc"
