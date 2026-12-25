// The search of sample.h on processors without tile instructions. Included by sample.h.
//
// The scores of a query for the slots of a unit lie side by side in registers here, for ROWS queries at a time (far_plain.h has the registers), and go straight into
// the comparison with its lot. Only one pair of a query and a unit in five has a slot that is taken. Such slots are noted down, their lines are asked for, and a unit
// later, when these have come, they are added.
#pragma once

namespace far_ { namespace plain {
// The upper halves of the keys of a unit, for the products: four bytes of all slots side by side, as they are and moved up, plus LIFT_KEYS.
struct Turned { alignas(64) int8_t of[2][16][SLOTS][4]; };

// What the processors have in different ways:
//   lanes             a register with 16 bytes of every fourth line, the first ones from p on
//   low32 ... high64  numbers of 32 or 64 bits from both in turn, of the lower or the upper halves of every 128 bits
//   as_is, moved      the bytes of upper halves for the products, as in half_scores(), plus LIFT_KEYS
//   over              BITS bits for every one of PART slots: is its score, with its number, above the lot?
//   from              the same: is its score at least that of the lot?
//   halves            adds the lower and the upper half of every byte to the bytes of low and high
//   widen             adds bytes to numbers of 16 bits
#if defined(__aarch64__)
enum { BITS = 4 };
FAR_AI V lanes(const uint8_t *p) { return get(p); }
#define FAR_TURN(name, how, type) FAR_AI V name(V x, V y) { return vreinterpretq_s8_##type(how##_##type(vreinterpretq_##type##_s8(x), vreinterpretq_##type##_s8(y))); }
FAR_TURN(low32, vzip1q, s32) FAR_TURN(high32, vzip2q, s32) FAR_TURN(low64, vzip1q, s64) FAR_TURN(high64, vzip2q, s64)
#undef FAR_TURN
FAR_AI V as_is(V x) { return x; }
FAR_AI V moved(V x) { return veorq_s8(vshlq_n_s8(x, 4), vdupq_n_s8(-128)); }
FAR_AI V all(int x) { return vreinterpretq_s8_s32(vdupq_n_s32(x)); }
FAR_AI uint64_t over(const V (&s)[WIDE], const int16_t *numbers, int lot) {
    const auto eight = [&](V a, V b, const int16_t *n) FAR_IN { return vreinterpretq_u8_u16(vcgtq_s16(vqaddq_s16(vqmovn_high_s32(vqmovn_s32(vreinterpretq_s32_s8(a)), vreinterpretq_s32_s8(b)), vld1q_s16(n)), vdupq_n_s16((int16_t)lot))); };
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vuzp1q_u8(eight(s[0], s[1], numbers), eight(s[2], s[3], numbers + 8))), 4)), 0);
}
FAR_AI uint64_t from(const V (&s)[WIDE], int lot) {
    const auto eight = [&](V a, V b) FAR_IN { const int32x4_t l = vdupq_n_s32(lot); return vreinterpretq_u8_u16(vuzp1q_u16(vreinterpretq_u16_u32(vcgeq_s32(vreinterpretq_s32_s8(a), l)), vreinterpretq_u16_u32(vcgeq_s32(vreinterpretq_s32_s8(b), l)))); };
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vuzp1q_u8(eight(s[0], s[1]), eight(s[2], s[3]))), 4)), 0);
}
FAR_AI void halves(V &low, V &high, V x) { low = vaddq_s8(low, vandq_s8(x, vdupq_n_s8(15))), high = vreinterpretq_s8_u8(vsraq_n_u8(vreinterpretq_u8_s8(high), vreinterpretq_u8_s8(x), 4)); }
FAR_AI void widen(uint16_t *to, V x) { const uint8x16_t y = vreinterpretq_u8_s8(x); vst1q_u16(to, vaddw_u8(vld1q_u16(to), vget_low_u8(y))), vst1q_u16(to + 8, vaddw_high_u8(vld1q_u16(to + 8), y)); }
#else
FAR_AI __m128i sixteen(const uint8_t *p) { return _mm_loadu_si128((const __m128i *)p); }
#ifdef __AVX512F__
#define FAR_X86(name) _mm512_##name
#define FAR_SI(name) _mm512_##name##_si512
enum { BITS = 1 };
FAR_AI V lanes(const uint8_t *p) {
    const auto two = [](const uint8_t *p) FAR_IN { return _mm256_inserti128_si256(_mm256_castsi128_si256(sixteen(p)), sixteen(p + 256), 1); };
    return _mm512_inserti64x4(_mm512_castsi256_si512(two(p)), two(p + 512), 1);
}
FAR_AI uint64_t over(const V (&s)[WIDE], const int16_t *numbers, int lot) {
    const auto half = [&](V a, V b, const int16_t *n) FAR_IN { return (uint64_t)_mm512_cmpgt_epi16_mask(_mm512_adds_epi16(_mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), _mm512_packs_epi32(a, b)), get(n)), _mm512_set1_epi16((short)lot)); };
    return half(s[0], s[1], numbers) | half(s[2], s[3], numbers + 32) << 32;
}
FAR_AI uint64_t from(const V (&s)[WIDE], int lot) {
    uint64_t bits = 0;
    times<WIDE>([&](auto j) FAR_IN { bits |= (uint64_t)_mm512_cmpge_epi32_mask(s[j], _mm512_set1_epi32(lot)) << LANES * j; });
    return bits;
}
#else
#define FAR_X86(name) _mm256_##name
#define FAR_SI(name) _mm256_##name##_si256
enum { BITS = 2 };
FAR_AI V lanes(const uint8_t *p) { return _mm256_inserti128_si256(_mm256_castsi128_si256(sixteen(p)), sixteen(p + 256), 1); }
FAR_AI uint64_t over(const V (&s)[WIDE], const int16_t *numbers, int lot) {
    return (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(_mm256_adds_epi16(_mm256_permute4x64_epi64(_mm256_packs_epi32(s[0], s[1]), 0xd8), get(numbers)), _mm256_set1_epi16((short)lot)));
}
FAR_AI uint64_t from(const V (&s)[WIDE], int lot) {
    const V l = _mm256_set1_epi32(lot);
    return ~(uint32_t)_mm256_movemask_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cmpgt_epi32(l, s[0]), _mm256_cmpgt_epi32(l, s[1])), 0xd8));
}
FAR_AI void widen(uint16_t *to, V x) { put(to, _mm256_add_epi16(get(to), _mm256_cvtepu8_epi16(_mm256_castsi256_si128(x)))), put(to + 16, _mm256_add_epi16(get(to + 16), _mm256_cvtepu8_epi16(_mm256_extracti128_si256(x, 1)))); }
#endif
FAR_AI V low32(V x, V y) { return FAR_X86(unpacklo_epi32)(x, y); }
FAR_AI V high32(V x, V y) { return FAR_X86(unpackhi_epi32)(x, y); }
FAR_AI V low64(V x, V y) { return FAR_X86(unpacklo_epi64)(x, y); }
FAR_AI V high64(V x, V y) { return FAR_X86(unpackhi_epi64)(x, y); }
FAR_AI V with_top(V x) { return FAR_SI(xor)(x, FAR_X86(set1_epi8)(-128)); }
FAR_AI V as_is(V x) { return LIFT_KEYS ? with_top(x) : x; }
FAR_AI V moved(V x) { x = FAR_X86(slli_epi16)(FAR_SI(and)(x, FAR_X86(set1_epi8)(15)), 4); return LIFT_KEYS ? x : with_top(x); }
FAR_AI V all(int x) { return FAR_X86(set1_epi32)(x); }
FAR_AI void halves(V &low, V &high, V x) { const V m = FAR_X86(set1_epi8)(15); low = FAR_X86(add_epi8)(low, FAR_SI(and)(x, m)), high = FAR_X86(add_epi8)(high, FAR_SI(and)(FAR_X86(srli_epi16)(x, 4), m)); }
#undef FAR_X86
#undef FAR_SI
#endif

static FAR_AI void turn_keys(const uint8_t *lines, Turned &to) {
    for (int s = 0; s < SLOTS; s += LANES) for (int step = 0; step < 16; step += 4) {
        V x[4];
        times<4>([&](auto i) FAR_IN { x[i] = lanes(lines + 64 * (s + i) + 4 * step); });
        const V a = low32(x[0], x[1]), b = high32(x[0], x[1]), c = low32(x[2], x[3]), d = high32(x[2], x[3]), y[4] = {low64(a, c), high64(a, c), low64(b, d), high64(b, d)};
        times<4>([&](auto i) FAR_IN { put(to.of[0][step + i][s], as_is(y[i])), put(to.of[1][step + i][s], moved(y[i])); });
    }
}
// What a query needs here: its bytes, 64 behind each other for the next step of four, the score of a lot, how often its units were halved, and what its sums start with.
struct Asker { const int8_t *q; int lot, shift, start; };
// Slots of a part of a unit that a query takes, a bit or more for each, and those of a lot or more among them. at: where the line of the first slot's key is.
struct Found { uint64_t bits, whole; int32_t at, who; };

// N queries from the one with number `who` on and a unit at `at`, whose keys are in k. numbers: of its slots, for every shift. Returns the end of what they found.
template <int N> static __attribute__((noinline)) Found *rows(Found *found, const Turned &k, const int16_t *const *numbers, int at, int who, const Asker *a) {
    const int8_t *q[N];
    const int16_t *number[N];
    times<N>([&](auto r) FAR_IN { q[r] = a[r].q, number[r] = numbers[a[r].shift]; });
    for (int slot = 0; slot < SLOTS; slot += PART) {
        V sum[N][WIDE];
        times<N>([&](auto r) FAR_IN { const V start = LIFT_KEYS ? all(a[r].start) : zero(); times<WIDE>([&](auto j) FAR_IN { sum[r][j] = start; }); });
        for (int half = 0; half < 2; half++) for (int step = 0; step < 16; step++) {
            Key y[WIDE];
            times<WIDE>([&](auto j) FAR_IN { y[j] = key(k.of[half][step][slot + LANES * j]); });
            times<N>([&](auto r) FAR_IN { const Query z(q[r] + 1024 * half + 64 * step); times<WIDE>([&](auto j) FAR_IN { dot_key(sum[r][j], y[j], z); }); });
        }
        uint64_t bits[N], any = 0;
        times<N>([&](auto r) FAR_IN { any |= bits[r] = over(sum[r], number[r] + slot, a[r].lot); });
        if (any) times<N>([&](auto r) FAR_IN { *found = {bits[r], from(sum[r], a[r].lot), at + 64 * slot, who + (int)r}, found += bits[r] != 0; });      // no branch, nobody could foretell it
    }
    return found;
}
template <int N> static FAR_AI Found *some_rows(int n, Found *found, const Turned &k, const int16_t *const *numbers, int at, int who, const Asker *a) {      // n <= N of them
    if constexpr (N > 1) if (n < N) return some_rows<N - 1>(n, found, k, numbers, at, who, a);
    return rows<N>(found, k, numbers, at, who, a);
}
}

#ifndef __AVX512F__
// As the functions of this name in sample.h.
static inline void add_light(Taken &S, const uint8_t *base, int i, int n) {
    using namespace plain;
    enum { SIZE = sizeof(V), PARTS = 64 / SIZE };
    V low[PARTS], high[PARTS];
    times<PARTS>([&](auto p) FAR_IN { low[p] = high[p] = zero(); });
    for (int j = 0; j < n; j++) {
        const uint8_t *const line = base + 2 * LINES + S.list[i][j];
        times<PARTS>([&](auto p) FAR_IN { halves(low[p], high[p], get(line + SIZE * p)); });
    }
    times<PARTS>([&](auto p) FAR_IN { widen(S.few[i] + SIZE * p, low[p]), widen(S.few[i] + 64 + SIZE * p, high[p]); });
    if (((S.count[i] += n) & 4080) == 4080) widen_few(S, i);
}
static inline void add_whole(const Look &m, int i, const uint8_t *k) {
    const auto numbers16 = [&](const uint8_t *__restrict line, int flip, const uint16_t *__restrict step, int16_t *__restrict to) {      // + 8 steps
        for (int j = 0; j < 64; j++) to[j] = (int16_t)((line[j] & 15) * step[j] + (line[LINES + j] & 15));
        for (int j = 0; j < 64; j++) to[64 + j] = (int16_t)((line[j] >> 4 ^ flip) * step[64 + j] + (line[LINES + j] >> 4));
    };
    const int16_t *const q = m.of->exact[i];
    float *const s = m.sums->big[i];
    alignas(64) int16_t x[HD];
    numbers16(k, 8, m.steps->of, x);
    int score = -m.of->offset[i];
    for (int j = 0; j < HD; j++) score += q[j] * x[j];
    const float e = _mm512_cvtss_f32(power2(_mm512_set1_ps((float)score * m.of->inverse[i])));
    m.sums->heavy[i] += e;
    numbers16(k + 2 * LINES, 0, m.steps->of + HD, x);
    for (int j = 0; j < HD; j++) s[j] = std::fma(e, (float)x[j], s[j]);
}
#endif
// Notes slots down and asks for the lines that they need.
static FAR_AI void note(const Look &m, Desk &D, const plain::Found &f) {
    using plain::BITS;
    int n = D.many;
    for (uint64_t bits = f.bits; bits;) {
        const int bit = __builtin_ctzll(bits), at = f.at + 64 * (bit / BITS), whole = (int)(f.whole >> bit & 1);
        const auto ask = [&](int part) { _mm_prefetch((const char *)m.base + at + part * LINES, _MM_HINT_T0); };
        ask(2);
        if (whole) ask(1), ask(3);
        D.who[n] = (uint16_t)(f.who | whole * WHOLE), D.where[n++] = at;
        bits &= ~(((1ull << BITS) - 1) << bit);
    }
    D.many = n;
}
// Adds the first n slots that have been noted down. The others move to the front.
static inline void add_up(const Look &m, Desk &D, int n) {
    Taken &S = *m.sums;
    for (int j = 0; j < n; j++) {
        const int i = D.who[j] & (WHOLE - 1);
        if (D.who[j] & WHOLE) { add_whole(m, i, m.base + D.where[j]); continue; }
        S.list[0][S.next[i]] = D.where[j];
        if (++S.next[i] % 16 == 0) S.next[i] -= 16, add_light(S, m.base, i, 16);
    }
    D.many -= n;
    memmove(D.who, D.who + n, (size_t)D.many * sizeof D.who[0]), memmove(D.where, D.where + n, (size_t)D.many * sizeof D.where[0]);
}
#if APPLE_UNIT
}
#include "sample_apple.h"
namespace far_ {
#endif
template <class Stop> static void look_cells(Look &m, Desk &D, Stop &&stop) {
    using namespace plain;
#if APPLE_UNIT
    if (apple::there() && apple::goes_round()) return look_on_unit(m, D, stop);
#endif
    enum { AHEAD = 4 };                                                            // units between the one in hand and the one that is asked for
    const Asked &A = *m.of;
    const Numbers &N = numbers();
    alignas(64) Turned turned;
    alignas(64) int16_t shifted[16][SLOTS];
    const int16_t *number[16] = {};
    Asker asker[MAX_Q];
    Found found[MAX_Q * SLOTS / PART];
    unsigned shifts = 0;
    int some = 0;
    for (int i = m.from; i < m.to; i++) {
        const int b = i / 32, place = place_of(i % 32);
        if (A.lot[b][place] == 32767) break;                                       // nobody, and nobody behind it
        asker[some++] = {&A.q[i / 16][0][0][4 * (i % 16)], A.lot[b][place], A.shift[b][place], -A.lift[i]}, shifts |= 1u << A.shift[b][place];
    }
    const int groups = (some + ROWS - 1) / ROWS, last = m.first + m.blocks * BLOCK - 1;
    int before = 0;                                                                // slots that were noted down in the units before
    while (m.block < m.blocks) {
        for (int u = m.first + m.block * BLOCK, end = u + BLOCK; u < end; u++) {
            const char *const soon = (const char *)m.base + (size_t)std::min(u + AHEAD, last) * UNIT;
            turn_keys(m.base + (size_t)u * UNIT, turned);
            number[0] = N.of + Numbers::start(m.head, u);
            for (unsigned more = shifts & ~1u; more; more &= more - 1) {
                const int by = __builtin_ctz(more);
                for (int s = 0; s < SLOTS; s++) shifted[by][s] = (int16_t)(number[0][s] >> by);
                number[by] = shifted[by];
            }
            Found *end_found = found;
            for (int g = 0; g < groups; g++) {
                for (int l = 64 * g / groups; l < 64 * (g + 1) / groups; l += TOGETHER) _mm_prefetch(soon + 64 * l, _MM_HINT_T1);
                const int i = g * ROWS;
                end_found = some_rows<ROWS>(std::min((int)ROWS, some - i), end_found, turned, number, u * UNIT, m.from + i, asker + i);
            }
            for (const Found *f = found; f < end_found; f++) {
                if (D.many > TAKEN - PART) add_up(m, D, D.many), before = 0;
                note(m, D, *f);
            }
            add_up(m, D, before), before = D.many;
        }
        m.block++;
        if (stop(m)) break;
    }
    add_up(m, D, D.many);
}
}
