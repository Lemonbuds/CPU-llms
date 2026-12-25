// The search of far.h with the matrix unit of Apple's processors (apple_unit.h). Included by far_plain.h.
//
// A block of the search is two products of matrices with a look-up between them: the scores are keys times queries, the sums are weights times values. The unit does
// both, for up to 64 queries at a time, so that keys and values are read and made ready only once for all of them. The core does what lies between, and what does not
// suit the unit:
//   - It multiplies weights that are 0 as well, and four of five are. Slots without any weight are left out, and steps of four slots of which only a few queries want
//     something are left to the core.
//   - Its sums have 16 bits. The scores are made in two halves that fit, by the inequality of Cauchy and Schwarz. For the values the sum of a query's weights tells how
//     large its sums can get. If that is too much for a pack of four units, the core takes the unit with the largest weights out of the product and adds it up itself.
// These sums are whole numbers, and their order does not matter. So all results are those of the other kernels, bit for bit.
#pragma once

namespace far_ { namespace plain { namespace by_unit {
enum { TEAM = 64, LINES = 4 * SLOTS + 4, PACKS = 2 };                               // queries for the unit at a time; slots whose values go into one product; products whose sums are taken in together
static int least_queries = 4;                                                      // of 64 that have a weight in a step of four slots, for which the unit takes it; never for one alone
static int most_left = 40;                                                         // weights of a query for a step that the core takes out of a product, before the next product begins
#ifdef FAR_COUNTS                                                                  // test_far_apple.cpp: how often the rare ways were taken
static struct { long blocks[5], by_core, large, taken_out, left, on_unit, packs; } counts;
#define FAR_COUNT(x) (far_::plain::by_unit::counts.x)
#else
#define FAR_COUNT(x) (void)0
#endif
#ifdef FAR_TIMES                                                                   // bench/search_speed.cpp: where the time of a search goes
enum Part { OUTSIDE, TURNING, ASKING, WAITING, WEIGHING, RARE, TOTALS, VALUES, LISTS, GIVING, TAKING, ADDING, PARTS };
struct Spent {
    uint64_t ticks[PARTS], last;                                                  // of the clock, up to now

    static FAR_AI uint64_t clock() { uint64_t t; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t)); return t; }
    FAR_AI void on(Part part) {
        const uint64_t t = clock();
        ticks[part] += t - last, last = t;
    }
};
#define FAR_SPENT(part) r.spent.on(part)
#else
#define FAR_SPENT(part) (void)0
#endif

struct Pack {                                                                      // what goes into one product of weights and values: a line for each slot
    alignas(128) uint8_t weights[LINES][TEAM];
    alignas(128) int8_t values[2][LINES][64];                                     // [half of the dimensions]
    alignas(128) uint8_t pairs[LINES / 2][TEAM];                                    // for up to 32 queries: the weights of two lines in turns
};
struct Room {                                                                     // of a thread
    alignas(128) int8_t keys[BLOCK][HD][SLOTS];                                   // of the block's units, by dimension
    uint32_t length[BLOCK][2];                                                    // the largest sum of squares that one of a unit's slots has for each half of the dimensions
    alignas(128) int16_t scores[2 * SLOTS][TEAM];                                  // of a unit, see score()
    alignas(128) uint8_t weights[4][TEAM];                                         // of a step
    Pack pack[PACKS];
    alignas(128) int16_t sums[PACKS][2][2][TEAM / 2][64];
#ifdef FAR_TIMES
    Spent spent;
#endif

    static Room *make() {                                                         // with zeros: the unit reads places beyond the last query too
        const size_t size = (sizeof(Room) + 127) & ~(size_t)127;
        return (Room *)memset(aligned_alloc(128, size), 0, size);
    }
    static Room &own() {                                                          // of the thread that asks
        static thread_local std::unique_ptr<Room, void (*)(void *)> room(make(), free);
        return *room;
    }
};

// Places. For more than 32 queries every line of 64 bytes belongs to a slot, and the unit works on the even and on the odd slots, or queries, apart. Fewer queries leave
// half of such a line empty, so then it works on all of them at once.
static FAR_AI size_t score(bool wide, int slot) { return wide ? (size_t)slot % 2 * 2 * SLOTS / 2 * TEAM + slot / 2 * TEAM : (size_t)slot * 32; }       // of the first query, for the first half of the dimensions
enum { SECOND_HALF = 32 * 64 };                                                   // and the numbers from there to those for the second half
static FAR_AI int32_t *own_sums(Work &S, int group, bool wide, int half, int query) { return S.own[group][half][wide ? query % 2 : 0][wide ? query / 2 : query]; }

// The keys of a unit by dimension, and the largest sum of squares of a slot for each half of the dimensions.
static void turned(const int8_t *keys, int8_t (*to)[SLOTS], uint32_t *length) {
    for (int half = 0; half < 2; half++) {
        int32x4_t most = vdupq_n_s32(0);
        for (int g = 0; g < 4; g++) {                                             // 16 slots
            int32x4_t sum[4];
            times<4>([&](auto j) FAR_IN { sum[j] = vdupq_n_s32(0); });
            for (int step = 0; step < 16; step += 4) times<4>([&](auto i) FAR_IN {
                const int8_t *const k = keys + 2048 * g + 1024 * half + 64 * step + 64 * i;
                int8_t *const o = to[64 * half + 4 * step] + 256 * i + 16 * g;
                int8x16_t x[4];
                times<4>([&](auto j) FAR_IN { x[j] = vld1q_s8(k + 16 * j), sum[j] = vdotq_s32(sum[j], x[j], x[j]); });
                const int8x16_t a = vuzp1q_s8(x[0], x[1]), b = vuzp2q_s8(x[0], x[1]), c = vuzp1q_s8(x[2], x[3]), d = vuzp2q_s8(x[2], x[3]);
                vst1q_s8(o, vuzp1q_s8(a, c)), vst1q_s8(o + 64, vuzp1q_s8(b, d)), vst1q_s8(o + 128, vuzp2q_s8(a, c)), vst1q_s8(o + 192, vuzp2q_s8(b, d));
            });
            times<4>([&](auto j) FAR_IN { most = vmaxq_s32(most, sum[j]); });
        }
        length[half] = (uint32_t)vmaxvq_s32(most);
    }
}

// ---- A slot by itself: one that is above the reference or has a weight of 128 or more. Few are, but then for several queries.
struct Alone {
    alignas(16) int8_t bytes[HD];                                                 // its value
    alignas(16) float key[HD], value[HD];

    Alone(const int8_t *unit, int slot) {
        const bool second = slot % 4 / 2, odd = slot % 2;
        times<HD / 16>([&](auto i) FAR_IN {
            const int8_t *const from = unit + value_place(slot & ~3, 16 * i);
            const int8x16_t a = vld1q_s8(from), b = vld1q_s8(from + 16), c = vld1q_s8(from + 32), d = vld1q_s8(from + 48);
            const int8x16_t x = odd ? vuzp2q_s8(a, b) : vuzp1q_s8(a, b), y = odd ? vuzp2q_s8(c, d) : vuzp1q_s8(c, d);
            vst1q_s8(bytes + 16 * i, second ? vuzp2q_s8(x, y) : vuzp1q_s8(x, y));
        });
    }
    void floats(const int8_t *unit, int slot) {
        times<2>([&](auto half) FAR_IN {
            const int8_t *const from = unit + key_place(slot, 64 * half);
            times<16>([&](auto step) FAR_IN {
                float four;                                                       // bytes, to be loaded into a vector register at once
                memcpy(&four, from + 64 * step, 4);
                vst1q_f32(key + 64 * half + 4 * step, vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_f32(vset_lane_f32(four, vdup_n_f32(0), 0)))))));
            });
        });
        times<HD / 16>([&](auto i) FAR_IN {
            const int8x16_t x = vld1q_s8(bytes + 16 * i);
            const int16x8_t low = vmovl_s8(vget_low_s8(x)), high = vmovl_high_s8(x);
            float *const o = value + 16 * i;
            vst1q_f32(o, vcvtq_f32_s32(vmovl_s16(vget_low_s16(low)))), vst1q_f32(o + 4, vcvtq_f32_s32(vmovl_high_s16(low)));
            vst1q_f32(o + 8, vcvtq_f32_s32(vmovl_s16(vget_low_s16(high)))), vst1q_f32(o + 12, vcvtq_f32_s32(vmovl_high_s16(high)));
        });
    }
    // Adds it to the sums of query i, as plain::exactly(), after floats().
    void exactly(Work &S, int i) const {
        const float *const q = S.qf[i];
        float *const o = S.sum[i];
        float32x4_t t[4];
        times<4>([&](auto j) FAR_IN { t[j] = vdupq_n_f32(0); });
        times<HD / 16>([&](auto d) FAR_IN { times<4>([&](auto j) FAR_IN { t[j] = vfmaq_f32(t[j], vld1q_f32(key + 16 * d + 4 * j), vld1q_f32(q + 16 * d + 4 * j)); }); });
        const float score = _mm512_reduce_add_ps(__m512{t[0], t[1], t[2], t[3]});
        const float32x4_t e = power2(_mm512_set1_ps(score)).a;
        S.total[i] += vgetq_lane_f32(e, 0), S.best[i] = std::max(S.best[i], score), S.over[i]++;
        times<HD / 4>([&](auto j) FAR_IN { vst1q_f32(o + 4 * j, vfmaq_f32(vld1q_f32(o + 4 * j), e, vld1q_f32(value + 4 * j))); });
    }
    void add_128_times(int32_t *o) const {
        times<HD / 16>([&](auto i) FAR_IN {
            const int8x16_t x = vld1q_s8(bytes + 16 * i);
            const int16x8_t low = vshll_n_s8(vget_low_s8(x), 7), high = vshll_high_n_s8(x, 7);
            int32_t *const to = o + 16 * i;
            vst1q_s32(to, vaddw_s16(vld1q_s32(to), vget_low_s16(low))), vst1q_s32(to + 4, vaddw_high_s16(vld1q_s32(to + 4), low));
            vst1q_s32(to + 8, vaddw_s16(vld1q_s32(to + 8), vget_low_s16(high))), vst1q_s32(to + 12, vaddw_high_s16(vld1q_s32(to + 12), high));
        });
    }
};

// The work on a block for the queries [from, to) of S, all of them among the 64 of `group`. G: registers of 16 queries, 1, 2 or 4.
template <int G> struct Kernel {
    enum { WIDE = G == 4, QUERIES = 16 * G, MOST = apple::LARGEST_SUM / 2 };
    Work &S;
    Room &r;
    plain::Room &R;
    const int group, from, to;                                                    // from, to: within the group
    alignas(16) int16_t ref[QUERIES], factor[QUERIES];
    alignas(16) uint16_t total[QUERIES] = {}, bound[QUERIES] = {};                  // of a query: the sum of its weights in this block; half of how large its sums in this product can be
    int found[TEAM] = {};                                                         // steps in the lists of the core
    int lines = 0, left = 0, packs = 0;                                           // of the product that is being put together; what the core took out of it; products under way

    Kernel(Work &S_, Room &r_, plain::Room &R_, int group_, int from_, int to_) : S(S_), r(r_), R(R_), group(group_), from(from_), to(to_) {
        for (int q = 0; q < QUERIES; q++) ref[q] = (int16_t)S.ref[TEAM * group + q], factor[q] = (int16_t)S.factor[TEAM * group + q];
    }

    // Hands the products for the scores of a unit over.
    void ask(const int8_t *unit, int u) {
        const int8_t *const queries = S.turned[group][0], *const keys = r.keys[u][0];
        int16_t *const z = r.scores[0];
        bool fits = true;
        for (int half = 0; half < 2; half++) for (int set = 0; set <= WIDE; set++) fits &= (uint64_t)S.length[2 * group + set][half] * r.length[u][half] <= (uint64_t)apple::LARGEST_SUM * apple::LARGEST_SUM;
        if (__builtin_expect(!fits, 0)) by_core(unit, z);
        else if (WIDE) apple::product(z, 2, HD / 2, queries, keys, 0), apple::product(z + 2 * SECOND_HALF, 2, HD / 2, queries, keys, 1);
        else apple::product_tall(z, 2, HD / 2, queries, keys);
    }
    __attribute__((noinline)) void by_core(const int8_t *unit, int16_t *z) {
        FAR_COUNT(by_core++);
        for (int q = 0; q < QUERIES; q += 4) {
            int32_t x[4][SLOTS];
            const int8_t *const row4[4] = {row(S, TEAM * group + q), row(S, TEAM * group + q + 1), row(S, TEAM * group + q + 2), row(S, TEAM * group + q + 3)};
            plain::scores<4>(unit, row4, 0, x);
            for (int i = 0; i < 4; i++) for (int s = 0; s < SLOTS; s++) {
                int16_t *const at = z + score(WIDE, s) + q + i;
                at[0] = (int16_t)std::max(-32768, std::min(32767, x[i][s])), at[SECOND_HALF] = 0;
            }
        }
    }

    // How far the scores of a slot are below the first index of the table, in steps of it, for 16 queries. Below 0: larger than the reference.
    static FAR_AI int8x16_t steps(const int16_t *z, const int16x8_t (&ref)[2], const int16x8_t (&factor)[2]) {
        const auto index = [&](int j) FAR_IN { return vqrdmulhq_s16(vqsubq_s16(ref[j], vqaddq_s16(vld1q_s16(z + 8 * j), vld1q_s16(z + SECOND_HALF + 8 * j))), factor[j]); };
        return vqsubq_s8(vqmovn_high_s16(vqmovn_s16(index(0)), index(1)), vdupq_n_s8(FREE));
    }
    static FAR_AI unsigned bits(uint8x16_t x) {                                    // one for every byte that is 255 and not 0
        x = vandq_u8(x, (uint8x16_t){1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128});
        x = vpaddq_u8(x, x), x = vpaddq_u8(x, x), x = vpaddq_u8(x, x);
        return vgetq_lane_u16(vreinterpretq_u16_u8(x), 0);
    }

    // The weights r.weights of a step of four slots where some are not for a product: scores above the reference, which the table does not have, and weights of 128 or
    // more, which are no signed bytes. low: the least indices of each slot.
    __attribute__((noinline)) void exceptions(const int8_t *unit, int step, int8x16x4_t low) {
        const uint64_t mine = ~0ull >> (TEAM - (to - from)) << from;
        for (int slot = 4 * step; slot < 4 * step + 4; slot++) {
            if (vminvq_s8(low.val[slot % 4]) >= LIMIT - FREE) continue;
            const int16_t *const z = r.scores[0] + score(WIDE, slot);
            uint8_t *const w = r.weights[slot % 4];
            uint64_t above = 0, large = 0;
            times<G>([&](auto g) FAR_IN {
                const int16x8_t a[2] = {vld1q_s16(ref + 16 * g), vld1q_s16(ref + 16 * g + 8)}, b[2] = {vld1q_s16(factor + 16 * g), vld1q_s16(factor + 16 * g + 8)};
                const uint8x16_t x = vld1q_u8(w + 16 * g);
                above |= (uint64_t)bits(vcltzq_s8(steps(z + 16 * g, a, b))) << 16 * g, large |= (uint64_t)bits(vcltzq_s8(vreinterpretq_s8_u8(x))) << 16 * g;
                vst1q_u8(w + 16 * g, vandq_u8(x, vdupq_n_u8(127)));
            });
            above &= mine, large &= mine;
            if (!(above | large)) continue;
            Alone alone(unit, slot);
            if (above) alone.floats(unit, slot);
            for (; above; above &= above - 1) alone.exactly(S, TEAM * group + (int)__builtin_ctzll(above));
            for (; large; large &= large - 1) {                                   // this part goes to the sums right away
                const int i = TEAM * group + (int)__builtin_ctzll(large);
                FAR_COUNT(large++), alone.add_128_times(S.acc + (size_t)i * HD), S.n[i][0] += 128;
            }
        }
    }

    // The queries `who` have their weights r.weights for a step of unit u added up by the core.
    void leave(uint64_t who, int u, int step) {
        const uint8_t *const w = r.weights[0];
        plain::Weights *const lists = R.weights + TEAM * group;
        uint8_t (*const numbers)[16 * BLOCK + 64] = R.steps + TEAM * group;
        for (who &= ~0ull >> (TEAM - (to - from)) << from; who; who &= who - 1) {
            const int q = (int)__builtin_ctzll(who), n = found[q];
            const uint32_t four = w[q] | (uint32_t)w[TEAM + q] << 8 | (uint32_t)w[2 * TEAM + q] << 16 | (uint32_t)w[3 * TEAM + q] << 24;
            memcpy(lists[q].of[u][step], &four, 4), numbers[q][n] = (uint8_t)(16 * u + step), found[q] = n + 1;
        }
    }

    // From the scores of unit u of the block to its weights, and these to the matrix unit, line by line with their values, or to the lists of the core. In the order of
    // the values, because sums of floats depend on it.
    template <class F> void share_out(const int8_t *unit, int u, const uint8_t *values, F &&ahead) {
        const int16_t *const z = r.scores[0];
        const int enough = std::max(2, least_queries * QUERIES / TEAM);
        uint8_t *const w = r.weights[0];
#ifdef FAR_TIMES
        __asm__ volatile("ldr xzr, [%0]\n isb" : : "r"(z) : "memory");
        FAR_SPENT(WAITING);
#endif
        for (int place = 0; place < 16; place++) {
            const int step = swap(place);
            int8x16x4_t low;
            times<4>([&](auto s) FAR_IN { low.val[s] = vdupq_n_s8(127); });
            ahead();
            {
                const uint8x16x4_t table = {{vld1q_u8(values), vld1q_u8(values + 16), vld1q_u8(values + 32), vld1q_u8(values + 48)}};
                times<G>([&](auto g) FAR_IN {
                    const int16x8_t a[2] = {vld1q_s16(ref + 16 * g), vld1q_s16(ref + 16 * g + 8)}, b[2] = {vld1q_s16(factor + 16 * g), vld1q_s16(factor + 16 * g + 8)};
                    times<4>([&](auto s) FAR_IN {
                        const int8x16_t y = steps(z + score(WIDE, 4 * step + s) + 16 * g, a, b);
                        low.val[s] = vminq_s8(low.val[s], y);
                        vst1q_u8(w + TEAM * s + 16 * g, vqtbl4q_u8(table, vreinterpretq_u8_s8(y)));      // 0 for an index that is not in the table, on either side
                    });
                });
            }
            if (__builtin_expect(vminvq_s8(vminq_s8(vminq_s8(low.val[0], low.val[1]), vminq_s8(low.val[2], low.val[3]))) < LIMIT - FREE, 0)) FAR_SPENT(WEIGHING), exceptions(unit, step, low), FAR_SPENT(RARE);
            FAR_SPENT(WEIGHING);
            uint8x16_t some[G], count = vdupq_n_u8(0);
            times<G>([&](auto g) FAR_IN {
                uint8x16_t x[4];
                times<4>([&](auto s) FAR_IN { x[s] = vld1q_u8(w + TEAM * s + 16 * g); });
                const uint8x16_t a = vaddq_u8(x[0], x[1]), b = vaddq_u8(x[2], x[3]), any = vorrq_u8(a, b);
                some[g] = vtstq_u8(any, any), count = vsubq_u8(count, some[g]);
                vst1q_u16(total + 16 * g, vaddq_u16(vld1q_u16(total + 16 * g), vaddl_u8(vget_low_u8(a), vget_low_u8(b))));
                vst1q_u16(total + 16 * g + 8, vaddq_u16(vld1q_u16(total + 16 * g + 8), vaddl_high_u8(a, b)));
            });
            const int queries = vaddvq_u8(count);
            FAR_SPENT(TOTALS);
            if (!queries) continue;
            FAR_COUNT(on_unit += queries >= enough), FAR_COUNT(left += queries < enough);
            if (queries < enough) {
                uint64_t who = 0;
                times<G>([&](auto g) FAR_IN { who |= (uint64_t)bits(some[g]) << 16 * g; });
                leave(who, u, step), FAR_SPENT(LISTS);
                continue;
            }
            to_unit(unit, u, step, place), FAR_SPENT(VALUES);
            if (left >= most_left || lines > LINES - 8) hand_over();
        }
    }
    // Puts a step into the product, as far as its sums allow.
    FAR_AI void to_unit(const int8_t *unit, int u, int step, int place) {
        Pack &p = r.pack[packs];
        uint8_t *const w = r.weights[0];
        int at[5] = {lines};                                                      // a slot without a weight for any query gets the place of the next one, which is written after it
        uint8x16_t has[4];
        times<4>([&](auto s) FAR_IN { has[s] = vld1q_u8(w + TEAM * s); times<G>([&](auto g) FAR_IN { if (g) has[s] = vorrq_u8(has[s], vld1q_u8(w + TEAM * s + 16 * g)); }); });
        const uint32x4_t of_slot = vreinterpretq_u32_u8(vpmaxq_u8(vpmaxq_u8(has[0], has[1]), vpmaxq_u8(has[2], has[3])));
        const unsigned slots = vaddvq_u32(vandq_u32(vtstq_u32(of_slot, of_slot), (uint32x4_t){1, 2, 4, 8}));
        for (int s = 0; s < 4; s++) at[s + 1] = at[s] + (int)(slots >> s & 1);
        int8x16_t least = vdupq_n_s8(0), most = least;
        for (int half = 0; half < 2; half++) {
            const int8_t *const v = unit + HALF + 4096 * half + 64 * place;
            int8_t *const o[4] = {p.values[half][at[0]], p.values[half][at[1]], p.values[half][at[2]], p.values[half][at[3]]};
            times<4>([&](auto j) FAR_IN {                                         // 16 dimensions
                int8x16_t x[4];
                times<4>([&](auto i) FAR_IN { x[i] = vld1q_s8(v + 1024 * j + 16 * i); });
                least = vminq_s8(least, vminq_s8(vminq_s8(x[0], x[1]), vminq_s8(x[2], x[3]))), most = vmaxq_s8(most, vmaxq_s8(vmaxq_s8(x[0], x[1]), vmaxq_s8(x[2], x[3])));
                const int8x16_t a = vuzp1q_s8(x[0], x[1]), b = vuzp1q_s8(x[2], x[3]), c = vuzp2q_s8(x[0], x[1]), d = vuzp2q_s8(x[2], x[3]);
                vst1q_s8(o[0] + 16 * j, vuzp1q_s8(a, b)), vst1q_s8(o[1] + 16 * j, vuzp1q_s8(c, d)), vst1q_s8(o[2] + 16 * j, vuzp2q_s8(a, b)), vst1q_s8(o[3] + 16 * j, vuzp2q_s8(c, d));
            });
        }
        // The sums are those of numbers up to 127 times up to 128, so half of each bound fits for as many slots as there can be before the check.
        const int largest = std::max(-(int)vminvq_s8(least), (int)vmaxvq_s8(most));
        const uint8x16_t half = vdupq_n_u8((uint8_t)((largest + 1) / 2));
        const uint16x8_t limit = vdupq_n_u16(MOST);
        uint8x16_t over[G], any = vdupq_n_u8(0);
        times<G>([&](auto g) FAR_IN {
            const uint8x16_t a = vaddq_u8(vld1q_u8(w + 16 * g), vld1q_u8(w + TEAM + 16 * g)), b = vaddq_u8(vld1q_u8(w + 2 * TEAM + 16 * g), vld1q_u8(w + 3 * TEAM + 16 * g));
            const uint16x8_t was[2] = {vld1q_u16(bound + 16 * g), vld1q_u16(bound + 16 * g + 8)};
            const uint16x8_t x = vmlal_u8(vmlal_u8(was[0], vget_low_u8(a), vget_low_u8(half)), vget_low_u8(b), vget_low_u8(half)), y = vmlal_high_u8(vmlal_high_u8(was[1], a, half), b, half);
            const uint16x8_t i = vcgtq_u16(x, limit), j = vcgtq_u16(y, limit);
            over[g] = vuzp1q_u8(vreinterpretq_u8_u16(i), vreinterpretq_u8_u16(j)), any = vorrq_u8(any, over[g]);
            vst1q_u16(bound + 16 * g, vbslq_u16(i, was[0], x)), vst1q_u16(bound + 16 * g + 8, vbslq_u16(j, was[1], y));
        });
        if (vmaxvq_u8(any)) {                                                     // too much for some queries: the core gets their weights for this step
            uint64_t who = 0;
            times<G>([&](auto g) FAR_IN { who |= (uint64_t)bits(over[g]) << 16 * g; });
            const int n = __builtin_popcountll(who);
            FAR_COUNT(taken_out += n), left += n, leave(who, u, step);
            times<G>([&](auto g) FAR_IN { times<4>([&](auto s) FAR_IN { vst1q_u8(w + TEAM * s + 16 * g, vbicq_u8(vld1q_u8(w + TEAM * s + 16 * g), over[g])); }); });
        }
        times<4>([&](auto s) FAR_IN { times<G>([&](auto g) FAR_IN { vst1q_u8(p.weights[at[s]] + 16 * g, vld1q_u8(w + TEAM * s + 16 * g)); }); });
        lines = at[4];
    }

    // Hands the product over that has been put together, and begins the next one.
    __attribute__((noinline)) void hand_over() {
        if (!lines) return;
        FAR_COUNT(packs++);
        Pack &p = r.pack[packs];
        for (; lines % (WIDE ? 2 : 4); lines++) memset(p.weights[lines], 0, QUERIES);
        int16_t (*const z)[2][TEAM / 2][64] = r.sums[packs];
        if (WIDE) {
            for (int half = 0; half < 2; half++) for (int odd = 0; odd < 2; odd++) apple::product(z[half][odd][0], 1, lines, p.values[half][0], (const int8_t *)p.weights[0], odd);
        } else {
            for (int l = 0; l < lines; l += 2) times<G>([&](auto g) FAR_IN {
                const uint8x16_t a = vld1q_u8(p.weights[l] + 16 * g), b = vld1q_u8(p.weights[l + 1] + 16 * g);
                vst1q_u8(p.pairs[l / 2] + 32 * g, vzip1q_u8(a, b)), vst1q_u8(p.pairs[l / 2] + 32 * g + 16, vzip2q_u8(a, b));
            });
            for (int half = 0; half < 2; half++) apple::product_of_pairs(z[half][0][0], lines, p.values[half][0], (const int8_t *)p.pairs[0]);
        }
        lines = left = 0, memset(bound, 0, sizeof bound), FAR_SPENT(GIVING);
        if (++packs == PACKS) take_in();
    }
    // Adds the sums that the unit has made to those of 32 bits. This also waits for the unit, so that the memory of its products can be written again.
    void take_in() {
        const int begin = WIDE ? from / 2 : from, end = WIDE ? (to + 1) / 2 : to;
        static_assert(PACKS == 2, "");
        if (packs) for (int half = 0; half < 2; half++) for (int odd = 0; odd <= WIDE; odd++) {
            const int16_t *const a = r.sums[0][half][odd][0], *const b = r.sums[1][half][odd][0];
            int32_t *const o = S.own[group][half][odd][0];
            if (packs == 2) for (int i = 64 * begin; i < 64 * end; i += 16) times<2>([&](auto j) FAR_IN {
                const int16x8_t x = vld1q_s16(a + i + 8 * j), y = vld1q_s16(b + i + 8 * j);
                int32_t *const to = o + i + 8 * j;
                vst1q_s32(to, vaddq_s32(vld1q_s32(to), vaddl_s16(vget_low_s16(x), vget_low_s16(y)))), vst1q_s32(to + 4, vaddq_s32(vld1q_s32(to + 4), vaddl_high_s16(x, y)));
            });
            else for (int i = 64 * begin; i < 64 * end; i += 16) times<2>([&](auto j) FAR_IN {
                const int16x8_t x = vld1q_s16(a + i + 8 * j);
                int32_t *const to = o + i + 8 * j;
                vst1q_s32(to, vaddw_s16(vld1q_s32(to), vget_low_s16(x))), vst1q_s32(to + 4, vaddw_high_s16(vld1q_s32(to + 4), x));
            });
        }
        packs = 0, FAR_SPENT(TAKING);
    }

    // The units one after the other. A load of the core waits for all stores of the matrix unit that are under way, so there is nothing to gain from work of the core
    // between the products: while the unit works for this thread, it is the other threads that share it who use their cores. first: the keys have to be turned.
    template <class F> void run(const int8_t *const *at, const uint8_t (*table)[SLOTS], const int *phase, bool first, F &&ahead) {
        FAR_COUNT(blocks[G]++), FAR_SPENT(OUTSIDE);
        apple::begin();
        for (int u = 0; u < BLOCK; u++) {
            if (first) turned(at[u], r.keys[u], r.length[u]), FAR_SPENT(TURNING);
            ask(at[u], u), FAR_SPENT(ASKING);
            share_out(at[u], u, table[phase[u] & 15], ahead);
        }
        hand_over(), take_in();
        apple::end();
        for (int q = from; q < to; q++) S.n[TEAM * group + q][0] += total[q];
        int32_t places[16 * BLOCK + 1];
        for (int u = 0; u < BLOCK; u++) for (int k = 0; k < 16; k++) places[16 * u + k] = (int32_t)(at[u] - at[0]) + 64 * swap(k);
        places[16 * BLOCK] = 0;
        for (int d = 0; d < HD; d += DIMS) for (int q = from; q < to; q++) if (found[q]) {
            const int i = TEAM * group + q;
            add(R.steps[i], found[q], R.weights[i].of[0], places, at[0] + HALF + d / 16 * 1024, S.acc + (size_t)i * HD + d);
        }
        FAR_SPENT(ADDING);
    }
};

// As plain::block(), with the queries [from, to) of S and memory W, R of this thread.
static void block(Work &W, Work &S, plain::Room &R, int from, int to, const int *phase) {
    Room &room = Room::own();
    const int first = from / TEAM, last = (to - 1) / TEAM;
    Ahead ahead(W, BLOCK * 16 * (last - first + 1));
    for (int g = first; g <= last; g++) {
        const int a = std::max(from, TEAM * g) - TEAM * g, b = std::min(to, TEAM * (g + 1)) - TEAM * g, all = S.nq - TEAM * g;
        if (all > 32) Kernel<4>(S, room, R, g, a, b).run(W.at, W.table, phase, g == first, ahead);
        else if (all > 16) Kernel<2>(S, room, R, g, a, b).run(W.at, W.table, phase, g == first, ahead);
        else Kernel<1>(S, room, R, g, a, b).run(W.at, W.table, phase, g == first, ahead);
    }
}
// The unit's sums of query i go to where those of the core are.
static void gather(Work &S, int i) {
    const int group = i / TEAM, q = i % TEAM;
    const bool wide = S.nq - TEAM * group > 32;
    for (int half = 0; half < 2; half++) {
        int32_t *const x = own_sums(S, group, wide, half, q), *const o = S.acc + (size_t)i * HD + 64 * half;
        for (int d = 0; d < 32; d += 4) {
            const int32x4_t even = vld1q_s32(x + d), odd = vld1q_s32(x + 32 + d);
            vst1q_s32(o + 2 * d, vaddq_s32(vld1q_s32(o + 2 * d), vzip1q_s32(even, odd))), vst1q_s32(o + 2 * d + 4, vaddq_s32(vld1q_s32(o + 2 * d + 4), vzip2q_s32(even, odd)));
        }
        memset(x, 0, 64 * sizeof(int32_t));
    }
}
}}}
