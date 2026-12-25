// The search of sample.h with its products on Apple's matrix unit (apple_unit.h). Included by sample_plain.h.
//
// One instruction of the unit multiplies the bytes of 32 queries and 32 slots each by each, 16 times what an SDOT does, but its sums have only 16 bits, and scores
// can leave them. So the two kinds of products of a score, with the bytes of a key as they are and moved up, get a sum of their own, and the core adds the two and
// stops at the ends of 16 bits. A sum can still leave them. That is seen afterwards: by the inequality of Cauchy and Schwarz no sum is larger than some B, a sum
// that leaves 16 bits comes back from the other side, so it is found beyond 65,535 - B there. The core works out a cell with such a number, of 32 queries and 64
// slots, once more. With real keys and queries B is above 32,767 in four cells of five, but only four of a thousand have such a number.
//
// The core waits for its own results only: while the unit works on a cell, the slots that the one before takes are noted down.
#pragma once

namespace far_ { namespace plain {
struct OnUnit {                                                                   // memory of a thread
    alignas(128) int8_t queries[MAX_Q / 64][2][64][64];                           // [kind][byte of a key]: that byte of 64 queries side by side, of the first 32 at the even places
    int8_t keys[2][2][64][SLOTS];                                                 // [kind][byte]: the same of the 64 slots, for two units in turn
    int16_t sums[2][2][32][SLOTS];                                                // [kind][query][slot], for two cells in turn
    int16_t numbers[2][16][SLOTS];                                                // of the slots, by shift, for two units in turn
    uint32_t query[MAX_Q / 32][2], key[2][2];                                     // the largest sum of squares of a query of a cell, or of a slot of a unit, for each kind
    Asker asker[MAX_Q];
    Turned turned;
    Found found[32 * SLOTS / PART];
};
// The sums of squares of 16 queries.
static void squares_of(const int8_t (*q)[64], uint32_t *to) {
    int32x4_t sum[4];
    times<4>([&](auto j) FAR_IN { sum[j] = vdupq_n_s32(0); });
    for (int step = 0; step < 16; step++) times<4>([&](auto j) FAR_IN { const int8x16_t x = vld1q_s8(q[step] + 16 * j); sum[j] = vdotq_s32(sum[j], x, x); });
    times<4>([&](auto j) FAR_IN { vst1q_u32(to + 4 * j, vreinterpretq_u32_s32(sum[j])); });
}
// Queries [from, from + n) of A, n up to 64, in columns.
static void columns_of(const Asked &A, int from, int n, int8_t (*to)[64][64]) {
    for (int kind = 0; kind < 2; kind++) for (int step = 0; step < 16; step++) {
        int8x16x4_t x[4] = {};
        times<4>([&](auto g) FAR_IN { if (16 * g < n) x[g] = vld4q_s8(A.q[from / 16 + g][kind][step]); });
        times<4>([&](auto j) FAR_IN {
            int8_t *const line = to[kind][4 * step + j];
            vst1q_s8(line, vzip1q_s8(x[0].val[j], x[2].val[j])), vst1q_s8(line + 16, vzip2q_s8(x[0].val[j], x[2].val[j]));
            vst1q_s8(line + 32, vzip1q_s8(x[1].val[j], x[3].val[j])), vst1q_s8(line + 48, vzip2q_s8(x[1].val[j], x[3].val[j]));
        });
    }
}
// The upper halves of the keys of a unit in columns, for both kinds, and the largest sum of squares of a slot.
static __attribute__((noinline)) void columns_of(const uint8_t *lines, int8_t (*to)[64][SLOTS], uint32_t *largest) {
    const int8_t *const from = (const int8_t *)lines;
    int32x4_t most[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
    for (int s = 0; s < SLOTS; s += 4) {
        int32x4_t sum[2][4];
        times<4>([&](auto i) FAR_IN {
            int32x4_t a = vdupq_n_s32(0), b = a;
            times<4>([&](auto j) FAR_IN { const int8x16_t x = vld1q_s8(from + 64 * (s + i) + 16 * j), y = moved(x); a = vdotq_s32(a, x, x), b = vdotq_s32(b, y, y); });
            sum[0][i] = a, sum[1][i] = b;
        });
        times<2>([&](auto kind) FAR_IN { most[kind] = vmaxq_s32(most[kind], vpaddq_s32(vpaddq_s32(sum[kind][0], sum[kind][1]), vpaddq_s32(sum[kind][2], sum[kind][3]))); });
    }
    times<2>([&](auto kind) FAR_IN { largest[kind] = (uint32_t)vmaxvq_s32(most[kind]); });
    for (int part = 0; part < 64; part += 16) {
        const int8_t *at[SLOTS];
        for (int s = 0; s < SLOTS; s++) at[s] = from + 64 * s + part;
        apple::turn(at, to[0][part]);
    }
    for (int i = 0; i < 64 * SLOTS; i += 16) vst1q_s8(to[1][0] + i, moved(vld1q_s8(to[0][0] + i)));
}
// Notes down the slots that n queries of a cell take, the first one with the number `who`, in a unit at `at`. False if a number is beyond limit: then nothing is noted.
static __attribute__((noinline)) bool note_cell(const Look &m, Desk &D, const int16_t (*sums)[32][SLOTS], const int16_t (*numbers)[SLOTS], int at, int who, const Asker *asker, int n, int limit) {
    static const uint8_t powers[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t bit = vld1q_u8(powers);
    int16x8_t least[4];
    times<4>([&](auto g) FAR_IN { least[g] = vdupq_n_s16(0); });
    uint64_t bits[32];                                                            // of the queries that take a slot, one for each slot
    int query[32], some = 0;
    for (int i = 0; i < n; i++) {
        const int16_t *const a = sums[0][i], *const b = sums[1][i], *const number = numbers[asker[i].shift];
        const int16x8_t lot = vdupq_n_s16((int16_t)asker[i].lot);
        uint8x16_t over[4];
        times<4>([&](auto g) FAR_IN {
            const int16x8_t x0 = vld1q_s16(a + 16 * g), x1 = vld1q_s16(a + 16 * g + 8), y0 = vld1q_s16(b + 16 * g), y1 = vld1q_s16(b + 16 * g + 8);
            const uint16x8_t t0 = vcgtq_s16(vqaddq_s16(vqaddq_s16(x0, y0), vld1q_s16(number + 16 * g)), lot), t1 = vcgtq_s16(vqaddq_s16(vqaddq_s16(x1, y1), vld1q_s16(number + 16 * g + 8)), lot);
            over[g] = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(t0), vreinterpretq_u8_u16(t1)), bit);
            least[g] = vminq_s16(least[g], vminq_s16(vminq_s16(x0, y0), vminq_s16(x1, y1)));
        });
        const uint8x16_t all = vpaddq_u8(vpaddq_u8(over[0], over[1]), vpaddq_u8(over[2], over[3]));
        bits[some] = vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(all, all)), 0), query[some] = i, some += bits[some] != 0;      // no branch, nobody could foretell it
    }
    if (vminvq_s16(vminq_s16(vminq_s16(least[0], least[1]), vminq_s16(least[2], least[3]))) < -limit) return false;      // may be a large sum, whose slot would be missed
    int many = D.many, largest = 0;
    for (int k = 0; k < some; k++) for (uint64_t left = bits[k]; left; left &= left - 1) {
        const int s = __builtin_ctzll(left), i = query[k], x = sums[0][i][s], y = sums[1][i][s], whole = x + y >= asker[i].lot, line = at + 64 * s;
        const auto ask = [&](int part) FAR_IN { _mm_prefetch((const char *)m.base + line + part * LINES, _MM_HINT_T0); };
        ask(2), ask(whole ? 1 : 2), ask(whole ? 3 : 2);
        largest = std::max(largest, std::max(x, y));
        D.who[many] = (uint16_t)((who + i) | whole * WHOLE), D.where[many++] = line;
    }
    if (largest > limit) return false;                                            // may be a small sum, whose slot is not taken
    D.many = many;
    return true;
}
// As look_cells(): that is what it calls where there is such a unit.
template <class Stop> static void look_on_unit(Look &m, Desk &D, Stop &&stop) {
    enum { AHEAD = 4 };                                                            // units between the one in hand and the one that is asked for
    static thread_local std::unique_ptr<OnUnit> room(new OnUnit);
    OnUnit &R = *room;
    const Asked &A = *m.of;
    const Numbers &N = numbers();
    unsigned shifts = 1;
    int some = 0;
    for (int i = m.from; i < m.to; i++) {
        const int b = i / 32, place = place_of(i % 32);
        if (A.lot[b][place] == 32767) break;                                       // nobody, and nobody behind it
        R.asker[some++] = {&A.q[i / 16][0][0][4 * (i % 16)], A.lot[b][place], A.shift[b][place], -A.lift[i]}, shifts |= 1u << A.shift[b][place];
    }
    const int cells = (some + 31) / 32, first = m.first + m.block * BLOCK, units = (m.blocks - m.block) * BLOCK;
    if (!cells) { m.block = m.blocks; return; }
    memset(R.query, 0, sizeof R.query);
    for (int i = 0; i < some; i += 16) for (int kind = 0; kind < 2; kind++) {
        uint32_t x[16];
        squares_of(A.q[(m.from + i) / 16][kind], x);
        for (int j = 0; j < std::min(16, some - i); j++) R.query[i / 32][kind] = std::max(R.query[i / 32][kind], x[j]);
    }
    for (int i = 0; i < some; i += 64) columns_of(A, m.from + i, some - i, R.queries[i / 64]);
    const auto prepare = [&](int u) {
        columns_of(m.base + (size_t)(first + u) * UNIT, R.keys[u % 2], R.key[u % 2]);
        const int16_t *const number = N.of + Numbers::start(m.head, first + u);
        for (unsigned more = shifts; more; more &= more - 1) {
            const int by = __builtin_ctz(more);
            for (int s = 0; s < SLOTS; s++) R.numbers[u % 2][by][s] = (int16_t)(number[s] >> by);
        }
    };
    int before = 0;                                                                // slots that were noted down in the units before
    const auto settle = [&](int u, int c, int turn) {
        const int at = (first + u) * UNIT, who = m.from + 32 * c, n = std::min(32, some - 32 * c);
        const Asker *const asker = R.asker + 32 * c;
        const double square = std::max((double)R.query[c][0] * R.key[u % 2][0], (double)R.query[c][1] * R.key[u % 2][1]);
        const int limit = 65535 - 2 - (int)sqrt(square) - apple::strict;
        if (D.many > TAKEN - 32 * SLOTS) add_up(m, D, D.many), before = 0;
        if (limit < 0 || !note_cell(m, D, R.sums[turn], R.numbers[u % 2], at, who, asker, n, limit)) {
            const int16_t *number[16];
            for (int by = 0; by < 16; by++) number[by] = R.numbers[u % 2][by];
            turn_keys(m.base + at, R.turned);
            Found *end = R.found;
            for (int i = 0; i < n; i += ROWS) end = some_rows<ROWS>(std::min((int)ROWS, n - i), end, R.turned, number, at, who + i, asker + i);
            for (const Found *f = R.found; f < end; f++) note(m, D, *f);
        }
        if (c == cells - 1) add_up(m, D, before), before = D.many;
    };
    apple::begin(), apple::may_leave = true;
    prepare(0);
    int made = 0, was_u = 0, was_c = 0;                                            // cells that the unit has got, and the last one of them
    for (int u = 0; u < units; u++) {
        const char *const soon = (const char *)m.base + (size_t)(first + std::min(u + AHEAD, units - 1)) * UNIT;
        for (int c = 0; c < cells; c++, made++) {
            apple::product(R.sums[made % 2][0][0], 2, 64, R.keys[u % 2][0][0], R.queries[c / 2][0][0], c % 2);
            for (int l = 64 * c / cells; l < 64 * (c + 1) / cells; l += TOGETHER) _mm_prefetch(soon + 64 * l, _MM_HINT_T1);
            if (made) settle(was_u, was_c, ~made & 1);
            if (!c && u + 1 < units) prepare(u + 1);                              // in place of the last unit, whose last sums have just been read
            was_u = u, was_c = c;
        }
        if ((u + 1) % BLOCK == 0) { m.block++; if (stop(m)) break; }
    }
    settle(was_u, was_c, ~made & 1);
    add_up(m, D, D.many);
    apple::may_leave = false, apple::end();
}
}}
