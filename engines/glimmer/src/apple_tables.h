// Weights from tables (BOOK and the trellis codes) times many positions on Apple's matrix unit. They are bytes from -127 to 127, so in 16 bits a sum would hold two of them: the unit
// adds up in 32 bits here (product_wide in apple_unit.h). That takes it twice as long as weights of 4 bits do in apple.h, but still only a third of the time that the vector units of a core
// need for them. Bit for bit the same results. Included by sweep.h.
//
// Two threads keep a unit busy: while it works for one, the other adds up sums and looks weights up. It has no time for a third one, whose own vector units would be idle meanwhile. So every
// unit has two seats in a stage of the pass (free_pass.h), and the threads that come later multiply by themselves (wide.h). They need three times as long for a lot, which the stages even out.
#pragma once
#if APPLE_UNIT
#include "system.h"

namespace apple {
static int seats = 2;                                                             // of a unit
static thread_local bool seated = false;                                         // this thread has one: its calls of sweep() take the unit for weights from tables
struct Seats {
    std::atomic<uint64_t> taken[16] = {};                                         // by the threads of a group of cores: the stage << 8 | how many
    bool take(uint64_t stage) {
        std::atomic<uint64_t> &x = taken[system_::group_of_cores() % 16];
        for (uint64_t v = x.load(std::memory_order_relaxed);;) {
            const uint64_t n = v >> 8 == stage ? v & 255 : 0;
            if (v >> 8 > stage || n >= (uint64_t)seats) return false;             // a late thread, whose stage is over, needs none
            if (x.compare_exchange_weak(v, stage << 8 | (n + 1), std::memory_order_relaxed)) return true;
        }
    }
};
// This thread has a seat as long as this lives, if one was free. tables: the stage has such weights.
struct Seat {
    Seat(Seats &all, bool tables, int positions, uint64_t stage) { seated = tables && positions >= from && there() && wide_right() && all.take(stage); }
    Seat(const Seat &) = delete;
    ~Seat() { seated = false; }
};

enum { PARTS = 16 };                                                              // of the work on the weights of two double blocks: a quarter of the inputs for a quarter of the outputs
// The weights of a group for the 64 outputs of two double blocks that lie side by side, by inputs: [256][64]. Outputs o, 32 + o, 16 + o and 48 + o lie together, because then the unit puts the
// sums in their order. q: the blocks; the second one may be missing. above: what goes from one quarter of the inputs to the next, for these outputs.
template <int CODE> static __attribute__((noinline)) void open_tables(const direct::Book *tables, const uint8_t *const *q, size_t gap, int part, direct::Above *above, int8_t (*to)[WIDTH]) {
    const direct::Own own = *tables;
    const int8x16_t mask = direct::symbols_mask<CODE>();
    const int column = part / 4, quarter = part % 4;
    direct::Above before[2] = {quarter ? above[0] : direct::Above(), quarter ? above[1] : direct::Above()};
    const uint8_t *w[2] = {q[0] + 64 * quarter + 16 * column, q[1] ? q[1] + 64 * quarter + 16 * column : 0};
    int8_t *out = to[64 * quarter] + 16 * column;
    for (int j = 0; j < 4; j++) {
        int8x16_t rest[2];
        four([&](auto r) __attribute__((always_inline)) {
            int8x16_t l[2] = {}, h[2] = {};
            direct::apart<CODE, r.value>(w[0] + r.value * gap, mask, &own, rest[0], before[0], l[0], h[0]);
            if (w[1]) direct::apart<CODE, r.value>(w[1] + r.value * gap, mask, &own, rest[1], before[1], l[1], h[1]);
            const auto two = [](int8x16_t x) __attribute__((always_inline)) { return vreinterpretq_s16_s8(x); };
            const auto put = [&](int i, int16x8_t x) __attribute__((always_inline)) { vst1q_s8(out + WIDTH * i, vreinterpretq_s8_s16(x)); };
            const int16x8_t a = two(vtrn1q_s8(l[0], l[1])), b = two(vtrn2q_s8(l[0], l[1])), c = two(vtrn1q_s8(h[0], h[1])), d = two(vtrn2q_s8(h[0], h[1]));
            put(0, vtrn1q_s16(a, c)), put(1, vtrn1q_s16(b, d)), put(2, vtrn2q_s16(a, c)), put(3, vtrn2q_s16(b, d));
            out += 4 * WIDTH;
        });
        for (auto &x : w) if (x) x += direct::rows_at_once(CODE) * gap;
    }
    above[0] = before[0], above[1] = before[1];
}

// The product of a group for a double block at up to 32 positions.
struct WideProduct {
    int rows;
    const float *f, *d;                                                           // scales of the positions, and of the outputs
    float *to;                                                                    // [position][128], the running sums
    alignas(128) int32_t z[32][32];
};
AI void add(const WideProduct &p, int m) {                                       // as add_row() in sweep.h
    const float32x4_t scale = vdupq_n_f32(p.f[m]);
    float *const to = p.to + 128 * m;
    for (int i = 0; i < 32; i += 4) vst1q_f32(to + i, vfmaq_f32(vld1q_f32(to + i), vcvtq_f32_s32(vld1q_s32(p.z[m] + i)), vmulq_f32(vld1q_f32(p.d + i), scale)));
}

// As sweep() in sweep.h, for any number of positions. The order of the work is that of rows() in apple.h.
template <int CODE> static void table_rows(const Weights &w, long first, long strips, const Acts &A, int M, float *y, long ldy) {
    if (!room) room = new (aligned_alloc(4096, (sizeof(Room) + 4095) / 4096 * 4096)) Room;
    struct Products { WideProduct of[2]; };                                       // the present one and the one before
    static thread_local Products *const products = new (aligned_alloc(4096, (sizeof(Products) + 4095) / 4096 * 4096)) Products;
    Room &R = *room;
    Inputs &in = R.inputs;
    if (!same || in.of != A.q || in.M != M || in.groups != A.groups) in.take(A, M);
    const direct::Book book = direct::book_of<CODE>();
    const int kb = A.groups, tiles = (M + 31) / 32;                               // tiles: of 32 positions
    const size_t step = block_step(CODE, w);
    const uint8_t *side = w.side + w.at[first / SET];
    begin();
    for (long strip = 0; strip < strips; strip += SET) {
        const int deep = (int)std::min(strips - strip, (long)SET) / 2, halves = (deep + 1) / 2, pairs = kb * halves;
        const uint8_t *const q = w.q + (size_t)(first + strip) / SET * DEEP * kb * step;
        const auto place = [&](int i) { return q + (size_t)(i / halves * deep + i % halves * 2) * step; };              // of the pair i of double blocks
        const auto both = [&](int i) { return 2 * (i % halves) + 1 < deep; };
        direct::Above above[4][2];
        const auto open_part = [&](int i, int part) { const uint8_t *const from[2] = {place(i), both(i) ? place(i) + step : 0}; open_tables<CODE>(&book, from, w.gap, part, above[part / 4], R.w[i % 3]); };
        memset(R.total, 0, sizeof R.total[0] * M);
        for (int part = 0; part < PARTS; part++) open_part(0, part);
        int made = 0;                                                             // products
        const auto sums = [&](int n) { const WideProduct &p = products->of[n % 2]; for (int m = 0; m < p.rows; m++) add(p, m); };
        for (int i = 0; i < pairs; i++) {
            const int b = i / halves, h = i % halves, blocks = 1 + both(i), all = tiles * blocks;
            for (int d = 0; d < blocks; d++, side += side_bytes(CODE, side)) {
                const Side m = side_record<CODE, false>(side);
                const float *const from = (const float *)&m;                      // d0, o0, d1, o1
                memcpy(&R.scales[i % 2][0][32 * d], from, 64), memcpy(&R.scales[i % 2][0][32 * d + 16], from + 32, 64);
            }
            int line[2] = {};
            for (int n = 0; n < all; n++, made++) {
                const int u = n / blocks, d = n % blocks;
                WideProduct &now = products->of[made % 2];
                now.rows = std::min(32, M - 32 * u), now.f = A.f + Inputs::place(A, 32 * u, b) * 64, now.d = R.scales[i % 2][0] + 32 * d, now.to = R.total[32 * u] + WIDTH * h + 32 * d;
                product_wide(now.z[0], 256, R.w[i % 3][0], in.line(32 * u, b), d, u % 2);
                if (made) sums(made - 1);
                for (int part = PARTS * n / all; part < PARTS * (n + 1) / all; part++) {
                    for (int k = 0; k < 2; k++) direct::ask<CODE, PARTS>({place(i + 2) + k * step, 0, direct::lines(CODE)}, w.gap, part + 1, line[k]);
                    if (i + 1 < pairs) open_part(i + 1, part);
                }
            }
        }
        sums(made - 1);
        for (int m = 0; m < M; m++) memcpy(y + m * ldy + 16 * strip, R.total[m], sizeof(float) * 32 * deep);
    }
    end();
}
}
#else
namespace apple {
struct Seats {};
struct Seat { Seat(Seats &, bool, int, uint64_t) {} };
}
#endif
