// PACKED weights times many positions on Apple's matrix unit (apple_unit.h): the weights of 32 outputs for an input times that input at 32 positions in
// one instruction. The sum over a group of 256 inputs can need 19 bits, but hardly ever does: by the inequality of Cauchy and Schwarz its square is at most
// the sum of the squares of the weights times that of the inputs, and both are known before. The same holds for every sum on the way there. Where that bound
// is too large, the group is taken in 2, 4 or 8 pieces; with 8 of 32 inputs each nothing can leave 16 bits (8 * 127 * 32). For this the weights are code - 8,
// from -8 to 7, and 8 times the sum of the inputs is added at the end. So the sums are the whole numbers of the other kernels, and all results are theirs bit
// for bit. Included by sweep.h.
#pragma once
#include "apple_unit.h"
#if APPLE_UNIT
namespace apple {
enum { DEEP = SET / 2, WIDTH = 64, PIECES = 8, MIDDLE = 8 };                      // double blocks of a set; outputs, or positions, that lie side by side; pieces of a group at most; the code that counts as 0

// The activations of a call with inputs and positions changed over: q [position / 64][group][input][64], of 64 positions the first 32 at the even places.
// most: for every 32 positions and group the largest sum of squares that one position has over the whole group, over a half and over a quarter of it.
struct Inputs {
    std::unique_ptr<int8_t[], void (*)(void *)> q{nullptr, free};
    size_t room = 0;
    std::vector<std::array<uint32_t, 3>> most;
    const int8_t *of = 0;                                                         // the activations that are here
    int M = 0, groups = 0;

    static size_t place(const Acts &A, int m, int b) { return (size_t)(m / 32) * (A.pitch ? A.pitch : A.groups) + b; }       // of 32 positions in A.q and A.f
    const int8_t *line(int m, int b) const { return q.get() + (size_t)(m / WIDTH * groups + b) * 256 * WIDTH; }
    void take(const Acts &A, int M_) {
        M = M_, groups = A.groups, of = A.q;
        const size_t bytes = (size_t)((M + WIDTH - 1) / WIDTH) * groups * 256 * WIDTH;
        if (bytes > room) q.reset((int8_t *)aligned_alloc(4096, room = (bytes + 4095) / 4096 * 4096));
        most.assign((size_t)((M + 31) / 32) * groups, {});
        for (int first = 0; first < M; first += WIDTH) for (int b = 0; b < groups; b++) {
            for (int k = 0; k < 256; k += 16) {                                   // 16 inputs at a time
                const int8_t *from[WIDTH];
                for (int r = 0; r < WIDTH; r++) from[r] = first + r < M ? A.q + place(A, first + r, b) * 8192 + 4096 * (r / 16 % 2) + 1024 * (k / 64) + 64 * (r % 16) + k % 64 : 0;
                turn(from, (int8_t *)line(first, b) + (size_t)k * WIDTH);
            }
            for (int m = first; m < std::min(M, first + WIDTH); m++) {
                uint32_t quarter[4];
                const int8_t *const from = A.q + place(A, m, b) * 8192 + 4096 * (m / 16 % 2) + 64 * (m % 16);
                for (int i = 0; i < 4; i++) {
                    int32x4_t sum = vdupq_n_s32(0);
                    for (int j = 0; j < 4; j++) { const int8x16_t x = vld1q_s8(from + 1024 * i + 16 * j); sum = vdotq_s32(sum, x, x); }
                    quarter[i] = (uint32_t)vaddvq_s32(sum);
                }
                auto &top = most[(size_t)(m / 32) * groups + b];
                const uint32_t low = quarter[0] + quarter[1], high = quarter[2] + quarter[3];
                top[0] = std::max(top[0], low + high), top[1] = std::max({top[1], low, high}), top[2] = std::max({top[2], quarter[0], quarter[1], quarter[2], quarter[3]});
            }
        }
    }
    // Into how many pieces a group has to be cut for weights with this sum of squares.
    int pieces(int m, int b, uint32_t length) const {
        const auto &top = most[(size_t)(m / 32) * groups + b];
        for (int i = 0; i < 3; i++) if ((uint64_t)top[i] * length <= (uint64_t)LARGEST_SUM * LARGEST_SUM) return 1 << i;
        return PIECES;
    }
};

// The upper halves of bytes of PACKED in memory, less MIDDLE.
AI int8x16_t upper(uint8x16_t x) { return vshrq_n_s8(vreinterpretq_s8_u8(veorq_u8(x, vdupq_n_u8(TURN ^ 128))), 4); }

// For Weights::length: of the outputs [64 half, 64 half + 64) of a set the largest sum of squares of code - 8 over the 256 inputs of a group, [set][group][half].
static void lengths(const Weights &w, long set, int deep, uint16_t *to) {         // deep: how many double blocks side by side the set has
    const uint8_t *q = w.q + (size_t)set * DEEP * w.groups * w.step;
    const int8x16_t middle = vdupq_n_s8(MIDDLE);
    to += set * w.groups * 2;
    for (int b = 0; b < w.groups; b++, to += 2) {
        to[0] = to[1] = 0;
        for (int d = 0; d < deep; d++, q += w.step) {
            int32x4_t sum[8];
            for (auto &x : sum) x = vdupq_n_s32(0);
            for (int r = 0; r < 64; r++) for (int j = 0; j < 4; j++) {
                const uint8x16_t x = vld1q_u8(q + r % 16 * w.gap + 64 * (r / 16) + 16 * j);
                const int8x16_t l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(x, vdupq_n_u8(15))), middle), h = upper(x);
                sum[j] = vdotq_s32(sum[j], l, l), sum[4 + j] = vdotq_s32(sum[4 + j], h, h);
            }
            for (const auto &x : sum) to[d / 2] = std::max(to[d / 2], (uint16_t)vmaxvq_s32(x));
        }
    }
}

enum { ROWS = 64 };                                                               // of weights for four inputs, in two double blocks

// Row r of the weights of a group for 64 outputs, two double blocks side by side: [4 inputs][64], less 8, of the outputs the first 32 at the even places. q: the first block; w.step further on is the second one, if there are both.
AI void open(const Weights &w, const uint8_t *q, bool both, unsigned r, int8_t (*to)[WIDTH]) {
    alignas(16) static constexpr struct Nothing { uint8_t of[64] = {}; constexpr Nothing() { for (auto &x : of) x = MIDDLE * 17 ^ TURN; } } nothing;      // weights of 0
    const uint8_t *const p = q + r % 16 * w.gap + 64 * (r / 16);
    const uint8x16x4_t x = vld4q_u8(p), y = vld4q_u8(both ? p + w.step : nothing.of);      // [input][output], outputs n in the lower half bytes, n + 16 in the upper ones
    const auto lower = [](uint8x16_t v) __attribute__((always_inline)) { return vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(15))), vdupq_n_s8(MIDDLE)); };
    four([&](auto i) __attribute__((always_inline)) {
        enum { I = decltype(i)::value };
        const uint8x16_t a = vzip1q_u8(x.val[I], y.val[I]), b = vzip2q_u8(x.val[I], y.val[I]);
        vst1q_s8(to[I], lower(a)), vst1q_s8(to[I] + 16, lower(b)), vst1q_s8(to[I] + 32, upper(a)), vst1q_s8(to[I] + 48, upper(b));
    });
}

// The product of a group for 64 outputs at up to 32 positions.
struct Product {
    int pieces, rows;
    const float *f, *d, *o;                                                       // scales of the positions and, 32 further, their sums of inputs; scales and offsets of the outputs
    float *to;                                                                    // [position][128], the running sums
    alignas(128) int16_t z[PIECES][32][2][32];
};
// Adds the sums of position m to the running ones, as add_row() in sweep.h.
AI void add(const Product &p, int m) {
    const float32x4_t scale = vdupq_n_f32(p.f[m]), sum = vdupq_n_f32(p.f[32 + m]);
    const int32x4_t start = vdupq_n_s32(MIDDLE * (int)p.f[32 + m]);
    const int16_t *const z = p.z[0][m][0];
    const float *const d = p.d, *const o = p.o;
    float *const to = p.to + 128 * m;
    const auto all = [&](auto pieces) __attribute__((always_inline)) {
        enum { K = decltype(pieces)::value };
        for (int i = 0; i < WIDTH; i += 8) {
            int32x4_t c0 = start, c1 = start;
            for (int k = 0; k < K; k++) { const int16x8_t x = vld1q_s16(z + k * (sizeof p.z[0] / 2) + i); c0 = vaddw_s16(c0, vget_low_s16(x)), c1 = vaddw_high_s16(c1, x); }
            const auto put = [&](int j, int32x4_t c) __attribute__((always_inline)) {
                const float32x4_t y = vfmaq_f32(vcvtq_f32_s32(c), vld1q_f32(o + j), sum);
                vst1q_f32(to + j, vfmaq_f32(vld1q_f32(to + j), y, vmulq_f32(vld1q_f32(d + j), scale)));
            };
            put(i, c0), put(i + 4, c1);
        }
    };
    if (p.pieces == 1) all(Int<1>()); else if (p.pieces == 2) all(Int<2>()); else if (p.pieces == 4) all(Int<4>()); else all(Int<PIECES>());
}
// As long as one of these lives, this thread's calls of rows() for the same activations find them unchanged: they are changed over only once.
struct Same;
struct Room {
    alignas(4096) int8_t w[3][256][WIDTH];                                        // weights of a group for 64 outputs: those in use, the next ones, and the last ones, which the unit may not have read yet
    Product products[2];                                                          // the present one and the one before
    alignas(64) float scales[2][2][WIDTH], total[MAX_POS][2 * WIDTH];             // scales: for w and for those before them, [scale, offset][output]
    Inputs inputs;
};
static thread_local Room *room = 0;
static thread_local int same = 0;
struct Same {
    Same() { same++; if (room) room->inputs.of = 0; }
    ~Same() { same--; if (room) room->inputs.of = 0; }
};

static int from = 17;                                                             // positions from which on sweep() takes the unit, which needs the same time for 1 of them as for 32
// As sweep() in sweep.h, for any number of positions.
static void rows(const Weights &w, long first, long strips, const Acts &A, int M, float *y, long ldy) {
    if (!room) room = new (aligned_alloc(4096, (sizeof(Room) + 4095) / 4096 * 4096)) Room;
    Room &R = *room;
    Inputs &in = R.inputs;
    if (!same || in.of != A.q || in.M != M || in.groups != A.groups) in.take(A, M);
    const int kb = A.groups, tiles = (M + 31) / 32;                               // tiles: of 32 positions
    const uint8_t *side = w.side + w.at[first / SET];
    begin();
    for (long strip = 0; strip < strips; strip += SET) {
        const int deep = (int)std::min(strips - strip, (long)SET) / 2, halves = (deep + 1) / 2, pairs = kb * halves;
        const uint8_t *const q = w.q + (size_t)(first + strip) / SET * DEEP * kb * w.step;
        const uint16_t *const length = w.length ? w.length + (first + strip) / SET * kb * 2 : 0;
        const auto place = [&](int i) { return q + (size_t)(i / halves * deep + i % halves * 2) * w.step; };          // of the pair i of double blocks
        const auto both = [&](int i) { return 2 * (i % halves) + 1 < deep; };
        memset(R.total, 0, sizeof R.total[0] * M);
        for (unsigned r = 0; r < ROWS; r++) open(w, place(0), both(0), r, R.w[0] + 4 * r);
        // The unit takes in only few instructions ahead, and a core that has some for it waits until they are taken. So each product is handed over in one go, and while the
        // threads that share the unit do the same, the core does its own work: it adds up the sums of the product before, which are there by now, takes apart weights for the next
        // two double blocks, and asks for lines of the two after those. Small portions of its own work between the unit's instructions made both slower (bench/unit_speed.cpp).
        int made = 0;                                                             // products
        const auto sums = [&](int n) { const Product &p = R.products[n % 2]; for (int m = 0; m < p.rows; m++) add(p, m); };
        for (int i = 0; i < pairs; i++) {
            const int b = i / halves, h = i % halves;
            for (int d = 0; d < 1 + both(i); d++, side += side_bytes(PACKED, side)) {
                const Side m = side_record<PACKED, false>(side);
                const float *const from = (const float *)&m;                      // d0, o0, d1, o1
                for (int k = 0; k < 2; k++) memcpy(&R.scales[i % 2][k][32 * d], from + 16 * k, 64), memcpy(&R.scales[i % 2][k][32 * d + 16], from + 32 + 16 * k, 64);
            }
            const uint8_t *const next = place(i + 1), *const later = place(i + 2);
            const bool more = i + 1 < pairs, two = both(i + 1);
            int8_t (*const to)[WIDTH] = R.w[(i + 1) % 3];
            for (int u = 0; u < tiles; u++, made++) {
                Product &now = R.products[made % 2];
                now.pieces = in.pieces(32 * u, b, length ? length[2 * b + h] : MIDDLE * MIDDLE * 256);
                now.rows = std::min(32, M - 32 * u), now.f = A.f + Inputs::place(A, 32 * u, b) * 64, now.d = R.scales[i % 2][0], now.o = R.scales[i % 2][1], now.to = R.total[32 * u] + WIDTH * h;
                product(now.z[0][0][0], now.pieces, 256 / now.pieces, R.w[i % 3][0], in.line(32 * u, b), u % 2);
                if (made) sums(made - 1);
                for (unsigned r = ROWS * u / tiles; r < (unsigned)(ROWS * (u + 1) / tiles); r++) {
                    _mm_prefetch((const char *)later + r / 32 * w.step + r % 16 * w.gap + r % 32 / 16 * 128, _MM_HINT_T0);
                    if (more) open(w, next, two, r, to + 4 * r);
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
struct Same { Same() {} };
}
#endif
