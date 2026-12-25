// The 8-bit slots of a head of keys with their numbers in halves, for the attention by a sample (sample.h): the upper halves of the keys, which are read for every
// query, lie by themselves, and the other three quarters of a long context can stay unread. Included by far.h.
//
// A unit has four parts of LINES bytes, each with a line of 64 bytes for every slot: the upper halves of its key, the lower ones, the upper halves of its value,
// the lower ones. Byte i of a line holds dimension i in its lower four bits and dimension i + 64 in the others. A dimension has a step s, from 2 to 16, and its
// number n is s * upper + lower - 8 s: nothing is lost, and the smaller the step, the more the upper half knows. In the upper halves of a key the bits of dimension
// i + 64 are those of upper - 8, a signed number, because the tile products take the byte as a whole one.
//
// The step of a dimension is the smallest that holds all its numbers, and at least what the largest number of the calibration needs, so that it seldom changes while
// a text is read. It depends on the numbers alone, not on how the context came about.
#pragma once

namespace far_ {
enum { LINES = SLOTS * 64 };

// The order of dimensions for sums of both halves. With AVX-512: word w is the one that comes to word w % 32 of vector w / 32 when the bytes of a line are unpacked.
#ifdef __AVX512F__
enum { UNPACKED = 1 };
#else
enum { UNPACKED = 0 };
#endif
constexpr int spot(int w) { return UNPACKED ? w / 64 * 64 + w % 32 / 8 * 16 + w / 32 % 2 * 8 + w % 8 : w; }

struct Steps {                                                                    // by dimension: of the keys, then of the values
    alignas(64) float size[2 * HD];
    alignas(64) int8_t pair[2][2 * HD];                                           // in the order of spot(), with ones between them: for sums of both halves
    uint16_t of[2 * HD], inverse[2 * HD];                                         // inverse: m / step = m * inverse >> 12 for m < 16 steps
    Steps() { const int none[2 * HD] = {}; set(none); }
    void set(const int *top) {                                                    // for numbers from -top to top
        for (int i = 0; i < 2 * HD; i++) {
            const int s = std::max(2, top[i] / 8 + 1);
            of[i] = (uint16_t)s, size[i] = (float)s, inverse[i] = (uint16_t)((4096 + s - 1) / s);
        }
        for (int kv = 0; kv < 2; kv++) for (int w = 0; w < HD; w++) pair[kv][2 * w] = (int8_t)of[kv * HD + spot(w)], pair[kv][2 * w + 1] = 1;
    }
};
struct Halves {
    bool on = false;                                                              // are the units kept like this?
    int slots = 0;                                                                // the first so many slots are, with these steps
    float most[2 * HD] = {};                                                      // the largest keys (without their mean) and values that the calibration saw, by dimension
    Steps steps;
    std::vector<uint8_t> tops;                                                    // the largest number in each FAR slots, by dimension
};

// The numbers of a slot of a unit of bytes, its key (kv = 0) or its value (1).
static inline void slot_numbers(const int8_t *unit, int kv, int s, int8_t *n) {
    if (kv) for (int i = 0; i < HD; i++) n[i] = unit[value_place(s, i)];
    else for (int i = 0; i < HD; i += 4) memcpy(n + i, unit + key_place(s, i), 4);
}
static inline void set_slot_numbers(int8_t *unit, int kv, int s, const int8_t *n) {
    if (kv) for (int i = 0; i < HD; i++) unit[value_place(s, i)] = n[i];
    else for (int i = 0; i < HD; i += 4) memcpy(unit + key_place(s, i), n + i, 4);
}
// A unit of bytes in halves, and back. The two must not share memory.
static inline void halve(const int8_t *from, uint8_t *to, const Steps &steps) {
    for (int kv = 0; kv < 2; kv++) for (int s = 0; s < SLOTS; s++) {
        uint8_t *const high = to + (2 * kv * SLOTS + s) * 64, *const low = high + LINES;
        const uint16_t *const step = steps.of + kv * HD, *const inverse = steps.inverse + kv * HD;
        const int flip = kv ? 0 : 8;
        int8_t n[HD];
        uint16_t h[HD], l[HD];
        slot_numbers(from, kv, s, n);
        for (int i = 0; i < HD; i++) {
            const uint16_t m = (uint16_t)(n[i] + 8 * step[i]);
            h[i] = (uint16_t)((uint16_t)(m * inverse[i]) >> 12), l[i] = (uint16_t)(m - h[i] * step[i]);
        }
        for (int i = 0; i < 64; i++) high[i] = (uint8_t)(h[i] | (h[i + 64] ^ flip) << 4), low[i] = (uint8_t)(l[i] | l[i + 64] << 4);
    }
}
static inline void unhalve(const uint8_t *from, int8_t *to, const Steps &steps) {
    for (int kv = 0; kv < 2; kv++) for (int s = 0; s < SLOTS; s++) {
        const uint8_t *const high = from + (2 * kv * SLOTS + s) * 64, *const low = high + LINES;
        const uint16_t *const step = steps.of + kv * HD;
        const int flip = kv ? 0 : 8;
        int8_t n[HD];
        for (int i = 0; i < 64; i++) {
            n[i] = (int8_t)(((high[i] & 15) - 8) * step[i] + (low[i] & 15));
            n[i + 64] = (int8_t)(((high[i] >> 4 ^ flip) - 8) * step[i + 64] + (low[i] >> 4));
        }
        set_slot_numbers(to, kv, s, n);
    }
}
// One number of a slot: dimension i of its key (kv = 0) or its value (1).
static inline int half_number(const uint8_t *unit, const Steps &steps, int kv, int s, int i) {
    const uint8_t *const high = unit + (2 * kv * SLOTS + s) * 64 + i % 64;
    const int up = i / 64 * 4, step = steps.of[kv * HD + i], h = high[0] >> up & 15, l = high[LINES] >> up & 15;
    return step * ((up && !kv ? h ^ 8 : h) - 8) + l;
}
static inline void set_half_number(uint8_t *unit, const Steps &steps, int kv, int s, int i, int n) {
    uint8_t *const high = unit + (2 * kv * SLOTS + s) * 64 + i % 64;
    const int up = i / 64 * 4, step = steps.of[kv * HD + i], m = n + 8 * step, h = m / step, l = m - h * step, rest = 0xf0 >> up;
    high[0] = (uint8_t)((high[0] & rest) | ((up && !kv ? h ^ 8 : h) & 15) << up), high[LINES] = (uint8_t)((high[LINES] & rest) | (l & 15) << up);
}
}
