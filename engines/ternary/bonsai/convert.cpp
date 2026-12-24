// Packs the matrices of Ternary Bonsai for bonsai.cpp; called by convert.py. The weights and scales stay exactly those of the GGUF file.
//   g++ -O3 -march=native -std=c++17 -pthread -shared -fPIC -o convert.so convert.cpp
#include <algorithm>
#include <atomic>
#include <thread>
#include "layout.h"
#include "plain.cpp"

// part(0) to part(n - 1), on all cores
template <class F> static void parts(int n, F &&part) { std::atomic<int> next{0}; std::vector<std::thread> th; for (unsigned t = 0; t < std::max(1u, std::thread::hardware_concurrency()); t++) th.emplace_back([&] { for (int k; (k = next++) < n;) part(k); }); for (auto &t : th) t.join(); }

extern "C" {
size_t pack_sizes(int l, size_t *s) { const Layout L(l); const size_t a[] = {L.in, L.out, L.open, L.down, L.rate}; memcpy(s, a, sizeof a); return L.size; }
// A matrix of type 143 becomes rows [at, at + rows) of one in the format TRIPLE; both numbers are multiples of 128.
void pack_triple(const uint8_t *p, int rows, int in, int at, uint8_t *out) {
    enum { R = 128 }; const int G = in / 128; int code[27]; for (int c = 13; c >= 0; c--) { const signed char *t = TRIPLES[c]; const int n = t[0] + 3 * t[1] + 9 * t[2]; code[13 - n] = c | 16, code[13 + n] = c; }      // bit 4: the sign
    parts(rows / R, [&](int q) {
        uint8_t *to = out + (at / R + q) * panel_of(TRIPLE, in); std::vector<int> w((size_t)R * 132);
        for (int g = 0; g < G; g++, to += TRIPLE_LINES * 64) {
            for (int r = 0; r < R; r++) { float f; const uint8_t *x = p + ((size_t)(q * R + r) * G + g) * 28; three(x, &w[r * 132], &f); memcpy(to + 2 * r, x + 26, 2); }
            uint8_t *line = to + 256; memset(line, 0, TRIPLE_STEPS * 320);
            for (int v = 0; v < TRIPLE_STEPS; v++, line += 320) for (int r = 0; r < R; r++) for (int j = 0; j < 4; j++) { const int *t = &w[r * 132 + 12 * v + 3 * j], c = code[13 + t[0] + 3 * t[1] + 9 * t[2]], b = r / 16, i = r % 16 * 4 + j; line[i] |= (c >> 4) << b; line[64 + b / 2 * 64 + i] |= (c & 15) << b % 2 * 4; }
        }
    });
}
// A matrix of type Q4_0 (for every 32 weights a scale in FP16 and 16 bytes, weight i in the lower and weight 16 + i in the upper half of byte i, value + 8) in the format FOUR.
void pack_four(const uint8_t *p, int rows, int in, uint8_t *out) {
    parts(rows / 16, [&](int q) { for (int b = 0; b < in / 32; b++) {
        uint8_t *to = out + ((size_t)q * (in / 64) + b / 2) * FOUR, *w = to + 64 + b % 2 * 256; for (int r = 0; r < 16; r++) {
            const uint8_t *x = p + ((size_t)(q * 16 + r) * (in / 32) + b) * 18; memcpy(to + b % 2 * 32 + 2 * r, x, 2); x += 2;
            for (int i = 0; i < 32; i++) { const int value = i < 16 ? x[i] & 15 : x[i - 16] >> 4, v = i / 4; w[v / 2 * 64 + 4 * r + i % 4] |= value << v % 2 * 4; }
        }
    } });
}
void pack_rate(const float *p, int rows, int in, uint16_t *out) { for (int r = 0; r < rows; r++) for (int i = 0; i < in; i++) { uint32_t u; memcpy(&u, p + (size_t)r * in + i, 4); out[(size_t)r / 16 * 16 * in + i / 2 * 32 + r % 16 * 2 + i % 2] = (u + 0x7FFF + (u >> 16 & 1)) >> 16; } }
}
