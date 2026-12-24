// The small output matrix of the drafter (words.h) against plain loops, with random numbers in the layout of draft_head.bin.
//   g++ -O3 -march=native -std=c++17 test_words.cpp -o test_words && ./test_words
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "words.h"
using namespace words;

template <class X> static X *lines(size_t n) { X *p = (X *)aligned_alloc(4096, (n * sizeof(X) + 4095) & ~4095ul); memset((void *)p, 0, n * sizeof(X)); return p; }
static float open16(uint16_t x) { const uint32_t u = (uint32_t)x << 16; float f; memcpy(&f, &u, 4); return f; }

int main() {
    if (!tiles_on()) { puts("no AMX"); return 1; }

    enum { SETS = 5, V = SETS * WORDS }; std::mt19937 rng(11); std::normal_distribution<float> normal(0, 1); long wrong = 0;
    uint8_t *const file = lines<uint8_t>(Head::bytes(V) + 8192); const int head[] = {MAGIC, V, IN, R, WIDE}; memcpy(file, head, sizeof head);             // room for what is fetched ahead
    std::vector<float> turn((size_t)R * IN), scale(V); std::vector<int> w((size_t)V * R);                                                                  // the plain matrices
    uint16_t *const states = (uint16_t *)(file + PAGE); uint8_t *const sets = file + PAGE + (size_t)PANELS * IN * 32;
    for (int r = 0; r < R; r++) for (int i = 0; i < IN; i++) { const float x = .02f * normal(rng); uint32_t u; memcpy(&u, &x, 4); uint16_t &to = states[(size_t)(r / 16) * IN * 16 + i / 2 * 32 + r % 16 * 2 + i % 2]; to = u >> 16; turn[(size_t)r * IN + i] = open16(to); }
    for (int v = 0; v < V; v++) for (int r = 0; r < R; r++) {
        const int b = r / 64, line = r % 64 / 4, tile = v % 64 / 16, at = v % 16 * 4 + r % 4; uint8_t *const s = sets + (size_t)(v / WORDS) * SET; int &x = w[(size_t)v * R + r];
        if (b < WIDE) x = (int)(rng() % 255) - 127, s[b * 4096 + tile * 1024 + line * 64 + at] = (uint8_t)x;
        else x = (int)(rng() % 16) - 8, s[WIDE * 4096 + (b - WIDE) * 2048 + tile * 512 + line / 2 * 64 + at] |= (x + 8) << (line % 2 * 4);
    }
    for (int v = 0; v < V; v++) scale[v] = std::exp(normal(rng)), ((float *)(sets + (size_t)(v / WORDS + 1) * SET - 256))[v % WORDS] = scale[v];
    Head h; if (!h.open(file, V) || h.open(file, V + 64)) { puts("the head of the file is read wrongly"); return 1; }

    uint16_t *const x = lines<uint16_t>(LEVELS * IN); float *const y = lines<float>(LEVELS * R); int8_t *const q = lines<int8_t>(N * LEVELS * 64); double worst = 0;
    for (int m = 0; m < LEVELS - 1; m++) for (int i = 0; i < IN; i++) { const float z = normal(rng); uint32_t u; memcpy(&u, &z, 4); x[m * IN + i] = u >> 16; }      // the last level stays empty
    for (int p = 0; p < PANELS; p += 13) project(h, x, y, p, p + 13);                                                                                         // as four threads do it
    for (int m = 0; m < LEVELS; m++) for (int r = 0; r < R; r++) { double s = 0, size = 0; for (int i = 0; i < IN; i++) { const double z = (double)open16(x[m * IN + i]) * turn[(size_t)r * IN + i]; s += z; size += std::fabs(z); } worst = std::max(worst, std::fabs(s - y[m * R + r]) / std::max(size, 1e-9)); }
    if (worst > 1e-6) wrong++;
    for (int m = 0; m < LEVELS; m++) codes(y + m * R, q, m);
    std::vector<int> plain(LEVELS * R);
    for (int m = 0; m < LEVELS; m++) { float top = 0; for (int r = 0; r < R; r++) top = std::max(top, std::fabs(y[m * R + r])); const float k = top > 0 ? 127 / top : 0; for (int r = 0; r < R; r++) plain[m * R + r] = (int)std::nearbyint(y[m * R + r] * k), wrong += plain[m * R + r] != q[r / 64 * LEVELS * 64 + m * 64 + r % 64]; }
    for (int s = 0; s < SETS; s++) {
        alignas(64) float z[LEVELS][WORDS]; scores(h, q, s, z[0]);
        for (int m = 0; m < LEVELS; m++) for (int v = 0; v < WORDS; v++) { int sum = 0; for (int r = 0; r < R; r++) sum += plain[m * R + r] * w[(size_t)(s * WORDS + v) * R + r]; wrong += z[m][v] != (float)sum * scale[s * WORDS + v]; }
    }
    printf("small output matrix: %d scores and %d states, %ld wrong; error of the states %.1g of the sum of the sizes\n", V * LEVELS, LEVELS * R, wrong, worst); return wrong != 0;
}
