// What a neighbour costs who uses the other half of a core, and how the order of the instructions for tiles helps against it (../src/tiles.h). Needs a processor with AMX.
//
//   g++ -O3 -march=native -std=c++17 -pthread -o tiles tiles.cpp && ./tiles [rounds, 60] [threads, 4]
//
// The loop with which a text is read (wide_sums in ../inkling/triple.h): 64 products onto four sums, with inputs and sums from the second cache and weights from the first. Four orders, in turns: every tile loaded one product before it is needed;
// that with 8 NOPs after each instruction for tiles; every tile loaded just before it is needed and set to zero after its last use; and both. Prints ticks of the time stamp counter for a product (the middle, and the borders of the middle 80%) on a
// core that is quiet and on one that is disturbed. Which of them it is a short loop before and after each round tells: 4 products and 4 loads take 59 ticks or some 240 on a Xeon of the 5th generation. One moment later it can be the other.
#include <immintrin.h>
#include <x86intrin.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#define AI static inline __attribute__((always_inline))
template <int GAP> AI void gap() { if (GAP) __asm__ volatile(".rept 8\n\tnop\n\t.endr" ::: "memory"); }
#define LOAD(t, p) __asm__ volatile("tileloadd (%0,%1,1), %%tmm" #t :: "r"(p), "r"((size_t)64) : "memory"); gap<GAP>()
#define PASS(t, p) __asm__ volatile("tileloaddt1 (%0,%1,1), %%tmm" #t :: "r"(p), "r"((size_t)64) : "memory"); gap<GAP>()
#define SAVE(t, p) __asm__ volatile("tilestored %%tmm" #t ", (%0,%1,1)" :: "r"(p), "r"((size_t)64) : "memory"); gap<GAP>()
#define MULTIPLY(c, a, b) __asm__ volatile("tdpbssd %%tmm" #b ", %%tmm" #a ", %%tmm" #c ::: "memory"); gap<GAP>()
#define FREE(t) __asm__ volatile("tilezero %%tmm" #t ::: "memory")
enum { STEPS = 16, PAIRS = 16, TILE = 1024 };                                       // tiles of weights in the first cache for each of two sums; pairs of tiles of inputs
struct Room { int8_t *inputs, *weights, *sums; };

template <int GAP, int FREED> static __attribute__((noinline)) void products(const Room &R) {
    for (int r = 0; r < PAIRS; r++) {
        int8_t *c = R.sums + r * 4 * TILE; const int8_t *u = R.weights, *v = u + STEPS * TILE; const auto x = [&](int s, int half) { return R.inputs + ((size_t)s * 2 * PAIRS + 2 * r + half) * TILE; }; PASS(0, c); PASS(1, c + TILE); PASS(2, c + 2 * TILE); PASS(3, c + 3 * TILE);
        if (FREED) for (int s = 0; s < STEPS; s++) { PASS(4, x(s, 0)); LOAD(6, u + s * TILE); MULTIPLY(0, 4, 6); LOAD(7, v + s * TILE); MULTIPLY(1, 4, 7); FREE(4); PASS(5, x(s, 1)); MULTIPLY(2, 5, 6); FREE(6); MULTIPLY(3, 5, 7); FREE(5); FREE(7); }
        else {
            PASS(4, x(0, 0)); LOAD(6, u);
            for (int s = 0; s < STEPS; s++) { const bool more = s + 1 < STEPS; LOAD(7, v + s * TILE); PASS(5, x(s, 1)); MULTIPLY(0, 4, 6); MULTIPLY(1, 4, 7); if (more) { PASS(4, x(s + 1, 0)); } MULTIPLY(2, 5, 6); if (more) { LOAD(6, u + (s + 1) * TILE); } MULTIPLY(3, 5, 7); }
        }
        SAVE(0, c); if (FREED) FREE(0); SAVE(1, c + TILE); if (FREED) FREE(1); SAVE(2, c + 2 * TILE); if (FREED) FREE(2); SAVE(3, c + 3 * TILE); if (FREED) FREE(3);
    }
}
static double probe(const int8_t *p) { enum { GAP = 0, N = 60 }; const uint64_t from = __rdtsc(); for (int i = 0; i < N; i++) { const int8_t *q = p + i % 4 * 4 * TILE; LOAD(4, q); LOAD(6, q + TILE); MULTIPLY(0, 4, 6); LOAD(7, q + 2 * TILE); MULTIPLY(1, 4, 7); LOAD(5, q + 3 * TILE); MULTIPLY(2, 5, 6); MULTIPLY(3, 5, 7); } return (double)(__rdtsc() - from) / N; }

int main(int count, char **args) {
    static const struct { const char *name; void (*run)(const Room &); } WAYS[] = {{"one product ahead", products<0, 0>}, {"  8 NOPs after each instruction", products<1, 0>}, {"set to zero after use", products<0, 1>}, {"  8 NOPs after each instruction", products<1, 1>}};
    enum { N = sizeof WAYS / sizeof *WAYS }; const int rounds = count > 1 ? atoi(args[1]) : 60, threads = count > 2 ? atoi(args[2]) : 4; std::vector<double> took[N][2]; int rest = 0; std::mutex one; std::vector<std::thread> all;
    for (int t = 0; t < threads; t++) all.emplace_back([&, t] {
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(t, &set); sched_setaffinity(0, sizeof set, &set); if (syscall(SYS_arch_prctl, 0x1023, 18)) { printf("no AMX here\n"); exit(1); }      // asks Linux for the tiles
        struct alignas(64) { uint8_t palette, start, zero[14]; uint16_t bytes[16]; uint8_t rows[16]; } c; memset(&c, 0, sizeof c); c.palette = 1; for (int i = 0; i < 8; i++) c.rows[i] = 16, c.bytes[i] = 64; _tile_loadconfig(&c);
        const size_t x = (size_t)STEPS * 2 * PAIRS * TILE, w = 2 * STEPS * TILE, s = (size_t)4 * PAIRS * 4 * TILE; int8_t *room = (int8_t *)aligned_alloc(4096, x + w + s); for (size_t i = 0; i < x + w + s; i++) room[i] = (int8_t)(i * 7 % 15 - 7);
        for (int r = 0; r < rounds; r++) for (int k = 0; k < N; k++) {
            WAYS[k].run({room, room + x, room + x + w}); const double before = probe(room + x); const uint64_t from = __rdtsc(); for (int j = 0; j < 4; j++) WAYS[k].run({room, room + x, room + x + w + j * PAIRS * 4 * TILE});
            const double ticks = (double)(__rdtsc() - from) / (4 * PAIRS * STEPS * 4), after = probe(room + x); std::lock_guard<std::mutex> lock(one); if (before < 80 && after < 80) took[k][0].push_back(ticks); else if (before > 140 && after > 140) took[k][1].push_back(ticks); else rest++;
        }
    });
    for (auto &t : all) t.join(); printf("ticks for a product             quiet core           disturbed core       (%zu and %zu rounds, %d between them)\n", took[0][0].size(), took[0][1].size(), rest / N);
    for (int k = 0; k < N; k++) { printf("%-32s", WAYS[k].name); for (auto &x : took[k]) { std::sort(x.begin(), x.end()); if (x.size() < 5) printf("-                    "); else printf("%5.1f (%4.1f to %4.1f) ", x[x.size() / 2], x[x.size() / 10], x[x.size() * 9 / 10]); } printf("\n"); }
}
