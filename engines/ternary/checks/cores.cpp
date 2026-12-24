// What the cores of a machine give to the products of bonsai/, each alone and all together: is there a slow one among them, or one that another program is on, and
// how much do the threads take from each other? For every core: how often a thread was on it, its clock right after the work, and how long the work took. No model
// is needed. A few seconds.
//   g++ -O3 -march=native -std=c++17 -pthread -o cores cores.cpp && ./cores                        (-DTHREADS=8 for eight cores)
//   clang++ -O3 -mcpu=apple-m1 -std=c++20 -DTHREADS=8 -o cores cores.cpp && ./cores                (macOS)
// Other ways to ask for the weights before they are needed: -DFETCH_NEAR, -DFETCH_FAR and -DFETCH_PAGES of ../inkling/panels.h; with `./cores short` it says only what these change.
#define MODEL_LAYOUT "../bonsai/layout.h"
#include "../inkling/triple.h"
#ifdef __APPLE__
#include <pthread.h>
static int core() { size_t c = 0; return pthread_cpu_number_np(&c) ? -1 : (int)c; }
#else
#include <sched.h>
static int core() { return sched_getcpu(); }
#endif

enum { IN = 5120, MOST = 4, NEAR = 8, PANELS = 512 * T, TURNS = 7 };                // NEAR: panels that stay in the second-level cache; PANELS: those that do not, 77 MB for a thread
static double clock_of() {                                                          // GHz: additions that wait for each other, one in a cycle
    enum { N = 50000 }; uint64_t v = 1, w = 3; const double t = now();
#ifdef __aarch64__
#define NEXT "add %0, %0, %1\n"
#else
#define NEXT "addq %1, %0\n"
#endif
    for (int k = 0; k < N; k++) __asm__ volatile(NEXT NEXT NEXT NEXT NEXT NEXT NEXT NEXT : "+r"(v) : "r"(w)); return 8 * N / (now() - t) * 1e-9;
}
struct Job {
    Pool pool; const uint8_t *w = 0; Sums x; size_t panel = 0; float *y[T]; int n = 1, threads = T; bool near = false; double took[T], clock[T]; int core[T];
    // Every thread has its own panels. took: ms for a pass over the 25.6 billion weights of Qwen 3.8 27B, if all cores were like the one that did it
    void run() {
        pool.run([](void *c, int t) {
            Job &j = *(Job *)c; j.pool.barrier(); if (t >= j.threads) return; const int a = j.near ? NEAR * t : PANELS / T * t, count = j.near ? (int)NEAR : PANELS / T, times = j.near ? 16 : 1; const double t0 = now();
            for (int k = 0; k < times; k++) for (int q = a; q < a + count; q += NEAR) triples(j.w, q, q + NEAR, j.x, j.n, j.y[t], NEAR * 128);
            j.took[t] = (now() - t0) * 1e3 / (times * count) * 25.6e9 / (IN * 128.) / T; j.clock[t] = clock_of(); j.core[t] = ::core();
        }, this);
    }
};
static double middle(std::vector<double> v) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int main(int argc, char **) {
    if (!tiles_on()) return 1; setvbuf(stdout, 0, _IOLBF, 0); static Job j; Arena A; j.panel = panel_of(TRIPLE, IN); j.pool.start(); unsigned s = 7; const auto next = [&] { s = s * 1664525 + 1013904223; return s >> 8; };
    uint8_t *w = (uint8_t *)big(j.panel * PANELS); for (size_t at = 0; at < j.panel; at += TRIPLE_LINES * 64) {
        for (int i = 0; i < 128; i++) { const uint16_t half = (uint16_t)(0x2200 + next() % 256); memcpy(w + at + 2 * i, &half, 2); }      // scales of about .012
        for (int v = 0; v < TRIPLE_STEPS; v++) { uint8_t *p = w + at + 256 + 320 * v; for (int i = 0; i < 64; i++) p[i] = (uint8_t)next(); for (int i = 64; i < 320; i++) p[i] = (uint8_t)(next() % 14 | next() % 14 << 4); }
    }
    for (int q = 1; q < PANELS; q++) memcpy(w + q * j.panel, w, j.panel); j.w = w;
    std::vector<float> x((size_t)MOST * IN); for (float &v : x) v = ((int)(next() % 2001) - 1000) * ((next() & 63) ? .001f : .004f); j.x.make(A, IN, MOST); for (int i = 0; i < MOST; i++) j.x.put(i, 0, &x[(size_t)i * IN], IN); for (float *&y : j.y) y = (float *)big((size_t)NEAR * 128 * MOST * 4);
    const bool brief = argc > 1; struct Seen { std::vector<double> clock, took[2][MOST + 1]; }; std::vector<Seen> seen(1024); std::vector<double> alone[2][MOST + 1], mean[2][MOST + 1], last[2][MOST + 1];
    for (int k = 0; k < TURNS; k++) for (int near = brief ? 0 : 1; near >= 0; near--) for (int n = 1; n <= MOST; n++) {
        j.near = near, j.n = n; j.threads = 1; j.run(); alone[near][n].push_back(j.took[0]); j.threads = T; j.run(); double sum = 0; for (double v : j.took) sum += 1 / v; mean[near][n].push_back(T / sum), last[near][n].push_back(*std::max_element(j.took, j.took + T));
        for (int t = 0; t < T; t++) { Seen &c = seen[(j.core[t] + 1) % 1024]; c.clock.push_back(j.clock[t]), c.took[near][n].push_back(j.took[t]); }
    }
    if (!brief) printf("%d threads. ms for a pass over all weights of Qwen 3.8 27B, if all cores were as fast; passes of 1 to %d positions, the middle of %d turns.\n", (int)T, (int)MOST, (int)TURNS);
    for (int near = brief ? 0 : 1; near >= 0; near--) for (int n = 1; n <= MOST; n++) printf("%s%s %d: one thread alone %.0f, all together %.0f, the slowest of them %.0f%s", n > 1 ? "; " : near ? "Weights in the second-level cache. " : "Weights from memory. ", n > 1 ? "" : "Positions", n, middle(alone[near][n]), middle(mean[near][n]), middle(last[near][n]), n < MOST ? "" : "\n");
    if (!brief) for (int c = 0; c < 1024; c++) if (Seen &x = seen[c]; !x.clock.empty()) {
        printf("core %d, %d times, %.2f GHz (%.2f to %.2f). From the cache:", c - 1, (int)x.clock.size(), middle(x.clock), *std::min_element(x.clock.begin(), x.clock.end()), *std::max_element(x.clock.begin(), x.clock.end()));
        for (int near = 1; near >= 0; near--) { for (int n = 1; n <= MOST; n++) printf(" %.0f", middle(x.took[near][n])); printf(near ? ". From memory:" : "\n"); }
    }
    fflush(stdout); _exit(0);
}
