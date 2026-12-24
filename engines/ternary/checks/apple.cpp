// The matrix unit of Apple's processors (../inkling/apple.h) against the vector units of their cores, on made-up weights of three values: the same numbers? how fast?
// First passes of a few positions, then long ones. 1.5 GB of memory, a minute.
//   clang++ -O3 -mcpu=apple-m1 -std=c++20 -DTHREADS=8 -DMODEL_LAYOUT='"../bonsai/layout.h"' -o apple apple.cpp && ./apple
// Elsewhere on ARM, only for the numbers: -DAPPLE_IN_SOFTWARE -DONLY_NUMBERS.
#include "../inkling/triple.h"

enum { IN = 5120, G = IN / 128, LOT = 2 };                                          // LOT: panels that a thread computes in one go, as in the engine
static unsigned seed = 7; static unsigned next() { seed = seed * 1664525 + 1013904223; return seed >> 8; }
static uint8_t *weights(size_t groups) {                                           // in the order of the file. A group: 128 scales, then for each of 11 steps the signs of 64 codes for 8 bands and the codes of two bands in a byte
    uint8_t *w = (uint8_t *)big(groups * TRIPLE_LINES * 64);
    for (size_t g = 0; g < groups; g++) { uint8_t *p = w + g * TRIPLE_LINES * 64; for (int i = 0; i < 128; i++, p += 2) { const float16_t h = (float16_t)(.01f + next() % 1000 * 1e-5f); memcpy(p, &h, 2); } for (int v = 0; v < TRIPLE_STEPS; v++) { for (int i = 0; i < 64; i++) *p++ = (uint8_t)next(); for (int i = 0; i < 256; i++) *p++ = (uint8_t)(next() % 14 | next() % 14 << 4); } }
    return w;
}
static uint8_t *counted(const uint8_t *w, size_t groups) { uint8_t *to = (uint8_t *)big(groups * apple::COUNT_LINES * 64); for (size_t g = 0; g < groups; g++) apple::keep(w + g * TRIPLE_LINES * 64, to + g * apple::COUNT_LINES * 64); return to; }

struct Short {                                                                    // passes of a few positions; every thread has panels of its own
    enum { NEAR = 8, MOST = 16 }; Pool &pool; const uint8_t *w[2]; int panels; Sums tables; apple::Signs signs; bool unit = false, near = false; int n = 1, times = 1; double took[T]; float *y[T];
    void run() {
        pool.run([](void *c, int t) {
            Short &j = *(Short *)c; const int count = j.near ? (int)NEAR : j.panels / T / LOT * LOT, first = count * t; j.pool.barrier(); const double t0 = now();
            for (int k = 0; k < j.times; k++) for (int q = first; q < first + count; q += LOT) if (j.unit) apple::counts(j.w[1], q, q + LOT, j.signs, j.n, j.y[t], LOT * 128); else triples(j.w[0], q, q + LOT, j.tables, j.n, j.y[t], LOT * 128);
            j.took[t] = (now() - t0) * 1e3 / j.times / count * 25.6e9 / (IN * 128.) / T;      // ms for all weights of Qwen 3.8 27B, if every thread were like this one
        }, this);
    }
    double pass() { run(); double sum = 0; for (double v : took) sum += 1 / v; return T / sum; }
};
int main() {
    setvbuf(stdout, 0, _IOLBF, 0); if (!tiles_on()) return 1; if (!apple::there()) { printf("This processor has no such unit: its first instruction is refused.\n"); return 1; } static Pool pool; pool.start(); bool good = true;
    {
        enum { MOST = Short::MOST, PANELS = 4 }; Arena A; uint8_t *w = weights((size_t)PANELS * G), *c = counted(w, (size_t)PANELS * G); arrange(w, PANELS * 128, IN); std::vector<float> x((size_t)MOST * IN); for (float &v : x) v = ((int)(next() % 2001) - 1000) * ((next() & 63) ? .001f : .004f);
        static Short j{pool, {w, c}, PANELS}; j.tables.make(A, IN, MOST), j.signs.make(A, IN, MOST); for (int i = 0; i < MOST; i++) j.tables.put(i, 0, &x[(size_t)i * IN], IN), j.signs.put(i, 0, &x[(size_t)i * IN], IN);
        bool same = true; std::vector<float> a((size_t)MOST * PANELS * 128), b(a.size()); for (int n = 1; n <= MOST; n++) { triples(w, 0, PANELS, j.tables, n, a.data(), PANELS * 128), apple::counts(c, 0, PANELS, j.signs, n, b.data(), PANELS * 128); same &= !memcmp(a.data(), b.data(), (size_t)n * PANELS * 512); }
        printf("Passes of 1 to %d positions, matrix unit and vector units: %s\n", (int)MOST, same ? "the same numbers" : "OTHER NUMBERS"); good &= same;
#ifndef ONLY_NUMBERS
        const int panels = T * 256; j.panels = panels; for (int k = 0; k < 2; k++) { const size_t one = (size_t)PANELS * G * (k ? (int)apple::COUNT_LINES : TRIPLE_LINES) * 64; uint8_t *all = (uint8_t *)big(one * (panels / PANELS)); for (int i = 0; i < panels / PANELS; i++) memcpy(all + i * one, j.w[k], one); j.w[k] = all; } for (float *&y : j.y) y = (float *)big((size_t)MOST * LOT * 512);
        printf("%d threads, ms for a pass over all weights of Qwen 3.8 27B, the middle of 7 turns (the best)\n%-44s", (int)T, "positions"); const int NS[] = {1, 2, 3, 4, 5, 6, 8, 12, 16}; for (int n : NS) printf("%14d", n); printf("\n"); std::vector<double> t[2][2][MOST + 1];
        for (int k = 0; k < 8; k++) for (int near = 1; near >= 0; near--) for (int n : NS) for (int way = 0; way < 2; way++) { j.unit = way, j.near = near, j.n = n, j.times = near ? 8 : 1; const double v = j.pass(); if (k) t[near][way][n].push_back(v); }
        for (int near = 1; near >= 0; near--) for (int way = 0; way < 2; way++) { printf("%-44s", way ? (near ? "matrix unit, weights in the second cache" : "matrix unit, weights in memory") : (near ? "vector units, weights in the second cache" : "vector units, weights in memory")); for (int n : NS) { std::vector<double> &v = t[near][way][n]; std::sort(v.begin(), v.end()); printf("%6.0f (%5.0f)", v[v.size() / 2], v[0]); } printf("\n"); }
#endif
    }
    enum { OUT = 128 * 2 * T, N = 512 }; Arena A; uint8_t *w = weights((size_t)OUT / 128 * G); std::vector<float> x((size_t)N * IN); for (float &v : x) v = ((int)(next() % 2001) - 1000) * ((next() & 63) ? .001f : .004f);
    Sums few; few.make(A, IN, N); apple::Columns many; many.make(A, IN, N); for (int i = 0; i < N; i++) few.put(i, 0, &x[(size_t)i * IN], IN), many.put(i, &x[(size_t)i * IN]);
    float *y[2] = {A.take<float>((size_t)N * OUT), A.take<float>((size_t)N * OUT)};
    struct Job { const uint8_t *w; const Sums *few; const apple::Columns *many; float **y; int way, n, threads, times; } job = {w, &few, &many, y, 0, N, T, 1};
    const auto work = [](void *c, int t) { Job &j = *(Job *)c; const int panels = OUT / 128, a = panels * t / j.threads, z = panels * (t + 1) / j.threads; if (t < j.threads) for (int i = 0; i < j.times; i++) if (j.way) apple::triples(j.w, a, z, *j.many, j.n, j.y[1] + a * 128, OUT); else triples(j.w, a, z, *j.few, j.n, j.y[0] + a * 128, OUT); };
    bool same = true; for (int n : {17, 40, 70, 200, (int)N}) { job.n = n; for (int way = 0; way < 2; way++) job.way = way, pool.run(work, &job); same &= !memcmp(y[0], y[1], (size_t)n * OUT * 4); } printf("Long passes: %s\n", same ? "the same numbers" : "OTHER NUMBERS"); job.n = N; good &= same;
#ifndef ONLY_NUMBERS
    for (int threads = 1; threads <= T; threads *= 2) for (int way = 0; way < 2; way++) {
        job.way = way, job.threads = threads, job.times = 1; double best = 1e9; for (int k = 0; k < 6; k++) { const double t = now(); pool.run(work, &job); const double d = (now() - t) / job.times; if (k) best = std::min(best, d); job.times = std::max(1, (int)(.3 / std::max(d, 1e-6))); }
        printf("%s, %d threads: %5.2f billion products of a weight and an input in a millisecond; the weights of Qwen 3.8 27B for 512 tokens: %5.2f s\n", way ? "matrix unit " : "vector units", threads, (double)N * IN * OUT / best * 1e-12, 25.6e9 * 512 / ((double)N * IN * OUT / best));
    }
#endif
    fflush(stdout); _exit(!good);
}
