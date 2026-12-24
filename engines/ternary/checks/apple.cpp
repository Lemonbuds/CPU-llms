// The matrix unit of Apple's processors (../inkling/apple.h) against the vector units of their cores, on made-up weights of three values: the same numbers? how fast? Half a minute.
//   clang++ -O3 -mcpu=apple-m1 -std=c++20 -DTHREADS=8 -DMODEL_LAYOUT='"../bonsai/layout.h"' -o apple apple.cpp && ./apple
// Elsewhere on ARM, only for the numbers: -DAPPLE_IN_SOFTWARE -DONLY_NUMBERS.
#include "../inkling/triple.h"

int main() {
    enum { IN = 5120, OUT = 128 * 2 * T, N = 512 }; Arena A; if (!tiles_on()) return 1; if (!apple::there()) { printf("This processor has no such unit: its first instruction is refused.\n"); return 1; }
    uint8_t *w = (uint8_t *)big(matrix_of(TRIPLE, OUT, IN)); std::vector<float> x((size_t)N * IN); unsigned s = 7; const auto next = [&] { s = s * 1664525 + 1013904223; return s >> 8; };
    for (float &v : x) v = ((int)(next() % 2001) - 1000) * ((next() & 63) ? .001f : .004f);
    for (size_t at = 0; at < matrix_of(TRIPLE, OUT, IN); at += TRIPLE_LINES * 64) {      // a group: 128 scales, then for each of 11 steps the signs of 64 codes for 8 bands and the codes of two bands in a byte
        for (int i = 0; i < 128; i++) { const float16_t h = (float16_t)(.01f + next() % 1000 * 1e-5f); memcpy(w + at + 2 * i, &h, 2); }
        for (int v = 0; v < TRIPLE_STEPS; v++) { uint8_t *p = w + at + 256 + 320 * v; for (int i = 0; i < 64; i++) p[i] = (uint8_t)next(); for (int i = 64; i < 320; i++) p[i] = (uint8_t)(next() % 14 | next() % 14 << 4); }
    }
    Sums few; few.make(A, IN, N); apple::Columns many; many.make(A, IN, N); for (int i = 0; i < N; i++) few.put(i, 0, &x[(size_t)i * IN], IN), many.put(i, &x[(size_t)i * IN]);
    float *y[2] = {A.take<float>((size_t)N * OUT), A.take<float>((size_t)N * OUT)}; Pool pool; pool.start();
    struct Job { const uint8_t *w; const Sums *few; const apple::Columns *many; float **y; int way, n, threads, times; } job = {w, &few, &many, y, 0, N, T, 1};
    const auto work = [](void *c, int t) { Job &j = *(Job *)c; const int panels = OUT / 128, a = panels * t / j.threads, z = panels * (t + 1) / j.threads; if (t < j.threads) for (int i = 0; i < j.times; i++) if (j.way) apple::triples(j.w, a, z, *j.many, j.n, j.y[1] + a * 128, OUT); else triples(j.w, a, z, *j.few, j.n, j.y[0] + a * 128, OUT); };
    bool same = true; for (int n : {17, 40, 70, 200, (int)N}) { job.n = n; for (int way = 0; way < 2; way++) job.way = way, pool.run(work, &job); same &= !memcmp(y[0], y[1], (size_t)n * OUT * 4); } printf("Do both ways give the same numbers? %s\n", same ? "yes" : "NO"); job.n = N;
#ifndef ONLY_NUMBERS
    for (int threads = 1; threads <= T; threads *= 2) for (int way = 0; way < 2; way++) {
        job.way = way, job.threads = threads, job.times = 1; double best = 1e9; for (int k = 0; k < 6; k++) { const double t = now(); pool.run(work, &job); const double d = (now() - t) / job.times; if (k) best = std::min(best, d); job.times = std::max(1, (int)(.3 / std::max(d, 1e-6))); }
        printf("%s, %d threads: %5.2f billion products of a weight and an input in a millisecond; the weights of Qwen 3.8 27B for 512 tokens: %5.2f s\n", way ? "matrix unit " : "vector units", threads, (double)N * IN * OUT / best * 1e-12, 25.6e9 * 512 / ((double)N * IN * OUT / best));
    }
#endif
    fflush(stdout); _exit(!same);
}
