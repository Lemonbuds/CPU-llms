// The matrix unit of Apple's processors (../inkling/apple.h) against the vector units of their cores for passes that read a text, on made-up weights of three
// values: the same numbers? how fast? 0.2 GB of memory, 10 seconds.
//   clang++ -O3 -mcpu=apple-m1 -std=c++20 -DTHREADS=8 -DMODEL_LAYOUT='"../bonsai/layout.h"' -o apple apple.cpp && ./apple
// Elsewhere on ARM, only for the numbers: -DAPPLE_IN_SOFTWARE -DONLY_NUMBERS.
#include "../inkling/triple.h"

enum { IN = 5120, G = IN / 128, OUT = 128 * 2 * T, N = 512 };
static unsigned seed = 7; static unsigned next() { seed = seed * 1664525 + 1013904223; return seed >> 8; }
static uint8_t *weights(size_t groups) {                                           // in the order of the file. A group: 128 scales, then for each of 11 steps the signs of 64 codes for 8 bands and the codes of two bands in a byte
    uint8_t *w = (uint8_t *)big(groups * TRIPLE_LINES * 64);
    for (size_t g = 0; g < groups; g++) { uint8_t *p = w + g * TRIPLE_LINES * 64; for (int i = 0; i < 128; i++, p += 2) { const float16_t h = (float16_t)(.01f + next() % 1000 * 1e-5f); memcpy(p, &h, 2); } for (int v = 0; v < TRIPLE_STEPS; v++) { for (int i = 0; i < 64; i++) *p++ = (uint8_t)next(); for (int i = 0; i < 256; i++) *p++ = (uint8_t)(next() % 14 | next() % 14 << 4); } }
    return w;
}
using namespace apple;
struct Job { const uint8_t *w; const Sums *few; const Columns *many; float *y[2]; int unit = 0, n = N, threads = T, times = 1; };
static void work(void *c, int t) {
    Job &j = *(Job *)c; const int panels = OUT / 128, a = panels * t / j.threads, z = panels * (t + 1) / j.threads; if (t >= j.threads) return; float *const to = j.y[j.unit] + a * 128;
    for (int i = 0; i < j.times; i++) if (j.unit) triples(j.w, a, z, *j.many, j.n, to, OUT); else triples(j.w, a, z, *j.few, j.n, to, OUT);
}
int main() {
    setvbuf(stdout, 0, _IOLBF, 0); if (!tiles_on()) return 1; if (!there()) { printf("This processor has no such unit: its first instruction is refused.\n"); return 1; } static Pool pool; pool.start();
    Arena A; uint8_t *w = weights((size_t)OUT / 128 * G); std::vector<float> x((size_t)N * IN); for (float &v : x) v = ((int)(next() % 2001) - 1000) * ((next() & 63) ? .001f : .004f);
    Sums few; few.make(A, IN, N); Columns many; many.make(A, IN, N); for (int i = 0; i < N; i++) few.put(i, 0, &x[(size_t)i * IN], IN), many.put(i, &x[(size_t)i * IN]);
    Job job = {w, &few, &many, {A.take<float>((size_t)N * OUT), A.take<float>((size_t)N * OUT)}}; float *const *const y = job.y; bool same = true;
    for (int n : {17, 40, 70, 200, (int)N}) { job.n = n; for (job.unit = 0; job.unit < 2; job.unit++) pool.run(work, &job); if (memcmp(y[0], y[1], (size_t)n * OUT * 4)) same = false, printf("%d positions: OTHER NUMBERS\n", n); }
    printf("Passes that read: %s\n", same ? "the same numbers" : "OTHER NUMBERS");
#ifndef ONLY_NUMBERS
    printf("Seconds for all weights of Qwen 3.8 27B and 512 tokens, the middle of 9 turns (the best)\n%-26s", "tokens in a pass, threads"); const int SIZES[][2] = {{512, 1}, {512, 2}, {512, 4}, {512, T}, {64, T}, {32, T}}; enum { S = sizeof SIZES / sizeof *SIZES }; for (auto &z : SIZES) printf("%10d, %d   ", z[0], z[1]); printf("\n"); std::vector<double> t[2][S];
    for (int k = 0; k < 10; k++) for (int z = 0; z < S; z++) for (int unit = 0; unit < 2; unit++) {
        job.unit = unit, job.n = SIZES[z][0], job.threads = SIZES[z][1], job.times = (unit ? 4 : 2) * job.threads * 512 / job.n; const double at = now(); pool.run(work, &job); if (k) t[unit][z].push_back((now() - at) / (job.times * job.n / 512.) * 25.6e9 / ((double)IN * OUT)); }
    for (int unit = 0; unit < 2; unit++) { printf("%-26s", unit ? "matrix unit" : "vector units of the cores"); for (auto &v : t[unit]) { std::sort(v.begin(), v.end()); printf("%6.2f (%5.2f)  ", v[v.size() / 2], v[0]); } printf("\n"); }
#endif
    fflush(stdout); _exit(!same);
}
