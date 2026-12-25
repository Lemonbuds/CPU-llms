// Test of far.h.   usage: test_far [PREFIX SLOTS QUERY_POSITIONS HEADS [STEP]]
// Without arguments on made-up keys, values and queries whose range grows along the context, so that the grids have to follow. Or on those of a layer:
// PREFIX.k, .v: floats [slot][128]; PREFIX.q: [position][16 heads][128], the last positions, every STEP-th is taken; PREFIX.grid: the arguments of make_grid.
//
// The slots enter the cache one after another, as in the engine. The answer in double precision against (a) the kernel, (b) the same integers without
// rounding of the weights: what the grids cost alone. The queries stand at the end of the slots, each sees itself and what is before it, but not one slot in
// seven of the last unit (branches of a draft tree). Two calls share the old slots. Then: every query in another place of the call, some alone, and all with
// parts of the work given away at random moments to another thread's memory must give the same bits. Fails if they do not, or if the kernel adds half as much
// again to the error of the grids.
#include "far.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
static std::vector<float> file(const std::string &n) { FILE *f = fopen(n.c_str(), "rb"); if (!f) { perror(n.c_str()); exit(1); } fseek(f, 0, SEEK_END); std::vector<float> x(ftell(f) / 4); rewind(f); if (fread(x.data(), 4, x.size(), f) != x.size()) exit(1); fclose(f); return x; }
struct Data { std::vector<float> k, v, q, grid; };
static Data made_up(int slots, int positions) {
    using far_::HD; std::mt19937 rng(1); std::normal_distribution<float> normal; Data d; d.k.resize((size_t)slots * HD); d.v.resize(d.k.size()); d.q.resize((size_t)positions * 16 * HD); d.grid.assign(6 * HD, 0);
    float mean[HD], mix[24][HD], size[HD]; for (int i = 0; i < HD; i++) { mean[i] = .65f * normal(rng); size[i] = expf(.5f * normal(rng)); for (auto &m : mix) m[i] = .2f * normal(rng); }
    const auto norm = [](float *x, float to) { float s = 1e-3f; for (int i = 0; i < HD; i++) s += x[i] * x[i]; for (int i = 0; i < HD; i++) x[i] *= to / sqrtf(s / HD); };
    for (int j = 0; j < slots; j++) {
        float *k = &d.k[(size_t)j * HD], *v = &d.v[(size_t)j * HD]; for (int i = 0; i < HD; i++) k[i] = mean[i] + .3f * normal(rng), v[i] = size[i] * normal(rng) * (rng() % 5000 ? 1 : 4);
        for (auto &m : mix) { const float z = normal(rng); for (int i = 0; i < HD; i++) k[i] += z * m[i]; }
        for (int i = 0; i < 3; i++) k[40 * i] *= 1 + 4.f * j / slots;
        norm(k, 1);
    }
    for (size_t n = 0; n < d.q.size(); n += HD) { float *q = &d.q[n]; for (int i = 0; i < HD; i++) q[i] = .8f * normal(rng); for (int r = 0; r < 3; r++) { const float *k = &d.k[(size_t)(rng() % slots) * HD]; for (int i = 0; i < HD; i++) q[i] += .6f * (k[i] - mean[i]); } norm(q, 3.87f); }
    const int early = 2000; for (int i = 0; i < HD; i++) {
        float *g = &d.grid[i]; for (int j = 0; j < early; j++) g[0] += d.k[(size_t)j * HD + i] / early;
        for (int j = 0; j < early; j++) { const float x = d.k[(size_t)j * HD + i] - g[0]; g[HD] = std::max(g[HD], fabsf(x)); g[2 * HD] += x * x / early; g[5 * HD] = std::max(g[5 * HD], fabsf(d.v[(size_t)j * HD + i])); }
        g[2 * HD] = sqrtf(g[2 * HD]); g[4 * HD] = 3.87f;
    }
    return d;
}
template <class X> static X *zeros(size_t n) { X *p = (X *)aligned_alloc(4096, (n * sizeof(X) + 4095) & ~4095ul); memset((void *)p, 0, n * sizeof(X)); return p; }
int main(int argc, char **argv) {
    using namespace far_; const bool real = argc > 4; const std::string pre = real ? argv[1] : "made up"; const int P = real ? atoi(argv[3]) : 16, H = real ? atoi(argv[4]) : 8, step = argc > 5 ? atoi(argv[5]) : 1; if (!tiles_on()) { puts("no AMX"); return 1; }
    const Data data = real ? Data{file(pre + ".k"), file(pre + ".v"), file(pre + ".q"), file(pre + ".grid")} : made_up(20000, 16);
    const auto &k = data.k, &v = data.v, &q = data.q, &s = data.grid; const int N = std::min((int)(k.size() / HD), real ? atoi(argv[2]) : 1 << 20) / SLOTS * SLOTS, units = N / SLOTS, nq = P * H;
    Cache c; c.ring = 704; c.keys = zeros<uint16_t>((size_t)c.ring * HD); c.values = zeros<uint16_t>((size_t)c.ring * HD); c.units = zeros<int8_t>((size_t)units * UNIT); make_grid(c.grid, &s[0], &s[128], &s[256], &s[512], &s[640]);
    const Grid first = c.grid; int changes = 0, older = 0; for (int j = 0; j < N; j++) { put(c, j, &k[(size_t)j * HD], &v[(size_t)j * HD]); if ((j + 1) % FAR == 0 && j + 1 < N) changes += age(c, older), older += FAR; }
    double coarser[2] = {}; for (int d = 0; d < HD; d++) coarser[0] = std::max(coarser[0], (double)first.k[d] / c.grid.k[d]), coarser[1] = std::max(coarser[1], (double)first.v[d] / c.grid.v[d]);
    std::vector<float> qq((size_t)nq * HD); const int all = (int)(q.size() / HD / 16); for (int h = 0; h < H; h++) for (int p = 0; p < P; p++) memcpy(&qq[(size_t)(h * P + p) * HD], &q[((size_t)(all - 1 - step * p) * 16 + h) * HD], HD * 4);
    Work *W = new (zeros<char>(sizeof(Work))) Work, *W2 = new (zeros<char>(sizeof(Work))) Work; const Work *both[2] = {W, W2}; const int old = older / SLOTS, half = old / BLOCK / 2 * BLOCK;
    const auto sees = [&](int i, int j) { const int p = i % P; return j < (units - 1) * SLOTS || (j <= N - 1 - p && j % 7 != 3); };                       // query i, slot j
    const auto run = [&](const float *x, int n, const int *who, float *out) {
        std::vector<uint64_t> see(n); queries(*W, c.grid, x, n); queries(*W2, c.grid, x, n);
        for (int u = old; u < units; u++) { for (int i = 0; i < n; i++) { see[i] = 0; for (int s = 0; s < SLOTS; s++) see[i] |= (uint64_t)sees(who[i], u * SLOTS + s) << s; } near(*W, c, u, see.data(), n, 0, n); }
        far(*W, c.units, half, old - half); far(*W2, c.units, 0, half); finish(c.grid, both, 2, out, 0, n);
    };
    std::vector<int> who(nq); for (int i = 0; i < nq; i++) who[i] = i; std::vector<float> got((size_t)nq * HD); run(qq.data(), nq, who.data(), got.data()); const long exceptions = W->exceptions + W2->exceptions; std::vector<float> total(nq); int scaled = 0; for (int i = 0; i < nq; i++) total[i] = W->total[i] + W2->total[i], scaled += (W->factor[i] & 0xffff) != FACTOR;
    double e1 = 0, e2 = 0, m1 = 0, m2 = 0, t1 = 0, n1 = 0; std::vector<double> o(HD), a(HD), b(HD); const std::vector<float> octave(W->octave, W->octave + nq);
#pragma omp parallel for num_threads(4) firstprivate(o, a, b) reduction(+ : e1, e2, t1, n1) reduction(max : m1, m2)
    for (int i = 0; i < nq; i++) {
        double S = 0, S2 = 0; std::fill(o.begin(), o.end(), 0.); std::fill(b.begin(), b.end(), 0.); std::vector<double> w(N), w2(N); int iq[HD]; for (int d = 0; d < HD; d++) iq[d] = (int)lrintf(qq[(size_t)i * HD + d] * SCORE / c.grid.k[d] * octave[i]);
        for (int j = 0; j < N; j++) { if (!sees(i, j)) { w[j] = w2[j] = 0; continue; } double t = 0; int u = 0; for (int d = 0; d < HD; d++) { t += (double)qq[(size_t)i * HD + d] * (k[(size_t)j * HD + d] - c.grid.mean[d]); if (j < older) u += iq[d] * c.units[(size_t)(j / SLOTS) * UNIT + key_place(j % SLOTS, d)]; } w[j] = exp(t / sqrt((double)HD)); w2[j] = j < older ? exp2(u / (double)octave[i]) : w[j]; S += w[j]; S2 += w2[j]; if (j >= older) n1 += w[j] / nq; }
        for (int j = 0; j < N; j++) for (int d = 0; d < HD; d++) o[d] += w[j] / S * v[(size_t)j * HD + d], b[d] += w2[j] / S2 * (j < older ? c.units[(size_t)(j / SLOTS) * UNIT + value_place(j % SLOTS, d)] / c.grid.v[d] : v[(size_t)j * HD + d]);
        double x1 = 0, x2 = 0, n = 0; for (int d = 0; d < HD; d++) { a[d] = got[(size_t)i * HD + d]; n += o[d] * o[d]; x1 += (a[d] - o[d]) * (a[d] - o[d]); x2 += (b[d] - o[d]) * (b[d] - o[d]); }
        e1 += x1 / n; e2 += x2 / n; m1 = std::max(m1, x1 / n); m2 = std::max(m2, x2 / n); t1 += log(total[i] / S);
    }
    printf("%s, %d slots, %d queries: squared error of the output, relative: mean %.2e worst %.2e (grids alone: %.2e, %.2e); log of the total's ratio %.4f; exceptions a query %.1f; grids changed %d times, keys at most %.1f and values %.1f times coarser; %d queries with a scale of their own\n",
           pre.c_str(), N, nq, e1 / nq, m1, e2 / nq, m2, t1 / nq, exceptions / (double)nq, changes, coarser[0], coarser[1], scaled);
    int wrong = 0; std::vector<float> one(HD), other((size_t)nq * HD), mixed((size_t)nq * HD); std::vector<int> order(nq); for (int i = 0; i < nq; i++) order[i] = (i * 37 + 11) % nq;
    for (int i = 0; i < nq; i++) memcpy(&mixed[(size_t)i * HD], &qq[(size_t)order[i] * HD], HD * 4);
    run(mixed.data(), nq, order.data(), other.data()); for (int i = 0; i < nq; i++) wrong += memcmp(&other[(size_t)i * HD], &got[(size_t)order[i] * HD], HD * 4) != 0;
    for (int i = 0; i < nq; i += 5) run(&qq[(size_t)i * HD], 1, &i, one.data()), wrong += memcmp(one.data(), &got[(size_t)i * HD], HD * 4) != 0;
    if (wrong) printf("   results that depend on the company of a query: %d of %d\n", wrong, nq + (nq + 4) / 5);
    if (apple::there()) {                                                         // the same without Apple's matrix unit
        int differ = 0; apple::off = true; run(qq.data(), nq, who.data(), other.data()); apple::off = false; for (int i = 0; i < nq; i++) differ += memcmp(&other[(size_t)i * HD], &got[(size_t)i * HD], HD * 4) != 0;
        printf("   without Apple's matrix unit %d of %d results differ\n", differ, nq); wrong += differ;
    }
    Work *W3 = new (zeros<char>(sizeof(Work))) Work; std::mt19937 dice(2); int given = 0, off = 0;
    for (int turn = 0; turn < 6; turn++) {
        std::vector<uint64_t> see(nq); for (Work *w : {W, W2}) queries(*w, c.grid, qq.data(), nq);
        for (int u = old; u < units; u++) { for (int i = 0; i < nq; i++) { see[i] = 0; for (int s = 0; s < SLOTS; s++) see[i] |= (uint64_t)sees(i, u * SLOTS + s) << s; } near(*W, c, u, see.data(), nq, 0, nq); }
        std::vector<Share> parts{begin(*W, c.units, half, old - half), begin(*W2, c.units, 0, half)};
        while (parts.size()) { Share m = parts.back(); parts.pop_back(); far_::run(*W3, m, [&](Share &x, float) { const int n = (x.to - x.from) / 32; if (n > 1 && x.block < x.blocks && dice() % 8 == 0) { Share y = x; y.from = x.to -= 32 * (1 + dice() % (n - 1)); parts.push_back(y); given++; } }); }
        finish(c.grid, both, 2, other.data(), 0, nq); for (int i = 0; i < nq; i++) off += memcmp(&other[(size_t)i * HD], &got[(size_t)i * HD], HD * 4) != 0;
    }
    printf("   shared out: %d parts given away, %d of %d results differ\n", given, off, 6 * nq); wrong += off + !given;
    // One thread after the other: each goes on from the memory of the one before it, after any number of blocks.
    int turns = 0; off = 0;
    for (int turn = 0; turn < 3; turn++) {
        std::vector<uint64_t> see(nq); for (Work *w : {W, W2}) queries(*w, c.grid, qq.data(), nq);
        for (int u = old; u < units; u++) { for (int i = 0; i < nq; i++) { see[i] = 0; for (int s = 0; s < SLOTS; s++) see[i] |= (uint64_t)sees(i, u * SLOTS + s) << s; } near(*W, c, u, see.data(), nq, 0, nq); }
        Share m = begin(*W, c.units, half, old - half); Work *mine = W, *next = W3; far(*W2, c.units, 0, half);
        for (;;) { const int stop = std::min(m.blocks, m.block + 1 + (int)(dice() % 7)); far_::run(*mine, m, [&](Share &x, float) { if (x.block == stop) x.block = x.blocks; }); if (stop == m.blocks) break; m = go_on(*next, *mine, nq, c.units, half, old - half, stop); std::swap(mine, next); turns++; }
        const Work *parts[2] = {mine, W2}; finish(c.grid, parts, 2, other.data(), 0, nq); for (int i = 0; i < nq; i++) off += memcmp(&other[(size_t)i * HD], &got[(size_t)i * HD], HD * 4) != 0;
    }
    printf("   one after the other: %d times, %d of %d results differ\n", turns, off, 3 * nq); wrong += off + !turns;
    return wrong != 0 || e1 > 1.5 * e2;
}
