// Test of halves.h and sample.h on made-up keys, values and queries whose range grows along the context, so that grids and steps have to follow.
//
// 1. The same slots enter two caches one after another, as in the engine: one of bytes, one in halves. Now and then both go back some way and read on, or the one in
//    halves becomes bytes and comes back. Their numbers must be equal all the time, and steps must depend on the numbers alone.
// 2. The kernel, with parts of the work given away at random moments, and the plain version of it must give the same bits, for few and many lots, and so must
//    every query in another place of the call or alone.
// 3. The means are compared with those over all slots. The checksums must be the same for every processor.
// 4. The same for keys and queries whose sums leave 16 bits: sample_apple.h has to see that.
#include "far.h"
#include <cstdio>
#include <cstdlib>
#include <random>
using namespace far_;

#ifndef READ
enum { READ = 20480, ASKED = 144 };                                                // slots and queries; for an emulator -DREAD=6144 -DASKED=48
#endif

// std::fma wherever a product is added: which of them a compiler joins by itself differs from processor to processor.
static float norm_of(const float *x) { float s = 1e-3f; for (int i = 0; i < HD; i++) s = std::fma(x[i], x[i], s); return sqrtf(s / HD); }
template <class X> static X *zeros(size_t n) { X *p = (X *)aligned_alloc(4096, (n * sizeof(X) + 4095) & ~(size_t)4095); memset((void *)p, 0, n * sizeof(X)); return p; }
static uint64_t checksum(const void *p, size_t n, uint64_t h = 1469598103934665603ull) { for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t *)p)[i]) * 1099511628211ull; return h; }

struct Data { std::vector<float> k, v, q; float grid[6][HD] = {}; };
static Data made_up(int slots, int queries) {
    std::mt19937 rng(1);
    const auto normal = [&] { float s = 0; for (int i = 0; i < 12; i++) s += (float)(rng() >> 8) / (1 << 24); return s - 6; };      // the same numbers with every library
    Data d;
    d.k.resize((size_t)slots * HD), d.v.resize(d.k.size()), d.q.resize((size_t)queries * HD);
    float mean[HD], mix[24][HD], size[HD];
    for (int i = 0; i < HD; i++) { mean[i] = .65f * normal(), size[i] = .5f + fabsf(normal()); for (auto &m : mix) m[i] = .2f * normal(); }
    for (int j = 0; j < slots; j++) {
        float *const k = &d.k[(size_t)j * HD], *const v = &d.v[(size_t)j * HD];
        for (int i = 0; i < HD; i++) k[i] = std::fma(.3f, normal(), mean[i]), v[i] = size[i] * normal(), v[i] *= rng() % 5000 ? 1 : 4;
        for (auto &m : mix) { const float z = normal(); for (int i = 0; i < HD; i++) k[i] = std::fma(z, m[i], k[i]); }
        for (int i = 0; i < 3; i++) k[40 * i] *= 1 + (float)(4 * j) / slots;
        const float n = norm_of(k);
        for (int i = 0; i < HD; i++) k[i] /= n;
    }
    for (int j = 0; j < queries; j++) {
        float *const q = &d.q[(size_t)j * HD];
        for (int i = 0; i < HD; i++) q[i] = .8f * normal();
        for (int r = 0; r < 3; r++) { const float *const k = &d.k[(size_t)(rng() % slots) * HD]; for (int i = 0; i < HD; i++) q[i] = std::fma(.6f, k[i] - mean[i], q[i]); }
        const float n = norm_of(q) / (j % 11 == 5 ? 12.f : j % 7 == 3 ? 1.f : 3.87f);        // some need other units
        for (int i = 0; i < HD; i++) q[i] /= n;
    }
    const int early = 2000;
    auto &g = d.grid;                                                             // the arguments of make_grid
    for (int i = 0; i < HD; i++) {
        for (int j = 0; j < early; j++) g[0][i] += d.k[(size_t)j * HD + i] / early;
        for (int j = 0; j < early; j++) { const float x = d.k[(size_t)j * HD + i] - g[0][i]; g[1][i] = std::max(g[1][i], fabsf(x)), g[2][i] = std::fma(x, x / early, g[2][i]), g[5][i] = std::max(g[5][i], fabsf(d.v[(size_t)j * HD + i])); }
        g[2][i] = sqrtf(g[2][i]), g[4][i] = 3.87f;
    }
    return d;
}

static void open_cache(Cache &c, const Data &d, int slots) {
    c.ring = 2752, c.keys = zeros<uint16_t>((size_t)c.ring * HD), c.values = zeros<uint16_t>((size_t)c.ring * HD), c.units = zeros<int8_t>((size_t)slots * 2 * HD);
    make_grid(c.grid, d.grid[0], d.grid[1], d.grid[2], d.grid[4], d.grid[5]);
    memcpy(c.halves.most, d.grid[1], HD * 4), memcpy(c.halves.most + HD, d.grid[5], HD * 4);
    steps_for(c, 0, c.halves.steps);
}
static bool alike(const Cache &a, const Cache &b, int slots) {
    if (memcmp(&a.grid, &b.grid, sizeof a.grid)) return false;
    for (int s = 0; s < slots; s++) for (int i = 0; i < 2 * HD; i++) if (number_of(a, s, i) != number_of(b, s, i)) return false;
    return true;
}
// Reads the slots into both caches with steps back; returns how many slots are in 8 bits.
static int read_both(const Data &d, int slots, Cache &bytes, Cache &halves, int &wrong) {
    std::mt19937 dice(3);
    int n = 0, border = 0, backs = 0, changes = 0, turns = 0;
    const auto check = [&] {
        Steps steps;
        std::vector<uint8_t> top(2 * HD);
        std::vector<int> most(2 * HD);
        for (int i = 0; i < 2 * HD; i++) most[i] = std::min(127, (int)(halves.halves.most[i] * step(halves.grid, i)));
        for (int b = 0; b < border / FAR; b++) { largest(bytes.units + (size_t)b * FAR * 2 * HD, top.data()); for (int i = 0; i < 2 * HD; i++) most[i] = std::max(most[i], (int)top[i]); }
        steps.set(most.data());
        wrong += !alike(bytes, halves, border) || (halves.halves.on && memcmp(steps.of, halves.halves.steps.of, sizeof steps.of));
    };
    halves.halves.on = true;
    while (n < slots) {
        for (Cache *c : {&bytes, &halves}) put(*c, n, &d.k[(size_t)n * HD], &d.v[(size_t)n * HD]);
        if (++n % FAR) continue;
        if (n < slots) { const bool a = age(bytes, border), b = age(halves, border); changes += a, wrong += a != b, border += FAR; }
        if (dice() % 3 == 0) check();
        if (dice() % 9 == 0) { to_bytes(halves), turns++, check(), to_halves(halves, border), check(); }
        if (dice() % 5 == 0 && border >= 4 * FAR && n < slots) {                  // back by one to three steps, as far as the ring reaches
            n = border -= FAR * (1 + dice() % 3), backs++;
            finer(bytes, border), finer(halves, border), check();
        }
    }
    check();
    printf("%d slots, %d in 8 bits: %d steps back, %d times to bytes and back, grids changed %d times; %d differences\n", n, border, backs, turns, changes, wrong);
    return border;
}

int main() {
    if (!tiles_on()) { puts("no AMX"); return 1; }
    enum { N = READ, NQ = ASKED, SHARP = 48 };
    const Data d = made_up(N, NQ);
    Cache bytes, c;
    open_cache(bytes, d, N), open_cache(c, d, N);
    int wrong = 0;
    const int border = read_both(d, N, bytes, c, wrong), units = border / SLOTS, half = units / BLOCK / 2 * BLOCK;
    const Steps &steps = c.halves.steps;
    printf("a slot in halves: numbers %016llx\n", (unsigned long long)checksum(c.units, (size_t)border * 2 * HD));

    Work *const W = new (zeros<Work>(1)) Work;
    Asked *const A = new (zeros<Asked>(1)) Asked;
    Desk *const D = new (zeros<Desk>(1)) Desk;
    Taken *const parts[2] = {new (zeros<Taken>(1)) Taken, new (zeros<Taken>(1)) Taken};
    std::mt19937 dice(2);
    const auto prepare = [&](const float *q, int nq, float lots) {
        for (int i = 0; i < nq; i += 24) own_queries(*W, c.grid, q, i, std::min(nq, i + 24)), ask(*A, *W, steps, i, std::min(nq, i + 24));      // in shares that end inside a group of 16
        std::vector<uint64_t> all(nq, ~0ull);
        for (int u = units; u < N / SLOTS; u++) near(*W, c, u, all.data(), nq, 0, nq);
        for (int i = 0; i < nq; i += 24) { const int to = std::min(nq, i + 24); guess(*A, *W, (const uint8_t *)c.units, 0, units, i, to), cut(*A, *W, steps, lots, i, to); }
        A->nobody(nq);
        for (Taken *p : parts) p->clear(0, (nq + 31) & ~31);
    };
    const auto share = [&](int p, int nq) { return Look{A, parts[p], (const uint8_t *)c.units, &steps, 7, p ? 0 : half, (p ? half : units - half) / BLOCK, 0, 0, (nq + 31) & ~31}; };
    const auto run = [&](const float *q, int nq, float lots, bool plain, float *out) {      // returns how many parts were given away
        int given = 0;
        prepare(q, nq, lots);
        for (int p = 0; p < 2; p++) {
            std::vector<Look> left{share(p, nq)};
            while (left.size()) {
                Look m = left.back();
                left.pop_back();
                while (m.block < m.blocks) {
                    if (plain) { look_plainly(m, [](Look &) { return false; }); continue; }
                    look(m, *D, [&](Look &) { return dice() % 16 == 0; });
                    const int n = (m.to - m.from) / 32;
                    if (m.block < m.blocks && n > 1 && dice() % 2) { Look y = m; y.from = m.to -= 32 * (1 + dice() % (n - 1)); left.push_back(y), given++; }
                }
            }
        }
        sampled_means(c.grid, steps, *A, *W, parts, 2, out, 0, nq);
        return given;
    };
    std::vector<float> truth((size_t)NQ * HD), want(truth.size()), got(truth.size());
    for (int i = 0; i < NQ; i++) {                                                // all slots, in float
        const float *const q = &d.q[(size_t)i * HD];
        std::vector<double> sum(HD);
        double total = 0;
        for (int s = 0; s < N; s++) {
            double z = 0;
            for (int j = 0; j < HD; j++) z += q[j] * SCORE * (s < border ? number(bytes, s, j) / c.grid.k[j] : d.k[(size_t)s * HD + j] - c.grid.mean[j]);
            const double w = exp2(z);
            total += w;
            for (int j = 0; j < HD; j++) sum[j] += w * (s < border ? number(bytes, s, HD + j) / c.grid.v[j] : d.v[(size_t)s * HD + j]);
        }
        for (int j = 0; j < HD; j++) truth[(size_t)i * HD + j] = (float)(sum[j] / total);
    }
    for (const float lots : {4.f, 64.f, 1024.f, 20000.f, 1e6f, 1e12f}) {
        run(d.q.data(), NQ, lots, true, want.data());
        long light = 0;
        double whole = 0, error = 0, all = 0;
        for (const Taken *p : parts) for (int i = 0; i < NQ; i++) light += p->count[i];
        const auto same = [&](int i, const float *x) { const bool y = !memcmp(x, &want[(size_t)i * HD], HD * 4); wrong += !y; return y; };
        for (int i = 0; i < NQ; i++) for (const Taken *p : parts) whole += p->heavy[i] / A->worth[i];
        for (size_t i = 0; i < truth.size(); i++) error += (want[i] - truth[i]) * (want[i] - truth[i]), all += truth[i] * truth[i];
        int given = 0, off = 0;
        for (int again = 0; again < 4; again++) {
#if APPLE_UNIT
            apple::off = again == 1, apple::strict = again < 2 ? 0 : again == 2 ? 24000 : 48000;      // with the matrix unit, without it, and with more and more of its cells taken for wrong ones
#endif
            given += run(d.q.data(), NQ, lots, false, got.data());
            for (int i = 0; i < NQ; i++) off += !same(i, &got[(size_t)i * HD]);
        }
#if APPLE_UNIT
        apple::strict = 0;
#endif
        std::vector<int> order(NQ);
        std::vector<float> mixed(truth.size());
        for (int i = 0; i < NQ; i++) order[i] = (i * 37 + 11) % NQ, memcpy(&mixed[(size_t)i * HD], &d.q[(size_t)order[i] * HD], HD * 4);
        for (const int most : {(int)NQ, 77, 40, 33, 16, 1}) {
            const int nq = std::min(most, (int)NQ);
            run(mixed.data(), nq, lots, false, got.data());
            for (int i = 0; i < nq; i++) off += !same(order[i], &got[(size_t)i * HD]);
        }
        printf("%7.0e lots: %7.1f slots of less than a lot and %7.2e lots in larger ones for a query; squared error %.2e, relative; %3d parts given away; %d differences; means %016llx\n",
               lots, light / (double)NQ, whole / NQ, error / all, given, off, (unsigned long long)checksum(want.data(), want.size() * 4));
    }
    // Two keys with all their upper halves at an end, in units that guess() does not look at, and queries along them or against them.
    const auto sign = [](int k, int j) { return (j * 7919 + k * 104729) >> 5 & 1 ? 1 : -1; };
    for (int k = 0; k < 2; k++) for (int j = 0; j < 64; j++)
        ((uint8_t *)c.units)[(size_t)(3 + 2 * k) * UNIT + 64 * (7 + 33 * k) + j] = (uint8_t)((8 + 7 * sign(k, j)) | ((8 + 7 * sign(k, j + 64)) ^ 8) << 4);
    std::vector<float> sharp((size_t)SHARP * HD);
    for (int i = 0; i < SHARP; i++) for (int j = 0; j < HD; j++)                  // 25 to 90 octaves
        sharp[(size_t)i * HD + j] = (float)(sign(i % 2, j) * (i % 4 < 2 ? 1 : -1)) * (1 + (float)(j * 29 % 16) / 16) * (1 + (float)i / 16) * .02f * c.grid.k[j] / (SCORE * steps.size[j]);
    run(sharp.data(), SHARP, 1024, true, want.data());
    int off = 0;
    for (int again = 0; again < 3; again++) { run(sharp.data(), SHARP, 1024, false, got.data()); for (int i = 0; i < SHARP; i++) off += !!memcmp(&got[(size_t)i * HD], &want[(size_t)i * HD], HD * 4); }
    wrong += off;
    printf("%d queries along a key: %d differences; means %016llx\n", (int)SHARP, off, (unsigned long long)checksum(want.data(), (size_t)SHARP * HD * 4));
    puts(wrong ? "WRONG" : "all equal");
    return wrong != 0;
}
