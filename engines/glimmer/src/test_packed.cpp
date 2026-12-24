// Packed units: decode() against the plain description of the format, and far() on packed units against far() on the bytes they decode to.
#include "far.h"
#include <cstdio>
#include <cstdlib>
#include <random>
using namespace far_;
int main() {
    std::mt19937 r(1); std::normal_distribution<float> nd(0, 1); int bad = 0;
    Grid g; for (int i = 0; i < HD; i++) g.k[i] = 12 + i % 7, g.v[i] = 9 + i % 5, g.mean[i] = 0;
    for (int kb = 4; kb <= 6; kb++) for (int vb = 4; vb <= 6; vb++) {
        Packed f; f.set(kb, vb); std::vector<float> k(SLOTS * HD), v(SLOTS * HD); for (size_t n = 0; n < k.size(); n++) k[n] = std::max(-119.f, std::min(119.f, nd(r) * 14 + n % HD % 9 * 6 - 24)) / g.k[n % HD], v[n] = std::max(-119.f, std::min(119.f, nd(r) * 11 + 30)) / g.v[n % HD];
        for (int s = 0; s < SLOTS; s++) k[s * HD + 5] = (s % 2 ? 119 : -119) / g.k[5], v[s * HD + 7] = 3.3f / g.v[7], v[s * HD + 9] = (s == 3 ? -119 : 119) / g.v[9];       // the whole range, one value, the ends
        std::vector<uint8_t> p(f.bytes + 64, 0xa5); alignas(64) static int8_t unit[UNIT]; pack(f, p.data(), k.data(), v.data(), g); decode(f, p.data(), unit);
        double ek = 0, ev = 0; int wrong = 0, far_off = 0;
        for (int keys = 0; keys < 2; keys++) { const Part t = part(f, p.data(), keys); for (int s = 0; s < SLOTS; s++) for (int i = 0; i < HD; i++) {
            const int a = unit[keys ? key_place(s, i) : value_place(s, i)], b = packed_number(t, s, i); wrong += a != b; const float x = (keys ? k[s * HD + i] * g.k[i] : v[s * HD + i] * g.v[i]), step = t.step[i] / 16.f;
            far_off += fabsf(a - x) > step / 2 + 0.51f; (keys ? ek : ev) += (a - x) * (a - x); } }
        for (int j = 0; j < 64; j++) wrong += p[f.bytes + j] != 0xa5;
        printf("keys %d bits, values %d bits, %5d bytes a unit: %d numbers differ from the description, %d further than half a step; error %.3f and %.3f grid units\n", kb, vb, f.bytes, wrong, far_off, sqrt(ek / HALF), sqrt(ev / HALF)); bad += wrong + far_off;
    }
    // The kernel over packed units and over the bytes that they decode to: the same bits for every query, also when another thread's memory does the work.
    if (!tiles_on()) { puts("no AMX: the kernel was not run"); return bad != 0; }
    const int units = 96, nq = 208; Work *W = new (aligned_alloc(4096, (sizeof(Work) + 4095) & ~4095ul)) Work, *W2 = new (aligned_alloc(4096, (sizeof(Work) + 4095) & ~4095ul)) Work;
    for (int code : {44, 54, 55, 66}) {
        Packed f; f.set(code / 10, code % 10); std::vector<float> k((size_t)units * SLOTS * HD), v(k.size()), q((size_t)nq * HD);
        for (size_t n = 0; n < k.size(); n++) k[n] = std::max(-119.f, std::min(119.f, nd(r) * 13)) / g.k[n % HD], v[n] = std::max(-119.f, std::min(119.f, nd(r) * 12 + 20)) / g.v[n % HD];
        for (int i = 0; i < nq; i++) { const float *near = &k[(size_t)(r() % (units * SLOTS)) * HD]; for (int j = 0; j < HD; j++) q[(size_t)i * HD + j] = .8f * nd(r) + (i % 3 ? 3.f : 0.f) * near[j]; }     // two in three look at one slot
        uint8_t *p = (uint8_t *)aligned_alloc(4096, ((size_t)units * f.bytes + 4095) & ~4095ul); int8_t *plain = (int8_t *)aligned_alloc(4096, (size_t)units * UNIT);
        for (int u = 0; u < units; u++) pack(f, p + (size_t)u * f.bytes, &k[(size_t)u * SLOTS * HD], &v[(size_t)u * SLOTS * HD], g), decode(f, p + (size_t)u * f.bytes, plain + (size_t)u * UNIT);
        queries(*W, g, q.data(), nq); far(*W, (const int8_t *)p, 0, units, &f); queries(*W2, g, q.data(), nq); far(*W2, plain, 0, units);
        const bool same = !memcmp(W->sum, W2->sum, (size_t)nq * HD * 4) && !memcmp(W->total, W2->total, (size_t)nq * 4); double top = 0; for (int i = 0; i < nq; i++) top = std::max(top, (double)W->best[i]);
        printf("keys %d bits, values %d bits: the kernel over %d packed units and over their bytes, %d queries, %ld weights computed exactly: %s\n", f.kb, f.vb, units, nq, W->exceptions, same ? "the same bits" : "DIFFERENT"); bad += !same;
        free(p); free(plain);
    }
    // What unpacking costs: one unit again and again (everything in the first-level cache), and the units of a 127K context in the kernel's order, eight far apart
    // into the same 131 KB (the packed bytes come from memory, the bytes go to the second-level cache and back).
    { const int all = 1984; alignas(64) static int8_t dec[BLOCK][UNIT];
      for (int code : {44, 55, 66}) {
        Packed f; f.set(code / 10, code % 10); uint8_t *p = (uint8_t *)aligned_alloc(4096, ((size_t)all * f.bytes + 4095) & ~4095ul); std::vector<float> k((size_t)SLOTS * HD), v(k.size());
        for (size_t n = 0; n < k.size(); n++) k[n] = std::max(-119.f, std::min(119.f, nd(r) * 13)) / g.k[n % HD], v[n] = std::max(-119.f, std::min(119.f, nd(r) * 12 + 20)) / g.v[n % HD];
        pack(f, p, k.data(), v.data(), g); for (int u = 1; u < all; u++) memcpy(p + (size_t)u * f.bytes, p, f.bytes);
        uint64_t t0 = __rdtsc(); for (int i = 0; i < 4000; i++) decode(f, p, dec[0]); const double hot = (double)(__rdtsc() - t0) / 4000;
        t0 = __rdtsc(); long n = 0; for (int rep = 0; rep < 4; rep++) for (int b = 0; b < all / BLOCK; b++) for (int u = 0; u < BLOCK; u++, n++) decode(f, p + (size_t)(b + u * (all / BLOCK)) * f.bytes, dec[u]);
        printf("keys %d bits, values %d bits: unpacking a unit takes %.0f ticks in the first-level cache, %.0f in the kernel's order without its prefetches (a cell of the kernel: about 1,000; 8 cells a unit with 16 positions)\n", f.kb, f.vb, hot, (double)(__rdtsc() - t0) / n);
        free(p);
      } }
    printf(bad ? "FAILED\n" : "ok\n"); return bad != 0;
}
