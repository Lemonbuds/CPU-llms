// The two attention routines against double precision, on random keys, values and queries: attend() (short contexts, the reference) and attend_long().
// Both round weights to BF16, so both differ from the exact softmax; this prints by how much, and the time of a call.
//   g++ -O3 -march=native -std=c++17 -I../src test_attention.cpp -o test_attention -lpthread && ./test_attention [positions] [nodes]
#include "../src/engine.cpp"
#include <random>

int main(int argc, char **argv) {
    const int base = argc > 1 ? atoi(argv[1]) : 5000, M = argc > 2 ? atoi(argv[2]) : 16, n = base + M, nq = 8 * M, cap = (n + 63) & ~31;
    Pool::setup(0); arena_size = (size_t)1 << 30; arena = (char *)huge(arena_size);
    KV c; c.stride = 64 * HD; c.chunks = cap / 32; c.k = block<uint16_t>((size_t)c.chunks * c.stride); c.v = c.k + 32 * HD;
    std::mt19937 rng(1); std::normal_distribution<float> N(0, 1); std::vector<float> K((size_t)n * HD), V((size_t)n * HD), Q((size_t)nq * HD);
    auto bf = [](float x) { uint32_t u; memcpy(&u, &x, 4); u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000; memcpy(&x, &u, 4); return x; };
    for (int s = 0; s < n; s++) { float *k = &K[(size_t)s * HD], *v = &V[(size_t)s * HD]; for (int i = 0; i < HD; i++) k[i] = N(rng), v[i] = N(rng) * (1 + s % 7); Engine::head_norm(k, 1, 0); kv_put(c, s, k, v); for (int i = 0; i < HD; i++) k[i] = bf(k[i]), v[i] = bf(v[i]); }
    for (int i = 0; i < nq; i++) { float *q = &Q[(size_t)i * HD]; const int like = rng() % n; const float mix = (i % 4) * 0.25f; for (int j = 0; j < HD; j++) q[j] = N(rng) * (1 - mix) + mix * K[(size_t)like * HD + j] * (rng() % 3 ? 1 : 3); Engine::head_norm(q, 3.87f, 0); }
    uint64_t see[MAX_POS][2]; for (int m = 0; m < M; m++) { see[m][0] = see[m][1] = 0; for (int j = (m % 3 ? 0 : m / 2); j <= m; j++) if (j == m || (j * 7 + m) % 5) see[m][j >> 6] |= 1ull << (j & 63); }   // some tree-like visibility
    // double precision, with the BF16 queries, keys and values that both routines see
    std::vector<double> ref((size_t)nq * HD);
    for (int i = 0; i < nq; i++) {
        const int m = i % M; std::vector<double> s(n, -1e300); double top = -1e300; float qb[HD]; for (int j = 0; j < HD; j++) qb[j] = bf(Q[(size_t)i * HD + j]);
        for (int p = 0; p < n; p++) { if (p >= base && !(see[m][(p - base) >> 6] >> ((p - base) & 63) & 1)) continue; double x = 0; for (int j = 0; j < HD; j++) x += (double)qb[j] * K[(size_t)p * HD + j]; s[p] = x / sqrt((double)HD); top = std::max(top, s[p]); }
        double z = 0; for (int p = 0; p < n; p++) if (s[p] > -1e299) z += exp(s[p] - top);
        for (int p = 0; p < n; p++) if (s[p] > -1e299) { const double w = exp(s[p] - top) / z; for (int j = 0; j < HD; j++) ref[(size_t)i * HD + j] += w * V[(size_t)p * HD + j]; }
    }
    auto report = [&](const char *name, const float *out, double sec) {
        double e = 0, r = 0, worst = 0; for (int i = 0; i < nq; i++) { double a = 0, b = 0; for (int j = 0; j < HD; j++) { const double d = out[(size_t)i * HD + j] - ref[(size_t)i * HD + j]; a += d * d; b += ref[(size_t)i * HD + j] * ref[(size_t)i * HD + j]; } e += a; r += b; worst = std::max(worst, sqrt(a / b)); }
        printf("%-12s error against double precision: %.3e of the output's norm overall, %.3e for the worst query; %.2f ms a call\n", name, sqrt(e / r), worst, sec * 1e3);
    };
    // attend(): batches of 32 queries, as the engine calls it
    Scratch S; S.s = block<float>((size_t)32 * cap); S.w = block<uint16_t>((size_t)32 * cap); std::vector<float> o1((size_t)nq * HD), o2((size_t)nq * HD + 16); double t0 = now(); int reps = 0;
    for (; now() - t0 < 1 || reps < 2; reps++) for (int b = 0; b < nq; b += 32) {
        alignas(64) float q[32][HD], o[32][HD]; int lo[32]; uint64_t s[32][2]; const int k = std::min(32, nq - b); memset(q, 0, sizeof q);
        for (int i = 0; i < k; i++) { memcpy(q[i], &Q[(size_t)(b + i) * HD], HD * 4); lo[i] = 0; s[i][0] = see[(b + i) % M][0]; s[i][1] = see[(b + i) % M][1]; }
        attend(c, 0, base, n, q[0], k, lo, s, o[0], S, cap); memcpy(&o1[(size_t)b * HD], o, (size_t)k * HD * 4);
    }
    report("attend", o1.data(), (now() - t0) / reps);
    Long g; g.qb = block<uint16_t>((size_t)LONG_Q * HD); g.w = block<uint16_t>(32 * LONG_BLOCK); g.tw = block<uint16_t>((size_t)LONG_Q * LONG_TAIL); g.acc = block<float>((size_t)LONG_Q / 32 * 16 * 256);
    g.ts = block<float>((size_t)LONG_Q * LONG_TAIL); g.s = block<float>(32 * LONG_BLOCK); g.sum = block<__m512>(LONG_Q); g.qs = block<float>(LONG_Q); g.vb = block<uint16_t>((size_t)LONG_BLOCK * HD); g.kb = block<uint8_t>((size_t)LONG_BLOCK * HD);
    double best = 1e9; t0 = now(); for (; now() - t0 < 3;) { const double a = now(); attend_long(c, 0, base, n, Q.data(), nq, M, see, o2.data(), g); best = std::min(best, now() - a); }
    report("attend_long (fastest call)", o2.data(), best);
    // the same with INT8 keys and values against the BF16 reference: this is the rounding to INT8
    KV8 c8; c8.p = block<uint8_t>((size_t)c.chunks * c8_bytes + 4096); std::vector<float> o3((size_t)nq * HD + 16); std::vector<uint16_t> kk(4096), vv(4096);
    for (int s = 0; s < n; s++) { float k[HD], v[HD]; for (int i = 0; i < HD; i++) k[i] = K[(size_t)s * HD + i], v[i] = V[(size_t)s * HD + i]; kv8_put(c8, s, k, v); }
    best = 1e9; t0 = now(); for (; now() - t0 < 3;) { const double a = now(); attend_long(c, &c8, base, n, Q.data(), nq, M, see, o3.data(), g); best = std::min(best, now() - a); }
#ifdef LONG_PROFILE
    { memset(long_tsc, 0, sizeof long_tsc); const uint64_t t = __rdtsc(); const int reps = 20; for (int i = 0; i < reps; i++) attend_long(c, &c8, base, n, Q.data(), nq, M, see, o3.data(), g);
      const double all = double(__rdtsc() - t), units = (double)reps * (base / 32) * ((nq + 31) / 32);
      printf("cycles for 32 queries and 32 positions: %.0f in all; value decoding %.0f, integer scores %.0f, weights %.0f, values %.0f\n", all / units, long_tsc[0] / units, long_tsc[1] / units, (long_tsc[2] - long_tsc[1]) / units, long_tsc[3] / units); }
#endif
    { double d = 0, r = 0; for (size_t i = 0; i < (size_t)nq * HD; i++) d += (o3[i] - ref[i]) * (o3[i] - ref[i]), r += ref[i] * ref[i]; printf("INT8 keys and values: %.3e from the BF16 reference; %.2f ms a call\n", sqrt(d / r), best * 1e3); }
    { double worst = 0; for (int s = 0; s < n; s += 37) { kv8_decode(c8, s, vv.data()); const int j = s % 32; const uint8_t *b = c8_at(c8, s); const float ks = c8_scales(b)[j]; for (int i = 0; i < HD; i++) { float x = ks * c8_get(b, c8_key(j, i), c8_narrow); worst = std::max(worst, (double)fabsf(x - K[(size_t)s * HD + i]));
        uint32_t u = (uint32_t)vv[(j / 2) * 256 + 2 * i + j % 2] << 16; memcpy(&x, &u, 4); x *= c8_scales(b)[32 + j]; worst = std::max(worst, (double)fabsf(x - V[(size_t)s * HD + i]) / (1 + s % 7)); } } printf("largest difference of a decoded number from the BF16 one: %.4f (half an INT8 step is about 0.015)\n", worst); }
    for (int both = 1; both >= 0; both--) { c8_format(1, both); for (int s = 0; s < n; s++) { float k[HD], v[HD]; for (int i = 0; i < HD; i++) k[i] = K[(size_t)s * HD + i], v[i] = V[(size_t)s * HD + i]; kv8_put(c8, s, k, v); }
      best = 1e9; t0 = now(); for (; now() - t0 < 3;) { const double a = now(); attend_long(c, &c8, base, n, Q.data(), nq, M, see, o3.data(), g); best = std::min(best, now() - a); }
      double d = 0, r = 0; for (size_t i = 0; i < (size_t)nq * HD; i++) d += (o3[i] - ref[i]) * (o3[i] - ref[i]), r += ref[i] * ref[i]; printf("4-bit keys, %d-bit values: %.3e from the BF16 reference; %.2f ms a call\n", both ? 4 : 8, sqrt(d / r), best * 1e3);
#ifdef LONG_PROFILE
      memset(long_tsc, 0, sizeof long_tsc); const uint64_t t = __rdtsc(); const int reps = 20; for (int i = 0; i < reps; i++) attend_long(c, &c8, base, n, Q.data(), nq, M, see, o3.data(), g);
      const double all = double(__rdtsc() - t), units = (double)reps * (base / 32) * ((nq + 31) / 32);
      printf("cycles for 32 queries and 32 positions, 4 bits: %.0f in all; decoding %.0f, integer scores %.0f, weights %.0f, values %.0f\n", all / units, long_tsc[0] / units, long_tsc[1] / units, (long_tsc[2] - long_tsc[1]) / units, long_tsc[3] / units);
#endif
    }
    double d = 0, r = 0; for (size_t i = 0; i < (size_t)nq * HD; i++) d += (o1[i] - o2[i]) * (double)(o1[i] - o2[i]), r += (double)o1[i] * o1[i]; printf("between the two: %.3e\n", sqrt(d / r));
}
