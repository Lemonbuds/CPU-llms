// The attention over the older slots of a long context by a sample of them (../bonsai/older.h) against sums in double precision, on made-up keys, values and queries.
//
//   g++ -O3 -march=native -std=c++17 -pthread -o older older.cpp && ./older [slots, 40000] [queries, 96] [texts that repeat, 7]
//
// Prints for queries of growing length, whose weights are ever less spread: the share of the weight that lies on the older slots; the error of an answer relative to its length (root mean square over the queries), the mean error along the
// answer itself and that of the sum of the weights, which should be nearly nothing, first with every slot looked at closely, which leaves the rounding of all numbers to 8 bits, then with as many lots as the engine takes and with four times
// as many, which should halve the rest; and the error of an answer that several threads put together from pieces. At the end how many answers stay the same to the last bit when 2, 6, 12, 18 or 24 queries are asked and not all of them, which has to be all, and a checksum over
// the bits of all answers. It has to be the same on every processor.
#define MODEL_LAYOUT "../bonsai/layout.h"
#include "../inkling/triple.h"
#include "../bonsai/older.h"

static unsigned state = 7; static unsigned draw() { return (state = state * 1664525 + 1013904223) >> 8; }
static float bell() { int s = 0; for (int i = 0; i < 12; i++) s += draw() & 4095; return (s - 24570) / 4096.f; }      // about the normal distribution, and the same numbers everywhere
int main(int count, char **args) {
    enum { GROUPS = 40, MANY = 512 }; const int N = count > 1 ? atoi(args[1]) : 40000, queries = std::min((int)MANY, (count > 2 ? atoi(args[2]) : 96) / 16 * 16), batches = queries / 16; tiles_on(); Arena A; KV near; Older c; near.make(A, RECENT); c.make(N + 64, 4.f, 5);
    std::vector<float> center(GROUPS * HD), about(GROUPS * HD), k((size_t)N * HD), v((size_t)N * HD); for (float &x : center) x = bell(); for (float &x : about) x = bell(); const auto stretch = [](float *x, float length) { const float f = length * sqrtf(HD / squares(x, HD)); for (int i = 0; i < HD; i++) x[i] *= f; };
    for (int s = 0; s < N; s++) {                                                  // every slot belongs to a group with a direction for its keys and one for its values, and has much of its own
        float *a = &k[(size_t)s * HD], *b = &v[(size_t)s * HD]; const int o = draw() % GROUPS; for (int i = 0; i < HD; i++) a[i] = .5f * center[o * HD + i] + bell(), b[i] = about[o * HD + i] + bell(); stretch(a, 1), stretch(b, same::exp2(.5f * bell())); near.put(s, a, b), c.put(s, a, b);
    }
    Room *R = (Room *)big(sizeof(Room)); OlderRoom *Z = new (big(sizeof(OlderRoom))) OlderRoom; Batch *B = (Batch *)big(sizeof(Batch) * 32), *P = (Batch *)big(sizeof(Batch) * 32); OlderBatch *F = (OlderBatch *)big(sizeof(OlderBatch) * 32); Query *query = (Query *)big(sizeof(Query) * MANY); float *q = (float *)big(MANY * HD * 4), *out = (float *)big(MANY * HD * 4), *piece = (float *)big(MANY * HD * 4); static Hope hope[32];
    int same_ = 0, few = 0; uint64_t sum = 0xCBF29CE484222325ull; const auto add = [&](const float *x, size_t n) { for (size_t i = 0; i < n; i++) { uint32_t b; memcpy(&b, x + i, 4); sum = (sum ^ b) * 0x100000001B3ull; } };
    for (float length : {.5f, 1.f, 2.f, 3.f, 4.f}) {
        for (int r = 0; r < queries; r++) { const int o = draw() % GROUPS; for (int i = 0; i < HD; i++) q[r * HD + i] = center[o * HD + i] + bell(); stretch(q + r * HD, length); query[r].pos = N - 1 - r % 8 * 70, query[r].sink = -1e30f; memset(query[r].near, 0, sizeof query[r].near); }
        std::vector<double> truth((size_t)queries * HD), total(queries); double beyond = 0;
        for (int r = 0; r < queries; r++) {
            const int seen = query[r].pos + 1; std::vector<double> y(seen); double top = -1e300, old = 0; for (int s = 0; s < seen; s++) { double x = 0; for (int i = 0; i < HD; i++) x += (double)q[r * HD + i] * k[(size_t)s * HD + i]; y[s] = x * SCORE, top = std::max(top, y[s]); }
            double *o = &truth[(size_t)r * HD]; for (int s = 0; s < seen; s++) { const double e = exp2(y[s] - top); total[r] += e; if (s < ((seen - WINDOW) & -64)) old += e; for (int i = 0; i < HD; i++) o[i] += e * v[(size_t)s * HD + i]; } for (int i = 0; i < HD; i++) o[i] /= total[r]; beyond += old / total[r]; total[r] = log2(total[r]) + top;
        }
        const auto start = [&] { for (int e = 0; e < batches; e++) begin(B[e], query + 16 * e, q + 16 * e * HD, 16, WINDOW, out + 16 * e * HD, true); sweep(*R, near, B, batches); for (int e = 0; e < batches; e++) begin(F[e], B[e], c); foresee(*Z, c, B, F, batches, hope); };
        printf("length %.1f, %4.1f%% on the older slots:", length, 100 * beyond / queries);
        for (int lots : {1 << 30, (int)LOTS, 4 * LOTS}) {
            start(); sample(*Z, c, B, F, batches, (float)lots, hope); double error = 0, along = 0, all = 0; for (int e = 0; e < batches; e++) { for (int r = 0; r < 16; r++) all += exp2(log2(B[e].total[r]) + B[e].ref[r] - total[16 * e + r]) - 1; finish(B[e]); } add(out, (size_t)queries * HD);
            for (int r = 0; r < queries; r++) { double a = 0, b = 0, d = 0; for (int i = 0; i < HD; i++) { const double x = truth[(size_t)r * HD + i], e = out[r * HD + i] - x; a += e * e, b += x * x, d += e * x; } error += a / b, along += d / b; } if (lots == 1 << 30) printf(" every slot"); else printf("; %d lots", lots); printf(": error %5.2f%%, along %+5.2f%%, weights %+5.2f%%", 100 * sqrt(error / queries), 100 * along / queries, 100 * all / queries);
        }
        // few queries at once, as when the model writes
        if (const int most = std::min(24, queries)) { start(); sample(*Z, c, B, F, batches, LOTS, hope); for (int e = 0; e < batches; e++) finish(B[e]); const std::vector<float> all(out, out + (size_t)most * HD); for (int n : {2, 6, 12, 18, 24}) if (n <= most) {
            const int two = (n + 15) / 16; for (int e = 0; e < two; e++) begin(B[e], query + 16 * e, q + 16 * e * HD, std::min(16, n - 16 * e), WINDOW, out + 16 * e * HD, true); sweep(*R, near, B, two); for (int e = 0; e < two; e++) begin(F[e], B[e], c); foresee(*Z, c, B, F, two, hope); sample(*Z, c, B, F, two, LOTS, hope);
            for (int e = 0; e < two; e++) finish(B[e]); for (int r = 0; r < n; r++, few++) same_ += !memcmp(out + (size_t)r * HD, &all[(size_t)r * HD], HD * 4); } }
        // the same in pieces of 64 units, each of which knows only the weights of the newest slots and its own
        start(); const std::vector<float> whole(out, out + (size_t)queries * HD); std::vector<Batch> own(B, B + batches); std::vector<float> first(out, out + (size_t)queries * HD); float seen[32][16]; for (int e = 0; e < batches; e++) memcpy(seen[e], B[e].total, sizeof seen[e]); const int units = (N - WINDOW) / 64 + 1; std::vector<double> o(first.begin(), first.end()), t((size_t)queries); for (int r = 0; r < queries; r++) t[r] = B[r / 16].total[r % 16];
        for (int from = (units - 1) / 64 * 64; from >= 0; from -= 64) {
            for (int e = 0; e < batches; e++) P[e] = own[e], P[e].out = piece + 16 * e * HD, memset(P[e].total, 0, sizeof P[e].total); memset(piece, 0, (size_t)queries * HD * 4); sample(*Z, c, P, F, batches, LOTS, hope, from, from + 64, seen);
            for (int r = 0; r < queries; r++) { const double f = exp2(P[r / 16].ref[r % 16] - own[r / 16].ref[r % 16]); t[r] += f * P[r / 16].total[r % 16]; for (int i = 0; i < HD; i++) o[(size_t)r * HD + i] += f * piece[r * HD + i]; }
        }
        double error = 0; for (int r = 0; r < queries; r++) { double a = 0, b = 0; for (int i = 0; i < HD; i++) { const double x = truth[(size_t)r * HD + i], e = o[(size_t)r * HD + i] / t[r] - x; a += e * e, b += x * x; } error += a / b; } printf("; in pieces %5.2f%%\n", 100 * sqrt(error / queries)); fflush(stdout);
    }
    // texts that repeat: 131,072 slots of equal weight, whose values are 1 or -1 by their place alone, 1 in the first part of every period of (step * place) % period. With numbers
    // of the slots that come back every 4,096 places the first text gives +0.67 and -0.93 instead of -0.25
    printf("values that repeat, 24 heads and starts each, root mean square error of an answer that random numbers would give about 0.03:"); bool even = true; int texts = count > 3 ? atoi(args[3]) : 7; static const int TEXTS[7][3] = {{17, 128, 48}, {1, 64, 32}, {5, 64, 32}, {1, 128, 64}, {89, 1024, 512}, {1, 4096, 2048}, {1, 37, 18}};
    for (const int *p : TEXTS) {
        if (texts-- <= 0) break; static Older flat; static bool made = false; const int M = 131072; if (!made) flat.make(M, 4.f, 0), made = true; double error = 0; std::vector<float> a(HD), b(HD), ask(16 * HD); std::vector<Query> who(16); for (int i = 0; i < HD; i++) a[i] = i % 2 ? 1 : -1; for (int r = 0; r < 16; r++) { for (int i = 0; i < HD; i++) ask[r * HD + i] = i % 4 < 2 ? .5f : -.5f; who[r].pos = M - 1, who[r].sink = -1e30f; memset(who[r].near, 0, sizeof who[r].near); }
        for (int head = 0; head < 24; head++) {
            flat.turn = head * 19; double truth = 0; for (int s = 0; s < M; s++) { const float x = (int)((long)p[0] * (s + 1237 * head + (p[1] == 128 && p[0] == 17 ? 96 : 0)) % p[1]) < p[2] ? 1 : -1; truth += x / M; for (float &y : b) y = x; if (s >= M - RECENT) near.put(s, a.data(), b.data()); flat.put(s, a.data(), b.data()); }
            begin(B[0], who.data(), ask.data(), 16, WINDOW, piece, true); sweep(*R, near, B, 1); begin(F[0], B[0], flat); foresee(*Z, flat, B, F, 1, hope); sample(*Z, flat, B, F, 1, LOTS, hope); finish(B[0]); error += (piece[0] - truth) * (piece[0] - truth);
        }
        error = sqrt(error / 24); even &= error < .07; printf(" %.3f", error);
    }
    puts(even ? "" : " WRONG");
    double least = 1e30; for (int turn = 0; turn < 20; turn++) { for (int e = 0; e < batches; e++) begin(B[e], query + 16 * e, q + 16 * e * HD, 16, WINDOW, out + 16 * e * HD, true); sweep(*R, near, B, batches); const double t0 = now(); for (int e = 0; e < batches; e++) begin(F[e], B[e], c); foresee(*Z, c, B, F, batches, hope); sample(*Z, c, B, F, batches, LOTS, hope); least = std::min(least, now() - t0); }
    printf("%d queries over %d slots: %.2f ms with one thread\n%d of %d answers are the same when few are asked\nchecksum %016llx\n", queries, N, least * 1e3, same_, few, (unsigned long long)sum); fflush(stdout); _exit(0);
}
