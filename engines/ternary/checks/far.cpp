// The attention over a long context in two halves of 4 bits (../inkling/far.h) against sums in double precision, on made-up keys, values and queries.
//
// g++ -O3 -march=native -std=c++17 -pthread -o far far.cpp && ./far          (Inkling: heads of 128 numbers)
// the same with -DMODEL_LAYOUT='"../bonsai/layout.h"'                         (Bonsai: heads of 256)
//
// Prints for queries of growing length, whose weights are ever less spread, the share of the weight outside of the slots kept in 8 bits, the error of an
// answer relative to its length (root mean square over the queries), and the mean error along the answer itself, which should be nearly nothing. At the end how many answers stay the same to the last bit when 2, 6, 12, 18 or 24 queries are
// asked and not all 64, which has to be all.
#include "../inkling/far.h"
#include <random>

int main() {
    enum { N = 40000, QUERIES = 64, GROUPS = 40 }; tiles_on(); std::mt19937 g(1); std::normal_distribution<float> z(0, 1); Arena A; KV near; Far c; near.make(A, RECENT); c.make(A, N + 64);
    std::vector<float> center(GROUPS * HD), about(GROUPS * HD), k((size_t)N * HD), v((size_t)N * HD); for (float &x : center) x = z(g); for (float &x : about) x = z(g);
    for (int s = 0; s < N; s++) {                                                  // every slot belongs to a group with a direction for its keys and one for its values, and has much of its own
        float *a = &k[(size_t)s * HD], *b = &v[(size_t)s * HD]; const int o = g() % GROUPS; for (int i = 0; i < HD; i++) a[i] = .5f * center[o * HD + i] + z(g), b[i] = about[o * HD + i] + z(g);
        const float f = 1.2f * sqrtf(HD / squares(a, HD)), h = .03f * 119.9f / 3 * exp2f(.5f * z(g)) * sqrtf(HD / squares(b, HD)); for (int i = 0; i < HD; i++) a[i] *= f, b[i] *= h; near.put(s, a, b), c.put(s, a, b);
    }
    Room *R = (Room *)big(sizeof(Room)); FarRoom *Z = new (big(sizeof(FarRoom))) FarRoom; Batch *B = (Batch *)big(sizeof(Batch) * 4); FarBatch *F = (FarBatch *)big(sizeof(FarBatch) * 4); static Query query[QUERIES]; alignas(64) static float q[QUERIES * HD], out[QUERIES * HD], other[QUERIES * HD]; int same_ = 0, few = 0;
    for (float length : {.5f, 1.f, 2.f, 3.f, 4.f}) {
        for (int r = 0; r < QUERIES; r++) { const int o = g() % GROUPS; for (int i = 0; i < HD; i++) q[r * HD + i] = center[o * HD + i] + z(g); const float f = length * sqrtf(HD / squares(q + r * HD, HD)); for (int i = 0; i < HD; i++) q[r * HD + i] *= f; query[r].pos = N - 1 - r % 8, query[r].sink = -1e30f; memset(query[r].near, 0, sizeof query[r].near); }
        const auto all = [&] { for (int e = 0; e < QUERIES / 16; e++) begin(B[e], query + 16 * e, q + 16 * e * HD, 16, WINDOW, out + 16 * e * HD, true); sweep(*R, near, B, QUERIES / 16); }; all(); far(*Z, c, B, F, QUERIES / 16); for (int e = 0; e < QUERIES / 16; e++) finish(B[e]);
        double error = 0, along = 0, beyond = 0;
        for (int r = 0; r < QUERIES; r++) {
            std::vector<double> y(query[r].pos + 1), o(HD); double top = -1e300, sum = 0, old = 0; for (size_t s = 0; s < y.size(); s++) { double x = 0; for (int i = 0; i < HD; i++) x += (double)q[r * HD + i] * k[s * HD + i]; y[s] = x * SCORE, top = std::max(top, y[s]); }
            for (size_t s = 0; s < y.size(); s++) { const double e = exp2(y[s] - top); sum += e; if ((int)s < B[r / 16].start[r % 16]) old += e; for (int i = 0; i < HD; i++) o[i] += e * v[s * HD + i]; } double a = 0, b = 0, d = 0; for (int i = 0; i < HD; i++) { const double x = o[i] / sum, e = out[r * HD + i] - x; a += e * e, b += x * x, d += e * x; } error += a / b, along += d / b, beyond += old / sum;
        }
        // few queries at once, as when the model writes
        for (int n : {2, 6, 12, 18, 24}) {
            const int two = (n + 15) / 16; for (int e = 0; e < two; e++) begin(B[e], query + 16 * e, q + 16 * e * HD, std::min(16, n - 16 * e), WINDOW, other + 16 * e * HD, true); sweep(*R, near, B, two); far(*Z, c, B, F, two);
            for (int e = 0; e < two; e++) finish(B[e]); for (int r = 0; r < n; r++, few++) same_ += !memcmp(out + r * HD, other + r * HD, HD * 4);
        }
        // the same in pieces, as several threads would do it
        static Search X; if (!X.part) X.make(N + 64); double apart = 0, size = 0; for (int e = 0; e < QUERIES / 16 && e < Search::BATCHES; e++) { memcpy(X.q + 16 * e * HD, q + 16 * e * HD, 16 * HD * 4), memcpy(X.query + 16 * e, query + 16 * e, 16 * sizeof(Query)); }
        const int some = std::min(QUERIES / 16, (int)Search::BATCHES); for (int e = 0; e < some; e++) begin(X.batch[e], X.query + 16 * e, X.q + 16 * e * HD, 16, WINDOW, X.out + 16 * e * HD, true); sweep(*R, near, X.batch, some); X.next = X.done = 0; X.start(c, some); X.help(*Z, F); X.end(); for (int i = 0; i < some * 16 * HD; i++) apart += pow(X.out[i] - out[i], 2), size += pow(out[i], 2);
        printf("queries of length %.1f: %4.1f%% of the weight in 4 bits, error %.4f, along the answer %+.5f; in pieces %.4f from that\n", length, 100 * beyond / QUERIES, sqrt(error / QUERIES), along / QUERIES, sqrt(apart / size)); fflush(stdout);
    }
    printf("%d of %d answers are the same when few are asked\n", same_, few); fflush(stdout); _exit(0);
}
