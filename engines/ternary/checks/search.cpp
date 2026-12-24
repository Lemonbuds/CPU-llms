// How long the search over the older slots of a long context takes on this computer (../bonsai/older.h), with all threads, as in passes of the whole model that write. No model is needed: keys, values and queries are made up.
//
//   g++ -O3 -march=native -std=c++17 -pthread -o search search.cpp && ./search [slots, 131072] [key heads that are in the memory, 16]
//   clang++ -O3 -mcpu=native -std=c++20 -DTHREADS=8 -o search search.cpp && ./search                          (macOS)
//
// 68 MB for each key head of 131,072 slots. The model has 64 of them, so a pass goes through those that are there several times; with 16 none of them can have stayed in a cache. First: ms for reading the upper halves of all keys and doing nothing else, which is
// what the memory allows. Then for passes of 1 to 8 positions, 6 queries for each at every key head: the ms of a pass (the middle of 9, and the best), what a thread needs for a query and 64 slots, in ns, and how many slots took part for a query.
#define MODEL_LAYOUT "../bonsai/layout.h"
#include "../inkling/triple.h"
#include "../bonsai/older.h"
#include "../inkling/stages.h"

struct Random { uint64_t x; Random(uint64_t seed) : x(seed * 0x9E3779B97F4A7C15ull | 1) {} uint64_t next() { x ^= x << 13, x ^= x >> 7, x ^= x << 17; return x; } float number() { return (next() >> 40) * 0x1p-24f; } float bell() { float s = -6; for (int i = 0; i < 12; i++) s += number(); return s; } };
enum { MODEL = 64, PIECE = 256, POSITIONS = 8, MOST_QUERIES = 6 * POSITIONS, BATCHES = (MOST_QUERIES + 15) / 16 };
struct Desk { alignas(64) float out[BATCHES][16 * HD]; Batch batch[BATCHES]; };
struct Asked { Query query[MOST_QUERIES]; alignas(64) float q[MOST_QUERIES * HD], out[MOST_QUERIES * HD]; Batch batch[BATCHES]; Hope hope[BATCHES]; float seen[BATCHES][16]; };
static int slots, heads, queries, count; static Older *older; static Asked *asked; static Desk *desk[T]; static OlderRoom *room[T]; static OlderBatch *batch[T]; static Stages stages; static std::atomic<long> taken, sum_; static bool reads;

static void pass(void *, int t) {
    const int units = slots / 64, parts = (units + PIECE - 1) / PIECE;
    for (int l = 0; l < MODEL / KVS; l++) stages.run(t, 1 + queries / 6, KVS * parts, [&](int c) {
        const int g = (l * KVS + c / parts) % heads, k = parts - 1 - c % parts; const Older &O = older[g];
        if (reads) { const uint8_t *p = O.high + (size_t)k * PIECE * HALF, *z = O.high + (size_t)std::min(units, (k + 1) * PIECE) * HALF; __m512i s = _mm512_setzero_si512(); for (; p < z; p += 64) s = _mm512_add_epi32(s, _mm512_load_si512(p)); sum_ += _mm512_reduce_add_epi32(s); return; }
        Desk &E = *desk[t]; const Asked &Q = asked[g]; for (int i = 0; i < count; i++) E.batch[i] = Q.batch[i], E.batch[i].out = E.out[i], memset(E.out[i], 0, sizeof E.out[i]), memset(E.batch[i].total, 0, sizeof E.batch[i].total);
        sample(*room[t], O, E.batch, batch[t], count, LOTS, Q.hope, k * PIECE, (k + 1) * PIECE, Q.seen); for (int i = 0; i < count; i++) for (int r = 0; r < E.batch[i].nq; r++) sum_ += (long)E.batch[i].total[r];
    }, [](int) {});
}
static void prepare(void *, int t) {                                              // makes up the keys and values of its share of the heads, in 4 bits
    for (int g = t; g < heads; g += T) {
        Older &O = older[g]; Random r(g + 1); O.make(slots + 64, 1.f, g * 19); const size_t units = (slots + 63) / 64;
        for (size_t i = 0; i < units * HALF; i += 8) { uint64_t x = r.next(), low = x & 0x0F0F0F0F0F0F0F0Full, high = x >> 4 & 0x0F0F0F0F0F0F0F0Full; const auto small = [](uint64_t v) { return (v * 13 >> 4) & 0x0F0F0F0F0F0F0F0Full; }; low = small(low & 0x000F000F000F000Full) | small(low >> 8 & 0x000F000F000F000Full) << 8, high = small(high & 0x000F000F000F000Full) | small(high >> 8 & 0x000F000F000F000Full) << 8;      // 0 to 12
            uint8_t b[8]; for (int j = 0; j < 8; j++) { const int a = (int)(low >> 8 * j & 15) - 6, c = (int)(high >> 8 * j & 15) - 6; b[j] = (uint8_t)(16 * c + a); } memcpy(O.high + i, b, 8); }
        for (size_t u = 0; u < units; u++) for (int j = 0; j < 64; j++) { Older::Side &S = O.side[u]; const float scale = 119.9f / (16 * exp2f(.5f * r.bell())); union { float f; uint32_t u; } v; v.f = scale; S.ks[j] = 30000, S.k[j] = 1900, S.vs[j] = (uint16_t)(v.u >> 16), S.size[j] = (int16_t)roundf(-FINE * log2f(Older::number(S.vs[j]))); }
        uint64_t *s = (uint64_t *)O.slot; for (size_t i = 0; i < units * 64 * sizeof(Older::Slot) / 8; i++) s[i] = r.next();
    }
}
int main(int n, char **args) {
    slots = (n > 1 ? atoi(args[1]) : 131072) / 512 * 512, heads = n > 2 ? atoi(args[2]) : 16; older = new Older[heads]; asked = (Asked *)big(sizeof(Asked) * heads); tiles_on(); Pool pool; pool.start(); pool.run(prepare, 0);
    for (int t = 0; t < T; t++) desk[t] = (Desk *)big(sizeof(Desk)), room[t] = new (big(sizeof(OlderRoom))) OlderRoom, batch[t] = (OlderBatch *)big(sizeof(OlderBatch) * BATCHES);
    const auto time = [&](int turns) { std::vector<double> ms; for (int i = 0; i < turns; i++) { const double start = now(); pool.run(pass, 0); ms.push_back((now() - start) * 1e3); } std::sort(ms.begin(), ms.end()); return ms; };
    reads = true; queries = 0; time(1); auto ms = time(5); const double all = (double)MODEL * slots / 64 * HALF; printf("%d threads, %d slots, %d key heads. Reading the upper halves of the keys: %.1f ms (%.1f), %.0f GB a second\n", T, slots, heads, ms[2], ms[0], all / ms[2] / 1e6); reads = false; fflush(stdout);
    for (int positions : {1, 2, 3, 4, 6, 8}) {
        queries = 6 * positions, count = (queries + 15) / 16;
        for (int g = 0; g < heads; g++) {                                          // the newest slots have a weight of their own, about as much as all others
            Asked &A = asked[g]; Random r(1000 + g); for (int i = 0; i < queries * HD; i++) A.q[i] = r.bell(); for (int i = 0; i < queries; i++) A.query[i].pos = slots + WINDOW + 64, A.query[i].sink = -1e30f, memset(A.query[i].near, 0, sizeof A.query[i].near);
            for (int i = 0; i < count; i++) { begin(A.batch[i], A.query + 16 * i, A.q + (size_t)16 * i * HD, std::min(16, queries - 16 * i), WINDOW, A.out + (size_t)16 * i * HD, true); for (int k = 0; k < 16; k++) A.batch[i].ref[k] = 0, A.batch[i].total[k] = 0; begin(batch[0][i], A.batch[i], older[g]); }
            tiles_on(); foresee(*room[0], older[g], A.batch, batch[0], count, A.hope); for (int i = 0; i < count; i++) for (int k = 0; k < 16; k++) A.seen[i][k] = A.batch[i].total[k] = std::max(A.hope[i].all[k], 1e-20f);
        }
        time(1); ms = time(9); printf("%d positions: %6.1f ms (%.1f), %4.0f ns for a query and 64 slots\n", positions, ms[4], ms[0], ms[4] * 1e6 * T / ((double)MODEL * queries * slots / 64)); fflush(stdout);
    }
    _exit(0);
}
