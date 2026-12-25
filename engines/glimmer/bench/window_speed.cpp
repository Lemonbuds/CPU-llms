// How fast is the attention over the newest slots, which 39 of the 52 layers have (long_begin .. long_means in src/engine.cpp), and where does its time go? Half a
// minute, no download, 90 MB of memory.
//
//   g++ -O3 -std=c++17 -march=native -Isrc bench/window_speed.cpp -o window_speed -lpthread          Linux
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -DTHREADS=8 -Isrc bench/window_speed.cpp -o window_speed   a Mac with eight fast cores
//
// The threads go through the keys and values of 39 layers with two heads of keys each, 2,048 slots a head, as a pass of the engine does, but without waiting for each
// other. A lot is what one thread does at a time: 4 heads of queries for a draft tree of 4 positions, or 2 heads for 32 positions of a text that is read. Keys, values
// and queries are made up. Prints microseconds a lot, the best and the middle one, and what a layer takes if all its lots go like that: 8 for the tree, 48 for 96
// positions.
//
// On Apple's processors also without the matrix unit, and the products alone that are handed to the unit. What is left is about the cores' own work.
#include "engine.cpp"
#include "counters.h"
#include <memory>
#include <random>

enum { LAYERS = 39, SEEN = 2048, CONTEXT = 6000, RING = SEEN / 32 + 8 };             // layers, slots that a query sees, positions before the pass, chunks of a ring
enum Kind { USUAL, BY_CORE, CHUNKS, PRODUCTS };                                     // CHUNKS: without what comes before and after the whole chunks

struct Rings {
    std::vector<KV> heads;
    std::vector<float> queries = std::vector<float>((size_t)LONG_Q * HD);
    uint16_t *room;

    Rings() {
        std::mt19937 rng(1);
        std::normal_distribution<float> normal;
        const size_t chunk = 2 * 64 * HD, all = (size_t)LAYERS * RING * chunk;     // the chunks of two heads in turn
        room = (uint16_t *)aligned_alloc(1 << 14, all * 2);
        std::vector<float> some(1 << 16);
        for (float &x : some) x = normal(rng);
        for (float &x : queries) x = .5f * normal(rng);
        for (size_t i = 0; i < all; i += 32) {
            const float *const p = &some[(i * 2654435761u >> 7) % (some.size() - 32)];
            _mm512_storeu_si512(room + i, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(p + 16), _mm512_loadu_ps(p)));
        }
        for (int l = 0; l < LAYERS; l++) for (int h = 0; h < 2; h++) {
            KV c;
            c.k = room + l * RING * chunk + h * 64 * HD, c.v = c.k + 32 * HD, c.stride = chunk, c.chunks = RING;
            heads.push_back(c);
        }
    }
    ~Rings() { free(room); }
};

struct Worker {
    std::vector<std::unique_ptr<void, void (*)(void *)>> rooms;
    Long memory;
    float *out;
    std::vector<double> times;

    template <class X> X *room(size_t n) {
        rooms.emplace_back(aligned_alloc(4096, (n * sizeof(X) + 4095) & ~(size_t)4095), free);
        memset(rooms.back().get(), 0, n * sizeof(X));
        return (X *)rooms.back().get();
    }
    Worker() : memory{room<uint16_t>((size_t)LONG_Q * HD), room<uint16_t>(LONG_BLOCK * 1024), room<float>((size_t)LONG_Q * 512), room<__m512>(LONG_Q), room<Tail>(1)}, out(room<float>((size_t)LONG_Q * HD)) {}
};

// The products of a lot of `queries` that go to the unit, and nothing else.
static void products(int queries, int chunks) {
#if APPLE_UNIT
    static thread_local std::unique_ptr<OnUnit> room(new OnUnit());
    apple::begin();
    for (int j = 0; j < chunks; j++) for (int g = 0; g < queries / 16; g++) {
        for (int d = 0; d < 4; d++) apple::floats<true>(room->scores[d][0][0][0], 16, room->keys[16 * d][0][0], 64, room->queries[g][16 * d][0]);
        for (int d = 0; d < 4; d++) apple::floats<false>(room->sums[d][0][0][0], 16, room->values[0][2 * d][0], HD * 2, room->weights[0][0]);
    }
    apple::end();
#endif
}

static void measure(const Rings &rings, std::vector<std::unique_ptr<Worker>> &workers, int threads, bool tree, Kind kind, const char *name) {
    const int some = tree ? 4 : 2, M = tree ? 4 : 32, nq = some * M, whole = CONTEXT & ~31, first = (CONTEXT - SEEN + 1) & ~31, lots = tree ? 8 : 48;
    int from[MAX_POS], to[MAX_POS];
    uint64_t see[MAX_POS][2] = {};
    for (int m = 0; m < M; m++) from[m] = CONTEXT + m - SEEN + 1, to[m] = CONTEXT + m + 1, see[m][0] = 1ull << m | (m ? 1 : 0);      // every node of the tree behind the first
    std::atomic<int> ready{0};
    std::vector<std::thread> all;
    apple::off = kind == BY_CORE;
    const Counters before = Counters::now();
    const double start = now();
    for (int t = 0; t < threads; t++) all.emplace_back([&, t] {
        Worker &w = *workers[t];
        tiles_on();
        w.times.clear();
        ready++;
        while (ready.load() < threads) _mm_pause();
        for (const double end = now() + .4; now() < end;) for (int l = 0; l < LAYERS; l++) {
            const KV &kv = rings.heads[2 * l + t % 2];
            const double a = now();
            if (kind == PRODUCTS) products(nq, (whole - first) / 32);
            else {
                Flow f = long_begin(kv, first, tree ? whole : (CONTEXT + M + 31) & ~31, nq, M, from, to, w.memory, [&](int i, float *x) { memcpy(x, &rings.queries[(size_t)i * HD], HD * 4); });
                const Flow mine = f;
                const double b = now();
                long_run(w.memory, f, [](Flow &, float) {});
                if (kind == CHUNKS) { w.times.push_back(now() - b); continue; }
                long_sums(w.memory, nq, w.out);
                if (tree) long_tree(mine, whole, CONTEXT, CONTEXT + M, nq, see, w.out);
                long_means(w.memory, nq, w.out);
            }
            w.times.push_back(now() - a);
        }
    });
    for (auto &t : all) t.join();
    const std::string counted = Counters::now().since(before, now() - start, threads);
    apple::off = false;
    std::vector<double> times;
    for (int t = 0; t < threads; t++) times.insert(times.end(), workers[t]->times.begin(), workers[t]->times.end());
    std::sort(times.begin(), times.end());
    const double middle = 1e6 * times[times.size() / 2];
    printf("%-34s %s, %d threads: best %6.1f, middle %6.1f us a lot, %6.1f a layer; %s\n", name, tree ? "tree of 4" : "reading  ", threads, 1e6 * times[0], middle, middle * lots / threads, counted.c_str());
    fflush(stdout);
}

int main() {
    const Rings rings;
    std::vector<std::unique_ptr<Worker>> workers;
    for (int t = 0; t < THREADS; t++) workers.emplace_back(new Worker());
    std::vector<int> threads;
    for (int t = 1; t < THREADS; t *= 2) threads.push_back(t);
    threads.push_back(THREADS);
    const bool unit = window_on_unit();
#if APPLE_UNIT
    if (!unit) printf(apple::there() ? "Apple's matrix unit does not multiply floats as expected.\n" : "No matrix unit.\n");
#endif
    for (bool tree : {true, false}) for (int t : threads) {
        measure(rings, workers, t, tree, USUAL, unit ? "with the matrix unit" : "the attention");
        measure(rings, workers, t, tree, CHUNKS, "   the whole chunks alone");
        if (!unit) continue;
        measure(rings, workers, t, tree, PRODUCTS, "   the products alone");
        measure(rings, workers, t, tree, BY_CORE, "by the cores alone");
    }
}
