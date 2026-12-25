// How fast is the search behind a long context (src/far.h), and where does its time go? About a minute, no download, 150 MB of memory.
//
//   g++ -O3 -std=c++17 -march=native -ffp-contract=off -Isrc bench/search_speed.cpp -o search_speed -lpthread          Linux
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -ffp-contract=off -DTHREADS=8 -Isrc bench/search_speed.cpp -o search_speed   a Mac with eight fast cores; with -DFAR_TIMES only a table of
//                                                                                                                       the parts of a search, 5 seconds
//
// Every thread searches 16,384 slots of its own, 4 MB, with the queries of 16 heads for some positions. Keys, values and queries are made up so that the weights look like those of real ones
// behind 127,000 tokens (six heads of layers 3, 7 and 11, four positions: 7 to 35% of the weights are not 0, 19 to 62% of the steps of four slots have one for a given query, 15 to 89% of the
// slots have one for eight queries or more): 23%, 48% and half of the slots here. Prints nanoseconds for 4 queries and 64 slots, which are 32,768 products for the scores and as many for the
// values: the best and the middle run of a thread, and the middle one divided by the number of threads. Short runs, so that some of them are not disturbed on a busy computer.
//
// On Apple's processors also without the matrix unit, and the products alone that are handed to the unit: as many for either search. What is left of a search is about the core's own work. At the
// end the search with other settings, in turns: from how many queries on the unit takes a step (by_unit::least_queries), how much the core may take out of a product before the next one begins
// (most_left), and without hints for the memory.
//
// "by a sample": the search of src/sample.h, which reads the upper halves of all keys, but the values of only a few slots. Here the keys and queries are others: 6% of the weights are not 0,
// and the number of lots is such that they take as many slots as real ones do: one of less than a lot in five units, and a larger one in 25.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <thread>
#include <vector>
#include "far.h"
#include "counters.h"

#ifndef THREADS
#define THREADS 4
#endif
using namespace far_;

enum { SEARCHED = 16384 };                                                         // slots of a thread
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Data {
    const bool popular;
    const int made;                                                               // slots that differ from each other
    Grid grid;
    std::vector<int8_t> units = std::vector<int8_t>((size_t)made / SLOTS * UNIT);
    std::vector<float> own = std::vector<float>((size_t)MAX_Q * HD);
    float heads[16][HD] = {};

    // popular: some steps of four slots are what all heads look for, and the queries of a head for all positions are alike.
    explicit Data(bool popular_) : popular(popular_), made(popular_ ? SEARCHED : SEARCHED / 4) {
        std::mt19937 rng(1);
        std::normal_distribution<float> normal;
        std::vector<float> k((size_t)made * HD), v(k.size());
        float mean[HD], mix[24][HD], size[HD], wanted[HD], top[HD] = {}, rms[HD] = {}, wide[HD] = {}, usual[HD];
        for (int i = 0; i < HD; i++) {
            mean[i] = .65f * normal(rng), size[i] = expf(.5f * normal(rng)), usual[i] = 3.87f;
            if (popular) wanted[i] = normal(rng);
            for (auto &m : mix) m[i] = .2f * normal(rng);
        }
        float pull = 0;
        for (int j = 0; j < made; j++) {
            float *const x = &k[(size_t)j * HD], *const y = &v[(size_t)j * HD];
            for (int i = 0; i < HD; i++) x[i] = mean[i] + .3f * normal(rng), y[i] = size[i] * normal(rng);
            for (auto &m : mix) { const float z = normal(rng); for (int i = 0; i < HD; i++) x[i] += z * m[i]; }
            if (popular && j % 4 == 0) pull = .5f * (expf(.3f * normal(rng)) - 1);
            if (popular) for (int i = 0; i < HD; i++) x[i] += pull * wanted[i];
            norm(x, 1);
            for (int i = 0; i < HD; i++) x[i] -= mean[i], top[i] = std::max(top[i], fabsf(x[i])), rms[i] += x[i] * x[i] / made, wide[i] = std::max(wide[i], fabsf(y[i]));
        }
        for (float &x : rms) x = sqrtf(x);
        make_grid(grid, mean, top, rms, usual, wide);
        for (int j = 0; j < made; j++) put8(&units[(size_t)(j / SLOTS) * UNIT], j % SLOTS, &k[(size_t)j * HD], &v[(size_t)j * HD], grid);
        const auto add_keys = [&](float *q, float each) {
            for (int r = 0; r < 3; r++) { const float *const x = &k[(size_t)(rng() % made) * HD]; for (int i = 0; i < HD; i++) q[i] += each * x[i]; }
        };
        if (popular) for (auto &q : heads) {
            for (int i = 0; i < HD; i++) q[i] = 2 * wanted[i] + .5f * normal(rng);
            add_keys(q, 1);
        }
        for (int n = 0; n < MAX_Q; n++) {
            float *const q = &own[(size_t)n * HD];
            for (int i = 0; i < HD; i++) q[i] = (popular ? .3f : .8f) * normal(rng);
            if (!popular) add_keys(q, .6f);
        }
    }
    static void norm(float *x, float to) {
        float s = 1e-3f;
        for (int i = 0; i < HD; i++) s += x[i] * x[i];
        for (int i = 0; i < HD; i++) x[i] *= to / sqrtf(s / HD);
    }
    // Of 16 heads for some positions, those of a head side by side.
    std::vector<float> queries(int positions) const {
        std::vector<float> all(own.begin(), own.begin() + 16 * positions * HD);
        for (int n = 0; n < 16 * positions; n++) {
            float *const q = &all[(size_t)n * HD];
            for (int i = 0; i < HD; i++) q[i] += heads[n / positions][i];
            norm(q, popular ? 1.6f : 1.935f);
        }
        return all;
    }
};

struct Worker {
    std::unique_ptr<int8_t, void (*)(void *)> slots{(int8_t *)aligned_alloc(1 << 14, (size_t)SEARCHED / SLOTS * UNIT), free};
    std::unique_ptr<char, void (*)(void *)> room{(char *)aligned_alloc(1 << 14, (sizeof(Work) + (1 << 14) - 1) >> 14 << 14), free};
    Work *work = new (room.get()) Work;
    std::unique_ptr<int8_t, void (*)(void *)> copy{(int8_t *)aligned_alloc(1 << 14, (size_t)SEARCHED / SLOTS * UNIT), free};
    Cache halves;                                                                 // the slots for the search by a sample, in halves
    std::unique_ptr<Asked> asked{new Asked()};
    std::unique_ptr<Taken> taken{new Taken()};
    std::unique_ptr<Desk> desk{new Desk()};
    double light = 0;                                                             // slots of less than a lot, for a query and a unit
    std::vector<double> times;
#ifdef FAR_TIMES
    uint64_t spent[plain::by_unit::PARTS];
#endif

    Worker(const Data &data, const Data &sampled) {
        for (size_t at = 0; at < (size_t)SEARCHED / SLOTS * UNIT; at += data.units.size()) {
            memcpy(slots.get() + at, data.units.data(), data.units.size());
            memcpy(copy.get() + at, sampled.units.data(), sampled.units.size());
        }
        halves.grid = sampled.grid, halves.units = copy.get(), to_halves(halves, SEARCHED);
    }
};

enum Kind { SEARCH, BY_CORE, PRODUCTS, SAMPLE, SAMPLE_BY_CORE };
enum { LOTS = 58 };
#if APPLE_UNIT
// The products that a search hands to the unit, and nothing else: all scores, and the sums of half of the slots.
static void products(Worker &w, int queries) {
    using namespace plain::by_unit;
    Room *const room = &Room::own();
    const bool wide = queries > 32;
    apple::begin();
    for (int u = 0; u < SEARCHED / SLOTS; u++) for (int team = 0; team < queries; team += TEAM) {
        const int8_t *const asked = w.work->turned[team / TEAM][0], *const keys = room->keys[u % BLOCK][0];
        int16_t *const scores = room->scores[0];
        if (wide) apple::product(scores, 2, HD / 2, asked, keys, 0), apple::product(scores + 2 * SECOND_HALF, 2, HD / 2, asked, keys, 1);
        else apple::product_tall(scores, 2, HD / 2, asked, keys);
        enum { UNITS = 4 };                                                       // whose sums are one product
        if (u % UNITS != UNITS - 1) continue;
        const Pack &p = room->pack[u / UNITS % PACKS];
        for (int half = 0; half < 2; half++) {
            int16_t (*const sums)[TEAM / 2][64] = room->sums[u / UNITS % PACKS][half];
            if (wide) for (int odd = 0; odd < 2; odd++) apple::product(sums[odd][0], 1, UNITS * SLOTS / 2, p.values[half][0], (const int8_t *)p.weights[0], odd);
            else apple::product_of_pairs(sums[0][0], UNITS * SLOTS / 2, p.values[half][0], (const int8_t *)p.pairs[0]);
        }
    }
    apple::end();
}
#endif

// The times of all threads for a search, in order. counted: what the processor's counters say.
static std::vector<double> timed(const Data &data, const Data &sampled, std::vector<std::unique_ptr<Worker>> &workers, int threads, int positions, Kind kind, double seconds, std::string *counted = 0) {
    const int queries = 16 * positions;
    std::atomic<int> ready{0};
    std::vector<std::thread> all;
#if APPLE_UNIT
    apple::off = kind == BY_CORE || kind == SAMPLE_BY_CORE;
#endif
    const bool sample = kind == SAMPLE || kind == SAMPLE_BY_CORE;
    const std::vector<float> q = (sample ? sampled : data).queries(positions);
    const Counters before = Counters::now();
    const double start = now();
    for (int t = 0; t < threads; t++) all.emplace_back([&, t] {
        Worker &w = *workers[t];
        tiles_on();
        const auto &c = w.halves;
        const int all_queries = (queries + 31) / 32 * 32;
        if (sample) {
            own_queries(*w.work, c.grid, q.data(), 0, queries), ask(*w.asked, *w.work, c.halves.steps, 0, queries);
            guess(*w.asked, *w.work, (const uint8_t *)c.units, 0, SEARCHED / SLOTS, 0, queries), cut(*w.asked, *w.work, c.halves.steps, LOTS, 0, queries), w.asked->nobody(queries);
        } else far_::queries(*w.work, data.grid, q.data(), queries);
        w.times.clear();
        ready++;
        while (ready.load() < threads) _mm_pause();
#ifdef FAR_TIMES
        auto &spent = plain::by_unit::Room::own().spent;
        spent = {}, spent.last = spent.clock();
#endif
        for (const double end = now() + seconds; now() < end;) {
            const double a = now();
#if APPLE_UNIT
            if (kind == PRODUCTS) products(w, queries); else
#endif
            if (sample) {
                Look m = {w.asked.get(), w.taken.get(), (const uint8_t *)c.units, &c.halves.steps, 0, 0, SEARCHED / SLOTS / BLOCK, 0, 0, all_queries};
                w.taken->clear(0, all_queries), look(m, *w.desk, [](Look &) { return false; });
            } else {
                far_::queries(*w.work, data.grid, q.data(), queries);
                far_::far(*w.work, w.slots.get(), 0, SEARCHED / SLOTS);
            }
            w.times.push_back(now() - a);
        }
#ifdef FAR_TIMES
        std::copy(spent.ticks, spent.ticks + plain::by_unit::PARTS, w.spent);
#endif
        w.light = 0;
        if (sample) for (int i = 0; i < queries; i++) w.light += (double)w.taken->count[i] / queries / (SEARCHED / SLOTS);
    });
    for (auto &t : all) t.join();
    if (counted) *counted = Counters::now().since(before, now() - start, threads);
    std::vector<double> times;
    for (int t = 0; t < threads; t++) times.insert(times.end(), workers[t]->times.begin(), workers[t]->times.end());
    std::sort(times.begin(), times.end());
    for (double &x : times) x *= 1e9 / (SEARCHED / SLOTS * (queries / 4));
    return times;
}
static void measure(const Data &data, const Data &sampled, std::vector<std::unique_ptr<Worker>> &workers, int threads, int positions, Kind kind, const char *name) {
    std::string counted;
    const auto times = timed(data, sampled, workers, threads, positions, kind, .3, &counted);
    const double middle = times[times.size() / 2];
    printf("%-26s %2d positions, %2d threads: best %4.0f, middle %4.0f ns, %4.0f for all together; %s\n", name, positions, threads, times[0], middle, middle / threads, counted.c_str());
    if (kind == SAMPLE && positions == 16) printf("%-26s a query took %.2f slots of less than a lot in a unit\n", "", workers[0]->light);
    fflush(stdout);
}

#if APPLE_UNIT
// The search with other settings against the usual one, in turns.
static void settings(const Data &data, const Data &sampled, std::vector<std::unique_ptr<Worker>> &workers, int positions) {
    using namespace plain;
    struct Setting { const char *name; int least, left; bool hints; };
    const int least = by_unit::least_queries, left = by_unit::most_left;
    const bool usual = hints;
    const Setting all[] = {{"as it is", least, left, usual}, {"the unit from 2 of 64 queries", 2, left, usual}, {"from 8", 8, left, usual}, {"from 16", 16, left, usual}, {"10 left to the core", least, 10, usual},
                           {"20", least, 20, usual}, {"80", least, 80, usual}, {"any number", least, 1 << 20, usual}, {usual ? "without hints" : "with hints", least, left, !usual}};
    enum { SETTINGS = sizeof all / sizeof *all, ROUNDS = 9 };
    double middle[SETTINGS][ROUNDS];
    for (int round = 0; round < ROUNDS; round++) for (int i = 0; i < SETTINGS; i++) {
        const int which = (i + round) % SETTINGS;
        by_unit::least_queries = all[which].least, by_unit::most_left = all[which].left, hints = all[which].hints;
        const auto times = timed(data, sampled, workers, THREADS, positions, SEARCH, .07);
        middle[which][round] = times[times.size() / 2];
    }
    by_unit::least_queries = least, by_unit::most_left = left, hints = usual;
    printf("other settings, %d positions, middle ns of %d rounds (rounds in which it was faster than the first):", positions, (int)ROUNDS);
    for (int i = 0; i < SETTINGS; i++) {
        int faster = 0;
        for (int round = 0; round < ROUNDS; round++) faster += middle[i][round] < middle[0][round];
        std::vector<double> x(middle[i], middle[i] + ROUNDS);
        std::sort(x.begin(), x.end());
        printf("%s %s %.0f", i ? ";" : "", all[i].name, x[ROUNDS / 2]);
        if (i) printf(" (%d)", faster);
    }
    printf("\n"), fflush(stdout);
}
#endif
#ifdef FAR_TIMES
// Where the time of a thread goes, by the marks in src/far_apple.h.
static void parts(const Data &data, const Data &sampled, std::vector<std::unique_ptr<Worker>> &workers, int threads, int positions) {
    static const char *const NAMES[] = {"outside", "keys by dimension", "products for the scores handed over", "waiting for them", "weights", "rare slots", "totals", "values", "lists for the core", "products of weights and values handed over",
                                        "their sums", "sums by the core"};
    static_assert(sizeof NAMES / sizeof *NAMES == plain::by_unit::PARTS, "");
    const auto times = timed(data, sampled, workers, threads, positions, SEARCH, .5);
    uint64_t hertz;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(hertz));
    double ticks[plain::by_unit::PARTS] = {}, sum = 0, searches = 0;
    for (int t = 0; t < threads; t++) {
        searches += workers[t]->times.size();
        for (int i = 0; i < plain::by_unit::PARTS; i++) ticks[i] += workers[t]->spent[i], sum += workers[t]->spent[i];
    }
    const double each = 1e9 / hertz / searches / (SEARCHED / SLOTS * 4 * positions);
    printf("%2d positions, %d threads: %.0f ns (middle search %.0f):", positions, threads, sum * each, times[times.size() / 2]);
    for (int i = 0; i < plain::by_unit::PARTS; i++) printf("%s %s %.1f", i ? "," : "", NAMES[i], ticks[i] * each);
    printf("\n"), fflush(stdout);
}
#endif

int main() {
    const Data data(true), sampled(false);
    std::vector<std::unique_ptr<Worker>> workers;
    for (int t = 0; t < THREADS; t++) workers.emplace_back(new Worker(data, sampled));
    std::vector<int> threads;
    for (int t = 1; t < THREADS; t *= 2) threads.push_back(t);
    threads.push_back(THREADS);
#if APPLE_UNIT
    const bool unit = apple::there();
#else
    const bool unit = false;
#endif
#ifdef FAR_TIMES
    if (!unit) return printf("no matrix unit here\n"), 1;
    for (int t : {1, THREADS}) for (int positions : {1, 2, 4, 8, 16}) parts(data, sampled, workers, t, positions);
    return 0;
#endif
    const char *const usual = unit ? "with the matrix unit" : "the search";
    const auto time = [&](int t, int positions, Kind kind, const char *name) { measure(data, sampled, workers, t, positions, kind, name); };
    for (int t : threads) {
        time(t, 4, SEARCH, usual), time(t, 4, SAMPLE, "by a sample");
        if (!unit) continue;
        time(t, 4, SAMPLE_BY_CORE, "   by the core alone");
        time(t, 4, BY_CORE, "all slots by the core alone");
        time(t, 4, PRODUCTS, "   the products");
    }
    for (int positions : {1, 2, 8, 16}) time(THREADS, positions, SEARCH, usual), time(THREADS, positions, SAMPLE, "by a sample");
#if APPLE_UNIT
    if (unit) for (int positions : {1, 4, 16}) settings(data, sampled, workers, positions);
#endif
}
