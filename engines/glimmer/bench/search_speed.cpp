// How fast is the search behind a long context (src/far.h), and where does its time go? Half a minute, no download, 150 MB of memory.
//
//   g++ -O3 -std=c++17 -march=native -Isrc bench/search_speed.cpp -o search_speed -lpthread          Linux
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -DTHREADS=8 -Isrc bench/search_speed.cpp -o search_speed   a Mac with eight fast cores
//
// Every thread searches 16,384 slots of its own, 4 MB, with the queries of 16 heads for some positions. Keys, values and queries are made up: 6% of the weights are not 0 and 21% of the
// steps of four slots have one for a given query, as it is for real ones on average. Prints nanoseconds for 4 queries and 64 slots, which are 32,768 products for the scores and as many for the
// values: the best and the middle run of a thread, and the middle one divided by the number of threads. Short runs, so that some of them are not disturbed on a busy computer.
//
// On Apple's processors also without the matrix unit, with products that are not done, which leaves the core's own work, and the products alone.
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

enum { SEARCHED = 16384, MADE = 4096 };                                            // slots of a thread, and different ones among them
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Data {
    Grid grid;
    std::vector<int8_t> units = std::vector<int8_t>((size_t)MADE / SLOTS * UNIT);
    std::vector<float> queries = std::vector<float>((size_t)MAX_Q * HD);

    Data() {
        std::mt19937 rng(1);
        std::normal_distribution<float> normal;
        std::vector<float> k((size_t)MADE * HD), v(k.size());
        float mean[HD], mix[24][HD], size[HD], top[HD] = {}, rms[HD] = {}, wide[HD] = {}, usual[HD];
        for (int i = 0; i < HD; i++) {
            mean[i] = .65f * normal(rng), size[i] = expf(.5f * normal(rng)), usual[i] = 3.87f;
            for (auto &m : mix) m[i] = .2f * normal(rng);
        }
        const auto norm = [](float *x, float to) {
            float s = 1e-3f;
            for (int i = 0; i < HD; i++) s += x[i] * x[i];
            for (int i = 0; i < HD; i++) x[i] *= to / sqrtf(s / HD);
        };
        for (int j = 0; j < MADE; j++) {
            float *const x = &k[(size_t)j * HD], *const y = &v[(size_t)j * HD];
            for (int i = 0; i < HD; i++) x[i] = mean[i] + .3f * normal(rng), y[i] = size[i] * normal(rng);
            for (auto &m : mix) { const float z = normal(rng); for (int i = 0; i < HD; i++) x[i] += z * m[i]; }
            norm(x, 1);
            for (int i = 0; i < HD; i++) x[i] -= mean[i], top[i] = std::max(top[i], fabsf(x[i])), rms[i] += x[i] * x[i] / MADE, wide[i] = std::max(wide[i], fabsf(y[i]));
        }
        for (float &x : rms) x = sqrtf(x);
        make_grid(grid, mean, top, rms, usual, wide);
        for (int j = 0; j < MADE; j++) put8(&units[(size_t)(j / SLOTS) * UNIT], j % SLOTS, &k[(size_t)j * HD], &v[(size_t)j * HD], grid);
        for (int n = 0; n < MAX_Q; n++) {
            float *const q = &queries[(size_t)n * HD];
            for (int i = 0; i < HD; i++) q[i] = .8f * normal(rng);
            for (int r = 0; r < 3; r++) { const float *const x = &k[(size_t)(rng() % MADE) * HD]; for (int i = 0; i < HD; i++) q[i] += .6f * x[i]; }
            norm(q, 3.87f);
        }
    }
};

struct Worker {
    std::unique_ptr<int8_t, void (*)(void *)> slots{(int8_t *)aligned_alloc(1 << 14, (size_t)SEARCHED / SLOTS * UNIT), free};
    std::unique_ptr<char, void (*)(void *)> room{(char *)aligned_alloc(1 << 14, (sizeof(Work) + (1 << 14) - 1) >> 14 << 14), free};
    Work *work = new (room.get()) Work;
    std::vector<double> times;

    explicit Worker(const Data &data) {
        for (size_t at = 0; at < (size_t)SEARCHED / SLOTS * UNIT; at += data.units.size()) memcpy(slots.get() + at, data.units.data(), data.units.size());
    }
};

enum Kind { SEARCH, BY_CORE, OWN_WORK, PRODUCTS };
#if APPLE_UNIT
// The products that a search hands to the unit, and nothing else.
static void products(Worker &w, int queries) {
    struct Room { alignas(128) int8_t keys[2][HD][SLOTS]; int16_t scores[2][2][32][2][SLOTS / 2]; };
    static thread_local std::unique_ptr<Room> room(new Room());
    apple::begin();
    for (int u = 0, n = 0; u < SEARCHED / SLOTS; u++) for (int set = 0; set < queries / 32; set++, n++)
        apple::product(room->scores[n % 2][0][0][0], 2, HD / 2, room->keys[u % 2][0], w.work->turned[set / 2][0], set % 2);
    apple::end();
}
#endif

static void measure(const Data &data, std::vector<std::unique_ptr<Worker>> &workers, int threads, int positions, Kind kind, const char *name) {
    const int queries = 16 * positions;
    std::atomic<int> ready{0};
    std::vector<std::thread> all;
#if APPLE_UNIT
    apple::off = kind == BY_CORE, apple::empty = kind == OWN_WORK;
#endif
    const Counters before = Counters::now();
    const double start = now();
    for (int t = 0; t < threads; t++) all.emplace_back([&, t] {
        Worker &w = *workers[t];
        tiles_on();
        far_::queries(*w.work, data.grid, data.queries.data(), queries);
        w.times.clear();
        ready++;
        while (ready.load() < threads) _mm_pause();
        for (const double end = now() + .3; now() < end;) {
            const double a = now();
#if APPLE_UNIT
            if (kind == PRODUCTS) products(w, queries); else
#endif
            {
                far_::queries(*w.work, data.grid, data.queries.data(), queries);
                far_::far(*w.work, w.slots.get(), 0, SEARCHED / SLOTS);
            }
            w.times.push_back(now() - a);
        }
    });
    for (auto &t : all) t.join();
    const std::string counted = Counters::now().since(before, now() - start, threads);
    std::vector<double> times;
    for (int t = 0; t < threads; t++) times.insert(times.end(), workers[t]->times.begin(), workers[t]->times.end());
    std::sort(times.begin(), times.end());
    const double each = 1e9 / (SEARCHED / SLOTS * (queries / 4));
    printf("%-26s %2d positions, %2d threads: best %4.0f, middle %4.0f ns, %4.0f for all together; %s\n", name, positions, threads, times[0] * each, times[times.size() / 2] * each, times[times.size() / 2] * each / threads, counted.c_str());
    fflush(stdout);
}

int main() {
    const Data data;
    std::vector<std::unique_ptr<Worker>> workers;
    for (int t = 0; t < THREADS; t++) workers.emplace_back(new Worker(data));
    std::vector<int> threads;
    for (int t = 1; t < THREADS; t *= 2) threads.push_back(t);
    threads.push_back(THREADS);
#if APPLE_UNIT
    const bool unit = apple::there();
#else
    const bool unit = false;
#endif
    for (int t : threads) {
        measure(data, workers, t, 4, SEARCH, unit ? "with the matrix unit" : "the search");
        if (!unit) continue;
        measure(data, workers, t, 4, BY_CORE, "   by the core alone");
        measure(data, workers, t, 4, OWN_WORK, "   the core's own work");
        measure(data, workers, t, 4, PRODUCTS, "   the products");
    }
    for (int positions : {1, 2, 8, 16}) measure(data, workers, THREADS, positions, SEARCH, unit ? "with the matrix unit" : "the search");
}
