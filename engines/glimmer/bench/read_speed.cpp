// How fast do threads read memory on this computer, and how should they ask for it? Under a minute, no download, 1 GB of memory.
//
//   g++ -O3 -std=c++17 -march=native -Isrc bench/read_speed.cpp -o read_speed -lpthread
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -DTHREADS=8 -Isrc bench/read_speed.cpp -o read_speed          a Mac with eight fast cores
//
// With few positions in a pass the engine waits for its weights. This is the least that they can take: loads and nothing else, with
//   hints (prefetch instructions) of four kinds, from 2 to 128 KB ahead
//   loads that promise not to need the data again (LDNP)
//   several places that one thread reads in turn
//   the order in which src/direct.h takes a block of 4 KB: 64 of every 256 bytes, four times
// Prints GB/s for all threads together: of each thread the middle of many short times, then the sum. The best of four rounds, because of other programs. The last
// lines show whether the memory needs time to get to its full speed.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>
#include "system.h"

#ifndef THREADS
#define THREADS 4
#endif
#ifdef __APPLE__
enum { LINE = 128 };                                                              // bytes that a hint brings
#else
enum { LINE = 64 };
#endif
enum { BLOCK = 4096, PIECE = 64 * BLOCK };                                        // bytes: of the kernel's block, and between two looks at the clock
enum Order { IN_ORDER, AS_KERNEL };
enum Hint { NONE, FIRST, FIRST_ONCE, SECOND, SECOND_ONCE };                       // to the first or second level of the cache. ONCE: the data are not needed again
enum Load { USUAL, ONCE };
struct Way { const char *name; Order order; Hint hint; long ahead; Load load; int places; };

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double middle(std::vector<double> &x) { std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end()); return x[x.size() / 2]; }

#define AI __attribute__((always_inline)) inline
#if defined(__aarch64__)
template <Hint H> static AI void hint(const uint8_t *p) {
    if (H == FIRST) __asm__ volatile("prfm pldl1keep, [%0]" : : "r"(p));
    if (H == FIRST_ONCE) __asm__ volatile("prfm pldl1strm, [%0]" : : "r"(p));
    if (H == SECOND) __asm__ volatile("prfm pldl2keep, [%0]" : : "r"(p));
    if (H == SECOND_ONCE) __asm__ volatile("prfm pldl2strm, [%0]" : : "r"(p));
}
template <Load L> static AI void load(const uint8_t *p) {                         // 64 bytes
    if (L == USUAL) __asm__ volatile("ldp q0, q1, [%0]\n ldp q2, q3, [%0, #32]" : : "r"(p) : "v0", "v1", "v2", "v3");
    else __asm__ volatile("ldnp q0, q1, [%0]\n ldnp q2, q3, [%0, #32]" : : "r"(p) : "v0", "v1", "v2", "v3");
}
#else
template <Hint H> static AI void hint(const uint8_t *p) {
    if (H == FIRST) __asm__ volatile("prefetcht0 (%0)" : : "r"(p));
    if (H == FIRST_ONCE) __asm__ volatile("prefetchnta (%0)" : : "r"(p));
    if (H == SECOND) __asm__ volatile("prefetcht1 (%0)" : : "r"(p));
    if (H == SECOND_ONCE) __asm__ volatile("prefetcht2 (%0)" : : "r"(p));
}
template <Load L> static AI void load(const uint8_t *p) {                         // memory that is cached has no loads of its own kind for this
#ifdef __AVX512F__
    __asm__ volatile("vmovdqa64 (%0), %%zmm16" : : "r"(p) : "xmm16");
#else
    __asm__ volatile("vmovdqa (%0), %%ymm0\n vmovdqa 32(%0), %%ymm1" : : "r"(p) : "xmm0", "xmm1");
#endif
}
#endif

// A block of 4 KB, and hints for the bytes `ahead` of it.
template <Order O, Hint H, Load L> static AI void block(const uint8_t *p, long ahead) {
    for (int i = 0; i < 64; i++) {
        if (H != NONE && i % (LINE / 64) == 0) hint<H>(p + ahead + i * 64);
        load<L>(p + (O == IN_ORDER ? i * 64 : i % 16 * 256 + i / 16 * 64));
    }
}
// Bytes [at, at + PIECE), or as much from several places in turn, a block from each.
template <Order O, Hint H, Load L> static __attribute__((noinline)) void piece(const uint8_t *p, size_t apart, int places, long ahead) {
    for (int b = 0; b < PIECE / BLOCK / places; b++) for (int k = 0; k < places; k++) block<O, H, L>(p + k * apart + b * BLOCK, ahead);
}
typedef void (*Piece)(const uint8_t *, size_t, int, long);
template <Order O, Load L> static Piece piece_for(Hint h) {
    switch (h) {
        case NONE: return piece<O, NONE, L>;
        case FIRST: return piece<O, FIRST, L>;
        case FIRST_ONCE: return piece<O, FIRST_ONCE, L>;
        case SECOND: return piece<O, SECOND, L>;
        default: return piece<O, SECOND_ONCE, L>;
    }
}
static Piece piece_for(const Way &w) { return w.load == ONCE ? piece_for<IN_ORDER, ONCE>(w.hint) : w.order == IN_ORDER ? piece_for<IN_ORDER, USUAL>(w.hint) : piece_for<AS_KERNEL, USUAL>(w.hint); }

struct Free { void operator()(void *p) const { free(p); } };
typedef std::unique_ptr<uint8_t[], Free> Room;

// Seconds that each piece took, for `seconds`. The hints go beyond the end of the region: they do no harm there.
static std::vector<double> read(const uint8_t *p, size_t bytes, const Way &way, double seconds) {
    const Piece f = piece_for(way);
    const size_t apart = bytes / way.places / PIECE * PIECE, step = PIECE / way.places;
    std::vector<double> took;
    took.reserve(1 << 16);
    size_t at = 0;
    for (double t = now(), end = t + seconds; t < end || took.size() < 9; at = at + 2 * step <= apart ? at + step : 0) {
        f(p + at, apart, way.places, way.ahead);
        const double u = now();
        took.push_back(u - t), t = u;
    }
    return took;
}
// work(thread) on `threads` threads that start together.
template <class Work> static void together(int threads, const Work &work) {
    static const std::vector<int> processors = system_::processors();
    std::atomic<int> ready{0};
    std::vector<std::thread> all;
    for (int t = 0; t < threads; t++) all.emplace_back([&, t] {
        system_::stay_on(processors[t % processors.size()]);
        ready++;
        while (ready < threads) std::this_thread::yield();
        work(t);
    });
    for (std::thread &t : all) t.join();
}

int main() {
    const size_t bytes = ((size_t)1 << 30) / THREADS / PIECE * PIECE;               // for each thread, much more than a cache
    std::vector<Room> memory(THREADS);
    together(THREADS, [&](int t) {
        memory[t].reset((uint8_t *)aligned_alloc(16384, bytes));
        system_::large_pages(memory[t].get(), bytes);
        uint64_t x = 88172645463325252u + t;
        for (size_t i = 0; i < bytes; i += 8) { x ^= x << 13, x ^= x >> 7, x ^= x << 17; *(uint64_t *)&memory[t][i] = x; }
    });
    std::vector<int> threads = {1};
    if (THREADS >= 4) threads.push_back(2);
    if (THREADS > 4) threads.push_back(THREADS / 2);
    threads.push_back(THREADS);

    std::vector<Way> ways = {{"in order, no hints", IN_ORDER, NONE, 0, USUAL, 1}, {"in order, no hints, not needed again", IN_ORDER, NONE, 0, ONCE, 1}};
    static char names[4][4][64];
    const char *const kinds[] = {"to the first level", "to the first, not needed again", "to the second level", "to the second, not needed again"};
    for (int k = 0; k < 4; k++) for (int a = 0; a < 4; a++) {
        const long ahead = 2l << 2 * a;                                           // 2, 8, 32, 128 KB
        snprintf(names[k][a], 64, "hints %s, %ld KB ahead", kinds[k], ahead);
        ways.push_back({names[k][a], IN_ORDER, (Hint)(FIRST + k), ahead * 1024, USUAL, 1});
    }
    ways.insert(ways.end(), {{"8 KB ahead, not needed again, both", IN_ORDER, FIRST_ONCE, 8192, ONCE, 1}, {"2 places in turn, no hints", IN_ORDER, NONE, 0, USUAL, 2}, {"4 places in turn, no hints", IN_ORDER, NONE, 0, USUAL, 4},
        {"8 places in turn, no hints", IN_ORDER, NONE, 0, USUAL, 8}, {"4 places in turn, 8 KB ahead", IN_ORDER, FIRST, 8192, USUAL, 4}, {"the kernel's order, no hints", AS_KERNEL, NONE, 0, USUAL, 1},
        {"the kernel's order, 8 KB ahead", AS_KERNEL, FIRST, 8192, USUAL, 1}, {"the kernel's order, to the second, 32 KB", AS_KERNEL, SECOND, 32768, USUAL, 1}});

    printf("GB/s, all threads together\n%-60s", "threads");
    for (int n : threads) printf(" %6d", n);
    printf("\n");
    std::vector<std::vector<double>> best(ways.size(), std::vector<double>(threads.size()));
    for (int round = 0; round < 4; round++) for (size_t w = 0; w < ways.size(); w++) for (size_t i = 0; i < threads.size(); i++) {
        std::vector<double> speed(threads[i]);
        together(threads[i], [&](int t) { std::vector<double> took = read(memory[t].get(), bytes, ways[w], .025); speed[t] = (double)PIECE / middle(took) / 1e9; });
        double sum = 0;
        for (double x : speed) sum += x;
        best[w][i] = std::max(best[w][i], sum);
    }
    for (size_t w = 0; w < ways.size(); w++) {
        printf("%-60s", ways[w].name);
        for (double x : best[w]) printf(" %6.0f", x);
        printf("\n");
    }

    printf("%d threads in order without hints, GB/s after\n", THREADS);
    std::vector<std::vector<double>> took(THREADS);
    together(THREADS, [&](int t) { took[t] = read(memory[t].get(), bytes, ways[0], 2.1); });
    const double after[] = {0, .005, .01, .02, .05, .1, .2, .5, 1, 2};
    for (double a : after) {
        double sum = 0;
        for (auto &x : took) {                                                     // the middle of 16 pieces of each thread
            double t = 0;
            size_t i = 0;
            while (i + 17 < x.size() && t < a) t += x[i++];
            std::vector<double> some(x.begin() + i, x.begin() + std::min(i + 16, x.size()));
            sum += (double)PIECE / middle(some) / 1e9;
        }
        printf("  %4.0f ms %4.0f", a * 1000, sum);
    }
    printf("\n");
}
