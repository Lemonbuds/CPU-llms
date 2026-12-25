// How should weights lie in memory, and how should a thread ask for them, so that they arrive while it still multiplies the ones before? Under a minute, no
// download, 1 GB of memory.
//
//   g++ -O3 -std=c++17 -march=native -mno-amx-tile -Isrc bench/fetch_speed.cpp -o fetch_speed -lpthread
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -DTHREADS=8 -Isrc bench/fetch_speed.cpp -o fetch_speed          a Mac with eight fast cores
//
// With few positions in a pass a block of 8,192 weights, 4 KB in 4 bits, takes about as long to multiply as memory takes to bring it. A thread should need the longer
// of the two times and not their sum. This measures the kernel of src/direct.h with weights that come from memory, in three orders:
//   16 streams      as in the files: rows r, r + 16, r + 32 and r + 48 of a block are neighbours, and the next row lies in the next of 16 places far apart
//   one stream      the same, but the 16 parts of a block follow each other
//   order of use    one row after the other, as the kernel takes them
// and with hints (prefetch instructions) for a later block: all at once before each block, or spread over the time that a block takes, to the first or the second
// level of the cache, or with the promise that the data are not needed again. On Apple's processors also with a real load for every page, before or after the hints
// get there: a hint for a page that the processor has not used lately may come to nothing. bench/read_speed.cpp shows how fast this computer reads if it does
// nothing else.
// Prints the nanoseconds a block takes a thread (of each thread the middle of many short times, then the mean over the threads), and first the time for computing
// alone and the speed of the memory. The best of four rounds, because of other programs.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#include "sweep.h"
#include "system.h"

#ifndef THREADS
#define THREADS 4
#endif
#if !DIRECT
#error "src/direct.h is for processors without tile instructions: compile with -mno-amx-tile"
#endif
using direct::LINE;                                                               // bytes that a hint brings
enum { BLOCK = 4096, DEEP = SET / 2, GROUPS = 26, PAGE = 16384 };                  // GROUPS: of 256 inputs, as the hidden states of the model. PAGE: Apple's
enum Order { MANY, ONE, AS_USED };
enum Hints { NONE, AT_ONCE, SPREAD, TWICE, NOT_AGAIN, SECOND };                    // TWICE: from far ahead to the second level of the cache and from near to the first. NOT_AGAIN, SECOND: spread too

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Free { void operator()(void *p) const { free(p); } };
template <class X> using Room = std::unique_ptr<X[], Free>;
template <class X> static Room<X> room(size_t n) { return Room<X>((X *)aligned_alloc(16384, (n * sizeof(X) + 16383) / 16384 * 16384)); }

struct Way { Order order; Hints hints; int near, far; const char *name; int touch = 0; };        // near, far, touch: blocks ahead. touch: where a page gets a real load, 0: none

// A load whose result nobody needs.
static inline void load(const uint8_t *p) {
#ifdef __aarch64__
    asm volatile("ldrb wzr, [%0]" : : "r"(p));
#else
    asm volatile("movb (%0), %%al" : : "r"(p) : "rax");
#endif
}

// Part PART of PARTS of the positions of a block, as direct::positions<PACKED>, with rows in any order and with hints for a later block.
template <Order ORDER, Hints HINTS, int N, int C, int PARTS> static __attribute__((noinline)) void positions(const uint8_t *q, size_t gap, int part, ptrdiff_t near, ptrdiff_t far, const int8_t *a, const float *f, const Side &m, float *y) {
    using namespace direct;
    enum { COLUMNS = 16 / LANES / C, STEPS = 16 * COLUMNS, LINES = BLOCK / LINE / PARTS, NARROW = narrow(PACKED), FULL = NARROW ? C : 1 };
    const size_t row = ORDER == AS_USED ? 64 : ORDER == ONE ? 256 : gap, quarters = ORDER == AS_USED ? 1024 : 64;
    const auto hint = [&](int i) DIRECT_AI {
        const uint8_t *const p = q + (ORDER == AS_USED ? (size_t)i * LINE : i % 16 * row + (size_t)(i / 16) * LINE);
        _mm_prefetch((const char *)p + near, HINTS == NOT_AGAIN ? _MM_HINT_NTA : HINTS == SECOND ? _MM_HINT_T1 : _MM_HINT_T0);
        if (HINTS == TWICE) _mm_prefetch((const char *)p + far, _MM_HINT_T1);
    };
    const V mask = all(15);
    int step = 0;
    for (int column = 0; column < 16 / LANES; column += C) {
        V low[C][N], high[C][N], all_low[FULL][N], all_high[FULL][N];
        const auto every = [](auto &&g) DIRECT_AI { times<C>([&](auto c) DIRECT_AI { times<N>([&](auto n) DIRECT_AI { g(c.value, n.value); }); }); };
        every([&](int c, int n) DIRECT_AI { low[c][n] = high[c][n] = zero(); if (NARROW) all_low[c][n] = all_high[c][n] = zero(); });
        for (int quarter = 0; quarter < 4; quarter++) {
            const uint8_t *w = q + quarters * quarter + 4 * LANES * column;
            const int8_t *x = a + 1024 * quarter;
            for (int j = 0; j < 4; j++, w += 4 * row, x += 16, step++) {
                if (HINTS >= SPREAD) {
                    if (LINES >= STEPS) times<LINES / STEPS + (LINES < STEPS)>([&](auto i) DIRECT_AI { hint(part * LINES + step * (LINES / STEPS) + i.value); });
                    else if (step % (STEPS / LINES) == 0) hint(part * LINES + step / (STEPS / LINES));
                }
                In in[N];
                times<N>([&](auto n) DIRECT_AI { in[n.value] = inputs(x + 64 * n.value); });
                V rest[C];
                Above above[C];                                                       // for the trellis codes only
                times<4>([&](auto r) DIRECT_AI {
                    times<C>([&](auto c) DIRECT_AI {
                        V l, h;
                        apart<PACKED, r.value>(w + r.value * row + 4 * LANES * c.value, mask, nullptr, rest[c.value], above[c.value], l, h);
                        times<N>([&](auto n) DIRECT_AI { add<PACKED, r.value>(low[c.value][n.value], high[c.value][n.value], l, h, in[n.value]); });
                    });
                });
                if (NARROW && j % 2) every([&](int c, int n) DIRECT_AI {
                    all_low[c][n] = widen(all_low[c][n], low[c][n]), all_high[c][n] = widen(all_high[c][n], high[c][n]);
                    low[c][n] = high[c][n] = zero();
                });
            }
        }
        times<C>([&](auto c) DIRECT_AI {
            const int at = LANES * (column + c.value);
            const float *const s = (const float *)&m + at;
            const F d0 = get(s), o0 = get(s + 16), d1 = get(s + 32), o1 = get(s + 48);
            const auto &sums = NARROW ? all_low[c.value % FULL] : low[c.value], &high_sums = NARROW ? all_high[c.value % FULL] : high[c.value];
            times<N>([&](auto n) DIRECT_AI {
                float *const to = y + 16 * n.value + at;
                const F scale = same(f[n.value]), sum = same(f[32 + n.value]);
                V upper_sum = high_sums[n.value];
                if (whole(PACKED)) upper_sum = upper<PACKED>(upper_sum, sums[n.value], sum);
                const F l = times_plus(o0, sum, real(sums[n.value])), h = times_plus(o1, sum, real(upper_sum));
                put(to, times_plus(l, times_only(d0, scale), get(to)));
                put(to + 256, times_plus(h, times_only(d1, scale), get(to + 256)));
            });
        });
    }
}

// What a thread has: weights of its own, activations for 16 positions, sums.
struct Worker {
    Room<uint8_t> weights;
    Room<int8_t> a = room<int8_t>(GROUPS * 8192);
    Room<float> f = room<float>(GROUPS * 64);
    alignas(64) float sums[DEEP][2][16][16];
    Side side;
    uint64_t seen = 0;

    void prepare(size_t bytes) {
        weights = room<uint8_t>(bytes);
        uint64_t x = 88172645463325252u;
        for (size_t i = 0; i < bytes / 8; i++) { x ^= x << 13, x ^= x >> 7, x ^= x << 17; memcpy(&weights[8 * i], &x, 8); }
        for (int i = 0; i < GROUPS * 8192; i++) a[i] = (int8_t)(weights[i] % 200 - 100);
        for (int i = 0; i < GROUPS * 64; i++) f[i] = i % 64 < 32 ? .01f : 3;
        for (size_t i = 0; i < sizeof side / 4; i++) ((float *)&side)[i] = .01f;
    }
    // Block n of a region of `blocks`, for M positions.
    template <Order ORDER, Hints HINTS, int M> __attribute__((always_inline)) void block(long n, long blocks, ptrdiff_t near, ptrdiff_t far, long touch) {
        enum { PARTS = (M + direct::most(PACKED) - 1) / direct::most(PACKED), N = (M + PARTS - 1) / PARTS };
        const size_t gap = blocks * 256, step = ORDER == MANY ? 256 : BLOCK;
        const uint8_t *const q = weights.get() + n * step;
        const long group = n / DEEP % GROUPS;
        if (touch && n % (PAGE / BLOCK) == 0 && n + touch < blocks) load(q + touch * step);
        if (HINTS == AT_ONCE) for (int r = 0; r < 16; r++) for (int i = 0; i < 256; i += LINE) _mm_prefetch((const char *)q + r * (ORDER == MANY ? gap : 256) + i + near * (ptrdiff_t)step, _MM_HINT_T0);
        for (int part = 0; part < PARTS; part++)
            positions<ORDER, HINTS, N, direct::columns(PACKED, N), PARTS>(q, gap, part, near * (ptrdiff_t)step, far * (ptrdiff_t)step, &a[group * 8192 + 64 * part * N], &f[group * 64 + part * N], side, sums[n % DEEP][0][part * N]);
    }
    // Nanoseconds a block: the middle of the times of 64 blocks. In a region of only a few blocks these are used again and again.
    template <Order ORDER, Hints HINTS, int M> double time(long blocks, const Way &way, double seconds) {
        std::vector<double> times;
        memset(sums, 0, sizeof sums);
        long n = 0;
        for (const double end = now() + seconds; now() < end || times.size() < 9; ) {
            const double t = now();
            for (int i = 0; i < 64; i++, n = n + 1 < blocks ? n + 1 : 0) block<ORDER, HINTS, M>(n, blocks, way.near, way.far, way.touch);
            times.push_back(now() - t);
        }
        return middle(times) / 64 * 1e9;
    }
    // The same for reading alone.
    double read(size_t bytes, double seconds) {
        std::vector<double> times;
        size_t at = 0;
        __m512i sum = _mm512_setzero_si512();
        for (const double end = now() + seconds; now() < end || times.size() < 9; at = at + 64 * BLOCK < bytes ? at + 64 * BLOCK : 0) {
            const double t = now();
            for (const uint8_t *p = weights.get() + at, *const stop = p + 64 * BLOCK; p < stop; p += 256)
                sum = _mm512_or_si512(sum, _mm512_or_si512(_mm512_or_si512(_mm512_load_si512(p), _mm512_load_si512(p + 64)), _mm512_or_si512(_mm512_load_si512(p + 128), _mm512_load_si512(p + 192))));
            times.push_back(now() - t);
        }
        seen += _mm512_reduce_add_epi32(sum);
        return middle(times) / 64 * 1e9;
    }
    static double middle(std::vector<double> &times) {
        std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
        return times[times.size() / 2];
    }
    template <Order ORDER, int M> double time(long blocks, const Way &way, double seconds) {
        switch (way.hints) {
            case NONE: return time<ORDER, NONE, M>(blocks, way, seconds);
            case AT_ONCE: return time<ORDER, AT_ONCE, M>(blocks, way, seconds);
            case SPREAD: return time<ORDER, SPREAD, M>(blocks, way, seconds);
            case NOT_AGAIN: return time<ORDER, NOT_AGAIN, M>(blocks, way, seconds);
            case SECOND: return time<ORDER, SECOND, M>(blocks, way, seconds);
            default: return time<ORDER, TWICE, M>(blocks, way, seconds);
        }
    }
    template <int M> double time(long blocks, const Way &way, double seconds) {
        return way.order == MANY ? time<MANY, M>(blocks, way, seconds) : way.order == ONE ? time<ONE, M>(blocks, way, seconds) : time<AS_USED, M>(blocks, way, seconds);
    }
    double time(int positions, long blocks, const Way &way, double seconds) {
        return positions == 1 ? time<1>(blocks, way, seconds) : positions == 4 ? time<4>(blocks, way, seconds) : time<8>(blocks, way, seconds);
    }
};

// The mean over `threads` threads of what work(thread) gives. They start together.
template <class Work> static double together(int threads, const Work &work) {
    static const std::vector<int> processors = system_::processors();
    std::atomic<int> ready{0};
    std::vector<double> got(threads);
    std::vector<std::thread> all;
    for (int t = 0; t < threads; t++) all.emplace_back([&, t] {
        system_::stay_on(processors[t % processors.size()]);
        ready++;
        while (ready < threads) std::this_thread::yield();
        got[t] = work(t);
    });
    for (std::thread &t : all) t.join();
    double sum = 0;
    for (double x : got) sum += x;
    return sum / threads;
}

int main() {
    const size_t bytes = ((size_t)1 << 30) / THREADS / BLOCK * BLOCK;               // for each thread, much more than a cache
    const int positions_[] = {1, 4, 8};
    std::vector<int> threads = {1};
    if (THREADS > 4) threads.push_back(THREADS / 2);
    threads.push_back(THREADS);
    std::vector<std::unique_ptr<Worker>> workers(THREADS);
    together(THREADS, [&](int t) { workers[t].reset(new Worker); workers[t]->prepare(bytes); return 0.; });

    printf("nanoseconds for a block of 4 KB, for each thread\n%-44s", "threads");
    for (int n : threads) printf("   %8d%16s", n, "");
    printf("\n%-44s", "positions");
    for (size_t i = 0; i < threads.size(); i++) { printf("  "); for (int m : positions_) printf(" %8d", m); }
    printf("\n");
    const auto line = [&](const char *name, auto &&get) {
        printf("%-44s", name);
        for (int n : threads) { printf("  "); for (int m : positions_) printf(" %8.0f", get(n, m)); }
        printf("\n");
        fflush(stdout);
    };
    const Way alone = {AS_USED, NONE, 0, 0, ""};
    line("computing alone, weights in the cache", [&](int n, int m) { return together(n, [&](int t) { return workers[t]->time(m, 8, alone, .05); }); });
    printf("%-44s", "reading alone");
    for (int n : threads) { const double ns = together(n, [&](int t) { return workers[t]->read(bytes, .2); }); printf("   %8.0f = %3.0f GB/s%4s", ns, n * BLOCK / ns, ""); }
    printf("\n");
    fflush(stdout);
#ifdef __APPLE__
    const std::vector<Way> ways = {
        {ONE, NONE, 0, 0, "no hints"}, {ONE, NONE, 0, 0, "no hints, a load 1 page ahead", 4}, {ONE, NONE, 0, 0, "no hints, a load 2 pages ahead", 8},
        {ONE, SECOND, 8, 0, "8 ahead, second level (the engine)"}, {ONE, SECOND, 8, 0, "the same, a load 1 page ahead", 4}, {ONE, SECOND, 8, 0, "the same, a load 2 pages ahead", 8},
        {ONE, SECOND, 8, 0, "the same, a load 3 pages ahead", 12}, {ONE, SECOND, 4, 0, "4 ahead, second level, a load at 2 pages", 8}, {ONE, SECOND, 16, 0, "16 ahead, second level, a load at 1 page", 4},
        {ONE, SECOND, 16, 0, "16 ahead, second level, a load at 5 pages", 20}, {ONE, TWICE, 1, 8, "8 ahead and again 1 ahead, a load at 1 page", 4}, {ONE, NOT_AGAIN, 2, 0, "2 ahead, not needed again, a load at 1 page", 4},
        {AS_USED, NONE, 0, 0, "order of use, no hints, a load at 1 page", 4}, {AS_USED, SECOND, 8, 0, "order of use, 8 ahead, second level"}, {AS_USED, SECOND, 8, 0, "the same, a load 1 page ahead", 4}};
#else
    const std::vector<Way> ways = {
        {MANY, NONE, 0, 0, "16 streams, no hints"}, {MANY, AT_ONCE, 3, 0, "16 streams, all at once, 3 blocks ahead"}, {MANY, SPREAD, 2, 0, "16 streams, spread, 2 blocks ahead"},
        {ONE, NONE, 0, 0, "one stream, no hints"}, {ONE, AT_ONCE, 3, 0, "one stream, all at once, 3 ahead"}, {ONE, SPREAD, 1, 0, "one stream, spread, 1 ahead"}, {ONE, SPREAD, 2, 0, "one stream, spread, 2 ahead"},
        {ONE, SPREAD, 4, 0, "one stream, spread, 4 ahead"}, {ONE, SPREAD, 8, 0, "one stream, spread, 8 ahead"}, {ONE, NOT_AGAIN, 2, 0, "one stream, 2 ahead, not needed again"},
        {ONE, SECOND, 2, 0, "one stream, 2 ahead, second level"}, {ONE, SECOND, 8, 0, "one stream, 8 ahead, second level"}, {ONE, SECOND, 32, 0, "one stream, 32 ahead, second level"},
        {ONE, TWICE, 2, 16, "one stream, 16 ahead and again 2 ahead"},
        {AS_USED, NONE, 0, 0, "order of use, no hints"}, {AS_USED, SPREAD, 2, 0, "order of use, spread, 2 ahead"}, {AS_USED, SPREAD, 4, 0, "order of use, spread, 4 ahead"},
        {AS_USED, NOT_AGAIN, 2, 0, "order of use, 2 ahead, not needed again"}};
#endif
    std::vector<std::vector<double>> best(ways.size(), std::vector<double>(threads.size() * 3, 1e9));
    for (int round = 0; round < 4; round++) for (size_t w = 0; w < ways.size(); w++) for (size_t i = 0; i < threads.size(); i++) for (int m = 0; m < 3; m++) {
        double &x = best[w][3 * i + m];
        x = std::min(x, together(threads[i], [&](int t) { return workers[t]->time(positions_[m], bytes / BLOCK, ways[w], .04); }));
    }
    for (size_t w = 0; w < ways.size(); w++) {
        int k = 0;
        line(ways[w].name, [&](int, int) { return best[w][k++]; });
    }
    line("computing alone again", [&](int n, int m) { return together(n, [&](int t) { return workers[t]->time(m, 8, alone, .05); }); });
    uint64_t seen = 0;
    for (const auto &w : workers) seen += w->seen;
    return seen == 1;                                                             // so that the compiler has to read
}
