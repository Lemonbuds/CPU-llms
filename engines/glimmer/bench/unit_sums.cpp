// Can Apple's matrix unit add products of bytes up in 32 bits, where does it put them, and what does that cost? Ten seconds, no download. Only for Macs with an Apple processor.
//
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -DTHREADS=8 -Isrc bench/unit_sums.cpp -o unit_sums
//
// src/apple.h adds them up in 16 bits, which is enough for weights from -8 to 7. Weights from tables go from -127 to 127: with sums of 16 bits they need two products. The instruction seems to
// have a bit for wider sums. Nobody documents it, so this program tries it: one product of 1 and 1 at a time shows the place of each sum, sums of random numbers show that they are right,
// and 512 products in a row, for 1, 2, 4 ... threads at once, show the time beside that of the sums of 16 bits.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include "sweep.h"
#include "system.h"

#ifndef THREADS
#define THREADS 4
#endif
#if !APPLE_UNIT
#error "only for Apple's processors"
#endif

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

enum : uint64_t { BYTES = 3ull << 60, WIDE_SUMS = 1ull << 62, FRESH = 1ull << 27, PAIR = 1ull << 62, SECOND = 1ull << 20, X = 1ull << 10 };
struct alignas(128) Data { int8_t x[256][64], y[256][64]; int32_t z[64][16]; };

static void store(Data &d) { for (uint64_t i = 0; i < 64; i += 2) apple::stz(PAIR | i << 56 | (uint64_t)d.z[i]); }
static void load(const Data &d, uint64_t k) { apple::ldx(PAIR | (k / 2 % 4) << 57 | (uint64_t)d.x[k]), apple::ldy(PAIR | (k / 2 % 4) << 57 | (uint64_t)d.y[k]); }

// Row and column of the sum of x[2 i] y[2 j], or -1 if there is not exactly one number that is 1.
static int place(Data &d, int i, int j) {
    memset(d.x, 0, 128), memset(d.y, 0, 128), d.x[0][2 * i] = 1, d.y[0][2 * j] = 1;
    apple::begin(), load(d, 0), apple::mac16(BYTES | WIDE_SUMS | FRESH), store(d), apple::end();
    int at = -1, found = 0;
    for (int k = 0; k < 1024; k++) if (d.z[0][k]) at = k, found += d.z[0][k] == 1 ? 1 : 2;
    return found == 1 ? at : -1;
}

enum Kind { TURNS, SAME, WIDE32, KINDS };
static const char *const names[] = {"sums of 16 bits, two places in turns, as in the engine", "sums of 16 bits, all to the same place", "sums of 32 bits"};
template <int KIND> static double time(Data &d, double seconds) {
    std::vector<double> times;
    apple::begin();
    for (const double end = now() + seconds; now() < end || times.size() < 9;) {
        const double t = now();
        for (int again = 0; again < 40; again++) for (uint64_t k = 0; k < 256; k += 2) {
            const uint64_t at = k / 2 % 4 * 128, o = BYTES | at * X | at | (k ? 0 : FRESH), next = (o & ~FRESH) + 64 * X + 64;
            load(d, k);
            if (KIND == TURNS) apple::mac16(o), apple::mac16((o + X) | SECOND), apple::mac16(next), apple::mac16((next + X) | SECOND);
            else if (KIND == SAME) apple::mac16(o), apple::mac16(next), apple::mac16(o & ~FRESH), apple::mac16(next);
            else apple::mac16(o | WIDE_SUMS), apple::mac16(next | WIDE_SUMS), apple::mac16((o & ~FRESH) | WIDE_SUMS), apple::mac16(next | WIDE_SUMS);
        }
        store(d);                                                                 // waits for all of them
        volatile int seen = d.z[0][0]; (void)seen;
        times.push_back(now() - t);
    }
    apple::end();
    std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
    return times[times.size() / 2] / 40 * 1e9;
}

int main() {
    if (!apple::there()) { printf("This processor has no such unit.\n"); return 1; }
    std::vector<Data *> data;
    for (int t = 0; t < THREADS; t++) data.push_back(new (aligned_alloc(16384, (sizeof(Data) + 16383) / 16384 * 16384)) Data);
    Data &d = *data[0];
    printf("the sum of x[i] y[j] is in row / column (32-bit numbers), or nowhere (-1):\n");
    for (auto [i, j] : {std::pair<int, int>{0, 0}, {1, 0}, {2, 0}, {3, 0}, {15, 0}, {16, 0}, {31, 0}, {0, 1}, {0, 2}, {0, 15}, {0, 16}, {0, 31}, {5, 9}, {31, 31}}) {
        const int at = place(d, i, j);
        printf("  i %d j %d: %d / %d", i, j, at < 0 ? -1 : at / 16, at < 0 ? -1 : at % 16);
    }
    int by_turns = 0, by_halves = 0;
    for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) { const int at = place(d, i, j); by_turns += at == 16 * (2 * j + i % 2) + i / 2, by_halves += at == 16 * (2 * j + i / 16) + i % 16; }
    printf("\nplaces that are row 2 j + i %% 2, column i / 2: %d of 1024; row 2 j + i / 16, column i %% 16: %d\n", by_turns, by_halves);

    uint32_t state = 1;
    const auto some = [&] { state = state * 1664525u + 1013904223u; return (int)(state >> 16) % 255 - 127; };
    for (Data *p : data) { for (int8_t *a = p->x[0]; a < p->x[256]; a++) *a = (int8_t)some(); for (int8_t *a = p->y[0]; a < p->y[256]; a++) *a = (int8_t)some(); }
    apple::begin();
    for (uint64_t k = 0; k < 256; k += 2) { const uint64_t at = k / 2 % 4 * 128, o = BYTES | WIDE_SUMS | at * X | at | (k ? 0 : FRESH); load(d, k), apple::mac16(o), apple::mac16((o & ~FRESH) + 64 * X + 64); }
    store(d), apple::end();
    int right[2] = {}; long largest = 0;
    for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) {
        int sum = 0;
        for (int k = 0; k < 256; k++) sum += d.x[k][2 * i] * d.y[k][2 * j];
        largest = std::max(largest, labs(sum)), right[0] += d.z[2 * j + i % 2][i / 2] == sum, right[1] += d.z[2 * j + i / 16][i % 16] == sum;
    }
    printf("sums of 256 products of random bytes that are right, by these two orders: %d and %d of 1024 (largest sum %ld)\n", right[0], right[1], largest);

    std::vector<int> threads;
    for (int n = 1; n <= THREADS; n *= 2) threads.push_back(n);
    printf("nanoseconds for 512 instructions with their loads: for each thread / for all together\n%-56s", "threads");
    for (int n : threads) printf(" %13d", n);
    printf("\n");
    direct::times<KINDS>([&](auto kind) {
        printf("%-56s", names[kind.value]);
        for (int n : threads) {
            double best = 1e9;
            for (int round = 0; round < 5; round++) {
                std::atomic<int> ready{0}; std::vector<double> got(n); std::vector<std::thread> all;
                for (int t = 0; t < n; t++) all.emplace_back([&, t] { system_::hurry(); ready++; while (ready < n) std::this_thread::yield(); got[t] = time<kind.value>(*data[t], .06); });
                for (std::thread &t : all) t.join();
                double sum = 0; for (double x : got) sum += x;
                best = std::min(best, sum / n);
            }
            printf(" %6.0f / %4.0f", best, best / n), fflush(stdout);
        }
        printf("\n");
    });
}
