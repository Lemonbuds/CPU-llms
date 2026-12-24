// Where does the time go on Apple's matrix unit (src/apple.h)? Half a minute, no download, little memory. Only for Macs with an Apple processor.
//
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -DTHREADS=8 -Isrc bench/unit_speed.cpp -o unit_speed
//
// The work is always the same: 64 outputs for 32 positions from a group of 256 inputs, 512 instructions with 1,024 products each. The thesis of J. Zhou (MIT 2025) found one such
// instruction in two cycles on an M2 Pro, so 1,024 cycles for the work or 320 ns at 3.2 GHz, for all threads of a group of cores together. First come the unit alone and what the core
// has to do, each by itself: taking weights apart and adding up sums. Then both, one after the other, and the kernel itself, which adds the sums of a product after the next one. Prints the nanoseconds for one piece of
// work: those that pass for each thread, and those that pass for all together, which is less if they work at the same time.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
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

enum { GROUPS = 26, INPUTS = 256, POSITIONS = 96, OUTPUTS = 64 };
struct Worker {
    alignas(16384) int8_t x[GROUPS][INPUTS][apple::WIDTH];                          // activations as the unit takes them, 416 KB: in the second level of the cache
    int8_t w[2][INPUTS][apple::WIDTH];                                              // weights as the unit takes them
    uint8_t packed[GROUPS][2][4096];                                                // two double blocks for each group, one after the other
    alignas(4096) int8_t codes[POSITIONS / 32 * GROUPS * 8192];                     // activations as the engine has them
    alignas(64) float scales[POSITIONS / 32 * GROUPS * 64], total[32][128], f[64], of[2][64], y[POSITIONS][OUTPUTS];
    uint8_t records[GROUPS * 2 * WIDE + TAIL];
    uint32_t at[1];
    Weights weights;
    Acts acts;
    apple::Product product;
};

// What the unit does. LOADS: with the loads of weights and activations, AHEAD: how many steps before their use; ODD: half of the products take the bytes at odd places; STORES: with the sums.
template <bool LOADS, int AHEAD, bool ODD, bool STORES> static void unit(const int8_t *w, const int8_t *x, int16_t *z) {
    using namespace apple;
    enum : uint64_t { BYTES = 3ull << 60, FRESH = 1ull << 27, PAIR = 1ull << 62, SECOND = 1ull << 20, X = 1ull << 10 };
    const auto load = [&](int k) { const uint64_t to = PAIR | (uint64_t)(k / 2 % 4) << 57; ldx(to | (uint64_t)(w + WIDTH * k)), ldy(to | (uint64_t)(x + WIDTH * k)); };
    if (LOADS) for (int k = 0; k < 2 * AHEAD; k += 2) load(k);
    for (int k = 0; k < INPUTS; k += 2) {
        if (LOADS && k + 2 * AHEAD < INPUTS) load(k + 2 * AHEAD);
        const uint64_t at = k / 2 % 4 * 128, o = BYTES | at * X | at | (k ? 0 : FRESH), next = (o & ~FRESH) + 64 * X + 64, odd = ODD ? X : 0;
        mac16(o), mac16((o + odd) | SECOND), mac16(next), mac16((next + odd) | SECOND);
    }
    if (STORES) for (int i = 0; i < 64; i += 2) stz(PAIR | (uint64_t)i << 56 | (uint64_t)(z + 32 * i));
}

enum Work { EVEN, ALONE, LOADS, EARLY, STORES, UNPACK, ADD, IN_ORDER, KERNEL, WORKS };
static const char *const names[] = {"the unit: products, bytes at even places", "the unit: products", "the unit: loads and products", "the unit: loads two steps ahead, products", "the unit: loads, products, stores",
    "the core: weights for the next products", "the core: sums", "one after the other", "all of it, by the kernel"};

// Nanoseconds for one piece of work: the middle of the times of 78, three for every group of inputs, as with 96 positions.
template <int WORK> static double time(Worker &a, double seconds) {
    std::vector<double> times;
    if (WORK != KERNEL) apple::begin();                                          // rows() turns the unit on and off itself
    if (WORK != KERNEL) for (int i = 0; i < 8; i += 2) apple::ldx(1ull << 62 | (uint64_t)i << 56 | (uint64_t)a.w[0][i]), apple::ldy(1ull << 62 | (uint64_t)i << 56 | (uint64_t)a.x[0][i]);
    const apple::Same same;                                                       // rows() changes the activations over once
    for (const double end = now() + seconds; now() < end || times.size() < 9; ) {
        const double t = now();
        if (WORK == KERNEL) apple::rows(a.weights, 0, OUTPUTS / 16, a.acts, POSITIONS, a.y[0], OUTPUTS);
        else for (int b = 0; b < GROUPS; b++) {
            int8_t (*const w)[apple::WIDTH] = a.w[b & 1];
            if (WORK == UNPACK || WORK == IN_ORDER) for (int r = 0; r < apple::ROWS; r++) apple::open(a.weights, a.packed[b][0], true, r, w + 4 * r);
            for (int m = 0; m < POSITIONS / 32 && WORK != UNPACK; m++) {
                int16_t *const z = a.product.z[0][0][0];
                if (WORK == EVEN || WORK == ALONE) unit<false, 0, WORK == ALONE, false>(w[0], a.x[b][0], z);
                else if (WORK == LOADS) unit<true, 0, true, false>(w[0], a.x[b][0], z);
                else if (WORK == EARLY) unit<true, 2, true, false>(w[0], a.x[b][0], z);
                else if (WORK == STORES || WORK == IN_ORDER) unit<true, 0, true, true>(w[0], a.x[b][0], z);
                if (WORK == ADD || WORK == IN_ORDER) for (int r = 0; r < 32; r++) apple::add(a.product, r);
            }
        }
        times.push_back(now() - t);
    }
    if (WORK != KERNEL) apple::end();
    std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
    return times[times.size() / 2] / (POSITIONS / 32 * GROUPS) * 1e9;
}

int main() {
    if (!apple::there()) { printf("This processor has no such unit.\n"); return 1; }
    const std::vector<int> processors = system_::processors();
    std::vector<std::unique_ptr<Worker, void (*)(void *)>> workers;
    uint32_t state = 1;
    const auto some = [&] { state = state * 1664525u + 1013904223u; return state >> 16; };
    for (int t = 0; t < THREADS; t++) {
        void *const room = aligned_alloc(16384, (sizeof(Worker) + 16383) / 16384 * 16384);
        memset(room, 0, sizeof(Worker));
        workers.emplace_back(new (room) Worker, free);
        Worker &a = *workers.back();
        for (int i = 0; i < (int)sizeof a.x; i++) a.x[0][0][i] = (int8_t)(some() % 41 - 20);                       // small, so that no sum needs more than 16 bits
        for (int i = 0; i < (int)sizeof a.w; i++) a.w[0][0][i] = (int8_t)(some() % 5 - 2);
        for (int i = 0; i < (int)sizeof a.packed; i++) a.packed[0][0][i] = (uint8_t)((6 + some() % 5) | (6 + some() % 5) << 4) ^ TURN;
        for (int i = 0; i < 64; i++) a.f[i] = i < 32 ? .01f : 3, a.of[0][i] = .01f, a.of[1][i] = -7.5f;
        a.product.pieces = 1, a.product.rows = 32, a.product.f = a.f, a.product.d = a.of[0], a.product.o = a.of[1], a.product.to = a.total[0];
        Fields fields = {};
        for (int n = 0; n < 32; n++) fields.d[n] = _cvtss_sh(.01f, 0), fields.k[n] = 15 * 2048;
        uint8_t *record = a.records;
        for (int d = 0; d < 2 * GROUPS; d++) record = put_fields(PACKED, fields, record);
        a.at[0] = 0;
        a.weights.code = PACKED, a.weights.groups = GROUPS, a.weights.q = a.packed[0][0], a.weights.side = a.records, a.weights.at = a.at, a.weights.lie(0, true);
        a.acts.groups = GROUPS, a.acts.q = a.codes, a.acts.f = a.scales;
        for (int m = 0; m < POSITIONS; m++) for (int b = 0; b < GROUPS; b++) {
            float x[INPUTS];
            for (float &v : x) v = (float)(int)(some() % 201) - 100;
            x[0] = 400;                                                           // so the others are small numbers, as they are in the model
            quantize(x, a.acts, m, b);
        }
    }
    const auto together = [&](int threads, auto &&work) {
        std::atomic<int> ready{0};
        std::vector<double> got(threads);
        std::vector<std::thread> all;
        for (int t = 0; t < threads; t++) all.emplace_back([&, t] {
            system_::stay_on(processors[t % processors.size()]);
            ready++;
            while (ready < threads) std::this_thread::yield();
            got[t] = work(*workers[t]);
        });
        for (std::thread &t : all) t.join();
        double sum = 0;
        for (double x : got) sum += x;
        return sum / threads;
    };
    std::vector<int> threads;
    for (int n = 1; n <= THREADS; n *= 2) threads.push_back(n);
    printf("nanoseconds for 64 outputs, 32 positions, 256 inputs: for each thread / for all together\n%-46s", "threads");
    for (int n : threads) printf(" %13d", n);
    printf("\n");
    direct::times<WORKS>([&](auto work) {
        printf("%-46s", names[work.value]);
        for (int n : threads) {
            double best = 1e9;
            for (int round = 0; round < 4; round++) best = std::min(best, together(n, [&](Worker &a) { return time<work.value>(a, .03); }));
            printf(" %6.0f / %4.0f", best, best / n);
            fflush(stdout);
        }
        printf("\n");
    });
}
