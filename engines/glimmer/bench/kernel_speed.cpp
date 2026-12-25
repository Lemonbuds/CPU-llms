// How fast does a machine multiply the weights of this engine, and how fast does it read them? Half a minute, no download, 1 GB of memory.
//
//   g++ -O3 -std=c++17 -march=native -Isrc bench/kernel_speed.cpp -o kernel_speed -lpthread
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -DTHREADS=8 -Isrc bench/kernel_speed.cpp -o kernel_speed        a Mac with eight fast cores
//
// Prints the nanoseconds that a block of 8,192 weights takes while it lies in the cache, by format and number of positions: for one thread alone, and for all
// threads at once, each with weights of its own. If the slowest thread then takes much longer than the fastest, some cores are slower or busy with other
// programs. On Apple's processors it also tries how many threads should share a matrix unit for weights from tables while a text is read. Last come the
// gigabytes a second that all threads together read from memory. The 52 layers have 3.07 million blocks and, in the 3-bit sets, 11 GB. So a pass takes at
// least the larger of two times: that of 3.07 million blocks shared by the threads, and that of 11 GB.
// bench/machine.cpp has the times of whole passes.
//
// With the word `clock` behind it the program does something else, for a quarter of a minute: does the clock of the cores stay as high as it is at first? A notebook with
// a hot case or without enough power for everything lowers it after a moment, and only what comes from memory stays as fast.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#include "counters.h"
#include "sweep.h"
#include "system.h"

#ifndef THREADS
#define THREADS 4
#endif

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Free { void operator()(void *p) const { free(p); } };
template <class X> using Room = std::unique_ptr<X[], Free>;
template <class X> static Room<X> room(size_t n) {
    const size_t bytes = (n * sizeof(X) + 4095) / 4096 * 4096;
    Room<X> r((X *)aligned_alloc(4096, bytes));
    memset((void *)r.get(), 0, bytes);
    return r;
}

// A matrix of 256 outputs and 6,656 inputs with made-up weights, and activations for it.
struct Matrix {
    enum { GROUPS = 26, STRIPS = 16, OUTPUTS = 16 * STRIPS, BLOCKS = STRIPS / 2 * GROUPS };
    const Table table_ = table();
    const int code;
    uint32_t state = 1;
    Room<uint8_t> streams_, records;
    std::vector<uint32_t> at;
    std::vector<uint16_t> length;
    Weights w;

    int some(int below) { state = state * 1664525u + 1013904223u; return (int)((state >> 16) % below); }
    float bell() { float sum = 0; for (int i = 0; i < 12; i++) sum += some(1000) / 1000.f; return sum - 6; }         // like a normal number, as real weights and activations

    void fill(DoubleBlock &x) {
        for (int n = 0; n < 32; n++) {
            for (auto &c : x.code[n]) c = std::min(15.f, std::max(0.f, std::rint(7.5f + 2.7f * bell())));
            x.scale[n] = _cvtss_sh(.01f, 0), x.offset[n] = _cvtss_sh(-7.5f, 0);
        }
        if (code != BOOK) return;
        for (int n = 0; n < 16; n++) {
            for (int i = 0; i < 256; i++) { const int pair = some(64); x.code[n][i] = PAIR_VALUES[pair], x.code[n + 16][i] = PAIR_VALUES[64 + pair]; }
            x.offset[n] = x.offset[n + 16] = _cvtss_sh(-ZERO, 0);
        }
    }
    explicit Matrix(int code_) : code(code_) {
        const size_t gap = BLOCKS * stream_bytes(code) + 4096 + 64;
        streams_ = room<uint8_t>(gap * streams(code)), records = room<uint8_t>(BLOCKS * 2048);
        uint8_t *end = records.get();
        DoubleBlock x;
        uint8_t index[32][256];
        for (int i = 0; i < BLOCKS; i++) {
            if (i % (SET / 2 * GROUPS) == 0) at.push_back((uint32_t)(end - records.get()));
            fill(x);
            if (trellis(code)) {
                for (auto &row : index) for (uint8_t &v : row) v = some(code == TRELLIS4 ? 16 : 64);
                end = encode_trellis(code, index, x.scale, streams_.get(), gap, i, end);
            } else end = encode(code, table_, x, streams_.get(), gap, i, end);
            if (!end) { fprintf(stderr, "cannot encode\n"); exit(1); }
        }
        if (ONE_STREAM) {
            Room<uint8_t> one = room<uint8_t>(BLOCKS * block_bytes(code));
            join(code, gap, BLOCKS, streams_.get(), 0, gap * streams(code), one.get());
            streams_.swap(one);
        } else if (code == PACKED) turn_over(streams_.get(), gap * streams(PACKED));
        w.code = code, w.groups = GROUPS, w.q = streams_.get(), w.lie(gap, ONE_STREAM), w.side = records.get(), w.at = at.data();
#if APPLE_UNIT
        length.resize(STRIPS / SET * GROUPS * 2);
        if (code == PACKED) for (int set = 0; set < STRIPS / SET; set++) apple::lengths(w, set, SET / 2, length.data());
        w.length = length.data();
#endif
    }
    // Nanoseconds a block: the middle of the times within `seconds`.
    double time(int positions, double seconds) {
        std::vector<double> times;
        repeat(positions, seconds, [&](double from, double to) { times.push_back(to - from); });
        std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
        return times[times.size() / 2] / BLOCKS * 1e9;
    }
    // Multiplies all blocks again and again for so many seconds and calls each(from, to) with the times of every turn.
    template <class Each> void repeat(int positions, double seconds, const Each &each) {
        const Room<int8_t> q = room<int8_t>(Acts::codes(positions, GROUPS));
        const Room<float> f = room<float>(Acts::floats(positions, GROUPS)), y = room<float>((size_t)positions * OUTPUTS);
        Acts a;
        a.groups = GROUPS, a.q = q.get(), a.f = f.get();
        for (int m = 0; m < positions; m++) for (int group = 0; group < GROUPS; group++) {
            float x[256];
            for (float &v : x) v = bell();
            quantize(x, a, m, group);
        }
        const apple::Same same;                                                   // as in the engine, where a thread multiplies many pieces of matrices with the same activations
        int turns = 0;
        for (const double end = now() + seconds; now() < end || turns < 5; turns++) {
            const double t = now();
            sweep(table_.symbol, w, 0, STRIPS, a, positions, y.get(), OUTPUTS);
            each(t, now());
        }
    }
};

// Runs work(thread) in `threads` threads that start together.
template <class Work> static void together(int threads, const Work &work) {
    const std::vector<int> processors = system_::processors();
    std::atomic<int> ready{0};
    std::vector<std::thread> all;
    for (int t = 0; t < threads; t++) all.emplace_back([&, t] {
        system_::stay_on(processors[t % processors.size()]);
        tiles_on();
        ready++;
        while (ready < threads) std::this_thread::yield();
        work(t);
    });
    for (std::thread &t : all) t.join();
}

// The clock in GHz, by instructions of one cycle that wait for each other.
static double clock_now() {
    enum { TURNS = 1024, EACH = 16 };
    uint64_t x = 1;
    const uint64_t y = 3;
    const double t = now();
    for (int i = 0; i < TURNS; i++)
#pragma GCC unroll 16
        for (int k = 0; k < EACH; k++)
#ifdef __aarch64__
            __asm__ volatile("eor %0, %0, %1" : "+r"(x) : "r"(y));
#else
            __asm__ volatile("xor %1, %0" : "+r"(x) : "r"(y));
#endif
    return TURNS * EACH / (now() - t) / 1e9;
}
// The clock and the time of a block with 4 positions while the threads multiply, by the time since they began.
static void clocks() {
    const std::vector<double> until = {.05, .1, .2, .4, .8, 1.6, 3.2};
    printf("4 bits, 4 positions, weights in the cache; from the start until so many seconds later\n%-44s", "");
    for (double u : until) printf(" %6.2f", u);
    printf("\n");
    std::vector<std::unique_ptr<Matrix>> matrices(THREADS);
    together(THREADS, [&](int t) { matrices[t].reset(new Matrix(PACKED)); });
    std::vector<int> counts = {1, THREADS / 2, THREADS};
    for (int threads : counts) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        const size_t n = until.size();
        std::vector<std::vector<double>> ghz(n), block(n);                        // [time][thread]: middle values
        for (size_t i = 0; i < n; i++) ghz[i].resize(threads), block[i].resize(threads);
        const Counters before = Counters::now();
        const double start = now();
        together(threads, [&](int t) {
            std::vector<std::vector<double>> clock(n), time(n);
            matrices[t]->repeat(4, until.back(), [&](double from, double to) {
                size_t i = 0;
                while (i + 1 < n && to - start > until[i]) i++;
                time[i].push_back(to - from), clock[i].push_back(clock_now());
            });
            const auto middle = [](std::vector<double> &x) { if (x.empty()) return 0.; std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end()); return x[x.size() / 2]; };
            for (size_t i = 0; i < n; i++) ghz[i][t] = middle(clock[i]), block[i][t] = middle(time[i]) / Matrix::BLOCKS * 1e9;
        });
        const std::string counted = Counters::now().since(before, now() - start, threads);
        const auto line = [&](const char *name, int digits, const std::vector<std::vector<double>> &x, auto &&of) {
            printf("%d threads, %-33s", threads, name);
            for (const auto &y : x) printf(" %6.*f", digits, of(y));
            printf("\n");
        };
        const auto least = [](const std::vector<double> &x) { return *std::min_element(x.begin(), x.end()); };
        const auto most = [](const std::vector<double> &x) { return *std::max_element(x.begin(), x.end()); };
        line("GHz, slowest core", 2, ghz, least), line("GHz, fastest core", 2, ghz, most);
        line("nanoseconds a block, fastest", 0, block, least), line("nanoseconds a block, slowest", 0, block, most);
        printf("%d threads, %s\n", threads, counted.c_str());
        fflush(stdout);
    }
}

#if APPLE_UNIT
// Weights from tables while a text is read: how many threads should take Apple's matrix unit for them, and how many are better off with their own vector units?
static void seats() {
    enum { MOST = 4 };
    if (!apple::wide_right()) return (void)printf("Apple's matrix unit does not add up in 32 bits as expected.\n");
    printf("96 positions, %d threads: nanoseconds for 8,192 weights by all threads together, if so many threads at a time may use\neach matrix unit and the others multiply by themselves", THREADS);
    for (int n = 0; n <= MOST; n++) printf(" %7d", n);
    printf("\n");
    for (int code : {(int)BOOK, (int)TRELLIS4, (int)TRELLIS3}) {
        std::vector<std::unique_ptr<Matrix>> matrices(THREADS);
        together(THREADS, [&](int t) { matrices[t].reset(new Matrix(code)); });
        printf("%-52s", code == BOOK ? "3 bits" : code == TRELLIS4 ? "4 bits, trellis code" : "3 bits, trellis code");
        for (int n = 0; n <= MOST; n++) {
            std::vector<double> rate(THREADS);
            std::atomic<int> seated[16] = {};                                     // threads of a group of cores that use its unit now. They change after every turn
            together(THREADS, [&](int t) {
                double spent = 0;
                long turns = 0;
                std::atomic<int> *mine = 0;
                const auto sit = [&] {
                    std::atomic<int> &x = seated[system_::group_of_cores() % 16];
                    if (x.fetch_add(1) < n) mine = &x, apple::seated = true; else x.fetch_sub(1);
                };
                const auto rise = [&] { if (mine) mine->fetch_sub(1), mine = 0, apple::seated = false; };
                sit();
                matrices[t]->repeat(96, .3, [&](double from, double to) { spent += to - from, turns++, rise(), sit(); });
                rise();
                rate[t] = turns * Matrix::BLOCKS / spent;
            });
            double sum = 0;
            for (double x : rate) sum += x;
            printf(" %7.0f", 1e9 / sum), fflush(stdout);
        }
        printf("\n");
    }
}
#endif

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "clock")) return clocks(), 0;
    const int positions[] = {1, 4, 8, 16, 96};
    printf("nanoseconds for 8,192 weights in the cache, positions");
    for (int m : positions) printf(" %7d", m);
    printf("\n");
    const bool unit = apple::there();
    if (unit) printf("The first lines for 4 bits use Apple's matrix unit for more than 16 positions, the next ones only the cores.\n");
    for (int code : {(int)PACKED, (int)BOOK, (int)TRELLIS4, (int)TRELLIS3}) for (int without = 0; without <= (unit && code == PACKED); without++) for (int threads : {1, THREADS}) {
        apple::off = without;
        std::vector<std::unique_ptr<Matrix>> matrices(threads);
        std::vector<std::vector<double>> times;                                   // [number of positions][thread], the fastest thread first
        for (int m : positions) {
            std::vector<double> each(threads);
            together(threads, [&](int t) { if (!matrices[t]) matrices[t].reset(new Matrix(code)); each[t] = matrices[t]->time(m, .25); });
            std::sort(each.begin(), each.end());
            times.push_back(each);
        }
        const auto line = [&](const char *which, int thread) {
            printf("%s, %-39s", code == PACKED ? "4 bits" : code == BOOK ? "3 bits" : code == TRELLIS4 ? "4 bits, trellis code" : "3 bits, trellis code", which);
            for (const auto &each : times) printf(" %7.0f", each[thread]);
            printf("\n");
            fflush(stdout);
        };
        if (threads == 1) line("one thread alone", 0);
        else line("all threads at once, the fastest", 0), line("all threads at once, the slowest", threads - 1);
    }
#if APPLE_UNIT
    if (unit) seats();
#endif
    const size_t bytes = (size_t)1 << 30, part = bytes / THREADS / 64 * 64;
    const Room<uint8_t> memory = room<uint8_t>(bytes);
    std::vector<uint64_t> sums(THREADS * 8);                                      // so that the compiler has to read
    double best = 0;
    for (int again = 0; again < 8; again++) {
        std::atomic<int> begun{0};
        std::vector<double> from(THREADS), to(THREADS);
        together(THREADS, [&](int t) {
            __m512i sum = _mm512_setzero_si512();
            from[t] = now();
            for (const uint8_t *p = memory.get() + t * part, *const end = p + part; p < end; p += 256)
                sum = _mm512_or_si512(sum, _mm512_or_si512(_mm512_or_si512(_mm512_load_si512(p), _mm512_load_si512(p + 64)), _mm512_or_si512(_mm512_load_si512(p + 128), _mm512_load_si512(p + 192))));
            to[t] = now();
            sums[8 * t] += _mm512_reduce_add_epi32(sum);
        });
        best = std::max(best, part * THREADS / (*std::max_element(to.begin(), to.end()) - *std::min_element(from.begin(), from.end())) / 1e9);
    }
    printf("memory, %d threads: %.0f GB a second%s\n", THREADS, best, sums[0] ? " " : "");
}
