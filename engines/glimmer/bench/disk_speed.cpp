// How fast matrices come from the disk while the threads that multiply wait for them, by the engine's own reader (src/stream.h) and stages (src/stages.h). For the
// choice of the reader's numbers: bytes of a request, requests under way, whether the threads that read are in a hurry, and whether those that wait sleep.
//
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -DTHREADS=8 -Isrc bench/disk_speed.cpp -o disk_speed      (macOS)
//   g++ -O3 -std=c++17 -march=native -pthread -Isrc bench/disk_speed.cpp -o disk_speed              (Linux)
//   ./disk_speed FILE [SECONDS]
//
// FILE: any file of several GB, such as the weights of a model. It is only read, past the memory that the system keeps for files. SECONDS for each way, 1.5 if not
// given; every way comes twice, the second time in the opposite order. 110 MB of memory.
#ifdef __APPLE__
#include <pthread/qos.h>
static bool calm = false;                                                         // the threads that start now are not in a hurry
static int set_class(qos_class_t c, int priority) { return calm ? 0 : pthread_set_qos_class_self_np(c, priority); }
#define pthread_set_qos_class_self_np(...) set_class(__VA_ARGS__)
#else
static bool calm = false;                                                         // makes no difference
#endif
#include "stream.h"
#include "stages.h"
#include <sys/resource.h>
#include <sys/stat.h>

#ifndef THREADS
#define THREADS 4
#endif
enum { T = THREADS, PAGE = 16384 };
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double worked() {                                                          // seconds of all cores for this process
    rusage u;
    getrusage(RUSAGE_SELF, &u);
    return u.ru_utime.tv_sec + u.ru_stime.tv_sec + 1e-6 * (u.ru_utime.tv_usec + u.ru_stime.tv_usec);
}
struct Way { size_t piece; int depth; bool hurry, sleep; };

int main(int argc, char **argv) {
    if (argc < 2) return fprintf(stderr, "disk_speed FILE [SECONDS]\n"), 2;
    const double seconds = argc > 2 ? atof(argv[2]) : 1.5;
    const int fd = system_::open_direct(argv[1]);
    struct stat info;
    if (fd < 0 || fstat(fd, &info)) return fprintf(stderr, "cannot open %s\n", argv[1]), 1;
    const size_t bytes = std::min((size_t)27 << 20, (size_t)info.st_size / 8 / PAGE * PAGE), number = std::min((size_t)208, (size_t)info.st_size / bytes / Stream::SLOTS * Stream::SLOTS);
    uint8_t *const slots = (uint8_t *)aligned_alloc(PAGE, Stream::SLOTS * bytes);
    memset(slots, 1, Stream::SLOTS * bytes);
    printf("%zu matrices of %.1f MB, spread over a file of %.1f GB; %d threads wait for them\n", number, bytes / 1e6, info.st_size / 1e9, (int)T);

    // the way of the engine up to commit 5f46bbd first, and one large read after the other last
    const std::vector<Way> ways = {{512 << 10, 8, false, false}, {512 << 10, 8, true, false}, {512 << 10, 8, false, true}, {512 << 10, 8, true, true}, {1 << 20, 8, true, true}, {2 << 20, 8, true, true},
                                   {4 << 20, 8, true, true}, {1 << 20, 4, true, true}, {4 << 20, 4, true, true}, {1 << 20, 16, true, true}, {512 << 10, 16, true, true}, {8 << 20, 1, true, true}};
    std::atomic<uint64_t> check{0};
    for (int again = 0; again < 2; again++) for (size_t w = 0; w < ways.size(); w++) {
        const Way &way = ways[again ? ways.size() - 1 - w : w];
        Stream &s = *new Stream;                                                  // it stays, because the threads that read stay
        for (size_t i = 0; i < number; i++) s.items.push_back({fd, ((size_t)info.st_size - bytes) / number * i / PAGE * PAGE, bytes, slots + i % Stream::SLOTS * bytes, bytes});
        s.piece = way.piece, s.depth = way.depth;
        calm = !way.hurry;
        s.start();
        s.wait();                                                                 // by then the threads that read have been started
        calm = false;
        Stages<T> &stages = *new Stages<T>;
        std::atomic<bool> over{false};
        std::atomic<long> matrices{0};
        const double start = now(), work = worked();
        std::vector<std::thread> threads;
        for (int t = 0; t < T; t++) threads.emplace_back([&, t] {
            system_::hurry();
            uint64_t sums[4 * T], sum = 0;
            while (!over.load(std::memory_order_acquire)) {
                const uint8_t *const q = s.items[(size_t)matrices.load(std::memory_order_relaxed) % number].to;
                stages.run(t, 0, 4 * T, 0, [&](int c) {
                    const uint64_t *const x = (const uint64_t *)(q + bytes / (4 * T) / 64 * 64 * c);
                    uint64_t y = 0;
                    for (size_t i = 0; i < bytes / (4 * T) / 64 * 8; i++) y += x[i];
                    sums[c] = y;
                }, [&](int c) { sum += sums[c]; }, [&] {
                    s.done(), matrices.fetch_add(1, std::memory_order_relaxed);
                    if (now() - start > seconds) over.store(true, std::memory_order_release);
                    else if (!way.sleep) while (!s.there()) _mm_pause();
                    else if (!s.soon()) stages.rest(), s.wait();
                });
            }
            check += sum;
        });
        for (std::thread &x : threads) x.join();
        const double time = now() - start, cores = (worked() - work) / time;
        s.stop();
        printf("%4zu KB a request, %2d under way, those who read %s, those who wait %s: %5.2f GB a second, %4.1f cores at work\n", way.piece >> 10, way.depth, way.hurry ? "in a hurry" : "not hurried", way.sleep ? "sleep   " : "look out", matrices.load() * (double)bytes / time / 1e9, cores);
        fflush(stdout);
    }
    printf("(sum %016llx)\n", (unsigned long long)check.load());
}
