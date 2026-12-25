// Memory that macOS may take back whenever another program needs some, without writing it to the disk (system.h, "fading"): what do the calls cost that a pass of the engine
// makes for each of its matrices, which pieces does the system take, and what does it spare other programs?
//
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -Isrc bench/fading.cpp -o fading                    (macOS)
//   g++ -O3 -std=c++17 -march=native -pthread -DFADING=50 -Isrc bench/fading.cpp -o fading     (elsewhere the system only pretends, to try the program)
//   ./fading [GB] [SECONDS]
//
// It fills so many GB, 1.2 if not given, and goes around them like passes of 0.15 s, for 12 seconds in each of three ways: in ordinary memory; in memory that may be taken but
// for the pieces around the place where the pass stands, in the order of the system's age; and in the same at once, whatever its age. In each of them, after a quarter of the
// time, "another program" fills as many GB more within 3 seconds, uses them for as long, and gives them back. What the system had to compress and to write to its disk
// meanwhile is told for each way. The program itself asks nothing of the disk.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include "system.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void rest(double until) { const double x = until - now(); if (x > 0) std::this_thread::sleep_for(std::chrono::duration<double>(x)); }
enum : size_t { PIECE = (size_t)26 << 20, PAGE = 16384 };                          // the mean matrix of a layer
enum { BESIDE = 8 };                                                              // pieces that are safe: before and behind the place where the pass is
enum Way { ORDINARY, BY_AGE, AT_ONCE };

static uint64_t word(size_t i, size_t at) { return (i << 32 | at) * 0x9e3779b97f4a7c15ull; }
static void fill(uint8_t *p, size_t i, size_t n = PIECE) { for (size_t at = 0; at < n; at += 8) { const uint64_t x = word(i, at); memcpy(p + at, &x, 8); } }
static size_t wrong(const uint8_t *p, size_t i) { size_t n = 0; for (size_t at = 0; at < PIECE; at += PAGE) { uint64_t x; memcpy(&x, p + at, 8); n += x != word(i, at); } return n; }
struct Times {
    std::vector<double> all;
    void add(double x) { all.push_back(x); }
    double at(double share) { if (all.empty()) return 0; std::sort(all.begin(), all.end()); return 1e6 * all[(size_t)(share * (all.size() - 1))]; }
};

static void let_go(void *p, Way way) {
#if defined __APPLE__ && defined VM_PURGABLE_NO_AGING
    if (way == AT_ONCE) { system_::purgeable(p, VM_PURGABLE_SET_STATE, VM_PURGABLE_VOLATILE | VM_PURGABLE_BEHAVIOR_LIFO | VM_VOLATILE_GROUP_0 | VM_PURGABLE_NO_AGING); return; }
#endif
    if (way != ORDINARY) system_::may_take(p);
}

struct Count { double compressed = 0, written = 0, purged = 0; };                  // by the whole system since it started, in GB
static Count count() {
    Count c;
#ifdef __APPLE__
    vm_statistics64_data_t v;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n) == KERN_SUCCESS) {
        const double gb = getpagesize() / 1e9;
        c.compressed = v.compressions * gb, c.written = v.swapouts * gb, c.purged = v.purges * gb;
    }
#endif
    return c;
}

static size_t run(Way way, size_t n, double seconds) {
    std::vector<uint8_t *> p(n);
    for (auto &x : p) {
        x = (uint8_t *)(way == ORDINARY ? mmap(0, PIECE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) : system_::fading(PIECE));
        if (!x || x == MAP_FAILED) return puts("no memory"), 1;
    }
    double start = now();
    for (size_t i = 0; i < n; i++) fill(p[i], i);
    const double first = now() - start;
    start = now();
    for (size_t i = 0; i < n; i++) fill(p[i], i);
    const double again = now() - start;
    printf("%s: %zu pieces of %.1f MB, filled for the first time at %.1f GB/s, for the second at %.1f\n", way == ORDINARY ? "ordinary memory" : way == BY_AGE ? "may be taken, by age" : "may be taken, at once",
           n, PIECE / 1e6, n * PIECE / first / 1e9, n * PIECE / again / 1e9);

    Times keeps, lets, fills, passes[2];                                          // passes: without and with the other program
    std::vector<char> known(n, 0);                                                // that it is gone
    size_t bad = 0, taken = 0, distance[4] = {};
    int worst = 0;
    double least = 1e9;
    for (size_t i = BESIDE; i < n - BESIDE; i++) let_go(p[i], way);
    const Count before = count();
    const double begin = now(), wake = begin + seconds / 4;
    std::atomic<bool> busy{false};
    std::thread other([&] {
        rest(wake);
        busy = true;
        std::vector<uint8_t *> q(n);
        for (size_t i = 0; i < n; i++) {
            q[i] = (uint8_t *)mmap(0, PIECE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (q[i] == MAP_FAILED) { q.resize(i); break; }
            fill(q[i], n + i), rest(wake + 3. * (i + 1) / n);
        }
        while (now() < wake + 6) { for (size_t i = 0; i < q.size(); i++) wrong(q[i], n + i); rest(now() + .2); }
        for (uint8_t *x : q) munmap(x, PIECE);
        busy = false;
    });
    for (double pass = begin; pass - begin < seconds; pass = now()) {
        const bool beside = busy;
        for (size_t i = 0; i < n; i++) {                                          // the pass stands at piece i: those behind it may go, those before it may not
            const size_t next = (i + BESIDE) % n, last = (i + n - BESIDE) % n;
            if (way != ORDINARY) {
                double a = now();
                const bool there = system_::keep(p[next]);
                keeps.add(now() - a);
                if (!there) a = now(), fill(p[next], next), fills.add(now() - a), known[next] = 0, taken++;
            }
            bad += wrong(p[i], i);
            if (way == ORDINARY) continue;
            const double a = now();
            let_go(p[last], way), lets.add(now() - a);
            for (size_t j = 0; j < n; j++) if (!known[j] && system_::gone(p[j])) { const size_t d = (i + n - j) % n; known[j] = 1, distance[d < BESIDE + 4 ? 0 : d < n / 4 ? 1 : d < n / 2 ? 2 : 3]++; }
        }
        passes[beside].add(now() - pass);
        const system_::Memory m = system_::memory();
        worst = std::max(worst, m.level), least = std::min(least, m.free / 1e9);
        rest(pass + .15);
    }
    other.join();
    const Count after = count();
    for (uint8_t *x : p) munmap(x, PIECE);
    printf("  numbers wrong: %zu. Memory pressure at most %d, unused memory at least %.1f GB. The whole system compressed %.2f GB, wrote %.2f GB, took back %.2f GB\n",
           bad, worst, least, after.compressed - before.compressed, after.written - before.written, after.purged - before.purged);
    printf("  a pass over the pieces, ms, middle and longest: %.1f and %.1f; beside the other program %.1f and %.1f\n", passes[0].at(.5) / 1e3, passes[0].at(1) / 1e3, passes[1].at(.5) / 1e3, passes[1].at(1) / 1e3);
    if (way == ORDINARY) return bad;
    printf("  microseconds, middle and 99 of 100: keep %.2f and %.2f, may go %.2f and %.2f\n  %zu pieces were taken", keeps.at(.5), keeps.at(.99), lets.at(.5), lets.at(.99), taken);
    if (taken) printf("; how far behind the pass they were then: just behind %zu, up to a quarter of the way %zu, up to half %zu, farther %zu. Filled again in %.1f ms", distance[0], distance[1], distance[2], distance[3], fills.at(.5) / 1e3);
    puts("");
    return bad;
}

int main(int argc, char **argv) {
    if (!system_::FADES) return puts("this system has no such memory"), 0;
    const double gb = argc > 1 ? atof(argv[1]) : 1.2, seconds = std::max(argc > 2 ? atof(argv[2]) : 12, 1.);
    const size_t n = std::max((size_t)(4 * BESIDE), (size_t)(gb * 1e9 / PIECE));
    uint8_t *const x = (uint8_t *)system_::fading(PIECE);
    fill(x, 0), system_::drop(x);
    size_t zero = 0;                                                              // a thread that comes late reads a piece that is gone: that must not end the program
    for (size_t at = 0; at < PIECE; at += PAGE) zero += !((volatile uint8_t *)x)[at];
    const bool noticed = !system_::keep(x);
    fill(x, 0);
    printf("a piece that was dropped can still be read (%zu of %zu pages are zero), is known to be gone: %s; and good again when it is filled: %s\n", zero, PIECE / PAGE, noticed ? "yes" : "NO",
           system_::keep(x) && !wrong(x, 0) ? "yes" : "NO");
    munmap(x, PIECE);
    size_t bad = 0;
    for (const Way way : {ORDINARY, BY_AGE, AT_ONCE}) {
        bad += run(way, n, seconds);
        fflush(stdout), rest(now() + (seconds > 3 ? 5 : 0));                      // the system becomes calm again
    }
    return bad || !noticed;
}
