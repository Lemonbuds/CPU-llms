// What does a system do with memory that a program holds but does not use, and does the engine see it come back? balance.h decides by that.
//   c++ -O2 -std=c++20 -Isrc bench/idle_memory.cpp -o idle_memory && ./idle_memory [MB] [MINUTES]
//
// It fills some memory with numbers that cannot be compressed, leaves it alone for some minutes, and then reads all of it three times. In every line: what the system holds
// elsewhere by its own count, what has come back since the start by the count that the engine uses (system.h), and by the page faults of this program.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include "system.h"

int main(int argc, char **argv) {
    const size_t n = (size_t)std::min(argc > 1 ? atoi(argv[1]) : 1000, 2400) << 20;
    const double minutes = std::min(argc > 2 ? atof(argv[2]) : 5., 8.);
    uint64_t *const p = (uint64_t *)system_::region(n), x = 88172645463325252ull;
    if (!p) return fprintf(stderr, "no memory\n"), 1;
    uint64_t state = x, sum = 0, want = 0;
    for (size_t i = 0; i < n / 8; i++) state ^= state << 13, state ^= state >> 7, state ^= state << 17, p[i] = state, want += state;

    const auto begin = std::chrono::steady_clock::now();
    const auto now = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(); };
    const system_::Memory first = system_::memory();
    rusage at_first;
    getrusage(RUSAGE_SELF, &at_first);
    const auto say = [&](const char *what) {
        const system_::Memory m = system_::memory();
        rusage u;
        getrusage(RUSAGE_SELF, &u);
        const double faults = (double)(u.ru_minflt + u.ru_majflt - at_first.ru_minflt - at_first.ru_majflt) * getpagesize();
        printf("%6.1f s  %-28s elsewhere %6.0f MB, came back %6.0f MB, faults %6.0f MB; %5.0f MB free, pressure %d\n", now(), what, m.taken / 1e6, (m.back - first.back) / 1e6, faults / 1e6, m.free / 1e6, m.level);
        fflush(stdout);
    };
    printf("%.0f MB\n", n / 1e6);
    say("filled");
    for (double next = 30; next <= 60 * minutes; next += 30) std::this_thread::sleep_for(std::chrono::duration<double>(next - now())), say("left alone");
    for (const char *what : {"read once", "read twice", "read three times"}) {
        const double start = now();
        for (size_t i = sum = 0; i < n / 8; i++) sum += p[i];
        if (sum != want) return fprintf(stderr, "other numbers than before\n"), 1;
        say(what);
        printf("          in %.2f s\n", now() - start);
    }
    printf("the same numbers\n");
}
