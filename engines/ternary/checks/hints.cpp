// Does an ARM processor follow a hint to fetch a line (PRFM), and does it still do so when the line lies in a page that has not been used for a while, whose address is in no table of the core?
//
//   clang++ -O3 -mcpu=native -std=c++20 -o hints hints.cpp && ./hints          (5 seconds, 1 GB)
//
// Hints for 16 lines of the memory, then a pause of 2 microseconds, then the lines are read one after the other. If the hints were followed, a line comes from a cache, in a few ns, otherwise from the memory, in 100 or more. Twice: every line in a page of its
// own that was not used lately, and the same after another line of the page has been read. A real load in place of the hint shows what is possible.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

typedef std::chrono::steady_clock Clock; static double ns(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::nano>(b - a).count(); }
static void wait(double t) { const auto start = Clock::now(); while (ns(start, Clock::now()) < t) {} }
int main() {
    enum { LINES = 16, TURNS = 1500, PAGE = 16384 }; const size_t pages = 65536; uint8_t *const p = (uint8_t *)aligned_alloc(PAGE, pages * PAGE); for (size_t i = 0; i < pages * PAGE; i += 128) p[i] = 0;
    uint64_t x = 88172645463325252ull; const auto draw = [&](uint64_t n) { x ^= x << 13, x ^= x >> 7, x ^= x << 17; return (x >> 20) % n; }; const char *const names[] = {"nothing", "PLDL1KEEP", "PLDL1STRM", "PLDL2KEEP", "a real load"};
    printf("ns to read a line after            | page not used lately | page just used\n"); for (int kind = 0; kind < 5; kind++) {
        double middle[2]; for (int warm = 0; warm < 2; warm++) {
            std::vector<double> t; for (int turn = 0; turn < TURNS; turn++) {
                const uint8_t *a[LINES]; for (const uint8_t *&q : a) q = p + draw(pages) * PAGE + (1 + draw(PAGE / 128 - 1)) * 128; uint32_t sum = 0; if (warm) { for (const uint8_t *q : a) sum += *(const uint8_t *)((size_t)q & -(size_t)PAGE); wait(500); }
                for (const uint8_t *q : a) switch (kind) {
                    case 1: __asm__ volatile("prfm pldl1keep, [%0]" : : "r"(q)); break; case 2: __asm__ volatile("prfm pldl1strm, [%0]" : : "r"(q)); break; case 3: __asm__ volatile("prfm pldl2keep, [%0]" : : "r"(q)); break; case 4: sum += *(const volatile uint8_t *)q; }
                __asm__ volatile("" : : "r"(sum)); wait(2000); size_t next = 0; const auto start = Clock::now(); for (const uint8_t *q : a) next = *(const volatile uint8_t *)(q + next); __asm__ volatile("" : : "r"(next)); t.push_back(ns(start, Clock::now()) / (double)LINES);
            }
            std::sort(t.begin(), t.end()); middle[warm] = t[TURNS / 2];
        }
        printf("%-34s | %20.1f | %14.1f\n", names[kind], middle[0], middle[1]); fflush(stdout);
    }
}
