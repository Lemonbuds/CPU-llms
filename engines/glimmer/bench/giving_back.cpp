// When a program gives memory back while it goes on, do the others get it? On macOS that depends on how it is done: only if nothing is left of the region that it belongs to.
//
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 bench/giving_back.cpp -o giving_back && ./giving_back [GB]      (macOS; 0.8 GB if not given, ten seconds)
//
// For each way it fills so much memory with numbers that cannot be compressed, in pieces as large as a matrix, gives three of four pieces back, and looks at how much
// memory all programs together hold then, compressed or not. In the end it gives everything back and looks again. Other programs change these numbers meanwhile, by
// some megabytes if they are quiet.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/vm_purgable.h>
#endif

enum : size_t { PIECE = (size_t)26 << 20 };                                       // the mean matrix of a layer

static void fill(uint8_t *p, uint64_t seed) { for (size_t at = 0; at < PIECE; at += 8) { const uint64_t x = (seed << 32 | at) * 0x9e3779b97f4a7c15ull; memcpy(p + at, &x, 8); } }
static uint8_t *map(size_t n, void *at = 0) {
    void *const p = mmap(at, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | (at ? MAP_FIXED : 0), -1, 0);
    if (p == MAP_FAILED) { puts("no memory"); exit(1); }
    return (uint8_t *)p;
}
// Bytes that programs have in memory or in the compressor and its file, but for what is read from files.
static double held() {
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
#ifdef __APPLE__
    vm_statistics64_data_t v;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n) == KERN_SUCCESS) return ((double)v.internal_page_count + (double)v.total_uncompressed_pages_in_compressor) * getpagesize();
#else
    double pages = 0, x = 0;                                                      // of this process, to try the program elsewhere
    if (FILE *f = fopen("/proc/self/statm", "r")) { if (fscanf(f, "%lf %lf", &x, &pages) != 2) pages = 0; fclose(f); }
    return pages * getpagesize();
#endif
    return 0;
}

enum Way { NEW_PAGES, FREE, REUSABLE, OWN_REGIONS, PURGED, WAYS };
static const char *const NAME[WAYS] = {"parts of one region, new pages in their place", "parts of one region, madvise MADV_FREE", "parts of one region, madvise MADV_FREE_REUSABLE", "each piece a region of its own, new pages in its place",
                                       "each piece a region that macOS may empty, and it does"};

int main(int argc, char **argv) {
    const size_t n = std::max(8, (int)((argc > 1 ? atof(argv[1]) : .8) * 1e9 / PIECE)) & ~(size_t)3;
    printf("%zu pieces of %.1f MB; three of four are %.0f MB\n", n, PIECE / 1e6, .75 * n * PIECE / 1e6);
    for (int way = 0; way < WAYS; way++) {
        std::vector<uint8_t *> p(n);
        uint8_t *one = 0;
        bool can = true;
        if (way < OWN_REGIONS) { one = map(n * PIECE); for (size_t i = 0; i < n; i++) p[i] = one + i * PIECE; }
        else for (auto &x : p) {
            x = 0;
#ifdef __APPLE__
            if (way == PURGED) { vm_address_t a = 0; can &= vm_allocate(mach_task_self(), &a, PIECE, VM_FLAGS_ANYWHERE | VM_FLAGS_PURGABLE) == KERN_SUCCESS; x = (uint8_t *)a; }
#endif
            if (!x) x = map(PIECE);
        }
        const double before = held();
        for (size_t i = 0; i < n; i++) fill(p[i], i);
        const double full = held();
        for (size_t i = 0; i < n; i++) if (i % 4) {
            if (way == NEW_PAGES || way == OWN_REGIONS) map(PIECE, p[i]);
#ifdef __APPLE__
            if (way == FREE) can &= !madvise(p[i], PIECE, MADV_FREE);
            if (way == REUSABLE) can &= !madvise(p[i], PIECE, MADV_FREE_REUSABLE);
            if (way == PURGED) { int state = VM_PURGABLE_EMPTY; can &= vm_purgable_control(mach_task_self(), (vm_address_t)p[i], VM_PURGABLE_SET_STATE, &state) == KERN_SUCCESS; }
#else
            if (way == FREE || way == REUSABLE || way == PURGED) can &= !madvise(p[i], PIECE, MADV_DONTNEED);
#endif
        }
        const double less = held();
        uint64_t right = 0;
        for (size_t i = 0; i < n; i += 4) { uint64_t x; memcpy(&x, p[i] + 4096, 8); right += x == ((uint64_t)i << 32 | 4096) * 0x9e3779b97f4a7c15ull; }
        if (one) munmap(one, n * PIECE); else for (uint8_t *x : p) munmap(x, PIECE);
        printf("%-56s filled %5.0f MB; three of four given back: %5.0f MB came free; all given back: %5.0f%s%s\n", NAME[way], (full - before) / 1e6, (full - less) / 1e6, (full - held()) / 1e6,
               can ? "" : "; a call was refused", right == n / 4 ? "" : "; A PIECE THAT STAYED IS WRONG");
        fflush(stdout);
    }
}
