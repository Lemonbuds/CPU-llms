// cpuwhile FILE GB MODE [RATE_MB_S]: does reading a file with O_DIRECT slow down four busy cores? Four pinned threads run a fixed job for 12 s
// (MODE c: FMA in the first-level cache; MODE m: summing 512 MB of memory each), a fifth thread reads FILE (8 MB reads, from the start, GB in all, round
// and round) during seconds 4 to 8, at full speed or throttled to RATE_MB_S. Prints work per second for every thread and second.
#include <immintrin.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <pthread.h>
#include <thread>
#include <unistd.h>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    if (argc < 4) return 1;
    const char mode = argv[3][0]; const double gb = atof(argv[2]), rate = argc > 4 ? atof(argv[4]) * 1e6 : 0; const int SEC = 12;
    std::atomic<long> work[4][SEC]; for (auto &w : work) for (auto &x : w) x = 0; std::atomic<bool> stop{false}; const double t0 = now();
    std::vector<std::thread> th;
    for (int t = 0; t < 4; t++) th.emplace_back([&, t] {
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(t, &set); pthread_setaffinity_np(pthread_self(), sizeof set, &set);
        const size_t n = mode == 'm' ? (size_t)512 << 20 : 16384; float *a = (float *)aligned_alloc(4096, n); for (size_t i = 0; i < n / 4; i++) a[i] = (float)(i & 1023) * 1e-3f;
        __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0; const __m512 k = _mm512_set1_ps(1.0001f);
        while (!stop) {
            if (mode == 'm') { for (size_t i = 0; i < n / 4; i += 64) { s0 = _mm512_add_ps(s0, _mm512_load_ps(a + i)); s1 = _mm512_add_ps(s1, _mm512_load_ps(a + i + 16)); s2 = _mm512_add_ps(s2, _mm512_load_ps(a + i + 32)); s3 = _mm512_add_ps(s3, _mm512_load_ps(a + i + 48)); if ((i & 0xFFFFF) == 0) { const int sec = (int)(now() - t0); if (sec < SEC) work[t][sec] += 4; } } }
            else { for (int r = 0; r < 256; r++) for (size_t i = 0; i < n / 4; i += 64) { s0 = _mm512_fmadd_ps(s0, k, _mm512_load_ps(a + i)); s1 = _mm512_fmadd_ps(s1, k, _mm512_load_ps(a + i + 16)); s2 = _mm512_fmadd_ps(s2, k, _mm512_load_ps(a + i + 32)); s3 = _mm512_fmadd_ps(s3, k, _mm512_load_ps(a + i + 48)); } const int sec = (int)(now() - t0); if (sec < SEC) work[t][sec] += 1; }
        }
        volatile float sink = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3))); (void)sink;
    });
    double read_bytes = 0, read_time = 0;
    std::thread reader([&] {
        const int fd = open(argv[1], O_RDONLY | O_DIRECT); if (fd < 0) { perror("open"); return; }
        uint8_t *b = (uint8_t *)aligned_alloc(2 << 20, 8 << 20); memset(b, 1, 8 << 20); const size_t all = (size_t)(gb * 1e9) & ~(size_t)((8 << 20) - 1);
        while (now() - t0 < 4) usleep(1000);
        const double r0 = now(); size_t at = 0;
        while (now() - t0 < 8) { const ssize_t r = pread(fd, b, 8 << 20, at); if (r <= 0) break; read_bytes += r; at = (at + r) % all; if (rate > 0) while (read_bytes / (now() - r0) > rate) usleep(200); }
        read_time = now() - r0; close(fd);
    });
    reader.join(); while (now() - t0 < SEC) usleep(10000); stop = true; for (auto &x : th) x.join();
    printf("mode %c, read %.2f GB in %.2f s = %.2f GB/s during seconds 4 to 8\nsecond:", mode, read_bytes / 1e9, read_time, read_time ? read_bytes / 1e9 / read_time : 0);
    for (int s = 1; s < SEC; s++) printf(" %6d", s); printf("\n");
    for (int t = 0; t < 4; t++) { printf("core %d:", t); for (int s = 1; s < SEC; s++) printf(" %6ld", work[t][s].load()); printf("\n"); }
    double quiet = 0, busy = 0; for (int t = 0; t < 4; t++) { quiet += work[t][1] + work[t][2] + work[t][3] + work[t][9] + work[t][10] + work[t][11]; busy += work[t][5] + work[t][6] + work[t][7]; }
    printf("work per second while reading / while not: %.3f\n", (busy / 3) / (quiet / 6));
}
