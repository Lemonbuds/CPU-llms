// Throughput of O_DIRECT reads of one file with N threads: diskpar FILE START_GB GB THREADS BLOCK_MB
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#include <vector>
int main(int argc, char **argv) {
    if (argc < 6) return 1;
    const char *path = argv[1]; const size_t start = (size_t)(atof(argv[2]) * 1e9) & ~(size_t)4095, total = (size_t)(atof(argv[3]) * 1e9); const int n = atoi(argv[4]); const size_t block = (size_t)(atof(argv[5]) * (1 << 20)) & ~(size_t)4095;
    std::atomic<size_t> next{0}; std::vector<std::thread> th; const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < n; t++) th.emplace_back([&] {
        const int fd = open(path, O_RDONLY | O_DIRECT); if (fd < 0) { perror("open"); exit(1); }
        char *buf = (char *)aligned_alloc(4096, block);
        for (size_t a; (a = next.fetch_add(block)) < total;) for (size_t i = 0; i < block;) { const ssize_t r = pread(fd, buf + i, block - i, start + a + i); if (r <= 0) { perror("pread"); exit(1); } i += r; }
        free(buf); close(fd);
    });
    for (auto &x : th) x.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("%d threads, %.2f MB blocks: %.2f GB in %.2f s = %.2f GB/s\n", n, block / 1048576.0, total / 1e9, s, total / 1e9 / s);
}
