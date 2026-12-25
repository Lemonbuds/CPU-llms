// The reader of streamed weights (stream.h) with the stages that wait for it (stages.h): every matrix comes to its slot whole and in its turn, with requests of different
// sizes, when the reader stops and starts again, and at the end of a file inside a page. Some matrices are used at once and some late, so the threads look out as
// well as sleep. No model needed, but 12 MB of the disk for a moment.
//
//   g++ -O2 -std=c++17 -march=native -pthread src/test_stream.cpp -o test_stream && ./test_stream [DIRECTORY]
//   -DPLAIN_SYSTEM -std=c++20: with the means of other systems than Linux. On ARM the reader also turns over the top bits of a matrix (codes.h).
#include "stream.h"
#include "stages.h"
#include <random>

enum { T = 4, PAGE = 4096 };
static uint8_t of(size_t at) { return (uint8_t)((at * 0x9E3779B97F4A7C15ull) >> 56); }                                       // the file

int main(int argc, char **argv) {
    const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/test_stream.tmp";
    const size_t whole = 2900 * PAGE, all = whole - 3000;                         // the file ends inside its last page
    {
        std::vector<uint8_t> x(all);
        for (size_t i = 0; i < all; i++) x[i] = of(i);
        FILE *const f = fopen(path.c_str(), "wb");
        if (!f || fwrite(x.data(), 1, all, f) != all || fclose(f)) return fprintf(stderr, "cannot write %s\n", path.c_str()), 1;
    }
    const int fd = system_::open_direct(path.c_str());
    if (fd < 0) return fprintf(stderr, "cannot open %s\n", path.c_str()), 1;
    const size_t most = 400 * PAGE;
    uint8_t *const slots = (uint8_t *)aligned_alloc(PAGE, Stream::SLOTS * most);
    std::mt19937_64 rng(1);
    long matrices = 0, slept = 0, wrong = 0;
    for (const size_t piece : {16ul << 10, 64ul << 10, 176ul << 10, 512ul << 10, 4096ul << 10}) for (const int depth : {1, 3, 8, 16}) {
        Stream &s = *new Stream;                                                  // it stays: its threads do
        s.piece = piece, s.depth = depth;
        for (int turn = 0; turn < 2; turn++) {
            s.items.clear();
            for (int i = 0; i < 4 * (1 + turn); i++) {
                const size_t n = (1 + rng() % 400) * PAGE, at = i ? rng() % ((whole - n) / PAGE + 1) * PAGE : whole - n;
                s.items.push_back({fd, at, n, slots + i % Stream::SLOTS * most, rng() % 3 ? n - rng() % PAGE : 0});
            }
            s.start(), s.wait();
            Stages<T> &stages = *new Stages<T>;
            const int rounds = 3 * (int)s.items.size() + turn;                    // the reader stops in the middle of its list
            std::vector<std::thread> threads;
            std::atomic<int> now{0};
            const std::vector<bool> late = [&] { std::vector<bool> x; for (int i = 0; i < rounds; i++) x.push_back(rng() % 4 == 0); return x; }();
            for (int t = 0; t < T; t++) threads.emplace_back([&, t] {
                for (int r = 0; r < rounds; r++) {
                    const Stream::Item &i = s.items[r % s.items.size()];
                    long bad[2 * T];
                    stages.run(t, 0, 2 * T, 0, [&](int c) {
                        bad[c] = 0;
                        for (size_t k = i.n * c / (2 * T); k < i.n * (c + 1) / (2 * T); k++) if (i.at + k < all) bad[c] += i.to[k] != (uint8_t)(of(i.at + k) ^ (k < i.turned ? TURN : 0));
                    }, [&](int c) { static std::mutex m; std::lock_guard<std::mutex> held(m); wrong += bad[c]; }, [&] {
                        if (late[r]) std::this_thread::sleep_for(std::chrono::milliseconds(1));      // meanwhile the next ones arrive
                        s.done(), matrices++;
                        if (!s.soon()) stages.rest(), s.wait(), slept++;
                    });
                }
            });
            for (std::thread &x : threads) x.join();
            s.stop();
        }
    }
    remove(path.c_str());
    printf("%ld matrices, %ld times all threads slept until the next one was there; %ld wrong bytes\n%s\n", matrices, slept, wrong, wrong ? "WRONG" : "all as in the file");
    return wrong != 0;
}
