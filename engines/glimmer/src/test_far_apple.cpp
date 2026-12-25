// Test of far_apple.h: the search behind a long context with Apple's matrix unit against the one by the cores alone. All results must be the same bits.
//
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -ffp-contract=off -Isrc src/test_far_apple.cpp -o test_far_apple                       on a Mac: some seconds
//   aarch64-linux-gnu-g++ -O2 -std=c++17 -static -march=armv8.4-a -DAPPLE_IN_SOFTWARE -Isrc src/test_far_apple.cpp -o test_far_apple     elsewhere, with an emulator:
//   qemu-aarch64-static -cpu max test_far_apple [KIND ...]        about 20 s for each of the kinds 0 to 6; the software that stands in for the unit ends the program when a sum leaves 16 bits
//
// The keys, values and queries are made up to cause trouble: slots that all queries want and slots that a few want, scores above the reference, weights that are too large for a
// product, sums that would leave 16 bits, keys and queries so large that the scores would. For 1 to 256 queries: alone, with parts of the work given to another thread's memory, and by two
// threads in turns, each of which goes on where the other one stopped.
// With all kinds of numbers it fails too if one of the rare ways through the search was never taken.
#define FAR_COUNTS
#include "far.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#if !APPLE_UNIT
int main() { return printf("this processor has no such unit\n"), 0; }
#else
using namespace far_;

enum { UNITS = 40 };
static std::mt19937 dice(3);
static std::normal_distribution<float> normal;
template <class X> static X *zeros(size_t n) {
    const size_t size = (n * sizeof(X) + 16383) & ~(size_t)16383;
    return (X *)memset(aligned_alloc(16384, size), 0, size);
}
static int8_t whole(float x) { return (int8_t)std::max(-127.f, std::min(127.f, x)); }

struct Kind { float values, keys, sharp; int least, left; };                      // how large the numbers are, how large the queries; from how many queries on the unit takes a step, how much the core may take out of a product
static const Kind KINDS[] = {{16, 1, .5f, 12, 40}, {16, 1, 1, 1, 1 << 20}, {38, 1, 2, 65, 40}, {16, 1, 3, 20, 40}, {16, 1, .8f, 6, 1}, {38, 1, 1.5f, 12, 100}, {16, 3, 2, 12, 10}};

struct Made {
    Grid grid;
    int8_t *units = zeros<int8_t>((size_t)UNITS * UNIT);
    float wanted[HD];                                                             // a direction that many queries look for

    void make(const Kind &kind) {
        float mix[8][HD];
        for (int d = 0; d < HD; d++) {
            grid.k[d] = 32, grid.v[d] = 1, grid.mean[d] = 0, wanted[d] = normal(dice);
            for (auto &m : mix) m[d] = normal(dice);
        }
        for (int s = 0; s < UNITS * SLOTS; s++) {
            const float pull = dice() % 40 == 0 ? 1.2f : 0;
            float part[8];
            for (float &x : part) x = .4f * normal(dice);
            int8_t *const unit = units + (size_t)(s / SLOTS) * UNIT;
            for (int d = 0; d < HD; d++) {
                float k = .5f * normal(dice) + pull * wanted[d];
                for (int m = 0; m < 8; m++) k += part[m] * mix[m][d];
                unit[key_place(s % SLOTS, d)] = whole(32 * kind.keys * k), unit[value_place(s % SLOTS, d)] = whole(kind.values * normal(dice));
            }
        }
    }
    std::vector<float> queries(int n, float sharp) const {
        std::vector<float> q((size_t)n * HD);
        for (int i = 0; i < n; i++) {
            const float own = sharp * (.3f + .2f * (dice() % 5)), common = dice() % 3 ? .5f * sharp : 0;
            for (int d = 0; d < HD; d++) q[(size_t)i * HD + d] = own * normal(dice) + common * wanted[d];
        }
        return q;
    }
};

static int different(const Work &a, const Work &b, int n) {
    int count = 0;
    for (int i = 0; i < n; i++) count += memcmp(a.sum[i], b.sum[i], sizeof a.sum[i]) || memcmp(&a.total[i], &b.total[i], 4) || memcmp(&a.best[i], &b.best[i], 4) || a.ref[i] != b.ref[i];
    return count;
}
static int different_sums(const Work &a, const Work &b, int n) {
    int count = 0;
    for (int i = 0; i < n; i++) count += memcmp(a.sum[i], b.sum[i], sizeof a.sum[i]) || memcmp(&a.total[i], &b.total[i], 4);
    return count;
}

int main(int argc, char **argv) {
    if (!tiles_on() || !apple::there()) return printf("no matrix unit here\n"), 0;
    std::vector<int> kinds;
    for (int i = 1; i < argc; i++) kinds.push_back(atoi(argv[i]));
    const bool every = kinds.empty();
    for (int i = 0; every && i < (int)(sizeof KINDS / sizeof *KINDS); i++) kinds.push_back(i);
    Work *const by_core = new (zeros<char>(sizeof(Work))) Work, *const by_unit = new (zeros<char>(sizeof(Work))) Work, *const other = new (zeros<char>(sizeof(Work))) Work;
    Made made;
    long cases = 0, exceptions = 0, given = 0, turns = 0, wrong = 0;
    for (int which : kinds) {
        const Kind &kind = KINDS[which];
        made.make(kind), plain::by_unit::least_queries = kind.least, plain::by_unit::most_left = kind.left;
        for (int n : {1, 16, 17, 32, 33, 48, 64, 80, 128, 200, 256}) {
            const auto q = made.queries(n, kind.sharp);
            apple::off = true, queries(*by_core, made.grid, q.data(), n), far(*by_core, made.units, 0, UNITS), apple::off = false;
            queries(*by_unit, made.grid, q.data(), n), far(*by_unit, made.units, 0, UNITS);
            const int alone = different(*by_core, *by_unit, n) + (by_core->exceptions != by_unit->exceptions);
            exceptions += by_core->exceptions, cases++;

            queries(*by_unit, made.grid, q.data(), n);                             // and once more, with half of what is left given away now and then
            std::vector<Share> parts{begin(*by_unit, made.units, 0, UNITS)};
            while (parts.size()) {
                Share part = parts.back();
                parts.pop_back();
                run(*other, part, [&](Share &x, float) {
                    const int sets = (x.to - x.from) / 32;
                    if (sets < 2 || x.block == x.blocks || dice() % 2) return false;
                    Share theirs = x;
                    theirs.from = x.to -= 32 * (sets / 2), parts.push_back(theirs), given++;
                    return true;
                });
            }
            const int shared = different_sums(*by_core, *by_unit, n);

            queries(*by_unit, made.grid, q.data(), n);
            Share mine = begin(*by_unit, made.units, 0, UNITS);
            Work *now = by_unit, *then = other;
            for (;;) {
                const int stop = std::min(mine.blocks, mine.block + 1 + (int)(dice() % 2));
                run(*now, mine, [&](Share &x, float) { if (x.block == stop) x.block = x.blocks; });
                if (stop == mine.blocks) break;
                mine = go_on(*then, *now, n, made.units, 0, UNITS, stop), std::swap(now, then), turns++;
            }
            const int in_turns = different_sums(*by_core, *now, n);
            if (alone + shared + in_turns) printf("kind %d, %d queries: %d wrong, %d with parts given away, %d in turns\n", which, n, alone, shared, in_turns);
            wrong += alone + shared + in_turns;
        }
        printf("kind %d done, %ld wrong\n", which, wrong), fflush(stdout);
    }
    const auto &c = plain::by_unit::counts;
    printf("%ld cases, %ld parts given away, %ld times from one thread to the other, %ld wrong. Blocks for up to 16, 32, 64 queries: %ld, %ld, %ld. Steps for the unit: %ld, for the core: %ld. Scores by the core for %ld units; "
           "%ld scores above the reference; %ld weights of 128 or more; %ld products of weights and values, %ld times a query's part of a step was too much for one\n", cases, given, turns, wrong, c.blocks[1], c.blocks[2], c.blocks[4], c.on_unit, c.left, c.by_core, exceptions, c.large, c.packs, c.taken_out);
    const bool taken = given && c.blocks[1] && c.blocks[2] && c.blocks[4] && c.on_unit && c.left && exceptions && c.large && c.taken_out && c.by_core;
    if (every && !taken) printf("not every way was taken\n");
    return wrong || (every && !taken);
}
#endif
