// What can a machine do with this engine? The answer needs no download: a model of four layers with made-up weights, in the sizes and formats of the
// 3-bit set, the same on every machine. Prints a checksum of its results, to compare machines, and the time of its passes.
//
//   g++ -O3 -std=c++17 -march=native -Isrc bench/machine.cpp -o machine -lpthread
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -DTHREADS=8 -Isrc bench/machine.cpp -o machine          a Mac with eight fast cores
//   ./machine DIR [CONTEXT [KIND]]  DIR: a new directory for the model, 1.5 GB, and the program takes as much memory. CONTEXT: tokens before the passes
//                                   that are timed, 4,096 if not given, 131072 for a long document; 0: the checksum only. KIND, for a new model: 4 gives 4 bits
//                                   to every weight, as Meta's INT4 weights have, instead of the 3 and 4 bits of the 3-bit set, t the same mixture in trellis codes
//
// Behind 16,384 tokens or more some passes come once more with the attention by a sample of the context (src/sample.h, an option of the engine), and a second
// checksum of all passes up to there. A query takes 2.5 times as many slots as real ones do, because the made-up weights are spread evenly.
//
// Behind the times of a kind of passes stands what the system counted meanwhile (counters.h). `bench/kernel_speed clock` shows how long the cores keep their clock.
//
// Without a matrix unit of AMX's kind the passes go in stages (src/free_pass.h). -DSTAGES=0 takes barriers instead; the program ends with passes of both kinds in turn.
//
// With -DIN_TURN it ends with passes in several ways, one after the other, which is the fair comparison beside other programs, whose share of the computer changes all the
// time: on Apple's processors the attention of the local layers in shared steps or not, 25 seconds, behind 16,384 tokens or more the search of the old slots in larger or smaller
// lots, 40 seconds, and with -DEXTRA=2 two more threads that help or rest, 20 seconds.
//
// With -DTIMED it also prints, for passes of 1, 4 and 8 positions and for reading, how long the threads work in each kind of stage and how long they wait there, or the
// same for each barrier of engine.cpp.
//
// Four layers are the least with all kinds of attention, and 13 times their time is that of the 52 layers. The drafter is left out: it has a tenth of the
// target's weights. With another number of threads sums are added in another order, so the checksum belongs to -DTHREADS. DIR may also be a real model.
#include "engine.cpp"
#include "counters.h"
#include <cinttypes>
#include <functional>
#include <memory>

namespace making {
#include "convert.cpp"

enum { TOKENS = 4096 };                                                           // the first words have embeddings, the others zeros

struct Model {
    std::string dir;
    char kind;                                                                    // '4': 4 bits for every weight, 't': the mixture of 3 and 4 bits in trellis codes
    FILE *index, *data;
    size_t at = 0;
    uint64_t state = 88172645463325252ull;

    Model(const std::string &d, char k) : dir(d), kind(k) {
        mkdir(d.c_str(), 0755);
        index = file("index.new"), data = file("weights.bin");
        fprintf(index, "layers 4\nfile weights.bin\n");
    }
    FILE *file(const char *name) {
        FILE *f = fopen((dir + "/" + name).c_str(), "wb");
        if (!f) die("cannot write", (dir + "/" + name).c_str());
        return f;
    }
    void put(FILE *f, const void *p, size_t n) {
        if (fwrite(p, 1, n, f) != n) die("the disk is full");
    }
    std::vector<uint8_t> random(size_t n, uint8_t bits) {                         // bytes with these bits set at random
        std::vector<uint8_t> r((n + 7) / 8 * 8);
        for (size_t i = 0; i < r.size(); i += 8) {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            const uint64_t x = (state >> 8 ^ state << 40) & bits * 0x0101010101010101ull;
            memcpy(&r[i], &x, 8);
        }
        return r;
    }
    // Inputs of mean square 1 give outputs of mean square 1.
    void matrix(const std::string &name, int code, long outputs, long inputs) {
        const long cells = outputs * inputs, groups = outputs * (inputs / 256);
        const int processors = std::max(1u, std::thread::hardware_concurrency());
        std::unique_ptr<uint8_t[]> room(new uint8_t[cells / 8 * 5 + (1 << 20)]);
        size_t gap, side, records, n;
        double square = 0;                                                        // of a weight, in units of the scale
        if (code == PACKED) square = 21.25;                                       // sixteen equal steps around 0
        else if (code == BOOK) for (int i = 0; i < 128; i++) square += pow(PAIR_VALUES[i] - (int)ZERO, 2) / 128;
        else for (int row = 0; row < 2; row++) for (int n = 0; n < 32; n += 16) for (int i = 0; i < 64; i++) square += pow(trellis_number(code, row, n, code == TRELLIS4 ? i % 16 * 17 : i), 2) / 128;
        const std::vector<uint16_t> scale(groups, _cvtss_sh((float)(1 / sqrt(square * inputs)), 0)), offset(groups, _cvtss_sh(-7.5f, 0));
        if (code == PACKED) {
            const std::vector<uint8_t> codes = random(cells / 2, 255);
            const Matrix m = {codes.data(), scale.data(), offset.data()};
            n = making::encode(&m, 1, outputs, inputs, code, processors, room.get(), cells / 8 * 5 + (1 << 20), &gap, &side, &records);
        } else n = encode_indices(random(code == TRELLIS4 ? cells : cells / 2, code == TRELLIS4 ? 15 : 63).data(), scale.data(), outputs, inputs, code, processors, room.get(), cells / 8 * 5 + (1 << 20), &gap, &side, &records);
        if (!n) die("cannot encode", name.c_str());
        fprintf(index, "mat %s %d %ld %ld %zu %zu %zu %zu %zu\n", name.c_str(), code, outputs, inputs, at, n, gap, side, records);
        const std::vector<uint8_t> rest((4096 - n % 4096) % 4096);                // the engine reads whole pages
        put(data, room.get(), n), put(data, rest.data(), rest.size());
        at += n + rest.size();
    }
    void layer(int l) {
        const std::string p = "L" + std::to_string(l) + ".";
        const int more = kind == 't' ? TRELLIS4 : PACKED, few = kind == '4' ? PACKED : kind == 't' ? TRELLIS3 : BOOK;
        matrix(p + "q", few, 4096, D), matrix(p + "g", few, 4096, D), matrix(p + "k", more, 256, D), matrix(p + "v", more, 256, D), matrix(p + "o", more, D, 4096);
        if (kind == '4') matrix(p + "gu", PACKED, 39936, D), matrix(p + "d", PACKED, D, 19968);
        else                                                                      // as many weights with 4 bits as in the mean layer of the set
            matrix(p + "gu", more, 5632, D), matrix(p + "gu2", few, 39936 - 5632, D), matrix(p + "d", more, D, 12288), matrix(p + "d2", few, D, 19968 - 12288);
    }
    void vectors() {
        std::vector<float> all;
        const auto add = [&](const std::string &name, size_t n) { fprintf(index, "vec %s %zu %zu\n", name.c_str(), n, all.size()); all.resize(all.size() + n, 1.f); };
        for (int l = 0; l < 4; l++) for (int i = 1; i < 5; i++) add("L" + std::to_string(l) + ".n" + std::to_string(i), D);
        add("norm", D), add("words", VOCAB);
        for (int i = 0; i < VOCAB; i++) all[all.size() - VOCAB + i] = i;
        FILE *const small = file("small.bin"), *const grids = file("grids.bin");
        put(small, all.data(), all.size() * 4), fclose(small);
        for (int head = 0; head < 2; head++) for (float x : {0.f, 5.f, 1.f, 5.f, 1.f, 5.f}) { const std::vector<float> row(HD, x); put(grids, row.data(), HD * 4); }          // mean of the keys, then largest and root mean square of keys and queries, largest value
        fclose(grids);
    }
    void tables() {
        FILE *const words = file("embed8.bin"), *const books = file("books.bin");
        for (int i = 0; i < TOKENS; i++) {
            std::vector<uint8_t> row = random(EMBED8_ROW, 255);
            std::vector<uint16_t> scale(26, _cvtss_sh(1 / 73.9f, 0));
            for (int j = 0; j < D; j++) if (row[j] == 128) row[j] = 0;
            memset(&row[D], 0, 64), memcpy(&row[D], scale.data(), 52);
            put(words, row.data(), EMBED8_ROW);
        }
        if (fflush(words) || ftruncate(fileno(words), (off_t)VOCAB * EMBED8_ROW) || ftruncate(fileno(books), (off_t)2 * VOCAB * (RANK + 4))) die("cannot write the tables");
        fclose(words), fclose(books);
    }
    void make() {
        for (int l = 0; l < 4; l++) layer(l);
        if (kind == '4') matrix("head", PACKED, VOCAB, D);
        else matrix("head", kind == 't' ? TRELLIS4 : PACKED, 49216, D), matrix("head2", kind == 't' ? TRELLIS3 : BOOK, VOCAB - 49216, D);
        vectors(), tables();
        if (fclose(data) || fclose(index) || rename((dir + "/index.new").c_str(), (dir + "/index.txt").c_str())) die("cannot finish the model");
    }
};
}

struct Machine {
    Engine *e;
    uint64_t state = 1, sum = 1469598103934665603ull;
    std::vector<int> steps;                                                       // the end of the checksum after each step: which one is the first that differs?
    int tok[MAX_POS], ids[MAX_POS * TOP];
    float scores[MAX_POS * TOP];

    int some(int below) { state = state * 6364136223846793005ull + 1442695040888963407ull; return (int)((state >> 33) % below); }
    void add(const void *p, size_t n) { for (size_t i = 0; i < n; i++) sum = (sum ^ ((const uint8_t *)p)[i]) * 1099511628211ull; }
    void text(int m, bool look) {
        std::vector<uint8_t> need(m, look);
        need[m - 1] = 1;                                                          // a pass that needs no scores at all would leave out most of the last layer, a quarter of this model
        for (int i = 0; i < m; i++) tok[i] = some(making::TOKENS);
        gx_forward(e, m, tok, 0, need.data(), ids, scores);
        if (look) add(ids, sizeof(int) * TOP * m), add(scores, sizeof(float) * TOP * m), steps.push_back(sum & 0xffff);
        gx_commit(e, m, 0);
    }
    void draft() {
        gx_draft(e, some(making::TOKENS), ids, scores);
        add(ids, sizeof(int) * TOP * (BLOCK - 1)), add(scores, sizeof(float) * TOP * (BLOCK - 1)), steps.push_back(sum & 0xffff);
    }
    void tree(int m) {
        int parent[MAX_POS];
        for (int i = 0; i < m; i++) tok[i] = some(making::TOKENS), parent[i] = i ? some(i) : -1;
        gx_forward(e, m, tok, parent, 0, ids, scores);
        if (!std::isfinite(scores[0])) die("a score is not a number");
        add(ids, sizeof(int) * TOP * m), add(scores, sizeof(float) * TOP * m), steps.push_back(sum & 0xffff);
    }
    // Puts `first` tokens in front of those that were read from there on. They are copies, which take as long to search, but nobody has to wait for them.
    void lengthen(int first) {
        const int units = first / far_::SLOTS, own = e->border / far_::SLOTS - units;
        for (Layer &a : e->L) if (!a.local) for (far_::Cache &c : a.far)
            for (int u = 0; u < units; u++) memcpy(c.units + (size_t)u * far_::UNIT, c.units + (size_t)(units + u % own) * far_::UNIT, far_::UNIT);
        gx_long_from(0);
    }
    // Middle times of passes in ms: [0] all of it, with 52 layers; [1] weights, [2] attention, [3] output matrix, [4] the rest, as measured; [5 .. 8] parts of the weights: those
    // before the attention, those after it, gate and up, down. [9]: the least of [0], which says more about a machine that is busy with other work. output: the time of the
    // output matrix counts.
    enum { PARTS = 9 };
    std::string counted;                                                          // by the system during the passes of the last time()
    std::array<double, PARTS + 1> time(int passes, bool output, const std::function<void()> &pass) {
        std::vector<std::array<double, PARTS>> all;
        const Counters before = Counters::now();
        const double start = now();
        for (int i = 0; i < passes; i++) {
            double c[16];
            gx_clock(e, c, 1), pass(), gx_clock(e, c, 1);
            std::array<double, PARTS> x = {0, c[2] + c[5] + c[6] + c[7], c[4], c[8], c[1] + c[3], c[2], c[5], c[6], c[7]};
            for (double &y : x) y *= 1e3;
            x[0] = 52. / e->layers * (x[1] + x[2] + x[4]) + (output ? x[3] : 0) + 1e3 * c[0];
            all.push_back(x);
        }
        counted = Counters::now().since(before, now() - start, ALL);
        std::array<double, PARTS + 1> r;
        for (int j = PARTS - 1; j >= 0; j--) { std::sort(all.begin(), all.end(), [j](auto &a, auto &b) { return a[j] < b[j]; }); r[j] = all[passes / 2][j]; }
        r[PARTS] = all[0][0];
        return r;
    }
#ifdef IN_TURN
    // Passes in several ways, in turn: ten rounds of six passes for each number of positions. choose(w): from now on in way w.
    void in_turn(const char *what, const std::vector<std::string> &names, const std::function<void(int)> &choose) {
        enum { ROUNDS = 10, PASSES = 6, SIZES = 4 };
        const int sizes[SIZES] = {1, 4, 8, 16}, all = (int)names.size();
        const auto middle = [](std::vector<double> x) { std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end()); return x[x.size() / 2]; };
        bool same = true;                                                         // the same results in every way
        for (int n : sizes) {
            const uint64_t from = state;
            std::vector<float> first;
            for (int w = 0; w < all; w++) {
                choose(w), state = from, tree(n);
                if (!w) first.assign(scores, scores + n * TOP);
                same = same && !memcmp(first.data(), scores, sizeof(float) * TOP * n);
            }
        }
        std::vector<std::vector<double>> ms(SIZES * all), rounds(SIZES * all);
        for (int round = 0; round < ROUNDS; round++) for (int s = 0; s < SIZES; s++) {
            std::vector<std::vector<double>> now_(all);
            for (int i = 0; i < PASSES * all; i++) {
                const int w = (i + i / all) % all;                                // each way follows each other one
                double c[16];
                choose(w), gx_clock(e, c, 1), tree(sizes[s]), gx_clock(e, c, 1);
                now_[w].push_back(1e3 * (52. / e->layers * (c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7]) + c[8] + c[0]));
            }
            for (int w = 0; w < all; w++) rounds[s * all + w].push_back(middle(now_[w])), ms[s * all + w].insert(ms[s * all + w].end(), now_[w].begin(), now_[w].end());
        }
        printf("%s in %d ways, %s results, one pass after the other; 52 layers, ms: middle and best of %d passes, and in how many of %d rounds the middle was below the first way's\n%-28s", what, all, same ? "the same" : "DIFFERENT", ROUNDS * PASSES, (int)ROUNDS, "positions a pass");
        for (int n : sizes) printf(" %20d", n);
        for (int w = 0; w < all; w++) {
            printf("\n%-28s", names[w].c_str());
            for (int s = 0; s < SIZES; s++) {
                const std::vector<double> &x = ms[s * all + w], &r = rounds[s * all + w], &first = rounds[s * all];
                int below = 0;
                for (int i = 0; i < ROUNDS; i++) below += r[i] < first[i];
                printf("  %7.1f %7.1f %2d", middle(x), *std::min_element(x.begin(), x.end()), below);
            }
        }
        printf("\n"), fflush(stdout);
    }
#endif
#ifdef TIMED
    // A line for each kind of stage: how many of them a pass of the four layers has, and microseconds a pass: the threads' work (the least, the mean and the most of a
    // thread), the mean of the work that they began again because another thread was late with it, and of their waiting.
    void stages(const char *name, int passes, const std::function<void()> &pass) {
        auto &spent = e->stages->stages.spent;
        for (auto &x : spent) for (auto &y : x) y = {};
        const double start = now();
        for (int i = 0; i < passes; i++) pass();
        const double each = 1e6 / passes;
        printf("%s: %.0f microseconds a pass of the four layers\n                    stages    work: least    mean    most      again    waiting\n", name, (now() - start) * each);
        for (int k = 0; k < FreePass::ALL_KINDS; k++) {
            double least = 1e18, most = 0, mean = 0, again = 0, wait = 0;
            long n = 0;
            for (auto &x : spent) {
                const double w = x[k].work * each;
                least = std::min(least, w), most = std::max(most, w), mean += w / ALL, again += x[k].again * each / ALL, wait += x[k].wait * each / ALL, n = std::max(n, x[k].stages);
            }
            if (n) printf("  %-17s %6.0f  %12.0f %7.0f %7.0f %10.0f %10.0f\n", FreePass::name(k), (double)n / passes, least, mean, most, again, wait);
        }
        fflush(stdout);
    }
    // A line for each barrier: where it is in engine.cpp, how often a pass of the four layers comes by, and microseconds a pass: the threads' work since the barrier
    // before (the least, the mean and the most of a thread) and their mean time of waiting. Barriers with under half a percent of the pass are left out.
    void barriers(const char *name, int passes, const std::function<void()> &pass) {
        if (e->stages) return stages(name, passes, pass);
        static uint64_t ticks[(int)T * LINES * 2 + LINES];
        gx_lines(ticks);
        const double start = now();
        const uint64_t tick = __rdtsc();
        for (int i = 0; i < passes; i++) pass();
        const double us = (now() - start) * 1e6, each = us / (__rdtsc() - tick) / passes;
        gx_lines(ticks);
        printf("%s: %.0f microseconds a pass of the four layers\n  line  times    work: least    mean    most    waiting\n", name, us / passes);
        for (int l = 0; l < LINES; l++) {
            double least = 1e18, most = 0, mean = 0, wait = 0;
            for (int t = 0; t < T; t++) {
                const uint64_t *const x = ticks + ((size_t)t * LINES + l) * 2;
                least = std::min(least, x[0] * each), most = std::max(most, x[0] * each), mean += x[0] * each / T, wait += x[1] * each / T;
            }
            if (mean + wait > us / passes / 200) printf("  %4d  %5.0f  %12.0f %7.0f %7.0f %10.0f\n", l, (double)ticks[(size_t)T * LINES * 2 + l] / passes, least, mean, most, wait);
        }
        fflush(stdout);
    }
#endif
    static std::string weights(const std::array<double, PARTS + 1> &t) {
        char s[96];
        snprintf(s, sizeof s, "weights %.1f = %.1f + %.1f + %.1f + %.1f", t[1], t[5], t[6], t[7], t[8]);
        return s;
    }
};

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) { fprintf(stderr, "usage: machine DIR [CONTEXT [4 or t]]\n"); return 1; }
    const std::string dir = argv[1];
    const int context = argc > 2 ? atoi(argv[2]) : 4096;
    if (access((dir + "/index.txt").c_str(), R_OK)) { printf("making the model\n"); fflush(stdout); making::Model(dir, argc > 3 ? argv[3][0] : '3').make(); }
    static Machine m;
    enum { IN_TURNS = 24, OTHERS = 9 };                                            // more passes that read: from tables in turn, and with a sample or a clock for each stage
    m.e = gx_open2(dir.c_str(), std::max(context, 1024) + 512 + (IN_TURNS + OTHERS) * 96, (size_t)8e9, 0, 0, 1);
    for (int i = 0; i < 3; i++) m.text(i ? 16 : 96, true);
    for (int i = 0; i < 3; i++) m.tree(16);
    if (m.e->slim.n) m.draft();
    printf("%d threads, checksum %016" PRIx64 ", step by step", (int)T, m.sum);
    for (int s : m.steps) printf(" %04x", s);
    printf("\n"); fflush(stdout);
    if (context < 96) _exit(0);
    const auto read = [&] { m.text(96, false); };
    const int first = std::max(0, context - 8192) / far_::FAR * far_::FAR;        // read are only the tokens after these
    gx_seek(m.e, first);
    while (m.e->n_ctx + 17 * 96 <= context) read();
    if (first) m.lengthen(first);
    std::array<double, Machine::PARTS + 1> t;
    const auto reading = [&](int passes, const char *how) {
        t = m.time(passes, false, read);
        printf("reading, 96 tokens a pass%s, after %d tokens: %.1f ms (%s, attention %.1f, rest %.1f); 52 layers %.0f ms, at best %.0f, %.0f tokens a second; %s\n", how, m.e->n_ctx, t[1] + t[2] + t[4], m.weights(t).c_str(), t[2], t[4], t[0], t[m.PARTS], 96e3 / t[0], m.counted.c_str()); fflush(stdout);
    };
    printf("the parts of the weights: before the attention, after it, gate and up, down\n");
    reading((context - m.e->n_ctx) / 96, "");
    const auto trees = [&](int n, const char *how) {
        t = m.time(40, true, [&] { m.tree(n); });
        printf("%2d positions a pass%s: %.1f ms (%s, attention %.1f, output matrix %.1f, rest %.1f); 52 layers %.0f ms, at best %.0f; %s\n", n, how, t[1] + t[2] + t[3] + t[4], m.weights(t).c_str(), t[2], t[3], t[4], t[0], t[m.PARTS], m.counted.c_str()); fflush(stdout);
    };
    for (int n : {1, 4, 8, 16, 32}) trees(n, "");
    if (gx_sample(m.e, 1024, 16384) && m.e->border >= 16384) {
        for (int n : {1, 4, 8, 16}) trees(n, ", by a sample");
        printf("checksum with the passes by a sample %016" PRIx64 "\n", m.sum); fflush(stdout);
        reading(3, ", by a sample");
    }
    gx_sample(m.e, 0, 0);
#if APPLE_UNIT
    apple::from = 1;                                                              // passes for which the engine takes the vector units
    if (apple::there()) for (int n : {4, 8, 16}) trees(n, ", weights by the matrix unit");
    apple::from = 17;
#endif
    if (m.e->stages) {
        FreePass *const f = m.e->stages;
        std::vector<double> x[2];
        for (int i = 0; i < 160; i++) {
            m.e->stages = i % 2 ? f : 0;
            const double start = now();
            m.tree(4), x[i % 2].push_back(1e3 * (now() - start));
        }
        for (auto &y : x) std::sort(y.begin(), y.end());
        printf("4 positions a pass, all of the four layers in ms, middle and best: with barriers %.1f and %.1f, in stages %.1f and %.1f\n", x[0][40], x[0][0], x[1][40], x[1][0]); fflush(stdout);
    }
#if APPLE_UNIT
    if (apple::there() && std::any_of(m.e->stored.begin(), m.e->stored.end(), [](const auto &x) { return from_tables(x.code); })) {
        std::vector<double> x[2];
        for (int i = 0; i < IN_TURNS; i++) {
            apple::seats = i % 2 ? 2 : 0;
            const double start = now();
            read(), x[i % 2].push_back(1e3 * (now() - start));
        }
        for (auto &y : x) std::sort(y.begin(), y.end());
        printf("reading, all of the four layers in ms, middle and best: weights from tables by the cores alone %.1f and %.1f, by the matrix unit too %.1f and %.1f\n",
               x[0][IN_TURNS / 4], x[0][0], x[1][IN_TURNS / 4], x[1][0]); fflush(stdout);
    }
#endif
#ifdef IN_TURN
#if EXTRA
    m.in_turn("the work", {std::to_string((int)T) + " threads", "and " + std::to_string((int)EXTRA) + " that help"}, [](int w) { helped = w; });
#endif
#if APPLE_UNIT
    if (m.e->stages && window_on_unit()) {
        const int usual = FreePass::window_phases;
        static const int phases[] = {0, 1, 2, 4};
        m.in_turn("the local layers' attention", {"each lot for itself", "steps, sums in one part", "in two", "in four"}, [](int w) { FreePass::window_phases = phases[w]; });
        FreePass::window_phases = usual;
    }
#endif
    if (m.e->stages && m.e->border >= 16384) {
        struct Way { const char *name; int queries, parts; float patience; };
        static const Way ways[] = {{"32 queries", 32, 1, 1.1f}, {"64", 64, 1, 1.1f}, {"64, four parts", 64, 4, 1.1f}, {"64, eight parts", 64, 8, 1.1f}, {"32, four parts", 32, 4, 1.1f}, {"64, eight, patience 1.5", 64, 8, 1.5f}};
        std::vector<std::string> names;
        for (const Way &w : ways) names.push_back(w.name);
        const Way usual = {"", FreePass::far_lot, FreePass::far_parts, patience};
        const auto choose = [](const Way &w) { FreePass::far_lot = w.queries, FreePass::far_parts = w.parts, patience = w.patience; };
        m.in_turn("lots of the long search", names, [&](int w) { choose(ways[w]); });
        choose(usual);
    }
#endif
#ifdef TIMED
    const auto parts = [&](const char *how) {
        for (int n : {1, 4, 8}) m.barriers((std::to_string(n) + " positions a pass" + how).c_str(), 40, [&] { m.tree(n); });
        m.barriers((std::string("reading, 96 tokens a pass") + how).c_str(), 3, read);
    };
    parts("");
    if (gx_sample(m.e, 1024, 16384) && m.e->border >= 16384) parts(", by a sample");
#endif
    _exit(0);                                                                     // the threads of the engine have no end
}
