// Does balance.h decide well? It plays whole runs to the rule: made-up ones in which the right answer is known, and the memory of a Mac as it was recorded.
//   c++ -O2 -std=c++17 src/test_balance.cpp -o test_balance && ./test_balance [results/memory-m1max-e518145.txt]
//
// The recording is from 25 December 2026: an M1 Max with 32 GB on which many other programs were at work, while the engine of commit e518145 answered and read with 3-bit
// weights. A line has seconds, free megabytes, the system's own judgement (1 calm, 2 short, 4 critical), megabytes of the engine and of the store of compressed memory. What the
// other programs left at any time is the free memory and that of the engine together. What the system does when the engine wants more than that can not be read from it, so
// both ends are played: nothing else can leave (rests = 0), or some gigabytes of other programs have not been used for long, and go first.
#include <cassert>
#include <cstdio>
#include <vector>
#include "balance.h"

struct Sample { double at, free, level, engine, store; };
struct Alarm { double at; int passes; double bytes; };                             // passes that bring back something else than weights, or bring it back for another reason

struct World {
    // the engine
    double stays = 1.5e9, weights = 11.1e9, home = 0;                             // bytes that never leave, those that can, and how many of these are in memory
    Balance rule;
    // the system and the other programs
    double all = 34.36e9, keeps = 4.6e9, left = 20e9;                             // left: free and engine together, if nothing is recorded
    double rests = 0, pushed = 0;                                                 // bytes of other programs that were not used for long, and those of them that have left for us
    int level = 1;
    std::vector<Sample> samples;
    std::vector<Alarm> alarms;
    // what happened
    double now = 0, back = 0, lost = 0, held = 0;                                 // lost: seconds for memory that came back; held: weights in memory times seconds
    double words = 0, writing = 0;                                                // of stories, and the seconds for them
    int leaves = 0, comes = 0;
    double free = 0;

    double room() const {
        if (samples.empty()) return left;
        size_t i = 1;
        while (i + 1 < samples.size() && samples[i].at < now) i++;
        const Sample &a = samples[i - 1], &b = samples[i];
        const double x = std::min(std::max((now - a.at) / (b.at - a.at), 0.), 1.);
        return 1e6 * ((1 - x) * (a.free + a.engine) + x * (b.free + b.engine));
    }
    // Seconds of a pass on that computer with all weights in memory: 1, 4, 8, 16, 32 and 96 positions behind 4,032 tokens, and a fifth more for the other programs.
    static double computing(double n) {
        const double at[] = {1, 4, 8, 16, 32, 96}, ms[] = {123, 177, 273, 476, 899, 2104};
        int i = 1;
        while (i < 5 && at[i] < n) i++;
        return 1.2e-3 * (ms[i - 1] + (ms[i] - ms[i - 1]) * (n - at[i - 1]) / (at[i] - at[i - 1]));
    }
    // Words of a story that a pass with so many positions brings, sampled at temperature 1, and the best number of positions while the disk needs so many seconds.
    static double story(double disk, double &seconds) {
        const double nodes[] = {1, 2, 3, 4, 5, 7, 9, 15}, words[] = {1.61, 1.98, 2.22, 2.38, 2.51, 2.69, 2.80, 2.95};
        double best = 0, result = 0;
        for (int i = 0; i < 8; i++) {
            const double s = std::max(computing(nodes[i] + 1), disk) + .045;
            if (words[i] / s > best) best = words[i] / s, result = words[i], seconds = s;
        }
        return result;
    }

    // One pass over the weights that reads so many positions, or writes a story if there are none, and what the rule makes of it. idle: seconds before it in which nobody asked.
    void pass(int positions = 0, double idle = 0) {
        const double disk = (weights - home) / 5.2e9, from = now;
        now += idle;
        double s = 0, w = 0, came = 0;
        if (positions) s = std::max(computing(positions), disk); else w = story(disk, s);
        double missing = stays + home + keeps - room() - pushed;
        const double goes = std::min(std::max(missing, 0.), std::min(rests - pushed, .7e9 * s));
        if (missing > 0) pushed += goes, missing -= goes; else pushed -= std::min(pushed, .03e9 * s);
        if (missing > 0) came = std::min(home, 3 * missing);                       // the pass goes round, so what the system takes is needed again soon
        for (Alarm &a : alarms) if (a.passes && a.at <= now) came = std::max(came, std::min(a.bytes, home + stays)), a.passes--;
        const double more = came / 2.2e9;
        now += s + more, back += came, words += w, writing += positions ? 0 : s + more, lost += more, held += home * (s + more);
        free = std::max(room() + pushed - stays - home, 0.);

        system_::Memory m;
        m.taken = level ? 2e9 : came, m.back = (size_t)back, m.free = (size_t)free, m.level = level, m.all = (size_t)all, m.disk = 20e9;
        const Balance::Engine e = {(size_t)(weights - home), (size_t)25e9, 0, false, std::max(0., disk - .9 * s), disk, idle};
        const double step = rule.look(m, e, now);
        if (!step) return;
        const double moves = step > 0 ? std::min(step, weights - home) : -std::min(-step, home);
        home += moves, moves > 0 ? comes++ : leaves++;
        if (moves > 0) now += moves / 2.5e9;                                       // the disk, and the system finds room
        rule.moved((size_t)std::abs(moves), moves > 0, now);
        if (getenv("SAY")) printf("   %6.1f s: %+6.2f GB, now %5.2f of %.2f in memory, free %.2f, pass %.0f ms, came %.2f\n", now, moves / 1e9, home / 1e9, weights / 1e9, free / 1e9, 1e3 * (now - from), came / 1e9);
    }
    void run(double seconds, int positions = 0) { for (const double end = now + seconds; now < end; ) pass(positions); }
};

static void made_up() {
    {
        World w;                                                                   // nothing happens, and there is room for everything
        w.home = 3e9;
        w.run(30);
        printf("room for everything: %.1f of %.1f GB in memory after 30 s\n", w.home / 1e9, w.weights / 1e9);
        assert(w.home > .99 * w.weights && !w.leaves);
        w.alarms = {{w.now + 5, 1, 2e9}, {w.now + 15, 2, 1e9}, {w.now + 40, 1, 3e9}};    // the start of a reply: the drafter and the output matrix were compressed
        w.run(60);
        w.pass(0, 600), w.alarms = {{w.now, 2, 9e9}}, w.run(20);                    // nobody asked for ten minutes, and the system has compressed the whole engine
        assert(!w.leaves);
    }
    for (double less : {1e9, 3e9, 6e9}) {
        World w;                                                                   // another program starts and wants more than there is, for good
        w.home = w.weights, w.run(60);
        w.left = w.stays + w.weights + w.keeps - less;
        const double from = w.now, before = w.lost;
        for (int i = 0; i < 9; i++) w.pass();
        const double soon = w.home, after = w.now - from;
        w.run(600);
        const double fits = w.weights - less;
        printf("%.0f GB too little: %.1f GB in memory after nine passes, %.0f s, %.1f after 10 minutes, where %.1f fit; %d times out, %d times home, %.1f%% of the time lost\n", less / 1e9,
               soon / 1e9, after, w.home / 1e9, fits / 1e9, w.leaves, w.comes, 100 * (w.lost - before) / (w.now - from));
        assert(soon < fits + .3e9 && w.home > fits - 1.2e9 && w.lost - before < .06 * (w.now - from));
        w.left = 20e9, w.run(90);                                                  // it ends. A pass hides a little that comes from the disk
        assert(w.home > .95 * w.weights);
    }
    {
        World w;                                                                   // the system says that it is critical
        w.home = w.weights, w.run(10), w.level = 4, w.run(3);
        printf("critical: %.1f of %.1f GB in memory after 3 s\n", w.home / 1e9, w.weights / 1e9);
        assert(w.home < 1e9);
    }
}

static void recorded(const char *name) {
    std::vector<Sample> samples;
    FILE *f = fopen(name, "r");
    assert(f);
    char line[256];
    for (Sample s; fgets(line, sizeof line, f); ) if (sscanf(line, "%lf %lf %lf %lf %lf", &s.at, &s.free, &s.level, &s.engine, &s.store) == 5) samples.push_back(s);
    fclose(f);
    for (double rests : {0., 2e9, 4e9}) {
        World w;
        w.samples = samples, w.rests = rests, w.now = 13, w.home = 7e9;
        for (double at : {32., 48., 64., 124., 196., 239., 289., 341., 395., 575., 641., 1080.}) w.alarms.push_back({at, 1, 1.5e9});    // where the engine began something else
        double was = 0, held = 0;
        for (const Sample &s : samples) was += s.engine * 1e6 / samples.size();
        printf("recorded, %.0f GB of other programs can leave:\n   seconds   the engine then, GB   with this rule   free   pushed out\n", rests / 1e9);
        double t = 13;
        for (double end = 60; end <= 1160; end += 100) {
            const double b = w.now, h = w.held;
            while (w.now < std::min(end, 1160.)) w.pass(w.now < 47 ? 16 : w.now < 194 ? 0 : w.now < 641 ? 96 : w.now < 1080 ? 0 : 16);
            double engine = 0; int n = 0;
            for (const Sample &s : samples) if (s.at >= t && s.at < end) engine += s.engine / 1e3, n++;
            printf("   %4.0f to %4.0f %12.1f %20.1f %12.1f %8.1f\n", t, end, engine / std::max(n, 1), ((w.held - h) / (w.now - b) + w.stays) / 1e9, w.free / 1e9, w.pushed / 1e9);
            t = end;
        }
        held = w.held / (w.now - 13);
        printf("   on average %.1f GB, then %.1f; %d times out, %d times home, %.1f%% of the time lost; stories at %.1f words a second\n", (held + w.stays) / 1e9, was / 1e9, w.leaves, w.comes,
               100 * w.lost / (w.now - 13), w.words / w.writing);
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, 0, _IOLBF, 0);
    made_up();
    if (argc > 1) recorded(argv[1]);
    printf("everything as it should be\n");
}
