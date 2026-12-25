// How much of the memory the weights may have while other programs run: the decision alone. give.h asks before every pass and moves the matrices. Nothing here needs an
// engine, so src/test_balance.cpp can play whole runs to it, among them one that was recorded on a Mac.
//
// A matrix that has no room comes from the disk in every pass. While that takes less time than the computing it costs nothing, and beyond that every gigabyte costs 0.15 to 0.2
// seconds a pass. On the other hand a system that takes the weights of a pass and brings them back again and again costs seconds. So the weights keep their memory as long as
// possible, and leave as soon as it is certain that they cannot. What macOS does makes that harder to see than it sounds:
//   - Whatever lies idle for a while is compressed even if there is enough memory: the output matrix and the drafter while a long text is read, all of the engine while nobody
//     asks it anything. That comes back once, within a pass or two, and says nothing about the weights. The same goes for a moment in which another program starts.
//   - What it calls free is mostly file cache, and it keeps about an eighth of all memory for that. Below this it takes some from programs.
//   - It takes what has not been used for longest. The weights are used several times a second, so while the engine works other programs have to give theirs first.
// Until 25 December one bad pass was enough for a gigabyte to leave, and after a few of them the engine waited up to an hour before it took anything back.
#pragma once
#include <algorithm>
#include <cmath>
#include "system.h"

struct Balance {
    enum : size_t { MB = (size_t)1 << 20, GB = (size_t)1 << 30 };
    enum : size_t {
        SOME = 16 * MB, MUCH = 64 * MB, SEVERE = 2 * GB,                          // taken from us; came back in a pass
        MARGIN = 128 * MB,                                                        // given beyond what is missing
        LEAST = 256 * MB, STEP = GB,                                              // leaves at least; comes home at once when nothing is free
        SPARE = 3 * GB / 2,                                                       // stays free at least when matrices come home
        DISK = 10 * GB                                                            // stays free on the disk, which takes the memory of other programs
    };
    enum { CALM = 1, SHORT = 2, CRITICAL = 4 };                                    // what the system says about its memory; 0: it says nothing
    enum { REST = 1, SURE = 3 };                                                  // passes after a change that do not count: they bring back what was still outside; bad ones that prove it
    static constexpr double RATE = .15e9;                                         // bytes a second that come back: less costs no more than a tenth of the time
    static constexpr double SOON = 20;                                            // seconds after a change in which trouble comes from it

    // What the engine knows before a pass.
    struct Engine {
        size_t away;                                                              // bytes of weights that could come home
        size_t limit;                                                             // that may come home, whatever is free
        size_t again;                                                             // that the last pass had to read once more, because the system had taken whole matrices (fading.h)
        bool held;                                                                // the weights are held in memory (gx_hold): the system cannot take them
        double waited, disk;                                                      // seconds since the last pass: for the disk, and those in which it was at work
        double idle;                                                              // seconds in which nobody asked the engine anything
    };

    system_::Memory before;                                                       // at the last pass
    bool first = true;
    int rest = 0, bad = 0;                                                        // bad: grows with every pass that had to bring much back, and shrinks with every other one
    size_t lack = 0;                                                              // the least that came back in one of them
    double step = 0;                                                              // bytes of the last change: came home, or, less than 0, left
    double last = 0, changed = -1e9, looked = 0;                                  // when: seconds. looked: whether matrices should come home
    double waits = 0, works = 0, since = 0;                                       // for the disk; of the disk; and the time in which that was
    double floor = 0;                                                             // free bytes at which the system began to take ours. Forgotten in ten minutes
    double again = 0, patience = 30;                                              // when matrices may come home again though nothing is free, and how long that is after trouble

    // Free bytes that are not for us.
    static double base(const system_::Memory &m) { return std::max((double)SPARE, m.all / 8.); }

    // Would macOS still be well away from critical if one more step were held? To free one byte it moves about 1.7 of other programs into its store, where they take 0.7.
    static bool far_from_critical(const system_::Memory &m) {
        const double open = m.open - 1.7 * STEP, store = m.store + .7 * STEP;
        return !m.open || open > .42 * (open + store);                             // critical: below .34
    }

    // Before every pass; now: seconds. Bytes that should come home, or, less than 0, leave.
    double look(const system_::Memory &m, const Engine &e, double now) {
        const size_t came = (m.taken > SOME ? m.back - before.back : 0) + e.again;
        const double took = now - last - e.idle;
        const bool soon = now - changed < SOON;
        floor = std::max(base(m), base(m) + (floor - base(m)) * std::exp((last - now) / 600));
        before = m, last = now, waits += e.waited, works += e.disk;
        if (first) { first = false, looked = now, clear(now); return 0; }
        if (m.level >= CRITICAL) return now - changed < .5 ? 0 : leave(m, 4. * GB, now);    // whoever holds much now brings the whole computer to a stop
        if (e.idle > 2) rest = std::max(rest, 3);
        if (rest) { bad = 0; if (!--rest) clear(now); return 0; }

        if (came > MUCH && came > RATE * took) lack = bad ? std::min(lack, came) : came, bad += came > SEVERE ? 2 : 1; else if (bad) bad--;
        if (bad >= (m.level == SHORT || soon ? SURE - 1 : (int)SURE)) {
            // Elsewhere the system says how much is missing: what it has put on its disk. macOS compresses what it takes. Weights do not get smaller by that, so it goes on until
            // it comes to memory that does, and has taken much more than anybody needs: a quarter of what came back leaves, and twice as much as the last time if that was not
            // enough. What has just come home leaves again. Of memory that fades it takes as much as it needs.
            const double bytes = e.again ? (double)lack + MARGIN : !m.level ? (double)m.taken + MARGIN : !soon ? lack / 4. : step > 0 ? step : -2 * step;
            return leave(m, m.level ? std::min(std::max(bytes, (double)LEAST), 4. * GB) : bytes, now);
        }

        if (!e.away || bad || now - looked < 2 || (step < 0 && now - changed < 5)) return 0;
        // Does the disk hold the engine up? Where it would, draft trees grow until a pass takes as long as the disk needs, so there is little waiting, but such passes are worse.
        const double all = std::max(now - since, 1e-9);
        const bool late = waits > .01 * all || works > .7 * all;
        looked = now, clear(now);
        if (!late) return 0;
        const double spare = (double)m.free - floor - MARGIN;
        double room = m.level > CALM ? 0 : m.level ? (spare > LEAST ? std::max(spare / 2, 2. * LEAST) : 0) : spare / 2;
        // A calm system has room for one step more: it takes what other programs have not used for long, as it would for any program that is at work. If it takes our memory
        // instead, the matrices leave again, and the next try comes after twice the time.
        if (room < STEP && now >= again && (m.level == CALM || (e.held && m.level == SHORT && m.disk > DISK && far_from_critical(m)))) room = STEP;
        return std::max(0., std::min(room, (double)e.limit));
    }

    // What became of it. bytes: that have moved, 0 if nothing could; now: after the move.
    void moved(size_t bytes, bool home, double now) {
        last = looked = now;
        if (bytes) changed = now, step = home ? (double)bytes : -(double)bytes, rest = REST;
    }

    // Matrices that came home while passes went on are there now.
    void arrived(double now) { looked = now, rest = REST; }

private:
    void clear(double now) { waits = works = 0, since = now; }
    double leave(const system_::Memory &m, double bytes, double now) {
        bad = 0;
        floor = std::min(std::max(floor, (double)m.free + LEAST), base(m) + 6. * GB);
        if (step > 0) patience = now - changed < 3 * SOON ? std::min(2 * patience, 600.) : 30;    // did the last ones that came home bring the trouble?
        again = now + patience;
        return -bytes;
    }
};
