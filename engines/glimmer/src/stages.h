// Work in stages that wait for no thread.
//
// At a barrier all threads wait for the last one. On a computer that does other things too this is dear: a thread that another program pushes off its core for some
// milliseconds holds up all the others, hundreds of times in a pass, and so does one on a slow core of a processor with two kinds of them. Here a stage is over
// when its lots are done, whoever does them. When no lot is left to take and one of those under way takes too long, a free thread does it again. So a lot has two
// steps: make(c) computes it in memory of the thread's own and changes nothing that others see; keep(c), which is short, puts it into its place, and only the
// first thread that gets there does this. A thread that comes back late throws its result away, finds that its stages are over, and runs on to the one that is
// open. It gets there because its way does not depend on anything that changes while it sleeps. What it reads meanwhile may be of a later stage, so make() must
// not trust it: any number has to be harmless.
//
// The idea and its first form are from engines/ternary/inkling/stages.h.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include "system.h"

#ifdef LATE                                                                       // for tests: at every LATEth chance a thread falls asleep, as if another program had pushed it off its core
static inline void late() {                                                       // at times for so long that the disk has brought other weights meanwhile
    static thread_local uint64_t x = (uint64_t)(uintptr_t)&x;
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    if ((x >> 33) % LATE == 0) std::this_thread::sleep_for(std::chrono::microseconds(x >> 60 ? 200 : 60000));
}
#else
static inline void late() {}
#endif

#ifndef PATIENCE
#define PATIENCE 1.1f
#endif
static float patience = PATIENCE;                                                 // a lot is begun again after so many times the usual length

// T threads. The first OWN of them have a share of every stage; the others help.
template <int T, int OWN = T> struct Stages {
    enum { MOST = 4096, KINDS = 48 };                                              // lots of a stage at most, and kinds of them
    typedef uint64_t Number;                                                      // of a stage
    struct alignas(64) Own { std::atomic<uint64_t> taken{0}; Number at = 1; long again = 0; float pace[KINDS] = {}; };      // of a thread. taken: the stage << 24 | lots of its share taken from the front << 12 | from the back; at: the stage that it comes to next; again: lots done again; pace: seconds that it takes for a lot of a kind
    alignas(64) std::atomic<Number> open{1};                                       // the stage that is being worked on
    alignas(64) std::atomic<int> done{0};                                          // its lots in their places
    alignas(64) std::atomic<Number> resting{0};                                    // the last stage that something slow came after (rest)
    std::atomic<uint32_t> bell{0};                                                // rings when that is over
    Own own[T];
    std::atomic<Number> kept[MOST] = {};                                           // the last stage in which this lot was put into its place
    std::atomic<double> begun[MOST] = {};                                          // when it was begun the last time
    std::atomic<uint64_t> links[MOST] = {};                                        // of a chain: the stage << 24 | lots in their places << 12 | lots begun
    std::atomic<float> length[KINDS] = {};                                         // seconds that a lot of a kind takes usually

#ifdef TIMED
    struct Spent { double work = 0, again = 0, wait = 0; long stages = 0; } spent[T][KINDS];          // seconds of a thread: with lots, with lots that others had begun, and waiting
#endif

    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void begin(int t, Number first) { own[t].at = first; }
    void rest() { resting.store(open.load(std::memory_order_relaxed), std::memory_order_release); }   // for last(), before something slow: the threads that wait for the next stage may sleep
    bool over(int t) const { return open.load(std::memory_order_relaxed) != own[t].at - 1; }          // for make(), if it is long: the others have done without this thread
    bool gone(int t, int c) const {                                                // the same for lot c alone. What make() read from the place of the lot before it in a chain was all right if this is false afterwards
        std::atomic_thread_fence(std::memory_order_acquire);
        return kept[c].load(std::memory_order_relaxed) >= own[t].at - 1;
    }

    // Computes lot c of stage s and puts it into its place, if nobody was faster. put(c): after keep(). True to the thread that ended the stage.
    template <class Make, class Keep, class Put, class Last> bool work(int t, Number s, int c, int lots, Make &make, Keep &keep, Put &&put, Last &last) {
        begun[c].store(now(), std::memory_order_relaxed);
        late();
#ifdef SLOW                                                                       // for tests: the helpers have cores with a SLOWth of the speed
        const double a = now();
        make(c);
        if (t >= OWN) for (const double b = a + SLOW * (now() - a); now() < b;) _mm_pause();
#else
        make(c);
#endif
        late();
        Number k = kept[c].load(std::memory_order_relaxed);
        if (k >= s || !kept[c].compare_exchange_strong(k, s, std::memory_order_acq_rel)) return false;
        keep(c), put(c);
        if (done.fetch_add(1, std::memory_order_acq_rel) + 1 < lots) return false;
        done.store(0, std::memory_order_relaxed);
        last();
        open.store(s + 1, std::memory_order_release);
        if (resting.load(std::memory_order_relaxed) == s) bell.fetch_add(1, std::memory_order_release), system_::wake(bell, T);
        return true;
    }
    // Which lot of stage s has been under way for longer than such lots take? Its thread was pushed off its core, or has a slow one, so the caller, who has nothing else to do, does it again.
    // under_way(c): the first lot from c on that has been begun, or -1. Returns -1 if there is no such lot; `look` is then the time before which there will be none.
    template <class Next> int overdue(Number s, float usual, double &look, Next &&under_way) {
        const double t = now();
        if (t < look) return -1;
        double first = t;
        int which = -1;
        for (int c = 0; (c = under_way(c)) >= 0; c++) {
            const double b = begun[c].load(std::memory_order_relaxed);
            if (b < first && kept[c].load(std::memory_order_relaxed) < s) first = b, which = c;
        }
        look = first + std::max(patience * usual, usual + 20e-6f);
        return which >= 0 && t >= look && begun[which].compare_exchange_strong(first, t, std::memory_order_relaxed) ? which : -1;       // only one thread gets it
    }

    // How long a lot of a kind takes: thread t made some of them in `seconds`. The times when nothing disturbs count, but those of these days: they may grow by a twentieth at once.
    float learn(int kind, int t, int made, double seconds) {
        std::atomic<float> &usual = length[kind];
        float l = usual.load(std::memory_order_relaxed), &pace = own[t].pace[kind];
        if (!made) return pace *= .98f, l;                                        // a slow helper tries again one day
        const float mine = (float)(seconds / made);
        const auto newer = [&](float x) { return x > 0 ? std::min(mine, 1.05f * x) : mine; };
        l = newer(l), pace = newer(pace);
        usual.store(l, std::memory_order_relaxed);
        return l;
    }

    // One stage. All threads call it with the same numbers. kind: lots of the same kind take about as long. from: thread u < OWN begins with the lots [from[u], from[u + 1]);
    // without it they have equal shares. last(): once, after all lots and before the next stage. Returns true to the thread that ended the stage.
    template <class Make, class Keep, class Last> bool run(int t, int kind, int lots, const int *from, Make &&make, Keep &&keep, Last &&last) {
        const Number s = own[t].at++;
        if (open.load(std::memory_order_acquire) != s) return false;
        late();
        bool ended = false;
        const auto done_with = [&](int c) { ended |= work(t, s, c, lots, make, keep, [](int) {}, last); };
        const auto first = [&](int u) { u = std::min(u, (int)OWN); return from ? from[u] : lots * u / OWN; };
        const auto left = [&](int u) {                                            // lots of thread u's share that nobody has taken
            const uint64_t v = own[u].taken.load(std::memory_order_relaxed);
            const int all = first(u + 1) - first(u);
            return v >> 24 == s ? all - (int)(v >> 12 & 4095) - (int)(v & 4095) : v >> 24 < s ? all : 0;
        };
        const auto take = [&](int u, bool front) {                                // one of them, or -1. The thread itself goes on from the front, which keeps its streams of weights unbroken
            std::atomic<uint64_t> &x = own[u].taken;
            const int all = first(u + 1) - first(u);
            for (uint64_t v = x.load(std::memory_order_relaxed);;) {
                if (v >> 24 > s) return -1;
                const int a = v >> 24 == s ? (int)(v >> 12 & 4095) : 0, b = v >> 24 == s ? (int)(v & 4095) : 0;
                if (a + b >= all) return -1;
                if (x.compare_exchange_weak(v, s << 24 | (uint64_t)(a + front) << 12 | (uint64_t)(b + !front), std::memory_order_relaxed)) return first(u) + (front ? a : all - 1 - b);
            }
        };
        float l = length[kind].load(std::memory_order_relaxed), &pace = own[t].pace[kind];
        const auto slow = [&] {                                                   // a helper may have a slow core: would the others have done the rest before it has done one lot more?
            if (t < OWN || pace <= 1.3f * l) return false;
            int n = 0;
            for (int u = 0; u < T; u++) n += left(u);
            return pace > ((n + OWN - 1) / OWN + 1.f / (OWN + 1)) * l;
        };
        const double start = now();
        int made = 0;
        for (int c; !slow() && (c = take(t, true)) >= 0; made++) done_with(c);
        while (!slow()) {                                                         // then lots of the thread that has the most
            int u = 0, most = 0;
            for (int i = 0; i < T; i++) if (const int n = left(i); n > most) most = n, u = i;
            if (!most) break;
            if (const int c = take(u, false); c >= 0) done_with(c), made++;
        }
        const double idle = now();
        l = learn(kind, t, made, idle - start);
#ifdef TIMED
        Spent &x = spent[t][kind];
        double again = 0;
        x.work += idle - start, x.stages++;
        const auto stop = [&] { x.again += again, x.wait += now() - idle - again; };
#else
        const auto stop = [] {};
#endif
        for (double look = 0;;) {
            for (int i = 0; i < 32; i++) {
                if (open.load(std::memory_order_acquire) != s) return stop(), ended;
                _mm_pause();
            }
            if (resting.load(std::memory_order_acquire) == s) {
                const uint32_t n = bell.load(std::memory_order_acquire);
                if (open.load(std::memory_order_acquire) == s) system_::sleep_while(bell, n);
                continue;
            }
            const int c = overdue(s, std::max(l, pace), look, [&](int c) { return c < lots ? c : -1; });
            if (c < 0) continue;
            own[t].again++;
#ifdef TIMED
            const double a = now();
            done_with(c), again += now() - a;
#else
            done_with(c);
#endif
        }
    }

    // A stage whose lots form chains: number i * phases + k is lot k of chain i, and its make() goes on from what keep() did with lot k - 1. A free thread takes the next lot of the chain
    // that is behind the others, of its own if there are several. So all chains stay about as far, and if a thread is pushed off its core, only the lot that it was at has to be done again.
    // Before make() uses what it read from the place of the lot before, it asks gone(): if that is false, nobody has written there meanwhile.
    template <class Make, class Keep, class Last> bool run_chains(int t, int kind, int chains, int phases, Make &&make, Keep &&keep, Last &&last) {
        const Number s = own[t].at++;
        if (open.load(std::memory_order_acquire) != s) return false;
        late();
        const int lots = chains * phases;
        const auto number = [&](int there, int begun) { return s << 24 | (uint64_t)there << 12 | (uint64_t)begun; };
        const auto in_place = [&](int c) { links[c / phases].store(number(c % phases + 1, c % phases + 1), std::memory_order_release); };
        const auto under_way = [&](int c) {
            for (int i = (c + phases - 1) / phases; i < chains; i++)
                if (const uint64_t v = links[i].load(std::memory_order_acquire); v >> 24 == s && (v & 4095) > (v >> 12 & 4095)) return i * phases + (int)(v >> 12 & 4095);
            return -1;
        };
        float l = length[kind].load(std::memory_order_relaxed), &pace = own[t].pace[kind];
        const double start = now();
        double worked = 0, again = 0, look = 0;
        bool ended = false;
        int made = 0, mine = chains * std::min(t, OWN - 1) / OWN;
        while (open.load(std::memory_order_acquire) == s) {
            int next = -1, least = phases;
            uint64_t seen = 0;
            for (int i = 0; i < chains && t < OWN; i++) {                          // helpers with slow cores would hold a chain up
                const int c = (mine + i) % chains;
                const uint64_t v = links[c].load(std::memory_order_acquire);
                const int there = v >> 24 == s ? (int)(v >> 12 & 4095) : 0, begun = v >> 24 == s ? (int)(v & 4095) : 0;
                if (there == begun && begun < least) least = begun, next = c, seen = v;
            }
            const double a = now();
            if (next >= 0) {
                if (seen >> 24 > s || !links[next].compare_exchange_strong(seen, number(least, least + 1), std::memory_order_acq_rel)) continue;
                ended |= work(t, s, next * phases + least, lots, make, keep, in_place, last);
                mine = next, made++, worked += now() - a;
            } else if (const int c = overdue(s, std::max(l, pace), look, under_way); c >= 0) {
                own[t].again++;
                ended |= work(t, s, c, lots, make, keep, in_place, last);
                mine = c / phases, again += now() - a;
            } else for (int i = 0; i < 16 && open.load(std::memory_order_acquire) == s; i++) _mm_pause();
        }
        learn(kind, t, made, worked);
#ifdef TIMED
        Spent &x = spent[t][kind];
        x.work += worked, x.again += again, x.wait += now() - start - worked - again, x.stages++;
#else
        (void)start, (void)again;
#endif
        return ended;
    }
};
