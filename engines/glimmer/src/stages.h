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

#ifdef LATE                                                                       // for tests: at every LATEth chance a thread falls asleep, as if another program had pushed it off its core
static inline void late() {
    static thread_local uint64_t x = (uint64_t)(uintptr_t)&x;
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    if ((x >> 33) % LATE == 0) std::this_thread::sleep_for(std::chrono::microseconds(200));
}
#else
static inline void late() {}
#endif

// T threads. The first OWN of them have a share of every stage; the others help.
template <int T, int OWN = T> struct Stages {
    enum { MOST = 4096, KINDS = 32 };                                              // lots of a stage at most, and kinds of them
    typedef uint64_t Number;                                                      // of a stage
    struct alignas(64) Own { std::atomic<uint64_t> taken{0}; Number at = 1; long again = 0; float pace[KINDS] = {}; };      // of a thread. taken: the stage << 24 | lots of its share taken from the front << 12 | from the back; at: the stage that it comes to next; again: lots done again; pace: seconds that it takes for a lot of a kind
    alignas(64) std::atomic<Number> open{1};                                       // the stage that is being worked on
    alignas(64) std::atomic<int> done{0};                                          // its lots in their places
    alignas(64) std::atomic<uint64_t> helped{0};                                   // the stage << 24 | how many of its lots have been begun again
    Own own[T];
    std::atomic<Number> kept[MOST] = {};                                           // the last stage in which this lot was put into its place
    std::atomic<float> length[KINDS] = {};                                         // seconds that a lot of a kind takes usually

#ifdef TIMED
    struct Spent { double work = 0, again = 0, wait = 0; long stages = 0; } spent[T][KINDS];          // seconds of a thread: with lots, with lots that others had begun, and waiting
#endif

    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void begin(int t, Number first) { own[t].at = first; }
    bool over(int t) const { return open.load(std::memory_order_relaxed) != own[t].at - 1; }          // for make(), if it is long: the others have done without this thread

    // One stage. All threads call it with the same numbers. kind: lots of the same kind take about as long. from: thread u < OWN begins with the lots [from[u], from[u + 1]);
    // without it they have equal shares. last(): once, after all lots and before the next stage. Returns true to the thread that ended the stage.
    template <class Make, class Keep, class Last> bool run(int t, int kind, int lots, const int *from, Make &&make, Keep &&keep, Last &&last) {
        const Number s = own[t].at++;
        if (open.load(std::memory_order_acquire) != s) return false;
        late();
        bool ended = false;
        const auto work = [&](int c) {
#ifdef SLOW                                                                       // for tests: the helpers have cores with a SLOWth of the speed
            const double a = now();
            make(c);
            if (t >= OWN) for (const double b = a + SLOW * (now() - a); now() < b;) _mm_pause();
#else
            make(c);
#endif
            late();
            Number k = kept[c].load(std::memory_order_relaxed);
            if (k >= s || !kept[c].compare_exchange_strong(k, s, std::memory_order_acq_rel)) return;
            keep(c);
            if (done.fetch_add(1, std::memory_order_acq_rel) + 1 < lots) return;
            done.store(0, std::memory_order_relaxed);
            last();
            open.store(s + 1, std::memory_order_release);
            ended = true;
        };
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
        std::atomic<float> &usual = length[kind];
        float l = usual.load(std::memory_order_relaxed), &pace = own[t].pace[kind];
        const auto slow = [&] {                                                   // a helper may have a slow core: would the others have done the rest before it has done one lot more?
            if (t < OWN || pace <= 1.3f * l) return false;
            int n = 0;
            for (int u = 0; u < T; u++) n += left(u);
            return pace > ((n + OWN - 1) / OWN + 1.f / (OWN + 1)) * l;
        };
        const double start = now();
        int made = 0;
        for (int c; !slow() && (c = take(t, true)) >= 0; made++) work(c);
        while (!slow()) {                                                         // then lots of the thread that has the most
            int u = 0, most = 0;
            for (int i = 0; i < T; i++) if (const int n = left(i); n > most) most = n, u = i;
            if (!most) break;
            if (const int c = take(u, false); c >= 0) work(c), made++;
        }
        const double idle = now();
        if (made) {                                                               // the times when nothing disturbs, but those of these days: they may grow by a twentieth at once
            const float mine = (float)((idle - start) / made);
            const auto newer = [&](float x) { return x > 0 ? std::min(mine, 1.05f * x) : mine; };
            l = newer(l), pace = newer(pace);
            usual.store(l, std::memory_order_relaxed);
        } else pace *= .98f;                                                      // a slow helper tries again one day
        const double patience = std::max(1.2 * std::max(l, pace), 20e-6);
#ifdef TIMED
        Spent &x = spent[t][kind];
        double again = 0;
        x.work += idle - start, x.stages++;
        const auto stop = [&] { x.again += again, x.wait += now() - idle - again; };
#else
        const auto stop = [] {};
#endif
        for (;;) {
            for (int i = 0; i < 32; i++) {
                if (open.load(std::memory_order_acquire) != s) return stop(), ended;
                _mm_pause();
            }
            const int turns = (int)((now() - idle) / patience);                    // each missing lot is begun again once for every turn, by one thread
            if (!turns) continue;
            int missing = 0;
            for (int c = 0; c < lots; c++) missing += kept[c].load(std::memory_order_relaxed) < s;
            uint64_t v = helped.load(std::memory_order_relaxed);
            const uint64_t before = v >> 24 == s ? v & 0xffffff : 0;
            if (v >> 24 > s || before >= (uint64_t)missing * turns || !helped.compare_exchange_strong(v, s << 24 | (before + 1), std::memory_order_relaxed)) continue;
            int skip = (int)(before % missing), c = 0;
            for (; c < lots; c++) if (kept[c].load(std::memory_order_relaxed) < s && !skip--) break;
            if (c == lots) continue;
#ifdef TIMED
            const double a = now();
            work(c), own[t].again++, again += now() - a;
#else
            work(c), own[t].again++;
#endif
        }
    }
};
