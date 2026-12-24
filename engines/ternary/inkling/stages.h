// Work in stages that wait for no thread.
//
// The threads of a Pool meet at barriers: every part of the work ends when all of them have come. On a computer that does other things too this is dear. A thread
// that another program pushes off its core for some milliseconds holds up all the others, hundreds of times in a pass, and so does one on a slow core of a
// processor with two kinds of them. Here a stage is over when its lots are done. When no lot is left to take and one of those under way has taken too long, a free
// thread does it again. So a lot has two steps: make(c) computes it in memory of the thread's own and changes nothing that others see; keep(c), which is short,
// puts it into its place, and only the first that gets there does this. A thread that comes back late throws its result away, finds that its stages are over, and
// runs on to the one that is open. It gets there because its way does not depend on anything that changes while it sleeps.
#pragma once
#include "common.h"

#ifdef LATE                                                                       // for tests: at every LATEth chance a thread falls asleep, as if another program had pushed it off its core
static void late() { static thread_local unsigned s = (unsigned)(size_t)&s; s = s * 1664525 + 1013904223; if ((s >> 8) % LATE == 0) std::this_thread::sleep_for(std::chrono::microseconds(200)); }
#else
AI void late() {}
#endif
struct Stages {
    enum { MOST = 1024, KINDS = 512 }; typedef uint64_t Stage;                      // lots of a stage, at most; kinds of lots
    struct alignas(64) Own { std::atomic<uint64_t> next{0}; Stage at = 1; double waited = 0; int again = 0; };      // of a thread. next: the stage << 16 | how many lots of its share are taken; at: the stage that it comes to next; how long it has waited, in seconds; how many lots it did again
    alignas(64) std::atomic<Stage> open{1}; alignas(64) std::atomic<int> done{0}; alignas(64) std::atomic<unsigned> pick{0}; Own own[T]; std::atomic<Stage> kept[MOST] = {}; std::atomic<float> length[KINDS] = {};      // open: the stage that is worked on; done: how many of its lots are; kept: the last stage in which this lot was done; length: how long a lot of a kind takes, in seconds
    static constexpr double PATIENCE = 1.2;                                        // how many times the length of a lot a thread waits for others before it does theirs again

    // One stage; all threads call it. kind: lots of the same kind take about as long. last(): once, after all lots and before the next stage.
    template <class Make, class Keep, class Last> void run(int t, int kind, int lots, Make &&make, Keep &&keep, Last &&last) {
        Own &me = own[t]; const Stage s = me.at++; if (open.load(std::memory_order_acquire) != s) return;
        late(); const auto finish = [&](int c) {
            late(); Stage k = kept[c].load(std::memory_order_acquire); if (k >= s || !kept[c].compare_exchange_strong(k, s, std::memory_order_acq_rel)) return; keep(c);
            if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == lots) { done.store(0, std::memory_order_relaxed); last(); open.store(s + 1, std::memory_order_release); }
        };
        const double start = now(); int made = 0;                                  // first its own share of the lots, then those of the others
        for (int k = 0; k < T; k++) {
            const int u = (t + k) % T, a = lots * u / T, count = lots * (u + 1) / T - a; std::atomic<uint64_t> &next = own[u].next;
            for (uint64_t v = next.load(std::memory_order_relaxed);;) {
                const int c = v >> 16 == s ? (int)(v & 65535) : 0; if (v >> 16 > s || c >= count) break;
                if (next.compare_exchange_weak(v, s << 16 | (uint64_t)(c + 1), std::memory_order_relaxed)) make(a + c), finish(a + c), made++, v = next.load(std::memory_order_relaxed);
            }
        }
        const double empty = now(); std::atomic<float> &usual = length[kind]; float l = usual.load(std::memory_order_relaxed);
        if (made) { const float own = (float)((empty - start) / made); l = l > 0 ? std::min(own, 1.05f * l) : own; usual.store(l, std::memory_order_relaxed); }      // that of the fast threads
        for (double from = empty, at = empty;;) {
            for (int i = 0; i < 16; i++) { if (open.load(std::memory_order_acquire) != s) { me.waited += at - empty; return; } _mm_pause(); }
            if ((at = now()) - from < (l > 0 ? PATIENCE * l : 1e-3)) continue;
            int late[64], n = 0; for (int c = 0; c < lots && n < 64; c++) if (kept[c].load(std::memory_order_relaxed) < s) late[n++] = c;      // every thread another one of those
            if (n) { const int c = late[pick.fetch_add(1, std::memory_order_relaxed) % n]; make(c), finish(c), me.again++; } from = at = now();
        }
    }
    template <class Make, class Keep> void run(int t, int kind, int lots, Make &&make, Keep &&keep) { run(t, kind, lots, make, keep, [] {}); }
    template <class F> void once(int t, F &&f) { run(t, 0, 1, [](int) {}, [&](int) { f(); }, [] {}); }      // a part that only one thread does, whichever is there first
    Stage stage(int t) const { return own[t].at - 1; }                             // the one that this thread is in
};
