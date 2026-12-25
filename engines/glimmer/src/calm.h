// Barriers or stages? Included by engine.cpp. With AMX a pass can go either way with the same numbers. When nothing else runs, barriers are 2% to 6% faster for 8 and more
// positions. But beside a busy program all threads wait again and again for one that has been pushed off its core, for milliseconds each time, and a pass takes up to several
// times as long. So the engine watches how much of the time its threads really were on the cores. While they wait at a barrier they look out for the others and use their core,
// so threads that nobody disturbs have all of the time, and one busy program beside four threads takes an eighth of it.
#pragma once
#include <time.h>
#include <algorithm>
struct Calm {
    enum { STAY = 12, MOST = 200 };                                                // so many quiet spans in a row bring the barriers back, more of them if that was too early
    static constexpr double SPAN = .2, LOW = .94, HIGH = .97;                      // seconds of passes that are judged together; the share of a disturbed span, and of a quiet one
    bool away = false; int quiet = 0, stay = STAY; long since = 0; double start = 0, before = 0, wall = 0, cpu = 0, share = 1;      // away: in stages now
    static double used() { timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
    void begin(double now) { start = now, before = used(); }
    void end(double now, int threads) {
        wall += now - start, cpu += used() - before; if (wall < SPAN) return;
        share = cpu / (wall * threads), wall = cpu = 0, since++;
        if (away) { if ((quiet = share > HIGH ? quiet + 1 : 0) < stay) return; }
        else { if (share >= LOW) return; stay = since < 4 * stay ? std::min(2 * stay, (int)MOST) : (int)STAY; }
        away = !away, quiet = 0, since = 0;
    }
};
