// What the operating system has counted for this process: seconds on a processor, and on Apple's computers also clock cycles, instructions, the cycles on the fast
// cores and the energy. The time of a pass alone does not tell why it is long: the threads may have had no core, a slow one, or one with a low clock.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#ifdef __APPLE__
#include <libproc.h>
#endif

struct Counters {
    double seconds = 0, cycles = 0, instructions = 0, fast = 0, joules = 0;         // 0: this system does not tell

    static Counters now() {
        Counters c;
        rusage r;
        getrusage(RUSAGE_SELF, &r);
        c.seconds = r.ru_utime.tv_sec + r.ru_stime.tv_sec + 1e-6 * (r.ru_utime.tv_usec + r.ru_stime.tv_usec);
#ifdef __APPLE__
#ifdef RUSAGE_INFO_V6
        c.ask<rusage_info_v6>(RUSAGE_INFO_V6) || c.ask<rusage_info_v4>(RUSAGE_INFO_V4);
#else
        c.ask<rusage_info_v4>(RUSAGE_INFO_V4);
#endif
#endif
        return c;
    }
    // In words, for `threads` threads that were to work for `wall` seconds since `before`.
    std::string since(const Counters &before, double wall, int threads) const {
        char text[200];
        const double on = seconds - before.seconds, n = cycles - before.cycles;
        int at = snprintf(text, sizeof text, "%.0f%% of the time on a core", 100 * on / (wall * threads));
        if (n > 0) at += snprintf(text + at, sizeof text - at, ", %.2f GHz, %.1f instructions a cycle", n / on / 1e9, (instructions - before.instructions) / n);
        if (fast > before.fast) at += snprintf(text + at, sizeof text - at, ", %.0f%% of the cycles on fast cores", 100 * (fast - before.fast) / n);
        if (joules > before.joules) snprintf(text + at, sizeof text - at, ", %.0f W", (joules - before.joules) / wall);
        return text;
    }

private:
#ifdef __APPLE__
    template <class Info> bool ask(int kind) {
        Info x = {};
        if (proc_pid_rusage(getpid(), kind, (rusage_info_t *)&x)) return false;
        cycles = (double)x.ri_cycles, instructions = (double)x.ri_instructions;
        if constexpr (requires { x.ri_pcycles; x.ri_energy_nj; }) fast = (double)x.ri_pcycles, joules = 1e-9 * (double)x.ri_energy_nj;
        return true;
    }
#endif
};
