// What the engines ask of the operating system: threads that sleep and wake, the processors, large pages. Linux, and any other Unix (macOS) by plainer means:
// there a thread sleeps on a C++20 atomic (compile with -std=c++20) and nothing binds it to a processor. -DPLAIN_SYSTEM takes these means on Linux too, for
// tests. From the engine for Glimmer (../../glimmer/src/system.h).
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
#if defined __linux__ && !defined PLAIN_SYSTEM
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#elif defined __APPLE__
#include <pthread/qos.h>
#endif

namespace system_ {
#if defined __linux__ && !defined PLAIN_SYSTEM
template <class X> inline void sleep_while(std::atomic<X> &a, X seen) { syscall(SYS_futex, &a, FUTEX_WAIT_PRIVATE, seen, 0, 0, 0); }      // returns at once if a is not `seen`
template <class X> inline void wake(std::atomic<X> &a, int threads) { syscall(SYS_futex, &a, FUTEX_WAKE_PRIVATE, threads, 0, 0, 0); }
// The processors that this process may use: one of every core first, because two threads of a core share what limits them.
inline std::vector<int> processors() {
    std::vector<std::array<int, 3>> all; cpu_set_t s; CPU_ZERO(&s); sched_getaffinity(0, sizeof s, &s);
    for (int c = 0; c < CPU_SETSIZE; c++) if (CPU_ISSET(c, &s)) {
        int core = c, before = 0; const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
        if (FILE *f = fopen(path.c_str(), "r")) { if (fscanf(f, "%d", &core) != 1) core = c; fclose(f); } for (auto &x : all) before += x[2] == core; all.push_back({before, c, core});
    }
    std::sort(all.begin(), all.end()); std::vector<int> r; for (auto &x : all) r.push_back(x[1]); return r;
}
inline void stay_on(int processor) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(processor, &s); sched_setaffinity(0, sizeof s, &s); }
inline void large_pages(void *p, size_t n) { madvise(p, n, MADV_HUGEPAGE); }
inline void forget(int file) { posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED); }   // what was read from it need not stay in memory
#else
template <class X> inline void sleep_while(std::atomic<X> &a, X seen) { a.wait(seen, std::memory_order_acquire); }
template <class X> inline void wake(std::atomic<X> &a, int) { a.notify_all(); }
inline std::vector<int> processors() { std::vector<int> r(std::max(1u, std::thread::hardware_concurrency())); for (size_t i = 0; i < r.size(); i++) r[i] = (int)i; return r; }
inline void stay_on(int) {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);                 // on the fast cores
#endif
}
inline void large_pages(void *, size_t) {}
inline void forget(int file) {
#ifdef F_NOCACHE
    fcntl(file, F_NOCACHE, 1);
#endif
}
#endif
}
