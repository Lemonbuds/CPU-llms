// What the engine asks of the operating system: threads that sleep and wake, the processors, large pages, and files that leave no second copy in memory.
// Linux, and any other Unix (macOS) by plainer means: there a thread sleeps on a C++20 atomic (compile with -std=c++20), nothing binds it to a processor, and
// a few threads read the matrices that memory has no room for. -DPLAIN_SYSTEM takes these means on Linux too, for tests.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
#if defined __linux__ && !defined PLAIN_SYSTEM
#define ON_LINUX 1
#include <linux/aio_abi.h>
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#else
#define ON_LINUX 0
#endif
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

namespace system_ {
#if ON_LINUX
template <class X> inline void sleep_while(std::atomic<X> &a, X seen) { syscall(SYS_futex, &a, FUTEX_WAIT_PRIVATE, seen, 0, 0, 0); }      // returns at once if a is not `seen`
template <class X> inline void wake(std::atomic<X> &a, int threads) { syscall(SYS_futex, &a, FUTEX_WAKE_PRIVATE, threads, 0, 0, 0); }
// The processors that this process may use: one of every core first, because two threads of a core share what limits them.
inline std::vector<int> processors() {
    std::vector<std::array<int, 3>> all; cpu_set_t s; CPU_ZERO(&s); sched_getaffinity(0, sizeof s, &s);
    for (int c = 0; c < CPU_SETSIZE; c++) if (CPU_ISSET(c, &s)) {
        int core = c, before = 0; const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
        if (FILE *f = fopen(path.c_str(), "r")) { if (fscanf(f, "%d", &core) != 1) core = c; fclose(f); }
        for (auto &x : all) before += x[2] == core;
        all.push_back({before, c, core});
    }
    std::sort(all.begin(), all.end()); std::vector<int> r; for (auto &x : all) r.push_back(x[1]); return r;
}
inline void stay_on(int processor) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(processor, &s); sched_setaffinity(0, sizeof s, &s); }
inline void large_pages(void *p, size_t n) { madvise(p, n, MADV_HUGEPAGE); }
inline int open_direct(const char *path) { return open(path, O_RDONLY | O_DIRECT); }          // the page cache does not keep what is read
inline void forget(int fd, size_t at, size_t n) { posix_fadvise(fd, at, n, POSIX_FADV_DONTNEED); }
inline void to_disk(int fd) { fdatasync(fd); }
// Requests to the disk that run while the thread asks for more.
struct Requests {
    aio_context_t aio = 0; bool works; explicit Requests(int depth) { works = !syscall(SYS_io_setup, depth, &aio); }
    bool ask(iocb *c) { return works && syscall(SYS_io_submit, aio, 1, &c) == 1; }                // false: not asked for
    int answers(io_event *e, int most) { return syscall(SYS_io_getevents, aio, 1, most, e, 0); }     // waits for one at least
};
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
inline int open_direct(const char *path) {
    const int fd = open(path, O_RDONLY);
#ifdef F_NOCACHE
    if (fd >= 0) fcntl(fd, F_NOCACHE, 1);
#endif
    return fd;
}
inline void forget(int, size_t, size_t) {}
inline void to_disk(int fd) { fsync(fd); }
struct iocb { uint64_t aio_data; int aio_lio_opcode, aio_fildes; uint64_t aio_buf, aio_nbytes; int64_t aio_offset; };
struct io_event { uint64_t data, obj; int64_t res, res2; };
enum { IOCB_CMD_PREAD };
// The same with threads that read one request each: a disk of flash memory gives one reader only a part of what it can deliver. It lives as long as the process.
class Requests {
    std::mutex lock;
    std::condition_variable work, done;
    std::deque<iocb *> asked;
    std::deque<io_event> answered;

    void read() {
        for (std::unique_lock<std::mutex> held(lock);;) {
            work.wait(held, [&] { return !asked.empty(); });
            iocb *const c = asked.front();
            asked.pop_front(), held.unlock();
            const ssize_t got = pread(c->aio_fildes, (void *)(uintptr_t)c->aio_buf, c->aio_nbytes, (off_t)c->aio_offset);
            held.lock(), answered.push_back({c->aio_data, (uint64_t)(uintptr_t)c, got, 0});
            done.notify_one();
        }
    }

public:
    explicit Requests(int depth) { for (int i = 0; i < std::min(depth, 8); i++) std::thread([this] { read(); }).detach(); }
    bool ask(iocb *c) {
        { std::lock_guard<std::mutex> held(lock); asked.push_back(c); }
        work.notify_one();
        return true;
    }
    int answers(io_event *e, int most) {                                          // waits for one at least
        std::unique_lock<std::mutex> held(lock);
        done.wait(held, [&] { return !answered.empty(); });
        int n = 0;
        for (; n < most && !answered.empty(); answered.pop_front()) e[n++] = answered.front();
        return n;
    }
};
#endif
}
#if !ON_LINUX
using system_::iocb; using system_::io_event; using system_::IOCB_CMD_PREAD;
#endif
