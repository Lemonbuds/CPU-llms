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
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/statvfs.h>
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
#include <mach/mach.h>
#include <mach/vm_purgable.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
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
inline void hurry() {}
inline int group_of_cores() { return 0; }
inline void stay_on(int processor) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(processor, &s); sched_setaffinity(0, sizeof s, &s); }
inline void help_on(int processor) { stay_on(processor); }
inline void large_pages(void *p, size_t n) { madvise(p, n, MADV_HUGEPAGE); }
// Memory for n bytes, zeroed, in a region of its own: large pages where the system has them, and each one is taken when it is first touched. unmap(p, n) gives all of it
// back if n is the same; release(p, n) does so too, but the addresses stay and read as zeros.
enum { WHOLE_REGIONS = 0 };                                                       // 1: memory comes free only if nothing is left of the region that it belongs to
enum : size_t { LARGE = 2u << 20 };
inline void *region(size_t n) {
    n = (n + LARGE - 1) & ~(LARGE - 1);
    char *const p = (char *)mmap(0, n + LARGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return 0;
    char *const q = (char *)(((uintptr_t)p + LARGE - 1) & ~(uintptr_t)(LARGE - 1));
    if (q > p) munmap(p, q - p);
    if (q < p + LARGE) munmap(q + n, p + LARGE - q);
    large_pages(q, n);
    return q;
}
inline void unmap(void *p, size_t n) { munmap(p, (n + LARGE - 1) & ~(LARGE - 1)); }
inline void release(void *p, size_t n) { madvise(p, n, MADV_DONTNEED); }          // here any whole pages can go
inline int open_direct(const char *path) { return open(path, O_RDONLY | O_DIRECT); }          // the page cache does not keep what is read
inline void forget(int fd, size_t at, size_t n) { posix_fadvise(fd, at, n, POSIX_FADV_DONTNEED); }
inline void to_disk(int fd) { fdatasync(fd); }
// Requests to the disk that run while the thread asks for more. arrived(request, bytes that came or an error): is called for each one before answers() tells of it.
typedef std::function<void(const iocb &, long long)> Arrived;
struct Requests {
    aio_context_t aio = 0;
    bool works;
    Arrived arrived;
    Requests(int depth, Arrived arrived) : works(!syscall(SYS_io_setup, depth, &aio)), arrived(std::move(arrived)) {}
    bool ask(iocb *c) { return works && syscall(SYS_io_submit, aio, 1, &c) == 1; }                // false: not asked for
    int answers(io_event *e, int most) {                                          // waits for one at least
        const int n = syscall(SYS_io_getevents, aio, 1, most, e, 0);
        for (int i = 0; i < n; i++) arrived(*(const iocb *)(uintptr_t)e[i].obj, e[i].res);
        return n;
    }
};
#else
template <class X> inline void sleep_while(std::atomic<X> &a, X seen) { a.wait(seen, std::memory_order_acquire); }
template <class X> inline void wake(std::atomic<X> &a, int) { a.notify_all(); }
inline std::vector<int> processors() { std::vector<int> r(std::max(1u, std::thread::hardware_concurrency())); for (size_t i = 0; i < r.size(); i++) r[i] = (int)i; return r; }
inline void hurry() {                                                             // this thread goes before those of programs that nobody waits for, and on the fast cores
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}
inline void stay_on(int) { hurry(); }
inline void help_on(int) {                                                        // for a thread that only helps: behind the programs that somebody waits for, and so mostly on the slow cores
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
}
inline int group_of_cores() {                                                     // the one that this thread runs in now: its cores share a matrix unit. The slow cores come first
#ifdef __APPLE__
    const auto number = [](const char *name) { int x = 0; size_t n = sizeof x; return sysctlbyname(name, &x, &n, 0, 0) ? 0 : x; };
    static const int slow = number("hw.perflevel1.physicalcpu"), each = std::max(1, number("hw.perflevel0.cpusperl2"));
    size_t at = 0;
    if (!pthread_cpu_number_np(&at) && (int)at >= slow) return 1 + ((int)at - slow) / each;
#endif
    return 0;
}
inline void large_pages(void *, size_t) {}
// macOS keeps the pages of a region together until nothing of it is left. If a part of it is unmapped, or replaced by new pages, the program does not have the old ones any
// more, but the system does not get them either: it compresses them like any others that nobody uses (bench/giving_back.cpp). So whatever is to come free on its own needs a
// region of its own, and release() has to be asked for the whole of it.
enum { WHOLE_REGIONS = 1 };
inline size_t whole(size_t n) { const size_t page = getpagesize(); return (n + page - 1) & ~(page - 1); }
inline void *map(void *at, size_t n) { void *const p = mmap(at, whole(n), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE | (at ? MAP_FIXED : 0), -1, 0); return p == MAP_FAILED ? 0 : p; }
inline void *region(size_t n) { return map(0, n); }
inline void unmap(void *p, size_t n) { munmap(p, whole(n)); }
inline void release(void *p, size_t n) { map(p, n); }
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
// The threads are in a hurry like those that compute. Otherwise they get what is left of the cores, and a disk that has nothing to do waits for them.
typedef std::function<void(const iocb &, long long)> Arrived;
class Requests {
    std::mutex lock;
    std::condition_variable work, done;
    std::deque<iocb *> asked;
    std::deque<io_event> answered;
    Arrived arrived;

    void read() {
        hurry();
        for (std::unique_lock<std::mutex> held(lock);;) {
            work.wait(held, [&] { return !asked.empty(); });
            iocb *const c = asked.front();
            asked.pop_front(), held.unlock();
            const ssize_t got = pread(c->aio_fildes, (void *)(uintptr_t)c->aio_buf, c->aio_nbytes, (off_t)c->aio_offset);
            arrived(*c, got);
            held.lock(), answered.push_back({c->aio_data, (uint64_t)(uintptr_t)c, got, 0});
            done.notify_one();
        }
    }

public:
    Requests(int depth, Arrived arrived) : arrived(std::move(arrived)) { for (int i = 0; i < depth; i++) std::thread([this] { read(); }).detach(); }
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
// What the system has done with the memory of this process: bytes that are compressed or on the disk now, bytes that came back from there since the start (any that
// a thread had to wait for), and bytes that it could still give without taking them from a program. level: 1 if it is calm, so that it would take what other programs
// have not used for long, 2 if it is short of memory, 4 if that is critical; 0: it does not say. disk: free bytes of the disk that takes the memory of programs when there
// is no room for it. all: bytes of the computer. store: bytes that hold compressed memory, and open: what programs and file cache have as it is, but for what must
// not be moved; macOS calls its memory short when the store is larger than the rest, and critical when it is almost twice as large. Only macOS says all this.
struct Memory { size_t taken = 0, back = 0, free = 0; int level = 0; size_t disk = 0, all = 0, open = 0, store = 0; };
inline Memory memory() {
    Memory m;
    rusage u;
    getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
    static const host_t host = mach_host_self();
    task_vm_info_data_t t;
    vm_statistics64_data_t v;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    m.back = (size_t)(u.ru_minflt + u.ru_majflt) * getpagesize();                 // what comes back from the compressor is a minor fault, but so is every new page
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&t, &n) == KERN_SUCCESS) {
        m.taken = t.compressed;
#ifdef TASK_VM_INFO_REV5_COUNT
        if (n >= TASK_VM_INFO_REV5_COUNT) m.back = (size_t)(uint32_t)t.decompressions * getpagesize();      // systems since 2019 count just those
#endif
    }
    n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&v, &n) == KERN_SUCCESS) {
        const size_t page = getpagesize();
        m.free = ((size_t)v.free_count + v.external_page_count + v.purgeable_count) * page;
        m.open = ((size_t)v.active_count + v.inactive_count + v.free_count) * page, m.store = (size_t)v.compressor_page_count * page;
    }
    size_t size = sizeof m.level;
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &m.level, &size, 0, 0)) m.level = 0;
    size = sizeof m.all;
    if (sysctlbyname("hw.memsize", &m.all, &size, 0, 0)) m.all = 0;
    struct statvfs disk;
    if (!statvfs("/", &disk)) m.disk = (size_t)disk.f_bavail * disk.f_frsize;
#elif defined __linux__
    const auto number = [](const char *path, const char *name) {                   // a line of a table in /proc, in KB
        size_t x = 0;
        char line[256];
        if (FILE *f = fopen(path, "r")) { while (fgets(line, sizeof line, f)) if (sscanf(line, name, &x) == 1) break; fclose(f); }
        return x << 10;
    };
    m.taken = number("/proc/self/status", "VmSwap: %zu"), m.back = (size_t)u.ru_majflt * getpagesize();
    if (m.taken) m.free = 0; else m.free = number("/proc/meminfo", "MemAvailable: %zu");
#endif
    return m;
}
// Memory that the system may take back at any time, a whole piece at once, without writing it anywhere (macOS calls it purgeable). For what can be made again, such as
// weights, which are on the disk. fading(n): a piece, zeroed and safe. may_take(p): from now on it may go. Of several pieces the one that was let go last goes first: for a
// program that goes around all of them again and again that is the one it needs last. keep(p): it may not go any more; false if it is gone, then it reads as zeros. drop(p):
// it goes now. gone(p): is it? A piece is named by its first byte. -DFADING=N, for tests: every Nth piece that may go does, at once, 0 for none. takes() is that number. Systems
// without such memory have a pretended one then, and the place of what is gone holds rubbish.
#ifdef FADING
inline std::atomic<uint32_t> &takes() { static std::atomic<uint32_t> n{FADING}; return n; }
inline bool goes_at_once() { static std::atomic<uint32_t> turn{0}; const uint32_t n = takes().load(std::memory_order_relaxed); return n && (turn.fetch_add(1) * 2654435769u >> 16) % n == 0; }
#else
inline bool goes_at_once() { return false; }
#endif
#ifdef __APPLE__
enum { FADES = 1 };
inline int purgeable(void *p, vm_purgable_t what, int state) { return vm_purgable_control(mach_task_self(), (vm_address_t)p, what, &state) == KERN_SUCCESS ? state & VM_PURGABLE_STATE_MASK : -1; }
inline void *fading(size_t n) { vm_address_t p = 0; return vm_allocate(mach_task_self(), &p, n, VM_FLAGS_ANYWHERE | VM_FLAGS_PURGABLE) == KERN_SUCCESS ? (void *)p : 0; }
inline void may_take(void *p) { purgeable(p, VM_PURGABLE_SET_STATE, goes_at_once() ? VM_PURGABLE_EMPTY : VM_PURGABLE_VOLATILE | VM_PURGABLE_BEHAVIOR_LIFO | VM_VOLATILE_GROUP_0); }
inline bool keep(void *p) { const int before = purgeable(p, VM_PURGABLE_SET_STATE, VM_PURGABLE_NONVOLATILE); return before == VM_PURGABLE_NONVOLATILE || before == VM_PURGABLE_VOLATILE; }
inline void drop(void *p) { purgeable(p, VM_PURGABLE_SET_STATE, VM_PURGABLE_EMPTY); }
inline bool gone(void *p) { return purgeable(p, VM_PURGABLE_GET_STATE, 0) == VM_PURGABLE_EMPTY; }
#elif defined FADING
enum { FADES = 1 };
struct Piece { size_t n; bool gone; };
inline std::mutex &pieces_lock() { static std::mutex x; return x; }
inline Piece &piece(void *p, size_t n = 0) { static std::map<void *, Piece> all; auto i = all.find(p); return i != all.end() ? i->second : all[p] = {n, false}; }
inline void drop(void *p) {
    std::lock_guard<std::mutex> held(pieces_lock());
    Piece &x = piece(p);
    for (size_t i = 0; i < x.n; i++) ((uint8_t *)p)[i] = (uint8_t)(i * 167 >> 3);
    x.gone = true;
}
inline void *fading(size_t n) { std::lock_guard<std::mutex> held(pieces_lock()); void *const p = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0); return p == MAP_FAILED ? 0 : (piece(p, n), p); }
inline void may_take(void *p) { if (goes_at_once()) drop(p); }
inline bool keep(void *p) { std::lock_guard<std::mutex> held(pieces_lock()); Piece &x = piece(p); const bool there = !x.gone; x.gone = false; return there; }
inline bool gone(void *p) { std::lock_guard<std::mutex> held(pieces_lock()); return piece(p).gone; }
#else
enum { FADES = 0 };
inline void *fading(size_t) { return 0; }
inline void may_take(void *) {}
inline bool keep(void *) { return true; }
inline void drop(void *) {}
inline bool gone(void *) { return false; }
#endif
// All pages with some of these bytes stay in memory whatever other programs need, or no longer. False if the system does not allow so much.
inline bool hold(const void *p, size_t n, bool on) {
    const uintptr_t page = getpagesize(), a = (uintptr_t)p & ~(page - 1), b = ((uintptr_t)p + n + page - 1) & ~(page - 1);
    return !n || !(on ? mlock((void *)a, b - a) : munlock((void *)a, b - a));
}
}
#if !ON_LINUX
using system_::iocb; using system_::io_event; using system_::IOCB_CMD_PREAD;
#endif
