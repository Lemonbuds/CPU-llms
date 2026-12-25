// Weights that memory has no room for: matrices that every pass reads from the disk again. Included by engine.cpp.
//
// All passes use them in the same order, so a reader goes around their list for ever and fills a few slots in turn: while a pass works on one matrix, the next ones
// arrive. The disk has to deliver all of them once per pass. If they are many it is the disk that a pass waits for, most of its time. Then everything counts that
// keeps the disk from being busy: the reader asks for small pieces and has many of them under way, and threads that wait for a matrix do not look out for it all the
// time but sleep, so that the threads that read find a free core (bench/disk_speed.cpp).
#pragma once
#include "codes.h"
#include "system.h"
#include <chrono>
#include <cstdlib>

struct Stream {
    enum { SLOTS = 4, MOST = 32 };                                                // MOST: requests under way
    struct Item { int fd; size_t at, n; uint8_t *to; size_t turned; };            // file, offset, bytes, slot; all in whole pages. turned: bytes for turn_over() in codes.h
    std::vector<Item> items;
    size_t piece = ON_LINUX ? 512 << 10 : 1 << 20;                                // bytes of a request
    int depth = ON_LINUX ? 16 : 8;                                                // requests under way at a time. A virtual disk gives a quarter more than for one large read after the other, the
                                                                                  // SSD of an M1 Max half as much again; there larger requests or more of them give nothing more
    alignas(64) std::atomic<uint32_t> ready{0};                                   // matrices since the start that are there
    alignas(64) std::atomic<uint32_t> used{0};                                    // and those that a pass has done with

    void start() {
        if (!disk) disk = new system_::Requests(depth, [this](const iocb &c, long long got) { arrived(c, got); });
        ready = used = 0;
        reader = std::thread([this] { work(); });
    }
    void stop() {                                                                 // between two passes
        if (!reader.joinable()) return;
        stopping = true, done(), reader.join(), stopping = false;
    }
    // n: how many matrices a step takes at once, no more than there are slots
    bool there(int n = 1) const { return ready.load(std::memory_order_acquire) - used.load(std::memory_order_relaxed) >= (uint32_t)n; }      // the next ones
    bool soon(int n = 1) const {                                                  // are they there now, or in a moment that is too short for sleep?
        for (const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(50); !there(n); _mm_pause()) if (std::chrono::steady_clock::now() > end) return false;
        return true;
    }
    void wait(int n = 1) {                                                        // until they are there
        if (soon(n)) return;
        for (uint32_t seen; seen = ready.load(std::memory_order_acquire), !there(n);) system_::sleep_while(ready, seen);
    }
    void done(int n = 1) { used.fetch_add(n, std::memory_order_release), system_::wake(used, 1); }

private:
    std::thread reader;
    std::atomic<bool> stopping{false};
    system_::Requests *disk = 0;                                                  // it stays when the reader stops
    const Item *in[SLOTS];                                                        // what the slots are being filled with

    // What is left of a request after p bytes. A file may end inside its last page.
    static void read(const iocb &c, size_t p) {
        while (p + 4095 < c.aio_nbytes) {
            const ssize_t got = pread(c.aio_fildes, (char *)(uintptr_t)c.aio_buf + p, c.aio_nbytes - p, c.aio_offset + p);
            if (got <= 0) fprintf(stderr, "engine: cannot read the weights\n"), exit(1);
            p += got;
        }
    }
    void arrived(const iocb &c, long long got) {                                  // a piece, or a part of it. Where threads read, each does this for its own
        if (got != (long long)c.aio_nbytes) read(c, got > 0 ? got : 0);
        const Item &i = *in[c.aio_data];
        uint8_t *const to = (uint8_t *)(uintptr_t)c.aio_buf;
        const size_t p = to - i.to;
        if (p < i.turned) turn_over(to, std::min((size_t)c.aio_nbytes, i.turned - p));
    }
    void work() {
        system_::hurry();
        iocb asked[MOST];
        int idle[MOST], free = depth;                                             // requests that are not under way
        for (int i = 0; i < depth; i++) idle[i] = i;
        uint32_t next = 0, whole = 0;                                             // the first item with pieces that have not been asked for, from piece p on; those before `whole` are there
        size_t p = 0;
        int missing[SLOTS] = {};                                                  // pieces of a slot that are under way
        const auto publish = [&] {
            const uint32_t before = whole;
            while (whole != next && !missing[whole % SLOTS]) whole++;
            if (whole != before) ready.store(whole, std::memory_order_release), system_::wake(ready, 1);
        };
        for (;;) {
            const uint32_t u = used.load(std::memory_order_acquire);
            const bool last = stopping.load(std::memory_order_relaxed);
            if (last && free == depth) return;
            while (!last && free && next - u < SLOTS) {
                const Item &i = items[next % items.size()];
                const int slot = next % SLOTS;
                iocb &c = asked[idle[--free]];
                memset(&c, 0, sizeof c);
                c.aio_data = slot, c.aio_lio_opcode = IOCB_CMD_PREAD, c.aio_fildes = i.fd;
                c.aio_buf = (uintptr_t)(i.to + p), c.aio_nbytes = std::min(piece, i.n - p), c.aio_offset = i.at + p;
                in[slot] = &i;
                if ((p += c.aio_nbytes) == i.n) next++, p = 0;
                if (disk->ask(&c)) missing[slot]++; else arrived(c, 0), idle[free++] = (int)(&c - asked), publish();
            }
            if (free == depth) { system_::sleep_while(used, u); continue; }
            io_event e[MOST];
            const int n = disk->answers(e, depth);
            for (int i = 0; i < n; i++) {
                const iocb &c = *(const iocb *)(uintptr_t)e[i].obj;
                missing[c.aio_data]--, idle[free++] = (int)(&c - asked);
            }
            publish();
        }
    }
};
