// Weights that the system may take back whenever another program needs memory. Included by engine.cpp.
//
// Weights are on the disk already. A system that is short of memory does not know that: it compresses them, which makes nothing of them smaller, writes them to its own
// file on the disk, and reads them again in the next pass. macOS has memory for things that can be made again (system.h, fading()): it takes a whole piece at once, and
// that costs nothing. So a matrix is safe only while a pass is near its layer. In between, and as long as nobody asks the model anything, it may go. A pass makes sure of
// the matrices of a layer when it is still two layers away, and reads again from the disk what is gone. If the same happens in the next pass too, as much leaves the
// memory for longer (give.h), because the reader is ahead of the pass and this is not.
//
// Of the matrices that may go the system is asked to take the one first that was let go last. That is the one that the pass needs last. If a gigabyte is missing, one
// gigabyte has to come again in every pass then; in any other order it would be more, and in the opposite one everything.
//
// Only passes without barriers go layer by layer. Everything else makes all layers safe first.
#pragma once
#include "stages.h"

struct Fading {
    enum { AHEAD = 2 };                                                           // layers
    enum Phase : uint32_t { MAY_GO, BUSY, SAFE };                                 // the low two bits of a layer's state. Above them the number of the last pass that it was safe for
    Engine &e;
    std::vector<std::vector<Stored *>> of;                                        // the matrices at home of each layer
    std::unique_ptr<std::atomic<uint32_t>[]> state;
    std::atomic<uint64_t> again{0}, told{0};                                      // bytes that had to be read again, for give.h and for gx_again
    uint32_t pass = 0;                                                            // the number of the last pass. The thread that owns the engine counts

    static bool any(const Engine &e) { return std::any_of(e.stored.begin(), e.stored.end(), [](const Stored &x) { return x.fades; }); }
    explicit Fading(Engine &e) : e(e), state(new std::atomic<uint32_t>[e.layers]) {
        for (int l = 0; l < e.layers; l++) state[l] = SAFE;
        list();
    }
    void list() {                                                                 // after matrices have left or come home, between two passes
        of.assign(e.layers, {});
        for (Stored &x : e.stored) if (x.fades && !x.streamed) of[atoi(x.name.c_str() + 1)].push_back(&x);
    }
    size_t may_go() const {                                                       // bytes, between two passes
        size_t sum = 0;
        for (int l = 0; l < e.layers; l++) if ((state[l].load(std::memory_order_acquire) & 3) == MAY_GO) for (const Stored *x : of[l]) sum += Engine::pages(x->held());
        return sum;
    }

    // Whoever comes first does it, the others wait. n: the number of a pass. For one that is over nothing happens, so a thread that comes late does no harm.
    bool safe(int l, uint32_t n) const { const uint32_t s = state[l].load(std::memory_order_acquire); return (s & 3) == SAFE && s >> 2 >= n; }
    void make_safe(int l, uint32_t n) {
        for (uint32_t s = state[l].load(std::memory_order_acquire); !((s & 3) == SAFE && s >> 2 >= n); s = state[l].load(std::memory_order_acquire)) {
            if (s >> 2 > n) return;                                                // that pass is over
            if ((s & 3) == BUSY) { system_::sleep_while(state[l], s); continue; }
            late();
            if (!state[l].compare_exchange_strong(s, n << 2 | BUSY, std::memory_order_acq_rel)) continue;
            if ((s & 3) == MAY_GO) for (Stored *x : of[l]) if (!system_::keep(x->home)) {
                e.fill(*x);
                again.fetch_add(Engine::pages(x->held()), std::memory_order_relaxed), told.fetch_add(Engine::pages(x->held()), std::memory_order_relaxed);
            }
            state[l].store(n << 2 | SAFE, std::memory_order_release), system_::wake(state[l], ALL);
        }
    }
    void let_go(int l, uint32_t n) {
        uint32_t s = n << 2 | SAFE;
        late();
        if (e.hold != Engine::LOOSE || !state[l].compare_exchange_strong(s, n << 2 | BUSY, std::memory_order_acq_rel)) return;
        for (Stored *x : of[l]) system_::may_take(x->home);
        state[l].store(n << 2 | MAY_GO, std::memory_order_release), system_::wake(state[l], ALL);
    }

    // The first matrices of layer l have done their work in pass n, so the layer before it is over.
    void step(int l, uint32_t n) {
        if (l) let_go(l - 1, n); else let_go(e.layers - 1, n - 1);
        if (l + AHEAD < e.layers) make_safe(l + AHEAD, n); else make_safe((l + AHEAD) % e.layers, n + 1);
    }
    void all() { pass++; for (int l = 0; l < e.layers; l++) make_safe(l, pass); }  // before anything that does not ask layer by layer
};
