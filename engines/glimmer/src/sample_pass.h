// The attention over a long context by a sample of its old slots (sample.h) in the passes of the engine: an option, gx_sample(). Included by engine.cpp.
//
// A lot of a query is a share of its total weight, so all threads need a guess of the total before they look at the slots. This takes one step more than the search
// through all slots: every thread makes ready the queries of its own heads, with the newest slots, which are not sampled, and the guess; then the threads of a
// head of keys share its old slots; then the sums of their parts come together. The parts are the same for both kinds of pass, and so are the numbers.
#pragma once

struct Sampling {                                                                  // the memory of the option
    enum { SETS = 4 };                                                            // sets of queries that a thread's part of the slots may be cut into
    struct Own { far_::Asked *asked; far_::Taken *taken; far_::Desk *desk; } own[ALL];      // of a thread; a pass with barriers needs only the desk
    far_::Asked *asked[2];                                                        // the queries of each head of keys
    far_::Taken *taken[T * SETS];                                                 // the sums over part p of the slots for set s of the queries: p * sets + s
    far_::Help<T, far_::Look> help;
    int lots, least;                                                              // lots of a query's total weight; with fewer old slots than `least` all of them are searched

    template <class X> static X *room() { return new (aligned_alloc(4096, (sizeof(X) + 4095) / 4096 * 4096)) X; }
    Sampling(int lots, int least) : lots(lots), least(least) {
        for (Own &o : own) o = {room<far_::Asked>(), room<far_::Taken>(), room<far_::Desk>()};
        for (far_::Asked *&a : asked) a = room<far_::Asked>();
        for (far_::Taken *&s : taken) s = room<far_::Taken>();
    }
    ~Sampling() {
        for (Own &o : own) free(o.asked), free(o.taken), free(o.desk);
        for (far_::Asked *a : asked) free(a);
        for (far_::Taken *s : taken) free(s);
    }
    Sampling(const Sampling &) = delete;
    // What positions [m0, m0 + w) of a pass can see of a head of keys: the slots before n_ctx from slot `long_from` on, and the nodes of the pass that are in see[].
    // Units [first, units) are the old slots.
    struct View { const far_::Cache &c; const uint64_t (*see)[2]; int n_ctx, m0, w, first, units; };
    // Queries [from, to) of the 16 w of a head of keys, q[i] for position m0 + i % w, up to the score of a lot. W: gets their sums over the newest slots.
    void ask(far_::Asked &A, far_::Work &W, const View &v, const float *q, int from, int to) const {
        enum { SLOTS = far_::SLOTS };
        const far_::Steps &steps = v.c.halves.steps;
        far_::own_queries(W, v.c.grid, q, from, to);
        far_::ask(A, W, steps, from, to);
        for (int u = v.units; u * SLOTS < v.n_ctx + v.m0 + v.w; u++) {
            const int old = std::max(0, std::min((int)SLOTS, v.n_ctx - u * SLOTS)), node = u * SLOTS + old - v.n_ctx, hide = std::max(0, std::min(old, long_from - u * SLOTS));      // slots of the context in this unit; the first node in it
            uint64_t bits[far_::MAX_Q / 16];
            for (int m = 0; m < v.w; m++) {
                const uint64_t *const x = v.see[v.m0 + m], nodes = node < 64 ? x[0] >> node | (node ? x[1] << (64 - node) : 0) : node < 128 ? x[1] >> (node - 64) : 0;
                bits[m] = (old > hide ? ~0ull >> (64 - old) & ~0ull << hide : 0) | (old == SLOTS ? 0 : nodes << old);
            }
            far_::near(W, v.c, u, bits, v.w, from, to);
        }
        far_::guess(A, W, (const uint8_t *)v.c.units, v.first, v.units - v.first, from, to);
        far_::cut(A, W, steps, (float)lots, from, to);
    }
    // Part `side` of the old slots of a head of keys; the first part has the latest. head: a number that no other head of keys has.
    static far_::Look part(const View &v, const far_::Asked &A, far_::Taken &sums, int head, int side, int from, int to) {
        enum { STEP = far_::BLOCK };
        const int all = (v.units - v.first) / STEP, b0 = all * (SIDES - 1 - side) / SIDES, b1 = all * (SIDES - side) / SIDES;
        return {&A, &sums, (const uint8_t *)v.c.units, &v.c.halves.steps, head, v.first + b0 * STEP, b1 - b0, 0, from, (to + 31) & ~31};
    }
};
