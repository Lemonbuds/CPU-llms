// A pass of the target whose threads never wait for one of them (stages.h). Included by engine.cpp behind the engine.
//
// The steps and the numbers are those of Engine::target, bit for bit. There every step ends at a barrier, which costs nothing on a computer that does nothing else.
// Here a step is a stage: its lots are computed in memory of the thread's own and then copied to where the next step looks for them. What a thread has to know about
// the pass it copies at its start, because the engine may be at a later pass when it comes back from a long absence.
#pragma once
#include "stages.h"

struct FreePass {
    typedef Stages<ALL, T> S;
    enum { ALIGN = 4096, LY = 8704 };                                             // LY: outputs of the matrices before the attention, for a position: queries, gates, keys, values
    // Queries in a lot of the search behind a long context. Many of them share the reading of its slots. But with few positions a stage has then no more lots than there
    // are threads, and all of them wait for the slowest. On Apple's processors memory is fast and the matrix unit takes 32 queries at a time, so the lots are smaller there.
    static int far_queries(int positions) { return APPLE_UNIT && positions <= 8 ? 32 : EXTRA ? 64 : 128; }
    enum Kind { ROWS, NORM, INPUTS, GATES, KEYS, LOCAL, SHORT, FAR_SUMS, FAR_ENDS, OUTPUTS, SQUARES, ADD, UP, DOWN, WORDS, BEST, ALL_KINDS };
    static const char *name(int kind) {
        static const char *const names[] = {"embeddings", "norm", "q, g, k, v", "g from the disk", "keys and values", "attention, window", "attention, short", "attention, long", "its end", "o", "squares", "sum", "gate and up", "down", "output matrix", "best words"};
        return names[kind];
    }
    struct Pass {                                                                  // what does not change during a pass
        uint32_t job;
        S::Number first;                                                          // stage
        int M, n_ctx, border, n_need;
        bool chain, only_keys;                                                    // only_keys: the last layer ends with its keys and values
        const int *next;
        int tok[MAX_POS], pos[MAX_POS], need_row[MAX_POS];
        uint64_t see[MAX_POS][2];
    };
    struct Cut { std::vector<Piece> all; int from[T + 1]; bool disk; };            // the pieces of a step, one thread's after the other's
    struct Own {                                                                  // memory of a thread
        float *y, *x;                                                             // outputs of a piece, or some columns of all positions; the same again
        Acts acts;                                                                // codes of some groups
        far_::Work *far;
        alignas(64) float row[D], turn[2][HD / 2], squares[MAX_POS], keys[MAX_POS][2][HD];
        double mass[MAX_POS];
        float next_z[MAX_POS];
        Pass pass;
    };
    Engine &e;
    S stages;
    Own own[ALL];
    far_::Work *sums[T * far_::MAX_Q / 32];                                       // a lot of far_heads() each
    std::map<const Step *, Cut> cuts;
    std::atomic<int> quarters[Queue::SHARED];                                      // how many of a group's four pieces are there (swiglu)
    alignas(64) Pass passes[4];                                                   // the last ones, by their number modulo four
    std::atomic<uint32_t> newest{0};

    template <class X> static X *room(size_t n) { return (X *)aligned_alloc(ALIGN, (n * sizeof(X) + ALIGN - 1) / ALIGN * ALIGN); }
    explicit FreePass(Engine &e) : e(e) {
        const int groups = DG / T + 1;                                            // most that a thread has of a position's columns
        for (Own &o : own) {
            o.y = room<float>((size_t)MAX_POS * std::max(512, groups * 256)), o.x = room<float>((size_t)MAX_POS * groups * 256);
            o.acts = Acts{room<int8_t>(Acts::codes(MAX_POS, groups)), room<float>(Acts::floats(MAX_POS, groups)), groups};
            if (e.compact) o.far = new (room<far_::Work>(1)) far_::Work;
        }
        if (e.compact) for (far_::Work *&w : sums) w = new (room<far_::Work>(1)) far_::Work;
        for (const Layer &a : e.L) for (const Step *s : {&a.in, &a.gate, &a.out, &a.up, &a.down}) cut(*s);
        cut(e.last_kv), cut(e.head_step);
    }
    void cut(const Step &s) {
        Cut &c = cuts[&s];
        c.disk = s.disk;
        for (int t = 0; t < T; t++) c.from[t] = (int)c.all.size(), c.all.insert(c.all.end(), s.part[t].begin(), s.part[t].end());
        c.from[T] = (int)c.all.size();
        if (c.all.size() > S::MOST) die("too many pieces in a step");
    }
    static void copy_codes(const Acts &from, int g, const Acts &to, int h, int m) {      // one group of a position
        const int8_t *const p = from.tiles(m >> 4, g) + 64 * (m & 15);
        int8_t *const q = to.tiles(m >> 4, h) + 64 * (m & 15);
        for (int i = 0; i < 4096; i += 1024) memcpy(q + i, p + i, 64);
        *to.scale(m, h) = *from.scale(m, g), *to.sum(m, h) = *from.sum(m, g);
    }

    // ---- one pass. Called by the thread that owns the engine; returns when the pass is over, even if a thread is still absent
    void run() {
        const uint32_t n = newest.load(std::memory_order_relaxed) + 1;
        Pass &p = passes[n % 4];
        p.job = e.pool.next(), p.first = stages.open.load(std::memory_order_acquire);
        p.M = e.M, p.n_ctx = e.n_ctx, p.border = e.border, p.n_need = e.n_need, p.chain = e.chain, p.only_keys = !e.n_need && e.cut_last, p.next = e.next;
        for (int m = 0; m < p.M; m++) p.tok[m] = e.tok[m], p.pos[m] = e.pos[m], p.see[m][0] = e.see[m][0], p.see[m][1] = e.see[m][1];
        for (int i = 0; i < p.n_need; i++) p.need_row[i] = e.need_row[i];
        for (int t = 0; t < ALL; t++) for (int i = 0; i < p.n_need; i++) e.best[t][i].reset(TOP), e.mass[t][i] = 0;
        e.mark = now();
        newest.store(n, std::memory_order_release);
        e.pool.run_free([](void *f, int t) { ((FreePass *)f)->thread(t); }, this);
    }
    void thread(int t) {
        Pass &p = own[t].pass;
        for (uint32_t n = newest.load(std::memory_order_acquire), again;; n = again) {      // a copy that nobody has written to meanwhile
            memcpy(&p, &passes[n % 4], sizeof p);
            std::atomic_thread_fence(std::memory_order_acquire);
            if ((again = newest.load(std::memory_order_acquire)) - n < 3) break;
        }
        stages.begin(t, p.first);
        target(t, p);
    }
    void stamp(int k) { const double x = now(); e.clock[k] += x - e.mark, e.mark = x; }       // by the thread that ends a stage: the time since the one before
    void ready(const Cut *next) {                                                 // before a stage that takes a matrix from the disk
        if (!next || !next->disk) return;
        const double x = now();
        e.stream.wait();
        e.clock[13] += now() - x;
    }

    // ---- the kinds of stages
    // outputs of the matrices of a step: output i of position m goes to y[at + m * ldy + i]
    void products(int t, Kind kind, const Step &step, const Acts &in, int rows, float *y, int clock, const Cut *next = 0) {
        const Cut &c = cuts.at(&step);
        Own &o = own[t];
        const apple::Same same;
        stages.run(t, kind, (int)c.all.size(), c.from, [&](int i) {
            const Piece &p = c.all[i];
            const int n = p.a->w.groups;
            sweep(SYMBOLS, p.a->w, p.first, p.strips, n == in.groups ? in : in.part(p.a->from, n), rows, o.y, 16 * p.strips);
        }, [&](int i) {
            const Piece &p = c.all[i];
            for (int m = 0; m < rows; m++) memcpy(y + p.at + 16 * p.first + (size_t)m * p.ldy, o.y + (size_t)m * 16 * p.strips, (size_t)64 * p.strips);
        }, [&] { if (c.disk) e.stream.done(); ready(next); stamp(clock); });
    }
    // rows of X / rms * (one + w), quantised. row: which rows, or all in order. l: a layer whose inputs the drafter may want
    void norm(int t, const Pass &p, int l, const int *row, int rows, const float *w, float one, const Cut *next) {
        Own &o = own[t];
        stages.run(t, NORM, T, 0, [&](int c) {
            alignas(64) float y[256];
            const int g0 = Engine::g0(c, DG), g1 = Engine::g0(c + 1, DG);
            for (int m = 0; m < rows; m++) {
                const int r = row ? row[m] : m;
                const float s = e.rms_inv(r, 0, 1e-5f);
                for (int g = g0; g < g1; g++) {
                    const float *a = e.X + (size_t)r * D + 256 * g, *b = w + 256 * g;
                    for (int i = 0; i < 256; i += 16) _mm512_store_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_set1_ps(s)), _mm512_add_ps(_mm512_set1_ps(one), _mm512_loadu_ps(b + i))));
                    quantize(y, o.acts, m, g - g0);
                }
            }
        }, [&](int c) {
            const int g0 = Engine::g0(c, DG), g1 = Engine::g0(c + 1, DG);
            for (int m = 0; m < rows; m++) for (int g = g0; g < g1; g++) copy_codes(o.acts, g - g0, e.A, g, m);
            for (int f = 0; f < DL; f++) if (FEATURE_LAYER[f] == l)
                for (int m = 0; m < rows; m++) memcpy(e.feat + ((size_t)(p.n_ctx - e.feat0 + m) * DL + f) * D + 256 * g0, e.X + (size_t)m * D + 256 * g0, (size_t)(g1 - g0) * 1024);
        }, [&] { for (auto &x : quarters) x.store(0, std::memory_order_relaxed); ready(next); stamp(1); });
    }
    // X += Y / rms * (1 + w). second: Y comes as the sum of two
    void add(int t, int rows, bool second, const float *w) {
        Own &o = own[t];
        const auto part = [](int c, int &a, int &n) { a = Engine::g0(c, DG) * 256, n = Engine::g0(c + 1, DG) * 256 - a; };
        stages.run(t, SQUARES, T, 0, [&](int c) {
            int a, n;
            part(c, a, n);
            for (int m = 0; m < rows; m++) {
                const float *y = e.Y + (size_t)m * D + a, *const y2 = y + (size_t)MAX_POS * D;
                if (second) {
                    float *const z = o.y + (size_t)m * n;
                    for (int i = 0; i < n; i += 16) _mm512_storeu_ps(z + i, _mm512_add_ps(_mm512_loadu_ps(y + i), _mm512_loadu_ps(y2 + i)));
                    y = z;
                }
                o.squares[m] = squares(y, n);
            }
        }, [&](int c) {
            int a, n;
            part(c, a, n);
            for (int m = 0; m < rows; m++) {
                if (second) memcpy(e.Y + (size_t)m * D + a, o.y + (size_t)m * n, (size_t)n * 4);
                e.part[c][m][1] = o.squares[m];
            }
        }, [&] { stamp(1); });
        stages.run(t, ADD, T, 0, [&](int c) {
            int a, n;
            part(c, a, n);
            for (int m = 0; m < rows; m++) {
                const __m512 s = _mm512_set1_ps(e.rms_inv(m, 1, 1e-8f));
                const float *const x = e.X + (size_t)m * D + a, *const y = e.Y + (size_t)m * D + a;
                float *const z = o.x + (size_t)m * n;
                __m512 q = _mm512_setzero_ps();
                for (int i = 0; i < n; i += 16) {
                    const __m512 v = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(y + i), s), _mm512_add_ps(_mm512_set1_ps(1), _mm512_loadu_ps(w + a + i)), _mm512_loadu_ps(x + i));
                    _mm512_storeu_ps(z + i, v), q = _mm512_fmadd_ps(v, v, q);
                }
                o.squares[m] = _mm512_reduce_add_ps(q);
            }
        }, [&](int c) {
            int a, n;
            part(c, a, n);
            for (int m = 0; m < rows; m++) memcpy(e.X + (size_t)m * D + a, o.x + (size_t)m * n, (size_t)n * 4), e.part[c][m][0] = o.squares[m];
        }, [&] { stamp(1); });
    }
    // Gate and up strips alternate, so 32 strips give one group of the down matrix's input. Where a group is cut into four pieces, whoever brings the last of them quantises it
    void swiglu(int t, const Step &step, int rows, const Cut *next) {
        const Cut &c = cuts.at(&step);
        Own &o = own[t];
        const apple::Same same;
        stages.run(t, UP, (int)c.all.size(), c.from, [&](int i) {
            const Piece &p = c.all[i];
            const int n = p.strips / 2;
            sweep(SYMBOLS, p.a->w, p.first, p.strips, e.A, rows, o.y, 512);
            for (int m = 0; m < rows; m++) {
                const float *const y = o.y + (size_t)m * 512;
                float *const h = o.x + (size_t)m * 256;
                for (int s = 0; s < n; s++) {
                    const __m512 g = _mm512_loadu_ps(y + 32 * s);
                    _mm512_storeu_ps(h + 16 * s, _mm512_mul_ps(_mm512_mul_ps(g, sigmoid512(g)), _mm512_loadu_ps(y + 32 * s + 16)));
                }
                if (p.shared < 0) quantize(h, o.acts, m, 0);
            }
        }, [&](int i) {
            const Piece &p = c.all[i];
            const int column = p.at + p.first * 8, n = p.strips / 2;
            if (p.shared < 0) {
                for (int m = 0; m < rows; m++) copy_codes(o.acts, 0, e.W, column / 256, m);
                return;
            }
            float *const all = e.H + (size_t)p.shared * MAX_POS * 256;
            for (int m = 0; m < rows; m++) memcpy(all + m * 256 + column % 256, o.x + (size_t)m * 256, (size_t)64 * n);
            if (quarters[p.shared].fetch_add(1, std::memory_order_acq_rel) == 3) for (int m = 0; m < rows; m++) quantize(all + m * 256, e.W, m, column / 256);
        }, [&] { if (c.disk) e.stream.done(); ready(next); stamp(6); });
    }
    // the sums of a pair of heads for positions [m0, m0 + w), [head][position][HD], times their gates: a group of the input of the matrix behind the attention
    void gated(Own &o, int pair, const float *a, int m0, int w, int group) const {
        alignas(64) float x[256];
        for (int m = 0; m < w; m++) {
            const float *const g = e.Y + (size_t)(m0 + m) * LY + 4096 + 256 * pair;
            for (int i = 0; i < 256; i += 16) _mm512_store_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(a + (size_t)(i / HD * w + m) * HD + i % HD), sigmoid512(_mm512_loadu_ps(g + i))));
            quantize(x, o.acts, m0 + m, group);
        }
    }
    void query(float *x, const Layer &a, int m, int head) const {
        memcpy(x, e.Y + (size_t)m * LY + head * HD, HD * 4);
        Engine::head_norm(x, 3.87f, 0);
        if (a.local) e.rope(x, m);
    }
    // Local layers, and all layers of a short context.
    void heads(int t, const Pass &p, const Layer &a, const Cut *next) {
        Own &o = own[t];
        const int M = p.M, whole = p.n_ctx & ~31, n32 = (p.n_ctx + M + 31) & ~31, start = a.local ? std::max(long_from, p.n_ctx - e.window + 1) & ~31 : 0;
        const bool by_blocks = n32 - start > e.span || (e.compact && a.local);
        const int some = by_blocks && M < 8 && !EXTRA && !APPLE_UNIT ? 4 : 2;                // heads of a lot
        int from[MAX_POS], to[MAX_POS];
        for (int m = 0; m < M; m++) from[m] = a.local ? std::max(long_from, p.pos[m] - e.window + 1) : by_blocks ? long_from : 0, to[m] = p.n_ctx + m + 1;
        stages.run(t, by_blocks ? LOCAL : SHORT, QH / some, 0, [&](int c) {
            const int h0 = c * some;
            const KV &kv = a.kv[h0 / 16];
            const int wide = by_blocks ? std::min(32, LONG_Q / some) : 32 / some;
            for (int m0 = 0; m0 < M; m0 += wide) {
                const int w = std::min(wide, M - m0), nq = some * w;
                float *const out = e.lo_[t] ? e.lo_[t] : o.x;
                if (by_blocks) {
                    Flow f = long_begin(kv, a.local ? start : long_from & ~31, p.chain ? (p.n_ctx + m0 + w + 31) & ~31 : whole, nq, w, from + m0, to + m0, e.lng[t], [&](int i, float *x) { query(x, a, m0 + i % w, h0 + i / w); });
                    const Flow all = f;
                    long_run(e.lng[t], f, [&](Flow &x, float) { if (stages.over(t)) x.block = x.blocks; });
                    long_sums(e.lng[t], nq, out);
                    if (!p.chain) long_tree(all, whole, p.n_ctx, p.n_ctx + M, nq, p.see + m0, out);
                    long_means(e.lng[t], nq, out);
                } else {
                    alignas(64) float q[32][HD];
                    int low[32];
                    uint64_t s[32][2];
                    for (int i = 0; i < nq; i++) {
                        const int m = m0 + i % w;
                        query(q[i], a, m, h0 + i / w), low[i] = from[m], s[i][0] = p.see[m][0], s[i][1] = p.see[m][1];
                    }
                    attend(kv, start, p.n_ctx, p.n_ctx + M, q[0], nq, low, s, out, e.scratch[t], e.span, true);
                }
                for (int b = 0; b < some / 2; b++) gated(o, h0 / 2 + b, out + (size_t)2 * b * w * HD, m0, w, b);
            }
        }, [&](int c) {
            for (int b = 0; b < some / 2; b++) for (int m = 0; m < M; m++) copy_codes(o.acts, b, e.O, c * some / 2 + b, m);
        }, [&] { ready(next); stamp(4); });
    }
    // Global layers of a long context, as Engine::far_heads: SIDES parts of the old slots for each head of keys, the newest slots with the queries of the part's own
    // heads. A lot is a part and some of the queries, whose numbers do not depend on the company of others.
    void far_heads(int t, const Pass &p, const Layer &a, const Cut *next) {
        enum { SLOTS = far_::SLOTS, STEP = far_::BLOCK, FAR = Engine::FAR, AT_ONCE = Engine::AT_ONCE };
        Own &o = own[t];
        const int units = p.border / SLOTS, start = std::min(units, long_from / FAR * STEP), all = (units - start) / STEP;
        for (int m0 = 0; m0 < p.M; m0 += AT_ONCE) {
            const int w = std::min((int)AT_ONCE, p.M - m0), each = std::min(far_queries(w), 16 * w), sets = (16 * w + each - 1) / each;       // queries of a lot, and lots for a part
            const bool last = m0 + w == p.M;
            stages.run(t, FAR_SUMS, T * sets, 0, [&](int c) {
                const int part = c / sets, set = c % sets, kv = part / SIDES, side = part % SIDES, q0 = set * each, n = std::min(each, 16 * w - q0);
                const int u0 = start + all * (SIDES - 1 - side) / SIDES * STEP, u1 = start + all * (SIDES - side) / SIDES * STEP;        // the first part has the latest slots
                const int i0 = std::max(0, HEADS * side * w - q0), i1 = std::min(n, HEADS * (side + 1) * w - q0);
                const far_::Cache &k = a.far[kv];
                far_::Work &W = *o.far;
                float *const q = e.lq[t];
                for (int i = 0; i < n; i++) query(q + (size_t)i * HD, a, m0 + (q0 + i) % w, 16 * kv + (q0 + i) / w);
                far_::queries(W, k.grid, q, n);
                if (i0 < i1) for (int u = units; u * SLOTS < p.n_ctx + m0 + w; u++) {
                    const int old = std::max(0, std::min((int)SLOTS, p.n_ctx - u * SLOTS)), node = u * SLOTS + old - p.n_ctx, hide = std::max(0, std::min(old, long_from - u * SLOTS));      // slots of the context in this unit; the first node in it
                    uint64_t bits[AT_ONCE];
                    for (int m = 0; m < w; m++) {
                        const uint64_t *const x = p.see[m0 + (q0 + m) % w], nodes = node < 64 ? x[0] >> node | (node ? x[1] << (64 - node) : 0) : node < 128 ? x[1] >> (node - 64) : 0;
                        bits[m] = (old > hide ? ~0ull >> (64 - old) & ~0ull << hide : 0) | (old == SLOTS ? 0 : nodes << old);
                    }
                    far_::near(W, k, u, bits, w, i0, i1);
                }
                far_::Share m = far_::begin(W, k.units, u0, u1 - u0, &k.packed);
                far_::run(W, m, [&](far_::Share &x, float) { if (stages.over(t)) x.block = x.blocks; });
            }, [&](int c) { std::swap(sums[c], o.far); }, [] {});
            stages.run(t, FAR_ENDS, QH / 2, 0, [&](int pair) {
                const int kv = pair / 8, i0 = (2 * pair - 16 * kv) * w;
                float *const out = e.lo_[t];
                for (int i = i0; i < i0 + 2 * w;) {                               // one lot of queries after the other
                    const int set = i / each, to = std::min(i0 + 2 * w, (set + 1) * each);
                    const far_::Work *part[SIDES];
                    for (int side = 0; side < SIDES; side++) part[side] = sums[(kv * SIDES + side) * sets + set];
                    far_::finish(a.far[kv].grid, part, SIDES, out + (size_t)set * each * HD, i - set * each, to - set * each);
                    i = to;
                }
                gated(o, pair, out + (size_t)i0 * HD, m0, w, 0);
            }, [&](int pair) { for (int m = m0; m < m0 + w; m++) copy_codes(o.acts, 0, e.O, pair, m); }, [&] { if (last) ready(next); stamp(4); });
        }
    }

    void target(int t, const Pass &p) {
        Own &o = own[t];
        const int M = p.M;
        // rows of the embedding table, their squares, and the angles of their positions
        stages.run(t, ROWS, M, 0, [&](int m) {
            e.embed_row(p.tok[m], o.row, true);
            for (int c = 0; c < T; c++) { const int a = Engine::g0(c, DG) * 256, b = Engine::g0(c + 1, DG) * 256; o.squares[c] = squares(o.row + a, b - a); }
            for (int i = 0; i < HD / 2; i++) same::turn((p.pos[m] + e.rope_shift) * e.rope_f[i], o.turn[0][i], o.turn[1][i]);
        }, [&](int m) {
            memcpy(e.X + (size_t)m * D, o.row, sizeof o.row), memcpy(e.turn[m], o.turn, sizeof o.turn);
            for (int c = 0; c < T; c++) e.part[c][m][0] = o.squares[c];
        }, [&] { stamp(0); });
        for (int l = 0; l < e.layers; l++) {
            const Layer &a = e.L[l];
            const bool only_keys = p.only_keys && l == e.layers - 1;
            const Step &in = only_keys ? e.last_kv : a.in;
            const Cut *const gate = a.own_gate && !only_keys ? &cuts.at(&a.gate) : 0;          // the gates are a stage of their own if their matrix is on the disk
            norm(t, p, l, 0, M, a.n1, 1, &cuts.at(&in));
            products(t, INPUTS, in, e.A, M, e.Y, 2, gate);
            if (gate) products(t, GATES, a.gate, e.A, M, e.Y, 2);
            stages.run(t, KEYS, 2, 0, [&](int c) {
                for (int m = 0; m < M; m++) {
                    float *const k = o.keys[m][0];
                    const float *const y = e.Y + (size_t)m * LY + 8192 + HD * c;
                    memcpy(k, y, HD * 4), memcpy(k + HD, y + 256, HD * 4);
                    Engine::head_norm(k, 1, 0);
                    if (a.local) e.rope(k, m);
                }
            }, [&](int c) {
                for (int m = 0; m < M; m++) {
                    const float *const k = o.keys[m][0];
                    if (e.compact && !a.local) far_::put(a.far[c], p.n_ctx + m, k, k + HD); else kv_put(a.kv[c], p.n_ctx + m, k, k + HD);
                }
            }, [&] { stamp(3); });
            if (only_keys) break;
            const Cut *const out = &cuts.at(&a.out);
            if (e.compact && !a.local) far_heads(t, p, a, out); else heads(t, p, a, out);
            products(t, OUTPUTS, a.out, e.O, M, e.Y, 5);
            add(t, M, false, a.n2);
            norm(t, p, -1, 0, M, a.n3, 1, &cuts.at(&a.up));
            swiglu(t, a.up, M, &cuts.at(&a.down));
            products(t, DOWN, a.down, e.W, M, e.Y, 7);
            add(t, M, a.d2.w.q != 0, a.n4);
        }
        bool ended;
        if (p.n_need) {
            norm(t, p, -1, p.need_row, p.n_need, e.norm, 0, &cuts.at(&e.head_step));
            words(t, p);
            ended = stages.run(t, BEST, p.n_need, 0, [](int) {}, [&](int m) { for (int u = 0; u < ALL; u++) e.best[u][m].shrink(); }, [&] { stamp(8); });
        } else ended = stages.run(t, BEST, 1, 0, [](int) {}, [](int) {}, [&] { stamp(3); });
        if (ended) e.pool.end_free(p.job);
    }
    // The output matrix. Every thread collects the best words of the pieces that it was the first to finish.
    void words(int t, const Pass &p) {
        enum { SOME = 512 };
        const Cut &c = cuts.at(&e.head_step);
        Own &o = own[t];
        const int rows = p.n_need;
        const apple::Same same;
        stages.run(t, WORDS, (int)c.all.size(), c.from, [&](int i) {
            const Piece &x = c.all[i];
            const int n = 16 * x.strips;
            sweep(SYMBOLS, x.a->w, x.first, x.strips, e.A, rows, o.y, SOME);
            if (p.next) for (int m = 0; m < rows; m++) {
                __m512 sum = _mm512_setzero_ps();
                for (int j = 0; j < n; j += 16) sum = _mm512_add_ps(sum, exp512(Engine::final_logit(_mm512_loadu_ps(o.y + (size_t)m * SOME + j))));
                o.mass[m] = _mm512_reduce_add_ps(sum);
            }
        }, [&](int i) {
            const Piece &x = c.all[i];
            const int first = x.at + 16 * x.first, n = 16 * x.strips;
            for (int m = 0; m < rows; m++) e.best[t][m].add(o.y + (size_t)m * SOME, first, n);
            if (p.next) for (int m = 0; m < rows; m++) {
                e.mass[t][m] += o.mass[m];
                const int r = e.row_of(p.next[m]) - first;
                if (r >= 0 && r < n) e.next_z[m] = o.y[(size_t)m * SOME + r];
            }
        }, [&] { if (c.disk) e.stream.done(); });
    }
};
