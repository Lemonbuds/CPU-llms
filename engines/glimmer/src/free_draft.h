// The drafter in stages: Engine::inject and Engine::draft with threads that never wait for one of them (stages.h). Included by engine.cpp behind free_pass.h.
//
// Why: a draft has 89 barriers. On a computer that runs nothing else they cost 2 ms of it; beside other programs on an Apple M1 Max they cost 9 to 22 ms of a
// draft of 25 to 80 ms (measured before this file). The steps and the numbers are those of the engine's own drafter, bit for
// bit: the same sums of squares by the same parts of the columns, the same products, the same rounding. What differs is who does a lot and where it is computed:
// in memory of the thread's own (FreePass::Own), and put into its place by the first thread that has it. The lots of the stages, the memory and the cut of a
// matrix step into pieces are those of FreePass, so a pass and a draft count the same stages one after the other.
//
// What a thread has to know about the draft it copies at its start (Draft), because the engine may be at a later one when it comes back from a long absence;
// what it reads after that may be of a later stage, and is then thrown away.
#pragma once

struct FreeDraft {
    typedef FreePass::S S;
    typedef FreePass::Own Own;
    typedef FreePass::Cut Cut;
    enum Kind { EMBED = FreePass::ALL_KINDS, FEATURES, BEHIND, STORE, SQUARES, NORM, KERNELS, CONV, INPUTS, KEYS, ATTEND, OUTPUTS, ADD, DOWN, PROJECT, LOOK, SHRINK, TABLE, EXACT, MERGE, GATE_UP, MIXED, ALL_KINDS };   // names that hide none of the engine's (TAPS, HEADS, ROWS are sizes there)
    static const char *name(int kind) {
        static const char *const names[] = {"rows of the block", "features in codes", "the matrix behind the features", "k, v of the features", "squares", "norm", "kernels of the convolutions",
            "convolution", "q, k, v", "keys and values", "attention", "o", "convolution and sum", "down", "states for the first look", "first look", "its best", "table of pairs", "output matrix", "levels", "gate and up", "states for the output matrix"};
        return kind >= EMBED && kind < ALL_KINDS ? names[kind - EMBED] : "";
    }
    struct Draft {                                                                // what does not change during the work
        uint32_t job;
        S::Number first;                                                          // stage
        bool inject, looked;                                                      // inject: the features of M positions become keys and values; else a draft
        int ahead, n, M, anchor, low, window, feat0;                              // n: position of the anchor, or of the first feature
    };
    struct Set { const Matrix *a; int first, strips, at; };                       // some strips of the output matrix that get exact scores
    Engine &e;
    FreePass &f;
    S &stages;
    alignas(64) Draft drafts[4];                                                  // the last ones, by their number modulo four
    std::atomic<uint32_t> newest{0};
    Draft mine[ALL];
    Set some[S::MOST];
    int n_some = 1;

    explicit FreeDraft(FreePass &f) : e(f.e), f(f), stages(f.stages) {
        static_assert((int)ALL_KINDS <= (int)S::KINDS, "more kinds of stages than stages.h has room for");
    }
    const Cut &cut(const Step &s) const { return f.cuts.at(&s); }
    static FreePass::Kind kind(int k) { return (FreePass::Kind)k; }

    // ---- one draft, or the features of one pass. Called by the thread that owns the engine; returns when all its stages are over, even if a thread is still absent
    void run(bool inject) {
        const uint32_t k = newest.load(std::memory_order_relaxed) + 1;
        Draft &d = drafts[k % 4];
        d.job = e.pool.next(), d.first = stages.open.load(std::memory_order_acquire);
        d.inject = inject, d.looked = e.slim.n && e.look[0];
        d.ahead = e.ahead, d.n = e.n_draft, d.M = e.M, d.anchor = e.anchor, d.low = std::max(e.draft_lo, std::min(e.view, e.n_draft)), d.window = e.window, d.feat0 = e.feat0;
        if (!inject) for (int t = 0; t < ALL; t++) for (int m = 0; m < d.ahead - 1; m++) e.best[t][m].reset(d.looked ? e.look[m] : TOP);
        e.mark = now();
        newest.store(k, std::memory_order_release);
        e.pool.run_free([](void *c, int t) { ((FreeDraft *)c)->thread(t); }, this);
    }
    void thread(int t) {
        Draft &d = mine[t];
        for (uint32_t k = newest.load(std::memory_order_acquire), again;; k = again) {      // a copy that nobody has written to meanwhile
            memcpy(&d, &drafts[k % 4], sizeof d);
            std::atomic_thread_fence(std::memory_order_acquire);
            if ((again = newest.load(std::memory_order_acquire)) - k < 3) break;
        }
        stages.begin(t, d.first);
        if (d.inject) inject(t, d); else draft(t, d);
    }

    // ---- the kinds of stages
    // The angles of positions first .. first + rows - 1, and with a token the rows of the embedding table with their squares
    void rows(int t, int count, int first, bool embed, int anchor) {
        Own &o = f.own[t];
        stages.run(t, EMBED, count, 0, [&](int m) {
            if (embed) {
                e.embed_row(m ? (int)MASK_TOKEN : anchor, o.row, false);
                for (int c = 0; c < T; c++) { const int a = Engine::g0(c, DG) * 256, b = Engine::g0(c + 1, DG) * 256; o.squares[c] = squares(o.row + a, b - a); }
            }
            for (int i = 0; i < HD / 2; i++) same::turn((first + m + e.rope_shift) * e.rope_f[i], o.turn[0][i], o.turn[1][i]);
        }, [&](int m) {
            memcpy(e.turn[m], o.turn, sizeof o.turn);
            if (!embed) return;
            memcpy(e.X + (size_t)m * D, o.row, sizeof o.row);
            for (int c = 0; c < T; c++) e.part[c][m][0] = o.squares[c];
        }, [&] {});
    }
    // rows of x / rms * (one + w), where the squares of x are there: to `to`, if it is wanted, and quantised to A for the matrix `taker`, row m to row m - shift
    void norm(int t, int rows, const float *x, const float *w, float one, float *to, int shift, const Matrix &taker, const Cut *next, int clock) {
        Own &o = f.own[t];
        const Acts codes = o.acts.for_(taker.w);
        stages.run(t, NORM, T, 0, [&](int c) {
            const int a = Engine::g0(c, DG) * 256, n = Engine::g0(c + 1, DG) * 256 - a;
            for (int m = 0; m < rows; m++) {
                const __m512 s = _mm512_set1_ps(e.rms_inv(m, 0, 1e-5f));
                float *const z = o.x + (size_t)m * n;
                const float *const y = x + (size_t)m * D + a;
                if (to) for (int i = 0; i < n; i += 16) _mm512_storeu_ps(z + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(y + i), s), _mm512_loadu_ps(w + a + i)));
                else for (int i = 0; i < n; i += 16) _mm512_storeu_ps(z + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(y + i), s), _mm512_add_ps(_mm512_set1_ps(one), _mm512_loadu_ps(w + a + i))));
                if (m >= shift) for (int g = 0; g < n / 256; g++) quantize(z + 256 * g, codes, m - shift, g);
            }
        }, [&](int c) {
            const int g0 = Engine::g0(c, DG), a = g0 * 256, n = Engine::g0(c + 1, DG) * 256 - a;
            for (int m = 0; m < rows; m++) {
                if (to) memcpy(to + (size_t)m * D + a, o.x + (size_t)m * n, (size_t)n * 4);
                if (m >= shift) for (int g = 0; g < n / 256; g++) FreePass::copy_codes(o.acts, g, e.A, g0 + g, m - shift);
            }
        }, [&] { f.ready(next); f.stamp(clock); });
    }
    // one group of 256 columns of the convolution of position m, as Engine::conv
    void conv(const float *x, float *y, const float *base, int side, int m, int g) const {
        enum { NEXT = TAPS / 4 };
        for (int c = 256 * g; c < 256 * g + 256; c += 16) {
            const float *const k = e.CV + (size_t)m * TAPS + side * TAPS / 2 + c / 16, *const k2 = k + BLOCK * TAPS, *const b = base + (size_t)side * 2 * D + c;
            __m512 v = _mm512_mul_ps(_mm512_add_ps(_mm512_loadu_ps(b), _mm512_set1_ps(k[0] + k2[0])), _mm512_loadu_ps(x + (size_t)m * D + c));
            if (m) v = _mm512_fmadd_ps(_mm512_add_ps(_mm512_loadu_ps(b + D), _mm512_set1_ps(k[NEXT] + k2[NEXT])), _mm512_loadu_ps(x + (size_t)(m - 1) * D + c), v);
            _mm512_store_ps(y + c - 256 * g, v);
        }
    }
    // the first half of a convolution of x, quantised to A for the matrix `taker`. up: the stage of gate and up follows
    void conv_codes(int t, int rows, const float *x, const float *base, const Matrix &taker, const Cut *next, bool up) {
        Own &o = f.own[t];
        const Acts codes = o.acts.for_(taker.w);
        stages.run(t, CONV, T, 0, [&](int c) {
            alignas(64) float y[256];
            const int g0 = Engine::g0(c, DG), g1 = Engine::g0(c + 1, DG);
            for (int m = 0; m < rows; m++) for (int g = g0; g < g1; g++) conv(x, y, base, 0, m, g), quantize(y, codes, m, g - g0);
        }, [&](int c) {
            const int g0 = Engine::g0(c, DG), g1 = Engine::g0(c + 1, DG);
            for (int m = 0; m < rows; m++) for (int g = g0; g < g1; g++) FreePass::copy_codes(o.acts, g - g0, e.A, g, m);
        }, [&] { if (up) for (auto &q : f.quarters) q.store(0, std::memory_order_relaxed); f.ready(next); f.stamp(10); });
    }
    // X += the second half of a convolution of y, and the squares of the new X
    void conv_add(int t, int rows, const float *y, const float *base) {
        Own &o = f.own[t];
        const auto part = [](int c, int &a, int &n) { a = Engine::g0(c, DG) * 256, n = Engine::g0(c + 1, DG) * 256 - a; };
        stages.run(t, ADD, T, 0, [&](int c) {
            alignas(64) float v[256];
            int a, n;
            part(c, a, n);
            for (int m = 0; m < rows; m++) {
                float *const z = o.x + (size_t)m * n;
                const float *const x = e.X + (size_t)m * D + a;
                for (int g = 0; g < n / 256; g++) {
                    conv(y, v, base, 1, m, a / 256 + g);
                    for (int i = 0; i < 256; i += 16) _mm512_storeu_ps(z + 256 * g + i, _mm512_add_ps(_mm512_loadu_ps(x + 256 * g + i), _mm512_load_ps(v + i)));
                }
                o.squares[m] = squares(z, n);
            }
        }, [&](int c) {
            int a, n;
            part(c, a, n);
            for (int m = 0; m < rows; m++) memcpy(e.X + (size_t)m * D + a, o.x + (size_t)m * n, (size_t)n * 4), e.part[c][m][0] = o.squares[m];
        }, [&] { f.stamp(10); });
    }
    // keys and values of eight heads, [position][keys, values][head][HD], into the drafter's cache, as Engine::put_kv
    bool keys(int t, const DraftLayer &a, const float *kv, int rows, int slot, int clock, const Cut *next = 0) {
        Own &o = f.own[t];
        return stages.run(t, KEYS, 8, 0, [&](int h) {
            for (int m = 0; m < rows; m++) {
                float *const k = o.keys[m][0];
                memcpy(k, kv + (size_t)m * 2048 + h * HD, HD * 4), memcpy(k + HD, kv + (size_t)m * 2048 + 1024 + h * HD, HD * 4);
                Engine::head_norm(k, 1, a.kn);
                e.rope(k, m);
            }
        }, [&](int h) { for (int m = 0; m < rows; m++) kv_put(a.kv[h], slot + m, o.keys[m][0], o.keys[m][0] + HD); }, [&] { f.ready(next); f.stamp(clock); });
    }
    // The block's attention. A lot is a head of keys with its four heads of queries, which are two groups of the input of the matrix behind
    void heads(int t, const Draft &d, const DraftLayer &a, const int *from, const int *to, const Cut *next) {
        Own &o = f.own[t];
        const Acts codes = o.acts.for_(a.o.w);
        const int ahead = d.ahead, n = d.n, some = 4 * ahead <= 16 ? 4 : 2;       // heads at a time: 16 queries cost a tile product as much as 8
        stages.run(t, ATTEND, 8, 0, [&](int h) {
            float *const out = e.lo_[t] ? e.lo_[t] : o.x;
            for (int head = 4 * h; head < 4 * h + 4; head += some) {
                Flow flow = long_begin(a.kv[h], from[0] & ~31, (n + ahead + 31) & ~31, some * ahead, ahead, from, to, e.lng[t], [&](int i, float *x) {
                    const int m = i % ahead;
                    memcpy(x, e.Z + (size_t)BLOCK * 2048 + (size_t)m * 4096 + (head + i / ahead) * HD, HD * 4);
                    Engine::head_norm(x, 1, a.qn);
                    e.rope(x, m);
                });
                long_run(e.lng[t], flow, [](Flow &, float) {}, head == 4 * h);
                long_sums(e.lng[t], some * ahead, out);
                long_means(e.lng[t], some * ahead, out);
                for (int two = 0; two < some; two += 2) for (int m = 0; m < ahead; m++) {
                    alignas(64) float x[2 * HD];
                    memcpy(x, out + (two * ahead + m) * HD, HD * 4), memcpy(x + HD, out + ((two + 1) * ahead + m) * HD, HD * 4);
                    quantize(x, codes, m, (head + two) / 2 - 2 * h);
                }
            }
        }, [&](int h) { for (int b = 0; b < 2; b++) for (int m = 0; m < ahead; m++) FreePass::copy_codes(o.acts, b, e.O, 2 * h + b, m); }, [&] { f.ready(next); f.stamp(10); });
    }

    // ---- Engine::inject: the features of positions n .. n + M - 1 become keys and values
    void inject(int t, const Draft &d) {
        Own &o = f.own[t];
        const Acts codes = o.acts.for_(e.fc.w);
        const int M = d.M;
        const float *const feat = e.feat + (size_t)(d.n - d.feat0) * DL * D;
        rows(t, M, d.n, false, 0);
        stages.run(t, FEATURES, DL * DG, 0, [&](int g) { for (int m = 0; m < M; m++) quantize(feat + (size_t)m * DL * D + 256 * g, codes, m, 0); },
                   [&](int g) { for (int m = 0; m < M; m++) FreePass::copy_codes(o.acts, 0, e.N, g, m); }, [&] { f.ready(&cut(e.fc_step)); });
        f.products(t, kind(BEHIND), e.fc_step, e.N, M, e.Y, 9);
        stages.run(t, SQUARES, T, 0, [&](int c) {
            const int a = Engine::g0(c, DG) * 256, n = Engine::g0(c + 1, DG) * 256 - a;
            for (int m = 0; m < M; m++) o.squares[m] = squares(e.Y + (size_t)m * D + a, n);
        }, [&](int c) { for (int m = 0; m < M; m++) e.part[c][m][0] = o.squares[m]; }, [&] {});
        norm(t, M, e.Y, e.hnorm, 0, 0, 0, e.dl[0].k, &cut(e.dl[0].kv_only), 9);
        bool ended = false;
        for (int l = 0; l < DL; l++) {
            f.products(t, kind(STORE), e.dl[l].kv_only, e.A, M, e.Z, 9);
            ended = keys(t, e.dl[l], e.Z, M, d.n, 9, l + 1 < DL ? &cut(e.dl[l + 1].kv_only) : 0);
        }
        if (ended) e.pool.end_free(d.job);
    }

    // ---- Engine::draft
    void draft(int t, const Draft &d) {
        const int ahead = d.ahead, n = d.n;
        float *const E = e.X, *const R = e.Y, *const P = e.H, *const taps = e.CV, *const S = e.Z;
        int from[BLOCK], to[BLOCK];
        for (int m = 0; m < ahead; m++) from[m] = std::max(d.low, n + m - d.window + 1), to[m] = n + ahead;      // the block sees all of itself
        rows(t, ahead, n, true, d.anchor);
        for (int l = 0; l < DL; l++) {
            const DraftLayer &a = e.dl[l];
            norm(t, ahead, E, a.n1, 0, P, 0, a.ca1, &cut(a.taps[0]), 10);
            f.products(t, kind(KERNELS), a.taps[0], e.A, ahead, taps, 10);
            conv_codes(t, ahead, P, a.ba, a.q, &cut(a.in), false);
            f.products(t, kind(INPUTS), a.in, e.A, ahead, S, 10);
            keys(t, a, S, ahead, n, 10);
            heads(t, d, a, from, to, &cut(a.out));
            f.products(t, kind(OUTPUTS), a.out, e.O, ahead, R, 10);
            conv_add(t, ahead, R, a.ba);
            norm(t, ahead, E, a.n2, 0, P, 0, a.cm1, &cut(a.taps[1]), 10);
            f.products(t, kind(KERNELS), a.taps[1], e.A, ahead, taps, 10);
            conv_codes(t, ahead, P, a.bm, a.gu, &cut(a.up), true);
            f.swiglu(t, a.up, ahead, trellis(a.d.w.code), &cut(a.down), 10, GATE_UP);
            f.products(t, kind(DOWN), a.down, e.W, ahead, R, 10);
            conv_add(t, ahead, R, a.bm);
        }
        norm(t, ahead, E, e.dnorm, 0, R, 1, e.hp1, d.looked ? 0 : &cut(e.head_step), 10);   // the states behind the first are what the words are found from
        words(t, d);
    }
    // The best words of every level, as Engine::find_words. Every thread collects those of the lots that it was the first to finish.
    void words(int t, const Draft &d) {
        Own &o = f.own[t];
        const int rows = d.ahead - 1;
        const float *const R = e.Y + D;
        const bool alike = trellis(e.head.w.code) == trellis(e.hp1.w.code);       // the output matrix and the table of pairs take the states in the same form: mixed (sweep.h), or as they are
        const Acts in = alike ? e.A : e.W.part(0, DG);
        const apple::Same same;
        if (!alike) stages.run(t, MIXED, T, 0, [&](int c) {
            const Acts codes = o.acts.for_(e.head.w);
            const int g0 = Engine::g0(c, DG), g1 = Engine::g0(c + 1, DG);
            for (int m = 0; m < rows; m++) for (int g = g0; g < g1; g++) quantize(R + (size_t)m * D + 256 * g, codes, m, g - g0);
        }, [&](int c) {
            const int g0 = Engine::g0(c, DG), g1 = Engine::g0(c + 1, DG);
            for (int m = 0; m < rows; m++) for (int g = g0; g < g1; g++) FreePass::copy_codes(o.acts, g - g0, in, g, m);
        }, [&] { f.stamp(10); });
        if (d.looked) {
            // the states in the directions of the small matrix: a lot is a thread's share of the panels
            stages.run(t, PROJECT, T, 0, [&](int c) {
                uint16_t *const x = (uint16_t *)e.scratch[t];
                for (int m = 0; m < rows; m++) for (int i = 0; i < D; i += 32) _mm512_store_si512(x + m * D + i, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(R + (size_t)m * D + i + 16), _mm512_loadu_ps(R + (size_t)m * D + i)));
                memset(x + (size_t)rows * D, 0, (size_t)(BLOCK - rows) * D * 2);
                words::project(e.slim, x, o.y, Engine::g0(c, words::PANELS), Engine::g0(c + 1, words::PANELS));
            }, [&](int c) {
                const int a = 16 * Engine::g0(c, words::PANELS), b = 16 * Engine::g0(c + 1, words::PANELS);
                for (int m = 0; m < BLOCK; m++) memcpy(e.H + m * words::R + a, o.y + m * words::R + a, (size_t)(b - a) * 4);
            }, [&] { for (int m = 0; m < BLOCK; m++) words::codes(e.H + m * words::R, e.look_q[0][0], m); f.stamp(11); });
            // a first look at all words
            const Cut &all = cut(e.look_step);
            stages.run(t, LOOK, (int)all.all.size(), all.from, [&](int i) {
                const Piece &p = all.all[i];
                tile_rows(rows);
                for (int s = 0; s < p.strips; s++) words::scores(e.slim, e.look_q[0][0], p.first + s, o.y + (size_t)s * words::LEVELS * words::WORDS);
                tile_rows(16);
            }, [&](int i) {
                const Piece &p = all.all[i];
                for (int s = 0; s < p.strips; s++) for (int m = 0; m < rows; m++) e.best[t][m].add(o.y + ((size_t)s * words::LEVELS + m) * words::WORDS, (p.first + s) * words::WORDS, words::WORDS);
            }, [&] { f.stamp(11); });
            stages.run(t, SHRINK, rows, 0, [](int) {}, [&](int m) { for (int u = 0; u < ALL; u++) e.best[u][m].shrink(); }, [&] {
                choose(rows);
                for (int u = 0; u < ALL; u++) for (int m = 0; m < rows; m++) e.best[u][m].reset(TOP);
                f.stamp(11);
            });
        }
        // the second table of pairs: a matrix kept as the sum of two, as Engine::two
        stages.run(t, TABLE, (int)(e.hp1.strips() / SET), 0, [&](int j) {
            enum { N = 16 * SET };
            sweep(SYMBOLS, e.hp1.w, (long)j * SET, SET, e.A, rows, o.y, N), sweep(SYMBOLS, e.hp2.w, (long)j * SET, SET, e.A, rows, o.x, N);
            for (int m = 0; m < rows; m++) for (int i = 0; i < N; i += 16) _mm512_storeu_ps(o.y + m * N + i, _mm512_add_ps(_mm512_loadu_ps(o.y + m * N + i), _mm512_loadu_ps(o.x + m * N + i)));
        }, [&](int j) { for (int m = 0; m < rows; m++) memcpy(e.HP + (size_t)m * RANK + 16 * SET * j, o.y + (size_t)m * 16 * SET, (size_t)64 * SET); }, [&] {});
        // exact scores: of the sets that the first look has chosen, or of all words
        if (d.looked) stages.run(t, EXACT, n_some, 0, [&](int i) {
            const Set s = some[i];                                                // of a later draft, if this thread comes late: any strips of the matrix will do
            if (s.first < 0 || s.strips <= 0 || s.first + s.strips > s.a->strips()) return;
            sweep(SYMBOLS, s.a->w, s.first, s.strips, in, rows, o.y, 512);
        }, [&](int i) {
            const Set &s = some[i];
            for (int m = 0; m < rows; m++) e.best[t][m].add(o.y + (size_t)m * 512, s.at + 16 * s.first, 16 * s.strips);
        }, [&] { f.stamp(11); });
        else {
            const Cut &c = cut(e.head_step);
            stages.run(t, EXACT, (int)c.all.size(), c.from, [&](int i) {
                const Piece &p = c.all[i];
                sweep(SYMBOLS, p.a->w, p.first, p.strips, in, rows, o.y, 512);
            }, [&](int i) {
                const Piece &p = c.all[i];
                for (int m = 0; m < rows; m++) e.best[t][m].add(o.y + (size_t)m * 512, p.at + 16 * p.first, 16 * p.strips);
            }, [&] { if (c.disk) e.stream.done(c.disk); f.stamp(11); });
        }
        // the best of all threads, and their rows of the table of pairs
        const bool ended = stages.run(t, MERGE, rows, 0, [](int) {}, [&](int i) {
            auto &a = e.level[i];
            e.merge(i, TOP, a.id, a.own, ALL);
            for (int k = 0; k < TOP; k++) _mm_prefetch((const char *)e.book[1] + (size_t)a.id[k] * RANK, _MM_HINT_T0);
            for (int k = 0; k < TOP; k++) memcpy(a.row[k], e.book[1] + (size_t)a.id[k] * RANK, RANK), a.scale[k] = e.bscale[1][a.id[k]];
        }, [&] { f.stamp(12); });
        if (ended) e.pool.end_free(d.job);
    }
    // The sets of the output matrix that hold one of the best words of the first look, as Engine::choose. By the thread that ends the stage before
    void choose(int rows) {
        const int sets = (int)((e.head.strips() + SET - 1) / SET), all = sets + (int)((e.head2.strips() + SET - 1) / SET);
        std::vector<uint8_t> in(all);
        std::vector<float> v;
        for (int m = 0; m < rows; m++) {
            v.clear();
            for (int t = 0; t < ALL; t++) v.insert(v.end(), e.best[t][m].v, e.best[t][m].v + e.best[t][m].n);
            std::nth_element(v.begin(), v.begin() + e.look[m] - 1, v.end(), std::greater<float>());
            const float low = v[e.look[m] - 1];
            for (int t = 0; t < ALL; t++) for (int i = 0; i < e.best[t][m].n; i++) if (e.best[t][m].v[i] >= low) {
                const int r = e.row_of(e.best[t][m].id[i]);
                in[r < e.head.n_out ? r / (16 * SET) : sets + (r - e.head.n_out) / (16 * SET)] = 1;
            }
        }
        int n = 0;
        for (int s = 0; s < all && n < S::MOST; s++) if (in[s]) {
            const bool second = s >= sets;
            const Matrix &a = second ? e.head2 : e.head;
            const int first = (second ? s - sets : s) * SET;
            some[n++] = {&a, first, (int)std::min((long)SET, a.strips() - first), second ? e.head.n_out : 0};
        }
        n_some = n;
    }
};
