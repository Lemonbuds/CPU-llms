// The drafter: a head for the word after the next one (MTP), built by the makers of the three-value model and part of its file, with 4 bits a weight.
//
// It is one more layer with attention. From the newest word and the state from which the big model drew that word it makes a state of its own, and from that the
// output matrix makes the scores of the word after it. With that word and that state it goes on, so every guess knows the ones before it. It keeps keys and
// values for the newest words of the text; those of a guess are made anew when the big model's state for its place is known (see). It chooses among the words that
// are frequent in English and code and those that the text has had already (Short).
#pragma once
#include "../inkling/attend.h"
#include "../inkling/draw.h"
#include "../inkling/panels.h"
#include "../inkling/stages.h"
#include "../inkling/triple.h"
#include "rotate.h"

enum { LEVELS = FEW - 1 };                                                         // guesses of the head for a pass, at most
// A part of the output matrix: the most frequent words, then the other words of the text, the oldest of which make room for new ones.
struct Short {
    enum { ROWS = 128, FREQUENT = 40960, SEEN = 4096, ALL = FREQUENT + SEEN }; uint8_t *w = 0; const uint8_t *head = 0; int word[ALL], place[WORDS], added = 0;
    void take(int k, int new_word) {                                              // row k becomes a copy of the word's row; two rows share the bytes with the codes, eight those with the signs
        const size_t panel = panel_of(TRIPLE, D); const uint8_t *from = head + new_word / ROWS * panel; uint8_t *to = w + k / ROWS * panel; const int a = new_word % ROWS, b = k % ROWS;
        for (int g = 0; g < D / 128; g++, from += TRIPLE_LINES * 64, to += TRIPLE_LINES * 64) {
            memcpy(to + 2 * b, from + 2 * a, 2);
            for (int v = 0; v < TRIPLE_STEPS; v++) for (int j = 0; j < 4; j++) {
                const uint8_t *x = from + 256 + 320 * v; uint8_t *y = to + 256 + 320 * v; const auto copy = [](const uint8_t &x, uint8_t &y, int mask, int from_bit, int to_bit) { y = (uint8_t)((y & ~(mask << to_bit)) | (x >> from_bit & mask) << to_bit); };
                copy(x[sign_at(a % 16, j)], y[sign_at(b % 16, j)], 1, a / 16, b / 16); copy(x[64 + a / 32 * 64 + code_at(a % 16, j)], y[64 + b / 32 * 64 + code_at(b % 16, j)], 15, a / 16 % 2 * 4, b / 16 % 2 * 4);
            }
        }
        word[k] = new_word, place[new_word] = k;
    }
    void open(const uint8_t *head_, const int *frequent) {
        head = head_; w = (uint8_t *)big(ALL / ROWS * panel_of(TRIPLE, D)); for (int &p : place) p = -1; for (int &x : word) x = -1;
        std::vector<std::thread> th; for (int t = 0; t < T; t++) th.emplace_back([&, t] { for (int k = FREQUENT / ROWS * t / T * ROWS; k < FREQUENT / ROWS * (t + 1) / T * ROWS; k++) take(k, frequent[k]); }); for (auto &t : th) t.join();
    }
    void see(const int *tokens, int n) { for (int i = 0; i < n; i++) if (tokens[i] < WORDS && place[tokens[i]] < 0) { const int k = FREQUENT + added++ % SEEN; if (word[k] >= 0) place[word[k]] = -1; take(k, tokens[i]); } }
    void clear() { for (int k = FREQUENT; k < ALL; k++) if (word[k] >= 0) place[word[k]] = -1, word[k] = -1; added = 0; }
    int panels() const { return (FREQUENT + std::min(added, (int)SEEN) + ROWS - 1) / ROWS; }
};
struct Next {
    enum { RING = 4096, SIGHT = 2048, ROWS = NMAX + 32, PIECE = 16 };             // slots of the keys and values; how many of them a guess sees; rows of a buffer; panels that are a piece of work
    struct Desk { alignas(64) float y[(size_t)ROWS * 2 * HD], k[(size_t)ROWS * HD], u[2 * D]; List part; Stages::Stage of; }; Desk *desk[T];      // of a thread: what its lots give before it is put into its place; part: the best words that it has seen in stage `of`
    bool on = false; Short words; const float *word_norm, *state_norm, *norm, *q_norm, *k_norm, *norm_ff, *last_norm; Matrix join, q, k, v, out, gate, up, down; KV kv[KVS]; double spent[8] = {};
    Acts both, in, heads, wide; Sums last; Room *room[T]; float *x, *y, *add; alignas(64) float before[D] = {}, state[D]; List list[LEVELS];       // before: the big model's state at the newest position of the context; state: the head's own after the last guess
    // The file of convert_next.py: the vectors in the order of their names here, then the matrices.
    static constexpr size_t START = ((5 * D + 2 * HD) * 4 + 4095) / 4096 * 4096;
    static constexpr size_t bytes() { return START + (size_t)(2 * D * (D / 16) + D * ((2 * INNER + 2 * KVS * HD + 2 * FF) / 16) + INNER * (D / 16) + FF * (D / 16)) / 64 * FOUR; }
    void open(Arena &A, const uint8_t *file, const uint8_t *output, const int *frequent) {
        const float *f = (const float *)file; for (const float **p : {&word_norm, &state_norm, &norm, &norm_ff, &last_norm}) *p = f, f += D; for (const float **p : {&q_norm, &k_norm}) *p = f, f += HD;
        const uint8_t *w = file + START; const auto matrix = [&](Matrix &m, int rows, int inputs) { m = {w, FOUR, rows / 16, inputs}; w += (size_t)rows / 16 * (inputs / 64) * FOUR; };
        matrix(join, D, 2 * D), matrix(q, 2 * INNER, D), matrix(k, KVS * HD, D), matrix(v, KVS * HD, D), matrix(out, D, INNER), matrix(gate, FF, D), matrix(up, FF, D), matrix(down, D, FF);
        both.make(A, 2 * D), in.make(A, D), heads.make(A, INNER), wide.make(A, FF), last.make(A, D, 1); for (KV &c : kv) c.make(A, RING); x = (float *)big((size_t)ROWS * D * 4), y = A.take<float>(2 * FF), add = A.take<float>(D);
        for (int t = 0; t < T; t++) { desk[t] = (Desk *)big(sizeof(Desk)); room[t] = (Room *)big(sizeof(Room)); for (Query &q : room[t]->query) q.sink = -1e30f; } words.open(output, frequent); on = true;
    }
    static void turned(const float *x, const float *w, int pos, float *y) {       // norm and rotation of a head of queries or keys
        rms(x, y, HD, w); for (int j = 0; j < ROPED; j++) { const double a = pos * pow(1e7, -j / (double)ROPED); const float c = cos(a), s = sin(a), u = y[j], v = y[ROPED + j]; y[j] = u * c - v * s, y[ROPED + j] = v * c + u * s; }
    }
    static void grow(float *x, const float *y) { for (int i = 0; i < D; i += 16) _mm512_storeu_ps(x + i, _mm512_add_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i))); }
    enum { ONE_JOIN = 1, ASK, KEEP, LOOK, OUT, OPEN, DOWN, WORD, SEE, KINDS = SEE + 4 * (FEW + 2) };      // kinds of lots; those of see, for every number of positions: SEE and on

    // The text has gone on with n words from position p0. states [n][D]: those of the big model after each of them; word(i, x): the embedding of word i. All threads.
    template <class F> void see(Stages &G, int t, int p0, int n, const float *states, F &&word) {
        Desk &E = *desk[t]; const int kind = SEE + 4 * std::min(n, FEW + 1); G.once(t, [&] { both.wide = in.wide = n > 16; });
        G.run(t, kind, n, [&](int i) { alignas(64) float e[D]; word(i, e); rms(e, E.u, D, word_norm), rms(i ? states + (size_t)(i - 1) * D : before, E.u + D, D, state_norm); }, [&](int i) { both.put(i, E.u, 0, D), both.put(i, E.u + D, D, D); });
        G.run(t, kind + 1, D / HD, [&](int c) { join.times(both, PIECE * c, PIECE * c + PIECE, n, E.y, HD); }, [&](int c) { for (int i = 0; i < n; i++) memcpy(x + (size_t)i * D + HD * c, E.y + (size_t)i * HD, HD * 4); });
        G.run(t, kind + 2, n, [&](int i) { rms(x + (size_t)i * D, E.u, D, norm); }, [&](int i) { in.put(i, E.u, 0, D); });
        G.run(t, kind + 3, KVS, [&](int g) {                                            // the keys and values of a key head
            k.times(in, PIECE * g, PIECE * g + PIECE, n, E.y, 2 * HD); v.times(in, PIECE * g, PIECE * g + PIECE, n, E.y + HD, 2 * HD); for (int i = 0; i < n; i++) turned(E.y + (size_t)i * 2 * HD, k_norm, p0 + i, E.k + (size_t)i * HD);
        }, [&](int g) { for (int i = 0; i < n; i++) kv[g].put(p0 + i, E.k + (size_t)i * HD, E.y + ((size_t)i * 2 + 1) * HD); }, [&] { memcpy(before, states + (size_t)(n - 1) * D, D * 4); });
    }
    // What could follow the word at position `at`: list[l]. l: guesses of this pass that came before; word(x): the word's embedding. All threads.
    template <class F> void guess(Stages &G, int t, int at, int l, const float *signs, F &&word) {
        Desk &E = *desk[t]; double clock = now(); const auto lap = [&](int k) { if (!t) { const double c = now(); spent[k] += c - clock; clock = c; } }; static_assert(PIECE * 16 == HD, "a piece of a matrix gives the numbers of a head");
        const auto head = [&](const Matrix &m, const Acts &x, int c) { m.times(x, PIECE * c, PIECE * c + PIECE, 1, E.y, 0); };      // the numbers of a head from a row of a matrix
        const auto to = [&](float *y) { return [&E, y](int c) { memcpy(y + HD * c, E.y, HD * 4); }; };
        G.once(t, [&] { alignas(64) float e[D], u[D]; both.wide = in.wide = heads.wide = wide.wide = false; word(e); rms(e, u, D, word_norm), both.put(0, u, 0, D), rms(l ? state : before, u, D, state_norm), both.put(0, u, D, D); });
        G.run(t, ONE_JOIN, D / HD, [&](int c) { head(join, both, c); }, to(x), [&] { alignas(64) float u[D]; rms(x, u, D, norm); in.put(0, u, 0, D); }); lap(0);
        G.run(t, ASK, 2 * HEADS + 2 * KVS, [&](int c) { if (c < 2 * HEADS) head(q, in, c); else head(c < 2 * HEADS + KVS ? k : v, in, (c - 2 * HEADS) % KVS); }, to(y)); lap(1);
        G.run(t, KEEP, KVS, [&](int g) { turned(y + (2 * HEADS + g) * HD, k_norm, at, E.k); }, [&](int g) { kv[g].put(at, E.k, y + (2 * HEADS + KVS + g) * HD); });
        G.run(t, LOOK, KVS, [&](int g) {
            Room &R = *room[t]; alignas(64) float a[16 * HD]; const float *open = y + (size_t)g * EACH * 2 * HD; for (int r = 0; r < EACH; r++) turned(open + r * 2 * HD, q_norm, at, a + r * HD), R.query[r].pos = at; attend(R, kv[g], a, EACH, SIGHT, E.y);
            for (int r = 0; r < EACH; r++) for (int d = 0; d < HD; d += 16) _mm512_store_ps(E.y + r * HD + d, _mm512_mul_ps(_mm512_load_ps(E.y + r * HD + d), sigmoid512(_mm512_loadu_ps(open + (2 * r + 1) * HD + d))));
        }, [&](int g) { heads.put(0, E.y, g * EACH * HD, EACH * HD); }); lap(2);
        G.run(t, OUT, D / HD, [&](int c) { head(out, heads, c); }, to(add), [&] { alignas(64) float u[D]; grow(x, add); rms(x, u, D, norm_ff); in.put(0, u, 0, D); }); lap(3);
        G.run(t, OPEN, 2 * FF / HD, [&](int c) { head(c < FF / HD ? gate : up, in, c % (FF / HD)); }, to(y), [&] { for (int i = 0; i < FF; i += 16) { const __m512 g = _mm512_loadu_ps(y + i); _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(g, sigmoid512(g)), _mm512_loadu_ps(y + FF + i))); } wide.put(0, y, 0, FF); }); lap(4);
        G.run(t, DOWN, D / HD, [&](int c) { head(down, wide, c); }, to(add), [&] { alignas(64) float u[D]; grow(x, add); rms(x, state, D, last_norm); rotate(state, signs, u, D); last.put(0, 0, u, D); }); lap(5);
        const int panels = words.panels();
        G.run(t, WORD, (panels + 4) / 5, [&](int c) { triples(words.w, 5 * c, std::min(5 * c + 5, panels), last, 1, E.y, 640); }, [&](int c) {
            if (E.of != G.stage(t)) { E.of = G.stage(t); for (float &s : E.part.score) s = -1e30f; } const int p = 5 * c, count = std::min(5, panels - p);
            for (int i = 0; i < count * Short::ROWS; i += 16) { const int w = p * Short::ROWS + i; offer(E.part, _mm512_loadu_ps(E.y + i), w, w + 16 <= Short::FREQUENT ? 0xFFFF : _mm512_cmpge_epi32_mask(_mm512_loadu_si512(words.word + w), _mm512_setzero_si512())); }
        }, [&] {                                                                   // the best of all threads that took part
            List &to = list[l]; int from[T] = {}; for (int j = 0; j < TOP; j++) { const Desk *best = 0; int whose = 0; for (int u = 0; u < T; u++) if (const Desk &d = *desk[u]; d.of == G.stage(t) && from[u] < TOP && (!best || d.part.score[from[u]] > best->part.score[from[whose]])) best = &d, whose = u; to.score[j] = best->part.score[from[whose]], to.word[j] = words.word[best->part.word[from[whose]]], from[whose]++; }
        }); lap(6);
    }
    // What it remembers, for saving a context: handed to part(address, bytes).
    template <class F> void parts(int pos, bool reading, F &&part) {
        for (KV &c : kv) { const int slots = std::min(c.ring, (pos + 63) / 64 * 64); part(c.units, (size_t)slots / 64 * UNIT); part(c.ks, (size_t)slots * 4); part(c.vs, (size_t)slots * 4); } part(before, sizeof before);
        Short &S = words; std::vector<int> w(S.word + S.FREQUENT, S.word + S.ALL); int added = S.added; part(&added, 4); part(w.data(), w.size() * 4); if (reading) { S.clear(); for (int i = 0; i < S.SEEN; i++) if (w[i] >= 0) S.take(S.FREQUENT + i, w[i]); S.added = added; }
    }
    void clear() { memset(before, 0, sizeof before); words.clear(); }
};
