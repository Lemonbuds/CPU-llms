// An engine for Ternary Bonsai 2.5 27B, which is Qwen 3.8 27B with weights of three values, on x86 processors with AVX-512 and AMX. It shares the kernels of
// ../inkling. See ../README.md; reference.py says the same in plain NumPy.
#define MODEL_LAYOUT "../bonsai/layout.h"
#include "../inkling/triple.h"
#include "../inkling/attend.h"
#include "older.h"
#include "../inkling/draw.h"
#include "../inkling/echo.h"
#include "../inkling/stages.h"
#include "delta.h"
#include "next.h"
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/stat.h>

enum { READ = SOFT_TILES ? 64 : NMAX,                                             // tokens of a pass that reads a text: without AMX not more than L2 has tables for
       TAIL = 32, SEEN = NMAX + 32, IN_WIDE = MIXED + INNER, OPEN_WIDE = 2 * FF, GROUP = 32 };        // positions whose inputs of the convolution are kept; rows of a buffer; outputs of the matrices `in` and `open`; batches of queries that share a way through the keys
struct Layer { Layout at; const uint8_t *w; const float *norm, *norm_ff, *q_norm, *k_norm, *fade, *shift, *conv; Layer(int l) : at(l) {} };      // q_norm: also that of the DeltaNet's answers; fade, shift: ssm_a and dt_bias
struct State { KV kv[KVS]; Older older[KVS]; Delta delta; float *tail = 0; };          // what a layer remembers; tail: [TAIL][MIXED], the inputs of the convolution of the last positions
// Which guesses are worth a place in the next pass: those that are right with at least the probability that pays for their time at the speed so far. A pass takes
// base + node x positions, in ms, and more for every 1024 tokens of context, and `ask` for every guess that the head makes. That is what a Xeon with four virtual
// cores needs; how much more or less the machine at hand needs is learned from its passes. A guess is right with the probability softmax(sharp x (score +
// known x the random number of the draw)): the less the head knows about a place, the less the number says (checks/drafts.py).
struct Pace {
    float base = 100, node = SOFT_TILES ? 19 : 11.5f, base_far = .43f, node_far = .055f, ask = 6, known[LEVELS], sharp[LEVELS], usual[LEVELS]; bool foresee = true, copies = true, learns = true; double time = 0, words = 0;      // copies: guesses may come from the text itself (Echo); usual: how likely the head's guesses were on average
    double fixed = 1, each = 1, ratio = 1, sum[5] = {};                           // what this machine needs for a pass and for each of its positions, relative to the numbers above; the same for whole passes; sums over the last passes
    Pace() { const float k[4] = {.9f, .7f, .6f, .5f}; for (int l = 0; l < LEVELS; l++) known[l] = k[std::min(l, 3)], sharp[l] = l ? .9f : 1; }
    void start() { time = words = 0; for (float &x : usual) x = .75f; }
    double speed() const { return (words + 10) / (time + 1000); }                  // words in a ms
    double pass(int pos) const { return base + base_far * pos / 1024; }
    double place(int pos) const { return node + node_far * pos / 1024; }
    double least(int pos) const { return each * place(pos) * speed(); }
    double cost(int pos, int n) const { return fixed * pass(pos) + n * each * place(pos); }
    void spend(int pos, int n, int asked, int kept) { words += kept, time += cost(pos, n) + asked * ask; }
    // A pass of n positions took so many ms, the guesses before it `asking`. Least squares over about the last 50 passes, with a few that keep the proportions where all have the same length.
    void learn(int pos, int n, double ms, int asked, double asking) {
        if (!learns) return; if (asked) ask += .05f * (float)(std::min(asking / asked, 4. * ask) - ask); const double u = pass(pos), v = n * place(pos); ms = std::min(ms, 2 * (fixed * u + each * v)); ratio += .05 * (ms / (u + v) - ratio);
        const double now[5] = {u * u, u * v, v * v, u * ms, v * ms}; for (int i = 0; i < 5; i++) sum[i] = .98 * sum[i] + now[i]; const double w = u * place(pos), a = sum[0] + 3 * u * u, b = sum[1], c = sum[2] + 3 * w, y = sum[3] + 3 * u * u * ratio, z = sum[4] + 3 * w * ratio, d = a * c - b * b;
        fixed = std::max(.1 * ratio, (y * c - z * b) / d), each = std::max(.1 * ratio, (z * a - y * b) / d);
    }
    // How much of a difference in the head's scores counts when its guess is judged. What it is wrong by does not depend on the temperature, so a low one makes its scores look more certain than they are.
    float trust(int l, float temperature) const { return sharp[l] * (temperature > 0 ? std::min(1.f, .8f * temperature) : 1); }
};
struct Bonsai {
    Pool pool; Arena arena; std::vector<Layer> layer; State state[LAYERS]; const uint8_t *words, *head; const float *signs[3], *out_norm; int n_ctx, pos = 0; double spent[24] = {}; float *trace = 0;
    // of the current pass
    const int *tokens; int n, want; float *logits, *x, *h, *y, *add, *rates, *turns, *last; uint16_t *h16; Inputs in, out, down;      // x: the state; h: normalised; y: outputs of a large matrix; add: what a part gives; rates: alpha and beta; turns: cosines and sines
    Room *room[T]; OlderRoom *older_room[T]; OlderBatch *older_batch[T]; struct Desk *desk[T]; struct Page *page[T]; Stages stages; int read = 0; const struct Few *begun[KVS]; struct Part *part; float *x2;      // desk, page: what a thread works out before it is put into its place, in a pass that writes and in one that reads; read: positions of the last one that read; begun: the queries of a key head, with the newest slots added up; part: what the older slots add to them, in pieces; x2: the state again, by turns with x
    // drawing and guessing
    const Taste *taste = 0; int choice[FEW]; Mass mass[FEW][WORDS / 640]; float *all = 0; int chain[FEW], guesses = 0, asked = 0, kept = 0; double asking = 0, took = 0; bool sure = false, brief = false, fresh[FEW] = {}; Seen seen; Next next; Pace pace; Echo echo;      // asked: guesses that the head has made for this pass; asking, took: the ms that they and the pass took; sure: the text repeats itself, and the head has nothing to add; brief: nothing will ask for the states of this pass, neither for logits nor for the head: it ends with the keys and values of the last layer; seen: the words of the reply and of the chain, where the taste asks for them; fresh: this word of the chain is new there
};

static void word(const Bonsai &m, int token, float *x) {                          // a row of the embeddings, which lies as in the GGUF file: 128 weights in 28 bytes
    static const auto digit = [](int b, int n) { static const int power[5] = {1, 3, 9, 27, 81}; return (float)(((b * power[n]) & 255) * 3 >> 8) - 1; }; alignas(64) float y[D]; const uint8_t *p = m.words + (size_t)token * (D / 128) * 28;
    for (float *w = y; w < y + D; w += 128, p += 28) { const float s = _cvtsh_ss(*(const uint16_t *)(p + 26)); for (int n = 0; n < 5; n++) { for (int i = 0; i < 16; i++) w[16 * n + i] = digit(p[i], n) * s; for (int i = 0; i < 8; i++) w[80 + 8 * n + i] = digit(p[16 + i], n) * s; if (n < 4) for (int i = 0; i < 2; i++) w[120 + 2 * n + i] = digit(p[24 + i], n) * s; } }
    rotate(y, m.signs[0], x, D, true);
}
AI __m512 silu(__m512 x) { return _mm512_mul_ps(x, sigmoid512(x)); }
// Panels [from, to) of a matrix times all rows of x: y [n][ys].
AI void times(const Bonsai &m, const uint8_t *w, int from, int to, const Inputs &x, float *y, size_t ys) { x.times(w, from, to, m.n, y + from * 128, ys); }

static void turned(const Bonsai &m, const float *x, const float *w, int i, float *to) {      // norm and rotation of a head of queries or keys at position i of the pass
    rms(x, to, HD, w); const float *a = m.turns + (size_t)i * 2 * ROPED;
    for (int d = 0; d < ROPED; d += 16) { const __m512 u = _mm512_loadu_ps(to + d), v = _mm512_loadu_ps(to + ROPED + d), c = _mm512_loadu_ps(a + d), s = _mm512_loadu_ps(a + ROPED + d); _mm512_storeu_ps(to + d, _mm512_fmsub_ps(u, c, _mm512_mul_ps(v, s))); _mm512_storeu_ps(to + ROPED + d, _mm512_fmadd_ps(v, c, _mm512_mul_ps(u, s))); }
}
// Queries of key head g with the newest slots added up: those of the pass from `from` on, in batches. Returns how many batches.
template <int N> struct Begun { enum { MOST = N }; Query query[N]; alignas(64) float q[N * HD], out[N * HD]; Batch batch[(N + 15) / 16]; Hope hope[(N + 15) / 16]; };
template <int N> static int begin(const Bonsai &m, const Layer &L, const State &S, int t, int g, int from, int queries, Begun<N> &G) {
    for (int r = 0; r < queries; r++) { const int i = (from + r) / EACH, h = g * EACH + (from + r) % EACH; G.query[r].pos = m.pos + i, G.query[r].sink = -1e30f; turned(m, m.y + (size_t)i * IN_WIDE + h * 2 * HD, L.q_norm, i, G.q + r * HD); }
    int count = 0; for (int e = 0; e < queries; e += 16) begin(G.batch[count++], G.query + e, G.q + e * HD, std::min(16, queries - e), WINDOW, G.out + e * HD, true); sweep(*m.room[t], S.kv[g], G.batch, count);
    for (int i = 0; i < count; i++) begin(m.older_batch[t][i], G.batch[i], S.older[g]); foresee(*m.older_room[t], S.older[g], G.batch, m.older_batch[t], count, G.hope); return count;
}
// What a head answers to a query, through its gate: from the `out` of query r of key head g.
AI void give(const Bonsai &m, int g, int r, const float *out, float *to) { const float *open = m.y + (size_t)(r / EACH) * IN_WIDE + (g * EACH + r % EACH) * 2 * HD + HD; for (int d = 0; d < HD; d += 16) _mm512_storeu_ps(to + d, _mm512_mul_ps(_mm512_load_ps(out + d), sigmoid512(_mm512_loadu_ps(open + d)))); }
// What the positions [at, at + n) of a pass, at most ROOM, ask the three states of key g, what they tell them, and what they get back.
struct Asked {
    enum { R = Delta::ROOM }; alignas(64) float q[R][SIZE], k[R][SIZE], v[3][R][SIZE], o[3][R][SIZE], fade[R][3], trust[R][3]; const float *from_v[R][3]; float *to[R][3];
    void open(const Bonsai &m, const Layer &L, const State &S, int g, int at, int n) {
        const auto mixed = [&](int i, int at, float *to) {                         // the convolution over this and the last three positions, channels [at, at + SIZE)
            static const float zero[SIZE] = {}; const float *x[4]; for (int j = 0; j < 4; j++) { const int p = i - 3 + j; x[j] = p >= 0 ? m.y + (size_t)p * IN_WIDE + at : m.pos + p < 0 ? zero : S.tail + (size_t)((m.pos + p) % TAIL) * MIXED + at; }
            for (int c = 0; c < SIZE; c += 16) { __m512 s = _mm512_mul_ps(_mm512_loadu_ps(x[0] + c), _mm512_loadu_ps(L.conv + at + c)); for (int j = 1; j < 4; j++) s = _mm512_fmadd_ps(_mm512_loadu_ps(x[j] + c), _mm512_loadu_ps(L.conv + (size_t)j * MIXED + at + c), s); _mm512_storeu_ps(to + c, silu(s)); }
        };
        const auto unit = [](float *x, float f) { const __m512 k = _mm512_set1_ps(f / sqrtf(squares(x, SIZE) + 1e-6f)); for (int c = 0; c < SIZE; c += 16) _mm512_store_ps(x + c, _mm512_mul_ps(_mm512_load_ps(x + c), k)); };
        for (int i = 0; i < n; i++) {
            mixed(at + i, g * SIZE, q[i]), unit(q[i], 1 / 11.3137085f), mixed(at + i, (KEYS + g) * SIZE, k[i]), unit(k[i], 1); const float *r = m.rates + (size_t)(at + i) * 2 * VALUES;
            for (int h = 0; h < 3; h++) { const int e = 16 * h + g; mixed(at + i, (2 * KEYS + e) * SIZE, v[h][i]); from_v[i][h] = v[h][i], to[i][h] = o[h][i]; fade[i][h] = r[e], trust[i][h] = r[VALUES + e]; }
        }
    }
    void gates(const Bonsai &m, const Layer &L, int g, int at, int n) {            // the answers, normalised, through their gates
        for (int i = 0; i < n; i++) for (int h = 0; h < 3; h++) { const float *gate = m.y + (size_t)(at + i) * IN_WIDE + MIXED + (16 * h + g) * SIZE; float *y = o[h][i]; rms(y, y, SIZE, L.q_norm); for (int d = 0; d < SIZE; d += 16) _mm512_store_ps(y + d, _mm512_mul_ps(_mm512_load_ps(y + d), silu(_mm512_loadu_ps(gate + d)))); }
    }
    void give(Bonsai &m, int g, int at, int n) const { for (int i = 0; i < n; i++) for (int h = 0; h < 3; h++) memcpy(m.h + (size_t)(at + i) * INNER + (3 * g + h) * SIZE, o[h][i], SIZE * 4); }
};
static void remember(const Bonsai &m, State &S, int g) {                           // the inputs of the convolution, for the next pass
    for (int i = std::max(0, m.n - TAIL); i < m.n; i++) for (int part : {g, KEYS + g, 2 * KEYS + g, 3 * KEYS + g, 4 * KEYS + g}) memcpy(S.tail + (size_t)((m.pos + i) % TAIL) * MIXED + part * SIZE, m.y + (size_t)i * IN_WIDE + part * SIZE, SIZE * 4);
}
// alpha and beta of the DeltaNet, 16 numbers from i on: what a state keeps, exp(ssm_a log(1 + e^r)), and what it learns
AI __m512 rate(const Layer &L, int i, __m512 r) { return i < VALUES ? exp512(_mm512_mul_ps(_mm512_loadu_ps(L.fade + i), softplus512(_mm512_add_ps(r, _mm512_loadu_ps(L.shift + i))))) : sigmoid512(r); }
static void turns(int pos, float *c) { for (int j = 0; j < ROPED; j++) { const double v = pos * pow(1e7, -j / (double)ROPED); c[j] = cos(v), c[ROPED + j] = sin(v); } }

// ---- what a thread works out for a lot before it is put into its place (Stages)
struct Few : Begun<FEW * EACH> { enum { BATCHES = (MOST + 15) / 16 }; int count; };                                    // the queries of a key head in a pass that writes
struct Part { alignas(64) float out[Few::BATCHES][16 * HD]; float ref[Few::BATCHES][16], total[Few::BATCHES][16]; };      // what one piece of the older slots adds to them; each piece knows only the weights of the newest slots and its own, so the result does not depend on who does what
struct Desk {
    alignas(64) float y[SEEN * 640], x[D], z[TURN], h[TURN], u[TURN], k[FEW][HD], turn[2 * ROPED]; Asked asked; Walked walked; Few begun[KVS]; Part part; Batch batch[Few::BATCHES]; Found here[FEW], found[FEW]; Best best[FEW]; Stages::Stage of = 0;      // y: outputs of a matrix; here: the best word of a lot; found, best: of all lots that this thread has put into place in stage `of`
    Desk() { walked.make(); }
};
// The same for a pass that reads a text.
struct Page {
    enum { SOME = 8 }; typedef Begun<GROUP * 16> Lot; alignas(64) float x[SOME][D], h[SOME][D], u[SOME][FF], turn[SOME][2 * ROPED], k[NMAX][HD], rates[NMAX][16], said[NMAX][3][SIZE]; Lot lot; Asked asked; Copied states; Held held;      // said: what the DeltaNets answer
    Page() { states.make(); }
};
// The scores of all words after the last `want` positions, whose inputs are ready, and what is drawn from them.
static void choose(Bonsai &m, int t, int kind) {
    const int want = m.want, p1 = m.pos + m.n - want; Stages &G = m.stages; Desk &E = *m.desk[t]; const Taste *const taste = m.taste; const bool draws = taste && taste->plain(), lists = taste && taste->listed(); if (!want || !(m.logits || draws || lists)) return;
    G.run(t, kind, WORDS / 640, [&](int c) {
        m.in.times(m.head, 5 * c, 5 * c + 5, want, E.y, 640);
        for (int i = 0; i < want; i++) {
            float *y = E.y + (size_t)i * 640; if (taste && taste->presence) m.seen.soften(y, 640 * c, 640, p1 + i, taste->presence); if (!draws) continue; Found &b = E.here[i]; b = {-1e30f, WORDS}; const Dice dice(taste->seed, p1 + i + 1); const __m512 heat = _mm512_set1_ps(taste->temperature > 0 ? 1 / taste->temperature : 1);
            for (int k = 0; k < 640; k += 16) { __m512 u = _mm512_loadu_ps(y + k); if (taste->temperature > 0) u = _mm512_fmadd_ps(u, heat, Dice::numbers(dice, sixteen(640 * c + k))); best_of(b, u, 640 * c + k, 0xFFFF); }
        }
    }, [&](int c) {
        if (E.of != G.stage(t)) { E.of = G.stage(t); for (Found &b : E.found) b = {-1e30f, WORDS}; if (lists) for (Best &b : E.best) b.n = 0, b.most = taste->top_k; }
        for (int i = 0; i < want; i++) { const float *y = E.y + (size_t)i * 640; if (m.logits) memcpy(m.logits + (size_t)i * WORDS + 640 * c, y, 640 * 4); if (lists) m.mass[i][c] = E.best[i].see(y, 640 * c, 640, taste->temperature); if (draws && before(E.here[i], E.found[i])) E.found[i] = E.here[i]; }
    }, [&] {
        const Desk *d[T]; int n = 0; for (const Desk *x : m.desk) if (x->of == G.stage(t)) d[n++] = x;      // the threads that took part
        if (lists) for (int i = 0; i < want; i++) { const Best *b[T]; for (int u = 0; u < n; u++) b[u] = &d[u]->best[i]; m.choice[i] = draw(b, n, m.mass[i], WORDS / 640, *taste, p1 + i + 1); }
        if (draws) for (int i = 0; i < want; i++) { Found b = d[0]->found[i]; for (int u = 1; u < n; u++) if (before(d[u]->found[i], b)) b = d[u]->found[i]; m.choice[i] = b.word; }
    });
}
// A pass that writes: at most FEW positions. The results of all lots wait on the desks until they are put into their places, so no thread waits for another one.
enum { WRITING = Next::KINDS + 15 * (FEW + 1) };                                                       // kinds of lots up to here, in Stages
static void write_words(Bonsai &m, int t) {
    enum { TOKEN, ROW, IN, STATE, KEYS_, BEGIN, OLDER, END, INNER_, OUT, OPEN, BEND, DOWN, LAST, HEAD, STAGES }; static_assert(Next::KINDS + STAGES * (FEW + 1) == (int)WRITING, "");
    const int n = m.n, p0 = m.pos, f = n - m.want; Stages &G = m.stages; Desk &E = *m.desk[t]; double clock = now(); const auto lap = [&](int k) { if (!t) { const double c = now(); m.spent[k] += c - clock; clock = c; } }; const auto kind = [n](int stage) { return Next::KINDS + stage * (FEW + 1) + n; };
    // `panels` panels of a matrix are a lot
    const auto product = [&](int stage, const uint8_t *w, const Inputs &in, int all, int panels, float *y, size_t ys) {
        const int rows = panels * 128; G.run(t, kind(stage), all / panels, [&](int c) { in.times(w, panels * c, panels * c + panels, n, E.y, rows); }, [&](int c) { for (int i = 0; i < n; i++) memcpy(y + i * ys + rows * c, E.y + i * rows, rows * 4); });
    };
    // x = x + add, and that normalised and rotated: what the next matrix multiplies. In pieces of TURN numbers, because there may be fewer positions than threads.
    const float *x = m.x; const auto row = [&](int stage, const float *add, const float *norm, auto &&keep) {
        float *to = add && x == m.x ? m.x2 : m.x;
        G.run(t, kind(stage), n * (D / TURN), [&](int c) {
            const int b = c % (D / TURN) * TURN; const size_t at = (size_t)(c / (D / TURN)) * D; const auto sum = [&](int j) { const __m512 v = _mm512_loadu_ps(x + at + j); return add ? _mm512_add_ps(v, _mm512_loadu_ps(add + at + j)) : v; };
            __m512 s = _mm512_setzero_ps(); for (int j = 0; j < D; j += 16) { const __m512 v = sum(j); s = _mm512_fmadd_ps(v, v, s); } const __m512 k = _mm512_set1_ps(1 / sqrtf(_mm512_reduce_add_ps(s) / D + 1e-6f));
            for (int j = 0; j < TURN; j += 16) { const __m512 v = sum(b + j); _mm512_store_ps(E.z + j, v); _mm512_store_ps(E.h + j, _mm512_mul_ps(_mm512_mul_ps(v, k), _mm512_loadu_ps(norm + b + j))); } rotate(E.h, m.signs[0] + b, E.u, TURN);
        }, [&](int c) { const int i = c / (D / TURN), b = c % (D / TURN) * TURN; if (add) memcpy(to + (size_t)i * D + b, E.z, sizeof E.z); keep(i, b); }); if (add) x = to;
    };
    G.run(t, kind(TOKEN), n, [&](int i) { word(m, m.tokens[i], E.x), turns(p0 + i, E.turn); }, [&](int i) { memcpy(m.x + (size_t)i * D, E.x, sizeof E.x), memcpy(m.turns + (size_t)i * 2 * ROPED, E.turn, sizeof E.turn); }, [&] { for (Inputs *x : {&m.in, &m.out, &m.down}) x->open(n, FEW); }); lap(0);
    for (int l = 0; l < LAYERS; l++) {
        const Layer &L = m.layer[l]; State &S = m.state[l]; const bool looks = attends(l); const auto trace = [&](int l, int i, int b) { if (m.trace) memcpy(m.trace + ((size_t)l * n + i) * D + b, E.z, sizeof E.z); };
        row(ROW, l ? m.add : 0, L.norm, [&](int i, int b) { m.in.few.put(i, b, E.u, TURN); if (!looks) for (int j = 0; j < TURN; j += 32) _mm512_storeu_si512(m.h16 + (size_t)i * D + b + j, bf16(E.h + j)); if (l) trace(l - 1, i, b); }); lap(1);
        const int pieces = L.at.panels / 2; G.run(t, kind(IN), pieces + (looks ? 0 : 2 * VALUES / 16), [&](int c) {
            if (c < pieces) { m.in.times(L.w + L.at.in, 2 * c, 2 * c + 2, n, E.y, 256); return; } const int g = c - pieces; const uint16_t *w = (const uint16_t *)(L.w + L.at.rate) + (size_t)g * 16 * D;
            for (int i = 0; i < n; i++) { const int32_t *f = (const int32_t *)(m.h16 + (size_t)i * D); __m512 s[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()}; for (int j = 0; j < D / 2; j += 4) for (int k = 0; k < 4; k++) s[k] = _mm512_dpbf16_ps(s[k], (__m512bh)_mm512_loadu_si512(w + (j + k) * 32), (__m512bh)_mm512_set1_epi32(f[j + k])); _mm512_store_ps(E.y + 16 * i, rate(L, 16 * g, _mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])))); }
        }, [&](int c) { if (c < pieces) for (int i = 0; i < n; i++) memcpy(m.y + (size_t)i * IN_WIDE + 256 * c, E.y + i * 256, 1024); else for (int i = 0; i < n; i++) memcpy(m.rates + (size_t)i * 2 * VALUES + 16 * (c - pieces), E.y + 16 * i, 64); }); lap(2);
        if (!looks) {
            G.run(t, kind(STATE), KEYS, [&](int g) { Asked &A = E.asked; A.open(m, L, S, g, 0, n); walk(S.delta, E.walked, g, n, A.q, A.k, A.from_v, A.fade, A.trust, A.to); A.gates(m, L, g, 0, n); }, [&](int g) { E.asked.give(m, g, 0, n), keep_walk(S.delta, E.walked, g, n), remember(m, S, g); }, [&] { S.delta.first = 1, S.delta.waiting = n; }); lap(6);
        } else {
            enum { PIECE = 256 }; const int older = std::max(0, p0 + n - WINDOW) / 64, parts = (older + PIECE - 1) / PIECE;      // units before the newest slots, in pieces that are a lot each
            G.run(t, kind(KEYS_), KVS, [&](int g) { for (int i = 0; i < n; i++) turned(m, m.y + (size_t)i * IN_WIDE + 2 * INNER + g * HD, L.k_norm, i, E.k[i]); }, [&](int g) { for (int i = 0; i < n; i++) { const float *v = m.y + (size_t)i * IN_WIDE + 2 * INNER + (KVS + g) * HD; S.kv[g].put(p0 + i, E.k[i], v), S.older[g].put(p0 + i, E.k[i], v); } });
            G.run(t, kind(BEGIN), KVS, [&](int g) { E.begun[g].count = begin(m, L, S, t, g, 0, n * EACH, E.begun[g]); }, [&](int g) { m.begun[g] = &E.begun[g]; }); lap(5);      // these stay on the desk
            if (parts) G.run(t, kind(OLDER), KVS * parts, [&](int c) {
                const int g = c / parts, k = parts - 1 - c % parts; const Few &Q = *m.begun[g]; float seen[Few::BATCHES][16]; for (int i = 0; i < Q.count; i++) { Batch &b = E.batch[i]; b = Q.batch[i], b.out = E.part.out[i]; memset(b.out, 0, sizeof E.part.out[i]), memcpy(seen[i], b.total, sizeof seen[i]), memset(b.total, 0, sizeof b.total); }
                sample(*m.older_room[t], S.older[g], E.batch, m.older_batch[t], Q.count, LOTS, Q.hope, k * PIECE, (k + 1) * PIECE, seen);
            }, [&](int c) { Part &P = m.part[c]; for (int i = 0; i < m.begun[c / parts]->count; i++) { const Batch &b = E.batch[i]; memcpy(P.out[i], b.out, (size_t)b.nq * HD * 4), memcpy(P.ref[i], b.ref, sizeof b.ref), memcpy(P.total[i], b.total, sizeof b.total); } }); lap(7);
            G.run(t, kind(END), KVS, [&](int g) {
                const Few &Q = *m.begun[g]; for (int k = 0; k < parts; k++) for (int i = 0; i < Q.count; i++) { const Part &P = m.part[g * parts + k]; const auto ask = [](const void *p, size_t n) { for (size_t l = 0; l < n; l += 64) _mm_prefetch((const char *)p + l, _MM_HINT_T1); }; ask(P.ref[i], 64), ask(P.total[i], 64), ask(P.out[i], (size_t)Q.batch[i].nq * HD * 4); }      // they lie in the caches of other cores: all at once, not one after the other
                for (int i = 0; i < Q.count; i++) {
                    Batch &B = E.batch[0]; B = Q.batch[i], B.out = E.part.out[0]; memcpy(B.out, Q.batch[i].out, (size_t)B.nq * HD * 4);
                    for (int r = 0; r < B.nq; r++) for (int k = 0; k < parts; k++) {
                        const Part &P = m.part[g * parts + k]; const float top = std::max(B.ref[r], P.ref[i][r]), a = same::exp2(B.ref[r] - top), b = same::exp2(P.ref[i][r] - top); B.ref[r] = top, B.total[r] = a * B.total[r] + b * P.total[i][r]; float *o = B.out + r * HD; const float *x = P.out[i] + r * HD;
                        for (int d = 0; d < HD; d += 16) _mm512_storeu_ps(o + d, _mm512_fmadd_ps(_mm512_loadu_ps(x + d), _mm512_set1_ps(b), _mm512_mul_ps(_mm512_loadu_ps(o + d), _mm512_set1_ps(a))));
                    }
                    finish(B); for (int r = 0; r < B.nq; r++) give(m, g, 16 * i + r, B.out + r * HD, E.y + (size_t)(16 * i + r) * HD);
                }
            }, [&](int g) { for (int i = 0; i < n; i++) memcpy(m.h + (size_t)i * INNER + g * EACH * HD, E.y + (size_t)i * EACH * HD, EACH * HD * 4); }); lap(4);
        }
        G.run(t, kind(INNER_), n * (INNER / TURN), [&](int c) { const int b = c % (INNER / TURN) * TURN; rotate(m.h + (size_t)(c / (INNER / TURN)) * INNER + b, m.signs[1] + b, E.u, TURN); }, [&](int c) { m.out.few.put(c / (INNER / TURN), c % (INNER / TURN) * TURN, E.u, TURN); }); lap(8);
        product(OUT, L.w + L.at.out, m.out, D / 128, 1, m.add, D); lap(9);
        row(ROW, m.add, L.norm_ff, [&](int i, int b) { m.in.few.put(i, b, E.u, TURN); }); lap(11);
        product(OPEN, L.w + L.at.open, m.in, 2 * FF / 128, 2, m.y, OPEN_WIDE); lap(12);
        G.run(t, kind(BEND), n * (FF / TURN), [&](int c) {
            const int b = c % (FF / TURN) * TURN; const float *g = m.y + (size_t)(c / (FF / TURN)) * OPEN_WIDE + b; for (int j = 0; j < TURN; j += 16) _mm512_store_ps(E.h + j, _mm512_mul_ps(silu(_mm512_loadu_ps(g + j)), _mm512_loadu_ps(g + FF + j))); rotate(E.h, m.signs[2] + b, E.u, TURN);
        }, [&](int c) { m.down.few.put(c / (FF / TURN), c % (FF / TURN) * TURN, E.u, TURN); }); lap(14);
        product(DOWN, L.w + L.at.down, m.down, D / 128, 1, m.add, D); lap(16);
    }
    row(LAST, m.add, m.out_norm, [&](int i, int b) { memcpy(m.last + (size_t)i * D + b, E.h, sizeof E.h); if (i >= f) m.in.few.put(i - f, b, E.u, TURN); if (m.trace) memcpy(m.trace + ((size_t)(LAYERS - 1) * n + i) * D + b, E.z, sizeof E.z), memcpy(m.trace + ((size_t)LAYERS * n + i) * D + b, E.h, sizeof E.h); }); lap(18);
    choose(m, t, Next::KINDS + HEAD * (FEW + 1) + m.want); lap(19);
}
// A pass that reads a text. Its lots are SOME positions, two panels of a matrix, or what belongs to a key.
static void read_text(Bonsai &m, int t) {
    enum { TOKEN, ROW, IN, KEYS_, LOOK, STATE, INNER_, OUT, OPEN, BEND, DOWN, LAST, HEAD, STAGES, SOME = Page::SOME }; static_assert((int)WRITING + STAGES <= (int)Stages::KINDS, "");
    const int n = m.n, p0 = m.pos, f = n - m.want; Stages &G = m.stages; Page &E = *m.page[t]; double clock = now(); const auto lap = [&](int k) { if (!t) { const double c = now(); m.spent[k] += c - clock; clock = c; } }; const auto row = [](float *p, int i) { return p + (size_t)i * D; };
    const auto some = [&](int stage, auto &&make, auto &&keep, auto &&last) { const auto each = [n](int c, auto &&f) { for (int i = SOME * c; i < std::min(n, SOME * c + SOME); i++) f(i, i - SOME * c); }; G.run(t, WRITING + stage, (n + SOME - 1) / SOME, [&](int c) { each(c, make); }, [&](int c) { each(c, keep); }, last); };
    const auto product = [&](int stage, const uint8_t *w, int rows, const Inputs &x, float *y, size_t ys) { G.run(t, WRITING + stage, rows / 256, [&](int c) { x.work_out(w, 2 * c, 2 * c + 2, n, E.held); }, [&](int c) { x.put_down(E.held, n, y + 256 * c, ys); }); };
    // x = x + add, and that normalised and rotated: what the next matrix multiplies
    const auto grown = [&](const float *add, const float *norm, auto &&keep) {
        some(ROW, [&](int i, int k) { const float *x = row(m.x, i); if (add) { for (int j = 0; j < D; j += 16) _mm512_store_ps(E.x[k] + j, _mm512_add_ps(_mm512_loadu_ps(x + j), _mm512_loadu_ps(add + (size_t)i * D + j))); x = E.x[k]; } rms(x, E.h[k], D, norm), rotate(E.h[k], m.signs[0], E.u[k], D); },
            [&](int i, int k) { if (add) memcpy(row(m.x, i), E.x[k], sizeof E.x[k]); keep(i, k); }, [] {});
    };
    G.once(t, [&] { if (m.read != n) for (int k = 0; k < STAGES; k++) G.length[WRITING + k] = 0; m.read = n; });      // the lots have another length
    some(TOKEN, [&](int i, int k) { word(m, m.tokens[i], E.x[k]), turns(p0 + i, E.turn[k]); }, [&](int i, int k) { memcpy(row(m.x, i), E.x[k], sizeof E.x[k]), memcpy(m.turns + (size_t)i * 2 * ROPED, E.turn[k], sizeof E.turn[k]); }, [&] { for (Inputs *x : {&m.in, &m.out, &m.down}) x->open(n, FEW); }); lap(0);
    for (int l = 0; l < LAYERS; l++) {
        const Layer &L = m.layer[l]; State &S = m.state[l]; const bool looks = attends(l), ends = m.brief && l == LAYERS - 1; const auto trace = [&](int l, int i, int k) { if (m.trace) memcpy(m.trace + ((size_t)l * n + i) * D, E.x[k], sizeof E.x[k]); };      // ends: of this layer only the keys and values are needed
        grown(l ? m.add : 0, L.norm, [&](int i, int k) { m.in.put(i, E.u[k]); if (!looks) for (int j = 0; j < D; j += 32) _mm512_storeu_si512(m.h16 + (size_t)i * D + j, bf16(E.h[k] + j)); if (l) trace(l - 1, i, k); }); lap(1);
        const int first = ends ? INNER / 128 : 0, pieces = L.at.panels / 2 - first;                                                         // first: lots before the keys
        G.run(t, WRITING + IN, pieces + (looks ? 0 : 2 * VALUES / 16), [&](int c) {
            if (c < pieces) { m.in.work_out(L.w + L.at.in, 2 * (first + c), 2 * (first + c) + 2, n, E.held); return; } const int g = c - pieces; many((const uint16_t *)(L.w + L.at.rate) + (size_t)g * 16 * D, 0, m.h16, D, n, E.rates[0], 16); for (int i = 0; i < n; i++) _mm512_store_ps(E.rates[i], rate(L, 16 * g, _mm512_load_ps(E.rates[i])));
        }, [&](int c) { if (c < pieces) m.in.put_down(E.held, n, m.y + 256 * (first + c), IN_WIDE); else for (int i = 0; i < n; i++) memcpy(m.rates + (size_t)i * 2 * VALUES + 16 * (c - pieces), E.rates[i], 64); }); lap(2);
        if (looks) {
            const auto from = [&](int i) { return m.y + (size_t)i * IN_WIDE + 2 * INNER; };
            G.run(t, WRITING + KEYS_, KVS, [&](int g) { for (int i = 0; i < n; i++) turned(m, from(i) + g * HD, L.k_norm, i, E.k[i]); }, [&](int g) { for (int i = 0; i < n; i++) S.kv[g].put(p0 + i, E.k[i], from(i) + (KVS + g) * HD), S.older[g].put(p0 + i, E.k[i], from(i) + (KVS + g) * HD); }); if (ends) return;
            const int all = n * EACH, most = std::min((int)Page::Lot::MOST, (std::max(1, all * KVS / (2 * T)) + 15) / 16 * 16), lots = (all + most - 1) / most; const auto part = [&](int c, auto &&f) { f(c / lots, c % lots * most, std::min(all - c % lots * most, most)); };
            G.run(t, WRITING + LOOK, KVS * lots, [&](int c) { part(c, [&](int g, int at, int queries) {
                Page::Lot &Q = E.lot; const int count = begin(m, L, S, t, g, at, queries, Q); sample(*m.older_room[t], S.older[g], Q.batch, m.older_batch[t], count, LOTS, Q.hope); for (int e = 0; e < count; e++) finish(Q.batch[e]); for (int r = 0; r < queries; r++) give(m, g, at + r, Q.out + r * HD, Q.out + r * HD);
            }); }, [&](int c) { part(c, [&](int g, int at, int queries) { for (int r = 0; r < queries; r++) memcpy(m.h + (size_t)((at + r) / EACH) * INNER + (g * EACH + (at + r) % EACH) * HD, E.lot.out + r * HD, HD * 4); }); }); lap(4);
        } else {
            G.run(t, WRITING + STATE, KEYS, [&](int g) {                             // the states of a key go through all positions in a copy, which then takes their place
                Asked &A = E.asked; int first = S.delta.first, waiting = S.delta.waiting; Delta &C = copy(S.delta, E.states, g, first, waiting);
                for (int at = 0, c; at < n; at += c, first = 0, waiting = c) { c = std::min(n - at, (int)Delta::ROOM); A.open(m, L, S, g, at, c); step(C, first, waiting, g, c, A.q, A.k, A.from_v, A.fade, A.trust, A.to); A.gates(m, L, g, at, c); for (int i = 0; i < c; i++) for (int h = 0; h < 3; h++) memcpy(E.said[at + i][h], A.o[h][i], SIZE * 4); }
            }, [&](int g) { for (int i = 0; i < n; i++) memcpy(m.h + (size_t)i * INNER + 3 * g * SIZE, E.said[i], sizeof E.said[i]); keep_copy(S.delta, E.states, g, (n - 1) % Delta::ROOM + 1); remember(m, S, g); }, [&] { S.delta.first = 0, S.delta.waiting = (n - 1) % Delta::ROOM + 1; }); lap(6);
        }
        some(INNER_, [&](int i, int k) { rotate(m.h + (size_t)i * INNER, m.signs[1], E.u[k], INNER); }, [&](int i, int k) { m.out.put(i, E.u[k]); }, [] {}); lap(8);
        product(OUT, L.w + L.at.out, D, m.out, m.add, D); lap(9);
        grown(m.add, L.norm_ff, [&](int i, int k) { m.in.put(i, E.u[k]); }); lap(11);
        // a lot has the gates and the numbers of the same outputs, so only what the gates let through goes to memory and back
        G.run(t, WRITING + OPEN, FF / 128, [&](int c) { m.in.work_out(L.w + L.at.open, c, c + 1, n, E.held, FF / 128); }, [&](int c) { m.in.put_joined(E.held, n, m.y + 128 * c, FF, [](__m512 gate, __m512 up) { return _mm512_mul_ps(silu(gate), up); }); }); lap(12);
        some(BEND, [&](int i, int k) { rotate(m.y + (size_t)i * FF, m.signs[2], E.u[k], FF); }, [&](int i, int k) { m.down.put(i, E.u[k]); }, [] {}); lap(14);
        product(DOWN, L.w + L.at.down, D, m.down, m.add, D); lap(16);
    }
    grown(m.add, m.out_norm, [&](int i, int k) { memcpy(row(m.last, i), E.h[k], sizeof E.h[k]); if (i >= f) m.in.put(i - f, E.u[k]); if (m.trace) memcpy(m.trace + ((size_t)(LAYERS - 1) * n + i) * D, E.x[k], sizeof E.x[k]), memcpy(m.trace + ((size_t)LAYERS * n + i) * D, E.h[k], sizeof E.h[k]); }); lap(18);
    choose(m, t, WRITING + HEAD); lap(19);
}
static void pass(Bonsai &m, int t) { if (m.n > FEW) read_text(m, t); else write_words(m, t); }
// Tells the head about the first n positions of the last pass.
static void tell(Bonsai &m, int t, int n) { m.next.see(m.stages, t, m.pos, n, m.last, [&](int i, float *x) { word(m, m.tokens[i], x); }); }
// Appends n tokens. logits: of the last `want` of them; or, with a taste, the word that is drawn after each of these, in m.choice. later: how many tokens will
// certainly follow before any word is guessed; the head never looks back farther than SIGHT.
static void step(Bonsai &m, const int *tokens, int n, int want, float *logits, const Taste *taste = 0, int later = 0) {
    if (m.pos + n > m.n_ctx) die("the context is full"); if (n > NMAX) die("too many tokens in a pass"); m.tokens = tokens, m.n = n, m.want = want, m.logits = logits, m.taste = taste, m.brief = !want && !m.trace && later > Next::SIGHT && n > FEW; if (m.next.on) m.next.words.see(tokens, n); for (int i = 0; i < n; i++) m.echo.put(tokens[i], false);
    m.pool.run([](void *c, int t) { Bonsai &m = *(Bonsai *)c; pass(m, t); if (m.next.on && !m.brief) tell(m, t, m.n); }, &m); m.pos += n, m.brief = false;
}

// ---- guesses
static void leave_out(float *s, const Taste &taste) {                              // makes the words of a list less likely that the model probably cannot draw, because top_p or top_k leaves them out; not quite as strict as that, because the head knows the model's list only roughly
    if (taste.top_p >= 1 && taste.top_k >= TOP) return; const float share = 1 - .4f * (1 - taste.top_p); float p[TOP], top = *std::max_element(s, s + TOP), all = 0, kept = 0; for (int j = 0; j < TOP; j++) all += p[j] = expf(s[j] - top); bool in[TOP] = {};
    for (int k = 0; k < std::min((int)TOP, taste.top_k) && kept < share * all; k++) { const int j = std::max_element(p, p + TOP) - p; kept += p[j], p[j] = -1, in[j] = true; } for (int j = 0; j < TOP; j++) if (!in[j]) s[j] -= 2;
}
// The head's guess for the place after m.chain[l], and how likely it is right.
static double likeliest(const Bonsai &m, int l, int &word) {
    const Taste &taste = *m.taste; const float heat = taste.temperature > 0 ? 1 / taste.temperature : 1; const List &list = m.next.list[l]; alignas(64) float s[TOP]; float all = 0, top = -1e30f; for (int j = 0; j < TOP; j++) s[j] = (list.score[j] - (taste.presence && m.seen.first[list.word[j]] <= m.pos + l ? taste.presence : 0)) * heat;
    if (taste.temperature > 0 && m.pace.foresee) { leave_out(s, taste); for (int j = 0; j < TOP; j += 16) _mm512_store_ps(s + j, _mm512_fmadd_ps(_mm512_set1_ps(m.pace.known[l]), Dice::numbers(Dice(taste.seed, m.pos + 1 + l), _mm512_load_si512(list.word + j)), _mm512_load_ps(s + j))); }
    const float trust = m.pace.trust(l, taste.temperature); for (int j = 0; j < TOP; j++) if ((s[j] *= trust) > top) top = s[j], word = list.word[j]; for (int j = 0; j < TOP; j++) all += expf(s[j] - top); return 1 / all;
}
static void ask(Bonsai &m, int t, int l) { m.next.guess(m.stages, t, m.pos + l, l, m.signs[0], [&](float *x) { word(m, m.chain[l], x); }); }
// The next pass: the newest token and the guesses after it that are worth their time. The head is asked for one more as long as that is likely to be worth it. All threads.
static void plan(Bonsai &m, int t) {
    static double least, path; static Echo::Place e; static bool on[FEW + 1], head[FEW + 1];      // on: whether guess l is looked for, head: whether the head is asked for it
    const auto next = [&](int l, bool more, bool asks) { on[l] = more && m.n < FEW && m.pos + m.n < m.n_ctx, head[l] = on[l] && asks && l < m.guesses && path * m.pace.usual[l] > least + m.pace.ask * m.pace.speed(); if (!on[l]) m.want = m.n; };
    m.stages.once(t, [&] { least = m.pace.least(m.pos), path = 1, e = m.pace.copies ? m.echo.now : Echo::Place(), m.n = 1, m.asked = 0; next(0, m.guesses, !m.sure); });
    for (int l = 0; on[l]; l++) {
        if (head[l]) ask(m, t, l);
        m.stages.once(t, [&] {
            int word = m.echo.word(e); double odds = m.echo.chance(e);
            if (head[l]) { int own = 0; const double p = likeliest(m, l, own); m.asked++, m.pace.usual[l] += .05f * (p - m.pace.usual[l]); if (own == word) odds = std::max(odds, p); else if (e.length < Echo::LONG || p >= odds) odds = p, word = own; }      // where they differ the head knows better, unless the text has repeated itself for long
            const bool good = word >= 0 && (path *= odds) >= least; if (good) { if (m.taste->presence) m.fresh[m.n] = m.seen.put(word, m.pos + m.n); m.chain[m.n++] = word; e = m.echo.after(e, word); } next(l + 1, good, head[l]);
        });
    }
}
// One pass with guesses: afterwards the first m.kept of m.chain are in the context, and m.choice has the words after each of them.
static void round(Bonsai &m, int t) {
    const double start = now(); double clock = start; const auto lap = [&](int k) { if (!t) { const double c = now(); m.spent[k] += c - clock; clock = c; } }; plan(m, t); lap(20); if (!t) m.asking = (clock - start) * 1e3;
    pass(m, t); clock = now(); m.stages.once(t, [&] {
        if (m.logits) for (int i = 0; i < m.n; i++) m.choice[i] = draw(m.all + (size_t)i * WORDS, *m.taste, m.pos + i + 1); int k = 1; while (k < m.n && m.chain[k] == m.choice[k - 1]) k++; m.kept = k;
        if (m.taste->presence) for (int i = k; i < m.n; i++) if (m.fresh[i]) m.seen.first[m.chain[i]] = Seen::NEVER; for (int l = 0; l < LAYERS; l++) m.state[l].delta.waiting = k;
    });
    if (m.next.on) tell(m, t, m.kept); lap(21); if (!t) m.took = (clock - start) * 1e3 - m.asking;
}

// Everything that the next pass needs from the ones before, handed to part(address, bytes). far: with the caches of all slots.
template <class F> static void parts(Bonsai &m, int pos, bool far, bool reading, F &&part) {
    for (int l = 0; l < LAYERS; l++) {
        State &S = m.state[l]; if (!attends(l)) { Delta &d = S.delta; for (float *x : d.s) part(x, (size_t)SIZE * SIZE * 4); part(d.k, (size_t)d.ROOM * KEYS * SIZE * 4); part(d.d, (size_t)d.ROOM * VALUES * SIZE * 4); part(d.c, (size_t)d.ROOM * VALUES * 4); part(&d.first, 4), part(&d.waiting, 4); part(S.tail, (size_t)TAIL * MIXED * 4); continue; }
        for (KV &c : S.kv) { const int slots = std::min(c.ring, (pos + 63) / 64 * 64); part(c.units, (size_t)slots / 64 * UNIT); part(c.ks, (size_t)slots * 4); part(c.vs, (size_t)slots * 4); }
        if (far) for (Older &c : S.older) { const size_t slots = (pos + 63) / 64 * 64; part(c.high, slots / 64 * HALF), part(c.side, slots / 64 * sizeof(Older::Side)), part(c.slot, slots * sizeof(Older::Slot)); }
    }
    if (m.next.on) m.next.parts(pos, reading, part);
}

static void forget_times(Bonsai &m) { memset(m.spent, 0, sizeof m.spent), memset(m.next.spent, 0, sizeof m.next.spent), m.stages.own[0].waited = 0; }

// ---- for Python
static std::string text(const std::string &path) { std::string s; if (FILE *f = fopen(path.c_str(), "r")) { char b[4096]; for (size_t n; (n = fread(b, 1, sizeof b, f));) s.append(b, n); fclose(f); } else die(("missing: " + path).c_str()); return s; }
static uint8_t *load(const std::string &path, size_t &size) {                      // a file on huge pages
    const int f = open(path.c_str(), O_RDONLY); struct stat st; if (f < 0 || fstat(f, &st)) die(("missing: " + path).c_str()); const size_t all = size = st.st_size; uint8_t *w = (uint8_t *)big(all); std::atomic<size_t> next{0}; std::vector<std::thread> th;
    for (int t = 0; t < T; t++) th.emplace_back([&] { const size_t S = 16 << 20; for (size_t a; (a = next.fetch_add(S)) < all;) for (size_t i = a; i < std::min(all, a + S);) { const ssize_t r = pread(f, w + i, std::min(all, a + S) - i, i); if (r <= 0) die("a file is too short"); i += r; } system_::forget(f); });
    for (auto &t : th) t.join(); close(f); return w;
}
extern "C" {
Bonsai *bonsai_open(const char *dir, int n_ctx) {
    Bonsai *m = new Bonsai; m->echo.cut(0); const std::string d = std::string(dir) + "/"; m->n_ctx = n_ctx; size_t size, small; uint8_t *w = load(d + "weights.bin", size); m->words = load(d + "words.bin", small); const float *s = (const float *)load(d + "small.bin", small);
    std::map<std::string, const float *> f; { const std::string names = text(d + "small.txt"); size_t at = 0; for (size_t i = 0; i < names.size();) { const size_t a = names.find(' ', i), b = names.find('\n', a); f[names.substr(i, a - i)] = s + at; at += atoll(names.c_str() + a); i = b + 1; } if (at * 4 != small) die("small.bin does not fit small.txt"); }
    const auto get = [&](const std::string &name) { const auto i = f.find(name); if (i == f.end()) die(("no " + name).c_str()); return i->second; }; Arena &A = m->arena; size_t at = 0;
    for (int l = 0; l < LAYERS; l++) {
        Layer L(l); uint8_t *W = w + at; L.w = W, at += L.at.size; arrange(W + L.at.in, L.at.panels * 128, D), arrange(W + L.at.out, D, INNER), arrange(W + L.at.open, 2 * FF, D), arrange(W + L.at.down, D, FF); const std::string b = "blk." + std::to_string(l) + "."; const bool kind = attends(l); L.norm = get(b + "attn_norm.weight"), L.norm_ff = get(b + "post_attention_norm.weight"); State &S = m->state[l];
        if (kind) { L.q_norm = get(b + "attn_q_norm.weight"), L.k_norm = get(b + "attn_k_norm.weight"); float most = 0; for (int i = 0; i < HD; i++) most = std::max(most, fabsf(L.k_norm[i])); for (int g = 0; g < KVS; g++) S.kv[g].make(A, RECENT), S.older[g].make(n_ctx + 64, 16 * most, (l / 4 * KVS + g) * 19); }
        else { L.q_norm = get(b + "ssm_norm.weight"), L.fade = get(b + "ssm_a"), L.shift = get(b + "ssm_dt.bias"), L.conv = get(b + "ssm_conv1d.weight"); S.delta.make(A); S.tail = A.take<float>((size_t)TAIL * MIXED); }
        m->layer.push_back(L);
    }
    m->head = w + at; if (at + matrix_of(TRIPLE, WORDS, D) != size) die("weights.bin has a wrong size"); arrange(w + at, WORDS, D); m->out_norm = get("output_norm.weight"); m->signs[0] = get("signs.5120"), m->signs[1] = get("signs.6144"), m->signs[2] = get("signs.17408");
    const auto take = [&](size_t n) { return (float *)big(n * 4); }; m->x = take((size_t)SEEN * D); m->h = take((size_t)SEEN * INNER); m->y = take((size_t)SEEN * OPEN_WIDE); m->add = take((size_t)SEEN * D); m->rates = take((size_t)SEEN * 2 * VALUES); m->turns = take((size_t)SEEN * 2 * ROPED); m->last = take((size_t)SEEN * D); m->h16 = (uint16_t *)take((size_t)SEEN * D / 2);
    m->in.make(A, D, SEEN, FEW), m->out.make(A, INNER, SEEN, FEW), m->down.make(A, FF, SEEN, FEW);
    for (int t = 0; t < T; t++) m->desk[t] = new (big(sizeof(Desk))) Desk, m->page[t] = new (big(sizeof(Page))) Page, m->room[t] = (Room *)big(sizeof(Room)), m->older_room[t] = new (big(sizeof(OlderRoom))) OlderRoom, m->older_batch[t] = (OlderBatch *)big(sizeof(OlderBatch) * GROUP);
    m->x2 = take((size_t)FEW * D), m->part = (Part *)big(sizeof(Part) * KVS * ((n_ctx + 64) / 64 / 256 + 2)); m->pool.start(); return m;
}
void bonsai_step(Bonsai *m, const int *tokens, int n, int want, float *logits, int later) { step(*m, tokens, n, want, logits, 0, later); }
// Loads the head; from then on every pass tells it about the text.
void bonsai_drafter(Bonsai *m, const char *dir) { const std::string d = std::string(dir) + "/"; size_t size, bytes; const uint8_t *file = load(d + "next.bin", size); const int *frequent = (const int *)load(d + "frequent.bin", bytes); if (size != Next::bytes() || bytes != Short::FREQUENT * 4) die("next.bin or frequent.bin has a wrong size"); m->next.open(m->arena, file, m->head, frequent); }
// Appends `n` tokens and then its own words until one of `stops` (it is part of the result, but not appended) or `most` words. guesses: how many words the
// head may guess for a pass, 0 (then nothing is guessed) to 15; they change the speed, not the words. when: seconds since the start for every word. report [50]: passes, their positions, how many passes kept 1 .. 16 positions, how many had 1 .. 16, and the ms that these took.
// presence: what the logits of words lose that these words of its own have already (not those of `tokens`).
int bonsai_write(Bonsai *m, const int *tokens, int n, int most, float temperature, float top_p, float min_p, int top_k, float presence, uint64_t seed, const int *stops, int n_stops, int guesses, int *out, double *when, double *report) {
    const Taste taste{temperature, top_p, min_p, top_k, seed, presence}; if (presence) m->seen.clear(); const double t0 = now(); const bool whole = !taste.plain() && !taste.listed(); if (!m->all && whole) m->all = (float *)big((size_t)FEW * WORDS * 4 + 64); m->guesses = m->next.on ? std::min(guesses, (int)LEVELS) : 0; if (most < 1) return 0;
    for (int i = 0; i < n; i += READ) step(*m, tokens + i, std::min((int)READ, n - i), i + READ >= n, whole ? m->all : 0, &taste, n - i - READ);
    out[0] = whole ? draw(m->all, taste, m->pos) : m->choice[0]; when[0] = now() - t0; int c = 1; const auto stop = [&](int w) { return std::find(stops, stops + n_stops, w) != stops + n_stops; }; m->pace.start(); forget_times(*m);      // the times of the parts are those of the writing alone
    while (c < most && !stop(out[c - 1]) && m->pos < m->n_ctx) {
        m->chain[0] = out[c - 1]; if (presence) m->seen.put(out[c - 1], m->pos); m->echo.put(out[c - 1], true); m->sure = m->pace.copies && m->echo.now.length >= Echo::LONG && m->echo.chance(m->echo.now) >= .95; if (m->next.on) m->next.words.see(m->chain, 1); m->tokens = m->chain, m->logits = whole ? m->all : 0, m->taste = &taste; const int p = m->pos;
        m->pool.run([](void *c, int t) { round(*(Bonsai *)c, t); }, m); int k = 0; const double at = now() - t0; for (bool on = true; on && k < m->kept && c < most; k++) out[c] = m->choice[k], when[c++] = at, on = !stop(out[c - 1]);
        if (k < m->kept) for (int l = 0; l < LAYERS; l++) m->state[l].delta.waiting = k;
        for (int j = 1; j < k; j++) m->echo.put(m->chain[j], true); m->pos = p + k; m->pace.learn(p, m->n, m->took, m->asked, m->asking), m->pace.spend(p, m->n, m->asked, k); report[0]++, report[1] += m->n, report[1 + k]++, report[17 + m->n]++, report[33 + m->n] += (at - (when[c - k - 1])) * 1e3;
    }
    return c;
}
// Judges the head by a text that is known: appends the first `n` of `all` tokens and has it guess after every `every`th of them. words, scores
// [n][LEVELS][TOP]: what it offers for each of the next places, given that the words before are those of the text.
void bonsai_judge(Bonsai *m, const int *tokens, int n, int all, int every, int *words, float *scores) {
    if (m->pos + n > m->n_ctx || n > NMAX || !m->next.on) die("too many tokens to judge, or no head"); const int p0 = m->pos; m->tokens = tokens, m->n = n, m->want = 0, m->logits = 0, m->taste = 0; m->pool.run([](void *c, int t) { pass(*(Bonsai *)c, t); }, m); float *states = m->last;
    for (int i = 0; i < n; i++) {
        m->next.words.see(tokens + i, 1); m->pos = p0 + i, m->tokens = tokens + i, m->last = states + (size_t)i * D;
        for (int l = 0; i % every == 0 && l < LEVELS && i + l < all; l++) { m->chain[l] = tokens[i + l], m->kept = l; m->pool.run([](void *c, int t) { Bonsai &m = *(Bonsai *)c; ask(m, t, m.kept); }, m); const List &x = m->next.list[l]; const size_t at = ((size_t)i * LEVELS + l) * TOP; memcpy(words + at, x.word, sizeof x.word), memcpy(scores + at, x.score, sizeof x.score); }
        m->pool.run([](void *c, int t) { tell(*(Bonsai *)c, t, 1); }, m);
    }
    m->last = states, m->pos = p0 + n;
}
// foresee = 0: the head does not know the random numbers of the draw; copies = 0: no guesses from the text itself; both for comparison.
void bonsai_pace(Bonsai *m, float base, float node, float base_far, float node_far, float ask, const float *sharp, int foresee, int copies, int learns) { m->pace.foresee = foresee, m->pace.copies = copies, m->pace.learns = learns, m->pace.fixed = m->pace.each = m->pace.ratio = 1, m->pace.ask = ask; for (double &x : m->pace.sum) x = 0; m->pace.base = base, m->pace.node = node, m->pace.base_far = base_far, m->pace.node_far = node_far; if (sharp) memcpy(m->pace.sharp, sharp, sizeof m->pace.sharp); }
void bonsai_clear(Bonsai *m) { m->pos = 0; for (int l = 0; l < LAYERS; l++) if (!attends(l)) m->state[l].delta.clear(); if (m->next.on) m->next.clear(); m->echo.cut(0); }
// Writes the context to a file or reads it back.
int bonsai_keep(Bonsai *m, const char *path, int read) {
    FILE *f = fopen(path, read ? "rb" : "wb"); if (!f) return -1; bool good = true; const auto part = [&](void *p, size_t n) { for (size_t i = 0; good && i < n; i += 64 << 20) { const size_t k = std::min(n - i, (size_t)64 << 20); good = (read ? fread((char *)p + i, 1, k, f) : fwrite((char *)p + i, 1, k, f)) == k; } };
    int head[4] = {0x534E4F42, m->pos, m->next.on, 6}; part(head, sizeof head); if (!good || head[0] != 0x534E4F42 || head[1] > m->n_ctx || head[2] != (m->next.on) || head[3] != 6) { fclose(f); return -2; }
    parts(*m, head[1], true, read, part); std::vector<int> &text = m->echo.text; text.resize(head[1]); part(text.data(), text.size() * 4); if (read && good) m->pos = head[1], m->echo.cut(m->pos); return fclose(f) || !good ? -3 : 0;
}
// For measuring: the context that is there, again and again until it has `pos` tokens. So a long one is made in a second. The lengths of both have to be multiples of RECENT, that of the longest ring.
int bonsai_repeat(Bonsai *m, int pos) {
    const int n = m->pos; if (!n || n % RECENT || pos % RECENT || pos > m->n_ctx) return -1; std::vector<int> &text = m->echo.text; if ((int)text.size() != n) return -2;
    for (State &S : m->state) for (Older &c : S.older) if (c.high) for (int at = n; at < pos; at += n) { const size_t a = at / 64, k = std::min(n, pos - at) / 64; memcpy(c.high + a * HALF, c.high, k * HALF), memcpy(c.side + a, c.side, k * sizeof *c.side), memcpy(c.slot + a * 64, c.slot, k * 64 * sizeof *c.slot); }
    while ((int)text.size() < pos) text.push_back(text[text.size() - n]); m->pos = pos, m->echo.cut(pos); return 0;
}
// Remembers this place in the text (back = 0), or goes back to it (back = 1), which takes a moment.
int bonsai_mark(Bonsai *m, int back) {
    static std::vector<char> kept; static int pos = -1; if (back && (pos < 0 || pos > m->pos)) return -1; if (!back) kept.clear(), pos = m->pos; size_t at = 0;
    parts(*m, pos, false, back, [&](void *p, size_t n) { if (back) memcpy(p, kept.data() + at, n), at += n; else kept.insert(kept.end(), (char *)p, (char *)p + n); }); m->pos = pos; if (back) m->echo.cut(pos); return 0;
}
void bonsai_learned(Bonsai *m, double *x) { x[0] = m->pace.fixed, x[1] = m->pace.each, x[2] = m->pace.ask; }                // what a pass, a position and a guess cost here, the first two relative to what bonsai_pace was told
int bonsai_pos(Bonsai *m) { return m->pos; }
int bonsai_most() { return READ; }                                                // tokens that are best read in a pass
void bonsai_trace(Bonsai *m, float *to) { m->trace = to; }                         // [65][n][D]: the state after every layer, and the normalised last one
void bonsai_spent(Bonsai *m, double *s, int clear) {                               // the seconds of the first thread, by parts; those that it waited for others in a pass that writes are among the others too
    memcpy(s, m->spent, sizeof m->spent); memcpy(s + 24, m->next.spent, sizeof m->next.spent); s[3] += m->stages.own[0].waited; if (clear) forget_times(*m);
}
}
