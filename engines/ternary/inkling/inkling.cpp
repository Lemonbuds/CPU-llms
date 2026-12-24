// An engine for Inkling 2 Mini, a looped mixture of experts, with the three- and five-value weights of T-Inkling2-Mini, on x86 processors with AVX-512 and
// AMX. See ../README.md; reference.py says the same in plain NumPy.
#include "common.h"
#include "panels.h"
#include "experts.h"
#include "attend.h"
#include "far.h"
#include "draft.h"
#include "draw.h"
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/stat.h>

enum { TAIL = 32, SEEN = NMAX + 32, WHOLE = 2320, GROUP = 64 };          // positions whose inputs of the convolutions are kept; rows of a buffer; outputs of an expert's matrix in whole panels, at most; batches of queries that share a way through the keys
struct Layer {
    Layout at; const uint8_t *w; const float *norm[3], *states, *states_ffn, *q_clip, *rel_clip, *near, *k_conv, *v_conv, *post, *post_ffn, *k_taps, *v_taps, *ffn_norm, *bias, *signs, *signs_ff, *messages;     // norm: q, k, v; states: the queries over the streams of states
    Layer(int l, int up, int down) : at(l, up, down) {}
};
struct Visit { KV kv[KVS]; Far far[KVS]; float *k, *v, *a, *f; };                  // far: only where everything is seen; k, v, a, f: [TAIL][channels], the inputs of the convolutions of the last positions
struct Pair { int pos, expert; float share; int slot; };                             // slot: position x 8 + which of its experts, in the order of the experts
// Which guesses are worth a place in the next pass: those that are right with at least the probability that pays for their time at the speed so far. A pass takes
// base + node x positions, in ms, and more for every 1024 tokens of context. A guess is right with the probability softmax(sharp x (score + the random number of the draw)).
struct Pace { float base = 38, node = 10, base_far = .48f, node_far = .06f, sharp[LEVELS] = {1, .95f, .7f, .6f, .55f, .55f, .45f}; bool foresee = true; double time = 0, words = 0; double least(int pos) const { return (node + node_far * pos / 1024) * (words + 10) / (time + 400); } };
struct Inkling {
    Pool pool; Arena arena; std::vector<Layer> layer; Visit visit[VISITS]; const uint8_t *words, *head; const float *in_norm, *out_norm, *out_states; int n_ctx, pos = 0; double spent[20] = {}; float *trace = 0;
    // of the current pass
    const int *tokens; int n, want; float *logits; float *x, *start, *in[3], *msg[4], *raw_k, *raw_v, *raw_a, *add[T], *fin, *att, *gates, *part[T], *state[5], *bank[2], *last; Acts act[3], side[4], out, small, final; Coarse coarse; float *hidden[T + 1], *lat[T];
    Coarse mine[T + 1], half[T + 1];                                                // [T]: of all threads together
    Room *room[T]; FarRoom *far_room[T]; FarBatch *far_batch[T]; Search *search; struct { alignas(64) std::atomic<int> next, done; } part_of[PAIRS]; Pair *pair; int first[EXPERTS + 1], used[EXPERTS], n_used; std::atomic<int> task; uint16_t *fin16; float *each, share[FEW * CHOSEN]; std::vector<int> work[T];
    // drawing and guessing
    const Taste *taste = 0; int choice[FEW]; Found found[T][FEW]; Drafter draft; float *feat = 0, *all = 0; int chain[FEW], guesses = 0, kept = 0; Pace pace;
};
static const int SHOWN[3] = {5, 23, 41};                                          // the drafter sees the states before these visits, and the last one
AI int layer_of(int v) { return v < START ? v : v < START + PASSES * (END - START) ? START + (v - START) % (END - START) : v - (PASSES - 1) * (END - START); }

// result = the mean of the states s [count] (each with root mean square 1) weighed by a softmax of their products with `query`
AI void mix(const float *const *s, int count, const float *query, float *result) {
    float p[6], top = -1e30f, sum = 0; for (int j = 0; j < count; j++) p[j] = dot(s[j], query, D) / 48.f, top = std::max(top, p[j]); for (int j = 0; j < count; j++) sum += p[j] = expf(p[j] - top); for (int j = 0; j < count; j++) p[j] /= sum;       // 48: sqrt(D)
    for (int i = 0; i < D; i += 16) { __m512 y = _mm512_mul_ps(_mm512_loadu_ps(s[0] + i), _mm512_set1_ps(p[0])); for (int j = 1; j < count; j++) y = _mm512_fmadd_ps(_mm512_loadu_ps(s[j] + i), _mm512_set1_ps(p[j]), y); _mm512_storeu_ps(result + i, y); }
}
// The eight experts of every position, then the pairs sorted by expert.
static void choose(Inkling &m, const Layer &L) {
    static std::vector<Pair> all; all.clear(); int count[EXPERTS + 1] = {}, at[EXPERTS];
    for (int i = 0; i < m.n; i++) {
        float *g = m.gates + (size_t)i * EXPERTS, z[EXPERTS]; int best[CHOSEN], n = 0; for (int e = 0; e < EXPERTS; e += 16) { const __m512 p = sigmoid512(_mm512_loadu_ps(g + e)); _mm512_storeu_ps(g + e, p); _mm512_storeu_ps(z + e, _mm512_add_ps(p, _mm512_loadu_ps(L.bias + e))); }
        for (int e = 0; e < EXPERTS; e++) { if (n == CHOSEN && z[e] <= z[best[n - 1]]) continue; int j = n < CHOSEN ? n++ : n - 1; for (; j && z[e] > z[best[j - 1]]; j--) best[j] = best[j - 1]; best[j] = e; }
        float s = 0; for (int e : best) s += g[e]; for (int e : best) all.push_back({i, e, g[e] / s * CHOSEN, 0}), count[e + 1]++;
    }
    m.n_used = 0; m.first[0] = 0; for (int e = 0; e < EXPERTS; e++) { if (count[e + 1]) m.used[m.n_used++] = e; m.first[e + 1] = m.first[e] + count[e + 1]; at[e] = m.first[e]; } for (auto &p : all) m.pair[at[p.expert]++] = p;
    if (m.n <= FEW) { int rank[FEW] = {}; for (int j = 0; j < m.first[EXPERTS]; j++) { Pair &p = m.pair[j]; p.slot = p.pos * CHOSEN + rank[p.pos]++; m.share[p.slot] = p.share; } return; }
    int order[EXPERTS]; std::copy(m.used, m.used + m.n_used, order); std::stable_sort(order, order + m.n_used, [&](int a, int b) { return count[a + 1] > count[b + 1]; }); int load[T] = {}; for (auto &w : m.work) w.clear();       // the same threads every time: sums of floats depend on their order
    for (int j = 0; j < m.n_used; j++) { const int t = std::min_element(load, load + T) - load; load[t] += 57 + count[order[j] + 1]; m.work[t].push_back(order[j]); }     // reading an expert takes as long as 57 positions
}
// y[c] for channels [0, count): (x + the sum over this and the last three positions, x[-3 .. 0] times w[0 .. 3], and times the taps, x[-lag] times tap[lag]) / root of 5 or 9
AI void convolve(const float *const *x, const float *w, int channels, int from, int count, const float *tap, float *y) {
    const __m512 k = _mm512_set1_ps(1 / sqrtf(tap ? 9 : 5)); __m512 t[4]; for (int l = 0; l < 4; l++) t[l] = _mm512_set1_ps(tap ? tap[l] : 0);
    for (int c = 0; c < count; c += 16) {
        const __m512 now = _mm512_loadu_ps(x[3] + c); __m512 s = now; for (int i = 0; i < 4; i++) { __m512 a = _mm512_loadu_ps(w + (size_t)i * channels + from + c); if (tap) a = _mm512_add_ps(a, t[3 - i]); s = _mm512_fmadd_ps(_mm512_loadu_ps(x[i] + c), a, s); }
        _mm512_storeu_ps(y + c, _mm512_mul_ps(s, k));
    }
}
// Where channels from `from` on of the inputs of position p0 + i - 3 .. p0 + i are: in the pass, or among the last ones before it.
AI void reach(const float *pass, size_t stride, const float *tail, int channels, int p0, int i, int from, int from_pass, const float **x) {
    static const float zero[D] = {}; for (int j = 0; j < 4; j++) { const int at = i - 3 + j; x[j] = at >= 0 ? pass + at * stride + from_pass : p0 + at < 0 ? zero : tail + (size_t)((p0 + at) % TAIL) * channels + from; }
}
AI void keep(const float *pass, size_t stride, float *tail, int channels, int p0, int n, int from, int from_pass, int count) { for (int i = std::max(0, n - TAIL); i < n; i++) memcpy(tail + (size_t)((p0 + i) % TAIL) * channels + from, pass + i * stride + from_pass, count * 4); }

// The control of a looped layer: input x and message g give x - tanh(forget) x + tanh(gain) g. Inputs: in m.side[c], both with root mean square 1. result over x.
static void control(Inkling &m, int t, const Layer &L, const int *which, int count, float *const *x, float *const *g) {
    const int n = m.n; static thread_local float *gate = (float *)big((size_t)4 * SEEN * CTRL * 4 + (size_t)2 * SEEN * D * 4); static thread_local Acts a; static thread_local Arena arena; if (!a.q) a.make(arena, CTRL); a.wide = false;
    static float *all = (float *)big((size_t)4 * SEEN * CTRL * 4); const size_t down = (size_t)2 * D / 64 * BYTE;
    for (int i = 0; i < count; i++) { const int c = which[i]; const uint8_t *w = L.w + L.at.control[c]; const int a0 = 4 * t / T, a1 = 4 * (t + 1) / T; multiply<BYTE>(w + a0 * down, a1 - a0, m.side[c], n, all + (size_t)c * SEEN * CTRL + 16 * a0, CTRL); }
    m.pool.barrier(); const int r0 = D / 16 * t / T, r1 = D / 16 * (t + 1) / T, width = (r1 - r0) * 16;
    for (int i = 0; i < count; i++) {
        const int c = which[i]; const uint8_t *w = L.w + L.at.control[c] + 4 * down; float *f = gate + (size_t)4 * SEEN * CTRL, *h = f + (size_t)SEEN * width; for (int j = 0; j < n; j++) a.put(j, all + (size_t)c * SEEN * CTRL + (size_t)j * CTRL, 0, CTRL);
        multiply<BYTE>(w + (size_t)r0 * BYTE, r1 - r0, a, n, f, width); multiply<BYTE>(w + (size_t)(D / 16 + r0) * BYTE, r1 - r0, a, n, h, width);
        for (int j = 0; j < n; j++) { float *y = x[i] + (size_t)j * D + 16 * r0; const float *z = g[i] + (size_t)j * D + 16 * r0; for (int k = 0; k < width; k += 16) { const __m512 v = _mm512_loadu_ps(y + k); _mm512_storeu_ps(y + k, _mm512_fmadd_ps(tanh512(_mm512_loadu_ps(h + (size_t)j * width + k)), _mm512_loadu_ps(z + k), _mm512_fnmadd_ps(tanh512(_mm512_loadu_ps(f + (size_t)j * width + k)), v, v))); } }
    }
    m.pool.barrier();
}

static void word(const Inkling &m, int token, float *x) {                         // a row of the embeddings: 32 weights of 5 bits in 22 bytes
    const uint8_t *p = m.words + (size_t)token * (D / 32) * 22;
    for (int b = 0; b < D; b += 32, p += 22) {
        const __m512 k = _mm512_set1_ps(_cvtsh_ss(*(const uint16_t *)p)); const __m128i z = _mm_loadu_si128((const __m128i *)(p + 6)), low = _mm_set1_epi8(15); uint32_t h; memcpy(&h, p + 2, 4);
        const auto part = [&](__m128i v, uint32_t top) { const __m512i i = _mm512_mask_or_epi32(_mm512_cvtepu8_epi32(v), (__mmask16)top, _mm512_cvtepu8_epi32(v), _mm512_set1_epi32(16)); return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i, _mm512_set1_epi32(16))), k); };
        _mm512_storeu_ps(x + b, part(_mm_and_si128(z, low), h & 0xFFFF)); _mm512_storeu_ps(x + b + 16, part(_mm_and_si128(_mm_srli_epi16(z, 4), low), h >> 16));
    }
}

static void pass(Inkling &m, int t) {
    const int n = m.n, p0 = m.pos; auto &P = m.pool; const auto mine = [&](int count, int &a, int &z) { a = count * t / T, z = count * (t + 1) / T; }; int a, z; mine(n, a, z); double clock = now(); const auto lap = [&](int k) { if (!t) { const double c = now(); m.spent[k] += c - clock; clock = c; } };
    const auto row = [](float *p, int i) { return p + (size_t)i * D; }; const auto trace = [&](int k) { if (m.trace) memcpy(m.trace + (size_t)k * n * D, m.x, (size_t)n * D * 4); };
    for (int i = a; i < z; i++) { alignas(64) float y[D]; word(m, m.tokens[i], y); rms(y, row(m.x, i), D, m.in_norm); }
    P.barrier([&] { const bool wide = n > FEW; for (Acts &c : m.act) c.wide = wide; for (Acts &c : m.side) c.wide = wide; m.out.wide = m.final.wide = wide; m.coarse.even = wide; for (Coarse &c : m.mine) c.even = wide; for (Coarse &c : m.half) c.even = wide; }); int states = 0;
    for (int v = 0; v < VISITS; v++) {
        const int l = layer_of(v), turn = l >= START && l < END ? (v - START) / (END - START) : 0; const Layer &L = m.layer[l]; Visit &V = m.visit[v]; const bool global = global_layer(l), fresh = l % SECTION == 0, told = turn > 0; mine(n, a, z); if (m.draft.on) for (int j = 0; j < 3; j++) if (v == SHOWN[j]) for (int i = a; i < z; i++) memcpy(m.feat + ((size_t)i * FEATURES + j) * D, row(m.x, i), D * 4);
        if (l == START) {                                                        // a turn of the loop starts from the state before the loop; what the last turn made becomes messages
            for (int i = a; i < z; i++) { if (!turn) memcpy(row(m.start, i), row(m.x, i), D * 4); else { memcpy(row(m.bank[0], i), row(m.state[2], i), D * 4); rms(row(m.x, i), row(m.bank[1], i), D); memcpy(row(m.x, i), row(m.start, i), D * 4); } } if (turn) states = 1;
        }
        // the inputs: queries, keys, values
        const int kinds = global ? 3 : 1;
        for (int i = a; i < z; i++) {
            alignas(64) float now_[D]; rms(row(m.x, i), now_, D); const float *s[5]; for (int j = 0; j < states; j++) s[j] = row(m.state[j], i); s[states] = now_;
            for (int j = 0; j < kinds; j++) if (l) mix(s, states + 1, L.states + j * D, row(m.in[j], i)); else memcpy(row(m.in[j], i), row(m.x, i), D * 4);
            if (fresh) memcpy(row(m.state[states], i), now_, D * 4);
            if (!told) { for (int j = 0; j < kinds; j++) { alignas(64) float y[D]; rms(row(m.in[j], i), y, D, L.norm[j]); memcpy(row(m.in[j], i), y, D * 4); m.act[j].put(i, y, 0, D); } continue; }
            const float *b[2] = {row(m.bank[0], i), row(m.bank[1], i)}; for (int j = 0; j < 4; j++) mix(b, 2, L.messages + j * D, row(m.msg[j], i));
            for (int j = 0; j < 3; j++) { alignas(64) float y[D]; if (j >= kinds) memcpy(row(m.in[j], i), row(m.in[0], i), D * 4); rms(row(m.in[j], i), y, D); m.side[j].put(i, y, 0, D); rms(row(m.msg[j], i), y, D); m.side[j].put(i, y, D, D); }
        }
        P.barrier([&] { for (auto &x : m.part_of) x.next = x.done = 0; for (int g = 0; g < KVS; g++) m.search[g].open = m.search[g].next = m.search[g].done = 0; }); lap(0);
        if (told) {
            const int which[3] = {0, 1, 2}; control(m, t, L, which, 3, m.in, m.msg);
            for (int i = a; i < z; i++) for (int j = 0; j < 3; j++) { alignas(64) float y[D]; rms(row(m.in[j], i), y, D, L.norm[j]); memcpy(row(m.in[j], i), y, D * 4); m.act[j].put(i, y, 0, D); }
            P.barrier(); lap(1);
        }
        const Acts &aq = m.act[0], &ak = m.act[told || global ? 1 : 0], &av = m.act[told || global ? 2 : 0]; const float *ik = m.in[told || global ? 1 : 0], *iv = m.in[told || global ? 2 : 0];
        // the attention: every thread has two key heads and their six query heads. Who is done helps the others: with the products, and with the search of the whole context for few positions
        enum { W = PAIR_PANELS * 16, QG = 768, S = SIDE_PANELS * 16, PARTS = 4 }; static_assert((int)T == (int)PAIRS, "a pair of key heads for each thread"); Room &R = *m.room[t]; const bool pieces = global && n <= FEW;
        for (int k = 0; k < PAIRS; k++) for (int half = (t + k) % PAIRS, c; (c = m.part_of[half].next.fetch_add(1, std::memory_order_relaxed)) < PARTS; m.part_of[half].done.fetch_add(1, std::memory_order_release)) {
            const size_t step = (size_t)D / 64 * FIVE; const uint8_t *w = L.w + L.at.attention + half * PAIR_PANELS * step; float *y = m.part[half];
            if (c < 3) multiply<FIVE>(w + c * 32 * step, 32, aq, n, y + c * 512, W);
            else multiply<FIVE>(w + 96 * step, 16, ak, n, y + 2 * QG, W), multiply<FIVE>(w + 112 * step, 16, av, n, y + 2 * QG + 256, W), multiply<BYTE>(L.w + L.at.side + (size_t)half * SIDE_PANELS * (D / 64) * BYTE, SIDE_PANELS, aq, n, m.lat[half], S);
        }
        while (m.part_of[t].done.load(std::memory_order_acquire) < PARTS) _mm_pause();
        lap(2); const float *y = m.part[t], *rel = m.lat[t];
        const auto give = [&](int g, int from, int queries, const float *out) { for (int r = 0; r < queries; r++) { const int i = (from + r) / EACH, h = g * EACH + (from + r) % EACH; float *to = m.att + (size_t)i * HEADS * HD + h * HD; const float *open = y + (size_t)i * W + QG + (g % 2 * EACH + (from + r) % EACH) * HD, *o = out + r * HD; for (int d = 0; d < HD; d += 16) _mm512_storeu_ps(to + d, _mm512_mul_ps(_mm512_load_ps(o + d), sigmoid512(_mm512_loadu_ps(open + d)))); m.out.put(i, to, h * HD, HD); } };
        for (int g = 2 * t; g < 2 * t + 2; g++) {
            const int h0 = g % 2 * EACH, ck = 2 * QG + g % 2 * HD, cv = ck + 256; KV &c = V.kv[g];
            for (int i = 0; i < n; i++) {
                alignas(64) float k[HD], u[HD], x[HD]; const float *from[4]; float tap[4]; const auto taps = [&](const float *w, const float *in) { for (int j = 0; j < 4; j++) tap[j] = dot(w + (size_t)(4 * g + j) * D, in + (size_t)i * D, D); return tap; };
                reach(y, W, V.k, KVS * HD, p0, i, g * HD, ck, from); convolve(from, L.k_conv, KVS * HD, g * HD, HD, global ? taps(L.k_taps, ik) : 0, k); clip(k, HD, 22.627417f);
                reach(y, W, V.v, KVS * HD, p0, i, g * HD, cv, from); convolve(from, L.v_conv, KVS * HD, g * HD, HD, global ? taps(L.v_taps, iv) : 0, x); rms(x, u, HD); c.put(p0 + i, k, u); if (global) V.far[g].put(p0 + i, k, u);
            }
            keep(y, W, V.k, KVS * HD, p0, n, g * HD, ck, HD); keep(y, W, V.v, KVS * HD, p0, n, g * HD, cv, HD);
            // batches of 16 queries; those of a long pass go through the keys and values in groups
            struct Group { Query query[GROUP * 16]; alignas(64) float q[GROUP * 16 * HD], out[GROUP * 16 * HD]; Batch batch[GROUP]; }; static thread_local Group *G = (Group *)big(sizeof(Group)); Search &X = m.search[g];
            Query *query = pieces ? X.query : G->query; float *queries_ = pieces ? X.q : G->q, *out = pieces ? X.out : G->out; Batch *batch = pieces ? X.batch : G->batch;
            for (int from = 0, all = n * EACH, queries; from < all; from += queries) {
                queries = std::min(all - from, GROUP * 16);
                for (int r = 0; r < queries; r++) {
                    const int i = (from + r) / EACH, j = (from + r) % EACH, h = g * EACH + j; Query &Q = query[r]; Q.pos = p0 + i; const float tau = global ? 1 + .1f * logf(std::max(1.f, (p0 + i + 1) / 8192.f)) : 1; alignas(64) float b[REL]; float *q = queries_ + r * HD;
                    for (int d = 0; d < HD; d += 16) _mm512_store_ps(q + d, _mm512_mul_ps(_mm512_loadu_ps(y + (size_t)i * W + (h0 + j) * HD + d), _mm512_loadu_ps(L.q_clip + h * HD + d))); clip(q, HD, 22.627417f, tau);
                    _mm512_store_ps(b, _mm512_mul_ps(_mm512_loadu_ps(rel + (size_t)i * S + (h0 + j) * REL), _mm512_loadu_ps(L.rel_clip + h * REL))); clip(b, REL, 8, tau * LOG2E); Q.sink = rel[(size_t)i * S + 6 * REL + h0 + j] * LOG2E;
                    for (int k = 0; k < WINDOW; k += 16) { __m512 s = _mm512_setzero_ps(); for (int d = 0; d < REL; d++) s = _mm512_fmadd_ps(_mm512_set1_ps(b[d]), _mm512_loadu_ps(L.near + (size_t)d * WINDOW + k), s); _mm512_storeu_ps(Q.near + 64 + k, s); }
                }
                int count = 0; for (int e = 0; e < queries; e += 16) begin(batch[count++], query + e, queries_ + e * HD, std::min(16, queries - e), WINDOW, out + e * HD, global);
                sweep(R, c, batch, count); if (pieces) { X.start(V.far[g], count); break; }
                if (global) far(*m.far_room[t], V.far[g], batch, m.far_batch[t], count);
                for (int e = 0; e < count; e++) finish(batch[e]);
                give(g, from, queries, out);
            }
        }
        if (pieces) {
            for (bool all = false; !all;) { all = true; for (int k = 0; k < KVS; k++) { Search &X = m.search[(2 * t + k) % KVS]; if (X.open.load(std::memory_order_acquire)) X.help(*m.far_room[t], m.far_batch[t]); else all = false; } if (!all) _mm_pause(); }
            for (int g = 2 * t; g < 2 * t + 2; g++) m.search[g].end(), give(g, 0, n * EACH, m.search[g].out);
        }
        lap(3); P.barrier(); lap(4); int r0, r1; mine(D / 16, r0, r1); const int width = (r1 - r0) * 16; const size_t step = (size_t)HEADS * HD / 64 * FIVE;
        multiply<FIVE>(L.w + L.at.out + r0 * step, r1 - r0, m.out, n, m.raw_a + 16 * r0, D);
        const auto after = [&](const float *raw, float *tail, const float *w, bool first) {                                                                                                    // the convolution of what a part gives, and its sum with the state
            for (int i = 0; i < n; i++) { const float *from[4]; alignas(64) float y[D]; reach(raw, D, tail, D, p0, i, 16 * r0, 16 * r0, from); convolve(from, w, D, 16 * r0, width, 0, y); float *x = row(m.x, i) + 16 * r0; for (int k = 0; k < width; k += 16) _mm512_storeu_ps(x + k, first ? _mm512_load_ps(y + k) : _mm512_add_ps(_mm512_loadu_ps(x + k), _mm512_load_ps(y + k))); }
            keep(raw, D, tail, D, p0, n, 16 * r0, 16 * r0, width);
        };
        after(m.raw_a, V.a, L.post, fresh); if (fresh) states++;
        P.barrier([&] { trace(2 * v); }); lap(5);
        // the experts' input, and which ones
        const auto finish = [&](int i) {
            alignas(64) float y[D]; float *f = row(m.fin, i); rms(f, f, D, L.ffn_norm); hadamard(f, L.signs, y, D, 256); m.coarse.put(i, y); for (int j = 0; j < D; j += 32) _mm512_storeu_si512(m.fin16 + (size_t)i * D + j, bf16(f + j));
        };
        for (int i = a; i < z; i++) {
            alignas(64) float now_[D], y[D]; rms(row(m.x, i), now_, D); const float *s[5]; for (int j = 0; j < states; j++) s[j] = row(m.state[j], i); s[states] = now_; mix(s, states + 1, L.states_ffn, row(m.fin, i));
            if (told) { rms(row(m.fin, i), y, D); m.side[3].put(i, y, 0, D); rms(row(m.msg[3], i), y, D); m.side[3].put(i, y, D, D); } else finish(i);
        }
        P.barrier(); lap(6); if (told) { const int which = 3; control(m, t, L, &which, 1, &m.fin, &m.msg[3]); for (int i = a; i < z; i++) finish(i); P.barrier(); lap(7); }
        { int g0, g1; mine(EXPERTS / 16, g0, g1); const uint16_t *w = (const uint16_t *)(L.w + L.at.router);
          if (n > FEW) for (int g = g0; g < g1; g++) many(w + (size_t)g * 16 * D, 0, m.fin16, D, n, m.gates + 16 * g, EXPERTS);
          else for (int g = g0; g < g1; g++) for (int i = 0; i < n; i++) {
              const uint16_t *r = w + (size_t)g * 16 * D; const int32_t *f = (const int32_t *)(m.fin16 + (size_t)i * D); __m512 s[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
              for (int j = 0; j < D / 2; j += 4) for (int u = 0; u < 4; u++) s[u] = _mm512_dpbf16_ps(s[u], (__m512bh)_mm512_loadu_si512(r + (j + u) * 32), (__m512bh)_mm512_set1_epi32(f[j + u]));
              _mm512_storeu_ps(m.gates + (size_t)i * EXPERTS + 16 * g, _mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
          } }
        P.barrier([&] { choose(m, L); m.task = 0; }); lap(8);
        const bool few = n <= FEW; if (!few) memset(m.add[t], 0, (size_t)n * WHOLE * 4);
        const auto gather = [](Coarse &to, const Coarse &x, const int *which, int c) { for (int i = 0; i < c; i++) { memcpy(to.q + (size_t)i * D, x.q + (size_t)which[i] * D, D); memcpy(to.s + i * (D / 128), x.s + which[i] * (D / 128), D / 128 * 4); memcpy(to.sum + i * (D / 128), x.sum + which[i] * (D / 128), D / 128 * 4); } };
        const auto bend = [&](const float *g, int i, Coarse &to) { alignas(64) float y[FF], u[FF]; for (int k = 0; k < FF; k += 16) _mm512_store_ps(y + k, gate(_mm512_loadu_ps(g + k), _mm512_loadu_ps(g + FF + k))); hadamard(y, L.signs_ff, u, FF, 128); to.put(i, u); };       // between the two matrices of an expert
        const auto run = [&](int e) {
            const int from = m.first[e], c = m.first[e + 1] - from; const uint8_t *w = L.w + L.at.experts + e * L.at.expert; float *h = m.hidden[t], *o = few && c == 1 ? m.each + (size_t)m.pair[from].slot * WHOLE : m.lat[t]; int which[NMAX]; const Coarse *x = &m.coarse; Coarse &b = m.mine[t], &f = m.half[t];
            for (int i = 0; i < c; i++) which[i] = m.pair[from + i].pos;
            if (c > SINGLE || !few) { gather(b, *x, which, c); x = &b; }
            expert(L.at.up, w, 0, panels_of(L.at.up, 2 * FF), *x, which, c, h, WHOLE);
            for (int i = 0; i < c; i++) bend(h + (size_t)i * WHOLE, i, f), which[i] = i;
            expert(L.at.down, w + L.at.second, 0, panels_of(L.at.down, D), f, which, c, o, WHOLE);
            if (few) { if (c > 1) for (int i = 0; i < c; i++) memcpy(m.each + (size_t)m.pair[from + i].slot * WHOLE, o + (size_t)i * WHOLE, D * 4); return; }
            for (int i = 0; i < c; i++) { float *to = m.add[t] + (size_t)m.pair[from + i].pos * WHOLE; const float *y = o + (size_t)i * WHOLE; const __m512 k = _mm512_set1_ps(m.pair[from + i].share); for (int d = 0; d < D; d += 16) _mm512_storeu_ps(to + d, _mm512_fmadd_ps(_mm512_loadu_ps(y + d), k, _mm512_loadu_ps(to + d))); }
        };
        // Few positions: every thread takes the next expert, and those that are left over when each thread has had the same number are done by all threads together.
        if (few) {
            const int alone = m.n_used / T * T; for (int j; (j = m.task++) < alone;) run(m.used[j]);
            for (int j = alone; j < m.n_used; j++) {
                const int e = m.used[j], from = m.first[e], c = m.first[e + 1] - from, u0 = panels_of(L.at.up, 2 * FF) * t / T, u1 = panels_of(L.at.up, 2 * FF) * (t + 1) / T, d0 = panels_of(L.at.down, D) * t / T, d1 = panels_of(L.at.down, D) * (t + 1) / T; const uint8_t *w = L.w + L.at.experts + e * L.at.expert; int which[FEW], row[FEW];
                for (int i = 0; i < c; i++) which[i] = m.pair[from + i].pos, row[i] = i; const Coarse *x = &m.coarse; if (c > SINGLE) { P.barrier([&] { gather(m.mine[T], m.coarse, which, c); }); x = &m.mine[T]; }
                expert(L.at.up, w, u0, u1, *x, which, c, m.hidden[T] + u0 * rows_of(L.at.up), WHOLE); P.barrier([&] { for (int i = 0; i < c; i++) bend(m.hidden[T] + (size_t)i * WHOLE, i, m.half[T]); });
                float *o = m.lat[t]; expert(L.at.down, w + L.at.second, d0, d1, m.half[T], row, c, o, WHOLE); const int r = d0 * rows_of(L.at.down), z = std::min((int)D, d1 * rows_of(L.at.down)); for (int i = 0; i < c; i++) memcpy(m.each + (size_t)m.pair[from + i].slot * WHOLE + r, o + (size_t)i * WHOLE, (z - r) * 4); if (j + 1 < m.n_used) P.barrier();
            }
        } else for (int e : m.work[t]) run(e);
        lap(9); P.barrier(); lap(10);
        if (few) for (int i = 0; i < n; i++) { float *y = row(m.raw_a, i) + 16 * r0; const float *e = m.each + (size_t)i * CHOSEN * WHOLE + 16 * r0, *share = m.share + i * CHOSEN; for (int k = 0; k < width; k += 16) { __m512 s = _mm512_mul_ps(_mm512_loadu_ps(e + k), _mm512_set1_ps(share[0])); for (int j = 1; j < CHOSEN; j++) s = _mm512_fmadd_ps(_mm512_loadu_ps(e + j * WHOLE + k), _mm512_set1_ps(share[j]), s); _mm512_storeu_ps(y + k, s); } }
        else for (int i = 0; i < n; i++) { float *y = row(m.raw_a, i) + 16 * r0; for (int k = 0; k < width; k += 16) { __m512 s = _mm512_loadu_ps(m.add[0] + (size_t)i * WHOLE + 16 * r0 + k); for (int u = 1; u < T; u++) s = _mm512_add_ps(s, _mm512_loadu_ps(m.add[u] + (size_t)i * WHOLE + 16 * r0 + k)); _mm512_storeu_ps(y + k, s); } }
        after(m.raw_a, V.f, L.post_ffn, false);
        P.barrier([&] { trace(2 * v + 1); }); lap(11);
    }
    // the output for the last `want` positions
    const int f = n - m.want; mine(n, a, z);
    for (int i = m.draft.on ? a : std::max(a, f); i < z; i++) { alignas(64) float now_[D], y[D]; rms(row(m.x, i), now_, D); const float *s[5]; for (int j = 0; j < states; j++) s[j] = row(m.state[j], i); s[states] = now_; mix(s, states + 1, m.out_states, y); rms(y, row(m.last, i), D, m.out_norm); if (i >= f) m.final.put(i - f, row(m.last, i), 0, D); if (m.draft.on) memcpy(m.feat + ((size_t)i * FEATURES + 3) * D, row(m.last, i), D * 4); }
    P.barrier([&] { m.task = 0; }); const bool draws = m.taste && m.taste->plain(); if (draws) for (Found &b : m.found[t]) b = {-1e30f, WORDS};
    if ((m.logits || draws) && m.want) for (int c; (c = m.task++) < WORDS / 512 + 1;) {
        static thread_local float *y = (float *)big((size_t)SEEN * 512 * 4); const int p = c * 32, count = std::min(32, (WORDS + 15) / 16 - p); if (count <= 0) continue; multiply<FIVE>(m.head + (size_t)p * (D / 64) * FIVE, count, m.final, m.want, y, 512);
        for (int i = 0; i < m.want; i++) {
            const float heat = draws && m.taste->temperature > 0 ? 1 / m.taste->temperature : 1; const Dice dice(draws ? m.taste->seed : 0, p0 + f + i + 1);
            for (int k = 0; k < count * 16; k += 16) {
                const int w = p * 16 + k; const __mmask16 real = w + 16 <= WORDS ? 0xFFFF : (1 << (WORDS - w)) - 1; __m512 u = _mm512_mul_ps(tanh512(_mm512_mul_ps(_mm512_loadu_ps(y + (size_t)i * 512 + k), _mm512_set1_ps(1 / 30.f))), _mm512_set1_ps(30)); if (m.logits) _mm512_mask_storeu_ps(m.logits + (size_t)i * WORDS + w, real, u);
                if (draws) { if (m.taste->temperature > 0) u = _mm512_fmadd_ps(u, _mm512_set1_ps(heat), Dice::numbers(dice, sixteen(w))); best_of(m.found[t][i], u, w, real); }
            }
        }
    }
    P.barrier([&] { if (draws) for (int i = 0; i < m.want; i++) { Found b = m.found[0][i]; for (int u = 1; u < T; u++) { const Found &c = m.found[u][i]; if (c.score > b.score || (c.score == b.score && c.word < b.word)) b = c; } m.choice[i] = b.word; } }); lap(12);
}

// Appends n tokens. logits: of the last `want` of them; or, with a taste, the word that is drawn after each of these, in m.choice.
static void step(Inkling &m, const int *tokens, int n, int want, float *logits, const Taste *taste = 0) {
    if (m.pos + n > m.n_ctx) die("the context is full"); if (n > NMAX) die("too many tokens in a pass"); m.tokens = tokens, m.n = n, m.want = want, m.logits = logits, m.taste = taste;
    if (m.draft.on) m.draft.words.see(tokens, n); m.pool.run([](void *c, int t) { Inkling &m = *(Inkling *)c; pass(m, t); if (m.draft.on) inject(m.draft, m.pool, t, m.feat, m.pos, m.n); }, &m); m.pos += n;
}

// ---- guesses
static void lists(Inkling &m, int t) {                                            // the best words of every guess
    Drafter &d = m.draft; const Short &S = d.words; enum { PIECE = 512 }; static thread_local float *y = (float *)big((size_t)8 * PIECE * 4); for (List &l : d.part[t]) for (float &x : l.score) x = -1e30f; m.pool.barrier([&] { m.task = 0; });
    for (int p; (p = m.task++ * PIECE) < S.rows();) {
        const int n = std::min((int)PIECE, S.rows() - p); multiply<FIVE>(S.w + (size_t)p / 16 * (D / 64) * FIVE, n / 16, d.in, LEVELS, y, PIECE);
        for (int l = 0; l < LEVELS; l++) for (int k = 0; k < n; k += 16) offer(d.part[t][l], _mm512_loadu_ps(y + l * PIECE + k), p + k, p + k + 16 <= S.FREQUENT ? 0xFFFF : _mm512_cmpge_epi32_mask(_mm512_loadu_si512(S.word + p + k), _mm512_setzero_si512()));
    }
}
static void plan(Inkling &m) {                                                    // the next pass: the newest token and the guesses after it that are worth their time
    Drafter &d = m.draft; for (int l = 0; l < LEVELS; l++) { List &to = d.list[l]; int at[T] = {}; for (int j = 0; j < TOP; j++) { int b = -1; for (int t = 0; t < T; t++) if (at[t] < TOP && (b < 0 || d.part[t][l].score[at[t]] > d.part[b][l].score[at[b]])) b = t; to.score[j] = d.part[b][l].score[at[b]], to.word[j] = d.words.word[d.part[b][l].word[at[b]]], at[b]++; } }
    const float T_ = m.taste->temperature; const double least = m.pace.least(m.pos); double path = 1; int n = 1;
    for (int l = 0; l < m.guesses && n < FEW && m.pos + n < m.n_ctx; l++) {
        alignas(64) float s[TOP]; follow(d, l, m.chain[l], s); float all = 0, top = -1e30f; int best = 0;
        for (int j = 0; j < TOP; j += 16) { __m512 x = _mm512_load_ps(s + j); if (T_ > 0) x = _mm512_mul_ps(x, _mm512_set1_ps(1 / T_)); if (T_ > 0 && m.pace.foresee) x = _mm512_add_ps(x, Dice::numbers(Dice(m.taste->seed, m.pos + 1 + l), _mm512_load_si512(d.list[l].word + j))); _mm512_store_ps(s + j, _mm512_mul_ps(x, _mm512_set1_ps(m.pace.sharp[l]))); }
        for (int j = 0; j < TOP; j++) if (s[j] > top) top = s[j], best = j; for (int j = 0; j < TOP; j++) all += expf(s[j] - top); path /= all; if (path < least) break; m.chain[n++] = d.list[l].word[best];
    }
    m.n = m.want = n;
}
// One pass with guesses: afterwards the first m.kept of m.chain are in the context, and m.choice has the words after each of them.
static void round(Inkling &m, int t) {
    double clock = now(); const auto lap = [&](int k) { if (!t) { const double c = now(); m.spent[k] += c - clock; clock = c; } };
    if (m.guesses) { m.pool.barrier([&] { word(m, m.chain[0], m.draft.last); rms(m.draft.last, m.draft.first, D, m.in_norm); m.draft.at = m.pos; }); guess(m.draft, m.pool, t); lap(13); lists(m, t); m.pool.barrier([&] { plan(m); }); lap(14); }
    pass(m, t); clock = now(); m.pool.barrier([&] { if (!m.taste->plain()) for (int i = 0; i < m.n; i++) m.choice[i] = draw(m.all + (size_t)i * WORDS, *m.taste, m.pos + i + 1); int k = 1; while (k < m.n && m.chain[k] == m.choice[k - 1]) k++; m.kept = k; });
    if (m.draft.on) inject(m.draft, m.pool, t, m.feat, m.pos, m.kept); lap(15);
}

// Everything that the next pass needs from the ones before, handed to part(address, bytes). far: with the caches of the layers that see everything.
template <class F> static void parts(Inkling &m, int pos, bool far, bool reading, F &&part) {
    const auto cache = [&](KV &c) { const int slots = std::min(c.ring, (pos + 63) / 64 * 64); part(c.units, (size_t)slots / 64 * UNIT); part(c.ks, (size_t)slots * 4); part(c.vs, (size_t)slots * 4); };
    for (int v = 0; v < VISITS; v++) { Visit &V = m.visit[v]; for (KV &c : V.kv) cache(c); if (far && global_layer(layer_of(v))) for (Far &c : V.far) { const size_t slots = (pos + 127) / 128 * 128; part(c.high, slots * HD), part(c.low, slots * HD), part(c.ks, slots * 4), part(c.vs, slots * 4), part(c.side, slots / 64 * sizeof(Far::Side)); } part(V.k, (size_t)TAIL * KVS * HD * 4); part(V.v, (size_t)TAIL * KVS * HD * 4); part(V.a, (size_t)TAIL * D * 4); part(V.f, (size_t)TAIL * D * 4); }
    if (!m.draft.on) return; for (DraftLayer &l : m.draft.layer) for (KV &c : l.kv) cache(c);
    Short &S = m.draft.words; std::vector<int> w(S.word + S.FREQUENT, S.word + S.ALL); int added = S.added; part(&added, 4); part(w.data(), w.size() * 4); if (reading) { S.clear(); for (int k = 0; k < S.SEEN; k++) if (w[k] >= 0) S.take(S.FREQUENT + k, w[k]); S.added = added; }
}

// ---- for Python
static std::string text(const std::string &path) { std::string s; if (FILE *f = fopen(path.c_str(), "r")) { char b[4096]; for (size_t n; (n = fread(b, 1, sizeof b, f));) s.append(b, n); fclose(f); } else die(("missing: " + path).c_str()); return s; }
static uint8_t *load(const std::string &path, size_t &size) {                      // a file on huge pages
    const int f = open(path.c_str(), O_RDONLY); struct stat st; if (f < 0 || fstat(f, &st)) die(("missing: " + path).c_str()); const size_t all = size = st.st_size; uint8_t *w = (uint8_t *)big(all); std::atomic<size_t> next{0}; std::vector<std::thread> th;
    for (int t = 0; t < T; t++) th.emplace_back([&] { const size_t S = 16 << 20; for (size_t a; (a = next.fetch_add(S)) < all;) for (size_t i = a; i < std::min(all, a + S);) { const ssize_t r = pread(f, w + i, std::min(all, a + S) - i, i); if (r <= 0) die("a file is too short"); i += r; } posix_fadvise(f, 0, 0, POSIX_FADV_DONTNEED); });
    for (auto &t : th) t.join(); close(f); return w;
}
extern "C" {
Inkling *inkling_open(const char *dir, int n_ctx) {
    Inkling *m = new Inkling; const std::string d = std::string(dir) + "/"; m->n_ctx = n_ctx; size_t size, small; const uint8_t *w = load(d + "weights.bin", size); m->words = load(d + "words.bin", small); const float *s = (const float *)load(d + "small.bin", small);
    std::map<std::string, const float *> f; { const std::string names = text(d + "small.txt"); size_t at = 0; for (size_t i = 0; i < names.size();) { const size_t a = names.find(' ', i), b = names.find('\n', a); f[names.substr(i, a - i)] = s + at; at += atoll(names.c_str() + a); i = b + 1; } if (at * 4 != small) die("small.bin does not fit small.txt"); }
    const auto get = [&](const std::string &name) { const auto i = f.find(name); if (i == f.end()) die(("no " + name).c_str()); return i->second; }; const std::string table = text(d + "layers.txt"); const char *p = table.c_str(); Arena &A = m->arena;
    for (int l = 0; l < LAYERS; l++) {
        char *e; const size_t at = strtoull(p, &e, 10); const int up = strtol(e, &e, 10), down = strtol(e, &e, 10); p = e; Layer L(l, up, down); L.w = w + at; const std::string b = "blk." + std::to_string(l) + ".";
        for (int j = 0; j < 3; j++) L.norm[j] = get(b + (global_layer(l) ? std::string("attn_") + "qkv"[j] + "_inp_norm.weight" : "attn_norm.weight"));
        L.states = l ? get(b + "attn_res_query.weight") : 0; L.states_ffn = get(b + "ffn_res_query.weight"); L.q_clip = get(b + "attn_q_clip.weight"); L.rel_clip = get(b + "attn_rel_clip.weight"); L.k_conv = get(b + "attn_k_conv.weight"); L.v_conv = get(b + "attn_v_conv.weight"); L.post = get(b + "attn_post_conv.weight"); L.post_ffn = get(b + "ffn_post_conv.weight");
        L.k_taps = global_layer(l) ? get(b + "attn_k_conv_proj.weight") : 0; L.v_taps = global_layer(l) ? get(b + "attn_v_conv_proj.weight") : 0; L.ffn_norm = get(b + "ffn_norm.weight"); L.bias = get(b + "exp_probs_b.bias"); L.signs = get(b + "ffn_rot_lat_signs.weight"); L.signs_ff = get(b + "ffn_rot_ff_signs.weight"); L.messages = looped(l) ? get(b + "loop_msg_query.weight") : 0;
        const float *r = get(b + "attn_rel_bias.weight"); float *near = A.take<float>(REL * WINDOW); for (int j = 0; j < REL; j++) for (int k = 0; k < WINDOW; k++) near[j * WINDOW + k] = r[j * WINDOW + WINDOW - 1 - k]; L.near = near; m->layer.push_back(L);             // by position instead of distance
    }
    { char *e; m->head = w + strtoull(p, &e, 10); } m->in_norm = get("token_embd_norm.weight"); m->out_norm = get("output_norm.weight"); m->out_states = get("output_res_query.weight");
    for (int v = 0; v < VISITS; v++) { Visit &V = m->visit[v]; const bool all = global_layer(layer_of(v)); for (KV &c : V.kv) c.make(A, all ? (int)RECENT : (int)RING); if (all) for (Far &c : V.far) c.make(A, n_ctx + 64); V.k = A.take<float>(TAIL * KVS * HD); V.v = A.take<float>(TAIL * KVS * HD); V.a = A.take<float>(TAIL * D); V.f = A.take<float>(TAIL * D); }
    const auto states = [&](float *&x) { x = (float *)big((size_t)SEEN * D * 4); }; states(m->x); states(m->start); for (float *&x : m->in) states(x); for (float *&x : m->msg) states(x); for (float *&x : m->state) states(x); for (float *&x : m->bank) states(x); states(m->fin); states(m->raw_a); states(m->last);
    m->att = (float *)big((size_t)SEEN * HEADS * HD * 4); m->gates = (float *)big((size_t)SEEN * EXPERTS * 4); m->pair = (Pair *)big((size_t)NMAX * CHOSEN * sizeof(Pair)); m->fin16 = (uint16_t *)big((size_t)SEEN * D * 2); for (Acts &a : m->act) a.make(A, D); for (Acts &a : m->side) a.make(A, 2 * D); m->out.make(A, HEADS * HD); m->final.make(A, D);
    const auto coarse = [&](Coarse &c, int in) { c.in = in; c.q = A.take<int8_t>((size_t)SEEN * in); c.s = A.take<float>(SEEN * in / 128); c.sum = A.take<int32_t>(SEEN * in / 128); }; coarse(m->coarse, D);
    for (int t = 0; t < T; t++) { m->part[t] = (float *)big((size_t)SEEN * PAIR_PANELS * 16 * 4); m->lat[t] = (float *)big((size_t)SEEN * WHOLE * 4); m->hidden[t] = (float *)big((size_t)SEEN * WHOLE * 4); m->add[t] = (float *)big((size_t)SEEN * WHOLE * 4); coarse(m->mine[t], D); coarse(m->half[t], FF); m->room[t] = (Room *)big(sizeof(Room)); m->far_room[t] = new (big(sizeof(FarRoom))) FarRoom; m->far_batch[t] = (FarBatch *)big(sizeof(FarBatch) * GROUP); }
    m->search = new (big(sizeof(Search) * KVS)) Search[KVS]; for (int g = 0; g < KVS; g++) m->search[g].make(n_ctx + 64);
    m->hidden[T] = (float *)big((size_t)FEW * WHOLE * 4); coarse(m->mine[T], D); coarse(m->half[T], FF); m->each = (float *)big((size_t)FEW * CHOSEN * WHOLE * 4); m->pool.start(); return m;
}
void inkling_step(Inkling *m, const int *tokens, int n, int want, float *logits) { step(*m, tokens, n, want, logits); }
// Loads the drafter; from then on every pass tells it about the text.
void inkling_drafter(Inkling *m, const char *dir) {
    const std::string d = std::string(dir) + "/", table = text(d + "draft.txt"); size_t size; const uint8_t *w = load(d + "draft.bin", size); struct Row { size_t at; int kind, count, in; }; std::map<std::string, Row> f; char name[64]; Row r; int used;
    for (const char *p = table.c_str(); sscanf(p, "%63s %zu %d %d %d%n", name, &r.at, &r.kind, &r.count, &r.in, &used) == 5; p += used) f[name] = r;
    const auto get = [&](const std::string &n) { const auto i = f.find(n); if (i == f.end()) die(("no " + n).c_str()); return i->second; }; const auto vec = [&](const std::string &n) { return (const float *)(w + get(n).at); }; const auto mat = [&](const std::string &n) { const Row r = get(n); return Matrix{w + r.at, r.kind, r.count, r.in}; };
    Drafter &D_ = m->draft; D_.fc = mat("fc"), D_.turn = mat("turn"), D_.fc_norm = vec("fc_norm"), D_.norm = vec("norm"), D_.before = (const uint16_t *)(w + get("before").at), D_.after = (const uint16_t *)(w + get("after").at);
    for (int l = 0; l < DEPTH; l++) { DraftLayer &L = D_.layer[l]; const std::string b = std::to_string(l) + "."; for (int j = 0; j < 2; j++) { const std::string c = b + (j ? "forward." : "attention."); L.mix[j] = mat(c + "mix"), L.base[j] = vec(c + "base"), L.norm[j] = vec(c + "norm"); } L.qkv = mat(b + "qkv"), L.out = mat(b + "out"), L.open = mat(b + "open"), L.down = mat(b + "down"), L.q_norm = vec(b + "q_norm"), L.k_norm = vec(b + "k_norm"); }
    D_.make(m->arena); size_t bytes; const uint8_t *frequent = load(d + "frequent.bin", bytes); if (bytes != Short::FREQUENT * 4) die("frequent.bin has a wrong size"); D_.words.open(m->head, (const int *)frequent); m->feat = (float *)big((size_t)SEEN * FEATURES * D * 4); alignas(64) float y[D]; word(*m, MASK, y); rms(y, D_.mask, D, m->in_norm);
}
// Appends `n` tokens and then its own words until one of `stops` (it is part of the result, but not appended) or `most` words. guesses: how many words the
// drafter may guess for a pass, 0 to 7; they change the speed, not the words. when: seconds since the start for every word. report [26]: passes, their positions, how many passes kept 1 .. 8 positions, how many had 1 .. 8, and the ms that these took.
int inkling_write(Inkling *m, const int *tokens, int n, int most, float temperature, float top_p, float min_p, int top_k, uint64_t seed, const int *stops, int n_stops, int guesses, int *out, double *when, double *report) {
    const Taste taste{temperature, top_p, min_p, top_k, seed}; const double t0 = now(); if (!m->all && !taste.plain()) m->all = (float *)big((size_t)FEW * WORDS * 4 + 64); m->guesses = m->draft.on ? std::min(guesses, (int)LEVELS) : 0; if (most < 1) return 0;
    for (int i = 0; i < n; i += NMAX) step(*m, tokens + i, std::min((int)NMAX, n - i), i + NMAX >= n, taste.plain() ? 0 : m->all, &taste);
    out[0] = taste.plain() ? m->choice[0] : draw(m->all, taste, m->pos); when[0] = now() - t0; int c = 1; const auto stop = [&](int w) { return std::find(stops, stops + n_stops, w) != stops + n_stops; }; m->pace.time = m->pace.words = 0;
    while (c < most && !stop(out[c - 1]) && m->pos < m->n_ctx) {
        m->chain[0] = out[c - 1]; if (m->draft.on) m->draft.words.see(m->chain, 1); m->tokens = m->chain, m->n = m->want = 1, m->logits = taste.plain() ? 0 : m->all, m->taste = &taste; const int p = m->pos;
        m->pool.run([](void *c, int t) { round(*(Inkling *)c, t); }, m); int k = 0; const double at = now() - t0; for (bool on = true; on && k < m->kept && c < most; k++) out[c] = m->choice[k], when[c++] = at, on = !stop(out[c - 1]);
        m->pos = p + k; m->pace.words += k, m->pace.time += m->pace.base + m->pace.base_far * p / 1024 + m->n * (m->pace.node + m->pace.node_far * p / 1024); report[0]++, report[1] += m->n, report[1 + k]++, report[9 + m->n]++, report[17 + m->n] += (at - (when[c - k - 1])) * 1e3;
    }
    return c;
}
// The guesses after `token`, which comes next: the 32 words and scores of every level, without the correction for the word before.
void inkling_guess(Inkling *m, int token, int *words, float *scores) {
    static const Taste greedy; m->chain[0] = token; m->taste = &greedy; m->guesses = 0;
    m->pool.run([](void *c, int t) { Inkling &m = *(Inkling *)c; m.pool.barrier([&] { word(m, m.chain[0], m.draft.last); rms(m.draft.last, m.draft.first, D, m.in_norm); m.draft.at = m.pos; }); guess(m.draft, m.pool, t); lists(m, t); m.pool.barrier([&] { plan(m); }); }, m);
    for (int l = 0; l < LEVELS; l++) memcpy(words + l * TOP, m->draft.list[l].word, TOP * 4), memcpy(scores + l * TOP, m->draft.list[l].score, TOP * 4);
}
// For tuning, right after a pass of `n` tokens: what the drafter guesses at every `stride`-th of them, but the last seven, from the first on. words, scores [count][7][32]: the lists, with
// the correction for the word that really stands before; states [count][7][D] or 0. Returns the count.
int inkling_record(Inkling *m, const int *tokens, int n, int stride, int *words, float *scores, float *states) {
    static const Taste greedy; m->taste = &greedy; m->guesses = 0; const int count = (n - LEVELS - 1) / stride + 1, end = m->pos;
    for (int c = count - 1; c >= 0; c--) {                                        // backwards, because the guesses overwrite the keys of the positions after them
        m->chain[0] = tokens[c * stride]; m->pos = end - n + c * stride; m->pool.run([](void *c, int t) { Inkling &m = *(Inkling *)c; m.pool.barrier([&] { word(m, m.chain[0], m.draft.last); rms(m.draft.last, m.draft.first, D, m.in_norm); m.draft.at = m.pos; }); guess(m.draft, m.pool, t); lists(m, t); m.pool.barrier([&] { plan(m); }); }, m);
        for (int l = 0; l < LEVELS; l++) { memcpy(words + ((size_t)c * LEVELS + l) * TOP, m->draft.list[l].word, TOP * 4); follow(m->draft, l, tokens[c * stride + l], scores + ((size_t)c * LEVELS + l) * TOP); } if (states) memcpy(states + (size_t)c * LEVELS * D, m->draft.last, (size_t)LEVELS * D * 4);
    }
    m->pos = end; m->n = n; m->pool.run([](void *c, int t) { Inkling &m = *(Inkling *)c; inject(m.draft, m.pool, t, m.feat, m.pos - m.n, m.n); }, m); return count;
}
void inkling_numbers(uint64_t seed, int place, const int *words, int n, float *out) { const Dice d(seed, place); for (int i = 0; i < n; i++) out[i] = _mm512_cvtss_f32(Dice::numbers(d, _mm512_set1_epi32(words[i]))); }
int inkling_cut(Inkling *m, int pos) { if (pos > m->pos || pos < 0 || (pos && m->pos - pos > TAIL - 3)) return -1; m->pos = pos; if (!pos && m->draft.on) m->draft.words.clear(); return 0; }       // the convolutions need the inputs of the three positions before
// foresee = 0: the drafter does not know the random numbers of the draw, for comparison.
void inkling_pace(Inkling *m, float base, float node, float base_far, float node_far, const float *sharp, int foresee) { m->pace.foresee = foresee; m->pace.base = base, m->pace.node = node, m->pace.base_far = base_far, m->pace.node_far = node_far; if (sharp) memcpy(m->pace.sharp, sharp, sizeof m->pace.sharp); }
// Writes the context to a file or reads it back: 17 KB for every token, and 260 MB.
int inkling_keep(Inkling *m, const char *path, int read) {
    FILE *f = fopen(path, read ? "rb" : "wb"); if (!f) return -1; bool good = true; const auto part = [&](void *p, size_t n) { for (size_t i = 0; good && i < n; i += 64 << 20) { const size_t k = std::min(n - i, (size_t)64 << 20); good = (read ? fread((char *)p + i, 1, k, f) : fwrite((char *)p + i, 1, k, f)) == k; } };
    int head[4] = {0x4B4E4931, m->pos, (int)m->draft.on, 4}; part(head, sizeof head); if (!good || head[0] != 0x4B4E4931 || head[1] > m->n_ctx || head[2] != (int)m->draft.on || head[3] != 4) { fclose(f); return -2; }
    parts(*m, head[1], true, read, part); if (read && good) m->pos = head[1]; return fclose(f) || !good ? -3 : 0;
}
// Remembers this place in the text (back = 0), or goes back to it (back = 1), which takes a moment: the caches of the layers that see everything only grow.
int inkling_mark(Inkling *m, int back) {
    static std::vector<char> kept; static int pos = -1; if (back && (pos < 0 || pos > m->pos)) return -1; if (!back) kept.clear(), pos = m->pos; size_t at = 0;
    parts(*m, pos, false, back, [&](void *p, size_t n) { if (back) memcpy(p, kept.data() + at, n), at += n; else kept.insert(kept.end(), (char *)p, (char *)p + n); }); m->pos = pos; return 0;
}
int inkling_pos(Inkling *m) { return m->pos; }
void inkling_trace(Inkling *m, float *to) { m->trace = to; }                       // [96][n][D]: the states after the attention and after the experts of every visit
const float *inkling_last(Inkling *m) { return m->last + (size_t)(m->n - m->want) * D; }      // [want][D]: what the output matrix takes
void inkling_spent(Inkling *m, double *s, int clear) { memcpy(s, m->spent, sizeof m->spent); memcpy(s + 20, m->draft.spent, sizeof m->draft.spent); if (clear) memset(m->spent, 0, sizeof m->spent), memset(m->draft.spent, 0, sizeof m->draft.spent); }
}
