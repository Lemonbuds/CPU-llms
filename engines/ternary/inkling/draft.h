// The drafter, a small DFlash-2 network: it guesses the seven tokens after the newest one, all at once. reference_draft.py says the same in plain NumPy.
//
// It knows the text through four states of the big model for every token before the newest one (inject), and keeps its own keys and values of the last 2048 of
// them. Every guess is a list of 32 words; how likely each is depends on the word that is taken before it (follow). It guesses from the words that
// are frequent in English and code, and from those that the text has had already (Short).
#pragma once
#include "attend.h"
#include "draw.h"
#include "panels.h"

enum { DEPTH = 5, GUESSES = 8, LEVELS = 7, QUERIES = 32, GROUPS = D / 16, SIGHT = 2048, RANK = 256, SHARE = D / T, PANELS = SHARE / 16 };     // layers; positions of a pass: the newest token and seven unknown ones; a thread's part of the outputs, and of the panels
struct DraftLayer { Matrix mix[2], qkv, out, open, down; const float *base[2], *norm[2], *q_norm, *k_norm; KV kv[KVS]; };       // qkv: for each thread the queries, keys and values of two key heads; open: for each thread its part of gate and up; mix, base: the convolutions of the attention and of the feed-forward part
// A part of the output matrix: the most frequent words, then the other words of the text, the oldest of which make room for new ones.
struct Short {
    enum { FREQUENT = 40960, SEEN = 4096, ALL = FREQUENT + SEEN }; uint8_t *w = 0; const uint8_t *head = 0; int word[ALL], place[WORDS], added = 0;
    void take(int k, int new_word) {                                              // row k becomes a copy of the word's row
        const size_t panel = (size_t)(D / 64) * FIVE; const uint8_t *from = head + new_word / 16 * panel; uint8_t *to = w + k / 16 * panel; const int a = new_word % 16, b = k % 16;
        for (int u = 0; u < D / 64; u++, from += FIVE, to += FIVE) { for (int h = 0; h < 64; h += 32) memcpy(to + h + 2 * b, from + h + 2 * a, 2); for (int l = 64; l < FIVE; l += 64) memcpy(to + l + 4 * b, from + l + 4 * a, 4); }
        word[k] = new_word, place[new_word] = k;
    }
    void open(const uint8_t *head_, const int *frequent) { head = head_; w = (uint8_t *)big((size_t)ALL / 16 * (D / 64) * FIVE); for (int &p : place) p = -1; for (int &x : word) x = -1; for (int k = 0; k < FREQUENT; k++) take(k, frequent[k]); }
    void see(const int *tokens, int n) { for (int i = 0; i < n; i++) if (tokens[i] < WORDS && place[tokens[i]] < 0) { const int k = FREQUENT + added++ % SEEN; if (word[k] >= 0) place[word[k]] = -1; take(k, tokens[i]); } }
    void clear() { for (int k = FREQUENT; k < ALL; k++) if (word[k] >= 0) place[word[k]] = -1, word[k] = -1; added = 0; }
    int rows() const { return FREQUENT + (std::min(added, (int)SEEN) + 15) / 16 * 16; }
};
struct Drafter {
    bool on = false; Short words; double spent[12] = {}; DraftLayer layer[DEPTH]; Matrix fc, turn; const float *fc_norm, *norm; const uint16_t *before, *after; int at = 0;     // before, after: [VOCAB][RANK], BF16; at: the position of the newest token
    alignas(64) float first[D], mask[D]; float *e, *p, *x, *mix, *y[T], *o, *last, *angle, *turned; Acts big_in, in, side, heads, wide; Room *room[T]; List list[LEVELS], part[T][LEVELS];
    void make(Arena &A) {
        const auto take = [&](size_t n) { return A.take<float>(n); }; const int rows = NMAX + 32; e = take(GUESSES * D); p = take(rows * (size_t)D); x = take(GUESSES * D); mix = take(GUESSES * 4 * GROUPS); o = take(GUESSES * WIDTH); last = take(GUESSES * D); turned = take(GUESSES * RANK); angle = take((size_t)4096 * HD);
        for (float *&q : y) q = take(std::max<size_t>(GUESSES * 2 * WIDTH / T, (size_t)rows * 512)); big_in.make(A, FEATURES * D); in.make(A, D); side.make(A, D); heads.make(A, QUERIES * HD); wide.make(A, WIDTH);
        for (DraftLayer &l : layer) for (KV &c : l.kv) c.make(A, 4096); for (Room *&r : room) { r = (Room *)big(sizeof(Room)); for (Query &q : r->query) q.sink = -1e30f; } on = true;
    }
    float *turns(int pos) const { return angle + (size_t)(pos % 4096) * HD; }      // cosines [64], sines [64]
    void set_turns(int pos) { float *a = turns(pos); for (int i = 0; i < HD / 2; i++) { const double v = pos * pow(THETA, -2. * i / HD); a[i] = cos(v), a[i + HD / 2] = sin(v); } }
    void turn_head(const float *in, const float *w, int pos, float *y) const {     // norm and rotation of a head of queries or keys
        alignas(64) float z[HD]; rms(in, z, HD, w); const float *a = turns(pos);
        for (int i = 0; i < 64; i += 16) { const __m512 u = _mm512_load_ps(z + i), v = _mm512_load_ps(z + 64 + i), c = _mm512_loadu_ps(a + i), s = _mm512_loadu_ps(a + 64 + i); _mm512_storeu_ps(y + i, _mm512_fmsub_ps(u, c, _mm512_mul_ps(v, s))); _mm512_storeu_ps(y + 64 + i, _mm512_fmadd_ps(u, s, _mm512_mul_ps(v, c))); }
    }
    // y (+)= the convolution of x over this position and the one before, channels [from, to); its weights depend on the position (mix). side 0: before a part of a layer, 1: after it
    void convolve(const float *base, int side, const float *x, size_t xs, int i, int from, int to, float *y, bool add) const {
        const float *now = x + i * xs, *old = x + (i - 1) * xs, *m = mix + (size_t)i * 4 * GROUPS + side * 2 * GROUPS, *b = base + (size_t)side * 2 * D;
        for (int c = from; c < to; c += 16) {
            __m512 s = _mm512_mul_ps(_mm512_loadu_ps(now + c - from), _mm512_add_ps(_mm512_loadu_ps(b + c), _mm512_set1_ps(m[c / 16]))); if (i) s = _mm512_fmadd_ps(_mm512_loadu_ps(old + c - from), _mm512_add_ps(_mm512_loadu_ps(b + D + c), _mm512_set1_ps(m[GROUPS + c / 16])), s);
            _mm512_storeu_ps(y + c - from, add ? _mm512_add_ps(_mm512_loadu_ps(y + c - from), s) : s);
        }
    }
};

// Tells the drafter about positions [p0, p0 + n): f [n][4][D]. Called by all threads.
static void inject(Drafter &d, Pool &P, int t, const float *f, int p0, int n) {
    int a = n * t / T, z = n * (t + 1) / T; P.barrier([&] { d.big_in.wide = d.side.wide = n > 16; for (int i = 0; i < n; i++) d.set_turns(p0 + i); });
    for (int i = a; i < z; i++) d.big_in.put(i, f + (size_t)i * FEATURES * D, 0, FEATURES * D);
    P.barrier(); d.fc.times(d.big_in, PANELS * t, PANELS * t + PANELS, n, d.p + SHARE * t, D); P.barrier();
    for (int i = a; i < z; i++) { alignas(64) float y[D]; rms(d.p + (size_t)i * D, y, D, d.fc_norm); d.side.put(i, y, 0, D); }
    P.barrier();
    for (DraftLayer &L : d.layer) {
        L.qkv.times(d.side, 96 * t + 64, 96 * t + 96, n, d.y[t], 512);
        for (int g = 0; g < 2; g++) for (int i = 0; i < n; i++) { alignas(64) float k[HD]; const float *y = d.y[t] + (size_t)i * 512 + g * HD; d.turn_head(y, L.k_norm, p0 + i, k); L.kv[2 * t + g].put(p0 + i, k, y + 256); }
    }
    P.barrier();
}
// The states of the seven guesses after the token d.first at position d.at, in d.last and d.turned. Called by all threads.
static void guess(Drafter &d, Pool &P, int t) {
    enum { N = GUESSES }; const int a = N * t / T, z = N * (t + 1) / T, c0 = SHARE * t, c1 = c0 + SHARE; float *const y = d.y[t]; Room &R = *d.room[t]; double clock = now(); const auto lap = [&](int k) { if (!t) { const double c = now(); d.spent[k] += c - clock; clock = c; } };
    P.barrier([&] { d.side.wide = false; for (int i = 0; i < N; i++) d.set_turns(d.at + i), memcpy(d.e + i * D, i ? d.mask : d.first, D * 4); });
    for (DraftLayer &L : d.layer) for (int half = 0; half < 2; half++) {
        for (int i = a; i < z; i++) { rms(d.e + i * D, d.p + i * D, D, L.norm[half]); d.in.put(i, d.p + i * D, 0, D); }
        P.barrier(); lap(0); L.mix[half].times(d.in, PANELS / 4 * t, PANELS / 4 * t + PANELS / 4, N, d.mix + GROUPS * t, 4 * GROUPS); P.barrier(); lap(1);
        for (int i = a; i < z; i++) { d.convolve(L.base[half], 0, d.p, D, i, 0, D, d.x + i * D, false); d.side.put(i, d.x + i * D, 0, D); }
        P.barrier(); lap(2); float *o = d.o + SHARE * t;
        if (!half) {
            L.qkv.times(d.side, 96 * t, 96 * t + 96, N, y, 1536); lap(3);
            for (int g = 0; g < 2; g++) {
                KV &c = L.kv[2 * t + g]; for (int i = 0; i < N; i++) { alignas(64) float k[HD]; const float *from = y + i * 1536 + 1024 + g * HD; d.turn_head(from, L.k_norm, d.at + i, k); c.put(d.at + i, k, from + 256); }
                for (int b = 0; b < N * 4; b += 16) {
                    alignas(64) float q[16 * HD], out[16 * HD]; for (int r = 0; r < 16; r++) { const int i = (b + r) / 4, h = (b + r) % 4; d.turn_head(y + i * 1536 + (4 * g + h) * HD, L.q_norm, d.at + i, q + r * HD); R.query[r].pos = d.at + N - 1; }
                    attend(R, c, q, 16, SIGHT + N, out); for (int r = 0; r < 16; r++) d.heads.put((b + r) / 4, out + r * HD, (8 * t + 4 * g + (b + r) % 4) * HD, HD);
                }
            }
            lap(4); P.barrier(); lap(5); L.out.times(d.heads, PANELS * t, PANELS * t + PANELS, N, o, D); lap(6);
        } else {
            enum { W = WIDTH / T }; L.open.times(d.side, W / 8 * t, W / 8 * t + W / 8, N, y, 2 * W); lap(7);
            for (int i = 0; i < N; i++) { float *g = y + i * 2 * W; for (int k = 0; k < W; k += 16) { const __m512 v = _mm512_loadu_ps(g + k); _mm512_storeu_ps(g + k, _mm512_mul_ps(_mm512_mul_ps(v, sigmoid512(v)), _mm512_loadu_ps(g + W + k))); } d.wide.put(i, g, W * t, W); }
            P.barrier(); lap(8); L.down.times(d.wide, PANELS * t, PANELS * t + PANELS, N, o, D); lap(9);
        }
        for (int i = 0; i < N; i++) d.convolve(L.base[half], 1, o, D, i, c0, c1, d.e + i * D + c0, true);
        P.barrier(); lap(10);
    }
    for (int i = std::max(1, a); i < z; i++) { rms(d.e + i * D, d.last + (i - 1) * D, D, d.norm); d.in.put(i - 1, d.last + (i - 1) * D, 0, D); }
    P.barrier(); d.turn.times(d.in, 4 * t, 4 * t + 4, LEVELS, d.turned + 64 * t, RANK);
}
AI __m512 wide16(const uint16_t *p) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p)), 16)); }
// The scores of the words of a level when `word` stands before them.
static void follow(const Drafter &d, int level, int word, float *score) {
    const List &l = d.list[level]; const float *h = d.turned + level * RANK; alignas(64) float q[RANK]; for (int r = 0; r < RANK; r += 16) _mm512_store_ps(q + r, _mm512_mul_ps(wide16(d.before + (size_t)word * RANK + r), _mm512_loadu_ps(h + r)));
    for (int j = 0; j < TOP; j++) { __m512 s = _mm512_setzero_ps(); for (int r = 0; r < RANK; r += 16) s = _mm512_fmadd_ps(wide16(d.after + (size_t)l.word[j] * RANK + r), _mm512_load_ps(q + r), s); const float y = l.score[j] + _mm512_reduce_add_ps(s); score[j] = CAP * tanhf(y / CAP); }
}
