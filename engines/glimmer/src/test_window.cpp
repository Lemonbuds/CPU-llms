// Test of the attention that the local layers use beside a long context (long_begin .. long_means in engine.cpp).   usage: test_window
// One KV head of a ring with made-up keys, values and queries, a window of 2048 slots. The answer in double precision, with the same BF16 keys, values and
// queries, against the routine and against attend(), which short contexts use. Then the same positions in passes of other sizes, as draft trees with other
// branches between them, with other first slots, and with parts of the work given to another thread's memory must have the same bits, and on a Mac those of
// Apple's matrix unit and those of the cores as well, and of the steps in which the threads share the work there (window_weights .. window_end). The checksum at the end is the same with every processor and compiler.
#include "engine.cpp"
#include <random>
#ifndef STARTS
#define STARTS {5, 700, 2300, 4000, 6143}                                         // positions before the pass
#define SIZES {1, 2, 7, 16, 32}                                                   // positions of the pass
#endif
enum { Q_HEADS = 8, WINDOW = 2048, RING = 72 };                                   // query heads of a call, slots a query sees, chunks of the ring
struct Normal {                                                                    // nearly: a sum of twelve whole numbers, the same with every library
    float operator()(std::mt19937 &rng) const { int x = -6 * 65535; for (int i = 0; i < 12; i++) x += (int)(rng() >> 16); return (float)x / 65536; }
};
static float rough(float x) { uint32_t b; memcpy(&b, &x, 4); b = (b + 0x7fff + (b >> 16 & 1)) & 0xffff0000; memcpy(&x, &b, 4); return x; }      // rounded to BF16
int main() {
    if (!tiles_on()) { puts("no AMX"); return 1; } std::mt19937 rng(1); const Normal normal; bool good = true; uint64_t sum_of_all = 14695981039346656037ull;
#if APPLE_UNIT
    puts(!apple::there() ? "without Apple's matrix unit" : window_on_unit() ? "with Apple's matrix unit" : "Apple's matrix unit does not multiply floats as expected, so the cores do it");
#endif
    const auto memory = [](size_t n) { void *p = aligned_alloc(4096, (n + 4095) & ~4095ul); memset(p, 0, n); return p; };
    const size_t stride = 3 * 64 * HD; KV c; c.k = (uint16_t *)memory(RING * stride * 2); c.v = c.k + 32 * HD; c.stride = stride; c.chunks = RING;
    Long S[2]; for (Long &s : S) s = {(uint16_t *)memory(LONG_Q * HD * 2), (uint16_t *)memory(LONG_BLOCK * 2048), (float *)memory((size_t)LONG_Q * 2048), (__m512 *)memory(LONG_Q * 64), (Tail *)memory(sizeof(Tail))};
    float *const wide = (float *)memory(32 * 4 * (RING * 32 + 64));
#if APPLE_UNIT
    Window all_steps; Window::Piece *piece = new Window::Piece; Window::Part *part = new Window::Part; size_t in_steps = 0;
    for (Asks *&x : all_steps.asks) x = new Asks; for (Window::Piece *&x : all_steps.piece) x = new Window::Piece; for (Window::Part *&x : all_steps.part) x = new Window::Part;
#endif
    for (int start : STARTS) for (int M : SIZES) {
        // the text: M positions after `start`, each with a query per head. Keys and queries as the engine norms them, with a few queries that look at one place
        const int all = start + M; std::vector<float> k((size_t)all * HD), v(k.size()), q((size_t)M * Q_HEADS * HD);
        const auto norm = [](float *x, float to) { double s = 0; for (int i = 0; i < HD; i++) s += x[i] * x[i]; for (int i = 0; i < HD; i++) x[i] = rough(x[i] * to / sqrt(s / HD)); };
        for (float &x : k) x = normal(rng) + .7f;
        for (float &x : v) x = rough(normal(rng) * (rng() % 2000 ? 1 : 6));
        for (int j = 0; j < all; j++) norm(&k[(size_t)j * HD], 1);
        for (int i = 0; i < M * Q_HEADS; i++) { float *x = &q[(size_t)i * HD]; const float *y = &k[(size_t)(all - 1 - rng() % std::min(all, 1500)) * HD]; const float mix = rng() % 3 * .8f; for (int d = 0; d < HD; d++) x[d] = std::fma(mix, y[d], normal(rng)); norm(x, 3.87f); }
        const auto put = [&](int slot, int from) { kv_put(c, slot, &k[(size_t)from * HD], &v[(size_t)from * HD]); };
        std::vector<double> right((size_t)M * Q_HEADS * HD);                         // [head][position][HD]
        for (int h = 0; h < Q_HEADS; h++) for (int m = 0; m < M; m++) {
            double sum = 0, *o = &right[(size_t)(h * M + m) * HD]; std::vector<double> s(start + m + 1); const float *x = &q[(size_t)(h * M + m) * HD]; const int lo = std::max(0, start + m - WINDOW + 1);
            for (int j = lo; j <= start + m; j++) { double z = 0; for (int d = 0; d < HD; d++) z += (double)x[d] * k[(size_t)j * HD + d]; sum += s[j] = exp(z / sqrt((double)HD)); }
            for (int j = lo; j <= start + m; j++) for (int d = 0; d < HD; d++) o[d] += s[j] / sum * v[(size_t)j * HD + d];
        }
        // one pass over nodes that are positions at[i] of the text (or strangers, -1) with the given parents; results of the text's positions
        const auto pass = [&](int base, const std::vector<int> &at, const std::vector<int> &parent, int first, bool give, std::vector<float> &out, int phases = 0) {      // phases: in steps, the sums in so many
            const int n = at.size(); uint64_t see[MAX_POS][2] = {}; int lo[MAX_POS], hi[MAX_POS], depth[MAX_POS]; bool chain = true; std::vector<float> Q((size_t)n * Q_HEADS * HD), P(Q.size());
            for (int i = 0; i < n; i++) {
                const int p = parent[i]; depth[i] = p < 0 ? 0 : depth[p] + 1; if (p >= 0) see[i][0] = see[p][0], see[i][1] = see[p][1];
                see[i][i / 64] |= 1ull << i % 64; chain &= p == i - 1; lo[i] = std::max(0, base + depth[i] - WINDOW + 1); hi[i] = base + i + 1; put(base + i, at[i] < 0 ? rng() % all : at[i]);
                for (int h = 0; h < Q_HEADS; h++) memcpy(&Q[(size_t)(h * n + i) * HD], &q[(size_t)(h * M + (at[i] < 0 ? 0 : at[i] - start)) * HD], HD * 4);
            }
            const Flow mine = long_begin(c, first & ~31, chain ? (base + n + 31) & ~31 : base & ~31, Q_HEADS * n, n, lo, hi, S[0], [&](int i, float *x) { memcpy(x, &Q[(size_t)i * HD], HD * 4); }); Flow f = mine; std::vector<Flow> parts;
#if APPLE_UNIT
            if (phases) {                                                         // the pieces in any order, the sums in memory of several threads, the ends for 2 or 4 heads
                const Window &W = all_steps; OnUnit &unit = *window_on_unit(); in_steps++;
                for (int k = 0; k < n; k++) for (int h = 0; h < 16; h++) { static const float none[HD] = {}; W.asks[k]->put(h, h < Q_HEADS ? &Q[(size_t)(h * n + k) * HD] : none); }
                for (int i = 0, p = rng() % W.PIECES; i < W.PIECES; i++, p = (p + 5) % W.PIECES) window_weights(mine, W, p, unit, *piece), std::swap(piece, all_steps.piece[p]);
                for (int c = 0; c < phases; c++) for (int d = 0; d < W.PARTS; d++) {
                    if (c) part->copy(*W.part[d], n); else part->clear(n);
                    window_sums(mine, W, d, W.PIECES * c / phases, W.PIECES * (c + 1) / phases, unit, *part), std::swap(part, all_steps.part[d]);
                }
                const int heads = phases % 2 ? 2 : 4;
                for (int h = 0; h < Q_HEADS; h += heads) {
                    float *const o = &P[(size_t)h * n * HD]; const Flow end = window_end(mine, W, h, heads, S[1], o);
                    if (!chain) long_tree(end, base & ~31, base, base + n, heads * n, see, o);
                    long_means(S[1], heads * n, o);
                }
                for (int i = 0; i < n; i++) if (at[i] >= 0) for (int h = 0; h < Q_HEADS; h++) memcpy(&out[(size_t)(h * M + at[i] - start) * HD], &P[(size_t)(h * n + i) * HD], HD * 4);
                return (size_t)0;
            }
#endif
            long_run(S[0], f, [&](Flow &x, float) { if (give && x.to - x.from > 32 && x.block < x.blocks && rng() % 3 == 0) { Flow y = x; y.from = x.to -= 32; parts.push_back(y); } });
            for (size_t i = 0; i < parts.size(); i++) long_run(S[1], parts[i], [](Flow &, float) {});
            long_sums(S[0], Q_HEADS * n, P.data()); if (!chain) long_tree(mine, base & ~31, base, base + n, Q_HEADS * n, see, P.data());
            long_means(S[0], Q_HEADS * n, P.data());
            for (int i = 0; i < n; i++) if (at[i] >= 0) for (int h = 0; h < Q_HEADS; h++) memcpy(&out[(size_t)(h * M + at[i] - start) * HD], &P[(size_t)(h * n + i) * HD], HD * 4);
            return parts.size();
        };
        const int old = std::max(0, start - WINDOW + 1); const auto context = [&](int n) { for (int j = std::max(0, n - WINDOW - 40); j < n; j++) put(j, j); };
        std::vector<int> line(M), before(M); for (int i = 0; i < M; i++) line[i] = start + i, before[i] = i - 1;
        std::vector<float> a(right.size()), b(a.size()); context(start); pass(start, line, before, old, false, a);
        std::vector<float> plain(a.size()); { int lo[32]; uint64_t see[32][2]; float o[32][HD]; for (int h = 0; h < Q_HEADS; h++) { for (int m = 0; m < M; m++) lo[m] = std::max(0, start + m - WINDOW + 1), see[m][0] = ~0ull >> (63 - m), see[m][1] = 0; attend(c, old & ~31, start, start + M, &q[(size_t)h * M * HD], M, lo, see, o[0], wide, RING * 32 + 64, false); memcpy(&plain[(size_t)h * M * HD], o, (size_t)M * HD * 4); } }
        double err[2] = {}, size = 0; for (size_t i = 0; i < a.size(); i++) err[0] += (a[i] - right[i]) * (a[i] - right[i]), err[1] += (plain[i] - right[i]) * (plain[i] - right[i]), size += right[i] * right[i];
        const auto same = [&](const char *what) { const bool s = !memcmp(a.data(), b.data(), a.size() * 4); if (!s) printf("   %s: other bits\n", what); good &= s; };
#if APPLE_UNIT
        if (window_on_unit()) { apple::off = true; context(start); pass(start, line, before, old, false, b); apple::off = false; same("without Apple's matrix unit"); }
        if (window_on_unit() && M <= Window::POSITIONS) for (int phases : {1, 3, 4}) { const auto kept = rng; std::fill(b.begin(), b.end(), 0.f); context(start); pass(start, line, before, old, false, b, phases); same("in steps"); rng = kept; }
#endif
        for (const float &x : a) { uint32_t bits; memcpy(&bits, &x, 4); sum_of_all = (sum_of_all ^ bits) * 1099511628211ull; }
        for (int step : {1, 3, 8}) { for (int i = 0; i < M; i += step) { const int n = std::min(step, M - i); std::vector<int> l(line.begin() + i, line.begin() + i + n), p(before.begin(), before.begin() + n); context(start + i); pass(start + i, l, p, std::max(0, start + i - WINDOW + 1), false, b); } same("passes of another size"); }
        if (old >= 32) { context(start); pass(start, line, before, old - 32, false, b); same("another first slot"); }
        size_t given = 0; for (int r = 0; r < 8; r++) {                             // the text as a path in a tree with strangers
            std::vector<int> at, parent; int i = 0, tip = -1; while (i < M) if ((int)at.size() + M - i < LONG_Q / Q_HEADS && rng() % 2) at.push_back(-1), parent.push_back((int)(rng() % at.size()) - 1); else parent.push_back(tip), tip = at.size(), at.push_back(start + i++);
            context(start); apple::off = r / 2 % 2; given += pass(start, at, parent, old, r % 2, b); apple::off = false; same("a tree");
#if APPLE_UNIT
            if (window_on_unit() && (int)at.size() <= Window::POSITIONS) { const auto kept = rng; std::fill(b.begin(), b.end(), 0.f); context(start); pass(start, at, parent, old, false, b, 1 + r % 4); same("a tree in steps"); rng = kept; }
#endif
        }
        printf("%4d + %2d positions: squared error, relative %.2e, that of attend() %.2e; %zu parts given away\n", start, M, err[0] / size, err[1] / size, given); good &= err[0] < 1.2 * err[1] + 1e-12;
    }
#if APPLE_UNIT
    printf("%zu passes in steps\n", in_steps);
#endif
    printf("%s, checksum %016llx\n", good ? "the same bits everywhere, errors as in attend()" : "FAILED", (unsigned long long)sum_of_all); return !good;
}
