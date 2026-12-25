// The attention over the newest slots (long_run in engine.cpp) with its products on Apple's matrix unit (apple_unit.h). Included by engine.cpp.
//
// One instruction of the unit multiplies 16 floats by 16 other ones, each by each; a core has 16 products in the same time, and four cores share a unit. The
// numbers have to be those of the tiles, bit for bit. A tile product adds up even and odd slots (or even and odd places of a key) apart from each other, from
// zero, and then adds both to what it had. So the unit stores two sums for each number that is wanted, and the core puts them together.
//
// The unit takes whole floats, so a chunk of keys and values is spread out first. Queries stand side by side here, 16 at a time: a slot's weights for all of them
// are one line, which the unit can multiply by the slot's values.
#pragma once
#if APPLE_UNIT

struct OnUnit {                                                                   // memory of a thread
    alignas(128) float queries[LONG_Q / 16][HD / 2][2][16];                       // [16 queries][pair of places][which of the two][query]
    float keys[HD / 2][2][2][16];                                                 // of a chunk: [pair of places][half of the slots][which of the two][slot]
    float values[16][HD / 16][2][16];                                             // of a chunk: [pair of slots][16 places][which of the two][place]
    float scores[4][16][2][2][16];                                                // [32 places][slot][half of the slots][even, odd places][query]
    float weights[16][2][16];                                                     // [pair of slots][which of the two][query]
    float sums[4][16][2][2][16];                                                  // [32 places][query][half of the places][even, odd slots][place]
    __m512 total[LONG_Q / 16][16];                                                // sums of the weights: [16 queries][lane of Long::sum][query]
    alignas(64) uint32_t seen[32][16];                                            // [slot][query]
    alignas(128) float some[16][2][2][16];                                        // 32 places of the values of a chunk: [pair of slots][half][which of the two][place]
};
// 32 numbers in BF16 as floats, those at the even places and those at the odd ones.
AI void spread(const uint16_t *from, float (*to)[16]) {
    const uint32x4_t high = vdupq_n_u32(0xFFFF0000);
#pragma GCC unroll 4
    for (int i = 0; i < 16; i += 4) {
        const uint32x4_t x = vreinterpretq_u32_u16(vld1q_u16(from + 2 * i));
        vst1q_f32(to[0] + i, vreinterpretq_f32_u32(vshlq_n_u32(x, 16))), vst1q_f32(to[1] + i, vreinterpretq_f32_u32(vandq_u32(x, high)));
    }
}
// Queries [m.from, m.to) side by side.
static void columns_of(const Flow &m, OnUnit &R) {
    for (int g = m.from / 16; 16 * g < std::min(m.to, m.nq); g++) for (int i = 0; i < 16; i++) {
        const uint16_t *const q = m.of->qb + (size_t)(16 * g + i) * HD;
        for (int d = 0; d < HD / 2; d++) {
            uint32_t x;
            memcpy(&x, q + 2 * d, 4);
            const uint32_t even = x << 16, odd = x & 0xFFFF0000;
            memcpy(&R.queries[g][d][0][i], &even, 4), memcpy(&R.queries[g][d][1][i], &odd, 4);
        }
    }
}
// Weights of the slots of a chunk for 16 queries, rounded to BF16, from the sums of the unit. total: sums of the weights that they are added to, or null. seen: all bits where a
// query sees a slot, or null if they see all.
static __attribute__((noinline)) void weights_on_core(const float (*scores)[16][2][2][16], float (*weights)[2][16], __m512 *total, const uint32_t (*seen)[16]) {
    for (int lane = 0; lane < 16; lane++) {
        __m512 w[2];
#pragma GCC unroll 2
        for (int odd = 0; odd < 2; odd++) {
            const int slot = 2 * lane + odd;
            const auto part = [&](int d) __attribute__((always_inline)) { const float (*const s)[16] = scores[d][slot % 16][slot / 16]; return _mm512_add_ps(_mm512_load_ps(s[0]), _mm512_load_ps(s[1])); };
            const __m512i x = _mm512_castps_si512(exp_weight(_mm512_add_ps(_mm512_add_ps(_mm512_add_ps(part(0), part(1)), part(2)), part(3))));
            // to the nearest number in BF16, to an even one from the middle; exp_weight() gives no number that is too small for that
            __m512i y = _mm512_and_si512(_mm512_add_epi32(_mm512_add_epi32(x, _mm512_set1_epi32(0x7FFF)), _mm512_and_si512(_mm512_srli_epi32(x, 16), _mm512_set1_epi32(1))), _mm512_set1_epi32(0xFFFF0000));
            if (seen) y = _mm512_and_si512(y, _mm512_load_si512(seen[slot]));
            w[odd] = _mm512_castsi512_ps(y), _mm512_store_ps(weights[lane][odd], w[odd]);
        }
        if (total) total[lane] = _mm512_add_ps(_mm512_add_ps(total[lane], w[1]), w[0]);       // as VDPBF16PS adds up pairs
    }
}
// long_tree()'s products. The scores of the 16 queries of a group for the slots of a chunk, a query's in a row; rows of LONG_TAIL numbers.
static void scores_on_unit(const uint16_t *keys, int group, OnUnit &R, float *to) {
    for (int i = 0; i < HD; i++) spread(keys + 32 * i, R.keys[i % 64][i / 64]);
    apple::begin();
    for (int d = 0; d < 4; d++) apple::floats<true>(R.scores[d][0][0][0], 16, R.keys[16 * d][0][0], 64, R.queries[group][16 * d][0]);
    apple::end();
    for (int s = 0; s < 32; s++) for (int i = 0; i < 16; i++) {
        float x = 0;
        for (int d = 0; d < 4; d++) { const float (*const y)[16] = R.scores[d][s % 16][s / 16]; x += y[0][i] + y[1][i]; }
        to[i * LONG_TAIL + s] = x;
    }
}
// The sums over the even and over the odd ones of the first `shared` slots of a chunk, values times weights, for up to 16 queries: [query][place].
static void values_on_unit(const uint16_t *values, const uint16_t (*weights)[LONG_TAIL], int rows, int shared, OnUnit &R, float (*even)[HD], float (*odd)[HD]) {
    for (int i = 0; i < HD; i++) spread(values + 32 * i, R.values[i / 8][i % 8]);
    for (int s = 0; s < 32; s++) for (int i = 0; i < 16; i++) { const uint32_t x = s < shared && i < rows ? (uint32_t)weights[i][s] << 16 : 0; memcpy(&R.weights[s / 2][s % 2][i], &x, 4); }
    apple::begin();
    for (int d = 0; d < 4; d++) apple::floats<false>(R.sums[d][0][0][0], rows, R.values[0][2 * d][0], HD * 2, R.weights[0][0]);
    apple::end();
    for (int d = 0; d < 8; d++) for (int i = 0; i < rows; i++) { const float (*const s)[16] = R.sums[d / 2][i][d % 2]; memcpy(even[i] + 16 * d, s[0], 64), memcpy(odd[i] + 16 * d, s[1], 64); }
}
// A block of chunks for the queries [m.from, m.to), as long_batch() does it. known: chunks whose places are known, also of the next block.
static void block_on_unit(const Flow &m, const uint16_t *const *chunk, int p0, int chunks, int known, OnUnit &R) {
    const Long &S = *m.of;
    const int first = m.from / 16, last = (std::min(m.to, m.nq) + 15) / 16;
    const auto turned = [&](bool back) {                                           // the sums of the weights, whose lanes belong to one query in S
        for (int g = first; g < last; g++) {
            float *const a = (float *)(S.sum + 16 * g), *const b = (float *)R.total[g];
            for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) if (back) a[16 * i + j] = b[16 * j + i]; else b[16 * j + i] = a[16 * i + j];
        }
    };
    turned(false), apple::begin();
    for (int j = 0; j < chunks; j++) {
        const int p = p0 + 32 * j;
        const char *const k = (const char *)chunk[j], *const next = (const char *)chunk[std::min(j + 1, known - 1)];
        for (int i = 0; i < 2 * HD; i++) {                                         // lines: the keys of 16 slots, those of the 16 others, the values
            if (i % 2 == 0) _mm_prefetch(next + 64 * i, _MM_HINT_T0);
            spread((const uint16_t *)(k + 64 * i), i < HD ? R.keys[i % 64][i / 64] : R.values[(i - HD) / 8][i % 8]);
        }
        const bool part = p < m.every || p + 32 > m.until;
        for (int g = first; g < last; g++) {
            const int rows = std::min(16, m.nq - 16 * g);
            for (int d = 0; d < 4; d++) apple::floats<true>(R.scores[d][0][0][0], 16, R.keys[16 * d][0][0], 64, R.queries[g][16 * d][0]);
            if (part) for (int i = 0; i < 16; i++) {
                const int node = (16 * g + i) % m.M, lo = m.lo[node] - p, hi = m.hi[node] - p;
                for (int s = 0; s < 32; s++) R.seen[s][i] = s >= lo && s < hi ? ~0u : 0;
            }
            weights_on_core(R.scores, R.weights, R.total[g], part ? R.seen : 0);
            for (int d = 0; d < 4; d++) apple::floats<false>(R.sums[d][0][0][0], rows, R.values[0][2 * d][0], HD * 2, R.weights[0][0]);
            float *const to = S.acc + (size_t)(g / 2) * 16 * 256 + g % 2 * 512;     // as the tiles lie there: [32 places][half of them][query][place]
            for (int d = 0; d < 4; d++) for (int i = 0; i < rows; i++) for (int half = 0; half < 2; half++) {
                float *const o = to + 1024 * d + 256 * half + 16 * i;
                const float (*const s)[16] = R.sums[d][i][half];
                _mm512_store_ps(o, _mm512_add_ps(_mm512_load_ps(o), _mm512_add_ps(_mm512_load_ps(s[0]), _mm512_load_ps(s[1]))));
            }
        }
    }
    apple::end(), turned(true);
}
// ---- The same for a pass of few positions, in steps that all threads share (FreePass::window). Above, a thread has some heads of queries and does everything for them. So four threads
// spread the same keys and values out, and with one position in the pass the unit's 16 columns hold only four queries. Here a position's queries of all 16 heads that share
// their keys and values stand side by side, and the work is cut where the order of the sums allows it: first the weights, for some chunks and all queries; then the sums, chunk after
// chunk, for some places and all queries; then what comes behind the whole chunks, for some heads.
struct Asks {                                                                      // the queries of a position
    alignas(128) float columns[HD / 2][2][16];                                     // as OnUnit::queries: [pair of places][which of the two][head]
    alignas(64) uint16_t rows[16][HD];                                             // as Long::qb

    void put(int head, const float *x) {
        uint16_t *const q = rows[head];
        for (int i = 0; i < HD; i += 32) _mm512_store_si512(q + i, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(x + i)));
        for (int d = 0; d < HD / 2; d++) {
            uint32_t two;
            memcpy(&two, q + 2 * d, 4);
            const uint32_t even = two << 16, odd = two & 0xFFFF0000;
            memcpy(&columns[d][0][head], &even, 4), memcpy(&columns[d][1][head], &odd, 4);
        }
    }
};
struct Window {                                                                   // what the threads share, for a head of keys and values
    enum { POSITIONS = 16, PIECES = 16, CHUNKS = 5, PARTS = 4 };                   // most positions of a pass; pieces of the window and most chunks of a piece; parts of a value
    struct Piece { alignas(128) float of[CHUNKS * POSITIONS][16][2][16]; };         // weights: [chunk, position][pair of slots][which of the two][head]
    struct Part {                                                                  // of the sums over all chunks
        alignas(64) float values[POSITIONS][16][HD / PARTS];                      // [position][head][place]
        __m512 weights[POSITIONS][16 / PARTS];                                    // [position][lane of Long::sum][head]
        void clear(int positions) { memset((void *)values, 0, positions * sizeof values[0]), memset((void *)weights, 0, positions * sizeof weights[0]); }
        void copy(const Part &from, int positions) { memcpy((void *)values, from.values, positions * sizeof values[0]), memcpy((void *)weights, from.weights, positions * sizeof weights[0]); }
    };
    Asks *asks[POSITIONS] = {};
    Piece *piece[PIECES] = {};
    Part *part[PARTS] = {};
    static int chunks(const Flow &m) { return (m.whole - m.first) / 32; }
    static int begin(const Flow &m, int p) { return chunks(m) * p / PIECES; }       // first chunk of piece p
};
// The weights of the slots of piece p. m: the pass, with lo and hi of every position.
static void window_weights(const Flow &m, const Window &W, int p, OnUnit &R, Window::Piece &out) {
    const int from = Window::begin(m, p), to = Window::begin(m, p + 1);
    float (*weights)[16][2][16] = out.of;
    apple::begin();
    for (int j = from; j < to; j++) {
        const int slot = m.first + 32 * j;
        const uint16_t *const keys = k_at(*m.c, slot), *const next = k_at(*m.c, slot + 32);
        for (int i = 0; i < HD; i++) {
            if (i % 2 == 0) _mm_prefetch((const char *)(next + 32 * i), _MM_HINT_T0);
            spread(keys + 32 * i, R.keys[i % 64][i / 64]);
        }
        for (int k = 0; k < m.M; k++, weights++) {
            const Asks &asks = *W.asks[k];
            for (int d = 0; d < 4; d++) apple::floats<true>(R.scores[d][0][0][0], 16, R.keys[16 * d][0][0], 64, asks.columns[16 * d][0]);
            const int lo = m.lo[k] - slot, hi = m.hi[k] - slot;
            const bool part = lo > 0 || hi < 32;
            if (part) for (int s = 0; s < 32; s++) _mm512_store_si512(R.seen[s], _mm512_set1_epi32(s >= lo && s < hi ? -1 : 0));
            weights_on_core(R.scores, *weights, 0, part ? R.seen : 0);
        }
    }
    apple::end();
}
// The sums over the chunks of pieces [from, to) for part d. `out` has those over the pieces before, or zeros.
static void window_sums(const Flow &m, const Window &W, int d, int from, int to, OnUnit &R, Window::Part &out) {
    enum { LANES = 16 / Window::PARTS };
    static_assert((int)Window::PARTS == 4);                                       // 32 places, as many as the unit multiplies at once
    apple::begin();
    for (int p = from; p < to; p++) {
        const float (*weights)[16][2][16] = W.piece[p]->of;
        for (int j = Window::begin(m, p); j < Window::begin(m, p + 1); j++) {
            const int slot = m.first + 32 * j;
            const uint16_t *const values = v_at(*m.c, slot) + 64 * d, *const next = v_at(*m.c, slot + 32) + 64 * d;
            for (int i = 0; i < 16; i++) {
                _mm_prefetch((const char *)(next + i * V2), _MM_HINT_T0);
                spread(values + i * V2, R.some[i][0]), spread(values + i * V2 + 32, R.some[i][1]);
            }
            for (int k = 0; k < m.M; k++, weights++) {
                const float (*const w)[2][16] = *weights;
                apple::floats<false>(R.sums[0][0][0][0], 16, R.some[0][0][0], 64, w[0][0]);
                for (int i = 0; i < LANES; i++) {                                 // as VDPBF16PS adds up pairs
                    const float (*const two)[16] = w[LANES * d + i];
                    out.weights[k][i] = _mm512_add_ps(_mm512_add_ps(out.weights[k][i], _mm512_load_ps(two[1])), _mm512_load_ps(two[0]));
                }
                for (int h = 0; h < 16; h++) for (int half = 0; half < 2; half++) {
                    float *const o = out.values[k][h] + 16 * half;
                    const float (*const s)[16] = R.sums[0][h][half];
                    _mm512_store_ps(o, _mm512_add_ps(_mm512_load_ps(o), _mm512_add_ps(_mm512_load_ps(s[0]), _mm512_load_ps(s[1]))));
                }
            }
        }
    }
    apple::end();
}
// For `heads` heads from `head` on, whose queries stand one position after the other: what long_begin(), long_run() and long_sums() leave in S and `out` for long_tree() and long_means().
static Flow window_end(const Flow &m, const Window &W, int head, int heads, const Long &S, float *out) {
    enum { LANES = 16 / Window::PARTS, PLACES = HD / Window::PARTS };
    const int n = heads * m.M;
    for (int i = 0; i < n; i++) {
        const int k = i % m.M, h = head + i / m.M;
        memcpy(S.qb + (size_t)i * HD, W.asks[k]->rows[h], HD * 2);
        for (int d = 0; d < Window::PARTS; d++) {
            const Window::Part &part = *W.part[d];
            memcpy(out + (size_t)i * HD + PLACES * d, part.values[k][h], sizeof part.values[k][h]);
            for (int lane = 0; lane < LANES; lane++) ((float *)(S.sum + i))[LANES * d + lane] = ((const float *)(part.weights[k] + lane))[h];
        }
    }
    memset(S.qb + (size_t)n * HD, 0, (size_t)(-n & 15) * HD * 2);
    for (int i = n; i % 16; i++) S.sum[i] = _mm512_setzero_ps();
    Flow f = m;
    f.of = &S, f.nq = n, f.from = 0, f.to = (n + 31) & ~31;
    return f;
}
// This thread's memory for all that, or null if the cores have to do the products.
static OnUnit *window_on_unit() {
    if (!apple::there() || !apple::floats_right()) return 0;
    static thread_local std::unique_ptr<OnUnit> room(new OnUnit);
    return room.get();
}
#else
struct OnUnit;
struct Asks;
struct Window { enum { POSITIONS = 0 }; struct Piece; struct Part; };
static OnUnit *window_on_unit() { return 0; }
#endif
