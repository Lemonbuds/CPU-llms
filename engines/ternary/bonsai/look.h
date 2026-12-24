// The part of older.h that looks at every older slot, for processors with NEON (Apple M1 and later, Neoverse N1 and later). It finds the same slots with the same numbers as block() there, in an order that suits these processors: they
// have no tiles, and their registers hold the sums of six queries with 16 slots from the first product to the last. 24 sums that do not wait for each other keep four products a cycle under way, and what follows from a sum is worked out
// before it leaves the registers. The keys are read once from the first to the last in a stretch of 32 units, which the cores of a Mac fetch early enough on their own.
#pragma once

enum { SIX = 6, ROWS = HD / 8, SET = 3 };                                           // queries at a time; rows of 64 bytes in the upper halves of the keys of 16 slots; batches that go through a stretch together
#ifndef LOOK_AHEAD                                                                // how many units ahead the keys are asked for into L2, 0: not at all
#define LOOK_AHEAD (FETCH_ITSELF ? 0 : SPAN)
#endif
struct Looked {                                                                   // what a thread finds out about two units, by turns, and then about a stretch
    alignas(64) int8_t q[SET][3][ROWS][SIX * 8]; int32_t x[2][SET][4][16][16]; int8_t sign[2][SET][4][16][16]; int16_t k[2][64], n[2][64]; int found[SET][16][STRIDE];      // q: the numbers of up to six queries for a row, first those for the lower halves of its bytes; x: scores; sign: below zero for a slot that takes part; k, n: scale of the key and its number with the size of its value; found: how many slots of a block take part
};
AI void add_products(int32x4_t &s, int8x16_t w, int8x16_t f, int lane) {             // in assembly: the compiler would put products that wait for each other one after the other, and then has no registers left
#define ADD(l) __asm__ volatile("sdot %0.4s, %1.16b, %2.4b[" #l "]" : "+w"(s) : "w"(w), "w"(f)); break
    switch (lane) { case 0: ADD(0); case 1: ADD(1); case 2: ADD(2); default: ADD(3); }
#undef ADD
}
// N queries and 16 slots. y: the upper halves of their keys, a byte is 16 b + a. All but the queries as in Looked.
template <int N> static __attribute__((noinline)) void look_at(const int8_t *y, const int8_t *q, const int16_t *k, const int16_t *n, const int32_t *top, const int32_t *slope, int32_t (*x)[16], int8_t (*sign)[16]) {
    int32x4_t s[N][4]; enum { HELD = (N + 1) / 2 };
#pragma GCC unroll 24
    for (int i = 0; i < 4 * N; i++) s[i / 4][i % 4] = vdupq_n_s32(0);
    for (int row = 0; row < ROWS; row++, y += 64, q += 16 * HELD) {
        int8x16_t w[4], f[HELD];
#pragma GCC unroll 4
        for (int i = 0; i < 4; i++) w[i] = vld1q_s8(y + 16 * i);
#pragma GCC unroll 4
        for (int i = 0; i < HELD; i++) f[i] = vld1q_s8(q + 16 * i);
#pragma GCC unroll 24
        for (int i = 0; i < 4 * N; i++) add_products(s[i % N][i / N], w[i / N], f[(N + i % N) / 4], (N + i % N) % 4);
#pragma GCC unroll 4
        for (int i = 0; i < 4; i++) __asm__ volatile("shl %0.16b, %0.16b, #4" : "+w"(w[i]));
#pragma GCC unroll 24
        for (int i = 0; i < 4 * N; i++) add_products(s[i % N][i / N], w[i / N], f[i % N / 4], i % N % 4);
    }
    const int16x8_t k0 = vld1q_s16(k), k1 = vld1q_s16(k + 8);
#pragma GCC unroll 6
    for (int r = 0; r < N; r++) {                                                  // below zero where a slot takes part: its score, the size of its value and what its number adds to them are more than `top`
#pragma GCC unroll 4
        for (int i = 0; i < 4; i++) vst1q_s32(x[r] + 4 * i, s[r][i]);
        const int16x8_t most = vreinterpretq_s16_s32(vld1q_dup_s32(top + r)), steep = vreinterpretq_s16_s32(vld1q_dup_s32(slope + r));
        const auto over = [&](int32x4_t a, int32x4_t b, int16x8_t k, const int16_t *n) { return vreinterpretq_s8_s16(vqsubq_s16(vqsubq_s16(most, vqrdmulhq_s16(vqshrn_high_n_s32(vqshrn_n_s32(a, 4), b, 4), k)), vqrdmulhq_s16(vld1q_s16(n), steep))); };
        vst1q_s8(sign[r], vuzp2q_s8(over(s[r][0], s[r][1], k0, n), over(s[r][2], s[r][3], k1, n + 8)));
    }
}
static int groups(int nq) { return (nq + SIX - 1) / SIX; }                           // of a batch, as even as they can be: group g begins with query g * nq / groups
static void lay_out(Looked &K, int e, const OlderBatch &F, int nq) {
    memset(K.q[e], 0, sizeof K.q[e]); for (int g = 0, parts = groups(nq); g < parts; g++) { const int a = g * nq / parts, n = (g + 1) * nq / parts - a; int8_t *to = K.q[e][g][0]; for (int row = 0; row < ROWS; row++, to += (n + 1) / 2 * 16) for (int r = 0; r < n; r++) memcpy(to + 4 * r, F.q[row / 16][a + r] + row % 16 * 4, 4), memcpy(to + 4 * (n + r), F.q[WIDE + row / 16][a + r] + row % 16 * 4, 4); }
}
// Which of the units [from, from + units) take part: F.taken and F.n of all batches, block after block from the newest to the oldest.
template <class Room> static void look(Room &Z, const Older &c, const Batch *b, OlderBatch *f, int count, int from, int units) {
    typedef void At(const int8_t *, const int8_t *, const int16_t *, const int16_t *, const int32_t *, const int32_t *, int32_t (*)[16], int8_t (*)[16]); static At *const some[SIX + 1] = {0, look_at<1>, look_at<2>, look_at<3>, look_at<4>, look_at<5>, look_at<6>}; Looked &K = Z.looked;
    for (int first = 0; first < count; first += SET) {
        const int sets = std::min((int)SET, count - first); const Batch *B = b + first; OlderBatch *F = f + first; memset(K.found, 0, sizeof K.found); for (int e = 0; e < sets; e++) lay_out(K, e, F[e], B[e].nq);
        const auto collect = [&](int u) {                                          // the slots that take part, in the order of their places. Their values are asked for when all of the stretch are known
            const int block = u / SPAN; for (int e = 0; e < sets; e++) for (int r = 0; r < B[e].nq; r++) {
                int8x16_t v[4]; for (int s = 0; s < 4; s++) v[s] = vld1q_s8(K.sign[u % 2][e][s][r]); if (vmaxvq_u8(vreinterpretq_u8_s8(vorrq_s8(vorrq_s8(v[0], v[1]), vorrq_s8(v[2], v[3])))) < 128 || from + u >= B[e].start[r] / 64) continue;
                const auto pairs = [](int8x16_t a, int8x16_t b, int8x16_t &low, int8x16_t &high) { const int32x4_t x = vreinterpretq_s32_s8(a), y = vreinterpretq_s32_s8(b); low = vreinterpretq_s8_s32(vzip1q_s32(x, y)), high = vreinterpretq_s8_s32(vzip2q_s32(x, y)); }; int8x16_t p[4]; __m512i z; pairs(v[0], v[2], p[0], p[1]), pairs(v[1], v[3], p[2], p[3]), pairs(p[0], p[2], z.a, z.b), pairs(p[1], p[3], z.c, z.d);
                Taken *t = F[e].taken[r] + (STRIDE - 1 - block) * SPAN * 64; int &n = K.found[e][r][STRIDE - 1 - block]; for (uint64_t m = _mm512_movepi8_mask(z); m; m &= m - 1) { const int p = __builtin_ctzll(m); t[n++] = {K.x[u % 2][e][p >> 2 & 3][r][p / 16 * 4 + p % 4], u * 64 + p}; }
            }
        };
        for (int u = 0; u < units; u++) {
            const Older::Side &S = c.side[from + u]; const int8_t *y = (const int8_t *)c.high + (size_t)(from + u) * HALF; const int16_t *lots = Z.lots + Room::start(c.turn, from + u); int16_t *k = K.k[u % 2], *n = K.n[u % 2]; 
            if (LOOK_AHEAD) { const int then = u + LOOK_AHEAD < units ? from + u + LOOK_AHEAD : from + u + LOOK_AHEAD - units - STRETCH; for (int l = 0; l < HALF; l += 64) __builtin_prefetch((const char *)c.high + (ptrdiff_t)then * HALF + l, 0, 2); }      // the stretch before this one comes next
            for (int i = 0; i < 64; i += 16) {                                     // the scales come in the order in which scores leave the registers of older.h: four slots of one 16, then four of the next
                const auto apart = [&](int16x8_t a, int16x8_t b, int16_t *to) { const int64x2_t x = vreinterpretq_s64_s16(a), y = vreinterpretq_s64_s16(b); const int at = i % 32 / 2 + i / 32 * 32; vst1q_s16(to + at, vreinterpretq_s16_s64(vzip1q_s64(x, y))), vst1q_s16(to + at + 16, vreinterpretq_s16_s64(vzip2q_s64(x, y))); };
                const auto number = [&](int i) { return vqaddq_s16(vld1q_s16(lots + i), vld1q_s16(S.size + i)); }; apart(vld1q_s16(S.k + i), vld1q_s16(S.k + i + 8), k), apart(number(i), number(i + 8), n);
            }
            for (int s = 0; s < 4; s++) for (int e = 0; e < sets; e++) for (int g = 0, parts = groups(B[e].nq); g < parts; g++) { const int a = g * B[e].nq / parts, z = (g + 1) * B[e].nq / parts; some[z - a](y + s * (HALF / 4), K.q[e][g][0], k + 16 * s, n + 16 * s, F[e].top + a, F[e].slope + a, K.x[u % 2][e][s] + a, K.sign[u % 2][e][s] + a); }
            if (u) collect(u - 1);                                                 // one unit later: then nothing waits for the last scores
        }
        collect(units - 1);
        for (int e = 0; e < sets; e++) for (int r = 0; r < B[e].nq; r++) { Taken *t = F[e].taken[r]; int all = K.found[e][r][0]; for (int k = 1; k < STRIDE; k++) for (int i = 0; i < K.found[e][r][k]; i++) t[all++] = t[k * SPAN * 64 + i]; F[e].n[r] = all; }
    }
    // Real loads, not hints: the pages of these slots are in no table yet, and some processors then drop a hint. They are so close together that many are under way at once.
    int touched = 0; for (int i = 0; i < count; i++) for (int r = 0; r < b[i].nq; r++) for (const Taken *t = f[i].taken[r], *z = t + f[i].n[r]; t < z; t++) touched += c.slot[(size_t)from * 64 + t->place].v[0]; __asm__ volatile("" : : "r"(touched));
}
