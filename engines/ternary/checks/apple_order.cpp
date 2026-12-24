// What does Apple's matrix unit lose when it has to store its sums, and in which order of its instructions does it lose least? The rounds are those that a kernel for
// weights of -1, 0 and 1 would send to it. 0.6 GB of memory, no file, 15 seconds.
//   clang++ -O3 -mcpu=apple-m1 -std=c++20 -o apple_order apple_order.cpp && ./apple_order
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#ifdef __APPLE__
#include <pthread.h>
#endif
#define AI static inline __attribute__((always_inline))
#define OP(op, x) __asm__ volatile(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))" : : "i"(op), "r"((uint64_t)(x)) : "memory")      // the number of the register that holds the operand is a part of the instruction
AI void ldx(uint64_t x) { OP(0, x); }
AI void ldy(uint64_t x) { OP(1, x); }
AI void stz(uint64_t x) { OP(5, x); }
AI void mac16(uint64_t x) { OP(14, x); }
AI void vecint(uint64_t x) { OP(18, x); }
AI void matint(uint64_t x) { OP(20, x); }
AI void genlut(uint64_t x) { OP(22, x); }
AI void begin() { __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + 0)" ::: "memory"); }
AI void end() { __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + 1)" ::: "memory"); }
static void fast_cores() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The operands. X and Y are eight registers of 64 bytes each, Z has 64 rows of 64 bytes.
constexpr uint64_t PAIR = 1ull << 62, SIGNED = 1ull << 63 | 1ull << 26;
constexpr uint64_t R(uint64_t r) { return r << 56; }                               // the register of a load or store
constexpr uint64_t count(uint64_t half, uint64_t x, uint64_t y) { return 9ull << 47 | half << 20 | 64 * x << 10 | 64 * y; }      // z [2 j + half][i] += the number of equal bits of x [i] and y [j], 32 x 32 numbers of 16 bits
constexpr uint64_t FIRST16 = 1ull << 25 | 2ull << 38 | 16ull << 32, LAST16 = 1ull << 25 | 3ull << 38 | 16ull << 32;      // only the first or last 16 numbers of y
constexpr uint64_t bytes(uint64_t half, uint64_t x, uint64_t y) { return 3ull << 60 | half << 20 | x << 10 | y; }      // z [2 j + half][i] += x [i] * y [j], every second byte from the bytes x and y of the registers on
constexpr uint64_t both(uint64_t x, uint64_t y) { return SIGNED | 8ull << 47 | 11ull << 42 | x << 10 | y; }      // the same for both halves
constexpr uint64_t looked(uint64_t x, uint64_t y) { return SIGNED | 3ull << 53 | 7ull << 49 | 11ull << 42 | x << 10 | y; }      // and x looked up in register 7 with 2 bits each
constexpr uint64_t signs(uint64_t table, uint64_t at, uint64_t to) { return table << 60 | 1ull << 59 | 9ull << 53 | 1ull << 25 | to << 20 | 1ull << 10 | at; }      // y [to] = 64 numbers from y [table], found with 2 bits each from byte `at` of Y on
constexpr uint64_t times(uint64_t z, uint64_t table, uint64_t at, uint64_t y) { return SIGNED | 1ull << 53 | table << 49 | 1ull << 48 | 11ull << 42 | z << 20 | at << 10 | 64 * y; }      // rows z and z + 1, 16 bits each, += x [table] [4 bits each from byte `at` of X on] * y

enum : long { NEAR = 1 << 20, FAR = 64 << 20 };
struct Room { alignas(16384) uint8_t sums[1 << 17], small[1 << 17], near[NEAR + 65536], far[FAR + 65536]; };
typedef void (*Test)(Room &, long);
#define P(a) (uint64_t)(a)
#define DO(n, ...) _Pragma("GCC unroll 64") for (uint64_t i = 0; i < (n); i++) { __VA_ARGS__ }
#define ROUND(...) [](Room &r, long n) { (void)r; for (long k = 0; k < n; k++) { __VA_ARGS__ } }

// ---- a turn of counting: 64 outputs, 128 inputs and N positions. w: 2 KB of signs, x: 1 KB, the bits of the inputs, z: where the 16 N rows of sums go
AI void counts(const uint8_t *w, const uint8_t *x, uint64_t h, uint64_t only = 0) {
    const uint64_t a = h % 2 * 4, b = h % 4 * 2; ldx(PAIR | R(a) | P(w + 256 * h)), ldx(PAIR | R(a + 2) | P(w + 256 * h + 128)), ldy(PAIR | R(b) | P(x + 128 * h));
    matint(only | count(0, a, b)), matint(only | count(1, a + 2, b)), matint(only | count(0, a + 1, b + 1)), matint(only | count(1, a + 3, b + 1));
}
template <int N> AI void plain(const uint8_t *w, const uint8_t *x, uint8_t *z) { DO(8, counts(w, x, i);) DO(8 * N, stz(PAIR | R(2 * i) | P(z + 128 * i));) }      // counts, then stores
template <int N> AI void halves(const uint8_t *w, const uint8_t *x, uint8_t *z) {       // 32 outputs at a time, and meanwhile the sums of the other 32 are stored
#pragma GCC unroll 2
    for (uint64_t half = 0; half < 2; half++) DO(8, const uint64_t a = i % 4 * 2; ldx(PAIR | R(a) | P(w + 1024 * half + 128 * i)); ldy(PAIR | R(a) | P(x + 128 * i)); matint(count(half, a, a)); for (uint64_t j = 0; j < N; j += 2) stz(R(2 * (N * i + j) + 1 - half) | P(z + 64 * (2 * (N * i + j) + half))); matint(count(half, a + 1, a + 1)); for (uint64_t j = 1; j < N; j += 2) stz(R(2 * (N * i + j) + 1 - half) | P(z + 64 * (2 * (N * i + j) + half)));)
}
template <int N> AI void sections(const uint8_t *w, const uint8_t *x, uint8_t *z, long k) {      // up to 2 positions: in one half of the rows the unit counts, those of the other one are stored
    const uint64_t s = k & 1, other = 32 * (s ^ 1), only = s ? LAST16 : FIRST16; DO(8, counts(w, x, i, only); for (uint64_t j = 0; j < N; j++) stz(PAIR | R(other + 2 * (N * i + j)) | P(z + 128 * (N * i + j)));)
}
template <int N> AI void full(const uint8_t *w, const uint8_t *x, uint8_t *z, long k) {      // up to 2 positions: counts for two turns in two halves of the rows, then all stores
    DO(8, counts(w, x, i, k & 1 ? LAST16 : FIRST16);) if (k & 1) for (uint64_t s = 0; s < 2; s++) DO(8 * N, stz(PAIR | R(32 * s + 2 * i) | P(z + 128 * (8 * N * s + i)));)
}
#define W(room, size) (room + ((k * 2048) & ((size) - 1)))
#define SUMS(turns) (r.sums + (k % (turns)) * 4096)
#define HINT(w, bytes) for (int i = 0; i < (bytes); i += 128) __builtin_prefetch(w + i, 0, 2);

// ---- a round of look-ups: 256 outputs, 128 inputs and N positions, three inputs at a time. w: 43 times 128 bytes of codes, then 22 times 64 bytes of signs, x: 43 times N tables, each at the start of 64 bytes
enum { AFTER_EACH, IN_SECTIONS, WHEN_FULL };                                        // the stores: after every round; those of one half of the rows while the other one is added to; or when all rows are used
template <int N, bool TURNS, int STORES = AFTER_EACH> AI void look_ups(const uint8_t *w, const uint8_t *x, uint8_t *z, long k = 0) {
    const uint64_t kept = 8 / N, row = STORES == IN_SECTIONS ? k % 2 * 32 : STORES == WHEN_FULL ? k % kept * 8 * N : 0;
#pragma GCC unroll 4
    for (uint64_t t = 0; t < 43; t++) {
        const uint64_t c = TURNS ? t % 2 * 2 : 0, s = TURNS ? 2 + t / 2 % 2 : 2, own = N == 1 ? (TURNS ? 4 + t % 4 : 4 + t % 2) : N == 2 && TURNS ? 4 + t % 2 * 2 : 4, room = N > 2 ? 256 : 64 * N; ldx(PAIR | R(c) | P(w + 128 * t)); if (t % 2 == 0) ldy(R(s) | P(w + 43 * 128 + 32 * t));
        if (N > 1 || t % 2 == 0) ldx(PAIR | R(own) | P(x + room * t)); if (N > 2) ldx((N == 4 ? PAIR : 0) | R(own + 2) | P(x + room * t + 128));
#pragma GCC unroll 4
        for (uint64_t b = 0; b < 4; b++) { genlut(signs(t % 2, 64 * s + 16 * b, 4 + b)); for (uint64_t j = 0; j < N; j++) vecint(times(row + 2 * (4 * j + b), own + j, 64 * c + 32 * b, 4 + b)); }
        if (STORES == IN_SECTIONS && t < 4 * N) stz(PAIR | R((row ^ 32) + 2 * t) | P(z + 128 * t));
    }
    if (STORES == AFTER_EACH) DO(4 * N, stz(PAIR | R(2 * i) | P(z + 128 * i));) if (STORES == WHEN_FULL && k % kept == kept - 1) DO(4 * N * kept, stz(PAIR | R(2 * i) | P(z + 128 * i));)
}

// ---- a round of reading: 64 outputs, 128 inputs and 32 positions. w: 8 KB of weights, or 2 KB with 2 bits each, x: 8 KB of inputs, z: 4 KB of sums
enum { NO_LOADS, ONE_PAIR, TURNS, AHEAD };
template <int LOADS> AI void products(const uint8_t *w, const uint8_t *x) {
    const auto load_w = [&](uint64_t k) __attribute__((always_inline)) { if (LOADS && k < 64) ldx(PAIR | R(LOADS == ONE_PAIR ? 0 : k % 4 * 2) | P(w + 128 * k)); }; const auto load_x = [&](uint64_t k) __attribute__((always_inline)) { if (LOADS && k < 64) ldy(PAIR | R(LOADS == ONE_PAIR ? 0 : k % 4 * 2) | P(x + 128 * k)); };
    if (LOADS == AHEAD) load_w(0), load_x(0);
#pragma GCC unroll 4
    for (uint64_t k = 0; k < 64; k++) { const uint64_t a = LOADS == ONE_PAIR ? 0 : k % 4 * 128; if (LOADS != AHEAD) load_w(k), load_x(k); mac16(bytes(0, a, a)); if (LOADS == AHEAD) load_w(k + 1); mac16(bytes(1, a + 1, a)); if (LOADS == AHEAD) load_x(k + 1); mac16(bytes(0, a + 64, a + 64)), mac16(bytes(1, a + 65, a + 64)); }
}
template <bool LOOK> AI void wide_products(const uint8_t *w, const uint8_t *x) {
    const auto load_w = [&](uint64_t k) __attribute__((always_inline)) { if (k < 64 && (!LOOK || k % 4 == 0)) ldx(PAIR | R(LOOK ? k / 4 % 3 * 2 : k % 4 * 2) | P(w + (LOOK ? 32 : 128) * k)); }; const auto load_x = [&](uint64_t k) __attribute__((always_inline)) { if (k < 64) ldy(PAIR | R(k % 4 * 2) | P(x + 128 * k)); }; load_w(0), load_x(0);
#pragma GCC unroll 4
    for (uint64_t k = 0; k < 64; k++) { const uint64_t a = LOOK ? k / 4 % 3 * 128 + k % 4 * 32 : k % 4 * 128, b = k % 4 * 128; matint(LOOK ? looked(a, b) : both(a, b)), load_x(k + 1), matint(LOOK ? looked(a + 16, b + 64) : both(a + 64, b + 64)), load_w(k + 1); }
}
template <int LOADS> AI void half_products(const uint8_t *w, const uint8_t *x, uint8_t *z) {      // 32 outputs at a time, and meanwhile the sums of the other 32 are stored
#pragma GCC unroll 2
    for (uint64_t half = 0; half < 2; half++)
#pragma GCC unroll 4
        for (uint64_t k = 0; k < 64; k++) { const uint64_t a = k % 4 * 128; ldx(PAIR | R(k % 4 * 2) | P(w + 128 * k)), ldy(PAIR | R(k % 4 * 2) | P(x + 128 * k)); mac16(bytes(half, a + half, a)), mac16(bytes(half, a + 64 + half, a + 64)); if (k % 2) stz(R(2 * (k / 2) + 1 - half) | P(z + 64 * (2 * (k / 2) + half))); }
}
AI void stores(uint8_t *z) { DO(32, stz(PAIR | R(2 * i) | P(z + 128 * i));) }

static const struct { const char *name; Test run; } TESTS[] = {
    {"8 loads of 128 bytes, second cache", ROUND(const uint8_t *w = r.near + ((k * 1024) & (NEAR - 1)); DO(8, ldx(PAIR | R(i % 4 * 2) | P(w + 128 * i));))},
    {"8 stores of 128 bytes, always to the same place", ROUND(DO(8, stz(PAIR | R(2 * i) | P(r.sums + 128 * i));))},
    {"  to 32 places in turns", ROUND(DO(8, stz(PAIR | R(2 * i) | P(SUMS(32) + 128 * i));))},
    {"8 loads, 1 store", ROUND(const uint8_t *w = r.near + ((k * 1024) & (NEAR - 1)); DO(8, ldx(PAIR | R(i % 4 * 2) | P(w + 128 * i));) stz(PAIR | P(r.sums));)},
    {"8 loads, 8 stores", ROUND(const uint8_t *w = r.near + ((k * 1024) & (NEAR - 1)); DO(8, ldx(PAIR | R(i % 4 * 2) | P(w + 128 * i));) DO(8, stz(PAIR | R(2 * i) | P(r.sums + 128 * i));))},
    {"16 sums (vecint)", ROUND(DO(16, vecint(times(2 * i, 0, 64 + 32 * (i % 8), i % 8));))},
    {"  and 1 store, of rows that are added to again", ROUND(DO(16, vecint(times(2 * i, 0, 64 + 32 * (i % 8), i % 8));) stz(PAIR | P(r.sums));)},
    {"  and 1 store, of rows that nothing is added to", ROUND(DO(16, vecint(times(2 * i, 0, 64 + 32 * (i % 8), i % 8));) stz(PAIR | R(40) | P(r.sums));)},
    {"  and 8 stores, of rows that are added to again", ROUND(DO(16, vecint(times(2 * i, 0, 64 + 32 * (i % 8), i % 8));) DO(8, stz(PAIR | R(2 * i) | P(r.sums + 128 * i));))},
    {"32 counts", ROUND(DO(32, matint(count(i % 2, i % 8, i / 2 % 8));))},
    {"  and 1 store", ROUND(DO(32, matint(count(i % 2, i % 8, i / 2 % 8));) stz(PAIR | P(r.sums));)},
    {"  and 8 stores", ROUND(DO(32, matint(count(i % 2, i % 8, i / 2 % 8));) DO(8, stz(PAIR | R(2 * i) | P(r.sums + 128 * i));))},
    {"  and 8 stores, 32 places in turns", ROUND(DO(32, matint(count(i % 2, i % 8, i / 2 % 8));) DO(8, stz(PAIR | R(2 * i) | P(SUMS(32) + 128 * i));))},
    {"  and 32 stores", ROUND(DO(32, matint(count(i % 2, i % 8, i / 2 % 8));) DO(32, stz(PAIR | R(2 * i) | P(r.sums + 128 * i));))},
    {"  and 32 stores, each after a count", ROUND(DO(32, matint(count(i % 2, i % 8, i / 2 % 8)); stz(PAIR | R(2 * i) | P(r.sums + 128 * i));))},
    {"32 counts, all into one half of the rows", ROUND(DO(32, matint(count(0, i % 8, i / 2 % 8));))},
    {"  and 16 stores of 64 bytes from the other half", ROUND(DO(32, matint(count(0, i % 8, i / 2 % 8)); if (i % 2) stz(R(i) | P(r.sums + 64 * i));))},
    {"  and 32 stores of 64 bytes from the other half", ROUND(DO(32, matint(count(0, i % 8, i / 2 % 8)); stz(R(2 * i + 1) | P(r.sums + 64 * i));))},
    {"32 counts into the first 16 rows and 16 stores of 128 bytes from the others", ROUND(DO(32, matint(FIRST16 | count(i % 2, i % 8, i / 2 % 8)); if (i % 2) stz(PAIR | R(32 + i / 2 * 2) | P(r.sums + 128 * (i / 2)));))},
    {"Counting with all loads, second cache, a turn of 32 counts for 64 outputs and 128 inputs, without stores", ROUND(const uint8_t *w = W(r.near, NEAR); DO(8, counts(w, r.small, i);))},
    {"  counts, then stores, 1 position", ROUND(plain<1>(W(r.near, NEAR), r.small, SUMS(1));)},
    {"  the same, 4 places in turns", ROUND(plain<1>(W(r.near, NEAR), r.small, SUMS(4));)},
    {"  2 positions", ROUND(plain<2>(W(r.near, NEAR), r.small, SUMS(4));)},
    {"  4 positions", ROUND(plain<4>(W(r.near, NEAR), r.small, SUMS(4));)},
    {"  half of the outputs is stored while the others are counted, 1 position", ROUND(halves<1>(W(r.near, NEAR), r.small, SUMS(4));)},
    {"  2 positions", ROUND(halves<2>(W(r.near, NEAR), r.small, SUMS(4));)},
    {"  4 positions", ROUND(halves<4>(W(r.near, NEAR), r.small, SUMS(4));)},
    {"  4 positions, stores to 32 places in turns", ROUND(halves<4>(W(r.near, NEAR), r.small, SUMS(32));)},
    {"  half of the rows is stored while the others are counted, 1 position", ROUND(sections<1>(W(r.near, NEAR), r.small, SUMS(4), k);)},
    {"  2 positions", ROUND(sections<2>(W(r.near, NEAR), r.small, SUMS(4), k);)},
    {"  counts for two turns, then stores, 1 position", ROUND(full<1>(W(r.near, NEAR), r.small, SUMS(4), k);)},
    {"  2 positions", ROUND(full<2>(W(r.near, NEAR), r.small, SUMS(4), k);)},
    {"  from memory: counts, then stores, 1 position", ROUND(const uint8_t *w = W(r.far, FAR); HINT(w + 16384, 2048) plain<1>(w, r.small, SUMS(4));)},
    {"  4 positions", ROUND(const uint8_t *w = W(r.far, FAR); HINT(w + 16384, 2048) plain<4>(w, r.small, SUMS(4));)},
    {"  halves, 1 position", ROUND(const uint8_t *w = W(r.far, FAR); HINT(w + 16384, 2048) halves<1>(w, r.small, SUMS(4));)},
    {"  halves, 4 positions", ROUND(const uint8_t *w = W(r.far, FAR); HINT(w + 16384, 2048) halves<4>(w, r.small, SUMS(4));)},
    {"Look-ups with all loads and stores, second cache, a round for 256 outputs and 128 inputs, 1 position", ROUND(look_ups<1, true>(r.near + ((k * 6912) & (NEAR - 1) & -128), r.small, SUMS(4));)},
    {"  always the same registers", ROUND(look_ups<1, false>(r.near + ((k * 6912) & (NEAR - 1) & -128), r.small, SUMS(4));)},
    {"  2 positions", ROUND(look_ups<2, true>(r.near + ((k * 6912) & (NEAR - 1) & -128), r.small, SUMS(4));)},
    {"  2 positions, always the same registers", ROUND(look_ups<2, false>(r.near + ((k * 6912) & (NEAR - 1) & -128), r.small, SUMS(4));)},
    {"  3 positions", ROUND(look_ups<3, true>(r.near + ((k * 6912) & (NEAR - 1) & -128), r.small, SUMS(4));)},
    {"  4 positions", ROUND(look_ups<4, true>(r.near + ((k * 6912) & (NEAR - 1) & -128), r.small, SUMS(4));)},
#define ROUNDS(N, STORES) ROUND(look_ups<N, true, STORES>(r.near + ((k * 6912) & (NEAR - 1) & -128), r.small, SUMS(4), k);)
    {"  half of the rows is stored while the others are added to, 1 position", ROUNDS(1, IN_SECTIONS)}, {"  2 positions", ROUNDS(2, IN_SECTIONS)}, {"  4 positions", ROUNDS(4, IN_SECTIONS)},
    {"  stores when all rows are used, 1 position", ROUNDS(1, WHEN_FULL)}, {"  2 positions", ROUNDS(2, WHEN_FULL)}, {"  4 positions", ROUNDS(4, WHEN_FULL)},
    {"  2 positions, from memory", ROUND(const uint8_t *w = r.far + ((k * 6912) & (FAR - 1) & -128); HINT(w + 16384, 6912) look_ups<2, true>(w, r.small, SUMS(4));)},
    {"Reading, a round for 64 outputs, 128 inputs and 32 positions: 256 products and nothing else", ROUND(products<NO_LOADS>(0, 0);)},
    {"  with loads into one pair of registers", ROUND(products<ONE_PAIR>(r.small, r.small + 8192);)},
    {"  into registers in turns", ROUND(products<TURNS>(r.small, r.small + 8192);)},
    {"  and ahead", ROUND(products<AHEAD>(r.small, r.small + 8192);)},
    {"  one pair of registers, and 32 stores", ROUND(products<ONE_PAIR>(r.small, r.small + 8192); stores(SUMS(1));)},
    {"  in turns and ahead, and 32 stores", ROUND(products<AHEAD>(r.small, r.small + 8192); stores(SUMS(1));)},
    {"  stores to two places in turns", ROUND(products<AHEAD>(r.small, r.small + 8192); stores(SUMS(2));)},
    {"  half of the outputs is stored while the others are multiplied", ROUND(half_products<TURNS>(r.small, r.small + 8192, SUMS(2));)},
    {"  128 products for 64 outputs, and 32 stores", ROUND(wide_products<false>(r.small, r.small + 8192); stores(SUMS(1));)},
    {"  the same, weights looked up", ROUND(wide_products<true>(r.small, r.small + 8192); stores(SUMS(1));)},
};
static double run(Test f, int threads, std::vector<Room *> &rooms) {                // rounds in a nanosecond, all threads together, each for about 2 ms
    std::atomic<int> ready{0}; std::atomic<bool> go{false}; std::vector<double> rate(threads); std::vector<std::thread> th; const auto wait = [](Room &r) { stz(PAIR | P(r.sums)); __asm__ volatile("dsb ish" ::: "memory"); };
    for (int t = 0; t < threads; t++) th.emplace_back([&, t] {
        fast_cores(); Room &r = *rooms[t]; begin(); for (int i = 0; i < 8; i += 2) ldx(PAIR | R(i) | P(r.small + 64 * i)), ldy(PAIR | R(i) | P(r.small + 512 + 64 * i));
        f(r, 20), wait(r); double t0 = now(); f(r, 20), wait(r); const long n = std::max(20L, (long)(2e-3 / std::max(1e-9, (now() - t0) / 20))); ready++; while (!go) {}
        f(r, n / 4); const double a = now(); f(r, n); wait(r); rate[t] = n / (now() - a) * 1e-9; f(r, n / 4); end();
    });
    while (ready < threads) {}
    go = true; for (auto &t : th) t.join(); double sum = 0; for (double v : rate) sum += v; return sum;
}
int main(int argc, char **a) {                                                     // ./apple_order 25: only the kinds from the 25th on
    setvbuf(stdout, 0, _IOLBF, 0); fast_cores(); const int first = argc > 1 ? atoi(a[1]) : 0; std::vector<Room *> rooms; for (int t = 0; t < 8; t++) { void *p; if (posix_memalign(&p, 16384, sizeof(Room))) return 1; memset(p, 1 + t, sizeof(Room)); rooms.push_back((Room *)p); }
    enum { TURNS_ = 7 }; const int SIZES[] = {1, 2, 4, 8}, N = sizeof TESTS / sizeof *TESTS; std::vector<std::vector<double>> all(N * 4);
    for (int k = 0; k < TURNS_; k++) for (int i = first; i < N; i++) for (int s = 0; s < 4; s++) all[4 * i + s].push_back(1 / run(TESTS[i].run, SIZES[s], rooms));
    printf("Nanoseconds a round, all threads together: the middle of %d turns and, in brackets, the best, for 1, 2, 4 and 8 threads\n", (int)TURNS_);
    for (int i = first; i < N; i++) { printf("%-100s", TESTS[i].name); for (int s = 0; s < 4; s++) { std::vector<double> &v = all[4 * i + s]; std::sort(v.begin(), v.end()); printf(" %6.1f (%6.1f)", v[TURNS_ / 2], v[0]); } printf("\n"); }
}
