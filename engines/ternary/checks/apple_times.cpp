// How fast are the instructions of Apple's matrix unit (https://github.com/corsix/amx) that can look up weights of -1, 0 and 1 or count their bits? Nobody seems
// to have published it. The program takes 0.6 GB of memory, no file and about 20 seconds. First it says whether the instructions compute what is documented.
//   clang++ -O3 -mcpu=apple-m1 -std=c++20 -o apple_times apple_times.cpp && ./apple_times
#include <arm_neon.h>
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
AI void ldz(uint64_t x) { OP(4, x); }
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
static double clock_now() {                                                         // GHz: additions that wait for each other
    enum { N = 20000 }; uint64_t v = 1, w = 3; const double t = now();
    for (int k = 0; k < N; k++) __asm__ volatile("add %0, %0, %1\nadd %0, %0, %1\nadd %0, %0, %1\nadd %0, %0, %1\nadd %0, %0, %1\nadd %0, %0, %1\nadd %0, %0, %1\nadd %0, %0, %1\n" : "+r"(v) : "r"(w)); return 8 * N / (now() - t) * 1e-9;
}

// The operands. X and Y are eight registers of 64 bytes each, Z has 64 rows of 64 bytes.
constexpr uint64_t PAIR = 1ull << 62, SIGNED = 1ull << 63 | 1ull << 26;
constexpr uint64_t R(int r) { return (uint64_t)r << 56; }                          // the register of a load or store
// Finds 64 bytes (mode 15) or 32 pairs of bytes (14) in a table with 5 bits each. table, to: a register of X (0 to 7) or Y (8 to 15); at: the first byte of the 5-bit numbers in X or Y
constexpr uint64_t look(int mode, int table, bool y, int at, int to) { return (uint64_t)(table & 7) << 60 | (uint64_t)(table >> 3) << 59 | (uint64_t)mode << 53 | (uint64_t)(to >> 3) << 25 | (uint64_t)(to & 7) << 20 | (uint64_t)y << 10 | (uint64_t)at; }
constexpr uint64_t add(int z, int x, int y) { return SIGNED | 2ull << 47 | 11ull << 42 | (uint64_t)z << 20 | (uint64_t)(64 * x) << 10 | (uint64_t)(64 * y); }      // rows z and z + 1, 16 bits each, += x + y, bytes
constexpr uint64_t times(int z, int table, int at, int y) { return SIGNED | 1ull << 53 | (uint64_t)table << 49 | 1ull << 48 | 11ull << 42 | (uint64_t)z << 20 | (uint64_t)at << 10 | (uint64_t)(64 * y); }      // the same += table [4 bits of X] * y
constexpr uint64_t count(int width, int z, int x, int y) { return 9ull << 47 | (uint64_t)width << 42 | (uint64_t)z << 20 | (uint64_t)(64 * x) << 10 | (uint64_t)(64 * y); }      // z [j][i] += the number of equal bits of x [i] and y [j]. Width 0: all 16 bits, 3: 16 to 32, 4: 32
constexpr uint64_t bytes(int z, int x, int y) { return 3ull << 60 | (uint64_t)z << 20 | (uint64_t)(64 * x) << 10 | (uint64_t)(64 * y); }      // z [j][i] += x [i] * y [j], every second byte
constexpr uint64_t FIRST8 = 1ull << 25 | 2ull << 38 | 8ull << 32;                  // only the first 8 numbers of y

enum : long { L1 = 8192, L2 = 1 << 20, FAR = 64 << 20 };
struct Room { alignas(16384) uint8_t near[4 * L1], far[FAR + 16384], tables[1 << 17]; };
#define P(a) (uint64_t)(a)
// Counting for 16 inputs and 64 outputs: 256 bytes of weights in two bits each, 128 bytes of inputs in bits, four counts
AI void counts(const uint8_t *w, const uint8_t *x, long k) {
    const int a = 4 * (k & 1), b = 2 * (k & 3); ldx(PAIR | R(a) | P(w)), ldx(PAIR | R(a + 2) | P(w + 128)), ldy(PAIR | R(b) | P(x)); matint(count(0, 0, a, b)), matint(count(0, 1, a + 1, b)), matint(count(0, 0, a + 2, b + 1)), matint(count(0, 1, a + 3, b + 1));
}
#define ADD(a) "add v" #a ".16b, v" #a ".16b, v31.16b\n"
#define NEON16 __asm__ volatile(ADD(0) ADD(1) ADD(2) ADD(3) ADD(4) ADD(5) ADD(6) ADD(7) ADD(8) ADD(9) ADD(10) ADD(11) ADD(12) ADD(13) ADD(14) ADD(15) ::: "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
#define LOAD64(p) __asm__ volatile("ldp q16, q17, [%0]\nldp q18, q19, [%0, #32]" : : "r"(p) : "v16", "v17", "v18", "v19", "memory")
// Look-ups of three weights at a time for 64 outputs and 2 positions, as a kernel would do them: the signs, one bit each, are opened by a look-up of their own, and one instruction then finds 64 sums in a table with 4 bits
// each, multiplies them by the signs and adds them up. Step h of 6 in round k: 3 of these instructions and one or two loads. The codes and signs come from the second cache, 40 bytes for each step, the tables too, 128 bytes.
AI void step(Room &r, long k, int h) {
    const long t = 6 * k + h; const int x = 2 + 2 * (int)(t % 3), y = 2 + (int)(t % 4);
    if (t % 4 == 0) ldx(PAIR | R(0) | P(r.far + ((t * 32) & (L2 - 1)))); if (t % 16 == 0) ldy(PAIR | R(0) | P(r.far + L2 + ((t * 8) & (L2 / 4 - 1)))); ldx(PAIR | R(x) | P(r.tables + ((t * 128) & 0x1FFFF)));
    genlut(look(9, 8 + 6 + (int)(t & 1), true, 16 * (int)(t / 2 % 8), 8 + y)); vecint(times(0, x, 32 * (int)(t % 4), y)), vecint(times(2, x + 1, 32 * (int)(t % 4), y));
}
typedef long (*Test)(Room &, long);                                                // returns the number of instructions of the kind that is asked for
#define LOOP(count, ...) [](Room &r, long n) -> long { (void)r; for (long k = 0; k < n; k++) { __VA_ARGS__ } return n * (count); }
static const struct { const char *name; Test run; } TESTS[] = {
    {"loads of 128 bytes to X, first cache", LOOP(4, for (int i = 0; i < 4; i++) ldx(PAIR | R(2 * i) | P(r.near + ((k * 512 + 128 * i) & (L1 - 1))));)},
    {"loads of 128 bytes to Y", LOOP(4, for (int i = 0; i < 4; i++) ldy(PAIR | R(2 * i) | P(r.near + ((k * 512 + 128 * i) & (L1 - 1))));)},
    {"loads of 128 bytes to X and Y in turns", LOOP(4, for (int i = 0; i < 2; i++) ldx(PAIR | R(2 * i) | P(r.near + ((k * 512 + 256 * i) & (L1 - 1)))), ldy(PAIR | R(2 * i) | P(r.near + ((k * 512 + 256 * i + 128) & (L1 - 1))));)},
    {"  from the second cache", LOOP(4, for (int i = 0; i < 2; i++) ldx(PAIR | R(2 * i) | P(r.far + ((k * 512 + 256 * i) & (L2 - 1)))), ldy(PAIR | R(2 * i) | P(r.far + ((k * 512 + 256 * i + 128) & (L2 - 1))));)},
    {"  from memory", LOOP(4, for (int i = 0; i < 2; i++) ldx(PAIR | R(2 * i) | P(r.far + ((k * 512 + 256 * i) & (FAR - 1)))), ldy(PAIR | R(2 * i) | P(r.far + ((k * 512 + 256 * i + 128) & (FAR - 1))));)},
    {"loads of 64 bytes to X, not aligned", LOOP(4, for (int i = 0; i < 4; i++) ldx(R(i) | P(r.near + 32 + ((k * 256 + 64 * i) & (L1 - 1))));)},
    {"stores of 128 bytes of Z", LOOP(4, for (int i = 0; i < 4; i++) stz(PAIR | R(2 * i) | P(r.near + ((k * 512 + 128 * i) & (L1 - 1))));)},
    {"look-ups of 64: table X, numbers X, to X", LOOP(8, for (int i = 0; i < 4; i++) genlut(look(15, 0, false, 128 + 40 * i, 6)), genlut(look(15, 1, false, 128 + 40 * i, 7));)},
    {"look-ups of 64: table X, numbers Y, to X", LOOP(8, for (int i = 0; i < 4; i++) genlut(look(15, 0, true, 40 * i, 6)), genlut(look(15, 1, true, 40 * i, 7));)},
    {"look-ups of 64: table X, numbers Y, to X and Y", LOOP(8, for (int i = 0; i < 4; i++) genlut(look(15, 0, true, 40 * i, 6)), genlut(look(15, 1, true, 40 * i, 8 + 6));)},
    {"look-ups of 32 pairs: table X, numbers Y, to X and Y", LOOP(8, for (int i = 0; i < 4; i++) genlut(look(14, 0, true, 40 * i, 6)), genlut(look(14, 1, true, 40 * i + 20, 8 + 6));)},
    {"64 sums z += x + y, 8 that do not wait for each other", LOOP(8, for (int i = 0; i < 8; i++) vecint(add(2 * i, i, 7 - i));)},
    {"  that all wait for each other", LOOP(8, for (int i = 0; i < 8; i++) vecint(add(0, i, 7 - i));)},
    {"64 sums z += table[x] * y", LOOP(8, for (int i = 0; i < 8; i++) vecint(times(2 * i, 0, 64 + 32 * i, i));)},
    {"counts of equal bits, 32 x 32 of 16, two sums in turns", LOOP(8, for (int i = 0; i < 4; i++) matint(count(0, 0, i, 7 - i)), matint(count(0, 1, i, i));)},
    {"  one sum", LOOP(8, for (int i = 0; i < 8; i++) matint(count(0, 0, i, 7 - i));)},
    {"  sums of 32 bits", LOOP(8, for (int i = 0; i < 8; i++) matint(count(3, 0, i, 7 - i));)},
    {"  16 x 16 of 32 bits, four sums in turns", LOOP(8, for (int i = 0; i < 8; i++) matint(count(4, i & 3, i, 7 - i));)},
    {"  only 8 numbers of y, two sums in turns", LOOP(8, for (int i = 0; i < 4; i++) matint(FIRST8 | count(0, 0, i, 7 - i)), matint(FIRST8 | count(0, 1, i, i));)},
    {"products of bytes, 32 x 32, two sums in turns", LOOP(8, for (int i = 0; i < 4; i++) mac16(bytes(0, i, i)), mac16(bytes(1, i, i + 1));)},
    {"look-ups with all their loads and sums, second cache", LOOP(8,
        ldx(PAIR | R(0) | P(r.tables + ((k * 256) & 0x1FFFF))), ldx(PAIR | R(2) | P(r.tables + ((k * 256 + 128) & 0x1FFFF))); const uint8_t *w = r.far + k * 320 % L2; for (int i = 0; i < 5; i++) ldy(R(i) | P(w + 64 * i));
        for (int h = 0; h < 2; h++) genlut(look(15, 0, true, 40 * h, 4 + h)), genlut(look(15, 1, true, 80 + 40 * h, 8 + 5 + h)), vecint(add(2 * h, 4 + h, 5 + h));
        for (int h = 0; h < 2; h++) genlut(look(15, 2, true, 160 + 40 * h, 6 + h)), genlut(look(15, 3, true, 240 + 40 * h, 8 + 5 + h)), vecint(add(2 * h, 6 + h, 5 + h));)},
    {"counts with all their loads, first cache", LOOP(4, counts(r.near + ((k * 256) & (L1 - 1)), r.near + 2 * L1 + ((k * 128) & 4095), k);)},
    {"  second cache", LOOP(4, counts(r.far + ((k * 256) & (L2 - 1)), r.tables + ((k * 128) & 0x1FFFF), k);)},
    {"  memory", LOOP(4, counts(r.far + ((k * 256) & (FAR - 1)), r.tables + ((k * 128) & 0x1FFFF), k);)},
    {"  memory, with hints 8 KB ahead", LOOP(4, const uint8_t *w = r.far + ((k * 256) & (FAR - 1)); __builtin_prefetch(w + 8192, 0, 2), __builtin_prefetch(w + 8192 + 128, 0, 2); counts(w, r.tables + ((k * 128) & 0x1FFFF), k);)},
    {"  memory, with hints, and stores for 1 position", LOOP(32, for (int j = 0; j < 8; j++) { const uint8_t *w = r.far + ((k * 2048 + 256 * j) & (FAR - 1)); __builtin_prefetch(w + 8192, 0, 2), __builtin_prefetch(w + 8192 + 128, 0, 2); counts(w, r.tables + ((k * 1024 + 128 * j) & 0x1FFFF), j); } for (int i = 0; i < 16; i += 2) stz(PAIR | R(i) | P(r.near + 64 * i));)},
    {"  memory, with hints, and stores for 4 positions", LOOP(32, for (int j = 0; j < 8; j++) { const uint8_t *w = r.far + ((k * 2048 + 256 * j) & (FAR - 1)); __builtin_prefetch(w + 8192, 0, 2), __builtin_prefetch(w + 8192 + 128, 0, 2); counts(w, r.tables + ((k * 1024 + 128 * j) & 0x1FFFF), j); } for (int i = 0; i < 64; i += 2) stz(PAIR | R(i) | P(r.near + 64 * i));)},
    {"rounds: a store of Z, read by the core, its next instruction waits for that", LOOP(1, stz(PAIR | P(r.near)); uint64_t v; __asm__ volatile("ldr %0, [%1]\neor %0, %0, %0\n" : "=r"(v) : "r"(r.near)); vecint(add(0, 0, 0) + v);)},
    {"the cores' own additions of 16 bytes", LOOP(64, NEON16 NEON16 NEON16 NEON16)},
    {"  with 4 counts among every 64", LOOP(64, matint(count(0, 0, 0, 0)); NEON16 matint(count(0, 1, 1, 1)); NEON16 matint(count(0, 0, 2, 2)); NEON16 matint(count(0, 1, 3, 3)); NEON16)},
    {"  with 4 counts and all their loads, second cache, among every 256", LOOP(256, counts(r.far + ((k * 256) & (L2 - 1)), r.tables + ((k * 128) & 0x1FFFF), k); for (int i = 0; i < 4; i++) { NEON16 NEON16 NEON16 NEON16 })},
    {"  with 8 look-ups among every 128", LOOP(128, for (int i = 0; i < 8; i++) { genlut(look(15, i & 1, true, 40 * i, 6 + (i & 1))); NEON16 })},
    {"  with 8 products of bytes among every 256", LOOP(256, for (int i = 0; i < 8; i++) { mac16(bytes(i & 1, i, i)); NEON16 NEON16 })},
    {"  with 4 stores of Z among every 256", LOOP(256, for (int i = 0; i < 4; i++) { stz(PAIR | R(2 * i) | P(r.near + 128 * i)); NEON16 NEON16 NEON16 NEON16 })},
    {"additions with 64 loads of 16 bytes among every 256, first cache", LOOP(256, for (int i = 0; i < 16; i++) { LOAD64(r.near + L1 + 64 * i); NEON16 })},
    {"  and with 4 stores of Z elsewhere", LOOP(256, for (int i = 0; i < 16; i++) { if (i % 4 == 0) stz(PAIR | R(i / 2) | P(r.near + 32 * i)); LOAD64(r.near + L1 + 64 * i); NEON16 })},
    {"  and with 4 counts, all their loads and 4 stores", LOOP(256, counts(r.far + ((k * 256) & (L2 - 1)), r.tables + ((k * 128) & 0x1FFFF), k); for (int i = 0; i < 16; i++) { if (i % 4 == 0) stz(PAIR | R(i / 2) | P(r.near + 32 * i)); LOAD64(r.near + L1 + 64 * i); NEON16 })},
    {"  and with 4 stores that are read again 1,024 additions later", LOOP(256, for (int i = 0; i < 16; i++) { if (i % 4 == 0) stz(PAIR | R(i / 2) | P(r.near + (k & 7) * 512 + 32 * i)); LOAD64(r.near + ((k + 4) & 7) * 512 + i % 8 * 64); NEON16 })},
    {"  and with 6 look-ups for 2 positions, one after the other", LOOP(256, for (int i = 0; i < 16; i++) { if (i % 5 != 4 && i / 5 * 4 + i % 5 < 12 && (i / 5 * 4 + i % 5) % 2 == 0) step(r, k, (i / 5 * 4 + i % 5) / 2); LOAD64(r.near + L1 + 64 * i); NEON16 })},
    {"  the same in one burst", LOOP(256, for (int h = 0; h < 6; h++) step(r, k, h); for (int i = 0; i < 16; i++) { LOAD64(r.near + L1 + 64 * i); NEON16 })},
    {"  the same without the core's loads", LOOP(256, for (int h = 0; h < 6; h++) step(r, k, h); NEON16 NEON16 NEON16 NEON16 NEON16 NEON16 NEON16 NEON16 NEON16 NEON16 NEON16 NEON16 NEON16 NEON16 NEON16 NEON16)},
    {"  one burst, and in every 7th two stores that are read 7 later", LOOP(256, for (int h = 0; h < 6; h++) step(r, k, h); if (k % 7 == 6) { stz(PAIR | R(0) | P(r.near + (k / 7 & 7) * 256)), stz(PAIR | R(2) | P(r.near + (k / 7 & 7) * 256 + 128)); const uint8_t *p = r.near + ((k / 7 + 7) & 7) * 256; for (int i = 0; i < 4; i++) LOAD64(p + 64 * i); } for (int i = 0; i < 16; i++) { LOAD64(r.near + L1 + 64 * i); NEON16 })},
    {"look-ups for 2 positions with all their loads and nothing else", LOOP(18, for (int h = 0; h < 6; h++) step(r, k, h);)},
};
static double run(Test f, int threads, std::vector<Room *> &rooms) {                // instructions in a nanosecond, all threads together, each for about 2 ms
    std::atomic<int> ready{0}; std::atomic<bool> go{false}; std::vector<double> rate(threads); std::vector<std::thread> th; const auto wait = [](Room &r) { stz(PAIR | P(r.near)); __asm__ volatile("dsb ish" ::: "memory"); };
    for (int t = 0; t < threads; t++) th.emplace_back([&, t] {
        fast_cores(); Room &r = *rooms[t]; begin(); for (int i = 0; i < 8; i += 2) ldx(PAIR | R(i) | P(r.near + 64 * i)), ldy(PAIR | R(i) | P(r.near + 512 + 64 * i));
        f(r, 100), wait(r); double t0 = now(); f(r, 100), wait(r); const long n = std::max(100L, (long)(2e-3 / std::max(1e-9, (now() - t0) / 100))); ready++; while (!go) {}
        f(r, n / 4); const double a = now(); const long k = f(r, n); wait(r); rate[t] = k / (now() - a) * 1e-9; f(r, n / 4); end();
    });
    while (ready < threads) {}
    go = true; for (auto &t : th) t.join(); double sum = 0; for (double v : rate) sum += v; return sum;
}
static bool check(Room &r) {                                                        // do they compute what the documents say?
    unsigned s = 5; const auto next = [&] { s = s * 1664525 + 1013904223; return s >> 8; }; const auto say = [](const char *what, bool ok) { printf("%s: %s\n", what, ok ? "as documented" : "OTHER NUMBERS"); return ok; }; bool good = true, ok = true;
    uint8_t *const m = r.near, *const y = m + 512; for (int i = 0; i < 1024; i++) m[i] = i < 128 ? next() % 127 - 63 : next() % 251; alignas(128) static int16_t z[64][32], zero[64][32];
    const auto fill = [&] { for (int i = 0; i < 8; i += 2) ldx(PAIR | R(i) | P(m + 64 * i)), ldy(PAIR | R(i) | P(y + 64 * i)); for (int i = 0; i < 64; i += 2) ldz(PAIR | R(i) | P(zero[i])); }; const auto get = [&] { for (int i = 0; i < 64; i += 2) stz(PAIR | R(i) | P(z[i])); };
    const auto five = [](const uint8_t *p, int i) { uint32_t v; memcpy(&v, p + i * 5 / 8, 4); return (v >> (i * 5 % 8)) & 31; }; begin();
    fill(), genlut(look(15, 0, true, 40, 6)), genlut(look(15, 1, true, 80, 8 + 7)), vecint(add(4, 6, 7)), get(); for (int i = 0; i < 64; i++) ok &= z[4 + i % 2][i / 2] == (int8_t)m[five(y + 40, i)] + (int8_t)m[64 + five(y + 80, i)]; good &= say("Looking up 64 numbers and adding them", ok), ok = true;
    fill(), genlut(look(14, 0, true, 20, 6)), genlut(look(14, 1, true, 60, 8 + 7)), vecint(add(2, 6, 7)), get(); for (int i = 0; i < 64; i++) ok &= z[2 + i % 2][i / 2] == (int8_t)m[2 * five(y + 20, i / 2) + i % 2] + (int8_t)m[64 + 2 * five(y + 60, i / 2) + i % 2]; good &= say("Looking up 32 pairs and adding them", ok), ok = true;
    fill(), vecint(times(6, 1, 128, 0)), get(); for (int i = 0; i < 64; i++) ok &= z[6 + i % 2][i / 2] == (int8_t)m[64 + ((m[128 + i / 2] >> (i % 2 * 4)) & 15)] * (int8_t)y[i]; good &= say("Looking up 64 numbers and multiplying them", ok), ok = true;
    fill(), genlut(look(9, 1, true, 24, 8 + 7)), vecint(add(8, 6, 7)), get(); for (int i = 0; i < 64; i++) ok &= z[8 + i % 2][i / 2] == (int8_t)m[384 + i] + (int8_t)m[64 + (y[24 + i / 4] >> (i % 4 * 2) & 3)]; good &= say("Looking up 64 numbers with 2 bits each", ok), ok = true;
    fill(), matint(count(0, 1, 3, 2)), matint(count(0, 1, 5, 4)), get(); const uint16_t *a = (const uint16_t *)m, *b = (const uint16_t *)y;
    for (int j = 0; j < 32; j++) for (int i = 0; i < 32; i++) ok &= z[2 * j + 1][i] == __builtin_popcount((uint16_t)~(a[96 + i] ^ b[64 + j])) + __builtin_popcount((uint16_t)~(a[160 + i] ^ b[128 + j])) && !z[2 * j][i]; good &= say("Counting equal bits", ok); end(); return good;
}
int main(int count, char **a) {                                                    // ./apple_times 25: only the kinds from the 25th on
    setvbuf(stdout, 0, _IOLBF, 0); fast_cores(); const int first = count > 1 ? atoi(a[1]) : 0; std::vector<Room *> rooms; for (int t = 0; t < 8; t++) { void *p; if (posix_memalign(&p, 16384, sizeof(Room))) return 1; memset(p, 1 + t, sizeof(Room)); rooms.push_back((Room *)p); }
    const bool good = check(*rooms[0]); enum { TURNS = 5 }; const int SIZES[] = {1, 2, 4, 8}, N = sizeof TESTS / sizeof *TESTS; std::vector<std::vector<double>> all(N * 4); std::vector<double> ghz;
    for (int k = 0; k < TURNS; k++) for (int i = first; i < N; i++) for (int s = 0; s < 4; s++) { all[4 * i + s].push_back(run(TESTS[i].run, SIZES[s], rooms)); ghz.push_back(clock_now()); }
    std::sort(ghz.begin(), ghz.end()); printf("Clock %.2f GHz (%.2f to %.2f). Instructions in a nanosecond, all threads together: the middle of %d turns and, in brackets, the best, for 1, 2, 4 and 8 threads\n", ghz[ghz.size() / 2], ghz[0], ghz.back(), (int)TURNS);
    for (int i = first; i < N; i++) { printf("%-78s", TESTS[i].name); for (int s = 0; s < 4; s++) { std::vector<double> &v = all[4 * i + s]; std::sort(v.begin(), v.end()); printf(" %6.2f (%6.2f)", v[TURNS / 2], v[TURNS - 1]); } printf("\n"); }
    return !good;
}
