// The codes and the matrix products against plain loops, bit for bit: six codes, 1 to 96 positions, sets of eight and of four strips. Before them the tile
// products of BF16 numbers that the attention uses, with 1 to 16 rows.
// At the end products with anything in place of the weights, which have to stay inside the memory that the engine keeps for weights from the disk.
//   g++ -O3 -march=native -std=c++17 test_kernels.cpp -o test_kernels && ./test_kernels
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "sweep.h"
#include <sys/mman.h>
#include <unistd.h>

template <class X> static X *lines(size_t n) { X *p = (X *)aligned_alloc(4096, (n * sizeof(X) + 4095) & ~4095ul); memset((void *)p, 0, n * sizeof(X)); return p; }

// Tile products of BF16 numbers: even and odd products are added up apart, from zero, then both to what the tile had. Returns the number of wrong sums.
static long floats_wrong(long &checked) {
    std::mt19937 rng(8); std::normal_distribution<float> normal(0, 1); alignas(64) uint16_t a[2][16][32], w[2][16][32]; alignas(64) float sums[16][16]; float plain[16][16]; long wrong = 0;
    const auto real = [](uint16_t x) { const uint32_t bits = (uint32_t)x << 16; float f; memcpy(&f, &bits, 4); return f; };
    for (int n = 1; n <= 16; n++) for (int again = 0; again < 20; again++) {
        for (auto *tile : {a, w}) for (int part = 0; part < 2; part++) for (auto &row : tile[part]) for (auto &x : row) { const float f = normal(rng); uint32_t bits; memcpy(&bits, &f, 4); x = bits >> 16; }
        for (int m = 0; m < 16; m++) for (int i = 0; i < 16; i++) plain[m][i] = sums[m][i] = normal(rng);
        for (int part = 0; part < 2; part++) for (int m = 0; m < n; m++) for (int i = 0; i < 16; i++) {
            float even = 0, odd = 0;
            for (int k = 0; k < 16; k++) even = fmaf(real(a[part][m][2 * k]), real(w[part][k][2 * i]), even), odd = fmaf(real(a[part][m][2 * k + 1]), real(w[part][k][2 * i + 1]), odd);
            plain[m][i] += even + odd;
        }
        tile_rows(n); _tile_loadd(0, sums, 64);
        for (int part = 0; part < 2; part++) { _tile_loadd(4, a[part], 64); _tile_loadd(6, w[part], 64); _tile_dpbf16ps(0, 4, 6); }
        _tile_stored(0, sums, 64); tile_rows(16); __asm__ volatile("" ::: "memory");
        for (int m = 0; m < n; m++) for (int i = 0; i < 16; i++) wrong += memcmp(&sums[m][i], &plain[m][i], 4) != 0;
        checked += 16 * n;
    }
    return wrong;
}

// Memory in front of a page that nobody may touch: a step too far ends the program.
struct Fenced {
    const size_t page = sysconf(_SC_PAGESIZE), room;
    uint8_t *const memory;
    Fenced(size_t n) : room((n + page - 1) / page * page), memory((uint8_t *)mmap(0, room + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)) {
        if (memory == MAP_FAILED || mprotect(memory + room, page, PROT_NONE)) { puts("no memory"); exit(1); }
    }
    ~Fenced() { munmap(memory, room + page); }
    uint8_t *last(size_t n) const { return memory + room - n; }                   // where the last n bytes begin
};

// A thread that comes back late (stages.h) finds anything in the slot of its matrix. It may compute anything then, but it must not leave the slot and the room behind it: here
// they end where no memory follows, and a step too far ends the program. The largest lots of the model, with any bytes, and with those that make every record as long as possible.
static void anything(const uint8_t *symbol) {
    std::mt19937_64 rng(9);
    for (int code : {PACKED, TABLED, COARSE, BOOK, TRELLIS4, TRELLIS3}) for (const auto &shape : {std::pair<int, int>{26, 32}, {78, 8}, {16, 8}}) for (bool long_ones : {false, true}) {
        const int groups = shape.first, strips = shape.second, records = strips / 2 * groups, sets = strips / SET;
        const size_t gap = stream_gap(code, records), side = gap * streams(code), least = from_tables(code) ? 50 : COMPACT, bytes = side + 4 * sets + records * least;
        const Fenced slot(bytes + BEYOND);
        uint8_t *const q = slot.memory + (slot.room - BEYOND - bytes) / 4096 * 4096;
        for (size_t i = 0; i < slot.room; i += 8) { const uint64_t x = long_ones ? ~0ull : rng(); memcpy(slot.memory + i, &x, 8); }
        std::vector<uint32_t> at;
        for (int s = 0; s < sets; s++) at.push_back(4 * sets + s * (records / sets) * least);
        Weights w; w.code = code; w.groups = groups; w.q = q; w.lie(gap); w.side = q + side; w.at = at.data();
        for (int M : {1, 5, 16, 40, 96}) {
            Acts A; A.groups = groups; A.q = lines<int8_t>(Acts::codes(M, groups)); A.f = lines<float>(Acts::floats(M, groups));
            for (int m = 0; m < M; m++) for (int b = 0; b < groups; b++) { float x[256]; for (auto &v : x) v = (float)(int8_t)rng(); quantize(x, A, m, b); }
            std::vector<float> y((size_t)M * 16 * strips);
#if APPLE_UNIT
            for (int seat = 0; seat < 2; seat++) {
                apple::seated = seat && apple::there() && apple::wide_right();
#endif
            const apple::Same same;
            sweep(symbol, w, 0, strips, A, M, y.data(), 16 * strips);
#if APPLE_UNIT
            }
            apple::seated = false;
#endif
            free(A.q); free(A.f);
        }
    }
    puts("anything in place of weights from the disk: every product stayed inside its memory");
}

int main() {
    if (!tiles_on()) { puts("no AMX"); return 1; }

    // Random weights, most of them like the model's, one output in nine nearly uniform (many rare symbols and patches).
    const Table T = table(); long checked = 0; std::mt19937 rng(7); long wrong = floats_wrong(checked); std::normal_distribution<float> normal(0, 1);
    printf("tile products of BF16 numbers: %ld checked, %ld wrong\n", checked, wrong); const char *const names[] = {"PACKED", "TABLED", "COARSE", "BOOK", "TRELLIS4", "TRELLIS3"};
    for (int groups : {6, 45}) {                                                  // with 45 groups more than 16 positions take a set in pieces, and weights from tables two stretches of groups (wide.h)
    const long strips = groups == 6 ? 20 : 12, blocks = strips / 2 * groups, N = 16 * strips; std::vector<DoubleBlock> B(blocks);           // sets of 8 strips and one of 4
    for (auto &x : B) for (int n = 0; n < 32; n++) {
        const float mean = 7.5f + normal(rng), spread = rng() % 9 ? 2.7f : 6.f;
        for (auto &c : x.code[n]) c = std::min(15.f, std::max(0.f, std::rint(mean + spread * normal(rng))));
        x.scale[n] = _cvtss_sh(.01f * std::exp(.5f * normal(rng)), 0); x.offset[n] = _cvtss_sh(-(float)(1 + rng() % 3600) / 256 - (rng() % 500 ? 0 : 1.f / 2048), 0);
    }
    for (int code : {PACKED, TABLED, COARSE, BOOK, TRELLIS4, TRELLIS3}) {
        const auto rng_before = rng; const auto normal_before = normal; struct Indices { uint8_t of[32][256]; }; std::vector<Indices> index(trellis(code) ? blocks : 0);
        if (code == COARSE) {
            for (int i = 0; i < 256; i++) B[0].code[0][i] = 2 * (i % 8);              // exactly eight levels, and an offset that rounds to minus zero
            B[0].offset[0] = _cvtss_sh(-1.f / 2048, 0);
            for (auto &x : B) for (int n = 0; n < 32; n++) round_to_3_bits(x, n);
        }
        if (code == BOOK) for (auto &x : B) for (int n = 0; n < 16; n++) {
            for (int i = 0; i < 256; i++) { const int z = rng() % 64; x.code[n][i] = PAIR_VALUES[z]; x.code[n + 16][i] = PAIR_VALUES[64 + z]; }
            for (int k : {n, n + 16}) x.offset[k] = _cvtss_sh(-ZERO, 0);
        }
        if (trellis(code)) for (long k = 0; k < blocks; k++) for (int n = 0; n < 32; n++) {        // any indices, now and then the largest sums; the values from the tables' definition
            for (int i = 0; i < 256; i++) index[k].of[n][i] = rng() % (code == TRELLIS3 ? 64 : 16);
            B[k].offset[n] = _cvtss_sh(-zero_of(code), 0); if (n % 5 == 4 && code == TRELLIS4) for (int i = 0; i < 256; i++) index[k].of[n][i] = i / 4 % 2 ? 10 : 2;
            const uint8_t *const own = index[k].of[code == TRELLIS3 ? n % 16 : n];
            for (int i = 0; i < 256; i++) {
                const auto number = [&](int row, int z) { return code == TRELLIS3 ? TRELLIS_TABLES.three[row][n / 16][z] : TRELLIS_TABLES.four[row][z]; };
                B[k].code[n][i] = 128 + number(0, own[i]) + number(1, i < 4 ? 0 : own[i - 4]);
            }
        }
        const size_t gap = blocks * stream_bytes(code) + 4096 + 64; uint8_t *const q = lines<uint8_t>(gap * streams(code)), *const records = lines<uint8_t>(blocks * 2048), *end = records; std::vector<uint32_t> at; long patches = 0;
        for (long i = 0; i < blocks; i++) {
            if (i % (SET / 2 * groups) == 0) at.push_back(end - records);
            const uint8_t *const r = end; end = trellis(code) ? encode_trellis(code, index[i].of, B[i].scale, q, gap, i, end) : encode(code, T, B[i], q, gap, i, end); if (!end) { puts("cannot encode"); return 1; }
            if (code == TABLED) patches += r[PATCHES];
        }
        const uint8_t *r = records; for (long i = 0; i < blocks; i++) { DoubleBlock C; r = decode(code, T, q, gap, i, r, C); wrong += memcmp(&C, &B[i], sizeof C) != 0; }
        const Fenced own(blocks * block_bytes(code)); uint8_t *const one = own.last(blocks * block_bytes(code));           // the same in one stream, put together in pieces that end anywhere
        for (size_t i = 0, n = 64 * 1001; i < gap * streams(code); i += n) join(code, gap, blocks, q + i, i, std::min(i + n, gap * streams(code)), one);
        if (code == PACKED) turn_over(q, gap * streams(PACKED));
        Weights w; w.code = code; w.groups = groups; w.q = q; w.lie(gap); w.side = records; w.at = at.data();
        Weights joined = w; if (ONE_STREAM && code != TABLED) joined.q = one, joined.lie(gap, true);
        if (code == TABLED) {                                                     // unpacked by the loader's function: the same bytes as encoded as PACKED
            const size_t g = gap - blocks * (stream_bytes(TABLED) - stream_bytes(PACKED)); uint8_t *const a = lines<uint8_t>(g * 16), *const c = lines<uint8_t>(g * 16), *const ra = lines<uint8_t>(blocks * WIDE), *const rc = lines<uint8_t>(blocks * WIDE), *e = ra; std::vector<uint32_t> to;
            for (long i = 0; i < blocks; i++) { if (i % (SET / 2 * groups) == 0) to.push_back(e - ra); e = encode(PACKED, T, B[i], a, g, i, e); }
            Weights p; p.code = PACKED; p.groups = groups; p.q = c; p.lie(g); p.side = rc; p.at = to.data();
            uint8_t *const together = lines<uint8_t>(blocks * block_bytes(PACKED)), *const d = lines<uint8_t>(blocks * block_bytes(PACKED)); join(PACKED, g, blocks, a, 0, g * 16, together);
            const auto all = [&] { for (long s = 0; s < strips; s += SET) unpack(T.symbol, w, p, s / SET, std::min<long>(SET, strips - s) / 2 * groups); };
            all(); for (int k = 0; k < 16; k++) turn_over(a + k * g, blocks * stream_bytes(PACKED));
            wrong += memcmp(a, c, g * 16) || memcmp(ra, rc, blocks * WIDE); p.q = d; p.lie(g, true); all(); wrong += memcmp(together, d, blocks * block_bytes(PACKED)) != 0; free(together); free(d); r = records; size_t sizes = 0; for (long i = 0; i < blocks; i++) sizes += side_bytes(TABLED, r), r = skip(TABLED, r);
            wrong += r != end || sizes != (size_t)(e - ra); free(a); free(c); free(ra); free(rc);
        }

        std::vector<uint16_t> length((strips + SET - 1) / SET * groups * 2);
#if APPLE_UNIT
        if (code == PACKED) for (long s = 0; s < strips; s += SET) apple::lengths(w, s / SET, (int)std::min<long>(SET, strips - s) / 2, length.data());
#endif
        for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 32, 40, 48, 64, 65, 80, 96}) {
            Acts A; A.groups = groups; A.q = lines<int8_t>(Acts::codes(M, groups)); A.f = lines<float>(Acts::floats(M, groups));
            for (int m = 0; m < M; m++) for (int b = 0; b < groups; b++) {
                float x[256]; for (auto &v : x) v = normal(rng);
                if (b % 4 == 1) x[m] *= 30; if (b % 4 == 2) x[m] *= 3; if (b % 4 == 3) for (auto &v : x) v = v < 0 ? -1 : 1;        // apple.h takes a group in one to eight pieces, depending on its numbers
                quantize(x, A, m, b);
            }
            std::vector<float> whole(M * N), parts(M * N), plain(M * N);
            sweep(T.symbol, M % 2 ? w : joined, 0, strips, A, M, whole.data(), N);
            Weights measured = M % 2 ? joined : w; if (APPLE_UNIT && code == PACKED) measured.length = length.data();
#if APPLE_UNIT
            apple::from = 1, apple::seated = apple::there() && apple::wide_right();      // once with it for any number of positions, once as in the engine by a thread without a seat
#endif
            { const apple::Same same; for (long s = 0; s < strips; s += SET) sweep(T.symbol, measured, s, std::min<long>(SET, strips - s), A, M, parts.data() + 16 * s, N); }
#if APPLE_UNIT
            apple::from = 17, apple::seated = false;
#endif
            for (long s = 0, i = 0; s < strips; s += SET) for (int b = 0; b < groups; b++) for (long d = s; d < std::min<long>(strips, s + SET); d += 2, i++) for (int n = 0; n < 32; n++) for (int m = 0; m < M; m++) {
                const int8_t *const a = A.tiles(m / 16, b); int sum = 0; for (int j = 0; j < 256; j++) sum += B[i].code[n][j] * a[1024 * (j / 64) + 64 * (m % 16) + j % 64];
                float &y = plain[m * N + 16 * d + n]; y = fmaf(fmaf(_cvtsh_ss(B[i].offset[n]), *A.sum(m, b), (float)sum), _cvtsh_ss(B[i].scale[n]) * *A.scale(m, b), y);
            }
            for (long i = 0; i < M * N; i++) wrong += memcmp(&whole[i], &plain[i], 4) || memcmp(&parts[i], &plain[i], 4);
            checked += M * N; free(A.q); free(A.f);
        }
        printf("%d groups, %s: %.1f bytes per 4096 weights, %ld patches\n", groups, names[code], (blocks * stream_bytes(code) * streams(code) + (end - records)) / (2. * blocks), patches);
        free(q); free(records); if (from_tables(code)) rng = rng_before, normal = normal_before;
    }
    }
    anything(T.symbol);
    printf("%ld outputs checked, %ld wrong\n", checked, wrong); return wrong != 0;
}
