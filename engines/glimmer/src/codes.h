// How the INT4 weights of Muse Glimmer 1.5 lie in memory. The target's weights are not re-quantised: PACKED and TABLED give back the published numbers
// exactly. COARSE rounds to 3 bits and is only for the drafter, whose guesses are all checked by the target.
//
// The model stores one 4-bit code per weight and, for every group of 256 inputs of an output, an FP16 scale d and an FP16 offset o:
// weight = (code + o) * d. Here a matrix is cut into double blocks of 32 outputs by 256 inputs, and one byte, a symbol, holds the codes of
// outputs n and n + 16 for the same input: symbol = code(n) + 16 * code(n + 16), n = 0 .. 15. With the activation codes a, the sums
//      P = sum(symbol * a),  L = sum((symbol & 15) * a)
// give those of the two outputs without rounding: L and (P - L) / 16. A quarter of a double block, 64 inputs, is one AMX tile: 16 rows of 64
// symbols, row r = inputs 4r .. 4r + 3 of the 16 output pairs.
//
// Order: strips of 16 outputs in sets of eight (the last set of a matrix may have fewer), a set group by group, a group as up to four double blocks,
// so that the activations of a group are fetched once for eight strips. The double blocks are not contiguous. They are spread over parallel streams
// at equal distances, and a quarter takes a few lines from every stream: one stream per core is limited by how far ahead the prefetcher runs, and
// sixteen of them are not.
//
//   PACKED  symbols as they are. Stream r of 16 holds row r of every quarter, so a tile load with the distance of the streams as its stride reads a
//           quarter straight from memory. 256 bytes of a double block per stream.
//   TABLED  7 bits a symbol, an index into 128 entries: the 116 most frequent symbols and 12 places for the rare ones ("literals") of the 64 symbols
//           at hand. Stream s of 8 holds rows 2s and 2s + 1 of every quarter; these eight rows of a double block take seven lines, whose top bits
//           are the index bits of the eighth row. 448 bytes of a double block per stream.
//   COARSE  3-bit codes, symbol = code(n) + 8 * code(n + 16). Streams 3j, 3j + 1 and 3j + 2 of 12 hold rows 4j .. 4j + 2 of every quarter, and the top
//           two bits of their bytes the symbols of row 4j + 3. 256 bytes of a double block per stream.
//   BOOK    3 bits for the target's own weights: 6 bits are an index into a table of 64 pairs of values, for outputs n and n + 16. Streams as COARSE.
//   TRELLIS4, TRELLIS3   Trellis codes of 4 and 3 bits. The value of a weight is the sum of two numbers from two tables, one for its own index and one for
//           the index four inputs before it, which is the same place in the row before. So a weight can have 256 values though only 4 bits are stored,
//           and the rounding looks for the best way through all of them (rounding/kernels/trellis.cpp): a third to a quarter less error than PACKED and BOOK
//           have with as many bits. TRELLIS4 has an index of 4 bits a weight and lies in memory as PACKED, TRELLIS3 one of 6 bits for outputs n and n + 16 and
//           lies as BOOK. Before the first row of a double block comes index 0, whose number in the second table is 0.
//
// A record per double block goes to a stream of its own. It starts with 16 bits, a base for the 32 FP16 scales. Then come 12 bits per scale: 11 bits
// counted from the base in steps of the last FP16 digit, and a sign. Then 12 bits per offset, in units of -1/256. Where that is not exact, in about one
// double block of 200, the top bit of the base is set, and the FP16 scales and the offsets in units of -1/4096 follow with 16 bits each. TABLED uses the
// sign: an output whose codes are mostly large is stored as 15 - code with -d and -15 - o, which gives the same products bit for bit and makes small codes
// the frequent ones. There the record goes on with 64 counts of 4 bits (literals per row), the number of patches, the literals, and the patches (16-bit
// place, symbol) for rows with more than 12 different rare symbols.
//
// PACKED is the fastest to multiply with and TABLED takes 3.6% less memory. Files have TABLED, and the engine unpacks as many matrices as memory allows.
#pragma once
#include <algorithm>
#include <cmath>
#include <stdint.h>
#include <string.h>
#include <vector>
#include "tiles.h"
#define AI static inline __attribute__((always_inline))

enum Code { PACKED, TABLED, COARSE, BOOK, TRELLIS4, TRELLIS3 };
constexpr bool trellis(int code) { return code == TRELLIS4 || code == TRELLIS3; }
constexpr bool from_tables(int code) { return code == BOOK || trellis(code); }     // the values are numbers in tables, and a record has scales only
constexpr bool four_rows(int code) { return code == COARSE || code == BOOK || code == TRELLIS3; }       // three streams hold four rows
enum { SET = 8, LITERALS = 12, FREQUENT = 128 - LITERALS, MOST_PATCHES = 255 };
enum { COMPACT = 2 + 96, WIDE = 2 + 128, PATCHES = 32, LITERAL_BYTES = PATCHES + 1, MOST_RECORD = WIDE + LITERAL_BYTES + 64 * LITERALS + 3 * MOST_PATCHES };
// A thread that comes back late to its work (stages.h) may find anything in place of weights that come from the disk. ANY_RECORD: the longest that any bytes can be taken for if
// they are no record; BEYOND: so much room behind the weights is enough for a lot of such records.
enum { ANY_RECORD = WIDE + LITERAL_BYTES + 64 * 15 + 3 * MOST_PATCHES, BEYOND = 1 << 20 };
enum { TAIL = 64 };                                                               // zeros after the last record of a matrix: the kernels read whole vectors
// Bytes of the scales and offsets in a record; PATCHES, LITERAL_BYTES: places after them.
AI int side_bytes(int code, const uint8_t *record) { const bool wide = record[1] & 0x80; return from_tables(code) ? wide ? 66 : 50 : wide ? WIDE : COMPACT; }
constexpr int streams(int code) { return code == TABLED ? 8 : four_rows(code) ? 12 : 16; }
constexpr int stream_bytes(int code) { return code == TABLED ? 448 : 256; }        // of one double block in one stream
constexpr int block_bytes(int code) { return streams(code) * stream_bytes(code); }
// ARM's products of four bytes with four bytes want both with a sign. So there the top bit of every byte of PACKED weights is turned over when they come to memory: the byte
// l + 16 h, read with a sign, is l + 16 (h - 8) then and goes into a product as it is (direct.h). Files do not know of this.
#ifdef __aarch64__
enum { TURN = 128 };
static void turn_over(uint8_t *q, size_t bytes) { for (size_t i = 0; i < bytes; i++) q[i] ^= TURN; }
#else
enum { TURN = 0 };
static void turn_over(uint8_t *, size_t) {}
#endif
// In files, and in the memory of x86, each stream has its parts of all double blocks of a matrix. Apple's cores fetch 16 such streams badly: a block that is multiplied for four
// positions takes nearly twice as long as from one stream (bench/fetch_speed.cpp). So on ARM the loader puts the parts of a double block together, one block after the
// other. TABLED weights, and those that every pass reads from the disk, stay as they are in the file.
#ifndef ONE_STREAM
#ifdef __aarch64__
#define ONE_STREAM 1
#else
#define ONE_STREAM 0
#endif
#endif
// Takes bytes [from, to) of a matrix in a file, which are at p, to their places in one stream that starts at q. What follows the streams stays as far from q.
static void join(int code, size_t gap, long blocks, const uint8_t *p, size_t from, size_t to, uint8_t *q) {
    const size_t part = stream_bytes(code), all = gap * streams(code);
    for (size_t i = from, n; i < std::min(to, all); i += n) {
        const size_t at = i % gap, inside = at % part;
        const bool empty = at >= blocks * part;                                   // between two streams
        n = std::min(std::min(to, all) - i, empty ? gap - at : part - inside);
        if (empty) continue;
        uint8_t *const place = q + at / part * block_bytes(code) + i / gap * part + inside;
        memcpy(place, p + (i - from), n);
        if (code == PACKED) turn_over(place, n);
    }
    if (to > all) { const size_t i = std::max(from, all); memcpy(q + i, p + (i - from), to - i); }
}
constexpr int symbol_base(int code) { return from_tables(code) ? 1 : code == COARSE ? 8 : 16; }            // symbol = code(n) + base * code(n + 16)
enum { ZERO = 96 };                                                               // the value in BOOK's table that stands for a weight of 0
constexpr int zero_of(int code) { return trellis(code) ? 128 : ZERO; }             // the same for all codes with tables: the sums of a trellis code are between -127 and 127

// Distance of the streams of a matrix with so many double blocks: the lines that one double block has in all streams fall into different sets of the
// first-level cache.
static size_t stream_gap(int code, long blocks) { size_t g = blocks * stream_bytes(code); const size_t spread = 4096 / streams(code) / 64 * 64; while (g % 4096 != spread) g += 64; return g; }

// The numbers of the trellis codes: [first, second table][outputs n, n + 16][index].
struct TrellisTables { int8_t four[2][16], three[2][2][64]; };
static constexpr TrellisTables TRELLIS_TABLES = {
#include "trellis.inc"
};

struct DoubleBlock { uint8_t code[32][256]; uint16_t scale[32], offset[32]; };
// The most frequent symbols over all matrices of the model, first the most frequent one.
static const uint8_t SYMBOLS[128] = {
#include "symbols.inc"
};
// BOOK: the pair of values for each of the 64 indices, first those of outputs n, then those of outputs n + 16; weight = (value - ZERO) * d
static constexpr uint8_t PAIR_VALUES[128] = {
#include "pairs.inc"
};
static const int16_t *pair_index() {                                               // [value of output n][value of output n + 16], -1 for what is not a pair
    static std::vector<int16_t> x; static const bool made = [] { x.assign(65536, -1); for (int i = 0; i < 64; i++) x[PAIR_VALUES[i] * 256 + PAIR_VALUES[64 + i]] = i; return true; }(); (void)made; return x.data();
}
struct Table { uint8_t symbol[128], index[256]; };                                // index: place of a symbol, 255 for the rare ones
static Table table() { Table T; memcpy(T.symbol, SYMBOLS, 128); memset(T.index, 255, 256); for (int i = 0; i < FREQUENT; i++) T.index[SYMBOLS[i]] = i; return T; }

AI bool flips(const uint8_t *code) { int s = 0; for (int i = 0; i < 256; i++) s += code[i]; return 2 * s > 15 * 256; }
// The scales and offsets of a double block as they are stored: FP16, and in units of -1/4096. flip: TABLED has the output as 15 - code.
struct Fields { uint16_t d[32], k[32]; bool flip[32]; };
static uint8_t *put_fields(int code, const Fields &f, uint8_t *p) {                // returns the end
    uint16_t low = 0x7FFF, fine = 0; int wide = 0; for (int n = 0; n < 32; n++) low = std::min(low, f.d[n]), fine |= from_tables(code) ? 0 : f.k[n] & 15;
    for (int n = 0; n < 32; n++) wide |= f.d[n] - low >= 2048;
    if (wide || fine) {
        uint16_t d[32]; for (int n = 0; n < 32; n++) d[n] = f.d[n] | f.flip[n] << 15;
        p[0] = 0; p[1] = 0x80; memcpy(p + 2, d, 64); if (!from_tables(code)) memcpy(p + 66, f.k, 64); return p + side_bytes(code, p);
    }
    const int fields = from_tables(code) ? 1 : 2; memcpy(p, &low, 2); memset(p + 2, 0, 48 * fields);
    for (int n = 0; n < 32; n++) {
        const int x[2] = {(f.d[n] - low) | f.flip[n] << 11, f.k[n] >> 4};
        for (int i = 0; i < fields; i++) { uint8_t *q = p + 2 + 48 * i + n / 2 * 3; if (n % 2) q[1] |= x[i] << 4, q[2] = x[i] >> 4; else q[0] = x[i], q[1] |= x[i] >> 8; }
    }
    return p + side_bytes(code, p);
}
static const uint8_t *get_fields(int code, const uint8_t *p, Fields &f) {
    uint16_t low; memcpy(&low, p, 2); const bool wide = low >> 15;
    for (int n = 0; n < 32; n++) {
        uint16_t x[2] = {}; const int fields = from_tables(code) ? 1 : 2;
        if (wide) memcpy(x, p + 2 + 2 * n, 2), fields > 1 && memcpy(x + 1, p + 66 + 2 * n, 2), f.flip[n] = x[0] >> 15, f.d[n] = x[0] & 0x7FFF, f.k[n] = x[1];
        else {
            for (int i = 0; i < fields; i++) { const uint8_t *z = p + 2 + 48 * i + n / 2 * 3; x[i] = n % 2 ? z[1] >> 4 | z[2] << 4 : z[0] | (z[1] & 15) << 8; }
            f.flip[n] = x[0] >> 11; f.d[n] = low + (x[0] & 2047); f.k[n] = x[1] << 4;
        }
    }
    return p + side_bytes(code, p);
}
// Rounds one output of a double block to 3-bit codes, for COARSE: code = t + r * k with k = 0 .. 7, where t and r minimise the squared error (least
// squares from several starting ranges, over the histogram of the codes). Returns that error in units of the old scale.
static float round_to_3_bits(DoubleBlock &B, int n) {
    alignas(64) float h[16] = {}, k[16]; for (int i = 0; i < 256; i++) h[B.code[n][i]]++;
    const __m512 H = _mm512_load_ps(h), c = _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const auto sum = [&](__m512 x) { return _mm512_reduce_add_ps(_mm512_mul_ps(H, x)); };
    const auto levels = [&](float t, float r) { return _mm512_min_ps(_mm512_max_ps(_mm512_roundscale_ps(_mm512_div_ps(_mm512_sub_ps(c, _mm512_set1_ps(t)), _mm512_set1_ps(r)), 8), _mm512_setzero_ps()), _mm512_set1_ps(7)); };
    int lo = 0, hi = 15; while (!h[lo]) lo++;
    while (!h[hi]) hi--;
    const float sc = sum(c); float least = INFINITY, bt = lo, br = 1;
    for (int a = 0; a < 8; a++) for (int b = 0; b < 8; b++) {
        float t = lo + .5f * a, r = (hi - .5f * b - t) / 7;
        for (int step = 0; step < 4 && r > .5f; step++) {
            const __m512 l = levels(t, r), e = _mm512_sub_ps(c, _mm512_fmadd_ps(l, _mm512_set1_ps(r), _mm512_set1_ps(t))); const float error = sum(_mm512_mul_ps(e, e));
            if (error < least) least = error, bt = t, br = r;
            const float sk = sum(l), skk = sum(_mm512_mul_ps(l, l)), skc = sum(_mm512_mul_ps(l, c)), v = 256 * skk - sk * sk; if (v <= 0) break;
            r = (256 * skc - sk * sc) / v; t = (sc - r * sk) / 256;
        }
    }
    if (least == INFINITY) least = 0;                                             // at most 4 neighbouring codes: they stay as they are
    _mm512_store_ps(k, levels(bt, br)); for (int i = 0; i < 256; i++) B.code[n][i] = (uint8_t)k[B.code[n][i]];
    // The offset is cut in whole numbers: they have no minus zero, which a compiler for ARM may take for the smaller of 0 and -0, and which the record cannot hold.
    const float o = (bt + _cvtsh_ss(B.offset[n])) / br; B.offset[n] = _cvtss_sh(std::min(0, std::max(-15 * 256, (int)roundf(o * 256))) / 256.f, 0); B.scale[n] = _cvtss_sh(_cvtsh_ss(B.scale[n]) * br, 0);
    return least;
}
// Writes the symbols of a double block, [row of all quarters][4 * n + input % 4], to its places in the streams that start at q, q + gap, ... `side`: the end of its scales and
// offsets. Returns the end of its record, 0 on failure.
static uint8_t *put_symbols(int code, const Table &T, uint8_t (*symbol)[64], uint8_t *q, size_t gap, uint8_t *side) {
    if (four_rows(code)) {
        for (int j = 0; j < 16; j++) for (int i = 0; i < 3; i++) for (int x = 0; x < 64; x++) q[(3 * (j % 4) + i) * gap + 64 * (j / 4) + x] = symbol[4 * j + i][x] | (symbol[4 * j + 3][x] >> 2 * i & 3) << 6;
        return side;
    }
    if (code != TABLED) { for (int r = 0; r < 64; r++) memcpy(q + (r % 16) * gap + 64 * (r / 16), symbol[r], 64); return side; }
    uint8_t *l = side + LITERAL_BYTES, patch[3 * MOST_PATCHES]; int patches = 0; memset(side, 0, 32);
    for (int r = 0; r < 64; r++) {
        int have = 0; uint8_t *const mine = l;
        for (int x = 0; x < 64; x++) {
            const uint8_t v = symbol[r][x]; uint8_t &z = symbol[r][x]; z = T.index[v]; if (z != 255) continue;
            int j = 0; while (j < have && mine[j] != v) j++;
            if (j == LITERALS) { if (patches == MOST_PATCHES) return 0; uint8_t *p = patch + 3 * patches++; const int at = 64 * r + x; p[0] = at & 255; p[1] = at >> 8; p[2] = v; z = 0; continue; }
            if (j == have) mine[have++] = v, l++;
            z = FREQUENT + j;
        }
        side[r / 2] |= have << 4 * (r % 2);
    }
    side[PATCHES] = patches; memcpy(l, patch, 3 * patches);
    for (int s = 0; s < 8; s++) {
        const auto row = [&](int i) { return symbol[16 * (i / 2) + 2 * s + i % 2]; };                                     // the eight rows of stream s
        for (int j = 0; j < 7; j++) for (int x = 0; x < 64; x++) q[s * gap + 64 * j + x] = row(j)[x] | (row(7)[x] >> j & 1) << 7;
    }
    return l + 3 * patches;
}
// Writes double block g of a part whose streams start at q, q + gap, ...; `side` is where its record goes. Returns the end of the record, 0 on failure.
static uint8_t *encode(int code, const Table &T, const DoubleBlock &B, uint8_t *q, size_t gap, long g, uint8_t *side) {
    if (trellis(code)) return 0;                                                  // several ways lead to the same values: encode_trellis wants the indices
    Fields f; const bool (&flip)[32] = f.flip;
    for (int n = 0; n < 32; n++) {                                                // offsets have to be multiples of 1/4096 between -16 and 0
        f.flip[n] = code == TABLED && flips(B.code[n]); f.d[n] = B.scale[n];
        const double o = _cvtsh_ss(B.offset[n]), x = code == BOOK ? 0 : (flip[n] ? 15 + o : -o) * 4096; if (!(x >= 0 && x <= 65535 && x == (int)x) || B.scale[n] >> 15 || code == BOOK && o != -ZERO) return 0;
        f.k[n] = (uint16_t)x;
    }
    uint8_t symbol[64][64];
    if (code == BOOK) { const int16_t *const index = pair_index(); for (int i = 0; i < 256; i++) for (int n = 0; n < 16; n++) { const int z = index[B.code[n][i] * 256 + B.code[n + 16][i]]; if (z < 0) return 0; symbol[i / 4][4 * n + i % 4] = z; } }
    else for (int i = 0; i < 256; i++) for (int n = 0; n < 16; n++) { const int a = B.code[n][i], b = B.code[n + 16][i]; symbol[i / 4][4 * n + i % 4] = (flip[n] ? 15 - a : a) + (flip[n + 16] ? 15 - b : b) * symbol_base(code); }
    return put_symbols(code, T, symbol, q + g * stream_bytes(code), gap, put_fields(code, f, side));
}
// The same for a trellis code. index: of outputs n = 0 .. 31 with TRELLIS4, of the pairs n, n + 16 with TRELLIS3; scale: FP16, one unit of the tables.
static uint8_t *encode_trellis(int code, const uint8_t (*index)[256], const uint16_t *scale, uint8_t *q, size_t gap, long g, uint8_t *side) {
    Fields f = {}; uint8_t symbol[64][64]; memcpy(f.d, scale, sizeof f.d); for (uint16_t d : f.d) if (d >> 15) return 0;
    for (int i = 0; i < 256; i++) for (int n = 0; n < 16; n++) { const int z = code == TRELLIS3 ? index[n][i] : index[n][i] | index[n + 16][i] << 4; if (z >> (code == TRELLIS3 ? 6 : 8)) return 0; symbol[i / 4][4 * n + i % 4] = z; }
    return put_symbols(code, Table(), symbol, q + g * stream_bytes(code), gap, put_fields(code, f, side));
}
// The number that a trellis code has for output n: `row` 0 for the index of the weight itself, 1 for the one before.
AI int trellis_number(int code, int row, int n, int symbol) { return code == TRELLIS3 ? TRELLIS_TABLES.three[row][n / 16][symbol] : TRELLIS_TABLES.four[row][n < 16 ? symbol & 15 : symbol >> 4]; }
// The other direction, for checks and experiments; plain C++, so that it does not share mistakes with the kernels.
static const uint8_t *decode(int code, const Table &T, const uint8_t *q, size_t gap, long g, const uint8_t *side, DoubleBlock &B) {
    uint8_t symbol[64][64]; Fields f; const uint8_t *end = side = get_fields(code, side, f); q += g * stream_bytes(code);
    if (code == PACKED || code == TRELLIS4) for (int r = 0; r < 64; r++) memcpy(symbol[r], q + (r % 16) * gap + 64 * (r / 16), 64);
    else if (four_rows(code)) for (int j = 0; j < 16; j++) for (int x = 0; x < 64; x++) {
        symbol[4 * j + 3][x] = 0;
        for (int i = 0; i < 3; i++) { const uint8_t z = q[(3 * (j % 4) + i) * gap + 64 * (j / 4) + x]; symbol[4 * j + i][x] = z & 63; symbol[4 * j + 3][x] |= z >> 6 << 2 * i; }
    } else {
        const uint8_t *l = side + LITERAL_BYTES;
        for (int s = 0; s < 8; s++) for (int i = 0; i < 8; i++) for (int x = 0; x < 64; x++) {
            int z = 0; if (i < 7) z = q[s * gap + 64 * i + x] & 127; else for (int j = 0; j < 7; j++) z |= (q[s * gap + 64 * j + x] >> 7) << j;
            symbol[16 * (i / 2) + 2 * s + i % 2][x] = z;
        }
        for (int r = 0; r < 64; r++) { for (int x = 0; x < 64; x++) { const int z = symbol[r][x]; symbol[r][x] = z < FREQUENT ? T.symbol[z] : l[z - FREQUENT]; } l += side[r / 2] >> 4 * (r % 2) & 15; }
        for (int i = 0; i < side[PATCHES]; i++, l += 3) symbol[(l[0] | l[1] << 8) / 64][l[0] % 64] = l[2];
        end = l;
    }
    for (int n = 0; n < 32; n++) {
        const float o = from_tables(code) ? -zero_of(code) : (f.flip[n] ? -15 : 0) + (f.flip[n] ? 1 : -1) * f.k[n] / 4096.f; B.scale[n] = f.d[n]; B.offset[n] = _cvtss_sh(o, 0);
        for (int i = 0; i < 256 && trellis(code); i++) B.code[n][i] = zero_of(code) + trellis_number(code, 0, n, symbol[i / 4][4 * (n % 16) + i % 4]) + (i < 4 ? 0 : trellis_number(code, 1, n, symbol[i / 4 - 1][4 * (n % 16) + i % 4]));
        for (int i = 0; i < 256 && !trellis(code); i++) { const int z = symbol[i / 4][4 * (n % 16) + i % 4], c = code == BOOK ? PAIR_VALUES[n < 16 ? z : 64 + z] : n < 16 ? z % symbol_base(code) : z / symbol_base(code); B.code[n][i] = f.flip[n] ? 15 - c : c; }
    }
    return end;
}
// The record after this one.
static const uint8_t *skip(int code, const uint8_t *record) {
    const uint8_t *p = record + side_bytes(code, record); if (code != TABLED) return p;
    int literals = 0; for (int i = 0; i < 32; i++) literals += (p[i] & 15) + (p[i] >> 4);
    return p + LITERAL_BYTES + literals + 3 * p[PATCHES];
}
