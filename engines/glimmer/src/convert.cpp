// Encoder for convert.py: one or several matrices with the same shape, their strips interleaved, in the layout of codes.h. Every double block is
// decoded again and compared.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include "codes.h"

struct Matrix { const uint8_t *packed; const uint16_t *scale, *offset; };         // [N][K/2] low nibble first, [N][K/256] FP16

// Strip s of the result is strip s / nmat of matrix s % nmat. gap: distance of the streams; side: where the records are, after a table of the
// place of every set's first record, counted from the start of the table. records_packed: what table and records take when the matrix is unpacked
// from TABLED to PACKED. Returns the bytes written, 0 on failure.
extern "C" size_t encode(const Matrix *mats, int nmat, long N, long K, int code, int threads, uint8_t *out, size_t cap, size_t *gap, size_t *side, size_t *records_packed) {
    const Table T = table(); const long strips = N / 16 * nmat, kb = K / 256, blocks = strips / 2 * kb, sets = (strips + SET - 1) / SET; if (strips % 2 || N % 16 || K % 256) return 0;
    const size_t g = stream_gap(code, blocks);
    *gap = g; *side = g * streams(code); if (*side > cap) return 0;
    for (int i = 0; i < streams(code); i++) memset(out + i * g + blocks * stream_bytes(code), 0, g - blocks * stream_bytes(code));
    std::vector<std::vector<uint8_t>> records(sets); std::atomic<long> next{0}, wrong{0}; std::atomic<size_t> sizes{0};
    const auto work = [&] {
        DoubleBlock B, C; std::vector<uint8_t> r(MOST_RECORD);
        for (long s; (s = next++) < sets;) {
            const long deep = (std::min<long>(strips - SET * s, SET)) / 2; long at = s * (SET / 2) * kb;
            for (long b = 0; b < kb; b++) for (long d = 0; d < deep; d++, at++) {
                for (int n = 0; n < 32; n++) {
                    const long strip = SET * s + 2 * d + n / 16, row = strip / nmat * 16 + n % 16; const Matrix &M = mats[strip % nmat]; const uint8_t *p = M.packed + row * (K / 2) + 128 * b;
                    B.scale[n] = M.scale[row * kb + b]; B.offset[n] = M.offset[row * kb + b]; for (int i = 0; i < 256; i++) B.code[n][i] = p[i / 2] >> 4 * (i % 2) & 15;
                    if (code == COARSE) round_to_3_bits(B, n);
                }
                const uint8_t *e = encode(code, T, B, out, g, at, r.data()); if (!e) { wrong++; continue; }
                wrong += decode(code, T, out, g, at, r.data(), C) != e || memcmp(&B, &C, sizeof B); records[s].insert(records[s].end(), r.data(), (uint8_t *)e); sizes += side_bytes(code, r.data());
            }
        }
    };
    std::vector<std::thread> t; for (int i = 0; i < threads; i++) t.emplace_back(work);
    for (auto &x : t) x.join();
    if (wrong) { fprintf(stderr, "%ld double blocks cannot be stored exactly\n", wrong.load()); return 0; }
    uint8_t *p = out + *side; size_t l = 4 * sets;
    for (long s = 0; s < sets; s++) {
        if (*side + l + records[s].size() + TAIL > cap) return 0;
        const uint32_t v = l; memcpy(p + 4 * s, &v, 4);
        memcpy(p + l, records[s].data(), records[s].size()); l += records[s].size();
    }
    *records_packed = 4 * sets + sizes + TAIL; memset(p + l, 0, TAIL); return *side + l + TAIL;
}
// The other direction: weights as floats, out[N][K].
extern "C" void weights(const uint8_t *q, int code, long N, long K, size_t gap, size_t side, float *out) {
    const Table T = table(); const long strips = N / 16, kb = K / 256; const uint8_t *r = q + side + 4 * ((strips + SET - 1) / SET); DoubleBlock B; long at = 0;
    for (long s = 0; s < strips; s += SET) for (long b = 0; b < kb; b++) for (long d = 0; d < std::min<long>(strips - s, SET) / 2; d++) {
        r = decode(code, T, q, gap, at++, r, B);
        for (int n = 0; n < 32; n++) { const float k = _cvtsh_ss(B.scale[n]), o = _cvtsh_ss(B.offset[n]); float *x = out + (16 * (s + 2 * d) + n) * K + 256 * b; for (int i = 0; i < 256; i++) x[i] = (B.code[n][i] + o) * k; }
    }
}
// For the table of frequent symbols: adds up how often each symbol occurs in every `step`th set.
extern "C" void count(const Matrix *mats, int nmat, long N, long K, long step, long *h) {
    const long strips = N / 16 * nmat, kb = K / 256; uint8_t c[32][256];
    for (long s = 0; s + 1 < strips; s += 2 * step) for (long b = 0; b < kb; b++) {
        bool f[32]; for (int n = 0; n < 32; n++) { const long strip = s + n / 16; const uint8_t *p = mats[strip % nmat].packed + (strip / nmat * 16 + n % 16) * (K / 2) + 128 * b; for (int i = 0; i < 256; i++) c[n][i] = p[i / 2] >> 4 * (i % 2) & 15; f[n] = flips(c[n]); }
        for (int n = 0; n < 16; n++) for (int i = 0; i < 256; i++) h[(f[n] ? 15 - c[n][i] : c[n][i]) | (f[n + 16] ? 15 - c[n + 16][i] : c[n + 16][i]) << 4]++;
    }
}
// Indices that a rounding has chosen, to BOOK or a trellis code. BOOK and TRELLIS3: index[K / 256][N / 2][256], where pair 16 * d + n is outputs n and n + 16 of double block d,
// and scale[K / 256][N / 2][2] (FP16, of one unit of the tables). TRELLIS4: index[K / 256][N][256], scale[K / 256][N]. Returns as encode does.
extern "C" size_t encode_indices(const uint8_t *index, const uint16_t *scale, long N, long K, int code, int threads, uint8_t *out, size_t cap, size_t *gap, size_t *side, size_t *records_packed) {
    const Table T = table(); const long strips = N / 16, kb = K / 256, blocks = strips / 2 * kb, sets = (strips + SET - 1) / SET, rows = code == TRELLIS4 ? 32 : 16; if (N % 32 || K % 256 || !from_tables(code)) return 0;
    const size_t g = stream_gap(code, blocks); *gap = g; *side = g * streams(code); if (*side > cap) return 0;
    for (int i = 0; i < streams(code); i++) memset(out + i * g + blocks * stream_bytes(code), 0, g - blocks * stream_bytes(code));
    std::vector<std::vector<uint8_t>> records(sets); std::atomic<long> next{0}, wrong{0};
    const auto work = [&] {
        DoubleBlock B, C; std::vector<uint8_t> r(MOST_RECORD);
        for (long s; (s = next++) < sets;) {
            const long deep = (std::min<long>(strips - SET * s, SET)) / 2; long at = s * (SET / 2) * kb;
            for (long b = 0; b < kb; b++) for (long d = 0; d < deep; d++, at++) {
                const long row = b * (N / 32) + SET / 2 * s + d; const uint8_t (*const z)[256] = (const uint8_t (*)[256])(index + row * rows * 256); const uint16_t *const k = scale + row * 32;
                for (int n = 0; n < 32; n++) {                                    // what the weights are, for BOOK also the way to its symbols
                    const uint8_t *const own = z[code == TRELLIS4 ? n : n % 16]; B.scale[n] = code == TRELLIS4 ? k[n] : k[2 * (n % 16) + n / 16]; B.offset[n] = _cvtss_sh(-zero_of(code), 0);
                    const auto number = [&](int which, int i) { return trellis_number(code, which, n, code == TRELLIS4 && n > 15 ? own[i] << 4 : own[i]); };
                    for (int i = 0; i < 256; i++) B.code[n][i] = code == BOOK ? PAIR_VALUES[n / 16 * 64 + own[i]] : zero_of(code) + number(0, i) + (i < 4 ? 0 : number(1, i - 4));
                }
                const uint8_t *e = code == BOOK ? encode(code, T, B, out, g, at, r.data()) : encode_trellis(code, z, B.scale, out, g, at, r.data()); if (!e) { wrong++; continue; }
                wrong += decode(code, T, out, g, at, r.data(), C) != e || memcmp(&B, &C, sizeof B); records[s].insert(records[s].end(), r.data(), (uint8_t *)e);
            }
        }
    };
    std::vector<std::thread> t; for (int i = 0; i < threads; i++) t.emplace_back(work);
    for (auto &x : t) x.join();
    if (wrong) { fprintf(stderr, "%ld double blocks cannot be stored exactly\n", wrong.load()); return 0; }
    uint8_t *p = out + *side; size_t l = 4 * sets;
    for (long s = 0; s < sets; s++) { if (*side + l + records[s].size() + TAIL > cap) return 0; const uint32_t v = l; memcpy(p + 4 * s, &v, 4); memcpy(p + l, records[s].data(), records[s].size()); l += records[s].size(); }
    memset(p + l, 0, TAIL); *records_packed = l + TAIL; return *side + l + TAIL;
}
