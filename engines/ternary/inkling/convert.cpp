// Packs the matrices of T-Inkling2-Mini for inkling.cpp; called by convert.py. The values stay exactly those of the GGUF file, except that matrices which the
// file has in BF16 or FP32 and that are packed as BYTE are rounded to 8 bits, with a scale for every 32 weights.
//   g++ -O3 -march=native -fopenmp -shared -fPIC -o convert.so convert.cpp
#include "layout.h"
#include "plain.cpp"
#include "../src/trits.h"
#include <cmath>
#include <vector>

static uint16_t to_half(float x) { return _cvtss_sh(x, 0); }
static void put_panel(const int8_t *w, const uint16_t *scale, int in, int kind, uint8_t *out) {             // w: [16][in], scale: [16][in / 32]
    for (int u = 0; u < in / 64; u++, out += kind) {
        for (int h = 0; h < 2; h++) for (int r = 0; r < 16; r++) memcpy(out + 32 * h + 2 * r, scale + r * (in / 32) + 2 * u + h, 2);
        for (int h = 0; h < 2; h++) {
            uint8_t v[8][64]; for (int k = 0; k < 8; k++) for (int r = 0; r < 16; r++) for (int j = 0; j < 4; j++) v[k][4 * r + j] = w[r * in + 64 * u + 32 * h + 4 * k + j] + (kind == FIVE ? 16 : 128);
            uint8_t *to = out + 64 + h * (kind / 64 - 1) / 2 * 64;
            if (kind == BYTE) memcpy(to, v, 512);
            else for (int b = 0; b < 64; b++) { to[256 + b] = 0; for (int k = 0; k < 8; k++) { if (k % 2) to[k / 2 * 64 + b] |= v[k][b] << 4; else to[k / 2 * 64 + b] = v[k][b] & 15; to[256 + b] |= v[k][b] >> 4 << k; } }
        }
    }
}
extern "C" {
size_t pack_sizes(int l, int up, int down, size_t *s) { const Layout L(l, up, down); const size_t a[] = {L.attention, L.side, L.out, L.control[0], L.control[1], L.control[2], L.control[3], L.router, L.experts, L.expert, L.second}; memcpy(s, a, sizeof a); return L.size; }
// rows order[0 .. 16 panels) of a matrix in 5 bits; -1: a row of zeros
void pack_five(const uint8_t *p, int in, const int *order, int panels, uint8_t *out) {
    #pragma omp parallel for
    for (int q = 0; q < panels; q++) {
        std::vector<int8_t> w((size_t)16 * in); std::vector<uint16_t> s(16 * in / 32);
        for (int r = 0; r < 16; r++) { const int from = order[16 * q + r]; if (from < 0) continue; for (int b = 0; b < in / 32; b++) { const uint8_t *x = p + ((size_t)from * in / 32 + b) * 22; int v[32]; float f; bits5(x, v, &f); memcpy(&s[r * in / 32 + b], x, 2); for (int i = 0; i < 32; i++) w[(size_t)r * in + 32 * b + i] = v[i]; } }
        put_panel(w.data(), s.data(), in, FIVE, out + (size_t)q * in / 64 * FIVE);
    }
}
void pack_byte(const float *p, int in, const int *order, int panels, uint8_t *out) {
    #pragma omp parallel for
    for (int q = 0; q < panels; q++) {
        std::vector<int8_t> w((size_t)16 * in); std::vector<uint16_t> s(16 * in / 32);
        for (int r = 0; r < 16; r++) { const int from = order[16 * q + r]; if (from < 0) continue; for (int b = 0; b < in / 32; b++) {
            const float *x = p + (size_t)from * in + 32 * b; float top = 0; for (int i = 0; i < 32; i++) top = fmaxf(top, fabsf(x[i])); const uint16_t h = to_half(top / 127 * 1.0005f); const float f = _cvtsh_ss(h); s[r * in / 32 + b] = h;
            for (int i = 0; i < 32; i++) w[(size_t)r * in + 32 * b + i] = f > 0 ? (int)lrintf(fmaxf(-127, fminf(127, x[i] / f))) : 0;
        } }
        put_panel(w.data(), s.data(), in, BYTE, out + (size_t)q * in / 64 * BYTE);
    }
}
// A matrix in FP32, rounded to whole numbers from `low` to `high` (at most -16 to 15) and kept in 5 bits: of some scales for every `group` weights (32, 64 or
// 128) the one with the smallest squared error.
void pack_round(const float *p, int in, const int *order, int panels, int low_, int high_, int group, uint8_t *out) {
    #pragma omp parallel for
    for (int q = 0; q < panels; q++) {
        std::vector<int8_t> w((size_t)16 * in); std::vector<uint16_t> s(16 * in / 32); const __m512 low = _mm512_set1_ps(low_), high = _mm512_set1_ps(high_); const int V = group / 16;
        for (int r = 0; r < 16; r++) { const int from = order[16 * q + r]; if (from < 0) continue; for (int b = 0; b < in; b += group) {
            const float *x = p + (size_t)from * in + b; __m512 v[8], m = _mm512_setzero_ps(); for (int i = 0; i < V; i++) v[i] = _mm512_loadu_ps(x + 16 * i), m = _mm512_max_ps(m, _mm512_abs_ps(v[i])); const float top = _mm512_reduce_max_ps(m); if (!(top > 0)) continue; float best = -1, scale = 0;
            const auto whole = [&](__m512 y, float f) { return _mm512_min_ps(_mm512_max_ps(_mm512_roundscale_ps(_mm512_mul_ps(y, _mm512_set1_ps(1 / f)), 8), low), high); };
            const auto test = [&](float f) { __m512 xy = _mm512_setzero_ps(), yy = xy; for (int i = 0; i < V; i++) { const __m512 a = whole(v[i], f); xy = _mm512_fmadd_ps(a, v[i], xy), yy = _mm512_fmadd_ps(a, a, yy); } const float c = _mm512_reduce_add_ps(xy), d = _mm512_reduce_add_ps(yy); if (d > 0 && c * c / d > best) best = c * c / d, scale = c / d; };
            for (int k = 0; k < 16; k++) test(top / (-low_ * (.6f + .06f * k))), test(-top / (-low_ * (.6f + .06f * k))); for (int k = 0; k < 2; k++) test(scale);
            const uint16_t h = to_half(scale); const float f = _cvtsh_ss(h); for (int i = 0; i < group / 32; i++) s[r * in / 32 + b / 32 + i] = h; if (f == 0) continue; alignas(64) float y[128]; for (int i = 0; i < V; i++) _mm512_store_ps(y + 16 * i, whole(v[i], f)); for (int i = 0; i < group; i++) w[(size_t)r * in + b + i] = (int)y[i];
        } }
        put_panel(w.data(), s.data(), in, FIVE, out + (size_t)q * in / 64 * FIVE);
    }
}
void pack_router(const float *p, uint16_t *out) { for (int e = 0; e < EXPERTS; e++) for (int i = 0; i < D; i++) { uint32_t u; memcpy(&u, p + e * D + i, 4); out[(size_t)e / 16 * 16 * D + i / 2 * 32 + e % 16 * 2 + i % 2] = (u + 0x7FFF + (u >> 16 & 1)) >> 16; } }
// one matrix of an expert, [rows][in], of type 63 or 64
void pack_expert(int type, const uint8_t *p, int rows, int in, uint8_t *out) {
    const int kind = type == 63 ? THREE : QUINT, R = rows_of(kind), G = in / 128, bytes = type == 63 ? 28 : 40; const size_t step = panel_of(kind, in), head = scales_of(kind, in); static const trits::Tables tables;
    for (int q = 0; q < panels_of(kind, rows); q++) {
        uint8_t *const to = out + q * step; memset(to, 0, step); std::vector<int> w((size_t)R * in, 0); uint16_t *scale = (uint16_t *)to;
        for (int r = 0; r < R && q * R + r < rows; r++) for (int g = 0; g < G; g++) { float f; const uint8_t *x = p + ((size_t)(q * R + r) * G + g) * bytes; if (type == 63) three(x, &w[(size_t)r * in + 128 * g], &f), memcpy(scale + g * R + r, x, 2); else five(x, &w[(size_t)r * in + 128 * g], &f), memcpy(scale + g * R + r, x + 38, 2); }
        const auto at = [&](int band, int quad, int b) { return w[(size_t)(16 * band + b / 4) * in + 4 * quad + b % 4]; };                                                                      // byte b of the vector of 16 rows x 4 inputs
        if (kind == THREE) { for (int k = 0; k < in / 4; k++) for (int b = 0; b < 64; b++) { int c = 0; for (int d = 4; d >= 0; d--) c = 3 * c + at(d, k, b) + 1; to[head + (size_t)k * 64 + b] = tables.code[c]; } continue; }
        for (int k = 0; k < in / 4; k++) for (int b = 0; b < 64; b++) {
            const int c = quint_code(at(0, k, b) + 2, at(1, k, b) + 2, at(2, k, b) + 2); uint8_t *block = to + head + (size_t)(k / 8) * 448 + b;
            if (k % 8 < 7) block[k % 8 * 64] |= c; else for (int i = 0; i < 7; i++) block[i * 64] |= (c >> i & 1) << 7;
        }
    }
}
}
