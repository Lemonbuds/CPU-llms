// The number formats of the GGUF file, decoded one weight at a time after their description in ggml-common.h of TernaryNet's llama.cpp: for reference.py and
// for checking what convert.cpp wrote.   g++ -O3 -march=native -fopenmp -shared -fPIC -o plain.so plain.cpp
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

static float half(const uint8_t *p) { uint16_t h; memcpy(&h, p, 2); return _cvtsh_ss(h); }
static int trit(int b, int n) { static const int power[5] = {1, 3, 9, 27, 81}; return ((b * power[n]) & 255) * 3 >> 8; }

// type 63: 128 weights of three values in 28 bytes
static void three(const uint8_t *p, int *w, float *scale) {
    *scale = half(p); const uint8_t *qh = p + 2, *qs = p + 4;
    for (int c = 0; c < 4; c++) {
        int *q = w + 32 * c; const int x = qs[16 + 2 * c], y = qs[17 + 2 * c], s = qh[c >> 1], at = 2 * (c & 1);
        for (int i = 0; i < 5; i++) for (int k = 0; k < 4; k++) q[4 * i + k] = trit(qs[4 * c + k], i) - 1;
        for (int k = 0; k < 4; k++) q[20 + k] = trit(x, k) - 1, q[24 + k] = trit(y, k) - 1;
        q[28] = trit(x, 4) - 1, q[29] = trit(y, 4) - 1, q[30] = trit(s, at) - 1, q[31] = trit(s, at + 1) - 1;
    }
}
// type 64: 128 weights of five values in 40 bytes
static void five(const uint8_t *p, int *w, float *scale) {
    *scale = half(p + 38); uint64_t h = 0; for (int b = 0; b < 6; b++) h |= (uint64_t)p[32 + b] << 8 * b;
    const auto digits = [](int f, int n, int *q) { for (int i = 0; i < n; i++) { const int t = 5 * f; q[4 * i] = (t >> 8) - 2, f = t & 255; } };
    for (int c = 0; c < 4; c++) for (int j = 0; j < 4; j++) {
        const int a = p[8 * c + j], b = p[8 * c + 4 + j]; int *q = w + 32 * c + j; digits(a & 254, 3, q), digits(b & 254, 3, q + 12);
        digits(((a & 1) | (b & 1) << 1 | (int)(h >> (12 * c + 3 * j) & 7) << 2) << 3, 2, q + 24);
    }
}
// type 6: 32 weights of 5 bits in 22 bytes
static void bits5(const uint8_t *p, int *w, float *scale) {
    *scale = half(p); uint32_t h; memcpy(&h, p + 2, 4);
    for (int j = 0; j < 16; j++) w[j] = ((p[6 + j] & 15) | (h >> j & 1) << 4) - 16, w[j + 16] = (p[6 + j] >> 4 | (h >> (j + 16) & 1) << 4) - 16;
}
struct Kind { int weights, bytes; void (*decode)(const uint8_t *, int *, float *); };
static Kind kind(int type) { return type == 63 ? Kind{128, 28, three} : type == 64 ? Kind{128, 40, five} : Kind{32, 22, bits5}; }

extern "C" {
// n weights; whole: their whole numbers, scale: one for every block. Either may be missing.
void plain_parts(int type, const uint8_t *p, int64_t n, int8_t *whole, float *scale) {
    const Kind k = kind(type);
    #pragma omp parallel for
    for (int64_t b = 0; b < n / k.weights; b++) { int w[128]; float s; k.decode(p + b * k.bytes, w, &s); if (scale) scale[b] = s; if (whole) for (int i = 0; i < k.weights; i++) whole[b * k.weights + i] = w[i]; }
}
void plain_floats(int type, const uint8_t *p, int64_t n, float *out) {
    const Kind k = kind(type);
    #pragma omp parallel for
    for (int64_t b = 0; b < n / k.weights; b++) { int w[128]; float s; k.decode(p + b * k.bytes, w, &s); for (int i = 0; i < k.weights; i++) out[b * k.weights + i] = w[i] * s; }
}
}
