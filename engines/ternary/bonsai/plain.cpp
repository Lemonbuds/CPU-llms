// The number format of Bonsai's GGUF file (PTQ1_0, type 143) decoded one weight at a time, and the recurrence of its DeltaNet layers written as it is defined:
// for reference.py and for checking what convert.cpp wrote.   g++ -O3 -march=native -fopenmp -shared -fPIC -o plain.so plain.cpp
#include <cmath>
#include <stdint.h>
#include <string.h>
#include <vector>

// 128 weights of three values in 28 bytes: five weights in each of 16 and of 8 bytes, four in each of the next two, then the scale in FP16
static void three(const uint8_t *p, int *w, float *scale) {
    static const int power[5] = {1, 3, 9, 27, 81}; const auto digit = [](int b, int n) { return ((b * power[n]) & 255) * 3 >> 8; }; _Float16 h; memcpy(&h, p + 26, 2); *scale = h;
    for (int n = 0; n < 5; n++) for (int i = 0; i < 16; i++) w[16 * n + i] = digit(p[i], n) - 1;
    for (int n = 0; n < 5; n++) for (int i = 0; i < 8; i++) w[80 + 8 * n + i] = digit(p[16 + i], n) - 1;
    for (int n = 0; n < 4; n++) for (int i = 0; i < 2; i++) w[120 + 2 * n + i] = digit(p[24 + i], n) - 1;
}

extern "C" {
// n weights; whole: their whole numbers, scale: one for every 128. Either may be missing.
void plain_parts(const uint8_t *p, int64_t n, int8_t *whole, float *scale) {
    #pragma omp parallel for
    for (int64_t b = 0; b < n / 128; b++) { int w[128]; float s; three(p + b * 28, w, &s); if (scale) scale[b] = s; if (whole) for (int i = 0; i < 128; i++) whole[b * 128 + i] = w[i]; }
}
void plain_floats(const uint8_t *p, int64_t n, float *out) {
    #pragma omp parallel for
    for (int64_t b = 0; b < n / 128; b++) { int w[128]; float s; three(p + b * 28, w, &s); for (int i = 0; i < 128; i++) out[b * 128 + i] = w[i] * s; }
}
// q, k [n][16][128] of length one, v [n][48][128], decay and beta [n][48]; value head h belongs to key head h % 16. out [n][48][128]
void plain_delta(int n, const float *q, const float *k, const float *v, const float *decay, const float *beta, float *out) {
    #pragma omp parallel for
    for (int h = 0; h < 48; h++) {
        std::vector<float> s(128 * 128, 0.f), seen(128);
        for (int t = 0; t < n; t++) {
            const float *a = q + (size_t)(t * 16 + h % 16) * 128, *b = k + (size_t)(t * 16 + h % 16) * 128, *x = v + (size_t)(t * 48 + h) * 128, c = decay[t * 48 + h], g = beta[t * 48 + h]; float *y = out + (size_t)(t * 48 + h) * 128;
            for (float &z : s) z *= c;
            for (int j = 0; j < 128; j++) seen[j] = 0, y[j] = 0;
            for (int i = 0; i < 128; i++) for (int j = 0; j < 128; j++) seen[j] += s[i * 128 + j] * b[i];
            for (int i = 0; i < 128; i++) for (int j = 0; j < 128; j++) s[i * 128 + j] += b[i] * ((x[j] - seen[j]) * g);
            for (int i = 0; i < 128; i++) for (int j = 0; j < 128; j++) y[j] += s[i * 128 + j] * a[i];
            for (int j = 0; j < 128; j++) y[j] /= std::sqrt(128.f);
        }
    }
}
}
