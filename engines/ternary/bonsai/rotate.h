// The rotation in front of Bonsai's matrices: signs, then the normalised Walsh-Hadamard transform of every TURN = 1024 numbers.
#pragma once
#include "../inkling/common.h"

AI void turn16(__m512 &a) {                                                       // the transform of 16 numbers
    __m512 s = _mm512_permute_ps(a, 0xB1); a = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xAAAA, s, a); s = _mm512_permute_ps(a, 0x4E); a = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xCCCC, s, a);
    s = _mm512_shuffle_f32x4(a, a, 0xB1); a = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xF0F0, s, a); s = _mm512_shuffle_f32x4(a, a, 0x4E); a = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xFF00, s, a);
}
AI void turn8(__m512 v[8]) { for (int s = 1; s < 8; s *= 2) for (int i = 0; i < 8; i += 2 * s) for (int j = i; j < i + s; j++) { const __m512 a = v[j], c = v[j + s]; v[j] = _mm512_add_ps(a, c), v[j + s] = _mm512_sub_ps(a, c); } }       // of 8 numbers, 16 times
// y = the transform of x times signs; back: the transform of x, then times signs.
static void rotate(const float *x, const float *signs, float *y, int n, bool back = false) {
    const __m512 k = _mm512_set1_ps(1 / 32.f); alignas(64) float z[TURN]; __m512 v[8];
    for (int b = 0; b < n; b += TURN, x += TURN, y += TURN, signs += TURN) {
        for (int g = 0; g < TURN; g += 128) { for (int i = 0; i < 8; i++) { v[i] = _mm512_mul_ps(_mm512_loadu_ps(x + g + 16 * i), k); if (!back) v[i] = _mm512_mul_ps(v[i], _mm512_loadu_ps(signs + g + 16 * i)); turn16(v[i]); } turn8(v); for (int i = 0; i < 8; i++) _mm512_store_ps(z + g + 16 * i, v[i]); }
        for (int i = 0; i < 128; i += 16) { for (int g = 0; g < 8; g++) v[g] = _mm512_load_ps(z + 128 * g + i); turn8(v); for (int g = 0; g < 8; g++) _mm512_storeu_ps(y + 128 * g + i, back ? _mm512_mul_ps(v[g], _mm512_loadu_ps(signs + 128 * g + i)) : v[g]); }
    }
}
