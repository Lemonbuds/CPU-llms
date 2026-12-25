// The words that are worth an exact score. The drafter only needs its best few words of every level, and a small matrix finds them: all words, but in the
// 832 directions that carry most of the scores' energy, 8 bits a number for the first two blocks of 64 directions and 4 bits for the other eleven.
// make_draft_head.py writes the file `draft_head.bin` and describes it. Tiles are set up as everywhere: 16 rows of 64 bytes.
#pragma once
#include <algorithm>
#include <cstdint>
#include "tiles.h"

namespace words {
enum { R = 832, N = R / 64, WIDE = 2, WORDS = 64, SET = 30976, PANELS = R / 16, IN = 6656, LEVELS = 16, MAGIC = 0x31444844, PAGE = 4096 };
#define WORDS_BAR asm volatile("" ::: "memory")                                      // GCC moves vector code across tile instructions
struct Head {
    const uint16_t *states = 0; const uint8_t *sets = 0; int n = 0;                // n: sets of 64 words
    static size_t bytes(int vocabulary) { return PAGE + (size_t)PANELS * IN * 32 + (size_t)(vocabulary / WORDS) * SET; }
    bool open(const uint8_t *file, int vocabulary) {
        const int *h = (const int *)file; if (h[0] != MAGIC || h[1] != vocabulary || h[2] != IN || h[3] != R || h[4] != WIDE) return false;
        states = (const uint16_t *)(file + PAGE); sets = file + PAGE + (size_t)PANELS * IN * 32; n = vocabulary / WORDS; return true;
    }
};
// Columns [16 from, 16 to) of y, [LEVELS][R]: the states x, [LEVELS][IN] in BF16, in the directions.
static void project(const Head &h, const uint16_t *x, float *y, int from, int to) {
    for (int p = from; p < to; p += 4) {
        const int n = std::min(4, to - p); _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int i = 0; i < IN / 32; i++) {
            const uint16_t *s = h.states + (size_t)p * IN * 16 + i * 512; enum { NEXT = IN * 16 }; _tile_loadd(4, x + 32 * i, IN * 2);
            for (int j = 0; j < n; j++) for (int l = 0; l < 1024; l += 64) _mm_prefetch((const char *)(s + (size_t)j * NEXT) + 3072 + l, _MM_HINT_T0);
            _tile_loadd(5, s, 64); _tile_dpbf16ps(0, 4, 5); if (n > 1) { _tile_loadd(6, s + NEXT, 64); _tile_dpbf16ps(1, 4, 6); }
            TILE_FREE(5); TILE_FREE(6);
            if (n > 2) { _tile_loadd(7, s + 2 * NEXT, 64); _tile_dpbf16ps(2, 4, 7); TILE_FREE(7); } if (n > 3) { _tile_loadd(5, s + 3 * NEXT, 64); _tile_dpbf16ps(3, 4, 5); TILE_FREE(5); }
            TILE_FREE(4);
        }
        _tile_stored(0, y + 16 * p, R * 4); if (n > 1) _tile_stored(1, y + 16 * p + 16, R * 4); if (n > 2) _tile_stored(2, y + 16 * p + 32, R * 4); if (n > 3) _tile_stored(3, y + 16 * p + 48, R * 4);
    }
    WORDS_BAR;
}
// One level in 8 bits, for scores(): q is [N][LEVELS][64]. The scale is left out: it does not change the order of the words of a level.
static void codes(const float *y, int8_t *q, int level) {
    __m512 top = _mm512_setzero_ps(); for (int i = 0; i < R; i += 16) top = _mm512_max_ps(top, _mm512_abs_ps(_mm512_loadu_ps(y + i)));
    const float most = _mm512_reduce_max_ps(top); const __m512 k = _mm512_set1_ps(most > 0 ? 127 / most : 0);
    for (int i = 0; i < R; i += 16) _mm_storeu_si128((__m128i *)(q + i / 64 * LEVELS * 64 + level * 64 + i % 64), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(y + i), k))));
}
// The scores of the 64 words of a set, y: [LEVELS][WORDS].
static inline void scores(const Head &h, const int8_t *q, int set, float *y) {
    const uint8_t *s = h.sets + (size_t)set * SET; alignas(64) int8_t open[2][4][1024]; alignas(64) int32_t x[LEVELS][WORDS]; const __m512i low = _mm512_set1_epi8(15), zero = _mm512_set1_epi8(8);
    const auto unpack = [&](const uint8_t *from, int8_t (*to)[1024]) {
        for (int i = 0; i < 2048; i += 64) {
            _mm_prefetch((const char *)from + i + 6144, _MM_HINT_T1); const __m512i a = _mm512_load_si512(from + i);
            _mm512_store_si512(to[0] + 2 * i, _mm512_sub_epi8(_mm512_and_si512(a, low), zero)); _mm512_store_si512(to[0] + 2 * i + 64, _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(a, 4), low), zero));
        }
    };
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3); const uint8_t *slim = s + WIDE * 4096; unpack(slim, open[0]);
    for (int b = 0; b < N; b++) {
        const int8_t *t = b < WIDE ? (const int8_t *)s + b * 4096 : open[(b - WIDE) & 1][0]; _tile_loadd(4, q + b * LEVELS * 64, 64);
        if (b < WIDE) for (int i = 0; i < 4096; i += 64) _mm_prefetch((const char *)s + b * 4096 + i + 6144, _MM_HINT_T1); else if (b + 1 < N) unpack(slim + (b - WIDE + 1) * 2048, open[(b - WIDE + 1) & 1]);
        WORDS_BAR; _tile_loadd(5, t, 64); _tile_dpbssd(0, 4, 5); TILE_FREE(5); _tile_loadd(6, t + 1024, 64); _tile_dpbssd(1, 4, 6); TILE_FREE(6);
        _tile_loadd(7, t + 2048, 64); _tile_dpbssd(2, 4, 7); TILE_FREE(7); _tile_loadd(5, t + 3072, 64); _tile_dpbssd(3, 4, 5); TILE_FREE(5); TILE_FREE(4);
    }
    _tile_stored(0, x[0], WORDS * 4); _tile_stored(1, x[0] + 16, WORDS * 4); _tile_stored(2, x[0] + 32, WORDS * 4); _tile_stored(3, x[0] + 48, WORDS * 4); WORDS_BAR; const float *scale = (const float *)(s + SET - 256);
    for (int m = 0; m < LEVELS; m++) for (int i = 0; i < WORDS; i += 16) _mm512_storeu_ps(y + m * WORDS + i, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(x[m] + i)), _mm512_load_ps(scale + i)));
}
}
