// How matrices with few bits a weight lie in memory, for any model.
#pragma once
#include <stddef.h>
#include <stdint.h>

// Panels of 16 rows with one scale for every 32 weights. For every 64 inputs: a line with the scales of both halves, FP16 [2][16]; then for each half its 8
// vectors of 16 rows x 4 inputs. FIVE: 5 bits, value + 16: four lines with the lower four bits of two vectors each, a fifth line whose bit v is the upper bit
// of vector v. FOUR: 4 bits, value + 8: only those first four lines. BYTE: 8 bits, value + 128.
enum { FOUR = 9 * 64, FIVE = 11 * 64, BYTE = 17 * 64 };

// Weights of three or five values: one scale for every 128 weights. First all scales of a panel, FP16 [in / 128][rows], then the weights, 4 inputs at a time.
// THREE: panels of 80 rows, a line for 4 inputs (trits.h; the five weights of a byte belong to rows 16 apart), value + 1.
// QUINT: panels of 48 rows, seven bits for three weights, value + 2. Seven lines hold 8 x 4 inputs: codes 0 to 6 are the lower bits of the lines, code 7 is
// made of their top bits, the lowest from the first line.
// TRIPLE: the same weights as THREE for triple.h, where 7% more memory saves 40% of the work of a pass of four positions. Panels of 128 rows, 8 bands of 16,
// and everything for 128 inputs in 59 lines: 4 with the scales, FP16 [8][16], then for every 12 inputs (11 times, the last has 8) a line of signs, bit b of a
// byte for band b, and 4 lines with codes of 4 bits, two bands in each, the even one in the lower half of the bytes. Byte 4 r + j: row r, inputs 3 j to 3 j + 2.
enum { THREE = 3, TRIPLE = 4, QUINT = 5 };
enum { TRIPLE_LINES = 59, TRIPLE_STEPS = 11 };
static const signed char TRIPLES[16][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {1, -1, 0}, {1, 0, 1}, {1, 0, -1}, {0, 1, 1}, {0, 1, -1}, {1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {1, -1, -1}, {-1, 0, 0}, {-1, -1, -1}};       // the weights of a code, before the sign. The file has codes up to 13; the last two are other names for 1 and 10 (triple.h)
static inline int rows_of(int kind) { return kind == THREE ? 80 : kind == TRIPLE ? 128 : 48; }
static inline int panels_of(int kind, int rows) { return (rows + rows_of(kind) - 1) / rows_of(kind); }
static inline size_t scales_of(int kind, int in) { return kind == TRIPLE ? 0 : (in / 128 * rows_of(kind) * 2 + 63) / 64 * 64; }       // those in front of a panel
static inline size_t panel_of(int kind, int in) { return scales_of(kind, in) + (size_t)in / 128 * (kind == THREE ? 32 : kind == TRIPLE ? TRIPLE_LINES : 28) * 64; }
static inline size_t matrix_of(int kind, int rows, int in) { return panels_of(kind, rows) * panel_of(kind, in); }

// A code of QUINT: digits a, b, c of 0 to 4. The lower bit says whether c is odd, except where c is 4.
static inline int quint_code(int a, int b, int c) { const int ab = a + 5 * b; return c < 4 ? 2 * (ab + 25 * (c >> 1)) + (c & 1) : 100 + ab; }
