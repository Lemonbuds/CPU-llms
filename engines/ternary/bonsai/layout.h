// Ternary Bonsai 2.5 27B as bonsai.cpp wants it: sizes, and where convert.cpp puts the weights.
#pragma once
#include "../inkling/kinds.h"

#ifndef MODEL_LAYERS                                                              // fewer for a quick test (../checks/machine.cpp)
#define MODEL_LAYERS 64
#endif
enum { NMAX = 512, FEW = 16,                                                        // positions of a pass; up to FEW it is one that writes, more read a text
       LAYERS = MODEL_LAYERS, D = 5120, FF = 17408, INNER = 6144, WORDS = 248320, VOCAB = WORDS, TURN = 1024,       // INNER: what goes into the output matrix of either kind of attention; TURN: numbers that are rotated together
       HEADS = 24, KVS = 4, EACH = 6, HD = 256, ROPED = 32, WINDOW = 1024,          // every fourth layer: attention; ROPED: pairs of numbers of a head that are turned; WINDOW: slots that are always computed exactly
       KEYS = 16, VALUES = 48, SIZE = 128, MIXED = 2 * KEYS * SIZE + INNER };       // the others: DeltaNet, 48 states of 128 x 128, three for each key; MIXED: channels of the convolution
static inline bool attends(int l) { return l % 4 == 3; }

// A layer in the file, matrices of three values (TRIPLE of kinds.h). in: queries, keys, values and gates of either kind; out; open: gate and up of the feed-forward
// part; down; rate: alpha and beta of the DeltaNet in BF16 [6 panels][D / 2][16][2]
struct Layout {
    size_t in, out, open, down, rate, size; int panels;
    Layout(int l) {
        size_t at = 0; const auto take = [&](size_t n) { const size_t a = at; at += (n + 63) / 64 * 64; return a; }; const int rows = attends(l) ? 2 * INNER + 2 * KVS * HD : MIXED + INNER; panels = panels_of(TRIPLE, rows);
        in = take(matrix_of(TRIPLE, rows, D)); out = take(matrix_of(TRIPLE, D, INNER)); open = take(matrix_of(TRIPLE, 2 * FF, D)); down = take(matrix_of(TRIPLE, D, FF)); rate = attends(l) ? 0 : take((size_t)2 * VALUES * D * 2); size = at;
    }
};
