// Inkling 2 Mini as inkling.cpp wants it: sizes, and where convert.cpp puts the weights.
#pragma once
#include "kinds.h"

enum { NMAX = 1024, FEW = 16,                                                       // positions of a pass; up to FEW it is one that writes, more read a text
       LAYERS = 24, START = 6, END = 18, PASSES = 3, VISITS = 48, SECTION = 6,     // layers START to END - 1 run PASSES times: 48 visits. A new stream of states starts at every sixth layer
       D = 2304, HEADS = 24, KVS = 8, EACH = 3, HD = 128, REL = 16, WINDOW = 1024, EXPERTS = 128, CHOSEN = 8, FF = 1152, CTRL = 64, VOCAB = 201024, WORDS = 200058,
       WIDTH = 6912, FEATURES = 4, MASK = 200056 };                                // of the drafter: its feed-forward part, the states it gets for a token, the token of an unknown word
constexpr float CAP = 30; constexpr double THETA = 10000;                         // scores of words stay between -CAP and CAP; the drafter's rotations
static inline bool global_layer(int l) { return l % 6 == 5; }
static inline bool looped(int l) { return l >= START && l < END; }

// One layer in the file: the attention, by pairs of key heads (four pairs, one for each thread), then the output of the attention, the controls of a looped
// layer, the router in BF16 [8 panels][D / 2][16][2], the experts.
enum { PAIRS = 4, PAIR_PANELS = 48 + 48 + 16 + 16, SIDE_PANELS = 7 };              // panels of a pair: queries, gates, keys, values; and the weights of the distances with the sinks in a last panel
struct Layout {
    size_t attention, side, out, control[4], router, experts, expert, second, size; int up, down;      // control: q, k, v, experts; second: where in an expert the second matrix starts
    Layout(int l, int up, int down) : up(up), down(down) {
        size_t at = 0; const auto take = [&](size_t n) { const size_t a = at; at += (n + 63) / 64 * 64; return a; };
        attention = take((size_t)PAIRS * PAIR_PANELS * D / 64 * FIVE); side = take((size_t)PAIRS * SIDE_PANELS * D / 64 * BYTE); out = take((size_t)D / 16 * (HEADS * HD / 64) * FIVE);
        for (size_t &c : control) c = looped(l) ? take((size_t)CTRL / 16 * (2 * D / 64) * BYTE + 2 * (size_t)D / 16 * BYTE) : 0;
        router = take((size_t)EXPERTS * D * 2); second = matrix_of(up, 2 * FF, D); expert = second + matrix_of(down, D, FF); experts = take(expert * EXPERTS); size = at;
    }
};
