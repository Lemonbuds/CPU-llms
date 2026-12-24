// The sizes of Maple-Preview 20B-A1B and of its packed file, for convert.cpp and maple.cpp.
#pragma once
#include <cstddef>
#include <cstdint>
enum { LAYERS = 24, D = 2048, HEADS = 16, KV_HEADS = 4, HD = 128, EXPERTS = 256, CHOSEN = 8, FF = 512, VOCAB = 151936, WINDOW = 512 };
constexpr int lines_of(int in) { return (in / 4 + 4) / 5; }                       // lines of 64 bytes in a panel of 16 rows
constexpr size_t panel_bytes(int in) { return (size_t)lines_of(in) * 64; }
constexpr int pages(size_t n) { return (int)((n + 63) / 64 * 64); }
enum {
    GROUP_ROWS = 6 * HD, QKV_ROWS = KV_HEADS * GROUP_ROWS,                         // of one KV head: four query heads, a key head, a value head
    ATT_SCALES = pages((QKV_ROWS + D) * 2), ATTENTION = ATT_SCALES + (QKV_ROWS + D) / 16 * (int)panel_bytes(D),
    EXP_SCALES = pages((2 * FF + D) * 2), EXPERT = EXP_SCALES + 2 * FF / 16 * (int)panel_bytes(D) + D / 16 * (int)panel_bytes(FF),
};
constexpr size_t LAYER = (size_t)ATTENTION + (size_t)EXPERTS * EXPERT;
constexpr bool global_layer(int l) { return l % 4 == 3; }                         // every fourth layer sees the whole context and has no positions
