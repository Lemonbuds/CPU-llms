// Guesses that are copied from the text itself. Where its last words have stood before, the next one is often the one that followed there: when a program is
// changed, when a table goes on, when something is quoted. That costs no time, and unlike the drafter's chain it has no end.
#pragma once
#include "common.h"

struct Echo {
    enum { KEY = 4, LONG = 32, REACH = 64, KINDS = 5, SLOTS = 1 << 18 };          // words that must be the same for a start; a match that can be relied on; the longest one that is told apart; kinds of matches by their length
    struct Place { int at = -1, length = 0; };                                    // the next word is expected to be text[at], because so many words before it are the same
    std::vector<int> text, last; Place now; double right[KINDS] = {5, 7, 9, 19, 39}, tried[KINDS] = {10, 10, 10, 20, 40};      // how often a match of a kind went on, with a guess to start from
    static int kind(int length) { return length < 8 ? 0 : length < 16 ? 1 : length < LONG ? 2 : length < REACH ? 3 : 4; }
    double chance(const Place &p) const { return p.at < 0 ? 0 : right[kind(p.length)] / tried[kind(p.length)]; }
    int word(const Place &p) const { return p.at < 0 ? -1 : text[p.at]; }
    Place after(Place p, int word) const { if (p.at >= 0 && text[p.at] == word && p.at + 1 < (int)text.size()) return {p.at + 1, std::min(p.length + 1, (int)REACH)}; return {}; }
    int *slot() { uint32_t h = 0; for (int i = 1; i <= KEY; i++) h = (h ^ (uint32_t)text[text.size() - i]) * 0x9E3779B1u, h ^= h >> 15; return &last[h % SLOTS]; }
    void put(int word, bool own) {                                                // the next word of the text; own: written by the model
        if (own && now.at >= 0) { const int k = kind(now.length); tried[k]++, right[k] += text[now.at] == word; }
        now = after(now, word); text.push_back(word); const int n = text.size(); if (n < KEY) return; int *s = slot();
        if (now.at < 0 && *s > 0) { int l = 0; while (l < REACH && l < *s && text[*s - 1 - l] == text[n - 1 - l]) l++; if (l >= KEY) now = {*s, l}; } *s = n;
    }
    void cut(int n) { std::vector<int> old(text.begin(), text.begin() + std::min((size_t)n, text.size())); text.clear(), last.assign(SLOTS, 0), now = {}; for (int w : old) put(w, false); }      // back to the first n words
};
