// Drawing words. Every word gets a random number with the standard Gumbel distribution, which depends on the seed, the place in the text and the word alone,
// and the word with the highest sum of logit / temperature and number is taken: that draws each word with exactly its probability. Because the numbers do not
// depend on how the text was cut into passes, drafts cannot change a reply, and the drafter can know them in advance.
#pragma once
#include "common.h"

AI __m512 log512(__m512 x) {                                                      // relative error below 2e-7, also near 1; log(0) = -infinity
    __m512 m = _mm512_getmant_ps(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero), e = _mm512_getexp_ps(x); const __mmask16 k = _mm512_cmp_ps_mask(m, _mm512_set1_ps(1.41421356f), _CMP_GT_OQ); m = _mm512_mask_mul_ps(m, k, m, _mm512_set1_ps(.5f)); e = _mm512_mask_add_ps(e, k, e, _mm512_set1_ps(1));
    const __m512 r = _mm512_sub_ps(m, _mm512_set1_ps(1)), z = _mm512_mul_ps(r, r); __m512 p = _mm512_set1_ps(7.0376836292e-2f);
    for (float c : {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    p = _mm512_fmadd_ps(_mm512_mul_ps(p, z), r, _mm512_mul_ps(e, _mm512_set1_ps(-2.12194440e-4f))); return _mm512_fmadd_ps(e, _mm512_set1_ps(0.693359375f), _mm512_add_ps(r, _mm512_fnmadd_ps(z, _mm512_set1_ps(.5f), p)));
}
AI __m512 softplus512(__m512 x) {                                                 // log(1 + e^x)
    const __m512 one = _mm512_set1_ps(1), e = exp512(_mm512_min_ps(x, _mm512_sub_ps(_mm512_setzero_ps(), x))), w = _mm512_add_ps(one, e), l = _mm512_div_ps(_mm512_mul_ps(log512(w), e), _mm512_sub_ps(w, one));      // of e^-|x|, exact where that is small
    return _mm512_add_ps(_mm512_max_ps(x, _mm512_setzero_ps()), _mm512_mask_mov_ps(l, _mm512_cmp_ps_mask(w, one, _CMP_EQ_OQ), e));
}
struct Dice {
    uint32_t a, b;
    static uint64_t mix(uint64_t x) { x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ull; x = (x ^ x >> 27) * 0x94D049BB133111EBull; return x ^ x >> 31; }
    Dice(uint64_t seed, int place) { const uint64_t x = mix(mix(seed) + (uint64_t)(place + 1) * 0x9E3779B97F4A7C15ull); a = x, b = x >> 32; }
    AI __m512 numbers(const Dice &d, __m512i words) {
        const auto turn = [](__m512i x, int s, uint32_t k) __attribute__((always_inline)) { return _mm512_mullo_epi32(_mm512_xor_si512(x, _mm512_srl_epi32(x, _mm_cvtsi32_si128(s))), _mm512_set1_epi32(k)); };
        __m512i x = _mm512_mullo_epi32(_mm512_add_epi32(words, _mm512_set1_epi32(d.a)), _mm512_set1_epi32(0x9E3779B1)); x = turn(x, 15, 0x85EBCA77); x = _mm512_add_epi32(x, _mm512_set1_epi32(d.b)); x = turn(x, 13, 0xC2B2AE3D); x = turn(x, 16, 0x27D4EB2F); x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 15));
        const __m512 one = _mm512_set1_ps(1), v = _mm512_min_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_cvtepu32_ps(x), _mm512_set1_ps(.5f)), _mm512_set1_ps(0x1p-32f)), _mm512_set1_ps(1 - 0x1p-24f)), w = _mm512_sub_ps(one, v);
        const __m512 far = _mm512_div_ps(_mm512_mul_ps(log512(w), v), _mm512_sub_ps(w, one)), e = _mm512_mask_mov_ps(far, _mm512_cmp_ps_mask(w, one, _CMP_EQ_OQ), v); return _mm512_sub_ps(_mm512_setzero_ps(), log512(e));       // -log(-log(1 - v)), exact for small v too
    }
};
struct Taste { float temperature = 0, top_p = 1, min_p = 0; int top_k = 1 << 30; uint64_t seed = 0; float presence = 0; bool plain() const { return temperature <= 0 || (top_p >= 1 && min_p <= 0 && top_k >= WORDS); } bool listed() const; };       // temperature 0: always the likeliest word; presence: what the logits of words lose that the reply has already
// The words that the reply has, with the place where each stood first: from there on it counts.
struct Seen {
    enum { NEVER = 1 << 30 }; std::vector<int> first; void clear() { first.assign((WORDS + 15) / 16 * 16, NEVER); }
    bool put(int word, int place) { const bool fresh = first[word] > place; if (fresh) first[word] = place; return fresh; }
    void soften(float *y, int from, int count, int place, float presence) const {  // the logits of the words [from, from + count), a multiple of 16, for the word that follows this place
        const __m512 k = _mm512_set1_ps(presence); const __m512i at = _mm512_set1_epi32(place); for (int i = 0; i < count; i += 16) { const __m512 v = _mm512_loadu_ps(y + i); _mm512_storeu_ps(y + i, _mm512_mask_sub_ps(v, _mm512_cmpge_epi32_mask(at, _mm512_loadu_si512(&first[from + i])), v, k)); }
    }
};
struct Found { float score; int word; };
AI bool before(const Found &a, const Found &b) { return a.score > b.score || (a.score == b.score && a.word < b.word); }
AI void best_of(Found &f, __m512 y, int first, __mmask16 real) {                  // the higher score, and of equal ones the lower word
    if (!_mm512_mask_cmp_ps_mask(real, y, _mm512_set1_ps(f.score), _CMP_GE_OQ)) return; alignas(64) float s[16]; _mm512_store_ps(s, y); for (int i = 0; i < 16; i++) if (real >> i & 1 && (s[i] > f.score || (s[i] == f.score && first + i < f.word))) f = {s[i], first + i};
}
AI __m512i sixteen(int first) { return _mm512_add_epi32(_mm512_set1_epi32(first), _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)); }
// Draws from candidates, the likeliest first, whose scores are probabilities in units of the highest: those of at least min_p, the top_k best, and of these the fewest that have the share top_p of `all`.
static int choose(const Found *c, size_t count, double all, const Taste &s, int place) {
    double kept = 0; size_t n = 0; while (n < count && (!n || (kept < s.top_p * all && (int)n < s.top_k))) kept += c[n++].score; Found f = {-1e30f, WORDS}; const Dice dice(s.seed, place);
    for (size_t i = 0; i < n; i++) best_of(f, _mm512_add_ps(log512(_mm512_set1_ps(c[i].score)), Dice::numbers(dice, _mm512_set1_epi32(c[i].word))), c[i].word, 1);
    return f.word;
}
constexpr float UNLIKELY = 1e-7f;                                                 // words below this are no candidates
// A word from logits [WORDS], when only a part of the words may be drawn.
static int draw(const float *logits, const Taste &s, int place) {
    __m512 top = _mm512_set1_ps(-1e30f); for (int i = 0; i + 16 <= WORDS; i += 16) top = _mm512_max_ps(top, _mm512_loadu_ps(logits + i)); float most = _mm512_reduce_max_ps(top); for (int i = WORDS / 16 * 16; i < WORDS; i++) most = std::max(most, logits[i]);
    static std::vector<float> p(WORDS + 16); const __m512 k = _mm512_set1_ps(1 / s.temperature), z = _mm512_set1_ps(most); double all = 0;
    for (int i = 0; i < WORDS; i += 16) { const __mmask16 in = i + 16 <= WORDS ? 0xFFFF : (1 << (WORDS - i)) - 1; const __m512 e = _mm512_maskz_mov_ps(in, exp512(_mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(in, logits + i), z), k))); _mm512_storeu_ps(&p[i], e); all += _mm512_reduce_add_ps(e); }
    static std::vector<Found> c; c.clear(); const float edge = std::max(s.min_p, UNLIKELY); for (int i = 0; i < WORDS; i++) if (p[i] >= edge) c.push_back({p[i], i}); std::sort(c.begin(), c.end(), before); return choose(c.data(), c.size(), all, s, place);
}
// The same where top_k is small, without all logits in one place: every thread keeps the best words that it sees (see), and the weight of a piece of the vocabulary is noted in units of its best word (Mass).
struct Mass { float top, sum; };
struct Best {
    enum { ROOM = 64 }; int most = 0, n = 0; Found at[ROOM];
    Mass see(const float *y, int first, int count, float temperature) {           // words [first, first + count), a multiple of 16
        __m512 top = _mm512_loadu_ps(y); for (int i = 16; i < count; i += 16) top = _mm512_max_ps(top, _mm512_loadu_ps(y + i)); const float t = _mm512_reduce_max_ps(top); const __m512 k = _mm512_set1_ps(1 / temperature), z = _mm512_set1_ps(t); __m512 sum = _mm512_setzero_ps();
        for (int i = 0; i < count; i += 16) {
            const __m512 v = _mm512_loadu_ps(y + i); sum = _mm512_add_ps(sum, exp512(_mm512_mul_ps(_mm512_sub_ps(v, z), k))); __mmask16 m = n < most ? 0xFFFF : _mm512_cmp_ps_mask(v, _mm512_set1_ps(at[n - 1].score), _CMP_GE_OQ);
            for (; m; m &= m - 1) { const Found f = {y[i + __builtin_ctz(m)], first + i + __builtin_ctz(m)}; if (n == most && !before(f, at[n - 1])) continue; int j = n < most ? n++ : n - 1; for (; j && before(f, at[j - 1]); j--) at[j] = at[j - 1]; at[j] = f; }
        }
        return {t, _mm512_reduce_add_ps(sum)};
    }
};
inline bool Taste::listed() const { return !plain() && top_k <= Best::ROOM; }
static int draw(const Best *const *lists, int count, const Mass *mass, int pieces, const Taste &s, int place) {
    Found c[std::max(8, (int)T) * Best::ROOM]; size_t n = 0; for (int l = 0; l < count; l++) for (int i = 0; i < lists[l]->n; i++) c[n++] = lists[l]->at[i]; std::sort(c, c + n, before); n = std::min(n, (size_t)s.top_k); const float most = c[0].score, k = 1 / s.temperature; double all = 0;
    for (int i = 0; i < pieces; i++) all += mass[i].sum * exp((mass[i].top - most) * (double)k); size_t m = 0; const float edge = std::max(s.min_p, UNLIKELY); alignas(64) float p[16];
    for (; m < n; m++) { _mm512_store_ps(p, exp512(_mm512_mul_ps(_mm512_set1_ps(c[m].score - most), _mm512_set1_ps(k)))); if (p[0] < edge) break; c[m].score = p[0]; } return choose(c, m, all, s, place);
}
// What a drafter offers for a place: the words that it finds likeliest, the best first.
enum { TOP = 32 };
struct List { alignas(64) int word[TOP]; alignas(64) float score[TOP]; };
AI void offer(List &l, __m512 y, int w, __mmask16 real = 0xFFFF) {                 // puts those of the words [w, w + 16) into the list that are good enough
    __mmask16 k = _mm512_mask_cmp_ps_mask(real, y, _mm512_set1_ps(l.score[TOP - 1]), _CMP_GT_OQ); if (!k) return; alignas(64) float s[16]; _mm512_store_ps(s, y);
    for (; k; k &= k - 1) { const int i = __builtin_ctz(k); if (s[i] <= l.score[TOP - 1]) continue; int j = TOP - 1; for (; j && l.score[j - 1] < s[i]; j--) l.score[j] = l.score[j - 1], l.word[j] = l.word[j - 1]; l.score[j] = s[i], l.word[j] = w + i; }
}
