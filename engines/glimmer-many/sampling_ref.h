// The one sampling rule used by every program of this study, so that a plain run and a speculative
// run with the same seed must produce the same tokens:
//
//   keep the top_k logits (ties broken by the lower token id), softmax at the temperature,
//   keep the shortest prefix whose mass reaches top_p, renormalise, and pick by inverse CDF
//   with ONE uniform draw per generated token.  Greedy mode takes the first candidate and
//   draws nothing.
//
// The draw for the i-th generated token is the i-th output of a 64-bit Mersenne twister seeded
// with the run's seed.  It therefore depends only on how many tokens were generated before, never
// on how many positions a pass verified.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

struct ref_sampler {
    bool   greedy = true;
    int    top_k  = 64;
    float  top_p  = 0.95f;
    float  temp   = 1.0f;
    std::mt19937_64 rng;

    std::vector<int>    ids;                   // candidates kept for the last token, best first
    std::vector<double> probs;                 // their renormalised probabilities

    void seed(uint64_t s) { rng.seed(s); }

    // returns the chosen token; ids/probs hold the distribution it was drawn from
    int sample(const float * logits, int n_vocab) {
        static std::vector<std::pair<float, int>> cand;   // scratch of n_vocab entries, one for all samplers (they run one after the other)
        cand.resize(n_vocab);
        for (int v = 0; v < n_vocab; v++) cand[v] = { logits[v], v };
        auto better = [](const std::pair<float, int> & a, const std::pair<float, int> & b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        const int k = std::min(top_k, n_vocab);
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), better);

        std::vector<double> p(k);
        double sum = 0;
        for (int i = 0; i < k; i++) { p[i] = std::exp((double) (cand[i].first - cand[0].first) / temp); sum += p[i]; }
        for (int i = 0; i < k; i++) p[i] /= sum;
        int keep = k; double cum = 0;
        for (int i = 0; i < k; i++) { cum += p[i]; if (cum >= top_p) { keep = i + 1; break; } }
        double sum2 = 0;
        for (int i = 0; i < keep; i++) sum2 += p[i];

        int choice = 0;
        if (!greedy) {
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum2;
            choice = keep - 1;
            for (int i = 0; i < keep; i++) { u -= p[i]; if (u < 0) { choice = i; break; } }
        }
        ids.resize(keep); probs.resize(keep);
        for (int i = 0; i < keep; i++) { ids[i] = cand[i].second; probs[i] = p[i] / sum2; }
        return cand[choice].second;
    }

    // The same rule for an engine that returns only its n best logits, best first (ties to the lower id), n >= top_k or all there are.
    int sample_sorted(const int * id, const float * logit, int n) {
        const int k = std::min(top_k, n);
        std::vector<double> p(k);
        double sum = 0;
        for (int i = 0; i < k; i++) { p[i] = std::exp((double) (logit[i] - logit[0]) / temp); sum += p[i]; }
        for (int i = 0; i < k; i++) p[i] /= sum;
        int keep = k; double cum = 0;
        for (int i = 0; i < k; i++) { cum += p[i]; if (cum >= top_p) { keep = i + 1; break; } }
        double sum2 = 0;
        for (int i = 0; i < keep; i++) sum2 += p[i];

        int choice = 0;
        if (!greedy) {
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum2;
            choice = keep - 1;
            for (int i = 0; i < keep; i++) { u -= p[i]; if (u < 0) { choice = i; break; } }
        }
        ids.resize(keep); probs.resize(keep);
        for (int i = 0; i < keep; i++) { ids[i] = id[i]; probs[i] = p[i] / sum2; }
        return id[choice];
    }
};
