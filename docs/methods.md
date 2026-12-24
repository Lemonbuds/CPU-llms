# Methods

What made the engines fast, in the order of what it brought. "Same bits" means that the result is identical to the last bit, "exact" that the words are those of the plain model.

| # | Method | Effect | Changes results? | Where |
|---|---|---|---|---|
| 1 | **Several tokens from one pass.** A small network (DFlash-2) or the model's own guessing head proposes words, and one pass checks a tree or chain of them | 4.4 to 4.8 tokens a pass on varied tasks with Glimmer | exact, also when sampling; Glimmer's optional `--price` is not | `engines/glimmer/src/glimmer.py`, `engines/ternary/bonsai/next.h` |
| 2 | **Compact ready-made models.** Weights of −1, 0 and 1 need a third to a half of the bytes | 6 to 11 times llama.cpp's speed for Qwen 3.8 | the maker's compression; ours adds none for Qwen | `engines/ternary` |
| 3 | **Weights stream at the speed of the memory.** 16 parallel streams on a Xeon, one on Apple; lines asked for at an even pace | 90% of the memory's speed | same bits | `sweep.h`, `direct.h`, `inkling/triple.h` |
| 4 | **Two weights in one byte go into the product as they are**, three ternary weights as one table index | no unpacking | same bits | `sweep.h`, `triple.h` |
| 5 | **3-bit rounding of Glimmer** from the BF16 original: ridge fits, error feedback, coordinate descent, a fourth bit where it counts | 12.95 instead of 14.2 GB; 12.0 instead of 10.2 tokens/s after 127K tokens | yes: a new weight set, closer to the original than INT4 on plain text, about equal on replies, farther on a public set of conversations | `engines/glimmer/rounding` |
| 6 | **8-bit keys and values for old words**, on one grid per dimension | 128K of context in 1 GB; four times faster search | measured: no loss found | `far.h`, `far_plain.h` |
| 7 | **Attention from a sample of the document** (Qwen): 4 bits of every key decide which 547 of 131,000 words a query looks at | the search takes half the time | an approximation: answers 2.7% off on recorded queries, loss +0.002 ± 0.0014 of 1.43 on prose | `engines/ternary/bonsai/older.h` |
| 8 | **Stages without barriers.** Nobody waits for a late thread; whoever is idle repeats its piece | +50% beside one busy program | same bits | `stages.h`, `free_pass.h` |
| 9 | **Changing a long context in place** instead of reading it again | two lines at 124K tokens: 1.2 s instead of about 38 minutes; a chapter: 9.4 minutes | approximate, with refresh; measured | `engines/glimmer/src/edit.h`, `long/README-edit.md` |
| 10 | **A probabilistic search of the output matrix**: half a bit a weight rules out nearly all words, the rest are worked out in full | BitNet: 107.5 instead of 32.7 tokens/s, same body, replies of 48 tokens | 0 of 1,536 decisions differ; an error chance of 10⁻¹² a word is the design target, not yet proved for the whole program | `engines/bitnet/src/cert.h` |
| 11 | **Many requests in one pass**, shared pages for common beginnings, documents waiting on the disk | 52 tokens/s in all with 32 requests | each reply as if alone | `engines/glimmer-many` |
| 12 | **The same bits on every processor**: replacements for AMX and AVX-512, own sines and powers | one test for all machines | | `tiles.h`, `avx2.h`, `neon.h`, `same.h` |
| 13 | **Keeping an unchanged beginning** of the prompt | 4.07 times over twelve questions about one file | exact in the sample | [apple-llama-cpp.md](apple-llama-cpp.md) |

## Compressions

| What | Bits | Size | Distance from the original | Published here as |
|---|---|---:|---|---|
| Glimmer, Meta's INT4, repacked | 4, values unchanged | 14.2 GB with the drafter | Meta's own | converter only |
| Glimmer, first 3-bit set | about half of the weights 3, the rest 4 | 12.95 GB with the drafter | KL × 1000: 57.3 on text, 43.4 on replies (INT4: 67.8 and 40.5) | [Lemon Drop 30B 3-bit](../models/lemon-drop-30b-3bit/README.md) |
| Glimmer, second 3-bit set | fewer | 12.24 GB | 121.9 and 86.1: worse, not published | [what it taught](../engines/glimmer/rounding/README.md) |
| Glimmer, third 3-bit set | | | *being measured* | |
| Qwen 3.8 27B, ternary | 1.58, stored in 1.67 and .125 for scales | 5.9 GB file | PrismML's own | converter only |
| Inkling 2 Mini, ternary | three and five values; small matrices rounded to 8 bits by us | 7.8 GB file | TernaryNet's own | converter only |
| Keys and values of the context | 8, newest words 16 | 1 GB for 128K with Glimmer | squared error 4e-5 to 1e-3 of the output | engine |

Rounding is not training: the new values are computed from the original ones layer by layer, with calibration texts and linear algebra.

## Going deeper

[Glimmer's engine](../engines/glimmer/README.md) · [its long context](../engines/glimmer/long/README.md) · [context editing](../engines/glimmer/long/README-edit.md) · [cache formats](../engines/glimmer/long/kvstudy/README.md) ·
[rounding](../engines/glimmer/rounding/README.md) · [ternary engines](../engines/ternary/README.md) · [BitNet's head](../engines/bitnet/README.md) · [dead ends](dead-ends.md)
