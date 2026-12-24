# Kernels for x86: vocabulary head and BitNet body

> Technical notes of the engine, written while it was built. Seven-character version ids belong to a development history that is not public, and the raw logs of the runs are not in this repository. The overview is in the [main README](../../README.md).

21 and 22 December 2026. Two pieces of earlier work, taken further on one machine and checked
against a reference at every step. The body gives the bits of the plain
computation. The head gives its word up to a very small chance of error, which is a design target and not proved for the whole program (below); no error has been seen.

Machine: 4 vCPU of an Intel Xeon with AVX-512 (VNNI, VBMI2, BITALG, FP16) and AMX, 16 GB, a shared cloud host; on 22 December
an Emerald Rapids at 2.1 GHz. Memory speed on it moves by up to 30% between minutes, so arms were always interleaved and medians are quoted.

## 1. A vocabulary head that reads half a bit per weight and found the exact argmax every time

The head multiplies the final state with one row per token, 128,256 × 2,560 numbers for BitNet and 202,048 × 6,656 for
Muse Glimmer 1.5. For a greedy token only the largest product matters. `cert.h` finds it in stages:

1. The rows and the query go through one linear change of coordinates that leaves the products unchanged: a cheap gauge
   (a scalar plus rank 128) that evens out the spread, a mix of the blocks, and a private random rotation inside each block.
2. Stage 1 keeps 6 bits for every 10 or 16 coordinates, an index into a 64-word codebook. One `VPERMB` scores one index
   for 64 rows. With two half-precision numbers per row this gives an estimate and an upper bound.
3. Sign planes, row by row, tighten the bound for the rows that are still alive. A row leaves as soon as its bound falls
   below the best exact score seen so far.
4. What survives is scored with its BF16 row in float64.

**The bound, for exact arithmetic.** Let `w` be the vector that a code stands for and `X` the transformed row. The encoder makes
`<w_b, X_b> / |X_b|²` the same in every block `b`, so the error of the estimate is `Σ |o_b| |q_b| ξ_b`, where `o_b` is the
part of `w_b` orthogonal to `X_b`. The rotations are drawn once, privately, and never depend on a query. Given the code,
each `ξ_b` is one coordinate of an independent uniform point on a sphere, a mixture of Rademacher sums. The rounding of
the lookup tables uses private random offsets and is dominated in the same way. (The offsets are cut off at 1 − 2⁻¹², which shifts
a rounded number by less than 2⁻¹² steps on average. For BitNet that is at most 0.06 steps in all, against a radius of 117 steps from the tables alone.
Until 24 December the bound left it out; now it is added.) By the inequalities of Eaton and Pinelis
the total stays below `K` times the root of the summed squares except with probability `4.4634 Q(K)`; `K` is set for a
chance of 10⁻¹² per query. What the encoder cannot equalise, and the FP16 rounding of the rotation, is added with
Cauchy-Schwarz, without any probability.

The nearest relative is [RaBitQ](https://arxiv.org/abs/2405.12497) (Gao and Long, 2024), which searches for nearest neighbours with randomly
rotated one-bit codes and a probabilistic bound. New here are, as far as we know, the use for a model's vocabulary, the gauge, the word codebook and the stages.

**Results**, 4 threads, against the float64 product of the BF16 rows (`check_head.py`):

| Model | Text | Decisions | Different | Median ms | Mean ms | Dense head, ms |
|---|---|---:|---:|---:|---:|---:|
| BitNet b1.58 2B 4T, planes 3+3+5, g = 10 | prose | 512 | 0 | 0.73 | 0.87 | 19–22 |
| | code | 512 | 0 | 0.67 | 0.81 | 19–22 |
| | ten languages | 512 | 0 | 1.14 | 1.26 | 19–22 |
| Muse Glimmer 1.5 30B, planes 7+6+13, g = 16 | prose | 64 | 0 | 1.72 | 2.40 | 67–94 |
| | code | 64 | 0 | 2.15 | 2.76 | 67–94 |
| | ten languages | 64 | 0 | 2.09 | 2.45 | 67–94 |

The Glimmer states come from the full-precision model, run layer by layer over 26,112 positions. Five layouts were tried
on them, 960 decisions in all, none different. The dense Glimmer head was timed on ordinary 4 KB pages, so its time is
too high by an unknown amount.

Limits. This is one decision at a time and greedy only. When 16 positions share a pass, as in speculative decoding, the
dense head on AMX costs 1.1 ms per position on the same machine, and the fast search has no advantage. The 10⁻¹² comes from
the outline of a proof above, for a query that is rotated in exact arithmetic. It is not a complete proof for the program: the rotation
runs in single precision, for which the bound allows 10⁻⁵ of the query's length. Measured on 256 made-up queries the error is at most
5 · 10⁻⁷, but nothing proves that it always stays below. And 1,536 decisions cannot test a rate of 10⁻¹².

## 2. BitNet b1.58 2B 4T: a whole token

`bitnet_x86.c` runs the published ternary model with several ways to read the same weights: 2 bits per weight, 1.6 bits
(five trits a byte), and either of them skipping the zeros of the ReLU² activations (gate first, then only the needed
rows of `up` and columns of `down`). All of them give bit-identical final states.

Median time of a whole token, 4 threads, 20 runs an arm (four prompts of 48 tokens, two of English prose, one of code and one
of Chinese, five rounds, 48 new tokens each, arms in random order):

| Body | Head | ms a token (range) | Tokens/s | Same tokens as the first arm |
|---|---|---:|---:|---:|
| 2 bits | dense BF16 | 36.4 (33.6–46.0) | 27.5 | 20 of 20 runs |
| 2 bits | int8 | 21.3 (20.0–27.3) | 46.9 | 5 of 20 |
| 1.6 bits | dense BF16 | 34.0 (30.9–43.9) | 29.4 | 20 of 20 |
| 1.6 bits, skips zeros | dense BF16 | 30.6 (28.2–35.3) | 32.7 | 20 of 20 |
| 1.6 bits, skips zeros | fast search | **9.3** (8.1–11.2) | **107.5** | 20 of 20 |
| 2 bits, skips zeros | fast search | 11.6 (10.0–13.2) | 86.2 | 20 of 20 |

The dense head is most of a token in this model, so the fast search brings most of the gain. The int8 head is fast too, but
it changes the reply in 15 of 20 runs.

## Reproduce

```bash
cd src
python texts.py --out DATA                                  # public texts, pinned revisions
python states.py --help                                     # final states of a small model
python check_head.py --weights model.safetensors --tensor model.embed_tokens.weight --states forced.npz --s 320 --g 10 --planes 3,3,5 --count 512
python bench_bitnet.py --model BITNET_DIR --states STATES_DIR
```

The work on Muse Glimmer 1.5 as a whole is in [`../glimmer`](../glimmer/README.md).
