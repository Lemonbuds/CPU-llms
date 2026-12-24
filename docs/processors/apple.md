# Apple processors

M1 and later. Two ways: the engines of this repository, or llama.cpp with our patches.

## The engines

`engines/glimmer` (4-bit weights, 24 GB of memory or more) and `engines/ternary` for Qwen 3.8 (16 GB) build with Apple's clang. Their `setup.py` knows macOS.

**Glimmer with Meta's 4-bit weights has run as a whole once so far**, on an M1 Max with 32 GB. Other programs held so much memory that a part of the weights came from the disk in every pass, so these are not the speeds of a Mac with room for the model:

| First run, preliminary | Tokens/s, reasoning included |
|---|---:|
| English prose, short context | 5.0 |
| Code, short context | 5.8 |
| A scene, after 16,182 tokens | 4.9 |
| Reading 16,157 tokens | 37 |

Two replies after the document waited 8 to 10 minutes for their first word; the cause is not known yet. A run with all weights in memory will replace this table. Qwen 3.8 has not run as a whole on a Mac.

Passes were timed with models of the right size and made-up weights, on an M1 Max with 8 threads and other programs running. The checksums equal those of the server.

| Milliseconds a pass | 1 position | 4 | 8 | 16 | Reading |
|---|---:|---:|---:|---:|---:|
| Glimmer, 4-bit weights, after 131,072 tokens, 52 layers | 191 | 360 | 573 | 984 | 4,763 for 96 positions |
| Qwen 3.8, ternary, short context | 89 | 166 | 288 | 796 | 54 tokens/s |

A pass gives between one token and all of its positions, depending on how many guesses are right. 

What was learned:

- An M1 core starts four dot products a cycle, but each takes three. At least 12 sums must be in flight, or a kernel runs at a third of its speed.
- Table look-ups with one or two registers are one step, with three two, with four three.
- Weights should lie in one stream. The 16 parallel streams that suit the Xeon cost twice the time.
- The compiler reorders products so that they wait for each other. The kernels fix the order in assembler.
- macOS rounds 8% of the sines differently from Linux. The engines have their own (`same.h`), so contexts give the same bits everywhere.
- The matrix unit ([documented by Peter Cawley](https://github.com/corsix/amx), not by Apple) helps reading and the search in a long context: 38 to 48% less work there. It does not help passes with few positions.
- The clock with eight busy cores moved between 1.06 and 2.7 GHz from hour to hour.

## llama.cpp with patches

| Patch | Gain | Checked how |
|---|---|---|
| [`patches/qwen-coder-apple`](../../patches/qwen-coder-apple/): 4 and 6-bit kernels | 1.12 times from question to last word, Qwen2.5-Coder 3B on an M3 | same 1,088 tokens; recomputed from the raw data |
| [`patches/glimmer-apple/fastkv`](../../patches/glimmer-apple/): attention over a long context | 2.73 times for this part, 141,312 tokens | 872,448 values with the same bits |
| [`patches/glimmer-apple/accelerate`](../../patches/glimmer-apple/): reading with Apple's Accelerate | 1.65 to 2.58 times for most matrices at 256 positions, none for one format | same bits |

The study behind them, with its whole-model runs of 141,465 tokens on a Mac with 16 GB, is in [apple-llama-cpp.md](../apple-llama-cpp.md).
