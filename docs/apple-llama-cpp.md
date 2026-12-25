# Apple processors with llama.cpp

A second line of work, done with another AI coding agent than the engines: llama.cpp b13550 with new kernels, on an Apple M3 with 16 GB of memory, four threads, no graphics unit. The computer was in use all the time, so speeds moved a lot.
The last column says what we could check afterwards. "Reported" means that we have the study's own report and tables, but did not run it again.

| Work | Result | State |
|---|---|---|
| **4 and 6-bit kernels**, Qwen2.5-Coder 3B, twelve requests of code | 1.12 times from question to last word; 1.18 times to the first word; the same 1,088 tokens | Recomputed from the raw data. The two rounds gave 0.98 and 1.27, so it is a small gain |
| The same kernels on an M1 Max, 20 coding questions | 20.6 against 18.7 tokens/s, second round 19.1 against 17.9; the same texts | Measured again by us |
| **Copying guesses from the request**, Qwen2.5-Coder 1.5B | 1.28 times, 1.59 on edits of code; no gain with 0.5B and 3B | Reported |
| **Two and three-bit kernels for Glimmer** that unpack once for all positions | 2.7 times with 3 positions, 1.1 with one; same bits | Reported, parts only |
| **Attention that reads a long context once for up to 16 queries** (`fastkv`) | 2.73 times for this part at 141,312 tokens; same bits | Reported with raw times. Our own engine works the same way |
| **Reading with Accelerate** in whole numbers | 1.65 to 2.58 times for a matrix at 256 positions, no gain for one format; same bits | Reported with raw times, parts only |
| **Glimmer with 141,465 tokens on 16 GB**, a 2-bit file of 10.7 GB | Two questions about a fact far back answered right, also after the fact was changed. 0.678 tokens/s over two tasks with guesses and `fastkv`, 0.234 without `fastkv`; reading took 10 to 13 hours | Checked in the logs. Speeds ranged from 0.1 to 0.7. The weights came from the disk in every pass, the memory was full and other programs were running, so this says little about what an M3 can do, and the factor is not clean: in one of the paired questions `fastkv` was slower. The 2-bit file was never compared with Meta's original |
| **8-bit keys and 7-bit values** for the same model, 131,269 tokens | 0.707 against 0.631 tokens/s, 835 against 1,664 MiB; same answers to the retrieval and code tasks, one of six points less in writing | Reported, one task of each kind |
| **BitNet b1.58 2B**, own runtime with skipped zeros and a compressed output matrix | 48.0 tokens/s, 1.79 times the compact plain path; the same words | Reported. On an M1 Max we measured 45.6 against 28.0 over 20 questions |
| **Keeping an unchanged beginning** of the prompt, a community 2B model, twelve questions about one file | 48.5 instead of 197.2 s, 4.07 times; the same words | Reported |

## What it teaches

- On a Mac with 16 GB a 30B model is starved of memory, not of arithmetic. Ternary Qwen 3.8, 7.6 GB, fits there; Glimmer wants 24 GB.
- The biggest gain for repeated questions about the same file is not to read it again.
- A pair of questions that differ in one early fact is a better test of a long context than any single question.

- None of the study's own compression ideas (repairing rows on demand, rounding-aware fitting, other precisions by layer, a quarter fewer hidden units) met the quality limit that it had set. They are not included.

## Further measurements

[Eight 32K configurations on the M3](../results/glimmer-m3/) compare the same inputs and IQ2 execution paths across three Glimmer checkpoints. Separate tests examine activation packing, the cost of repacked Q4_K weights and a draft filter that missed half the leading Hebrew candidates in its first diagnostic.

## Code

[`patches/qwen-coder-apple`](../patches/qwen-coder-apple/) builds by itself. [`patches/glimmer-apple`](../patches/glimmer-apple/) has the kernels as sources for others to build in. The BitNet runtime for the M3 is not included, because a part of its sources is missing in our archive.
