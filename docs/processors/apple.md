# Apple processors

M1 and later. Two ways: the engines of this repository, or llama.cpp with our patches.

## The engines

`engines/glimmer` (4-bit weights, 24 GB of memory or more) and `engines/ternary` for Qwen 3.8 (16 GB) build with Apple's clang. Their `setup.py` knows macOS.

**Qwen 3.8 27B in three values** ran as a whole on an M1 Max, 8 threads, beside other programs, with [`checks/speed.py`](../../engines/ternary/checks/speed.py). It needed 7.9 GB of memory and wrote the same words as the server without AMX:

| | Story, tokens/s | Code, tokens/s | Reading, tokens/s |
|---|---:|---:|---:|
| Short context | **19.8** | **22.6** | 63 |
| After 4,096 tokens of a book | 20.3 | 20.7 | |
| After 131,072 tokens of it, 11.4 GB of memory | 9.0 | 9.4 | 27 on average: 81 minutes |

Since then the engine searches a long document in a way of its own on Apple's processors, with the same words as before. Old and new in turns, two rounds, behind 131,072 tokens (4,096 tokens again and again, so the speed counts and not the sense):

| After 131,072 tokens | New search | Before |
|---|---:|---:|
| Story, tokens/s | **12.6 and 15.3** | 9.6 and 13.0 |
| Code | **14.6 and 13.5** | 10.8 and 11.7 |
| Reading 64 more tokens | **32 and 34** | 16 and 25 |

Reading with one or two threads is 1.37 times as fast as before (all weights for 512 tokens, one thread: 20.1 instead of 27.6 seconds), and the same with eight. This last change ran on the Mac as a kernel and in the emulator as a whole engine.
We also tried Apple's matrix unit for writing, together with the cores and with separate roles. At most 15% could be won, in passes of four and more words, so it is not built in ([notes](../../engines/ternary/README.md), [logs](../../results/runs/)).

**Glimmer with Meta's 4-bit weights has run as a whole twice**, on an M1 Max with 32 GB, 8 threads and other programs open. In the second run all weights were in memory (15.0 GB). Its speed depended on whether macOS had memory to spare:

| Second run, prompts and reasoning included | Tokens/s | Replies |
|---|---:|---:|
| Code, short context, memory to spare | **13.8 and 14.3** (14.6 and 16.7 without the prompt) | 2 |
| English prose, short context, sampled, memory to spare | **5.9 and 8.1** | 2 |
| Code and prose, short context, while macOS moved memory for other programs | 1.8 and 3.3 | 2 |
| A scene, after 16,182 tokens, while macOS moved memory | 1.1 (first run: 4.9) | 1 |
| Reading 16,157 tokens | 30 (first run: 37) | |

In the first run a part of the weights came from the disk in every pass: 4.0 to 7.0 tokens/s with a short context. These are few replies, so take them as an order of magnitude. In both runs, two questions behind the document waited 7 to 10 minutes for their first word,
because the engine read the document again. This is repaired in the engine here now: it goes back to the end of the document and reads only the question. The repair was tested on the server, and the runs on the Mac have not been repeated with it. Setup took 15.5 minutes with one command.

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
