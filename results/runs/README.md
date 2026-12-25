# Logs of the runs

The runs behind the speeds in [docs/results.md](../../docs/results.md), with one line for every reply and one entry for every pass of the model. They are the programs' own records with these things taken out: the texts and tokens of the replies, and directories.
Tasks in a language other than English are called `second-language`. Times are rounded to milliseconds, and no reply was left out. The replies themselves are not here, so a grade can be read but not checked again; the tasks and the grader are in [`engines/glimmer/bench`](../../engines/glimmer/bench/).

| File | Mode | Replies | Tokens | Seconds | Tokens/s | Right, of those that a program can check |
|---|---|---:|---:|---:|---:|---|
| `glimmer-int4-short` | greedy | 40 | 19,859 | 1,503 | 13.21 | 17 of 19 |
| `glimmer-int4-short` | sample | 40 | 19,579 | 1,839 | 10.65 | 17 of 19 |
| `glimmer-int4-short-first-version` | greedy | 40 | 19,859 | 1,605 | 12.37 | 17 of 19 |
| `glimmer-int4-127k-tasks` | greedy | 40 | 18,225 | 1,791 | 10.18 | 18 of 19 |
| `glimmer-int4-127k-questions` | greedy | 27 | 4,225 | 301 | 14.04 | 26 of 26 |
| `glimmer-int4-127k-questions-busy-host` | greedy | 30 | 5,125 | 594 | 8.63 | 26 of 26 |
| `glimmer-int4-127k-free` | greedy | 3 | 3,600 | 440 | 8.18 |  |
| `lemon-drop-127k-tasks` | greedy | 40 | 18,542 | 1,540 | 12.04 | 19 of 19 |
| `lemon-drop-127k-questions` | greedy | 27 | 4,334 | 312 | 13.88 | 26 of 26 |
| `lemon-drop-127k-free` | greedy | 3 | 3,314 | 376 | 8.82 |  |
| `lemon-drop-127k-sampled` | sample | 6 | 4,254 | 482 | 8.83 |  |
| `fourth-set-131k-tasks` | greedy | 40 | 18,327 | 1,473 | 12.45 | 18 of 19 |
| `fourth-set-131k-questions` | greedy | 29 | 4,033 | 298 | 13.55 | 28 of 28 |
| `fourth-set-131k-free` | greedy | 3 | 4,953 | 633 | 7.82 |  |
| `fourth-set-131k-sampled-1` | sample | 6 | 5,838 | 710 | 8.22 |  |
| `fourth-set-131k-sampled-2` | sample | 6 | 5,838 | 644 | 9.07 |  |
| `fourth-set-131k-questions-one-fact-changed` | greedy | 29 | 4,024 | 317 | 12.68 | 28 of 28 |
| `fourth-set-131k-programs` | greedy | 8 | 8,293 | 554 | 14.97 |  |
| `fourth-set-131k-tasks-at-once` | greedy | 19 | 2,431 | 123 | 19.77 | 19 of 19 |
| `fourth-set-131k-questions-at-once` | greedy | 29 | 522 | 62 | 8.36 | 28 of 28 |
| `fourth-set-131k-programs-at-once` | greedy | 8 | 5,308 | 254 | 20.89 |  |
| `fourth-set-131k-sampled-at-once` | sample | 6 | 4,544 | 612 | 7.42 |  |
| `fourth-set-131k-tasks-empty-thought` | greedy | 19 | 2,503 | 130 | 19.21 | 19 of 19 |
| `fourth-set-131k-questions-empty-thought` | greedy | 29 | 859 | 73 | 11.73 | 28 of 28 |
| `fourth-set-131k-programs-empty-thought` | greedy | 8 | 5,146 | 253 | 20.31 |  |
| `glimmer-int4-131k-sampled-1` | sample | 6 | 5,965 | 1,113 | 5.36 |  |
| `glimmer-int4-131k-sampled-2` | sample | 6 | 5,965 | 959 | 6.22 |  |
| `fourth-set-131k-questions-sampled-attention` | greedy | 29 | 4,132 | 288 | 14.37 | 28 of 28 |
| `fourth-set-short` | greedy | 40 | 19,671 | 1,281 | 15.36 | 17 of 19 |
| `fourth-set-short` | sample | 40 | 18,177 | 1,191 | 15.27 | 17 of 19 |
| `fourth-set-short-no-drafts` | greedy | 6 | 768 | 193 | 3.98 | 0 of 3 |
| `glimmer-int4-short-sampled` | sample | 6 | 4,184 | 463 | 9.03 |  |
| `lemon-drop-humaneval20` | greedy | 20 | 5,932 | 324 | 18.28 |  |
| `bitnet-m1max-humaneval20` | greedy | 20 | 5,142 | 113 | 45.57 |  |
| `qwen-coder-m1max-humaneval20` | greedy | 20 | 3,738 | 182 | 20.57 |  |
| `qwen-coder-m1max-humaneval20-second-round` | greedy | 20 | 3,738 | 195 | 19.14 |  |
| `many-32-short.log` | 32 requests in a pass | 32 | 6,851 | 131 | 52.4 | |
| `many-32-one-document.log` | 32 requests, one document of 127,377 tokens | 84 | 14,587 | 419 | 34.8 | |
| `many-32-six-documents.log` | 32 requests, six such documents | 144 | 24,384 | 535 | 45.6 | |
| `many-64-one-document.log` | 64 requests, one document | 252 | 43,549 | 853 | 51.1 | |

- The `glimmer-`, `lemon-drop-127k-` and `fourth-set-` runs are `.json` files: settings, weights in memory and from the disk, seconds of each part, then the replies. An entry of `rounds` is seconds since the start, new tokens, ms of the drafter, ms of the model.
- [`replies.csv`](replies.csv) has all replies of all runs of one user in one table; the `humaneval20` runs are only there.
- [`questions.csv`](questions.csv): every question of the public tests by its number, right or wrong, with the length of the reply. IFBench is counted here without the weights that turn 82.4 into 74.2.
- One of the 27 questions about the document, `order`, has no automatic check, so its `right` is empty. We read the reply of the INT4 run by hand and found it right; Qwen's was wrong.
- `fourth-set-*`: the fourth 3-bit rounding of Muse Glimmer 1.5 30B, with trellis codes ([how it is made](../../engines/glimmer/rounding/README.md)). [`fourth-set-quality.md`](fourth-set-quality.md) has the hidden tests of the eight programs and the distances from Meta's original. [`fourth-set-effort.md`](fourth-set-effort.md): what more or less private reasoning brings. In the runs `at-once` and `empty-thought` the reply is made to begin without private reasoning.
- The six replies of `fourth-set-short-no-drafts` were cut at 128 tokens each, so none is complete enough to be right.
- [`fourth-set-and-lemon-drop-in-turns.log`](fourth-set-and-lemon-drop-in-turns.log): the two 3-bit sets one after the other, three times. The fourth is not faster: a pass took 345 ms on average, 324 with Lemon Drop, with up to 30% between runs of the same set.
- `glimmer-m1max-*.log`: passes with made-up weights and single kernels on an M1 Max, old and new ways in turns; the [notes of the engine](../../engines/glimmer/README.md) say what each one showed.
- `bitnet.txt`: the output of the BitNet comparison, medians of 20 runs.
- Seconds include the reading of each prompt, but not the reading of the long document, which was done once before.

## Glimmer against unchanged llama.cpp

[`glimmer-llama.cpp.csv`](glimmer-llama.cpp.csv), 24 December: the first 10 prompts of HumanEval, the same prompt tokens on both sides, the likeliest word always, full replies, one request at a time, prompts included. Blocks of five prompts in turns on the server.

| | Weights | Tokens | Seconds | Tokens/s | Block 1, block 2 |
|---|---|---:|---:|---:|---:|
| llama.cpp without a drafter | bartowski's Q3_K_S, 12.8 GB | 3,126 | 2,589 | 1.21 | 1.24, 1.17 |
| llama.cpp with a drafter | Unsloth's UD-IQ3_XXS, 13.1 GB, and a public 2-bit copy of Meta's drafter | 2,701 | 1,312 | **2.06** | 2.05, 2.08 |
| this engine with its drafter | Lemon Drop, 12.95 GB | 2,740 | 177 | **15.5** | 13.2, 19.3; the first again 15.9 |

- So 7.5 times the fastest unchanged setting that we found (6.4 and 9.3 in the two blocks), and 12.8 times llama.cpp without a drafter.
- **Not the same weights:** each side has a 3-bit version of its own, so the texts and their lengths differ. The quality of the two files for llama.cpp was not measured.
- Replies to HumanEval repeat the function that they are given, which helps the drafters of both sides. The ratio holds for these prompts only, not for the 13.2 over 40 tasks and not after a long document.
- Meta's own drafter does not fit into the memory beside the fast files, and Meta's 4-bit file does not fit at all.
- llama.cpp is version 5f85959, built with its defaults for this processor: `llama-server -t 4 -c 4096 -np 1 -b 64 -ub 64`, with the drafter also `--spec-type draft-dflash2 --spec-draft-n-max 15 --poll 0 --spec-draft-poll 0`.
- These files and settings were the fastest in short tests with `llama-bench` and with one prompt. Without a drafter, writing: Q3_K_S 1.20 to 1.43, Q3_K_M 1.20 to 1.25, Unsloth UD-Q3_K_XL 0.83, UD-IQ3_XXS 0.8, ISTA's GSQ-RCO-IQ3_S 0.77. The output of `llama-bench` was not kept.
- "Writing" is not counted alike on the two sides, so compare the column with everything in it.

## Qwen 3.8 and Inkling

| File | What ran | Result |
|---|---|---|
| [`ternary-tasks.csv`](ternary-tasks.csv), `qwen38-short` | 12 tasks, sampled | 10,774 tokens in 560 s, prompts included: 19.3 tokens/s; stories 14.2 to 16.1, code 20.5 to 26.0 |
| the same, `qwen38-131k` | 14 tasks after 131,658 tokens | 11,074 tokens in 826 s: 13.4 |
| the same, `inkling-131k` | 14 tasks after 131,977 tokens | 12,570 tokens in 624 s: 20.2 |
| the same, `inkling-llama.cpp-short` | the ordinary file in llama.cpp | 5.5 in the first two tasks. From the third on another program needed the memory, so those rows say nothing about speed |
| `qwen38-131k-questions.csv` | questions about the document | 26 of 26 that a program can check. `order` was answered wrong, as we saw by reading it |
| `qwen38-131k-reading.log` | reading the document | 29.6 minutes in the log. The run stood still 13 times for other measurements, 224 s together; without them 26 |
| `qwen38-131k-loss.log` | loss on new and repeated texts after the document | passes of 16 and 128 positions |
| `qwen38-24-prompts.log` | the 24 prompts that openset-llm publishes | median 28.9 |
| `qwen38-avx512-without-amx.log`, `qwen38-avx2.log`, `inkling-short.log` | `checks/same.py`: with guesses, and without | see below |
| `qwen38-avx2-in-turns.log` | the faster arithmetic (G) and the engine before it (Y) with AVX2 only, in turns | story 8.3 and 7.5 against 4.6 and 3.9, code 9.0 and 9.9 against 7.0 and 7.7, the same words |
| `qwen38-m1max.log` | `checks/speed.py` on an M1 Max | story 19.8, code 22.6, reading 63 |
| `qwen38-m1max-131k.log` | the same behind 131,072 tokens of a novel, beside other programs | story 9.0, code 9.4; reading 4,837 s |
| `qwen38-m1max-kernels.log` | `checks/apple.cpp`: all weights of the model, made-up inputs | ms a pass with the vector units and the matrix unit |
| `qwen38-m1max-search.log` | the search made for Apple's processors and the one before, in turns, behind 131,072 tokens | story 12.6 and 15.3 against 9.6 and 13.0, code 14.6 and 13.5 against 10.8 and 11.7, the same words. With a short context the new build was slower in both pairs, though nothing that runs there differs |
| `qwen38-m1max-roles.log` | seven orders of the matrix unit's instructions for reading; cores that only feed the unit, for writing | reading, all weights for 512 tokens: 20.1, 10.0, 9.1 and 5.9 s with 1, 2, 4 and 8 threads, before 27.6, 13.7, 9.9 and 5.9; writing: at most 15% less time, not built in |
| `qwen38-m1max-shared-kernel.log`, `-shared-reading.log` | each core and the matrix unit share a product | no gain; both ways were taken out again, and `checks/shared.cpp` with them |
| `qwen38-m1max-matrix-unit.log` | single instructions of the matrix unit | `checks/apple_times.cpp` |
| `qwen38-llama.cpp-day.log` | llama.cpp by day | 1.9 and 2.1; the usual 2-bit file 1.1 |

The task `ttl-cache` ended with a time limit of its tests in every run, and counts as not solved.

## What has no log here

| Number | State |
|---|---|
| llama.cpp with Glimmer in earlier versions of these pages, 1.57 and 0.08 | the output was not kept; `llama-bench` over 16 tokens without a drafter. Replaced by the table above |
| llama.cpp with Qwen 3.8 at night: 2.3 writing, 4 reading | only read from the screen. The log here is from the day: 1.9 and 2.1, reading 3.4 |
| llama.cpp with Inkling, 5.2 for the story | only read from the screen; the 5.5 for code is in `ternary-tasks.csv` |
| Qwen 3.8 without AMX, 14.3 and 20.2, and with AVX2, 6.6 and 8.5 | other runs of the same evening are here: 14.7 and 16.9 to 19.2, 6.5 and 7.7 |
| The upper ends of three ranges: Qwen's reading 145, Inkling's story 29 and code 35 with a short context | only read from the screen. The log of Inkling here has 21.7 and 25.5 |
| The faster arithmetic of 24 December, 7.7 and 8.0 against 4.5 and 5.8 with AVX2 | the first measurement, only read from the screen. The second, in `qwen38-avx2-in-turns.log`, gave 1.9 times in the story and 1.3 in code |
| Speeds over the first 20 of HumanEval on the M1 Max, and Qwen 3.8 with thinking over all 164 (12.7) | the totals are in `speed.csv`, the length of each reply in `questions.csv`, the times of single replies are not here |
| llama.cpp with Qwen2.5-Coder on the M1 Max, 18.7 and 17.9; BitNet's plain computation there, 28.0 | only the totals were kept |
| Reading in busy hours on the server, 5.3 to 5.5 s for 512 tokens against 6.3 to 6.9 (Qwen), 8.7 against 10.9 after 98,304 tokens, 3.3 against 4.2 (Inkling) | only the times were kept; `checks/tiles.cpp` shows the effect on one core |
| Reading the 127,377 tokens, 37 to 55 minutes | only the totals were kept |
