# Muse Glimmer 1.5 30B on four x86 cores, one stream

> Technical notes of the engine, written while it was built. Seven-character version ids belong to a development history that is not public, and the raw logs of the runs are not in this repository. The overview is in the [main README](../../README.md).

22 December 2026. A small engine of its own for the official INT4 weights of Muse Glimmer 1.5 and its DFlash-2 drafter,
on a cloud machine with 4 vCPU and 16 GB of memory, of which 14.34 GB may be used. No GPU, and no change to any weight of
the model.

The tables that follow first are the history with Meta's INT4 weights. The newest and best results, with a smaller set of weights and more than 131,072 tokens of
context, are in [the weights to use](#the-weights-to-use-1230-gb-in-trellis-codes-with-131619-tokens-in-the-context): 12.44 tokens per second over 40 varied tasks.

| Run: 40 varied tasks one after the other, one stream | Tokens | Seconds | Tokens per second |
|---|---:|---:|---:|
| First version, greedy | 19,859 | 1,605 | 12.37 |
| Present version, greedy | 19,859 | 1,503 | **13.21** |
| Present version, sampled (temperature 1, top-k 64, top-p 0.95) | 19,579 | 1,839 | **10.65** |

Every second counts, also the reading of the prompts. The tasks are code, JSON, edits, maths, summaries, translations, letters, stories,
essays and a second language, with replies of up to 768 tokens. All 40 greedy
replies of the present version equal those of the first one token for token.

| Tokens per second | Code | Edits | JSON | Maths | Open texts | Slowest, middle and fastest 120 seconds |
|---|---:|---:|---:|---:|---:|---|
| Greedy | 19.9 | 17.2 | 24.5 | 20.3 | 11.2 | 6.4, 12.9, 21.2 |
| Sampled | 15.4 | 15.4 | 16.8 | 16.3 | 9.0 | 3.6, 10.1, 16.9 |

A language that the drafter knows less well is the slowest, 6.0 to 7.1 tokens per second in the two texts written in it. 19 tasks have an answer that a program can check, and
17 of them are right in either mode. The other two (`roman`, `distance`) had not finished when they reached the limit of 768 tokens.

Sampling is slower for two reasons. The drafter guesses sampled tokens less often, 4.38 tokens per pass against 4.83. And the host was
busier in the second half: a pass took 326 ms in the median against 303. During one sampled task (`proof`) a file compression ran
beside the engine by mistake and halved its speed. It is counted as it was.

### With 127,377 tokens in the context

| One stream, greedy | Version | Tokens | Rounds | Seconds | Tokens per second | Right answers |
|---|---|---:|---:|---:|---:|---|
| 27 questions about one long document | 2d1b640 | 4,225 | 729 | 301 | **14.04** | 26 of the 26 that can be checked |
| [40 varied tasks](long/README.md) after the document, up to 768 tokens a reply (`tasks127_run.json`) | 4273c62 | 18,225 | 4,019 | 1,791 | **10.18** | 18 of the 19 that can be checked |
| that is: mathematics 17.9, code 19.8, edits of code 16.1, JSON 19.8, 21 open texts 8.4 | | | | | | 10/10, 4/5, 2/2, 2/2 |
| Three free replies of 1,200 tokens (`ask_fresh_open.json`) | 2d1b640 | 3,600 | 1,145 | 440 | **8.18** | |
| that is: a summary, an essay in a second language, an explanation of code | | | 461, 416, 268 | | 6.8, 7.6, 11.9 | |
| The same 27 questions on another host at a busy time (`ask_echo.json`) | 2d1b640 | 4,225, the same | 744 | 437 | 9.67 | the same |
| The same 27 questions, the version before, in two runs (`ask_far_1.json`, `ask_far_2.json`) | 406ab07 | 4,225, the same | 838 | 412 | 10.25 | the same |

The document is prose in two languages and Python code with facts planted at all depths ([long/README.md](long/README.md)). It is read once,
which took 55 minutes, and then kept on disk. The time that counts here is the reading of each question and the reply. The slowest 120 seconds
of the first run had 13.1 tokens per second.

**The disk decides much of this.** Weights and context no longer fit in memory together, so 1.17 to 1.23 GB of the weights are read again in every pass.
A cloud disk serves a file that was written hours ago more slowly than a new one: 0.6 against 2.4 to 3.8 GB/s on one host, where the
same questions ran at 2.3 tokens per second before the file was written again ([how](long/README.md)), and 2.3 against 2.6 GB/s on another. Memory is speed
for the same reason. A loaded tokenizer takes 0.25 GB, and with it in the same process a round took 63 ms longer, so `long/ask.py` leaves it to a process
of its own. The files of the present converter are 88 MB smaller than those of these runs, because it now stores all matrices of the layers as TABLED.

The one wrong task of the 40 is a function that was still being written at 768 tokens. After a short prompt the same tasks run at 13.21 tokens per second with 17 of
19 right. The slowest 120 seconds of the long run had 5.2 tokens per second, the fastest 20.

Open text stays below 10 tokens per second, because the drafter guesses it less well: 2.6 to 2.9 tokens a round in the summary and the essay in a second language, against 5.8 in
the questions. A round takes 384 ms there. The weights need two thirds of it, the attention a fifth, the drafter a tenth.

### The weights to use: 12.30 GB in trellis codes, with 131,619 tokens in the context

25 December 2026. [`rounding/`](rounding/README.md) rounds Meta's BF16 original again. The set described here is the fourth and the best one: 12.30 GB in memory with
the output matrix and the drafter, against 14.21 GB for Meta's INT4, so that it stays in memory beside the context. **It is another rounding of the model and not
Meta's INT4**, so its quality is measured by itself, always against the original. No training is part of it: the codes are found by a search and the few corrections by least squares.

| Distance from Meta's BF16 original, KL divergence x 1,000 of the next token; smaller is closer | This set | Meta's INT4 | First 3-bit set |
|---|---:|---:|---:|
| 8,704 tokens of bare text: prose, code, ten languages (this set − INT4: −17.2 ± 2.0) | **50.6** | 67.8 | 57.3 |
| 5,827 tokens of replies that the model wrote | **32.8** | 40.5 | 43.4 |
| 60 public conversations of [basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) (−2.2 ± 2.7) | **69.0** | 71.0 | 94.8 |
| The same conversations: words that the original wrote and was sure of (0.9 or more) and that get less than half of its odds, in 1,000 | **2.8** | 2.9 | 5.7 |
| Size in memory, GB | **12.30** | 14.21 | 12.95 |

The document of the runs is the older one with two more facts, 131,619 tokens. The set read it itself, in 1,447 seconds (91 tokens per second). Everything counts in the
speeds: the reading of each question, the model's private reasoning and the reply. The runs are in
[`results/runs`](../../results/runs/README.md), as `fourth-set-*`.

| Run behind these 131,619 tokens, one stream | Tokens | Seconds | Tokens per second | Right answers |
|---|---:|---:|---:|---:|
| The 40 tasks, greedy | 18,327 | 1,473 | **12.44** | 18 of 19 |
| that is: code 23.4, JSON 23.2, mathematics 19.2, edits of code 19.1, open texts 10.5 | | | | 4/5, 2/2, 10/10, 2/2 |
| 29 questions about the document, greedy | 4,033 | 298 | **13.54** | 28 of 28 |
| The same 29 questions after the same document with one fact changed, read again from the start | 4,024 | 317 | 12.68 | 28 of 28 |
| [8 programs](long/useful) with hidden tests, reasoning effort 16, greedy | 8,293 | 554 | 14.97 | 8 of 8, all 144 checks |
| Three long replies about the document, greedy | 4,953 | 633 | 7.82 | |
| Six English texts of the 40 tasks, sampled, two runs | 5,838 | 710, 644 | **8.22, 9.07** | |
| The same with Meta's INT4, in turns with them | 5,965 | 1,113, 959 | 5.36, 6.22 | |

The slowest 120 seconds of the 40 tasks had 6.8 tokens per second, the middle 10.8, the fastest 23.7. The one wrong answer is a function that was still being written at
the limit of 768 tokens; nine replies were cut there. 45% of the tokens are private reasoning, so 6.8 visible tokens come per second. In the English texts that is
285 to 314 visible words a minute, against 170 to 197 with INT4. This server's speed changes by a fifth and more from hour to hour, so only the four runs in turns
compare two sets of weights fairly; they ran in busy hours, and a round took 316 to 343 ms with this set and 472 to 541 with INT4, which has to read 1.27 GB from the
disk in every round.

**One fact changed.** The access code near the beginning of the document (position 1,533) was replaced by another one, and the set read both documents from the start. Of the 29 answers only
the two that ask for this code changed, to the new value; 16 of the replies are the same word for word, the others differ in their private reasoning, and one says "9 minutes" instead of "Nine minutes".

**Answers without private reasoning.** The model thinks before it answers. Its answer can be made to begin at once, either straight away (`" to=user<|message|>"` after the word
`assistant`) or after an empty thought (`" to=self<|message|><|eom|><|start|>assistant to=user<|message|>"`). Behind the same document, greedy but for the English texts:

| | With reasoning | At once | After an empty thought |
|---|---:|---:|---:|
| 19 tasks that a program can check: tokens, seconds, right | 5,597, 264, 18 | 2,431, 123, 19 | 2,503, 130, 19 |
| 29 questions about the document | 4,033, 298, 28 of 28 | 522, 62, 28 of 28 | 859, 73, 28 of 28 |
| 8 programs with hidden tests | 8,293, 554, 8 of 8 | 5,308, 254, 6 of 8 | 5,146, 253, 7 of 8 |
| Six English texts, sampled: tokens, seconds, visible words a minute | 5,838, 644, 313 | 4,544, 612, 313 | not run |

So questions are answered in a quarter of the time and programs written in half of it, but one or two of eight programs fail: in both ways the cache with a time limit waits for its own lock
for ever, and at once the order of dependencies reports a cycle wrongly. In English prose nothing is gained, because the plan that the model makes for itself also makes the text easier to draft
(2.9 tokens a round with it, 2.6 without). With reasoning stays the default.

**How long to reason.** The system message names a strength of reasoning. Meta's own template has four of them: low is 8, medium 32, high 256 and xhigh, the default, 512. The runs
above were made with 16. The same 8 programs with other strengths, sampled, short context, three times each up to 16 and once above it
([results/runs](../../results/runs/fourth-set-effort.md)):

| Strength | Tokens of a program before the answer and in it | Seconds until the answer begins, until it is complete | All hidden tests passed |
|---|---:|---:|---:|
| none, the answer at once | 0, 625 | 3, 27 | 16 of 24 |
| 2 | 375, 574 | 32, 51 | 19 of 24 |
| 8, low | 378, 579 | 31, 50 | 20 of 24 |
| 16 | 692, 599 | 51, 70 | 22 of 24 |
| 32, medium | 1,231, 617 | 85, 103 | 7 of 8 |
| 256, high | 4,222, 615 | 290, 306 | 8 of 8 |

One program shows what the reasoning is for: a cache with a time limit that several threads may use. Its easy version calls a function that waits for the lock which the
caller already holds, and hangs for ever. That was the answer at once and with strength 2 in all six cases, with 8 in one of three and with 16 in none. Two of the other failures, with 8
and with 16, are a slip of the pen: `import heap import` in place of `import heapq`. Meta's INT4 weights give this slip odds of 4% and 1.5% at the same places, this set 21% and 61%. It is not
a general weakness: over 400 names of modules and functions of Python this set is as sure as INT4, and see the count of lost words above.

19 short tasks with one answer that a program can check (mathematics, small functions, JSON, edits) need no more than strength 1: greedy they take 145 seconds with it and 306 with 16, and all 19
are right both times. So for questions and small tasks a low strength or none is right on a processor, and for a program that has to work 16 or more. Meta's default was tried on two of
the programs: 1.4 times the seconds of 256. The chat program takes 16 unless it is told otherwise.

**Short contexts**, to compare with what others publish. The 40 tasks by themselves, one after the other, replies of up to 768 tokens:

| | Tokens | Seconds | Tokens per second | Meta's INT4 in this engine |
|---|---:|---:|---:|---:|
| Greedy | 19,671 | 1,281 | **15.36** | 13.21 (22 December) |
| Sampled (temperature 1, top-k 64, top-p 0.95) | 18,177 | 1,191 | **15.27** | 10.65 (22 December, older sampler) |
| that is: code 25.4, mathematics 25.4, JSON 29.3, edits 22.4, open texts 12.6 | | | | |
| Six English texts, sampled | 3,940 | 361 | **10.91** | 9.03 (right after it) |
| Six replies one token at a time, without drafts | 768 | 193 | 3.98 | |

34 of the 38 answers that can be checked are right; the other four are `roman` and `distance`, cut at 768 tokens in both ways as with every set of weights here. Unchanged llama.cpp on the same
machine, in turns with this engine on ten prompts of HumanEval+, prompts included: 2.06 tokens per second with a drafter and 1.21 without, both with files of 3 bits that fit into this memory;
this engine wrote 15.5 with its first 3-bit set ([the log](../../results/runs/README.md#glimmer-against-unchanged-llamacpp)). Meta's 4-bit file does not fit.

**A sample of the document instead of all of it** (`Glimmer.sample`) shortens a round by 12 to 19 ms, 4% to 6%. Its price on the whole model, measured at 6,000 places of the 40
replies against a search that is exact in practice: the usual search is 0.58 away (KL x 1,000), the sample of 1,024 lots 0.94, one of 2,048 lots 0.74. That is small beside the 33 of the
weights. So the chat program uses it with 1,024 lots once a conversation has more than 16,384 tokens (`--sample 0` switches it off); the engine by itself and the runs of `bench/` do not, unless
they are told to. A long document can be read this way, too (`long/prefill.py --sample 1024`). The set read the 131,619 tokens so and then answered the 29 questions so: 28 of 28 right, 14.4 tokens
per second. A reading pass behind the whole document is 5% to 22% shorter with it on this server, in four
measurements in turns on 25 December that differ by what other tenants did; on an M1 Max it is 17%.

### The first set with 3 bits where they are enough

This set was ready in the night to 23 December and is published as [Lemon Drop](https://huggingface.co/Lemonbuds/Lemon-Drop-30B-3bit). Meta's INT4 values, 14.2 GB, do not fit beside this context, and every
pass waits for them. This set has 3 bits for about half of the weights and 4 for the rest: 12.95 GB in all, of which 98% stay in memory (0.27 GB come from the disk in every pass, and nobody waits for them) (the 52 layers 11.2 instead of 12.5 GB,
the output matrix 0.7, the drafter 1.1). **This is another rounding of the model and not Meta's INT4**, so its quality is measured by itself. All runs after the same 127,377 tokens, one stream:

| Run | Tokens | Seconds | Tokens per second | Exact INT4 | Right answers |
|---|---:|---:|---:|---:|---:|
| The 40 tasks, greedy | 18,542 | 1,540 | **12.04** | 10.18 | 19 of 19 |
| that is: code 21.0, mathematics 19.5, JSON 19.2, edits of code 16.9, 18 English texts 10.9, 3 texts in a second language 7.8 | | | | | 5/5, 10/10, 2/2, 2/2 |
| The 27 questions, greedy | 4,334 | 312 | 13.87 | 14.04 | 26 of 26 |
| Three free replies of 1,200 tokens, greedy | 3,314 | 376 | 8.82 | 8.18 | |
| Six English texts of the 40 tasks, sampled | 4,254 | 482 | 8.83 | not run | |

The slowest 120 seconds of the 40 tasks had 6.7 tokens per second, the middle 11.8, the fastest 21.0. A pass takes 292 to 296 ms and a round about 322 ms in a quiet
hour, against 393 ms with INT4. The two columns of speeds are from different days, and the questions ran in a noisier hour, so the difference for them says little.
All speeds count every token that the model writes, its thinking included (`bench/reply_parts.py`). In the 40 tasks 46% of the tokens are thinking, so 6.5 tokens of visible text come
per second (INT4: 43% and 5.8). Eight of the 40 replies were cut at the limit of 768 tokens, with either set of weights. The other 32 ran at 13.4 tokens per second (INT4: 11.4).
**The document itself was read with Meta's INT4 weights in all of these runs**: the keys and values of the 127,377 tokens come from them, the questions and replies from
the new set. So the 26 right answers do not yet show how well this set reads a long document by itself.

| Distance from Meta's BF16 original | This set | Meta's INT4 |
|---|---:|---:|
| KL divergence x 1,000 of the next token, 8,704 tokens of bare text: prose, code, ten languages (difference 10.5 ± 2.0) | **57.3** | 67.8 |
| The same on 14 replies that the model wrote | 43.4 | 40.5 |
| Log probability of right solutions of public tasks: mathematics, code, stories (difference to INT4) | +.009 ± .005, −.002 ± .005, +.035 ± .013 | 0 |

The first line is with the original's output matrix for both, to compare the layers; with their own ones both are about 2 higher.

On the long document itself this set has a higher perplexity than INT4, 27.4 against 21.8 on 28,800 positions. An earlier version of this page called that its known
weakness. Measured against the original, it is not a loss:

| The first 9,600 tokens of the document | Meta's BF16 original | This set | Meta's INT4 |
|---|---:|---:|---:|
| Perplexity | 30.3 | 27.8 | 22.9 |
| The next token of the text is the first choice | 38.5% | 38.7% | 39.9% |
| Same first choice as the original | | **76.3%** | 74.8% |
| Mean difference of the log probability from the original's | | **.613** | .675 |

The original predicts this text least well of the three. INT4, which Meta trained, is the one that moved away from it, in a direction that suits the text. This set is
the closer one to the original in each of ten blocks of the 9,600 tokens. The original ran layer by layer in a separate program, because its 60 GB do not fit into
memory. To check that program, it also ran with INT4's weights: on the first 1,024 tokens it gives a perplexity of 28.2 where the engine gives 28.0, and the mean
difference of .123 is what two ways of rounding the keys and values give anyway.

## Try it

```sh
python3 src/setup.py ~/glimmer
```

This looks at the computer, builds the engine for its processor and tests the kernels, fetches Meta's own 4-bit weights and their drafter (17 GB) in the engine's format and the
drafter's [small output matrix](#how-it-works) (0.1 GB, from a published 3-bit set, for every version of the model the same), and opens a conversation of up to 131,072 tokens in
the terminal. It needs Linux or a Mac with an Apple processor, a C++ compiler and 24 GB of memory, and changes nothing outside that directory. An interrupted download goes on where
it stopped, and when everything is there the same command opens the conversation at once. It was tried on the Xeon of this work with one layer of the model, with an interruption,
and gave the same bits as the weights of the runs below. On an M1 Max it had everything ready after 15 and a half minutes.

A computer with 16 GB needs the 3-bit weights. `python3 src/setup.py ~/glimmer --set Lemonbuds/Lemon-Drop-30B-3bit` fetches [the first set](../../models/lemon-drop-30b-3bit/README.md), 14.5 GB, instead of Meta's version, and checks every file
against the published checksum. The fourth set is not published yet; [rounding/convert.py](rounding/README.md) makes it, a night on this Xeon. To publish one, put the directory that
`rounding/pack.py join` writes into a repository there: `index.txt`, `weights.bin` and the tables beside them, each file as it is.

## How it works

**The stream of weights is the limit.** One pass of the model reads 13.6 GB of weights, whatever the number of positions
in it. Plain decoding takes one token from each pass and gets at most 3.8 tokens per second. So the engine does two things: it brings a
pass close to the time that the memory needs, and it takes about five tokens out of each pass.

**A core reads from sixteen places at once** (`src/codes.h`). One sequential stream per core is limited by how far ahead the
hardware prefetcher runs, 12.6 GB/s here. The rows of an AMX tile therefore lie in sixteen parallel streams, a tile load collects one
line from each, and lines are asked for in advance. Reading that way reaches 17 GB/s, and the whole kernel 15.

**One byte holds two weights, and AMX multiplies both at once** (`src/sweep.h`). The byte is `code(n) + 16 * code(n + 16)`. Two
sums, one over whole bytes and one over their low halves, give the exact integer sums of both outputs. Nothing is unpacked in
the fast format, so a 16-position pass keeps up with the memory. More than 16 positions go over pieces of the weights that stay in
the second-level cache while the next piece arrives.

**Reading a long text unpacks the 3-bit weights once** (`src/wide.h`). A text is read in passes of 96 positions. A block of weights is unpacked into the
first-level cache, and all 96 go over it while it lies there. Their activations stream past from the second-level cache with an instruction that leaves no
copy in the first level (TILELOADDT1), because that copy would push out the weights. A tile product then takes 34 instead of 58 ticks of 2.1 GHz on a quiet
core, and 71 instead of 98 on one that is shared with another tenant. The 4-bit weights gain nothing from this: they are multiplied as they lie in memory.
On 24 December two steps made it faster again, with the same bits. A tile product leaves a core 16 cycles for everything else: unpacking, the conversion of sums, prefetches.
With every place in memory known to the compiler and all pointers, tables and scales in registers, a block takes 583 instead of 713 nanoseconds (four threads, weights from memory).
And the last matrix of a layer has 78 groups of inputs, whose activations, 1.9 MB, do not stay in the second-level cache. It is now done in stretches of 26 groups.
A pass of 96 over four layers in trellis codes, a short context, takes 44.6 ms instead of 51.0.

That was half of it. In the whole model a block of this matrix still took 27% longer than one of the others, because each core did it in 13 pieces and so fetched all of its
activations 13 times a layer from the cache that the cores share. Since 25 December the first half of a core's part is one piece: all of its outputs over the first stretch, then over the
next, while the last blocks of a stretch already ask for the activations of the next one. The other half stays in small pieces, which a core that is done early can take over. The
matrix is 9% to 15% faster in the whole model, a reading pass behind 131,619 tokens 1% to 4%, old and new in turns, with the same bits.

**Without tiles the weights are taken apart in registers** (`src/direct.h`). For AMX a quarter of a block is unpacked to memory and multiplied there, because tiles are loaded from
memory. Other processors do not need that detour: a vector of symbols is loaded from where it lies, taken apart and multiplied at once with as many positions as there are registers
for their sums. A pass of 5 positions over four layers of the 3-bit set takes 12.0 ms instead of 17.3 with AVX-512, close to the 10.9 of AMX: up to about five positions the memory
sets the pace there too. With AVX2 it takes a fifth less time. A byte `l + 16 h` goes into the products whole, and the sum of `l` comes off at the end, which saves two of the three
steps that take it apart. That needs an instruction that takes unsigned weights (VNNI). ARM's takes signed ones, so there the top bit of every byte is turned over when the weights are
loaded (`TURN` in `src/codes.h`). The products are written in assembly: clang changed their order, and then each one waited for the one before it. While a thread multiplies a block it
asks memory for the block after the next one, at an even pace: to ask for all of its lines at once takes 4% to 13% longer (`bench/fetch_speed.cpp`, AVX-512, 1 to 8 positions). The
attention over short contexts, too, works out only the rows of its tiles that hold a query (`tile_rows`).

**Six formats, and the engine chooses between two of them when it loads.** The first three are those of Meta's INT4 weights:

| Format | Bytes per 4,096 weights | Gives back Meta's INT4 exactly | Used for |
|---|---:|---|---|
| PACKED, 4 bits | 2,097 | yes | everything that memory has room for |
| TABLED, 7 bits for a pair of weights and a list of rare pairs | about 2,022 | yes | the files, and what does not fit as PACKED |
| COARSE, 3 bits | 1,585 | no | the drafter only |
| BOOK, 3 bits: 6 bits choose one of 64 pairs of values | 1,561 | | sets [rounded from BF16](rounding/README.md), beside PACKED |
| TRELLIS4, 4 bits | 2,081 | | sets rounded from BF16, from 24 December on |
| TRELLIS3, 3 bits: 6 bits for two weights | 1,569 | | the same |

**In a trellis code a weight is the sum of two numbers from two tables**, one for its own index and one for the index of the weight four inputs before it. So it can have 256 values though it takes 3 or
4 bits, and the rounding looks for the best way through all of them, which leaves a quarter to 40% less error than BOOK and PACKED have at the same size. In memory they lie like BOOK and PACKED, and the
weight four inputs before is the same place in the row before, so decoding takes one more table lookup and one addition. The inputs of such a matrix are mixed right before they are rounded to 8 bits (a
Hadamard transform over 16 numbers, four additions each), which makes the error of that rounding five times smaller. A pass over a mixture of both formats of the size of the 3-bit set takes 1% longer
than with BOOK and PACKED for 4 positions, 5% for 8, 3% for 16 and 7% while a text is read (`bench/machine.cpp`, this Xeon, the times vary by about 10%).
The drafter stays in BOOK and PACKED. In trellis codes it foresees as much, 4.480 against 4.487 tokens a round at 1,285 places of 14 replies (difference -0.007 ± 0.018,
`bench/draft_quality.py`), and a draft takes 1.1 ms longer, 29.6 against 28.5 in three runs of each in turns.

It measures the free memory and the disk. If the disk is fast, up to 52 matrices (the attention outputs, 14 MB
each) stay in the file and are read again during every pass, which makes room for more PACKED matrices. On a slow disk
fewer are streamed and more stay TABLED.

A thread of its own reads them (`src/stream.h`), up to three matrices ahead of the one in use, past the system's file cache and in many requests at a time: asynchronous ones (`io_submit`) on Linux, as many threads as
requests elsewhere. A thread that has to wait for a matrix looks out for it for 50 microseconds and then sleeps, and in passes made of stages all others sleep with it. Before, they looked out
all the time. On the M1 Max the fast cores were then busy with waiting, at the highest priority, while the threads that read had to do with the slow ones, and the disk gave 3.4 to 3.6 GB a
second where one plain reader had found 4.8 when the engine opened. Now the threads that read have the same priority, and those that wait leave the processor to them and to other programs.
`bench/disk_speed.cpp FILE` measures which size and number of requests a disk likes, with such threads beside it. An M1 Max beside other programs, GB a second in two runs of each:

| Requests | Eight threads that wait look out | They sleep |
|---|---:|---:|
| 512 KB, 8 at a time | 5.2 to 6.2, eight cores busy | 5.6 to 6.4, one core busy |
| 512 KB, 16 at a time, and 1, 2 and 4 MB, 8 at a time | | 6.7 |
| 8 MB, one after the other | | 4.5 |

So a Mac is asked for 1 MB at a time, eight times at once.

**Free memory on a Mac.** What macOS calls inactive memory belongs mostly to programs that are open. Until 24 December the engine counted it as free, and when it opened with
15 GB of weights beside other programs that needed the room, macOS came into critical memory pressure within ten seconds. Now it counts free pages and file cache only
(`free_memory()` in `src/glimmer.py`), leaves an eighth of the computer's memory to macOS, which keeps about that much for itself, opens with the matrices that have room in the rest, and takes
the others 1 GB at a time while macOS reports that it is not short of memory, up to three quarters of the computer's memory in all. Until then every pass reads them from the disk.

**With very little memory** every matrix of the layers may stay on the disk, except keys and values: first the outputs of the attention, then queries and gates, then the matrices behind gate
and up, then gate and up themselves, only as many as are needed, and spread evenly over the layers. What cannot leave takes 4 GB with a context of 131,072 tokens and 3.3 to 3.5 GB with 32,768. Before the
end of 24 December only the first three kinds could, 5.7 of INT4's 14.2 GB, so the engine insisted on 10 to 11 GB. On a Mac with 16 GB of memory and other programs open that was too much: Lemon Drop
wrote 0.4 tokens a second there, and macOS wrote about 300 GB to the disk within 16 minutes, because the weights went out and came back in every pass. Now the weights that have no room are only read, and a pass takes as long
as the disk needs. By calculation (small models have been tested with everything on the disk, the whole one has not run like this on a Mac yet):

| Free for the engine, context of 131,072 tokens | INT4 (14.2 GB): read in every pass | at 6.7 GB/s (M1 Max) | Lemon Drop (13 GB) | at 6.7 GB/s |
|---:|---:|---:|---:|---:|
| 12 GB | 4.3 GB | 0.6 s | 3.0 GB | 0.4 s |
| 10 GB | 6.6 GB | 1.0 s | 4.9 GB | 0.7 s |
| 8 GB | 8.7 GB | 1.3 s | 7.3 GB | 1.1 s |
| 6 GB | 10.8 GB | 1.6 s | 9.2 GB | 1.4 s |
| 5 GB | 11.9 GB | 1.8 s | 10.2 GB | 1.5 s |

A pass brings about three tokens of prose or seven of code. If even the least takes over 1 GB more than is free, the engine does not open and says how much is missing.

**Memory for other programs** (`src/give.h`). That plan is made when the engine opens, but people start other programs later. A pass reads all weights, always in the same
order. If one gigabyte is missing, a system that takes the memory that has not been used for longest takes just what the pass needs next, and nearly all of the weights go out and come
back in every pass. So the engine asks before every pass how much of its memory the system holds elsewhere (compressed on macOS, in the swap file on Linux) and how much came back during the
last one. If much came back in about three passes in a row, it gives up memory by itself: on Linux what is in the swap file, on macOS a quarter of what came back, and twice as much if that
was not enough within 20 seconds. Some matrices leave the memory, spread evenly over the layers, first those that are streamed anyway, then queries and gates, then the matrices behind gate
and up. The four places that the reader fills in turn count as well, so more leaves than is missing. That takes 1 to 10 ms, and from then on every pass reads these, and no others, from the
disk while it works on those before them. If macOS calls its memory critical, 4 GB leave at once. They come home when the disk holds the passes up, after 2 to 5 seconds without trouble: into
half of what is free beyond an eighth of the computer's memory, which macOS keeps free itself (on Linux 1.6 GB), and beyond the level at which trouble began the last time. If nothing is free but macOS reports
that it is calm, 1 GB comes home all the same. macOS then puts away what other programs have not used for long. If it takes the engine's memory instead, that gigabyte leaves again, and the
next try comes after 30 seconds, then after twice as long each time, ten minutes at most. A thread of its own brings them home while the passes still read them from the disk, because macOS
may take four seconds to make room for a gigabyte. They change over between two passes, in some milliseconds. What a pass computes stays the same, bit for bit.

The decision alone is in `src/balance.h`, without an engine, so that `src/test_balance.cpp` can play whole runs to it. One is the memory of an M1 Max, recorded while the rule before
this one was at work there (the recording is not in this repository). That rule gave 1 GB after a single pass in which much came back, and then waited 5 seconds, 20, 80, up to an hour before it took anything. But
whatever lies idle for a while is compressed even on a calm Mac: the drafter and the output matrix while a text is read. When the reply began they came back, once, and the engine took that for
a shortage. It gave away nearly everything within ten minutes, and left it on the disk while 8 to 10 GB were free. From the recording one knows what the other programs left at any time, not
what macOS would have done if the engine had asked for more, so both ends are played. The engine needs 12.6 GB there to have all weights in memory:

| Engine in memory, mean over 19 minutes | GB | Stories, tokens a second in this model of the Mac |
|---|---:|---:|
| As recorded, with the rule before | 6.3 | 2.4 (measured) |
| The new rule, if nothing of the other programs can leave | 8.6 | 4.3 |
| The new rule, if 2 GB of them have not been used for long | 10.4 | 6.5 |
| The new rule, if 4 GB of them have not been used for long | 11.7 | 8.4 |

On a Mac what left did not reach the other programs until 25 December. All matrices lay in one large region, and one that left was replaced by new pages. But macOS keeps the pages of a
region until nothing of it is left. `bench/giving_back.cpp` on the M1 Max, three quarters of 28 pieces given back, 573 MB:

| How | Came free for all programs |
|---|---:|
| Parts of one region, new pages in their place: the engine before | -2 MB |
| Parts of one region, `madvise` with `MADV_FREE` or `MADV_FREE_REUSABLE` | -41 and -2 MB |
| Each piece a region of its own, new pages in its place: the engine now | 570 MB |

So the weights stayed in the system without an owner. It compressed them, although they cannot be compressed, was short of memory because of them, and took more from the engine, which gave
back more. All runs on that Mac in which matrices left the memory were slowed
down by this fault (table below). Now each matrix that can leave has a region of its own there. In the first run of the whole model with that, 2.4 GB that left were free for the other
programs within the ten seconds between two samples.

**Held memory** (`--hold` in `src/chat.py` and `bench/whole_model.py`, `Glimmer.hold()`, off unless asked for). A system that is short of memory takes it where it finds it, and a model that
reads all of its weights in every pass is the one that loses most by it. With `--hold` the system cannot take the matrices that are at home, the work space and the filled part of the context
(`mlock`). Other matrices come home even while macOS is short of memory, 1 GB every 5 seconds, as long as 10 GB of the disk are free and that brings macOS nowhere near critical. When it
calls its memory critical they leave again, 4 GB before every pass. The other programs pay for it: what they have not used for long goes to the disk, and they are slow for a moment
when somebody comes back to them. So far this has run on small models, on Linux and with a made-up system, not on a Mac.

**Memory that fades** (`--fading` in the same two programs, `src/fading.h`, for macOS, off unless asked for) is the opposite. The weights are on the disk already, but a system that is short of
memory does not know that. It compresses them, which makes nothing of them smaller, writes them to a file of its own and reads them again in the next pass. For things that can be made again
macOS has another kind of memory, which it calls purgeable: it takes a whole piece at once, writes nothing, and the program finds out when it wants the piece back. With `--fading` the matrices
of the layers lie in such memory, all but the keys and values. A pass makes sure of a layer's matrices when it is still two layers away, reads again what is gone, and lets them go when it has
moved on to the next layer. So most of the weights may go at any moment, and nearly all of them while nobody asks the model anything: a program that is opened then has its memory at once, and the
next reply waits some seconds for the disk. If the system takes weights in two passes in a row, as much leaves the memory for longer, as above, because the reader is ahead of a pass and this
is not. Only the passes in stages (below) ask layer by layer, so without them the engine makes everything safe first. So far this has run on small models only, on Linux, with a
pretended system that took one matrix of 40, one of 6, and all of them.

**Integer products are exact, and every sum of floats has one fixed order.** Activations are 8-bit, with one scale per position
and per group of 256 inputs. Sums run in the same order for any number of positions in a pass, any format and any shape of the draft
tree. A position therefore gets the same bits in a pass of 1, 16 or 96.

**Draft trees.** The drafter proposes 64 words for each of the next 15 positions, and scores them again after the word that a branch has before them. The most
probable nodes, at most 15, form a tree. One pass of the model checks all of them and the pending token: up to 16
positions, one AMX tile of rows. The walk through the tree picks each token exactly as plain decoding would, so a wrong draft costs time
and never changes the text. The tree gets the size for which the tokens to expect, less what the pass costs, are most. The engine measures that cost in every round (`Cost` in `src/glimmer.py`),
because it depends on the machine. With AMX a position adds 0.3% to a round, or 1.3% with 128K tokens of context. Other processors take little longer for four positions than for one,
because they have to fetch the weights either way, and pay for every further one: an M1 Max behind 128K tokens takes 162, 222, 370 and 682 ms for 1, 4, 8 and 16 positions. So the time is a line
with bends at 4 and at 8 positions, and a round counts by its time against the rounds just before it, because other programs make all sizes slower. By 6,889 recorded rounds of 34 replies
and the pass times of five kinds of processors, these trees are at most 1.3% behind the best that a choice of sizes can do. Before, a node got in while its probability was worth one fixed
share of the round. Against that rule they write 0.3% to 2.4% more tokens a second without AMX on a quiet machine and up to 5% more beside other programs; with AMX as many, and up to 1.4% more
beside other programs (calculated, not timed).

Where weights come from the disk in every pass (below), a pass waits for them whatever its size, and what it computes meanwhile costs nothing. So the time that the disk needs is learnt apart
from that of the positions, and a tree grows until computing takes longer than reading. In the runs on the M1 Max that read 5.7 GB a pass, a version without this rule stopped at 7 nodes: it had
learnt that a pass takes long and believed that every node made it longer in proportion. By the same recorded rounds the rule brings 13% to 16% more tokens a second in prose and 3% to 4% in code
when the disk needs 1.4 seconds for its part of a pass, 3% to 7% in prose when it needs 0.4, and nothing below 0.2 (calculated, not timed).

Small trees do not need
the drafter's 15 words either, and without AMX each of its 16 positions takes as long as a tenth of a position of the model. So there it fills only two levels more than the last trees
had (`Reach`), mostly 5 to 7 positions: with 6 instead of 16 a draft takes half the time (26 instead of 53 ms with AVX-512, 140 instead of 283 with AVX2), and its trees hold 1% to 2%
fewer right words (117 places in 40 recorded texts, English prose and code, 3 to 5 nodes, standard error 1.6%). The text stays the same. With AMX it takes 22 instead of 24 ms, which is not worth it. The drafter is too sure of itself, and dividing its scores by 1.5 gives 4% more tokens per pass.

**Sampled replies are drawn with numbers that the drafter knows.** A draw takes the word with the highest sum of its log probability and a random number of its own
(Gumbel noise), which draws every word with exactly its probability. The numbers depend on the seed, the place in the text and the word alone. So they are known before
the model looks at the place, the drafter adds them to its scores with a weight of 0.42, and it guesses the draw and not only the text. The reply is the same with any
drafts and with none. The weight was fitted on six recorded sampled replies (`KNOWN` in `src/glimmer.py`). Replayed on these replies, with numbers that give just these
texts, it brings 4.6% more tokens a round (standard error 0.3), where the full weight of 1/1.5 brings 2.4%. They are 1,333 tokens, most of them code, maths and
exact tasks. The whole model has not been timed with it yet: the sampled run in the table above drew in the old way. The same idea was published this month as Zero Entropy
speculation ([Yau et al.](https://arxiv.org/abs/2612.25280), 1.09 times the speed of a draft tree of the same size on this model and an H100) and as DICE
([Zeng and Zanette](https://arxiv.org/abs/2611.27891), whose rule for the weights is the one used here).

**An option: a draw with a price** (`Tilted` in `src/glimmer.py`, `--price` in `src/chat.py`, off unless asked for). It is not exact sampling, but the change is bounded and
measured. After a pass the model's own probabilities are known at every node of the draft tree. A word that the tree has gets a bonus before the draw: the price times the tokens
that it brings, itself and those that probably follow it. So a word that lost the draw by a hair is taken if it saves a round. No token gives up more than the price in nats for
every token that it brings, and no word becomes more than exp(price * tokens) times as likely. The trees know the random numbers of the draw, as those of the exact draw do.
The table is computed and not timed: 5,877 recorded rounds of 30 English replies after 127,377 tokens of context (temperature 1, the first 3-bit set), drawn again with fresh
numbers and with the model's own probabilities along the recorded text; where a tree went elsewhere, with those of the recorded tree or the drafter's guess.

| Price, nats a token | 0 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---:|---:|---:|---:|---:|
| Tokens a round, creative writing and prose (22 replies) | 2.74 | +1.8% | +3.6% | +5.2% | +8.0% |
| Tokens a round, code (8 replies) | 5.07 | +3.2% | +5.8% | +7.9% | +9.9% |
| Divergence from the model's probabilities, nats a token, writing and prose | 0 | 0.0007 | 0.0030 | 0.0068 | 0.018 |
| The same, code | 0 | 0.0022 | 0.0078 | 0.016 | 0.033 |

The standard error of the gains is about a tenth of them for writing and a fifth for code. For comparison: on replies of this kind Meta's INT4 weights are 0.0405 nats a token away
from the BF16 original, and getting 3.6% more speed from smaller weights costs about 0.007. The recorded draws themselves, with their own trees and numbers, give the same gains
within the error. Two earlier versions of this option were worse: until 24 December it took the divergence for that of trees that do not know the numbers and gave a bonus to a
word that ends the reply; then for some hours it had such blind trees, which lose 3 to 4% of the tokens again. The divergence that the sampler adds up
(`spent`) is still that of blind trees. In this test the real one was 5 to 30% smaller, but where the drafter thinks too much of a word it can be larger.

**The drafter's words in two steps.** Its words get their scores from the model's output matrix, 202,048 rows or 0.69 GB, which took 12.6 of the 33 ms of a draft.
Now a small matrix looks first (`src/words.h`): all words, but only in the 832 directions that carry 95% of the energy of their scores on the drafter's states,
with 8 or 4 bits a number, 98 MB. The sets of 128 words that hold one of its best words get their exact scores, 6% of the matrix, and the two steps
take 3.6 ms. Best means the first 48 words at the first four levels, 24 at the next four, 12 at the others. The directions come from 155,440 states of
the drafter on other texts than those tested (`src/make_draft_head.py`). Without that file, `draft_head.bin`, every word gets its exact score. It suits every version of the model,
because it only chooses the words. Meta's 4-bit version did not get it from `src/setup.py` before 24 December.
In 499 recorded rounds of free text after 127,377 tokens the exact first word of a level was missed at 0.3% to 0.6% of the places. The trees of these rounds would have
got 3.10 tokens a round with the 16 fixed candidates a level that the engine used before, 3.18 with 64 and exact scores for all words, and 3.17 with the
small matrix (standard error of the differences 0.02). This is a simulation on the recorded rounds; the full model has not been timed with it yet.

**The drafter's own layers.** Its attention runs on the routine of the local layers (below), with the keys and values of a pair of heads in one pass.
Each thread keeps its quarter of the channels from one step to the next, so a layer has six barriers fewer, and the small matrices of the convolutions are shared through
the same queue as the large ones. In turns on a model with four layers a draft took 34.0 instead of 36.3 ms. The squared error of the attention against double precision is
at most 1.3e-6, before it was 3e-6. The drafter only decides how many words a pass brings, so the text stays the same. The full model has not been timed with it yet.

**Copies from what the drafter cannot see.** The drafter sees the last 2,048 positions. In a long context the model often quotes what stands further back,
such as a name, a sentence or a line of code. `Echo` in `src/glimmer.py` looks for the end of the text, and for every path in the tree, in that part of the context. What followed there
enters the tree beside the drafter's candidates, and the longer the match, the more it counts. How much was fitted on 1,018 recorded rounds
after 127,377 tokens: 11% to 12% more tokens a round. A copied token is a draft like any other, so the text does not change. In a long context every position of
a pass costs time in the attention, so nodes that are unlikely to pay for themselves are left out.

**The drafter sees its whole window, the end of a document too.** When a conversation begins after a long document, the end of it still fills most of the drafter's window of
2,048 positions. In short contexts 1,500 tokens of other texts before a conversation had cost 3.5% of the accepted tokens (336 places, standard error 1.4%), so for a
few hours of 23 December a rule hid the message that the window cuts. After 127,377 tokens that is wrong, all the more as document and
question are often one message. 43 recorded replies, gone through again with the drafter seeing less than in the run itself, tokens a round against that run:

| The drafter sees | 6 sampled texts | 18 greedy texts | 10 sums | 5 programs | 2 JSON extractions | all, 20,918 tokens |
|---|---:|---:|---:|---:|---:|---:|
| only the reply | -3.3% | -3.2% | -20.6% | -12.5% | -19.8% | -5.6% ± 1.0 |
| the question and the reply | -1.3% | -1.0% | -7.4% | -4.2% | -7.6% | -1.8% ± 0.4 |
| from 1,024 tokens before the reply | -1.2% | -1.1% | -6.4% | -1.8% | -5.2% | -1.5% ± 0.3 |
| the same as in the run (4 replies) | | | | | | -1.6% ± 0.9 |

The last line is what going through a reply again costs by itself. Features of the same words computed without the document before them are no better either (-2.4%). So the
document does not disturb the drafter.

**The cores share the work of a step.** Each has its own part of a matrix, and one that finishes early takes pieces from the
fullest part. On a shared cloud host a core can lose half of its speed for a while, and the others then do more.

**Tiles are loaded late and set free early** (`tile_free` in `src/tiles.h`). On a shared cloud host a stranger often uses the other half
of a core. This half then seems to have places for the contents of only a few tiles, and products wait for one of them. Two rules help: a tile
is loaded just before its first product, and set to zero right after its last one, inputs and weights included. The numbers stay the same bit for
bit. Both orders in turn, four threads, the middle of 8 to 24 seconds, sorted by the state of the core before and after each piece of work:

| nanoseconds | quiet core, before and now | beside a stranger, before and now |
|---|---|---|
| Reading, 8,192 weights of 3 bits for 96 positions | 605, 611 | 1,734, 1,166 |
| Writing, the same for 9 positions | 222, 221 | 338, 297 |
| Search of a long context, 4 queries and 64 slots, with 1 position | 266, 261 | 363, 307 |
| The same with 9 positions | 125, 125 | 188, 157 |
| Local layers, the same piece, 9 positions | 17.4, 17.5 | 32.7, 26.8 |
| The drafter's small output matrix | 5.0, 4.9 | 9.8, 7.5 |

Eight empty instructions after each tile instruction, which help a loop of nothing but products, brought nothing more here: there is other work between
the products already. The finding comes from the ternary engines, with a program that shows it: `checks/tiles.cpp` in
the [engine for ternary models](../ternary/README.md). The loop of the sample (below) had to wait until 25 December: a first try of
this order was a fifth slower on a quiet core. With each load right before the first product of its tile, and not two or three products ahead, it is as fast as before there, and 4% to 10%
faster beside a stranger with 4 to 16 positions.

**The global layers read a long context in 8 bits** (`src/far.h`, for contexts above 32,768 tokens or on request). 39 of the 52 layers see
only the last 2,048 positions and keep them in a ring. The other 13 see everything, and after 128,000 tokens their attention costs as much as
the weights. A score there stays an integer until it is an 8-bit weight: its distance from a reference is the index into a table of 64 powers of
two. The few weights above the reference, 24 to 54 a query, are computed exactly. 16 queries against 64 positions take 541 cycles that
way, read from main memory, where the first version of the [128K work](long/README.md) took 2,060. For that, all positions of a head share one grid per dimension.
When a later text has larger numbers, the grid becomes coarser and the older positions follow, so nothing is ever cut off. What they were before is
kept (up to 16 MB, and only while the context can still go back that far), so a second question behind a document finds the bits of a document that was just read. The newest 512
positions stay in 16 bits. Two cores share the positions of a head, and a core that has finished takes over queries of the one with the most work left.
At a busy time that cuts the attention from 152 to 121 ms a pass.
Tile products, tile loads and the vector work for the weights run at the same time, but only when none of them waits for another. So a tile is loaded two or three
products before its use, and the weights are made from scores that are two steps old. A weight above the reference is looked for in its column of scores, because the
positions of a head often meet at the same slot. With real keys and queries of one layer that takes 6% to 9% less time than before, with the same bits.

**Without tiles that search leaves out what is zero** (`src/far_plain.h`). Behind a long context nine of ten weights of a query are 0, and only a fifth of the steps of four slots have one
(counted over 37,000 slots of a real layer). Every query gets a list of its steps, and the values of the others are not looked at. Tiles gain nothing from that, because copying the
other values together takes the time that is saved. And no work goes into the rows of a tile that hold no query. Milliseconds for one thread over 36,864 slots of real keys, values and
queries, with tile products in software and now, with the same bits:

| Processor's instructions | 1 position | 3 positions | 5 positions | 16 positions, half the slots |
|---|---:|---:|---:|---:|
| AVX-512 with VNNI | 1.61, 0.65 | 3.12, 1.52 | 4.57, 2.54 | 6.17, 4.82 |
| AVX2 with VNNI | 2.52, 1.19 | 5.03, 2.76 | 7.26, 4.51 | 9.78, 8.17 |
| AVX2 | 6.38, 2.20 | 12.66, 5.90 | 18.96, 9.54 | 25.66, 17.02 |

On Apple's processors the scores, half of all products, come from the matrix unit that each group of fast cores has beside it (`src/apple_unit.h`). It takes 32 queries and 64 slots at a
time and adds the products up in 16 bits. The sum over half of the dimensions always fits if the lengths of the keys and queries are small enough, which is known before, and otherwise the
core works the scores out. The results are the same bit for bit, in an emulator that stands in for the unit and on an M1 Max. There the threads work 38% less for that search with four positions and 48% less
when a text is read.

Now the unit makes most of the sums over the values too (`src/far_apple.h`), for up to 64 queries at a time, so keys and values are read and arranged once for all of them. Four of five
weights are 0, and the unit would multiply those as well. So slots without any weight are left out, and where fewer than 4 of 64 queries want one of four slots, the core adds these up as
before. A sum has 16 bits there. So every step of four slots adds its weights, times half of its largest value, to a bound of each query's sums in the present product. Where that gets too
large, the core takes this query's part of the step, and when it has taken 40 parts the next product begins. All these sums are whole numbers, so the results stay the same bit for bit
(`src/test_far_apple.cpp`: 77 calls with up to 256 queries and numbers that are made to cause trouble).

The first version (b53a48c) handed whole blocks of four units over and took the unit with the most weight out where the sums could get too large. On the M1 Max it searched behind 131,040 tokens in
2.8 ms of a thread's time for a layer and 4 positions, instead of 3.7, and in 10.1 instead of 11.9 for each 16 of the 96 positions of a pass that reads ([log](../../results/runs/glimmer-m1max-search-first.log), beside
other programs). That was less than hoped for: with the queries of six real heads at a depth of 126,976 a core executed 1,600 to 2,900 instructions for 4 queries and 64 slots, three times as many as
planned (counted in an emulator that stands in for the unit). Now it is 1,200 to 1,700 with 4 positions, 23% to 41% less, 17% to 31% less with 1 position and 42% to 58% less with 8 and 16.

On the M1 Max (e98af74, [log](../../results/runs/glimmer-m1max-search.log), beside other programs) this version searches in 251 ns for 4 queries and 64 slots with 4 positions and eight threads, where b53a48c took
278 to 295 half an hour before, with made-up queries whose weights are spread like those of real ones. With 1 position it takes as long as before, 556 against 552: there a thread waits for keys and
values from memory most of the time. Whole passes behind 131,040 tokens, old and new version in turns, two runs each: 1% to 2% shorter with 1 and 32 positions, 4% with 4 and with 16, the same with 8,
and 3.6% when a text is read. The model of these passes is made of random numbers, and its attention is sharper than a real one: by calculation 1 of 400 old slots has a weight, instead of 1 of 4, so
there is hardly a value to add up. The real model has not been timed with it. Two settings follow from this run: the unit takes a step from 4 of 64 queries on instead of 8 (1.5% less for the search with
4 and 16 positions in 9 of 9 rounds), and the search asks for no lines ahead on Apple's processors (2.4% less with 1 position in 9 of 9 rounds, no difference with 4).

**A sample of the long context does as well as all of it** (`src/halves.h`, `src/sample.h`, `src/sample_pass.h`; an option, `Glimmer.sample()`, that the chat program uses;
its price on the whole model is given with the results above). Behind a long context the weight of a query lies on nearly all old slots, a little on each. None can be left out unseen, but they need not all be added up. The total
weight of a query is cut into 1,024 lots. A slot with a third of a lot takes part once in three times, and then for a whole one. A slot of a lot or more always takes part, with its exact
weight. On average that is right. The odds come from the upper four bits of the keys, a quarter of the bytes, which know a weight within about half a nat. Those are read for all slots, and
of the rest only what is taken: 407 slots of less than a lot and 77 others for a real query behind 126,976 tokens. Slots of less than a lot all count the same, so the upper four bits of
their values are added up as whole numbers. Whether a slot takes part is settled by a number that it has for good: multiples of the golden section, from another start for every unit of 64
slots, or a text that repeats in step with them would be misjudged. So a result depends on the context and the query alone, not on the other queries of a pass, the threads or the kind of
processor. The method is that of the [engine for ternary models](../ternary/README.md) (`bonsai/older.h`).

The table has the error on about 360 real queries of three global layers behind 126,976 tokens, against all slots in 8 bits and floating point, and the time of the search for the 26 heads of
keys of a pass of 9 positions, with AMX and four threads. The search through all slots has an error too, from its weights of 8 bits.

| | Squared error of the output, relative | Total weight | Time, median |
|---|---:|---:|---:|
| All slots | 4.9e-4 | -2.5% ± 4.0% | 41.5 ms |
| A sample, 512 lots | 1.3e-3 | | |
| 1,024 lots | 5.7e-4 | +0.1% ± 2.1% | 22.3 ms |
| 2,048 lots | 2.5e-4 | | |

Processors without tile instructions have their own kernel for it (`src/sample_plain.h`). Nanoseconds for four queries and 64 slots with 4 positions a pass, made-up keys and queries that take
as many slots as real ones, four threads (`bench/search_speed.cpp`), all slots and by a sample:

| AMX | AVX-512 with VNNI | AVX2 with VNNI | AVX2 |
|---:|---:|---:|---:|
| 134, 50 | 257, 136 | 420, 253 | 860, 657 |

On Apple's processors the cores have to share their time between the products and the rest, and gained little (37 and 29 ns with eight threads). There the products now come from the matrix unit
beside the cores (`src/sample_apple.h`). Its sums have 16 bits, which is too few for some scores. So a score is cut in two sums, and a bound says how large they can be: a sum that has left 16
bits comes back from the other side and is found where no right one can be. Then the cores work out these 32 queries and 64 slots again, 4 times in 1,000 with real keys and queries. The
numbers are the same. On the M1 Max, with eight threads beside other programs, it takes 18 ns with 4 positions a pass and 14 with 16; by the cores alone it is 29 and 28, and the search
through all slots takes 37 and 36. A pass of 52 layers with made-up weights behind 131,040 tokens (`bench/machine.cpp`, medians) then takes 194 instead of 220 ms with 4 positions, 327
instead of 432 with 8, and 2.45 instead of 2.94 seconds while it reads 96.

**The local layers beside a long context** (`long_begin` to `long_means` in `src/engine.cpp`). Their window of 2,048 positions stays in 16 bits. All queries of a
thread go through it together, so its keys and values are read from memory once a pass and not once per query head. Scores wait in the cache until the largest is known,
and then the weights and the sum over the values are computed in blocks. That is 11% to 15% faster than the routine for short contexts, and its squared error is at least three times
smaller. The 16-bit cache uses it too, for the global layers once the context is longer than 2,208 positions. Up to there nothing has changed, and the bits are the same.

On Apple's processors its products run on the matrix unit beside the cores (`src/window_apple.h`): one instruction multiplies 16 numbers of a slot by those of 16 queries, for which a core needs
16 cycles. The unit adds up even and odd places apart, as a tile product does, and the core puts the sums together and makes the weights. The numbers are the same. These layers took 10% of a
pass of 4 positions behind 131,072 tokens on the M1 Max, and 14% of one that reads. There a layer now takes 0.22 instead of 0.31 ms for a tree of 4 positions and 3.7 to 4.1 instead of 6.6 ms
while it reads (`bench/window_speed.cpp`, eight threads, beside other programs). By the count of instructions a quarter of the time should have been left: what the cores still do themselves
takes three times as long as expected, and we do not know why. The drafter's attention goes the same way.

A pass of up to 16 positions does this in steps that all threads share (`FreePass::window` in `src/free_pass.h`). Before, each of eight threads had four heads of queries and did everything for
them. So four threads spread the same keys and values out for the unit, and with one position in the pass the unit's 16 columns held only four queries. Now a position's queries of all 16 heads that
have their keys and values in common stand side by side. The first step makes the weights, in 32 pieces; the second adds up the values, a quarter of their places at a time, over the chunks in four
parts that a thread hands on to the next; the third does the rest for each query. The sums keep their order, so the bits are the same (`src/test_window.cpp`). On the M1 Max four layers now take
0.34 ms of a thread's time for this instead of 1.03 with one position in the pass, and 0.84 instead of 1.21 with four. A whole pass behind 131,040 tokens gets 5% to 7% shorter with one position and 1%
to 4% with four or eight; with sixteen no gain is certain ([log](../../results/runs/glimmer-m1max-window.log), both ways in turns beside other programs).

## What was checked

| Check | Result |
|---|---|
| Every coded double block decoded again and compared with the published weights | 0 differences |
| All kernels and formats, 1 to 96 positions, against plain loops (`src/test_kernels.cpp`), built for AMX, AVX-512, AVX2 with VNNI, AVX2 alone, and ARM (in an emulator: as an M1, with and without a stand-in for Apple's matrix unit, and as a newer processor), and the products of BF16 numbers that the attention uses, with 1 to 16 rows | 1,227,264 outputs with each build, 0 wrong; with the trellis codes 1,819,136, 0 wrong (all builds but the one with the stand-in, which has not run again) |
| Attention over the 8-bit cache against double precision, on keys, values and queries of two global layers at a depth of 36,096 (`src/test_far.cpp`; the same bits with AMX, AVX-512, AVX2 with and without VNNI, and ARM with and without a stand-in for Apple's matrix unit) | squared error 4e-5 to 1e-3 of the output, no more than rounding to the grids alone |
| The same in the whole model, against the engine without a long-context cache, on the first 5,760 positions of a long text: mean difference of the log probability of the next token | 0.127, where this engine and llama.cpp differ by 0.12 to 0.14; perplexity 21.65 against 21.63 |
| The same at depth, against the independent reference in llama.cpp, 38,400 scored positions | perplexity 21.91 against 21.94; same first choice at 92.7%; no trend with depth |
| The first four layers of the model as a small one, with caches of 2,048, 4,096 and 16,384 positions (`bench/test_engine.py`): draft trees against one position a pass; a context saved, loaded and stepped back; text written with right and wrong drafts and copies, and a second question after a reply, against plain decoding. With Meta's INT4 weights, and with all matrices in the trellis codes | the same 64 ids and bits of the logits at every position; the same text |
| The small model in builds for processors without AMX, and without BF16 and byte tables too, against the build with AMX (`bench/test_builds.py`): a text, 12 draft trees and a draft, with either cache; last run with the version of 25 December | the same bits |
| The small model in builds in which the compiler may round a product and a sum once (`-ffp-contract=fast`, what GCC does unless told otherwise) against builds in which only the source decides that (`off`): INT4 weights and trellis codes with AMX, trellis codes with AVX-512 (`bench/test_builds.py`) | the same bits |
| Four layers with made-up weights (`bench/machine.cpp`): this Xeon, compiled by GCC and by clang, an emulated ARM processor, and an Apple M1 Max | the same checksum for the same number of threads |
| Sines, cosines, powers and logarithms of `src/same.h` against glibc (`bench/test_same.cpp`) | 52 million values, 0 differ |
| Attention by a sample of the long context (`src/test_sample.cpp`): the kernel for each kind of processor against a plain version, for 4 to 10^12 lots, with parts of the work given away at random moments and queries in other places of a call, and slots turned into halves and back while the grids change, and keys and queries whose sums leave 16 bits (AMX, AVX-512, AVX2 with and without VNNI, emulated ARM with and without a stand-in for Apple's matrix unit) | the same bits |
| The same in the small model (`bench/test_engine.py`, cases `sample`, `sampled`, `back sampled`): threads with barriers and in stages, passes of 64, 32 and 8 positions, trees, a context saved and loaded, text written, a second question, and back to where the grids were finer; whole passes of `bench/machine.cpp` behind 20,448 tokens with AMX and with AVX-512 | equal |
| Trees and copies against a plain search through all paths and places (`bench/test_drafts.py`) | 420 of 420 cases equal |
| The size of a tree against the best of all sizes, with random costs; the time of a pass learnt beside other programs, on four made-up machines, and on one that waits for its disk (`bench/test_drafts.py`) | 300 of 300 trees equal; at most 5% beside the true time after 500 rounds, with the disk 8% |
| Draws of the sampler against their probabilities, and against the draw one place before and with the next seed (`bench/test_drafts.py`) | 12 distributions, 240,000 places, 36 tests: chance explains all differences |
| The draw with a price: with fixed trees against its definition, all outcomes of small trees listed; with trees that know the numbers against the same draw made another way; a word that ends the reply; the price 0 against the exact sampler (`bench/test_drafts.py`) | 40 trees with 4,000 rounds and 6 cases with 20,000: chance explains all differences; with the price 0 the same tokens |
| The drafter's small output matrix against plain loops (`src/test_words.cpp`) | 5,120 scores and 13,312 states, 0 wrong |
| The words that it finds, on 40 recorded rounds: their scores against those from the whole matrix | the same bits |
| The drafter's words, pair scores and the children of a node, before and after this change, small model, 6 drafts | the same words and bits of their own scores; 9,752 differences of pair scores equal to 6e-7 |
| 28 replies after 127,377 tokens, before and after the change of attention and drafts in 2d1b640 | the same 4,510 tokens |
| Attention of the local layers beside a long context against double precision, and the same positions in passes of other sizes, in trees, at other places of the ring and with work handed to another core (`src/test_window.cpp`); in an emulator also with a stand-in for Apple's matrix unit, in turns with the cores | squared error 7e-11 to 3e-7, at most a third of that of the routine for short contexts; the same bits, and on this Xeon and the emulated ARM processor the same checksum |
| The same in the whole model, new against old routine, 3,840 tokens of the long document from position 30,000 | perplexity 9.802 against 9.814; mean difference of the log probability 0.061; same first choice at 97.0% |
| The whole context of 127,377 tokens against llama.cpp, 122,897 scored positions | perplexity 15.331 against 15.332; no trend with depth |
| The small model before and after the new attention of the local layers, contexts of 20 and 700 tokens, trees and drafts | the same bits, 90,880 numbers |
| The same small model with the files of the old and the new converter, before and after the last changes, contexts of 20 to 4,000 tokens, either cache | the bits of 363,520 numbers |
| Tree decoding against plain decoding: tokens, and the bits of 64 logits at every position | the same tokens, 64 ids and logits at all 93 positions of 3 prompts |
| The small model with 5, 60 and 140 MB less memory than its weights need, with and without matrices marked for the disk (`bench/test_engine.py`) | the same bits; 8, 12 and 16 matrices come from the disk in every pass |
| Matrices read from the disk ahead of the pass, in requests of 16 KB to 4 MB, 1 to 16 at a time, with threads that look out for them and threads that sleep, stops and new starts, and a file that ends inside a page (`src/test_stream.cpp`): with the asynchronous reads of Linux, with the means of other systems, and as an ARM processor in an emulator | 740 matrices each, every byte in its place |
| Going back in the context after later text had made grids coarser: a question behind up to 1,900 tokens and behind fewer than 512, and contexts saved and loaded on both sides of the change (`bench/test_engine.py`, case `back`) | the bits of a new context; logits up to 0.042 from them if the engine forgets what it replaced |
| Passes and drafts whose threads do not wait for each other against those with barriers: 30 rounds of a draft of random length and a pass, with the first look at all words and without it, the drafts or the inputs of the drafter alone, and after matrices have left the memory; models with old and with trellis codes, AMX and AVX-512, and threads that fall asleep at random (`bench/test_engine.py`, case `stages`) | the same bits in 515,072 numbers a run |
| Products with anything in place of weights from the disk, as a thread finds it that comes back late: random bytes, and those that make every record as long as possible, right before memory ends (`src/test_kernels.cpp`): AMX, AVX-512, AVX2, and an ARM processor in an emulator | none leaves the memory that the engine keeps for them |
| The drafter on recorded states of the model, with the words that followed: 14 replies that its rounding did not see (`bench/draft_quality.py`) | 4.49 tokens a round in the old codes, 4.48 in trellis codes; AMX and AVX-512 agree at all 96 places tried |
| Matrices that leave the memory and come home between any two passes, about 42 such changes in texts, draft trees and replies: with AMX and AVX-512, with INT4 weights and with trellis codes, and with threads that fall asleep at random; with AVX2 an earlier `give.h` (`bench/test_engine.py`, case `give`) | the same bits |
| Weights that the system may take back between two passes (`--fading`): a pretended system that takes one matrix of 40, one of 6, or all of them, and at last a third in every pass, with threads that fall asleep at random (`bench/test_engine.py`, case `fading`) | the same bits; up to 3.6 GB read again |
| When memory should leave and come home (`src/test_balance.cpp`): made-up runs in which the right answer is known, and the memory of a Mac as it was recorded | nothing leaves for a disturbance of one or two passes; if 1, 3 or 6 GB are missing for good, within 0.4 GB of what fits stays in memory |
| An engine that opens with as little memory as it can, 16 or 20 matrices of a four-layer model on the disk, and takes them home while a made-up system stays calm, all of them or up to a limit; then with the real system, while passes go on and a thread fills their places: with AMX and AVX-512, and with the weights in one stream as on a Mac (`bench/test_engine.py`, case `later`) | the same bits; none left on the disk, or as many as the limit leaves |
| The whole run replayed by another engine, a patched llama.cpp on another machine | same first choice at 98.49% of 19,859 positions |
| Perplexity with 8-bit against 15-bit activations, same weights, 8,682 tokens | 9.331 against 9.332 |
| Perplexity against the full-precision BF16 model, same tokens | 9.331 against 8.875, +5.1% |

Where the two engines disagree, their first choices are almost tied: the median gap is 0.098 in the logits and the largest is 1.24.
The five largest gaps were traced to the rounding of activations to 8 bits, which the two engines do in differently sized groups.

The last two rows belong together. The engine adds nothing measurable to the error, but Meta's INT4 weights are not the
BF16 model: on these texts they cost 5.1% in perplexity (4.0% on prose, 9.6% on code, 3.6% on ten other languages) and
agree with it on the best next token in 89% of the places. Any program that runs the INT4 file pays the same.

## Where the time goes, and the physical limit

A core of this machine reads at most 17 GB/s from memory. 58 patterns of reading (streams, distances, kinds of prefetch) all stop there or below, and
all four cores together get 68 GB/s. A pass reads 13.6 GB, so it cannot take less than about 200 ms, and the drafter needs
about 28 ms more. The engine takes 264 ms and 34 ms at quiet times and 300 to 350 ms and 42 to 48 ms when other tenants
load the host. With this drafter and one stream, 20 to 25% is what engineering can still win here. Anything beyond that has to come from more
accepted tokens per pass.

## What did not help

| Idea | Outcome |
|---|---|
| Codes 6 to 12% smaller than 4 bits | Unpacking costs more time than the smaller stream saves, once memory is read in parallel streams |
| Draft trees of 31 or 63 nodes | 9% and 15% more tokens per pass, but 32 positions cost 1.2 to 1.6 times as much as 16 |
| Other ways to choose the 15 nodes | Best first is already optimal for the drafter's scores |
| Letting the drafter see the first tokens of its own draft, then draft again | The next position does not get more accurate (79 places) |
| A second draft from the end of a confident first one | 0.7 to 2.3 of 15 tokens right, because the drafter needs the model's inner states (1,171 places). With them it gets 13 to 14 |
| Skipping activations that are zero | Fewer than 1% of the inputs are zero in all 16 positions of a pass |
| A certified output head that reads fewer bits | Exact on 960 decisions, but no faster at 16 positions |
| A smaller drafter | Without its weakest 25% of hidden units it loses 3.1% of the tokens per pass, more than the time it saves |
| Dropping draft tokens that have already failed in the middle of a pass | At most 2% (simulated on recorded rounds): sampled prose has only 8.2 of them a round |
| The guesses of the round before as further branches | The drafter already has them |
| An output matrix that first looks in 832 directions | Misses the best word in 4 to 9% of the places |
| Correcting the last state with earlier states or a small linear side network | No closer to the original on held-out text |
| Weights kept in the shared cache, fetched ahead of time by a core or brought there by the disk | A core reads from it no faster than from memory (14 to 21 GB/s against 16), and what the disk has just written is not in it |
| All lines of a block fetched in one even stream, 32 KB ahead and from up to 8 pages in turn | 49 to 51 GB/s, against 52 to 53 with the present 12 streams side by side |
| M1 Max: every line of the weights asked for once more, one block ahead, and a real load for every page before the kernel gets there | A block with 4 positions takes 235 instead of 270 ns in `bench/fetch_speed.cpp`, but whole passes, one after the other in turn, take the same time: 167.3 and 167.1 ms with 4 positions, 138.1 and 139.4 with 1 ([log](../../results/runs/glimmer-m1max-hints.log); the code is in an older version only) |
| Asking for lines a second time, 64 lines ahead | A matrix alone 2.7% faster, whole passes 1 to 4% slower |
| Asking for lines past the second-level cache (`prefetchnta`) | The same speed or up to 45% slower |
| The kernel for many positions (`src/wide.h`) for the 4-bit weights too | 44 to 48 ticks a tile product on quiet cores, where the general kernel takes 45 to 47 |
| Asking for 3-bit weights farther ahead while writing, and only as far as the second-level cache | 5% to 11% faster in a test of the kernel with weights that partly stayed in the shared cache; 1% to 3% with ten times as many, and nothing in the whole model |
| Asking for every second line of the weights and leaving the others to the processor's own prefetcher | 950 to 1,220 ns a double block instead of 800 |
| Reading with 128 positions a pass instead of 96 | The weights take 3.5% to 9% less time a position on quiet cores, up to 3% more on busy ones, about 2% less on average; every saved context would have to be made again |
| One tile of positions times four of weights instead of two times two, while reading | The products alone 8% faster, but the sums and weights of 64 outputs do not fit into the first-level cache |
| Letting a thread sleep for a moment when its core is slow, so that the host moves it to a better one | It wakes up on the same core |
| Local attention with 8-bit keys and values | It takes 7 ms of a round, half of them for reading: at most 1% to gain |
| 16 uneven levels for the 4-bit weights | Between 3% better and 3% worse than even levels with an offset |
| A cheap approximation of the far context for draft tokens, checked exactly a round later | The far part of the token before misses the output by 86%, averages of 8 tokens by 68%: it belongs to each token |
| A small ready-made language model as a second opinion on the drafts (Qwen3-0.6B, for which 93% of Glimmer's tokens are single tokens too) | Over all places it guesses better than the drafter from the fourth word on (37% against 30% right). But a draft tree only gets to places that the drafter foresees well, and there the first choice is right as often as before (second word: 48.2% against 47.8%). On 3,823 recorded rounds of 16 stories a tree of 8 nodes holds 1.66 right drafts with it and without it |

## Limits

- One machine type measured (Emerald Rapids class Xeon with AMX), with four threads. `-DTHREADS=2`, `8` or `16` builds the engine for another number; the threads take one
  processor of every core first. Eight threads, on the four cores here, passed the four parts of `bench/test_engine.py` that have run so far, 2 and 16 are only compiled. How much
  faster more cores are was not measured. With another number of threads the parts of a few sums are added in another order, so the last bits differ from those of four threads, no more
  than if four threads add them in the reverse order. Within a build trees equal plain decoding bit for bit. `-DEXTRA=2` adds two threads that only help, for processors with 6, 10 or
  12 cores (see "Beside other programs" below).
- Without AMX the engine runs on nearly every x86 processor since 2013. `src/tiles.h` does the tile instructions in software, with AVX-512 if there is any. For processors with only
  AVX2, `src/avx2.h` makes a vector of 512 bits out of two of 256. The results are the same bit for bit. This was only tested on the same Xeon, by telling the compiler what not to
  use. Milliseconds for one pass over the first four layers of the 3-bit set (23 December, four threads, nothing else running; 9 positions are a usual draft tree with AMX, 5 without,
  and 96 a pass of reading, which leaves out nearly all of the last layer, so that column is for three layers). All four builds gave the same scores bit for bit:

  | Built with `-march=` | Processors | 5 positions | 9 positions | 16 positions | 96 positions, three layers |
  |---|---|---:|---:|---:|---:|
  | `native` (AMX) | Xeon since Sapphire Rapids | 10.9 | 11.1 | 11.3 | 43 |
  | `icelake-server` (AVX-512 with VNNI) | Cascade Lake, Ice Lake, Zen 4 and later | 12.0 | 16.1 | 26.9 | 171 |
  | `alderlake` (AVX2 with VNNI) | Alder Lake and later Core processors | 29.0 | 41.9 | 63.6 | 357 |
  | `haswell` (AVX2) | Haswell to Comet Lake, Zen 1 to 3 | 46.7 | 72.4 | 127 | 749 |

  Behind 131,072 tokens the search over the long context is the next cost after the weights. Milliseconds for 52 layers and the output matrix in 4 bits, 4 positions a pass (`bench/machine.cpp`,
  whose made-up model has a few more zeros in that search than the real one): AVX-512 342, of which weights 265, long context 55, local layers 17; AVX2 with VNNI 441, of which 300, 110
  and 26. To stop a sum in the middle when its weight can only become 0 does not help there: the bound for the rest of the sum is too loose, even after three quarters of it.

  With AVX2, 4-bit weights are faster to compute with than 3-bit ones, although there are more bytes to read: a block of 8,192 weights and 4 positions takes one core 0.28
  microseconds in 4 bits and 0.50 in 3 with VNNI, 0.39 and 0.90 without. So a computer with AVX2 and 24 GB of memory or more is better off with the 4-bit weights (`src/convert.py`).
  The trellis codes of the newest 3-bit set take longest with AVX2, because their numbers stand in tables of 64 and AVX2 searches 16 at a time. Four layers and the output matrix take 127 to
  178 ms with 4 positions with AVX2 and VNNI, and 41 with AVX-512. If output n looked only at the lower four of the six bits of a symbol and output n + 16 at the upper four, one search
  would do for each: 56 to 75 ms, and nothing changes for AMX and AVX-512. Such tables were fitted to the output matrix and to white noise by least squares, in turns with the choice of the
  symbols. They leave 2.0% more error than today's: .00526 of the energy of the scores instead of .00517, on rows that the fit did not see. They are in
  `rounding/tables_of_16.txt`. No set of weights has them yet. A conversion takes ten hours, and the engine would need a code of its own for it.
  With the 3-bit set the whole model needs 13 GB, so 16 GB of memory is the least. Of `bench/test_engine.py` the cases `short` and `give` have run with an AVX2 build, the longer ones have not, and no other processor was timed.
- ARM processors with dot products (Apple M1 and later, Neoverse N1 and later): `src/neon.h` makes a vector of 512 bits out of four of 128, and `src/system.h` holds what depends on
  the operating system, for Linux and macOS. In an emulator the kernel, attention and window tests pass, and text passes, draft trees and a draft of the small model have the same
  bits as on the Xeon. `bench/machine.cpp` tries a machine within minutes, without the weights: it makes a model of four layers with made-up numbers and prints times and a
  checksum. With four threads the checksum has to be `b35c23a59652305d` (the Xeon and the emulated ARM processor), with eight `63a620752822edc3` (the Xeon).
  `./machine DIR 131072` times the passes behind a long context, most of it copies, so that nobody has to wait for the reading. The Xeon of this work gets 0.24, 0.27 and 0.28 seconds
  for 52 layers and the output matrix with 4, 8 and 16 positions after 4,096 tokens, and 0.26, 0.29 and 0.34 after 131,072. With `4` as a further argument all weights of a new model
  have 4 bits, as Meta's have (checksums `e43de470129606ae` with four threads and `fd83d7297a3709ed` with eight).
  On 23 December **a real M1 Max gave the same checksum** (macOS 27.2, Apple clang 21, version 82186d2). The version before did not: the C library of macOS rounds 8% of the sines that
  a context of 140,000 tokens needs differently from that of Linux, and a few cosines, powers and logarithms. Therefore the engine has its own now (`src/same.h`), equal to those of
  Linux in all 52 million values tried.

  **The whole model on that M1 Max**, six times on 24 December: Meta's INT4 weights, 8 threads, nine replies (`bench/whole_model.py`; the code greedily, the prose sampled with fixed random numbers), beside other programs. The first two
  runs and the last three wrote the same letters. Tokens a second, without the time for reading the question:

  | | Code | English prose | After a document of 16,157 tokens |
  |---|---:|---:|---:|
  | Version c51e7ec, 0.39 GB of the weights read from the disk in every pass | 5.6 to 7.0 | 4.1 to 7.4 | prose 4.9, code 6.1 |
  | Version 991179d, all 15.0 GB in memory, while macOS had memory to spare | 14.6 and 16.7 | 6.0 and 8.6 | |
  | The same run, while macOS compressed memory | 1.9 | 3.3 | prose 1.1, code 1.1 |
  | Version 2234a1b, which gives memory up by itself: 5.7 GB read from the disk in every pass from the first reply on | 3.3 | 1.5 | prose 1.5, code 3.5 |
  | Version 5e3faf1, with as little memory: the same 5.7 GB | 3.5 | 1.4 | prose 1.4, code 2.5 |
  | Version 4dd4466, which opens gently, at most 3 GB beyond the free memory: 5.7 GB | 3.4 | 1.7 | stopped after 45 minutes |
  | Version 967fb78, whose threads sleep while they wait for the disk, and whose trees grow by what computing costs: 3.5 to 5.7 GB (one task of each kind) | 6.4 | 2.8 | prose 2.3, code 5.7 |

  A round took 241 to 343 ms in the good minutes and 0.55 to 3.7 seconds in the bad ones, in which the system unpacked up to 5.4 GB of compressed memory for every round. The engine reads its
  weights in a circle, so when other programs need memory, macOS compresses just what is needed next. The third run waited for the disk half of the time: the engine had given up 5.7 GB in the
  first minutes and took nothing back in the 50 that followed. The rule for that has changed since (`src/give.h`, above). Two of its nine replies also differ from those of the other
  runs. It no longer read a prompt again when a question followed a reply, but kept the coarser grids that the reply had left in the 8-bit context; now it returns to the finer ones (case
  `back` in the table of tests), and the runs after it wrote all replies as the first two had. The fourth waited for the disk half of the time too: in its version matrices that had no room
  when the engine opened never came home. In the fifth they could, and they did, 1 GB at a time, but each time macOS came under pressure within seconds and they left again. A round took 1.3 to
  1.6 seconds, and 0.7 to 1.2 of that was waiting for the disk. Two reasons for that were ours, small trees and threads that waited wide awake (above). The sixth run had neither: rounds of
  1.0 to 1.2 seconds with 15.5 to 15.9 positions, 0.33 to 0.38 of them waiting. The document was read at 37, 30, 39, 29, 37 and 39 tokens a second. A third reason, also ours, was found only
  after these runs: what the engine gave back in the last four of them never came free for the other programs (above), so macOS stayed short of memory until the engine closed.

  **Lemon Drop on the same Mac** (3 bits, 13 GB), beside other programs again, on 25 December. Four replies in each run, tokens a second without the time for reading
  the question. Both runs wrote the same letters:

  | Version | Code | Story | After a document of 16,157 tokens | Its memory |
  |---|---:|---:|---:|---|
  | 5d431c4 | 20.2 | 2.5 | story 1.4, code 2.6 | everything at home for 40 seconds, then nearly all of it given up, by the fault above, to nobody |
  | e518145 | 9.8 | 4.6 | story 1.7, code 3.5 | given up after single disturbed passes, and not taken back while 8 to 10 GB were free |

  The document was read at 31 and 36 tokens a second. The rule that `src/balance.h` has now came out of the second run; no whole model has run with it yet.

  Times on that M1 Max on 24 December (`bench/machine.cpp`, version 16155ca, 8 threads), in milliseconds for 52 layers and the output matrix. Other programs were running, so these are the best passes of each kind. The checksums were right.

  | Positions in the pass | 1 | 4 | 8 | 16 | 96 (reading) |
  |---|---:|---:|---:|---:|---:|
  | 4-bit weights, after 4,096 tokens | 210 | 282 | 371 | 709 | 3,592 |
  | 4-bit weights, after 131,072 tokens | 192 | 311 | 540 | 1,024 | 4,907 |
  | 3-bit set, after 4,096 tokens | 237 | 326 | 579 | 968 | 4,166 |
  | the same with version 159f71f, before `src/direct.h` and `src/apple.h` | 314 | | 641 | 1,099 | 6,400 |
  | 4-bit weights, after 131,072 tokens, version 257ce3f (weights in one stream, stages; see below) | 161 | 325 | 548 | 1,033 | 4,800 |
  | the same with version b1e9574 (the search on the matrix unit) | 191 | 360 | 573 | 984 | 4,763 |
  | the same with version 8469f46 (finer pieces) | 151 | 197 | 339 | 630 | 2,824 |

  So a Mac with room for them is better off with the 4-bit weights. One thread alone multiplies a block of 8,192 of them with 1, 4, 8 and 16 positions in 111, 240, 421 and 817 ns, which is
  90% to 94% of what the instructions allow. In a whole pass with 4 positions it takes a thread 610 to 700 ns. The reason is where the weights of a block lie: in 16 places of memory far
  apart, which suits the Xeon. `bench/fetch_speed.cpp` compares that on the M1 Max (version b68b8f1, eight threads, nanoseconds a block; the middle line is a bit pessimistic for the
  same reason as above):

  | Positions | 1 | 4 | 8 |
  |---|---:|---:|---:|
  | Computing alone, weights in the cache | 71 | 220 | 419 |
  | Weights from 16 places of the memory, all lines of a block asked for at once (version 16155ca) | 335 | 561 | 916 |
  | the same, asked for at an even pace | 314 | 517 | 966 |
  | Weights from one place, block after block | 231 | 313 | 493 |

  From one place the memory brings 105 GB a second while the cores compute, and with 8 positions fetching costs hardly anything. So on ARM the loader now puts the weights of a block
  together (`ONE_STREAM` in `src/codes.h`). In the table of whole passes above only the last three lines have that.

  It did not make the passes of those lines faster, and `./kernel_speed clock` shows one reason: **the clock of the cores is not the same from hour to hour.** One thread computes at 3.05 GHz and
  four at 2.4 to 2.7. Eight went down to 1.06 within a second in one run and then stayed at 1.5 to 1.75. In another one, an hour later, they stayed at 2.5 to 2.7. Power is the likely reason. The other one is that other programs take the threads off their cores for a part of the time. In a quieter hour with full power the cores stayed at 2.9 GHz, and the middle of the passes with four positions was 222 ms instead of 493. The code was not the same either, so this fits the explanation and does not prove it.

  Apple's processors have a matrix unit beside each group of fast cores. `src/apple.h` uses it for passes of more than 16 positions with 4-bit weights, so for the reading of a text, not
  for writing. The sums of a group fit into its numbers of 16 bits nearly always, and `src/apple.h` knows beforehand when they do not, so the results are the same bit for bit, as the
  checksums from the M1 Max confirm. A block with 96 positions took one thread 1.6 microseconds with the unit and 6.6 without it. Eight threads, which share two units, took 4.4 to 8.7
  and 11.7. That is a third of what a [thesis of J. Zhou (MIT, 2025)](https://commit.csail.mit.edu/papers/2025/Jonathan_Zhou_SB_Thesis.pdf) measured for the products alone on an M2 Pro.
  `bench/unit_speed.cpp` found where the rest went. For 64 outputs, 32 positions and 256 inputs the unit needs 418 ns, and both units together, kept busy by eight threads, one such piece
  every 170 ns, as the thesis has it. But the 139 ns that a core needs to take the weights apart and the 440 for adding up the sums came on top, because the unit takes in only
  few instructions ahead and waited meanwhile: one thread took 1,153 ns and eight threads 250. Handing the work over in 32 portions, with a part of the core's own work after each, made it
  worse: eight threads took 327 ns that way and 257 with one after the other. So a core now hands over a whole product and then adds up the sums of the one before, while other cores use the
  unit. In passes that read a text the threads work 16% less for the weights since then (four layers, 189 and 158 ms, both beside other programs).

  The scores of the long search come from the unit since version b1e9574. The threads' work for a long layer went from 7.2 to 4.4 ms with four positions, and from 199 to 103 ms with the 96 of a
  text that is read. But with four positions a thread had only one piece of that work, and then waited 3.2 ms on average for the slowest one. Version 8469f46 cuts it finer: the work grew from 9.3
  to 10.6 million cycles a thread, because every piece fetches the same keys and values again, and the waiting fell from 6.8 to 2.9 million. The hints that fetch the next piece now keep their
  counters in registers instead of memory, and one of them brings the 128 bytes of a line of Apple's second cache. On the Xeon without its matrix unit that saves 1% to 4% of the search. On a Mac
  it has not been timed.

  With 4, 8 and 16 positions in a pass the unit is no help for the weights: four layers of them took 36, 38 and 42 ms with it and 10, 17 and 33 without. It always multiplies 32 by 32 numbers, and
  most of them would be empty.

  The 3-bit weights compute slower than the 4-bit ones there. Nanoseconds for 8,192 weights that lie in the cache, on an M3 with four threads (`bench/kernel_speed.cpp`, version 7ee00c6):

  | Positions | 1 | 4 | 8 | 16 | 96 |
  |---|---:|---:|---:|---:|---:|
  | `PACKED`, 4 bits | 99 | 233 | 425 | 823 | 6,542, with the matrix unit 1,394 |
  | `BOOK`, 3 bits | 295 | 402 | 781 | 1,383 | 5,754 |
  | `TRELLIS4`, 4 bits | 239 | 382 | 573 | 1,187 | 5,722 |
  | `TRELLIS3`, 3 bits | 543 | 608 | 1,275 | 2,529 | 5,879 |

  A search in a table of 64 numbers is three operations for these cores, a product is one. But a count of the operations and loads, which fits all of these times within 7%, also showed waste, and
  two parts of it are gone since version 967fb78. clang loaded the tables from memory again after every product, because for all it knows a product written in assembly has changed them: with one
  position the loads set the pace, and not the work. Each kernel now has its own copy in registers. And with more positions than there are registers for their sums, the weights were looked up again
  for every part of the positions. Now that happens once a block, and the weights stay in the first-level cache (`look_up` in `src/direct.h`). One thread alone on the M3, before and after:

  | Positions | 1 | 4 | 8 | 16 |
  |---|---:|---:|---:|---:|
  | `BOOK` | 268, 198 | 347, 323 | 670, 480 | 1,183, 841 |
  | `TRELLIS3` | 494, 336 | 515, 587 | 1,013, 611 | 1,879, 910 |
  | `PACKED`, unchanged | 81, 79 | 201, 194 | 367, 357 | 700, 691 |

  With 4 positions `TRELLIS3` got slower, on an M1 Max too (553 and 649): its tables take 16 registers, and beside the sums of 4 positions the compiler moved them to memory and back. So now it
  looks its weights up once from 4 positions on. On the Xeon keeping the weights shortens 12 to 16 positions in trellis codes by 10% to 20% with AVX-512, and 5 to 16 positions by 6% to 12% with
  AVX2. An M1 Max with eight threads was within 4% of the first table in the formats with tables. In `PACKED` it takes 5% to 10% longer, and 2,639 for 96 positions with its matrix units, two for
  eight cores.

  The third part of the waste was that a text was read without the matrix unit if the weights have 3 bits. Weights from tables are bytes of up to 127, and the sum of 256 of their products does not fit
  into 16 bits. Nobody documents whether the unit can add up in 32. `bench/unit_sums.cpp` tried it on both Macs: it can, and all 1,024 sums of random numbers were right, in the same places. Such an
  instruction takes it twice as long as one with 16 bits, 1.4 ns against 0.7 on the M1 Max with one thread. So a unit does as much as four or five cores that multiply such weights by themselves, not
  twenty, and a thread that waits for it would do better to multiply. `src/apple_tables.h` therefore gives each unit two seats in every stage of the pass. The two threads that sit there take turns:
  while the unit multiplies for one, the other adds up the sums before and looks the next weights up. The other threads multiply with their own vector units, and take fewer pieces of the stage because they
  need three times as long for each. By calculation the 3-bit half of a reading pass takes half as long then, on both Macs. The bits are the same (test in the emulator, 475,936 outputs; a whole layer
  with 0, 2 and 4 seats). Timed on an M3 with four threads beside other programs (`bench/kernel_speed.cpp`, version ae0dc57), nanoseconds for 8,192 weights by all threads together, 96 positions:

  | Threads at the unit at a time | none | 1 | 2 | 3 | 4 |
  |---|---:|---:|---:|---:|---:|
  | `BOOK` | 1,466 | 1,011 | 860 | 946 | 1,041 |
  | `TRELLIS4` | 1,843 | 1,019 | 878 | 964 | 1,054 |
  | `TRELLIS3` | 1,546 | 1,057 | 944 | 968 | 995 |

  Two seats are best, and take 39% to 52% of the time away. The M1 Max has not been timed yet.
- Beside other programs: at a barrier all threads wait for the last one, and a pass of the 52 layers has about 700 barriers. One other busy program on this machine takes an eighth of it, but it
  pushes one thread off its core for milliseconds at a time, and all others wait. So without AMX a pass of the target now goes in stages (`src/stages.h`, `src/free_pass.h`; the idea is from
  `inkling/stages.h` of the ternary engines). A stage is cut into pieces. A thread computes a piece in memory of its own, and the first one that has it puts it into its place. Whoever finds
  nothing left to do begins a late piece again, so no thread waits for one that is not there. The results are the same bit for bit, also if threads fall asleep at random before a piece, in the
  middle of the work and behind it (`-DLATE=200`). What a late thread reads may be gone by then: the places for weights from the disk hold other matrices. Its results are thrown away, but up to
  version ae0dc57 it took from there where the records of its matrix start, and went to addresses that do not exist. In the first run with Lemon Drop, on an M1 Max with 4.6 GB of free memory, the
  engine crashed for that after 11 minutes. Now these starts have memory of their own. The middle of 40 passes in milliseconds, four layers and the output matrix in 4 bits after 131,072 tokens, AVX-512, both ways in turns within the same minute:

  | Positions in the pass | 1 | 4 | 8 | 16 | 96 |
  |---|---:|---:|---:|---:|---:|
  | Nothing else running, barriers | 30.7 | 34.1 | 39.6 | 66.8 | 446 |
  | Nothing else running, stages | 30.9 | 34.4 | 40.2 | 68.1 | 451 |
  | Beside one busy program, barriers | 48.0 | 56.0 | 56.9 | 96.0 | 553 |
  | Beside one busy program, stages | 35.8 | 42.9 | 52.5 | 88.3 | 561 |

  With AMX stages make passes of 8 and more positions 2% to 6% slower on a machine that does nothing else, so there the engine keeps its barriers as long as nobody disturbs it (`src/calm.h`).
  Its threads look out for each other while they wait, so undisturbed they have all of the time on their cores. When they had less than 94% of it for a fifth of a second, the engine goes on in
  stages, and after two and a half quiet seconds it comes back. Four layers in trellis codes with AMX, mean of 60 passes in milliseconds, the three ways in turns, the same bits:

  | Positions in the pass | 4 | 8 | 16 |
  |---|---:|---:|---:|
  | Nothing else running: barriers, stages, the rule | 27.8, 28.1, 27.8 | 29.0, 29.7, 28.6 | 30.6, 30.8, 30.5 |
  | Beside one busy program | 44.2, 32.5, 31.9 | 45.2, 34.0, 35.3 | 47.9, 39.4, 36.8 |
  | Beside two | 105.8, 39.3, 39.5 | 85.0, 40.7, 40.3 | 118.8, 49.8, 45.6 |

  The whole model with a story and a sum of 486 tokens beside one busy program: 11.41 tokens per second with the rule and 9.15 without it, the same words; alone 13.57 and 11.74 in different
  minutes. It was found by accident: two test programs that hung took three quarters of the speed of a run with the whole model beside them. `-DSTAGES=2` is this rule, `1` always stages, `0` never;
  `gx_stages` chooses while the engine is open. The drafter goes the same way as the passes
  (`src/free_draft.h`). Measured on another Xeon without tile
  instructions: a draft of 6 positions takes 41 ms in both forms when nothing else runs, and beside two busy loops 107 ms with barriers and 56 ms in stages.

  In stages more threads can help than the sums are divided among, and slow cores do not hold up fast ones: a helper takes a piece only if it will be done before the others have done the rest.
  Tried with two threads and two helpers on this Xeon: 2% to 5% slower than four threads with 8 or more positions in the pass, 10% with 1 and 13% with 4, because the search over the long
  context then has only one piece for each of the two threads. With helpers slowed down to half the speed of the others, the four were 1.26 to 1.33 times as fast as two threads alone.
  On an M1 Max, which has eight fast cores and two slow ones, two helpers brought nothing either, beside other programs: one pass after the other, with and without them, behind 131,040 tokens they
  won 13 of 40 rounds with 4-bit weights and 18 of 40 with the 3-bit mixture ([log](../../results/runs/glimmer-m1max-helpers.log)). `src/setup.py` takes one thread for every fast core.

  The same run shows where the time goes there. The threads wait at the end of a stage for a third to two thirds of the time that one piece takes, because a piece that is begun again takes its
  whole time once more. The search of the old slots had 8 or 16 long pieces, which follow from how its sums are cut. Now each of them is a chain of up to eight, one after the other
  (`Stages::run_chains`): a thread hands on what it has added up so far, the threads keep all chains about as far, and when one of them is pushed off its core only the piece that it was at is done
  again. And a piece counts as late from the time when it was begun, not from when somebody has nothing left to do. In a simulation with the disturbances of that computer the stage takes 13% to 20%
  less time. On the M1 Max six ways ran one pass after the other behind 131,040 tokens, with 1, 4, 8 and 16 positions, with 4-bit weights and with the 3-bit mixture. Pieces of 32 queries in four
  steps were faster than undivided ones each time, by 1% to 6% of a whole pass, and in 64 of 80 rounds; larger pieces or more steps were not better. So Apple's processors use these. On other
  processors the chains have one piece (`-DFAR_PHASES=4` changes that).
- A language that the drafter knows less well is the slowest kind of text here, at 2.5 to 3.7 tokens per pass, because the drafter knows it less well.
- The 40 tasks ran with a context of 2,048 tokens and replies of up to 768, on version 64c0dab. The results in
  [long/README.md](long/README.md) were measured before the attention kernel described above. A context takes 136 MB for the ring and 6.7 MB for every
  1,000 tokens.
- Beyond 38,400 positions the only evidence of quality so far is the 27 questions.
- The drafter is rounded to 3 bits, which costs 3% of the accepted tokens and never changes the output.

## Files

- `src/setup.py`: everything from a copy of this repository to a conversation, in one command. `src/ready.py` fetches a set of weights that somebody has published in the engine's format,
  `src/hub.py` files from Hugging Face in general, and `bench/test_ready.py` tests that without the network.
- `src/codes.h`: the formats, their encoders and decoders, `src/trellis.inc` the numbers of the trellis codes. `src/convert.py`, `convert.cpp`, `checkpoint.py`: from the published files to
  the engine's files. `src/symbols.py`: makes the table of frequent pairs.
- `src/sample.h`, `src/halves.h`, `src/sample_plain.h`, `src/sample_apple.h`, `src/sample_pass.h`: the attention over a long context by a sample of it, its layout, its kernels for processors without AMX and for Apple's matrix unit, and its place in a pass, `src/test_sample.cpp` its test
- `src/far.h`: attention over a long context, `src/far_plain.h` the same for processors without AMX, `src/apple_unit.h` the matrix unit of Apple's processors, `src/far_apple.h` the search with it, `src/test_far.cpp` and `src/test_far_apple.cpp` their tests, `src/grids.bin` where its grids start. `src/window_apple.h`: the local layers' attention on that unit, `src/test_window.cpp`: test of the local layers' attention beside a long context. `long/`: work and results at 128K.
- `src/words.h`: the first look at the drafter's words, `src/test_words.cpp` its test, `src/make_draft_head.py` makes its matrix.
- `src/calm.h`: barriers or stages with AMX, `src/sweep.h`: matrix products, `src/wide.h`: those of the 3-bit weights for more than 32 positions, `src/direct.h`: those for up to 16 positions on processors without AMX, `src/apple.h`: those of the 4-bit weights for more than 16 on Apple's matrix unit, `src/apple_tables.h`: the same for the 3-bit weights and the trellis codes. `src/tiles.h`: tile instructions, and what replaces them on processors without AMX. `src/avx2.h`: AVX-512 for processors with only AVX2. `src/neon.h`: the same for ARM, `src/names.inc` the names that both give, `src/system.h`: threads, files and pages on Linux and macOS, `src/stream.h`: weights read from the disk ahead of the pass, `src/test_stream.cpp` its test, `src/stages.h`: work that waits for no thread, `src/free_pass.h`: a pass of the target made of it, `src/give.h`: memory for other programs while the engine runs, `src/same.h`: sines, logarithms and powers with the same bits everywhere, `bench/test_same.cpp` its test. `src/engine.cpp`: the model, the drafter, loading, threads and a C interface.
  `src/glimmer.py`: draft trees, sampling and the generation loop. `src/test_kernels.cpp`: kernel tests.
- `src/chat.py`: a conversation in the terminal, also about a long text that `long/prefill.py` has read before. `/quick` makes it answer at once, `/think` with reasoning first.
- `bench/tasks.py`, `run_tasks.py`, `grade.py`: the tasks, the timed run and the grading.
- `bench/test_drafts.py`, `test_engine.py`: tests of the draft trees with the sampler and of the whole engine, the second on a model of four layers made by `small_model.py`.
- `bench/draft_quality.py`: how many words does the drafter foresee, as the engine computes it? On recorded states, so a model of four layers is enough.
- `bench/test_builds.py`: do builds for different processors compute the same?
- `bench/machine.cpp`: how fast would the engine be on a machine, and does it compute the same there? Needs no weights.
- `bench/whole_model.py`: how fast does the whole model write and read on a computer, once `src/setup.py` has put it there? Prose and programs with a short context and behind a document.
  `--set OWNER/NAME` measures a set that `src/setup.py` has fetched with the same option. `--take 3` keeps the run from taking more than 3 GB from the programs that are open on a Mac. `--take -3` leaves 3 GB of what is free to them. `--only story,program` writes these replies alone.
- `bench/kernel_speed.cpp`: how fast does a machine multiply weights that lie in its cache, and how fast does it read memory? Twenty seconds. On the Xeon here, for a block of 8,192 weights
  and 1 to 16 positions: 145 to 172 ns with 4 bits (PACKED), 158 to 187 with 3 (BOOK), 225 and 196 with the trellis codes of 4 and 3 bits; and 53 to 64 GB a second. On a Mac it times the 4-bit weights with Apple's matrix unit and without it, and the others with zero to four threads at a time on each unit.
- `bench/fetch_speed.cpp`: the same kernel with weights that come from memory, in three orders and with ten ways to ask for them early. For processors without AMX.
- `bench/read_speed.cpp`: how fast do threads read memory if they do nothing else, and with which hints? What a kernel can reach at best. The Xeon here: 18 GB/s with one thread, 68 with four.
- `bench/unit_speed.cpp`: what the products on Apple's matrix unit take, what the core's own work takes, and both together.
- `bench/unit_sums.cpp`: can that unit add products of bytes up in 32 bits, where does it put them, and what does it cost? Ten seconds.
- `bench/search_speed.cpp`: the search behind a long context by itself, for 1, 2, 4 ... threads, with made-up queries whose weights look like those of real ones. On Apple's processors with and
  without the matrix unit, with other settings in turns, and, built with `-DFAR_TIMES`, a table of what takes how much of its time.
- `bench/disk_speed.cpp`: how fast do weights come from a disk, in requests of which size, and how many at a time? It only reads, for 40 seconds.
- `bench/giving_back.cpp`: when a program gives memory back while it goes on, do the others get it? On macOS that depends on how it is done. Five ways, 0.8 GB, ten seconds.
- `bench/fading.cpp`: macOS has memory that it may take back at any time, without writing it to the disk. Which pieces of it does the system take when another program needs memory,
  what does that spare the other programs, and what do the calls cost? It uses 1.2 GB, and as much again for three seconds in each of three ways; one minute.
- `bench/window_speed.cpp`: the same for the attention of the local layers over the newest 2,048 slots, for a draft tree and for reading.
- `bench/record.py`: replies to many prompts at once, 32 contexts in a pass, with the states and the best tokens that a drafter learns from.

## Reproduce

Step by step, what `src/setup.py` does and the tests of this work. It needs Linux on a Xeon with AMX (Sapphire Rapids or later) or, slower, on another x86 processor with AVX2; 16 GB of
memory, 16 GB of disk, g++ 13 or later, and Python with `numpy` and `tokenizers`. How fast it would be on another machine, also on a Mac, can be measured without the model:

```sh
g++ -O3 -std=c++17 -march=native -ffp-contract=off -Isrc bench/machine.cpp -o machine -lpthread                 # Linux
clang++ -O3 -std=c++20 -mcpu=apple-m1 -ffp-contract=off -DTHREADS=8 -Isrc bench/machine.cpp -o machine          # a Mac with eight fast cores
./machine /tmp/made-up                                                                        # writes 1.5 GB there, takes 2 GB of memory and a few minutes
```

The model itself:

```sh
cd src
F="-O3 -march=native -std=c++17 -ffp-contract=off"               # off: the source says where a product and a sum are rounded once, not the compiler
g++ $F test_kernels.cpp -o test_kernels && ./test_kernels          # kernels against plain loops
g++ $F -fopenmp test_far.cpp -o test_far && ./test_far             # attention over a long context against double precision
g++ $F test_sample.cpp -o test_sample -lpthread && ./test_sample   # the same by a sample against a plain version
g++ $F test_window.cpp -o test_window -lpthread && ./test_window   # the same for the local layers
g++ $F test_words.cpp -o test_words && ./test_words                # the drafter's small output matrix
g++ $F -shared -fPIC engine.cpp -o libglimmer.so -lpthread
g++ $F -shared -fPIC convert.cpp -o libconvert.so -lpthread
python convert.py --lib ./libconvert.so --out ~/glimmer            # reads the two published INT4 checkpoints, writes 15 GB; with more than 16 GB of memory add --plain --drafter-bits 4
python make_draft_head.py lm_head.safetensors moments.npy ~/glimmer/draft_head.bin    # optional; its docstring says what the two files are
cd ../bench
python test_drafts.py                                              # draft trees, copies and draws, no model needed
python small_model.py ~/glimmer ~/glimmer-4 && python test_engine.py ../src/libglimmer.so ~/glimmer-4    # the whole engine on four layers, 2 minutes
python tasks.py --tokenizer tokenizer.json --gsm8k test.jsonl --out tasks.json     # test.jsonl of GSM8K; ../results/tasks.json has the 27 tasks without it
python run_tasks.py --lib ../src/libglimmer.so --weights ~/glimmer --tasks tasks.json --out run.json --mode both
python grade.py --tokenizer tokenizer.json --tasks tasks.json run.json --texts texts      # tokenizer.json of the model
python ../src/chat.py --weights ~/glimmer --tokenizer tokenizer.json                                # talk to the model
```

The weights of these runs were written by this converter from a local copy of the published tensors, because the first download had used
an older format of the engine. Its reader for the published files (`checkpoint.py`) was checked against that copy on six tensors of
the model, all equal. That it now stores three more kinds of matrices as TABLED was tested on files made from these with the same encoder, which
decodes every block again.
