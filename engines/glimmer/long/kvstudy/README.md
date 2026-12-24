# Formats for the keys and values of a 128K context

> Technical notes of the engine, written while it was built. Seven-character version ids belong to a development history that is not public, and the raw logs of the runs are not in this repository. The overview is in the [main README](../../../../README.md).

23 December 2026. Smaller formats for the keys and values, tested on this engine
with the 127,377-token document really loaded.

## What counts as no loss (written before any whole-model result was seen)

The reference is the model's own BF16 keys and values. A format for the old slots of the 13 global layers is accepted only if all of these hold, with the same
weights and the same tokens:

1. Scored text: at least 9,600 positions of the document after 115,200 tokens of it, and the recorded replies to the 27 questions and the three open tasks
   after all 127,377. D(format) = mean |difference of the log probability of the next token| against the BF16 reference. Accept if
   D(format) <= 1.10 x D(fixed 8-bit grid, the format in use), the signed mean difference is within 0.01 nats of zero or within two standard errors, and the
   share of positions with the reference's first choice is no more than 0.5 points below that of the 8-bit grid.
2. Attention itself, on recorded real queries at depth: root mean square error of the output over all heads no larger than that of the 8-bit grid, and no
   head worse than 1.25 times the 8-bit grid's worst head.
3. Generated replies: every checkable answer of the 27 questions still right.

Anything that fails one of these is reported as a format with a measured loss, not as lossless.

## Result in short

Measured on the first 3-bit weight set (12.95 GB), 4 vCPU, 14.34 GB, the 127,377-token document really loaded, engine at 23b42c0.

- **Nothing below 8 bits improves one request.** AMX multiplies bytes whatever the stored width, so fewer bits cannot make attention faster; packed units must be
  unpacked first and that makes a round 3.5 to 6% slower. The memory they free (0.19 to 0.41 GB of 14.34) is not needed: with these weights nothing is read
  from the disk during a pass.
- **The present 8-bit cache is already at the floor.** A grid 16 times finer gives the same distance from BF16 keys and values (0.0189 against 0.0192 on
  replies). There is no quality left to win in the cache either.
- **No packed format passes the rule above.** 6 and 5 bits: 1.16 and 1.19 times the 8-bit distance on replies (limit 1.10), attention error 1.16 and 1.83
  times. 4 bits and the 4-bit blocks along time: 1.48 and 1.51 times, attention error 3.3 and 3.1 times. All of them still
  answer the questions (25 or 26 of 26; both misses are the same reply cut by the length limit after the right answer was found).
- **Keeping today's accuracy, the cache can shrink by about a fifth and no more**: formats with a scale of their own for every 64 slots reach the 8-bit grid's
  attention error at 6.1 to 6.5 bits; exact storage of today's bytes needs 6.4 to 6.7 bits.
- What exists now: `compact = 44 ... 66` in the engine (packed units of 4 to 6 bits for keys and for values, trees still equal plain decoding bit for bit).
  It is an option for cases where memory is the limit: several long documents at once, or contexts far beyond 128K. It is not the default.
- Reading the 127,377 tokens took 1,827 s (30.5 minutes) with recording switched on: 83.5 tokens/s over the first 9,600, 53.3 at the end. Attention grows
  from 12% of a reading pass to 32%.

## Method

1. `read_dump.py` reads the document with a `-DFAR_DUMP` build and records the BF16 keys and values of every slot as it leaves the ring (`kv.bin`, 1.69 GB)
   and the queries of some passes with the kernel's own output (`q.bin`). The last global layer has no recorded queries, because a reading pass stops before
   its attention.
2. `stats.py`, `ranges.py`, `hubs.py` describe the numbers: ranges within a unit, entropy, where the heavy weights fall.
3. `compare.py` applies each format of `codecs_.py` to the old slots and compares the attention output for recorded queries with the output over exact BF16
   keys and values (double precision). `codecs_.unit` is an exact copy of the arithmetic of far.h's packed units.
4. `make_context.py` writes a BF16 context (compact = 0) in which the old slots went through a format; `score_formats.py` scores the same tokens after it with
   the whole model without the drafter; `compare_scores.py` compares with the context of exact BF16 slots.
5. `convert_context.py` turns a saved 8-bit context plus the recording into a packed one (17 to 23 s), `bench/ask.py` then asks the 27 questions with the
   real engine, drafter and trees included.

Two test texts for step 4. Document text (9,600 positions after 115,200 tokens) turned out blunt: any change at all in the old slots moves a position by 0.20
on average, and even a grid 16 times coarser does not show in the signed mean. Replies (7,648 positions: the recorded answers to the 27 questions and the three
open tasks, after all 127,377 tokens) are sharp: the floor is 0.019 and coarser formats rise above it in order.

## What the numbers of the cache look like (`results/stats.txt`, `results/ranges.txt`)

- 13 global layers x 2 heads x (128 key + 128 value numbers) a token: 6.7 KB a token in 8-bit units, 0.87 GB at 127K.
- Within a unit of 64 slots a dimension spans a median of 40 to 57 of the 254 steps of the head's grid (90%: 53 to 71; the widest 110 to 206).
- Storing the present bytes exactly with a least number and a width for every unit and dimension needs 6.68 bits a key number and 6.39 a value number.
  The entropy of the bytes is 5.6 to 5.8 (keys) and 5.1 to 5.3 (values).
- Neighbours in time are only weakly alike (correlation of a dimension between adjacent slots 0.2 to 0.6), so blocks along time gain what the narrower range
  gives and nothing beyond it.
- The grid leaves room for larger numbers later in a text: values use only +-63 to +-70 of +-127 on this document. A grid fitted to the document afterwards
  would have 0.63 times the error (`fixed8` below). It is not needed: see the floor.

## Attention output, real queries (`results/attention_summary.txt`, `results/attention_output.txt`)

Six heads (layers 3, 15, 39), 1,024 queries each at depths 30,720 to 125,952. Error against exact BF16 keys and values, as a multiple of the error of the
engine's present 8-bit units; bits include all tables.

| Format | Bits, keys / values | Error, all heads | Worst head | Error of log total weight |
|---|---:|---:|---:|---:|
| 8 bits with a scale for every vector (the engine before far.h) | 8.1 / 8.1 | 0.49 | 0.47 | +0.0002 |
| 8-bit grid fitted to this document | 8 / 8 | 0.63 | 0.59 | +0.0006 |
| Blocks of 64 along time, least and range in FP16, 6 bits | 6.5 / 6.5 | 0.73 | 0.71 | +0.0009 |
| Blocks of 512 along time, 6 bits | 6.1 / 6.1 | 1.03 | 1.00 | +0.0019 |
| **Present 8-bit units** | 8 / 8 | 1.00 | 1.00 | +0.0016 |
| **Packed units, 6 bits** (`compact = 66`) | 6.25 / 6.25 | 1.16 | 1.16 | +0.0035 |
| Blocks of 32 along time, 5 bits | 6 / 6 | 1.24 | 1.21 | +0.0034 |
| Blocks of 64 along time, 5 bits | 5.5 / 5.5 | 1.50 | 1.47 | +0.0054 |
| **Packed units, 5 bits** (`55`) | 5.25 / 5.25 | 1.83 | 1.79 | +0.0122 |
| Scale for every vector, 6 bits | 6.1 / 6.1 | 1.99 | 1.89 | +0.0046 |
| Packed units, keys 6, values 4 (`64`) | 6.25 / 4.25 | 2.11 | 2.02 | +0.0035 |
| Blocks of 32 along time, 4 bits (the document's proposal) | 5 / 5 | 2.59 | 2.48 | +0.0142 |
| Packed units, keys 4, values 6 (`46`) | 4.25 / 6.25 | 2.79 | 2.84 | +0.0370 |
| Blocks of 64 along time, 4 bits (the document's proposal) | 4.5 / 4.5 | 3.07 | 3.03 | +0.0185 |
| KIVI's design, 4 bits (keys along time, values a vector) | 5 / 5 | 3.08 | 2.79 | +0.0142 |
| **Packed units, 4 bits** (`44`) | 4.25 / 4.25 | 3.34 | 3.33 | +0.0370 |
| Groups of 32 dimensions within a token, 4 bits | 5 / 5 | 4.21 | 4.25 | +0.0273 |
| Scale for every vector, 4 bits | 4.1 / 4.1 | 8.80 | 8.87 | +0.0682 |
| Grid 16 times coarser (plain 4 bits) | 4 / 4 | 14.5 | 15.7 | +0.1447 |
| Clipping at 4 or 5 standard deviations, Lloyd levels | 4 to 6 | 16 to 23 | | -0.05 to -0.18 |

- The document's observation holds: at 4 bits, blocks along time (2.6 to 3.1) beat groups of dimensions within a token (4.2) and one scale a vector (8.8).
  But 4 bits of any kind have three times the error of what the engine has now.
- Keys need the bits more than values: 6/4 gives 2.1, 4/6 gives 2.8.
- Clipping large numbers, or levels placed by Lloyd's method, are far worse: the large numbers are the ones that decide which slot wins.
- The packed units keep every level on the head's 8-bit grid, so that the kernel can read them as bytes. That is why 6 bits of theirs (1.16) do not reach
  the free-floating 6-bit blocks (0.73). A kernel for free-floating blocks would have to scale the queries and shift the sums for every unit.

## Whole model (`results/whole_model.txt`)

Same weights, same tokens, old slots replaced, reference: exact BF16 slots. Mean |difference of log probability|, signed mean and its standard error, share of
positions with the reference's first choice.

Replies after 127,377 tokens, 7,648 positions (the sharp test):

| Old slots | Bits | Mean abs. | Signed | +- | Same first choice |
|---|---:|---:|---:|---:|---:|
| Grid 16 times finer than now | 12 | 0.0189 | -0.0014 | 0.0008 | 98.74% |
| **Present 8-bit units** | 8 | 0.0192 | -0.0017 | 0.0008 | 98.86% |
| The 8-bit step with levels half a step aside (errors as large, but other ones) | 8 | 0.0199 | -0.0030 | 0.0008 | 98.94% |
| **Packed 6 bits** | 6.25 | 0.0222 | -0.0037 | 0.0009 | 98.64% |
| **Packed 5 bits** | 5.25 | 0.0228 | -0.0043 | 0.0009 | 98.76% |
| **Packed 4 bits** | 4.25 | 0.0285 | -0.0039 | 0.0012 | 98.44% |
| Blocks of 64 along time, 4 bits | 4.5 | 0.0289 | -0.0063 | 0.0012 | 98.38% |
| Grid 4 times coarser | 6 | 0.0300 | -0.0062 | 0.0012 | 98.20% |
| Grid 8 times coarser | 5 | 0.0494 | -0.0119 | 0.0020 | 96.98% |
| Grid 16 times coarser | 4 | 0.1174 | -0.0745 | 0.0045 | 94.23% |

Document text after 115,200 tokens, 9,600 positions (the blunt test): present 8 bits 0.2036 (+0.0057 +- 0.0059, 90.60%), packed 6 bits 0.2052 (-0.0062,
90.75%), 5 bits 0.2151 (+0.0049, 90.58%), 4 bits 0.2085 (-0.0162, 90.47%), blocks of 64 along time 0.2104 (-0.0061, 90.30%), grid 8 times coarser 0.2760
(+0.0165, 88.15%), 16 times coarser 0.3669 (-0.0151, 84.48%). Signed means of this size appear with either sign for formats that are certainly worse, so they
are noise here.

Reading:

- 0.019 is a floor, not an error of the 8-bit grid: sixteen times more levels give the same. Any last-bit change in the old slots moves later text this much.
- Above the floor the distance follows D^2 = 0.0189^2 + (0.0058 r)^2, r = the rounding step as a multiple of today's. The packed formats sit where their
  attention error puts them.
- By the rule: ratio to the 8-bit grid 1.16 (6 bits), 1.19 (5), 1.48 (4), 1.51 (blocks along time), limit 1.10; the ratio itself is uncertain by about 0.08.
  The attention clause is missed by all of them. So all are formats with a measured loss, the 6 and 5-bit ones with a small one.
- For scale: the 3-bit weights themselves are 0.04 to 0.06 nats (KL) from Meta's BF16 original. What the 4-bit formats lose on replies beyond the 8-bit grid
  (0.002 to 0.005 nats a token, signed) is about a tenth of that. The two are different measures, so this is an order of magnitude only.

## Real engine, 27 questions after 127,377 tokens (`results/ask_*.txt`)

Greedy, 15 draft nodes, drafter and trees as in every other run of this directory; five runs one after the other in 30 minutes. The machine became busier
during that time (compare the two 8-bit runs), so the last column gives attention as a share of the rest of the round, which cancels it.

| Cache | Context and work space | Tokens/s, prompts included | Right answers | Tokens a round | Round, ms | Attention, ms | Attention / rest |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 bits, first run | 1,087 MB | 13.83 | 26 of 26 | 5.64 | 379.6 | 72.9 | 0.238 |
| Packed 6 bits | 896 MB | 13.65 | 25 of 26 | 5.74 | 383.4 | 97.9 | 0.320 |
| Packed 5 bits | 787 MB | 13.02 | 26 of 26 | 5.68 | 399.1 | 98.9 | 0.308 |
| Packed 4 bits | 678 MB | 12.64 | 25 of 26 | 5.57 | 405.5 | 94.3 | 0.286 |
| 8 bits, last run | 1,087 MB | 12.91 | 26 of 26 | 5.64 | 407.0 | 83.9 | 0.244 |

- Unpacking makes attention 33% (6 bits), 28% (5) and 19% (4) slower: 24, 20 and 14 ms of a 380 ms round, so 6.3%, 5.4% and 3.6% fewer tokens a second.
- Tokens a round do not change: the drafter is accepted as often.
- Both misses are the question `bus` (a fact at position 66,375): the thinking finds "06:25", runs a few tokens longer than with 8 bits, and the answer
  is cut after "06:" by the limit of 160 tokens. It counts against clause 3 as run; it is not a failed retrieval.
- 7, 9 and 4 of the 27 replies are token for token those of the 8-bit run; the two 8-bit runs agree in all 27.
- `src/test_packed.cpp` times the unpacking alone: 1,500 to 2,300 ticks a unit in the first-level cache, 2,400 to 3,500 in the kernel's order, against about
  1,000 for one cell of the kernel. Every thread unpacks every block for its own queries. Unpacking a block once for all threads would cut most of it, but
  needs another division of the kernel's work; a plain 6-bit code read with VPMULTISHIFTQB would halve the rest.

## What the two documents proposed, and what came of it

| Proposal | Result here |
|---|---|
| 4-bit codes in blocks of 32 or 64 positions along time, for keys and values ("KV could fall from 1,742 to 602 MiB") | The engine already stores 8 bits (871 MB), so the saving is 0.33 to 0.41 GB, not 1.1. Three times the attention error of the present format, measurable on replies, no time saved. Rejected as a default. |
| "Does tiled execution save time?" | No. The tile instructions take bytes; unpacking costs 14 to 24 ms a round. |
| Compare with INT8, a scale a token, KIVI, only keys or only values changed | Done, table above. Time blocks win among 4-bit formats; keys matter more. |
| Normalisation must survive new tokens (the bound with log Z) | The error of the log total weight grows with coarser keys: +0.002 (8 bits), +0.004 (6), +0.012 (5), +0.037 (4). The whole-model test on replies includes its effect. |
| Affine transform applied to the query instead of unpacking | Not built: with 256 queries on a unit, unpacking once is cheaper than scaling every query, and the codes must become bytes for the tiles in any case. |
| Cheap representation for all old tokens plus precise exceptions | Measured only where the weight goes (`results/heavy_weights.txt`): weights above 1/64 of a query's total carry 6 to 27% of it; 29 to 75% of that falls on the newest 4,096 slots, 80 to 97% on those or on slots that were heavy before. More bits for the newest slots would buy accuracy for little memory. Not built: accuracy is not what is missing. |
| Lossless storage | Exact storage of the present bytes: 6.4 to 6.7 bits, 0.15 GB saved, units of varying size. Not built. |

Also only analysed: a change of basis for the keys of a head (one head: 0.6 bits gained at equal bits, 1.2 with bits assigned by dimension).

## The packed format (`src/far.h`)

`compact = 10 x key bits + value bits`, each 4 to 6. For every unit of 64 slots and every dimension: a least number (int8) and a step (uint8, in sixteenths
of a grid step) on the head's grid; a 4-bit code a number and one or two bit planes for 5 and 6 bits: `level = least + ((c & 15) * step + 8 >> 4) +
(c >> 4) * step`. The encoder picks the nearest level the decoder can make. A unit takes 8,704 (44), 10,752 (55) or 12,800 (66) bytes instead of 16,384.
A block of 8 units is unpacked into the thread's own memory and the unchanged kernel reads it, so the result for a query does not depend on its company and
trees equal plain decoding bit for bit (`bench/test_engine.py` passes with 66). The grid reaches 119 instead of 127 so that every level is a byte; when a
grid becomes coarser the older units are packed again. `src/test_packed.cpp` checks the decoder against a scalar description and the kernel over packed
units against the kernel over their bytes (same bits).

All measurements here were taken at 23b42c0. The branch was afterwards merged with the engine up to 4c20b94 (elementary functions with the same bits on
every machine, ARM); on the merged engine `bench/test_engine.py` passes with the 8-bit cache and with packed units of 6, 5 and 4 bits (cases `66`, `55`,
`44`), and `bench/test_builds.py` finds the build for AVX2 alone equal to the AMX build bit for bit, a packed cache included. Without AVX-512 a unit is
unpacked number by number, which is slow. The ARM build was not tried with packed units.

## Reading time

`results/read.log`. 127,377 tokens in 1,827 s with the recording on (it writes 2.5 GB). By depth: 83.5 tokens/s to 9,600, 73.5 around 38,400, 66.1 around
96,000, 59.8 around 124,800. The weights take the same time at every depth; attention goes from 12% of a pass to 32%. Nothing in the formats above changes
that: reading uses the same kernel over the same bytes.
