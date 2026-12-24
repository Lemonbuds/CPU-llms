# Muse Glimmer 1.5 with 128K tokens of context on 4 cores and 14.34 GB

> Technical notes of the engine, written while it was built. Seven-character version ids belong to a development history that is not public, and the raw logs of the runs are not in this repository. The overview is in the [main README](../../../README.md).

Goal: one request with at least 128,000 tokens of context, on the same machine as the rest of this directory (4 vCPU with AMX, memory capped at
14.34 GB including file cache), at a speed and quality close to the short-context engine.

Result, measured on 2026-12-22 after a context of 127,377 tokens:

| | short context (this engine) | 127,377 tokens of context |
|---|---|---|
| questions with a short checked answer | 13.2 tokens/s (the 40 tasks of `../README.md`, contexts up to 1,021 tokens) | 7.04 tokens/s over 599 s, 27 replies; slowest 120 s: 6.06 |
| the same with a draft tree of 11 nodes instead of 15 | | 7.86 tokens/s (8 replies) |
| free prose of 1,200 tokens (summary, essay in a second language, code explanation) | 6.3 to 11.6 tokens/s (control, 4,073 tokens of context) | 3.6 to 7.6 tokens/s with 11 nodes, 3,600 tokens over 791 s |
| answers checked | | 27 of 27 right, in each of two runs (22 planted facts, 5 questions that need several facts or none) |
| reading the prompt | 60 to 79 tokens/s | 58 tokens/s at the start, 30 at 125K; 127K tokens in about 55 minutes, once; then saved |

So the context is there and it is used correctly, at about half the short-context speed on the same kind of task. 10 tokens/s at 128K was not reached on this machine; the
section "What sets the speed" says what stands in the way, in numbers.

## What had to change

The engine of this directory kept 75 KB of cache for every token (52 layers and the drafter): 9.8 GB at 128K, beside 14.2 GB of weights, under a
cap of 14.34 GB. It could hold about 6,000 tokens.

1. **Ring for the local layers.** 39 of the 52 layers and the drafter look back 2,048 positions. Their keys and values now live in a ring of
   2,208 positions (136 MB, whatever the length of the context). Up to that length the engine is bit for bit the old one.
2. **Global layers in INT8.** The 13 global layers see everything. Their keys and values are stored as INT8 with one scale per vector:
   6.7 KB per token, 0.87 GB at 128K (BF16 would take 1.75 GB). Switched on above 32,768 positions.
3. **One-pass attention for long contexts** (`attend_long`). Scores by integer AMX (`TDPBSSD`) straight from the stored bytes, weights as
   unnormalised `exp` (a score is below 44 in size, so nothing overflows), values by `TDPBF16PS`, blocks of 512 positions so that everything stays
   in the L2 cache. One thread and one head: 14.7 ms for 131,072 keys and 128 queries.
4. **Memory plan.** With the context in memory, more of the weights are read from the disk in every pass (the plan streams all attention
   outputs, then query projections, then gates, then down projections, only as many as needed). The gate matrix gets its own step when it is
   streamed, because a step can wait for one matrix.
5. **Saved contexts.** `Glimmer.save` and `load` write and read a context (0.9 GB at 128K); reading the ring alone takes under a second, which
   is how several questions are asked about one document.

Two bugs were found on the way and fixed: the plan could stream a number of matrices that is not a multiple of the reader's four slots (wrong
matrix in a slot, crash), and the drafter was started one pass early when a prompt ended exactly on a pass boundary.

## Quality

Any change in the last bits of an attention sum changes about 2% of the best tokens after 2,000 tokens, because the model rounds its activations
to INT8. So long contexts are compared statistically, and by answers.

| check | result |
|---|---|
| context 2,048, three tasks, against the engine before these changes | identical tokens |
| 6,000 tokens of text, ring and old arithmetic, against the old engine | the same 64 best tokens everywhere, log probabilities equal to 4e-15 |
| the same text, perplexity after position 2,200: old arithmetic / long attention in BF16 / INT8 | 11.358 / 11.337 and 11.366 (two variants) / 11.359 |
| best token the same as the old arithmetic: BF16 long attention / INT8 | 97.2 to 97.8% / 97.7% (two BF16 variants among themselves: 97.6%) |
| 2,500 tokens after 16,384 tokens of context: old arithmetic / INT8 long attention | perplexity 10.941 / 10.942 |
| the same short context placed at position 0 / 8,192 / 61,440 / 120,320 | perplexity 14.48 / 14.45 / 14.50 / 14.51 |
| saved, loaded, scored again | identical perplexity |
| `attend_long` against double precision on random data, 131K keys | error 2.5e-4 of the output (the short routine: 6.1e-4); INT8: 8.5e-3 |

Whole document, every token scored from all that stands before it (`prefill.py --score`), by stretch of 9,600 tokens:

| positions | text | perplexity |
|---|---|---|
| 0 to 48K | Frankenstein | 23.0, 21.3, 21.3, 22.1, 20.0 |
| 48K to 81K | encyclopedia, second language | 10.9, 9.6, 10.8 |
| 81K to 94K | Python source | 5.9, 4.4 (stretches that also hold some of the neighbours) |
| 94K to 125K | Moby Dick | 28.4, 23.8, 28.3 |

No drift with depth inside a text. The first 5,760 tokens score 21.76 against 21.63 with the old arithmetic.

A trap worth knowing: text inside a user message of the chat frame is predicted much worse than the same text bare (Moby Dick: 27.6 in the frame,
12.1 bare, both with the reference arithmetic). A first comparison of "long context in the frame" with "short context bare" looked like a loss of
quality and cost two hours. With the same frame, 2,500 tokens are predicted at 27.7 after 2,048 tokens, 29.2 after 16,384 and 27.6 after
121,999 (`depth.py --head`).

### Questions after 127,377 tokens

The document (`build_doc.py`): Frankenstein, encyclopedia articles in a second language, Python source, Moby Dick, with 22 invented facts planted between
paragraphs from position 1,533 to 125,372, in two languages and Python. Greedy decoding, draft tree of 15 nodes.

| run | replies | right | tokens | seconds | tokens/s | slowest / middle / fastest 120 s |
|---|---|---|---|---|---|---|
| planted facts, first context | 22 | 22 of 22 | 3,083 | 499 | 6.18 | 5.05 / 6.04 / 6.62 |
| planted facts and calculations, second context, final engine | 27 | 27 of 27 | 4,220 | 599 | 7.04 | 6.06 / 7.12 / 8.17 |
| calculations and free prose, first context | 8 | 5 of 5 checked | 4,722 | 1,122 | 4.21 | 2.71 / 3.45 / 6.82 |

"Right" for the calculations: a sum of two numbers from documents 96K tokens apart (800), a two-step look-up, which of three facts comes first
and last (25K, 98K and 117K into the context), a question in the second language about English and Python facts, and a fact that is not there ("not stated").
The first context was read partly by earlier builds; the second was read in one go by the final one, and gives the same answers.

Free prose, 1,200 tokens a reply, the same three questions after a control prompt of 4,073 tokens (pieces of the same documents) and after
the 127K tokens:

| reply | 4,073 tokens: tokens a round, ms a round, tokens/s | 127,377 tokens, 15 nodes, first engine | 127,377 tokens, 11 nodes, final engine |
|---|---|---|---|
| summary of Frankenstein | 2.81, 372, 7.56 | 2.57, 727, 3.53 | 2.58, 638, 4.05 |
| essay in a second language | 2.50, 395, 6.33 | 2.20, 716, 3.07 | 2.24, 618, 3.62 |
| explanation of `ArgumentParser` | 4.80, 412, 11.64 | 4.41, 748, 5.89 | 4.25, 562, 7.56 |

The drafter is accepted about as often after 127K tokens as after 4K (it sees 2,048 positions either way); prose is slow in both because
few drafted tokens are accepted. The difference is the length of a round.

### Later runs: coarser caches, 40K tokens, an independent engine

Same 27 questions after 127,377 tokens, 11 draft nodes, one format of the global cache per run (`results/askB11.json`, `askK.json`, `askN.json`):

| global cache | memory | right | tokens/s | round | read from disk a pass |
|---|---|---|---|---|---|
| 8-bit keys and values | 0.87 GB | 27 of 27 | 6.71 | 662 ms | 1.51 GB |
| 4-bit keys, 8-bit values | 0.68 GB | 27 of 27 | 6.94 | 650 ms | 1.34 GB |
| 4-bit keys and values | 0.46 GB | 27 of 27 | 8.38 over 511 s (slowest 120 s: 7.39) | 533 ms | 1.06 GB |

After 40,640 tokens (8 questions, all right in every run, `results/ask40_*.json`): 8 bits 10.97 tokens/s with 11 nodes and 11.71 with 15; 4 bits 12.05
and 11.49. Reading those 40,640 tokens runs at 54 to 84 tokens/s.

The questions do not tell the formats apart, so a finer measure: the log probability of every one of the first 5,760 positions of the framed
document against the engine's old arithmetic (16-bit keys and values), mean absolute difference, and positions that differ by more than 1 nat.

| keys / values | mean difference | above 1 nat |
|---|---|---|
| 8 / 8 bits | 0.129 | 83 |
| 6 / 6 | 0.138 | 105 |
| 7 / 4 | 0.184 | 162 |
| 8 / 4 | 0.191 | 175 |
| 6 / 4 | 0.194 | 176 |
| 4 / 8 | 0.216 | 221 |
| 4 / 4 | 0.251 | 267 |

0.12 to 0.14 is the floor of this measure: an independent engine (llama.cpp with the reference arithmetic and a float16 cache, run on the first 18,400 positions) differs from this one by 0.137, with perplexity 22.69 against 22.72, the same best token at 93.0% of the
positions and no drift with depth. Positions that flip are scattered and differ between any two engines: the model rounds its activations to 8
bits, so any change of the last bit moves some later tokens. So 8 bits (and 6) for the cache are at the floor, and 4 bits on either side move the
output measurably while every question is still answered. 4 bits are a speed option, not a lossless one. Perplexity on this text even falls a
little with coarser grids (21.76, 21.44, 20.98), a smoothing effect, which is why it is not the measure used here.

### Runs of 22 December, engine 2d1b640, weights file written afresh

After 127,377 tokens, 15 draft nodes, context renewed from the saved one (`results/ask_fresh_w15.json`, `ask_fresh_open.json`):

- 27 questions with short answers: 4,225 tokens in 301 s = 14.04 tokens/s with the reading of the questions, 15.22 while generating; slowest
  120 seconds 13.11; 26 of 26 automatic checks right and the one reply without a check right by hand.
- Three free replies of 1,200 tokens: summary 6.82, essay in a second language 7.62, explanation of code 11.87 tokens/s; 3,600 tokens in 440 s = 8.18.

The disk decides these numbers. The cloud disk serves a file written hours ago at 0.07 to 0.6 GB/s and a file written minutes ago at 2.4 to 3.8
GB/s. With the old file the same run gave 2.3 tokens/s, 73% of it waiting for the disk. Before a timed run:
`dd if=weights.bin of=weights.new bs=16M iflag=direct oflag=direct && mv weights.new weights.bin`, the same for the other files of the model.

### The 40 varied tasks after 127,377 tokens ( model files rewritten before the run)

The tasks of `bench/tasks.py`, each opened by a line that it has nothing to do with the documents, asked after the whole document
(`results/tasks127_run.json`; up to 768 tokens a reply, 15 draft nodes). 40 replies, 18,225 tokens in 1,791 s = 10.18 tokens/s with the questions,
10.73 while generating. Any 120 seconds: slowest 5.20, middle 9.05, fastest 20.06.

| kind | replies | right (bench/grade.py) | tokens/s after 127K | tokens/s at a short context |
|---|---|---|---|---|
| math | 10 | 10 of 10 | 17.9 | 20.3 |
| code | 5 | 4 of 5 | 19.8 | 19.9 |
| edit | 2 | 2 of 2 | 16.1 | 17.2 |
| json | 2 | 2 of 2 | 19.8 | 24.5 |
| free text | 21 | not graded | 8.4 | 11.2 |
| all | 40 | 18 of 19 | 10.18 | 13.21 |

The one reply that is not right was cut at 768 tokens while still going, as it was at the short context, where the
grade was 17 of 19. Free text is slow in both: 2.6 to 3.0 tokens are accepted a round, whatever the context.

An independent engine (llama.cpp, float16 cache, reference arithmetic) scored all 127,377 positions of the document: over the 122,897 positions
that both scored, perplexity 15.332 against 15.331 here, the same best token at 92.4%, mean absolute difference 0.158 with a signed mean of
0.0001, and the same distance in the last 10,000 positions as in the first 16,000.

## What sets the speed

A round is one draft and one pass of the target model over the draft tree. After 127K tokens, with 16 rows in the pass:

| part of a round (677 to 785 ms) | share |
|---|---|
| attention of the 13 global layers over 127K positions | 36 to 37% |
| gate and up projections | 22 to 24% |
| down projections | 11 to 12% |
| waiting at barriers, of which for the disk 0 to 5% | 11 to 15% |
| drafter | 6% |
| everything else | 10% |

- **Memory.** Weights 14.2 GB, context 1.11 GB, other processes about 0.3 GB, cap 14.34 GB. What does not fit is read from the disk in every
  pass: 1.2 to 1.7 GB at 2.7 to 3.2 GB/s, so 0.4 to 0.63 s. A round cannot be shorter than that, whatever the processor does. Each 0.1 GB less
  in memory is worth about 35 ms of a round.
- **Attention.** 13 layers, 512 queries, 131K keys, 128 numbers: 2.2e11 multiply-adds for keys and as many for values in every pass. Measured:
  2,060 cycles for 32 queries against 32 positions (integer scores 324, `exp` and rounding 618, value product 422, value decoding 359). The 24 tile
  products alone are about 310 of them; 20% can still be saved by cheaper conversions, not a factor of two.
- **Global attention is diffuse.** Measured on the model at 14K: 30 to 87% of the keys are within 12 logits of the best one; the mass beyond 12
  logits is 2e-4 to 2e-3 (worst head 2e-2). So old positions cannot be pruned, kept on disk, or fetched by a sketch.
- **Fewer nodes.** Attention is paid per node, the weights are not. With 11 nodes instead of 15 a round takes 569 ms instead of 678 and gives
  4.47 instead of 4.80 tokens: 7.86 tokens/s against 7.08 on the same 8 questions.

Where 10 tokens/s would come from on this machine: 0.4 GB less to read per pass (keys and values at 5 to 6 bits instead of 8 would give 0.2 to
0.3 GB, to be proven harmless), the 20% in attention, and 11 nodes. Together about 9; the rest needs either more memory or a drafter that is
right more often on prose. On a machine where weights and context fit in memory, a round is the short-context round plus the 0.25 s of attention.

## Files

| file | what |
|---|---|
| `../src/engine.cpp`, `../src/glimmer.py` | the engine: ring, INT8 cache, `attend_long`, plan, save and load |
| `build_doc.py` | the document with planted facts and the questions |
| `prefill.py` | read a long prompt once, save it; resumes; `--score` notes how every token was predicted; `--keep` copies at given depths |
| `ask.py` | questions after a saved context, with the check of answers and the 120 s windows |
| `depth.py` | the same text after contexts of several lengths, reference or fast arithmetic, with or without the chat frame |
| `context_benefit.py` | saved long context against a short bare one (see the trap above) |
| `score_text.py` | a text of some thousand tokens with the old engine, the reference mode, or the long path |
| `test_attention.cpp` | both attention routines against double precision, timings, cycle counts with `-DLONG_PROFILE` |
| `convert_keys.py` | one-off conversion of contexts saved with the first INT8 key layout |
| `tok.py` | tokenizer calls for old and new versions of `tokenizers` |

Build: `g++ -O3 -march=native -std=c++17 -shared -fPIC -pthread src/engine.cpp -o libglimmer.so`. Do not compile while a model process runs: only
one fits in memory.

```
python long/build_doc.py ...                                                          # prefix.npy, questions.json
python long/prefill.py --lib libglimmer.so --weights W --tokens prefix.npy --dir CTX --score
python long/ask.py --lib libglimmer.so --weights W --dir CTX --questions questions.json --tokenizer tokenizer.json --out run.json --width 11
```
