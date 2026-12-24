# Muse Glimmer 1.5 30B on four x86 cores, one stream

> Technical notes of the engine, written while it was built. Seven-character version ids belong to a development history that is not public, and the raw logs of the runs are not in this repository. The overview is in the [main README](../../README.md).

22 December 2026. A small engine of its own for the official INT4 weights of Muse Glimmer 1.5 and its DFlash-2 drafter,
on a cloud machine with 4 vCPU and 16 GB of memory, of which 14.34 GB may be used. No GPU, and no change to any weight of
the model.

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
| 27 questions about one long document (`long/results/ask_fresh_w15.json`) | 2d1b640 | 4,225 | 729 | 301 | **14.04** | 26 of the 26 that can be checked |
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

### A second set of weights, with 3 bits where they are enough

The weights above are Meta's INT4 values, 14.2 GB. They do not fit beside this context, and every pass waits for them. [`rounding/`](rounding/README.md) rounds
Meta's BF16 original again, to 3 bits for about half of the weights and 4 for the rest: 12.95 GB in all, of which 98% stay in memory (0.27 GB come from the disk in every pass, and nobody waits for them) (the 52 layers 11.2 instead of 12.5 GB,
the output matrix 0.7, the drafter 1.1). **This is another rounding of the model and not Meta's INT4**, so its quality is measured by itself. All runs after the same 127,377 tokens, one stream (`results/3-bit-127k`):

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

A computer with 16 GB needs the 3-bit weights. `python3 src/setup.py ~/glimmer --set Lemonbuds/Lemon-Drop-30B-3bit` fetches [ours](../../models/lemon-drop-30b-3bit/README.md) instead of Meta's version, 14.5 GB, and checks every file against the published checksum. The same works with any set in this format that somebody has published on Hugging Face. [rounding/convert.py](rounding/README.md) makes one, a night on this Xeon. To publish one, put the directory that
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
core, and 71 instead of 98 on one that is shared with another tenant. A pass of 96 over the small model of four layers takes 110 ms instead of 149. The 4-bit
weights gain nothing from this: they are multiplied as they lie in memory.

**Without tiles the weights are taken apart in registers** (`src/direct.h`). For AMX a quarter of a block is unpacked to memory and multiplied there, because tiles are loaded from
memory. Other processors do not need that detour: a vector of symbols is loaded from where it lies, taken apart and multiplied at once with as many positions as there are registers
for their sums. A pass of 5 positions over four layers of the 3-bit set takes 12.0 ms instead of 17.3 with AVX-512, close to the 10.9 of AMX: up to about five positions the memory
sets the pace there too. With AVX2 it takes a fifth less time. A byte `l + 16 h` goes into the products whole, and the sum of `l` comes off at the end, which saves two of the three
steps that take it apart. That needs an instruction that takes unsigned weights (VNNI). ARM's takes signed ones, so there the top bit of every byte is turned over when the weights are
loaded (`TURN` in `src/codes.h`). The products are written in assembly: clang changed their order, and then each one waited for the one before it. While a thread multiplies a block it
asks memory for the block after the next one, at an even pace: to ask for all of its lines at once takes 4% to 13% longer (`bench/fetch_speed.cpp`, AVX-512, 1 to 8 positions). The
attention over short contexts, too, works out only the rows of its tiles that hold a query (`tile_rows`).

**The engine chooses the format when it loads.** Three formats exist:

| Format | Bytes per 4,096 weights | Exact | Used for |
|---|---:|---|---|
| PACKED, 4 bits | 2,097 | yes | everything that memory has room for |
| TABLED, 7 bits for a pair of weights and a list of rare pairs | about 2,022 | yes | the files, and what does not fit as PACKED |
| COARSE, 3 bits | 1,585 | no | the drafter only |

It measures the free memory and the disk. If the disk is fast, up to 52 matrices (the attention outputs, 14 MB
each) stay in the file and are read again during every pass, which makes room for more PACKED matrices. On a slow disk
fewer are streamed and more stay TABLED.

**Integer products are exact, and every sum of floats has one fixed order.** Activations are 8-bit, with one scale per position
and per group of 256 inputs. Sums run in the same order for any number of positions in a pass, any format and any shape of the draft
tree. A position therefore gets the same bits in a pass of 1, 16 or 96.

**Draft trees.** The drafter proposes 64 words for each of the next 15 positions, and scores them again after the word that a branch has before them. The most
probable nodes, at most 15, form a tree. One pass of the model checks all of them and the pending token: up to 16
positions, one AMX tile of rows. The walk through the tree picks each token exactly as plain decoding would, so a wrong draft costs time
and never changes the text. A node gets in while its probability is worth the time that it adds to the round. The engine measures that time as it goes (`Cost` in `src/glimmer.py`), because
it depends on the machine: with AMX a position adds 0.3% to a round, or 2% with 128K tokens of context, and without AMX 12% to 25%. Smaller trees are better there: by the times of the
small model below and the recorded rounds of six English texts, trees of 3 nodes would write 8% (AVX-512) to 14% (AVX2) more tokens per second than those that suit AMX. (These times are older than `src/direct.h`.) Small trees do not need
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
few hours of 23 December (commits 3511a9d to 1e77af2) a rule hid the message that the window cuts. After 127,377 tokens that is wrong, all the more as document and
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

**The local layers beside a long context** (`long_begin` to `long_means` in `src/engine.cpp`). Their window of 2,048 positions stays in 16 bits. All queries of a
thread go through it together, so its keys and values are read from memory once a pass and not once per query head. Scores wait in the cache until the largest is known,
and then the weights and the sum over the values are computed in blocks. That is 11% to 15% faster than the routine for short contexts, and its squared error is at least three times
smaller. The 16-bit cache uses it too, for the global layers once the context is longer than 2,208 positions. Up to there nothing has changed, and the bits are the same.

## What was checked

| Check | Result |
|---|---|
| Every coded double block decoded again and compared with the published weights | 0 differences |
| All kernels and formats, 1 to 96 positions, against plain loops (`src/test_kernels.cpp`), built for AMX, AVX-512, AVX2 with VNNI, AVX2 alone, and ARM (in an emulator: as an M1, with and without a stand-in for Apple's matrix unit, and as a newer processor), and the products of BF16 numbers that the attention uses, with 1 to 16 rows | 1,227,264 outputs with each build, 0 wrong |
| Attention over the 8-bit cache against double precision, on keys, values and queries of two global layers at a depth of 36,096 (`src/test_far.cpp`; the same bits with AMX, AVX-512, AVX2 with and without VNNI, and ARM with and without a stand-in for Apple's matrix unit) | squared error 4e-5 to 1e-3 of the output, no more than rounding to the grids alone |
| The same in the whole model, against the engine without a long-context cache, on the first 5,760 positions of a long text: mean difference of the log probability of the next token | 0.127, where this engine and llama.cpp differ by 0.12 to 0.14; perplexity 21.65 against 21.63 |
| The same at depth, against the independent reference in llama.cpp, 38,400 scored positions | perplexity 21.91 against 21.94; same first choice at 92.7%; no trend with depth |
| The first four layers of the model as a small one, with caches of 2,048, 4,096 and 16,384 positions (`bench/test_engine.py`): draft trees against one position a pass; a context saved, loaded and stepped back; text written with right and wrong drafts and copies, and a second question after a reply, against plain decoding | the same 64 ids and bits of the logits at every position; the same text |
| Going back in the context after later text had made grids coarser: a question behind the older text, and contexts saved and loaded on both sides of the change (`bench/test_engine.py`, case `back`) | the bits of a new context |
| The small model in builds for processors without AMX, and without BF16 and byte tables too, against the build with AMX (`bench/test_builds.py`): a text, 12 draft trees and a draft, with either cache | the same bits |
| Four layers with made-up weights (`bench/machine.cpp`): this Xeon, compiled by GCC and by clang, an emulated ARM processor, and an Apple M1 Max | the same checksum for the same number of threads |
| Sines, cosines, powers and logarithms of `src/same.h` against glibc (`bench/test_same.cpp`) | 52 million values, 0 differ |
| Trees and copies against a plain search through all paths and places (`bench/test_drafts.py`) | 420 of 420 cases equal |
| Draws of the sampler against their probabilities, and against the draw one place before and with the next seed (`bench/test_drafts.py`) | 12 distributions, 240,000 places, 36 tests: chance explains all differences |
| The draw with a price: with fixed trees against its definition, all outcomes of small trees listed; with trees that know the numbers against the same draw made another way; a word that ends the reply; the price 0 against the exact sampler (`bench/test_drafts.py`) | 40 trees with 4,000 rounds and 6 cases with 20,000: chance explains all differences; with the price 0 the same tokens |
| The drafter's small output matrix against plain loops (`src/test_words.cpp`) | 5,120 scores and 13,312 states, 0 wrong |
| The words that it finds, on 40 recorded rounds: their scores against those from the whole matrix | the same bits |
| The drafter's words, pair scores and the children of a node, before and after this change, small model, 6 drafts | the same words and bits of their own scores; 9,752 differences of pair scores equal to 6e-7 |
| 28 replies after 127,377 tokens, before and after the change of attention and drafts in 2d1b640 | the same 4,510 tokens |
| Attention of the local layers beside a long context against double precision, and the same positions in passes of other sizes, in trees, at other places of the ring and with work handed to another core (`src/test_window.cpp`) | squared error 7e-11 to 3e-7, at most a third of that of the routine for short contexts; the same bits |
| The same in the whole model, new against old routine, 3,840 tokens of the long document from position 30,000 | perplexity 9.802 against 9.814; mean difference of the log probability 0.061; same first choice at 97.0% |
| The whole context of 127,377 tokens against llama.cpp, 122,897 scored positions, run by the thread that owns the reference | perplexity 15.331 against 15.332; no trend with depth |
| The small model before and after the new attention of the local layers, contexts of 20 and 700 tokens, trees and drafts | the same bits, 90,880 numbers |
| The same small model with the files of the old and the new converter, before and after the last changes, contexts of 20 to 4,000 tokens, either cache | the bits of 363,520 numbers |
| Tree decoding against plain decoding: tokens, and the bits of 64 logits at every position | the same tokens, 64 ids and logits at all 93 positions of 3 prompts |
| The small model with 5, 60 and 140 MB less memory than its weights need, with and without matrices marked for the disk (`bench/test_engine.py`) | the same bits; 8, 12 and 16 matrices come from the disk in every pass |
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
| Asking for lines a second time, 64 lines ahead | A matrix alone 2.7% faster, whole passes 1 to 4% slower |
| Asking for lines past the second-level cache (`prefetchnta`) | The same speed or up to 45% slower |
| The kernel for many positions (`src/wide.h`) for the 4-bit weights too | 44 to 48 ticks a tile product on quiet cores, where the general kernel takes 45 to 47 |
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
  With the 3-bit set the whole model needs 13 GB, so 16 GB of memory is the least. `bench/test_engine.py` has not run with an AVX2 build yet, and no other processor was timed.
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

  **The whole model on that M1 Max**, twice on 24 December: Meta's INT4 weights, 8 threads, nine replies, prose sampled and the rest greedy (`bench/whole_model.py`), beside other programs. Both runs wrote the
  same letters. Tokens a second, without the time for reading the question:

  | | Code | English prose | After a document of 16,157 tokens |
  |---|---:|---:|---:|
  | Version c51e7ec, 0.39 GB of the weights read from the disk in every pass | 5.6 to 7.0 | 4.1 to 7.4 | prose 4.9, code 6.1 |
  | Version 991179d, all 15.0 GB in memory, while macOS had memory to spare | 14.6 and 16.7 | 6.0 and 8.6 | |
  | The same run, while macOS compressed memory | 1.9 | 3.3 | prose 1.1, code 1.1 |

  A round took 241 to 343 ms in the good minutes and 0.55 to 3.7 seconds in the bad ones, in which the system unpacked up to 5.4 GB of compressed memory for every round. The engine reads its
  weights in a circle, so when other programs need memory, macOS compresses just what is needed next. The document was read at 37 and at 30 tokens a second.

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
- Beside other programs: at a barrier all threads wait for the last one, and a pass of the 52 layers has about 700 barriers. One other busy program on this machine takes an eighth of it, but it
  pushes one thread off its core for milliseconds at a time, and all others wait. So without AMX a pass of the target now goes in stages (`src/stages.h`, `src/free_pass.h`; the idea is from
  `inkling/stages.h` of the ternary engines). A stage is cut into pieces. A thread computes a piece in memory of its own, and the first one that has it puts it into its place. Whoever finds
  nothing left to do begins a late piece again, so no thread waits for one that is not there. The results are the same bit for bit, also if threads fall asleep at random in the middle of the
  work (`-DLATE=200`). The middle of 40 passes in milliseconds, four layers and the output matrix in 4 bits after 131,072 tokens, AVX-512, both ways in turns within the same minute:

  | Positions in the pass | 1 | 4 | 8 | 16 | 96 |
  |---|---:|---:|---:|---:|---:|
  | Nothing else running, barriers | 30.7 | 34.1 | 39.6 | 66.8 | 446 |
  | Nothing else running, stages | 30.9 | 34.4 | 40.2 | 68.1 | 451 |
  | Beside one busy program, barriers | 48.0 | 56.0 | 56.9 | 96.0 | 553 |
  | Beside one busy program, stages | 35.8 | 42.9 | 52.5 | 88.3 | 561 |

  With AMX the engine keeps its barriers: there stages make passes of 8 and more positions 2% to 6% slower on a machine that does nothing else, as the servers do for which it is meant.
  `-DSTAGES=1` and `-DSTAGES=0` choose. The drafter and its reading of the context still have barriers in all builds.

  In stages more threads can help than the sums are divided among, and slow cores do not hold up fast ones: a helper takes a piece only if it will be done before the others have done the rest.
  Tried with two threads and two helpers on this Xeon: 2% to 5% slower than four threads with 8 or more positions in the pass, 10% with 1 and 13% with 4, because the search over the long
  context then has only one piece for each of the two threads. With helpers slowed down to half the speed of the others, the four were 1.26 to 1.33 times as fast as two threads alone.
  No processor with slow cores was tried. `src/setup.py` takes one thread for every fast core.
- A language that the drafter knows less well is the slowest kind of text here, at 2.5 to 3.7 tokens per pass, because the drafter knows it less well.
- The 40 tasks ran with a context of 2,048 tokens and replies of up to 768, on version 64c0dab. The results in
  [long/README.md](long/README.md) were measured before the attention kernel described above. A context takes 136 MB for the ring and 6.7 MB for every
  1,000 tokens.
- Beyond 38,400 positions the only evidence of quality so far is the 27 questions.
- The drafter is rounded to 3 bits, which costs 3% of the accepted tokens and never changes the output.

## Files

- `src/setup.py`: everything from a copy of this repository to a conversation, in one command. `src/ready.py` fetches a set of weights that somebody has published in the engine's format,
  `src/hub.py` files from Hugging Face in general, and `bench/test_ready.py` tests that without the network.
- `src/codes.h`: the formats, their encoders and decoders. `src/convert.py`, `convert.cpp`, `checkpoint.py`: from the published files to
  the engine's files. `src/symbols.py`: makes the table of frequent pairs.
- `src/far.h`: attention over a long context, `src/far_plain.h` the same for processors without AMX, `src/apple_unit.h` the matrix unit of Apple's processors, `src/test_far.cpp` its test, `src/grids.bin` where its grids start. `src/test_window.cpp`: test of the local layers' attention beside a long context. `long/`: work and results at 128K.
- `src/words.h`: the first look at the drafter's words, `src/test_words.cpp` its test, `src/make_draft_head.py` makes its matrix.
- `src/sweep.h`: matrix products, `src/wide.h`: those of the 3-bit weights for more than 32 positions, `src/direct.h`: those for up to 16 positions on processors without AMX, `src/apple.h`: those of the 4-bit weights for more than 16 on Apple's matrix unit. `src/tiles.h`: tile instructions, and what replaces them on processors without AMX. `src/avx2.h`: AVX-512 for processors with only AVX2. `src/neon.h`: the same for ARM, `src/names.inc` the names that both give, `src/system.h`: threads, files and pages on Linux and macOS, `src/stages.h`: work that waits for no thread, `src/free_pass.h`: a pass of the target made of it, `src/same.h`: sines, logarithms and powers with the same bits everywhere, `bench/test_same.cpp` its test. `src/engine.cpp`: the model, the drafter, loading, threads and a C interface.
  `src/glimmer.py`: draft trees, sampling and the generation loop. `src/test_kernels.cpp`: kernel tests.
- `src/chat.py`: a conversation in the terminal, also about a long text that `long/prefill.py` has read before.
- `bench/tasks.py`, `run_tasks.py`, `grade.py`: the tasks, the timed run and the grading.
- `bench/test_drafts.py`, `test_engine.py`: tests of the draft trees with the sampler and of the whole engine, the second on a model of four layers made by `small_model.py`.
- `bench/test_builds.py`: do builds for different processors compute the same?
- `bench/machine.cpp`: how fast would the engine be on a machine, and does it compute the same there? Needs no weights.
- `bench/whole_model.py`: how fast does the whole model write and read on a computer, once `src/setup.py` has put it there? Prose and programs with a short context and behind a document.
- `bench/kernel_speed.cpp`: how fast does a machine multiply weights that lie in its cache, and how fast does it read memory? Ten seconds. On the Xeon here: 183 ns for a block of 8,192 weights
  in 3 bits and 1 to 16 positions, and 53 to 64 GB a second. On a Mac it times the 4-bit weights with Apple's matrix unit and without it.
- `bench/fetch_speed.cpp`: the same kernel with weights that come from memory, in three orders and with ten ways to ask for them early. For processors without AMX.
- `bench/read_speed.cpp`: how fast do threads read memory if they do nothing else, and with which hints? What a kernel can reach at best. The Xeon here: 18 GB/s with one thread, 68 with four.
- `bench/unit_speed.cpp`: what the products on Apple's matrix unit take, what the core's own work takes, and both together.
- `bench/search_speed.cpp`: the search behind a long context by itself, for 1, 2, 4 ... threads. On Apple's processors with and without the matrix unit, and the parts of its time.
- `bench/record.py`: replies to many prompts at once, 32 contexts in a pass, with the states and the best tokens that a drafter learns from.

## Reproduce

Step by step, what `src/setup.py` does and the tests of this work. It needs Linux on a Xeon with AMX (Sapphire Rapids or later) or, slower, on another x86 processor with AVX2; 16 GB of
memory, 16 GB of disk, g++ 13 or later, and Python with `numpy` and `tokenizers`. How fast it would be on another machine, also on a Mac, can be measured without the model:

```sh
g++ -O3 -std=c++17 -march=native -Isrc bench/machine.cpp -o machine -lpthread                 # Linux
clang++ -O3 -std=c++20 -mcpu=apple-m1 -DTHREADS=8 -Isrc bench/machine.cpp -o machine          # a Mac with eight fast cores
./machine /tmp/made-up                                                                        # writes 1.5 GB there, takes 2 GB of memory and a few minutes
```

The model itself:

```sh
cd src
F="-O3 -march=native -std=c++17"
g++ $F test_kernels.cpp -o test_kernels && ./test_kernels          # kernels against plain loops
g++ $F -fopenmp test_far.cpp -o test_far && ./test_far             # attention over a long context against double precision
g++ $F test_window.cpp -o test_window -lpthread && ./test_window   # the same for the local layers
g++ $F test_words.cpp -o test_words && ./test_words                # the drafter's small output matrix
g++ $F -shared -fPIC engine.cpp -o libglimmer.so -lpthread
g++ $F -shared -fPIC convert.cpp -o libconvert.so -lpthread
python convert.py --lib ./libconvert.so --out ~/glimmer            # reads the two published INT4 checkpoints, writes 15 GB; with more than 16 GB of memory add --plain --drafter-bits 4
python make_draft_head.py lm_head.safetensors moments.npy ~/glimmer/draft_head.bin    # optional; its docstring says what the two files are
cd ../bench
python test_drafts.py                                              # draft trees, copies and draws, no model needed
python small_model.py ~/glimmer ~/glimmer-4 && python test_engine.py ../src/libglimmer.so ~/glimmer-4    # the whole engine on four layers, 2 minutes
python tasks.py > tasks.json
python run_tasks.py --lib ../src/libglimmer.so --weights ~/glimmer --tasks tasks.json --out run.json --mode both
python grade.py --tokenizer tokenizer.json --tasks tasks.json run.json --texts texts      # tokenizer.json of the model
python ../src/chat.py --weights ~/glimmer --tokenizer tokenizer.json                                # talk to the model; tried on the small one so far
```

The weights of these runs were written by this converter from a local copy of the published tensors, because the first download had used
an older format of the engine. Its reader for the published files (`checkpoint.py`) was checked against that copy on six tensors of
the model, all equal. That it now stores three more kinds of matrices as TABLED was tested on files made from these with the same encoder, which
decodes every block again.
