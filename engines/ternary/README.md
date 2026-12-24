# Ready-made models with three-value weights, on an ordinary processor

> Technical notes of the engine, written while it was built. Seven-character version ids belong to a development history that is not public, and the raw logs of the runs are not in this repository. The overview is in the [main README](../../README.md).

23 and 24 December 2026. Two engines for language models whose weights are only −1, 0 and 1 (or five levels): [`bonsai/`](bonsai/) runs Qwen 3.8 27B,
[`inkling/`](inkling/) runs Inkling 2 Mini. Nothing was trained; the models are used as their makers publish them. Everything here was measured with one request at a
time on 4 virtual cores of a server (Xeon of the 5th generation, with AVX-512 and AMX), 16 GB of memory and no graphics card. The engine for Qwen also runs without AMX, with
AVX2 only, and on Macs with Apple's processors ([below](#other-processors)). One command sets it up: [Use](#use).

The idea comes from a side remark in one of the papers of a literature review. On an ordinary processor the
speed of writing is set by how many bytes of weights must be read for a word. Models that come with three values a weight need a third to a half of the bytes, and some
good ones have appeared in the last months.

## Result

Tokens a second for one user with a short context, the words drawn as the makers of the models advise. "Without our changes" is today's llama.cpp (b13636), built
for this processor and run on it with the same settings. Qwen's numbers are from the same quiet night hour, those of Inkling from the day. The server is shared, and by day everything
on it is slower: there llama.cpp wrote Qwen's story at 1.9, and this engine at 9 to 14.

| Model | Part | Without our changes | This engine |
|---|---|---|---|
| **Qwen 3.8 27B** as [Ternary Bonsai 2.5](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) | story | 2.3 | 14 to 16 |
| | code | 2.3 | 20 to 26 |
| | reading a text | 4 | 115 to 145 |
| **Inkling 2 Mini** as [T-Inkling2-Mini](https://huggingface.co/TernaryNet/T-Inkling2-Mini-GGUF); without our changes [the ordinary file](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), because llama.cpp cannot read this one | story | 5.2 | 20 to 29 |
| | code | 5.5 | 25 to 35 |
| | reading a text | 20 | 120 |

The makers of Bonsai publish their model twice: in a file of 7.9 GB for ordinary llama.cpp, which is the one in the table, and in one of 5.9 GB for their own version of
it. This engine uses the smaller one; both have the same weights. Ordinary llama.cpp reads the smaller one too, but has only plain C for it on x86, and writes 0.34 tokens a
second. Its own guessing with the head in the file (`--spec-type draft-mtp`, 3 guesses) changes little: by day 1.75 instead of 1.9 in the story and 2.2 instead of 2.1 in code. The original Qwen 3.8 27B in the
[usual 2-bit file](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) of 9.9 GB writes 1.1 tokens a second with llama.cpp and reads 4 to 8. For Inkling the numbers of
llama.cpp are without its drafter, with which it was slower (3.7 to 3.9).

**Against others.** [openset-llm](https://github.com/opensetlabs/openset-llm/blob/main/docs/benchmarks.md) is the fastest CPU engine for this family that we found published. It
runs the version before, Ternary Bonsai 2 27B, which has the same size. Its 24 prompts, 256 tokens each, always the likeliest word, one user:

| | Processor | Writing, median | Reading |
|---|---|---|---|
| this engine | 4 virtual cores, Xeon of the 5th generation | 28.9 (the 24 prompts: 12.8 to 45.5) | 118 |
| openset-llm (published) | 8 virtual cores, Ice Lake Xeon | 17.0 and 19.7 on two pairs of machines | 42 to 48 |
| openset-llm (published) | 8 virtual cores, AMD Zen 4 | 21.1 | 30 to 41 |
| ik_llama.cpp (published there) | 8 virtual cores, Ice Lake Xeon | 4.0 and 4.6 | 20 to 23 |

The makers of Bonsai [publish speeds](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) for graphics chips only, in their own version of llama.cpp, without and with the same guessing head:
23 and 29 tokens a second on an Apple M4 Pro, 11 and 24 on the graphics unit of a Core Ultra laptop, 6 and 9 on the neural unit of a Galaxy S26 Ultra, and about 300 on an NVIDIA H200.

**With 128K of context**, one user:

| | Inkling 2 Mini, this engine | Qwen 3.8 27B, this engine | [Glimmer 1.5 30B in 3 bits](../glimmer/) |
|---|---|---|---|
| Tokens in the context before the task | 131,977 | 131,658 | 127,377 |
| All tasks together | 20.2 | 13.4 | 12.0 |
| English prose | 15 to 21 | 9 to 11 | 8.8 |
| Code | 25 to 39 | 13 to 23 | 21 |
| Reading the document (once; the context can be saved) | 18.4 minutes | 26 minutes | 37 to 55 minutes |
| The project's 8 coding tasks solved completely | 1 without thinking | 5 with thinking; 5, 5, 4 and 4 without, in four runs | 7 with thinking |

A document of this length was not given to llama.cpp: at the speed measured above it would read Qwen's for nine hours or more.

**Quality.** The project's 8 coding tasks were run against their tests, the stories were read.

| | Coding tasks solved completely | Stories |
|---|---|---|
| Qwen 3.8 27B, short context, without thinking | 11 of 24 (each task three times) | coherent, the plot holds |
| Qwen 3.8 27B, after the long document | 18 of 32 without thinking (each task four times), 5 of 8 with it (132 to 386 seconds each, thoughts of at most 3,000 tokens) | coherent, the plot holds; a few small slips |
| Inkling 2 Mini, after the long document | 1 of 8 without thinking, 3 of 5 with it (148 to 716 seconds each) | good sentences, but the plot loses its thread |
| Glimmer 1.5 30B in 3 bits, after the long document, with thinking ([tests](../glimmer/)) | 7 of 8 (50 to 133 seconds each) | original texts; not compared side by side |

[HumanEval+](https://github.com/evalplus/evalplus), 164 programming tasks that are widely used to compare models:

| | HumanEval+ | MBPP+ |
|---|---|---|
| Qwen 3.8 27B, this engine, without thinking, always the likeliest word | 87.2% (143 of 164) | 76.2% (288 of 378) |
| the same with thinking (medium, at most 4,000 tokens of it), words drawn as the makers advise | 92.7% (152 of 164) | |
| Glimmer 1.5 30B in 3 bits, with short thinking | 93.9% (154 of 164) | 78.6% |
| Inkling 2 Mini in three values, as its makers report | 90.9% | 73.1% |

So the first row is without the thoughts that the others had. With them Qwen solves 11 tasks more of HumanEval+ and loses 2, and its replies are twice as long, 1,037 tokens on average; 6 tasks only Glimmer solves
there, 4 only Qwen. On MBPP+ the distance to Glimmer is within chance: 30 tasks only Glimmer solves, 21 only Qwen. 16 of
Qwen's 378 replies there did not end within 2,048 tokens, most of them because it went on writing tests for a finished function. All replies are in the development archive.

**In practice.** People read about five tokens a second, so all three models write faster than one reads, also after a document of 130,000 tokens. With a short context Qwen 3.8 writes a story of
1,000 words in a minute and a half and a program of 800 tokens in 35 seconds; with llama.cpp the same take ten and six minutes. A page is read in five seconds instead of almost three
minutes. A document of 130,000 tokens is still a matter of 26 minutes, so its context is saved, and loaded again in seconds. For code that must be right, Glimmer remains the best of the three
on this machine.

## Other processors

The engine for Qwen is one source. Where a processor lacks an instruction, another way to the same number takes its place, so the results are the same to the last bit:
[`tiles.h`](src/tiles.h) does the work of AMX, [`avx2.h`](src/avx2.h) and [`neon.h`](src/neon.h) that of AVX-512, and [`narrow.h`](inkling/narrow.h) multiplies three weights at a time
with the small tables that AVX2 and ARM have. All three versions on the server of the tables above, in turns in a quiet hour, and an M1 Max with macOS:

| Built for | Story, tokens a second | Code | A pass with 1, 4, 8, 16 words, ms | Reading, tokens a second |
|---|---|---|---|---|
| AVX-512 and AMX | 12.9 | 20.4 | 111, 137, 190, 267 | 115 to 145 |
| AVX-512 without AMX (Ice Lake, Zen 4 and later) | 14.3 | 20.2 | 111, 134, 219, 423 | 36 to 42 |
| AVX2 only (nearly every x86 processor since 2013) | 6.6 | 8.5 | 204, 353, 572, 1016 | 15 |
| Apple M1 Max, 8 threads, beside other programs | 19.8 | 22.6 | 89, 166, 288, 796 | 63 |

The three x86 rows are from before the faster look-ups (point 2 below). With AVX2 only these write the same story 1.7 times and the same code 1.4 times as fast: 7.7 and 8.0 tokens a second where the version before,
in turns with it in a busy hour, had 4.5 and 5.8.

With a short context AMX matters for reading, and for passes of 6 words and more since the change under point 2 below, which came after the two speeds in the first row. Otherwise a processor with AVX-512 waits for its
memory and not for its arithmetic. The three x86 versions wrote the same 200 words of code; the first story differs, because with AMX the message is read with other roundings.
The Mac's speeds come from `checks/speed.py`, 200 words each; its words are the same as those of the server without AMX. After the first 4,096 tokens of a book it wrote the story at 20.3 and the code at 20.7. The model took
7.9 GB of memory there. After 131,072 tokens of the book it wrote the story at 9.0 and the code at 9.4, with 11.4 GB of memory. Reading them took 81 minutes, at 64 tokens a second in the beginning and 17 in the end; other programs kept the Mac busy all the time. Since then Apple's processors have a search of their own (point 9 below). Four runs in turns behind 131,072 tokens (`--repeat`), new, old, new, old, the same words
in all: the story at 12.6 and 15.3 tokens a second against 9.6 and 13.0, the code at 14.6 and 13.5 against 10.8 and 11.7, and the document's end read at 32 and 34 against 16 and 25.

After 131,658 tokens the search in the document adds arithmetic, and there AMX helps. In a busy hour of the day, in turns: with AMX 9 tokens a second in the story and 13 in code, with AVX-512 only 6 to 7 and 9 to 11, with
AVX2 only 3.6 and 5.2.

[`checks/machine.cpp`](checks/machine.cpp) tries any computer in a minute without the 5.9 GB of the model: it makes up a model of the same sizes, measures passes and reading, and prints a checksum
that has to be the same everywhere, with any number of threads. The Mac gives it too. Its first version there was half as fast: the processor starts four additions at once, but one into the same register as the last has to wait three
ticks for it ([`narrow.h`](inkling/narrow.h), [`checks/cores.cpp`](checks/cores.cpp)). It also reads weights 10% faster when nobody asks for them ahead, which the Xeon needs. For reading, the engine also has kernels for the matrix unit of these processors ([`apple.h`](inkling/apple.h)): 512 tokens take 5.9 seconds with it and
14.7 with the vector units (8 threads, products with the weights alone). Seven orders of its instructions were timed. In the one that is built in, every operand is loaded one step before it is needed, and the core adds up the
sums of one step while the unit is at the products of the next. That is 1.37 times as fast as the first version with one or two threads (20.1 seconds instead of 27.6 with one), 1.09 times with four, and the same with eight,
which share two units.

For writing, the matrix unit does not help so far. There is a way to do it with the same numbers: a weight is half the sum of two signs, an input a sum of eight, and one instruction counts the equal ones among 16 signs of 32 outputs
and 32 rows. On the M1 Max all weights for 1, 2, 3, 4 and 8 positions take 70, 80, 95, 107 and 229 ms this way and 47, 58, 79, 101 and 191 with the vector units. The counting itself would take 30 ms for four positions
([`checks/apple_times.cpp`](checks/apple_times.cpp)), but bringing the counts from the unit to the cores takes as long again and more.

Nor does it help if a core gives the unit one half of the outputs and computes the other half itself. For writing that took 41, 59, 78, 98 and 188 ms from the second cache, and the vector units alone 39, 58, 79, 101 and 190. A text was
read at 43 tokens a second instead of 62, with the same words. The reason: a core that feeds the unit does its own additions at 58 to 66% of its speed, and at a third of it if the unit also stores something, because every load of the core
waits for all stores of the unit that are still under way. Both trials were taken out again.

So the two kinds of work belong on different cores. [`checks/apple_roles.cpp`](checks/apple_roles.cpp) tries that: in each group of four cores one to three only feed the unit, and the others make floats of its sums or compute on
their own. The numbers are the same. Fifteen ways were timed on the M1 Max. All weights for 1, 2, 3, 4, 6 and 8 positions take 57, 68, 99, 126, 180 and 232 ms with the vector units, 98, 91, 98, 112, 171 and 198 if three cores feed the
unit, and 70, 80, 95, 114, 181 and 216 if one core does and the unit looks weights up instead of counting. So at most 15% would be won, from four positions on, and shorter passes, which are the most, would lose. It is not built in.
[`checks/apple_order.cpp`](checks/apple_order.cpp) shows what the unit's instructions cost in which order. One result was a surprise: if the unit stores to the same address again and again, each round takes 142 ns, whatever else is in
it; if it goes through 32 addresses in turns, eight stores take 10.

**Other programs on the same computer.** The threads of an engine work on the same thing and wait for each other many times in a pass. So another program that takes one of four processors, or a slow
core, holds up all of them. The engine for Qwen writes in stages that do not wait for any thread ([`stages.h`](inkling/stages.h), point 10 below). With one busy program beside it, tokens a second:

| | Alone | Beside a busy program, before | Beside a busy program, now |
|---|---|---|---|
| Story, short context | 13.4 | 7.4 | 11.5 |
| Code, short context | 19.6 | 10.9 | 17.0 |
| Story, after 131,658 tokens, before the search of point 9 | 10.0 | 6.3 | 8.2 |
| Code, after 131,658 tokens, before the search of point 9 | 13.6 | 8.7 | 11.9 |

Little is left to gain there, because the other program takes a fifth of the machine. A text is read in the same way: beside a busy program at 104 to 114 tokens a second instead of 94. The engine for Inkling
still waits for its slowest thread, and beside two busy programs it wrote 3 to 8 tokens a second.

## The models

**Ternary Bonsai 2.5 27B** is Qwen 3.8 27B with weights of three values, made by PrismML: [model](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), Apache 2.0,
5.9 GB. Three of four layers are DeltaNet layers, which carry a memory of fixed size along the text; every fourth has attention. Its makers report a mean of 82.1 over 16
benchmarks against 84.3 for the original, among them LiveCodeBench v6 83.0, GPQA 87.7, SWE-bench Verified 75.6 (original 80.6) and Terminal-Bench 2.1 60.1 (70.8).

**T-Inkling2-Mini** is Inkling 2 Mini (26.4 billion weights, of which a word uses 3.4 billion) with weights of three and five values, made by TernaryNet:
[model](https://huggingface.co/TernaryNet/T-Inkling2-Mini-GGUF), Apache 2.0, 7.8 GB; [original](https://huggingface.co/thinkingmachines/Inkling-2-Mini). It is a looped
mixture of experts: 24 layers, the middle 12 of which run three times, so a word passes 48 layers. Its makers report a mean of 82.9 over 17 benchmarks against 84.7 for the
original, among them HumanEval+ 90.9, MBPP+ 73.1, LiveCodeBench v6 80.0 and GPQA 85.2.

These numbers of the makers were not checked here. For comparison, Glimmer in 3 bits was measured in this project at 93.9 on HumanEval+ and 78.6 on MBPP+.

## How the engines work

1. **Weights.** The converters only change the order in which the weights lie in memory, so that one stream from memory feeds the vector units ([`kinds.h`](inkling/kinds.h)).
   In Bonsai every number stays as it is in the file. In Inkling that holds for the experts, the attention and the words; its small matrices for distances, sinks and loops, 51 million
   numbers that the file has with 16 or 32 bits, are rounded to 8 bits with a scale for every 32 weights. Its drafter is rounded to 5 and 8 bits, which changes only the speed, not the words.
2. **Three weights at a time** (Bonsai, [`triple.h`](inkling/triple.h)). Three weights of −1, 0, 1 can be 27 things; without their common sign 14 are left. For every three
   inputs the 14 sums that they can give are made once, in 8 bits, and a table look-up takes the right one for 64 places at a time. That is two instructions for 192 weights and
   a position, where the plain product needs three. In passes of 6 positions and more the same weights are opened once, 24 KB at a time in the first-level cache, and multiplied in
   AMX tiles, with the same result to the last bit. Taking each weight from memory and multiplying it takes 121 ms for a pass of 6 positions, 134 for 8 and 212 for 16; with the look-up it was 135, 180 and 360. That makes
   code 7% faster, in turns with the version before, and changes nothing for stories, whose passes are shorter.
   Since noon of 24 December the look-ups are faster too, with the same results to the last bit. The tables hold every sum plus 128, because one factor of the products has no sign, and what that adds depends on
   how many minus signs a row has. Taking it off cost an addition for every product. Now the free last place of every row holds how uneven its signs are, so that it takes itself off. The hints that ask for lines
   ahead need next to no arithmetic any more, and as many sums at a time are under way as there are registers for. In turns with the version before in a busy hour, a whole pass with 1, 2, 3, 4, 6 and 8 positions is 1.0, 1.02, 1.09,
   1.10, 1.03 and 1.02 times as fast with AMX, 1.0, 1.0, 1.04, 1.03, 1.12 and 1.17 times with AVX-512 only, and **1.82, 1.84, 1.70, 1.35, 1.32 and 1.27 times with AVX2 only**. There the bytes of two look-ups are now
   paired before they get their signs, and codes that only one to three positions need are not written down first.
3. **Computing while fetching.** Four cores get at most 67 GB a second out of this memory, in whatever order they ask, so a pass over 5.9 GB takes at least 88 ms. They can compute meanwhile, but only
   if every line is asked for long before it is needed and never many at once. So the lines of a block of weights are asked for at an even pace, 32 KB ahead and from four pages in turn.
   With this and the packed values of point 9, passes of 3 to 8 positions after the long document became 9 to 16% shorter.
4. **Reading a text** (Bonsai). 512 positions go through a matrix at a time, in tiles over blocks of 1,024 inputs. Multiplying was less than half of the time, the rest went into moving numbers. A quarter
   went into writing the results alone: 71 MB for the largest matrix, written down the positions, so that one line lay 139 KB after the other. Now they are written position by position and past the caches.
   The weights of a block stay in the first-level cache; inputs and sums are loaded without leaving a copy there (`TILELOADDT1`), and so are the queries of the search in the document. With the
   same numbers to the last bit, a text takes 17 to 29% less time. Another 5% come from leaving out what only a writer needs: far from the end of the text, the last layer makes only the keys and values that later words look
   back at, and the guessing head of point 6 does not run. The words and scores that follow are the same. The wide layer multiplies half of its outputs, the gates, by the other half. The two lie far apart in the matrix, and
   both were written to memory before. Now a core works out the 128 gates and the 128 numbers that belong together, and only their products go to memory: another 3%, in turns with the version before, 8 times each.

   **A stranger on the same core.** A virtual processor is one half of a real core, and for most of the day another customer of the cloud uses the other half. Then ordinary additions take 1.3 times as long as on a
   quiet core, but instructions for tiles that follow each other at once up to four times. Two changes help against that and cost a quiet core nothing: a few other instructions after each of them, useful work or
   else eight NOPs, and setting a tile to zero as soon as nobody needs its numbers any more ([`tiles.h`](src/tiles.h)). The loop that reads a text takes 31 to 38 ticks a product on a disturbed core instead of 65 to 77, and 18 on
   a quiet one, as before ([`checks/tiles.cpp`](checks/tiles.cpp)). In the search in the document, the comparisons of the scores with the numbers of the words fill the gaps. In turns with the version before, in busy hours and
   with the same numbers to the last bit, Qwen reads a text 1.15 to 1.3 times as fast with a short context and 1.31 times after 98,304 tokens, and Inkling 1.27 times. Passes that write take as long as before: they
   already had other work between the tiles, or wait for the memory.
5. **Few positions, one reading** (Inkling, [`panels.h`](inkling/panels.h), [`experts.h`](inkling/experts.h)). In passes of up to 16 positions a weight is unpacked once, in a
   register, and multiplied by the inputs of all positions, so that they share one reading of the weights.
6. **Guessing ahead.** The words that come next are guessed, the model checks them all in one pass, and those that are right are kept. For Bonsai the guesses come from a
   head for the word after the next one, which its makers put into the same file ([`next.h`](bonsai/next.h)); for Inkling from a small network,
   [DFlash-2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) ([`draft.h`](inkling/draft.h)). A guess enters a pass only when its chance is worth its time (`Pace`), and the
   chances are right: over 3,565 places at temperature 1 the head said 76.4% for its first guess and was right in 77.2%. What a pass and a position cost, the engine for Qwen learns while it runs,
   so the number of guesses fits the computer. The text does not depend on it.
7. **Copying.** Where the text repeats itself, as when a file is changed, the next words are copied from it, up to 15 at a time ([`echo.h`](inkling/echo.h); Bonsai).
8. **Known random numbers.** Every word is drawn, because the makers advise it. The draw is the largest of the scores plus random numbers that depend only on the seed, the place and the
   word ([`draw.h`](inkling/draw.h)). The guesser knows these numbers too, so it guesses what will be drawn and not only what is likely. The text is exactly the one that comes
   out without guesses. This is the exact form of [Zero Entropy decoding](https://arxiv.org/abs/2612.25280), the review's first recommendation.
9. **128K of context.** After so many words about half of a query's weight lies on the last thousand of them, and the other half is spread thinly over nearly all the rest.
   Nothing of it can be left out, but nothing of it has to be known well either. So the keys and values of all words are kept in two halves of 4 bits, and only the last thousand words are always computed in full 8 bits.
   - **Qwen: a sample** ([`older.h`](bonsai/older.h)). A pass reads the upper halves of all keys, 128 bytes a word, and guesses from them how much each word weighs. Then every word takes part with odds in
     proportion to its weight and to the size of its value, and one that does counts for those that do not: it is divided by its odds. So the sums come out right on average, up to rounding (the sum of the weights is 1 to 2% low,
     which hardly shows in the answer, because that is divided by it). About 550 of the 131,000 words are enough for a good answer. The heavy ones among them, whose odds are one, are computed from both halves. All others count the same, because weight times size over odds is the same number for each. So
     the upper halves of their values are only added up, as whole numbers. Who takes part is settled by a number that every word has for good, so an answer does not depend on what else is in the pass.
     Until noon of 24 December these numbers came back every 4,096 words. For a text whose values repeat in step with them the sample then answered +0.67 or −0.93 where −0.25
     is right. Now every 64 words start at a scrambled place of the table, and seven such texts have the error of numbers drawn at random, about 0.03 ([`checks/older.cpp`](checks/older.cpp)). The numbers are still
     fixed, so somebody who knows them could make a text against them on purpose.
     Apple's processors look at the keys in an order of their own ([`look.h`](bonsai/look.h)), with the same numbers: the sums of six queries with 16 words stay in registers from the first product to the last
     ([`checks/search.cpp`](checks/search.cpp) times the search alone).
   - **Inkling: all of it** ([`far.h`](inkling/far.h)). A pass reads the upper halves of all keys and values, and the lower ones of the few places that weigh more than 1/256 of the sum. Until 24 December Qwen had this search
     too. It took 62 to 72 ms of a pass; the sample takes 34 to 38. For a pass of one position it reads 1.1 GB and takes 22 to 30 ms; the memory alone needs 18.

   What holds up both is unpacking numbers of 4 bits. So a byte is a sum, the first number plus 16 times the second. It takes part in the product as it is, as 16 times the second number, and what the first one
   adds is taken off elsewhere. Only half of the numbers have to be unpacked. And a pass that writes has only 6 queries for each position and set of keys, where a tile has room for 16. Until 24 December all 16 rows
   were multiplied nevertheless, which AMX hides well and other processors do not: without it, a third to a half of the search went into empty rows ([`tile_rows`](src/tiles.h)).

10. **Stages that wait for no thread** (Bonsai, [`stages.h`](inkling/stages.h)). A pass is cut into about a thousand stages, and each stage into lots. A thread computes a lot in memory of its own
    and then puts the result in place, which takes a moment; only the first to do so succeeds. So when a lot takes longer than usual, because another program has pushed its thread off the processor, a
    thread that has nothing to do computes it again, the stage ends, and the thread that comes back late finds its work done and runs on to where the others are.
11. **A price on repeated words** (Bonsai). The makers advise it for replies without thinking (`presence_penalty` 1.5): a word that the reply has already loses a little of its score. Without it one of 14
    replies after the long document repeated a sentence for 5,000 words. The guesses know it too. Code goes without it here, because there words have to come back: of the 8 coding tasks 3 were solved
    with it and 4 without. That is too few to be sure.

## Checked

- **Against a reference.** [`bonsai/reference.py`](bonsai/reference.py) and [`inkling/reference.py`](inkling/reference.py) compute the models in plain NumPy with 32-bit numbers, straight
  from the published files. The engines' probabilities differ from theirs by a Kullback-Leibler divergence of 0.0003 (Bonsai) and 0.0002 to 0.0014 (Inkling), the loss on a
  text of 420 words by 0.001 to 0.003. [`checks/agree.py`](checks/agree.py)
- **Guesses change nothing.** A text in passes of 1 to 16 positions gives the same scores to the last bit, also after leftovers of other texts. A story and code of 200 words each come
  out the same with guesses, with guesses that do not know the random numbers, and without guesses, for Qwen also after the long document. [`checks/same.py`](checks/same.py)
- **Threads that come late.** Built with `-DLATE=200` the threads fall asleep at random in the middle of their work, some hundred times in a pass. The checksums stay the same, and so do the words of the
  real model and, after a text of 3,008 tokens, all 397 MB that it remembers.
- **The price on repeated words** gives the words of the plain rule, applied to the scores one word at a time. [`checks/same.py`](checks/same.py)
- **From nothing.** A new clone, built by the commands below and with the model fetched from its address, gave the same files to the last byte and its first answer after five minutes.
- **Every kind of processor.** The product of three weights at a time, both searches and the whole engine (a made-up model of four layers, up to 6,280 tokens) give the same checksums with AVX-512 and AMX, without AMX and
  with AVX2; the products, the search by a sample and the engine also on a Mac (M1 Max). There and on the server the real model writes the same words. In an ARM emulator the model of four layers
  gives the same scores as on x86 in short and long passes, behind 8,192 tokens and when it writes with guesses. [`checks/triple.cpp`](checks/triple.cpp), [`checks/older.cpp`](checks/older.cpp),
  [`checks/machine.cpp`](checks/machine.cpp), [`checks/passes.cpp`](checks/passes.cpp)
- **The search in 4 bits.** After the long document, the probabilities of nine texts of 448 tokens were compared with those of a search that reads 8 bits everywhere (Inkling). English
  prose: loss −0.0015 ± 0.0070. Code: +0.0073 ± 0.0010. So nothing measurable in prose and less than 1% in code.
  For Qwen the same was done with four texts of 96 tokens: loss −0.0040 ± 0.0145, divergence 0.0012 in the median. At about one place in a hundred the model wavers between two ways to go on, and there any
  rounding tips it, also that between two searches which are both exact to a part in ten million. So the text after a long document is one of several that the model could have written, not a worse one.
- **The sample** (Qwen; measured before its numbers were scrambled, see above). The document was read again with it, and nine texts of 448 tokens after it were compared with the exact search in 4 bits: loss of prose +0.0020 ± 0.0014 of 1.43, of code +0.0010 ± 0.0009 of 0.71. For
  3,072 queries that the model asked during the 14 tasks after the document, all sums were also worked out in double precision: the sampled answers are 2.5% off, 0.8 to 4.4% depending on the layer, with 547 words of 131,000
  a query.
- **The sample with scrambled numbers** (Qwen), old and new in turns. 3,072 recorded queries: error 2.75% before, 2.74% now, the same number of words taken, the same time within noise with AMX, AVX-512 and AVX2, the
  same bits on all three. Nine texts: loss of prose −0.0006 ± 0.0010, of code +0.0011 ± 0.0005 against the old one. The words are the same with and without guesses (160 of 160).
- **Text that repeats** (Qwen). A made-up document of 131,182 tokens of logs, tables and code of one pattern, half of the logs and tables with lines of exactly 64 or 32 tokens, and 15 texts of 145 tokens that go on in
  the same way, against the search that looks at every word closely. Mean divergence 0.0020 with the old numbers, 0.0030 with the new ones and 0.0015 to 0.0017 with three other scrambles; loss −0.005, +0.002 and −0.010 to −0.002
  (each ± 0.003 to 0.006) of 0.768. The new ones owe the most to one place in the code, where the model wavers. So the old fault did not show in these texts either, and the new numbers do no harm that can be told from chance.
- **Questions about the document.** Every answer that a program can check is right, 24 of 24 for Inkling and 26 of 26 for Qwen: facts from the beginning, the middle and the end, sums over places far apart, two languages. Four more of Qwen's were read: a good explanation of a class in the document's Python code, a good summary of its first story with a few slips, a essay in a second language with the right facts but some
  garbled words, and one wrong answer, about which of three facts comes last. [`long/ask.py`](long/ask.py)
- **Coding and writing tasks** of the Glimmer tests, the code run against its tests. [`long/tasks.py`](long/tasks.py)

## Did not help

- **Leaving out stretches of the document, or queries** (Qwen). On average 49% of a query's weight lies on words more than a thousand places back (3,136 queries, all 16 layers with attention), and only 1% of the queries have
  less than a hundredth of it there. Even if half a percent of a query's weight may be lost, 72 to 79% of the document has to be read.
- **Proving that a stretch holds nothing for a pass** (Qwen), from the centre and the radius of its keys, as a survey of the literature proposes for this engine. Many stretches of 64 words really are not needed: 34 to 43% of them
  gave no word to any query of a pass that writes (a story, code and a summary after the document of 131,658 tokens). But the bound proved it for none of them. On average it lies 65 to 70 bits above what a word has to reach, also
  for stretches of 16 words. Leaving them out by a guess would risk the one place that holds an answer, for a gain of 6 to 8% at most.
- **Maple-Preview 20B-A1B** ([`src/`](src/)), the first model tried: 84 tokens a second, but it solved one of five coding tasks and its story made no sense.
- **BITCOS's own format** for the weights: 47% of Inkling's weights are zero, which saves about 2% of the time for a word ([`checks/zeros.py`](checks/zeros.py)).
- **Keeping the last winner for as long as a bound proves it**, the review's own proposal: proved in 0 of 600 steps ([`checks/bound.py`](checks/bound.py)).
- **[DFlash-2 for Qwen 3.8](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)**, a network of 1.6 GB that guesses seven words at once, was the first guesser of Bonsai. The head in the model's
  own file guesses better (first word of a story right in 69 instead of 61% of the places), takes 6 ms for a guess instead of 35 to 49 ms for seven, and needs a sixth of the memory. Both together, simulated, are
  slower than the head alone.
- **Trees of guesses** instead of a chain (Inkling). A pass has only about three positions, because each one more costs 10 to 18 ms and pays only if its chance is above a third. A second guess for
  the same place never is.
- **Fetching the document's keys in another way**: some twenty orders and distances. Asking for the lines 4 KB ahead once more, into the first cache, saves a millisecond of a pass; the rest is noise. (Such a race has to go
  through all layers. Two of them fit into the third-level cache of this server, and looked twice as fast as they are.)
- **A better guess of what all words weigh together**, which decides how many words are taken: the guess is a third too low on average. Even with the true sum the same error would take only 9% fewer words, far less than
  a hundredth of a pass.
- **Packing the weights more tightly.** Exactly 42 of every 128 weights are zero, everywhere, so a weight carries 1.58 bits, and it takes 1.67 here (and an eighth of a bit for its scale). Five weights in a byte would save 6% of
  the reading, but need twice the arithmetic for each position, and a pass of a story has three.
- **A finer sample**: exact weights or values of 8 bits for every word that takes part gave the same error for three times the reading, and twice as many words a loss that cannot be told from this one.
- **Another threshold for guesses**, now that passes of 6 to 16 positions are cheaper: the one in use is within 1% of the best (simulated on 6,500 places).
- **Threads that sleep while they wait**, so that the system can move the late one to a free processor: beside a busy program between 10% slower and 20% faster than without, where the stages of point 10 gain half.
- **Another rule for accepting guesses**, the usual one of speculative sampling, which draws from the head's odds and corrects the result. On made-up odds as far apart as the head's and the model's it accepts 2 to 3%
  more than the known random numbers of point 8, and the text would then depend on the guesses.
- A drafter in 3 bits, keeping the guesses that a pass did not use, four other ways to multiply three weights at a time when a text is read, several panels of weights side by side, and correcting the chances of the
  guesses while writing (1% at most).

## Use

Needs GCC 13 or Clang 18 or later, Python 3.9 or later with `numpy` and `tokenizers`, and memory: Bonsai about 7.6 GB plus 33 KB for each token of context, Inkling about 10 GB plus 16 KB. Inkling's engine needs
a processor with AVX-512 (VNNI, VBMI, BF16, GFNI) and AMX. Both are built for four threads; Bonsai for others with `-DTHREADS=8`. DIR is the full path of a new directory for the converted model, 6.5 GB for Bonsai; tokenizer.json comes from the
original model ([Qwen 3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/tokenizer.json), [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/tokenizer.json)).

**Qwen 3.8, in one go**, on Linux or a Mac:

```
python setup.py DIR                                                               # builds the engine, fetches the model and converts it on the way: a few minutes
python chat.py bonsai DIR                                                         # a conversation in the terminal; --effort medium: with thinking, --code: for programs
```

How fast it is on your computer, `python checks/speed.py DIR` tells in three minutes: a story, a program, and a text to read. With `--document book.txt` it reads the first 131,072 tokens of any long text and writes both
again after it ([`checks/speed.py`](checks/speed.py)).
With `--repeat 131072` a long context takes a minute instead: 4,096 tokens stand there again and again. The words after it make no sense, but the speed is that of a long context.

**Inkling**: a [converted copy](https://huggingface.co/Lemonbuds/T-Inkling2-Mini-CPU-LLMs) of 8.1 GB, whose page has the three commands. By hand, for both:

```
mkdir DIR && cd bonsai                                                            # or inkling, with T-Inkling2-Mini.gguf
g++ -O3 -march=native -std=c++17 -pthread -fopenmp -shared -fPIC -o convert.so convert.cpp
g++ -O3 -march=native -std=c++17 -pthread -shared -fPIC -o DIR/bonsai.so bonsai.cpp
g++ -O3 -march=native -std=c++17 -fopenmp -shared -fPIC -o plain.so plain.cpp         # Inkling only
python -I convert.py Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf DIR                   # two minutes
python -I convert_next.py Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf DIR frequent.txt # its head; for Inkling: convert_draft.py DRAFTER/model.safetensors DIR frequent.txt
cd .. && python checks/same.py bonsai DIR DIR/bonsai.so tokenizer.json            # speed, and the same text with and without guesses
python chat.py bonsai DIR DIR/bonsai.so tokenizer.json
```

In place of the GGUF file both converters of Bonsai take its https address: then they fetch it part by part, and it needs no room on the disk. On a Mac both C++ files are built with
`clang++ -O3 -mcpu=apple-m1 -std=c++20 -DTHREADS=8 -shared -fPIC`, with as many threads as it has fast cores.

```python
import bonsai
m = bonsai.Bonsai("DIR", context=16384, tokenizer="tokenizer.json")
words, seconds = m.write(m.prompt("Write a story about a lighthouse keeper."), seed=1, **bonsai.taste())
print(m.parts(words)[1])                                                          # with thinking: prompt(..., effort="medium") and taste("medium"); think=2000 ends a thought there
m.save("context.bin")                                                             # and m.load: a long document has to be read only once
```

[`long/`](long/) has the tests with the long document, [`checks/prompts.py`](checks/prompts.py) the comparison with openset-llm, [`checks/ordinary.py`](checks/ordinary.py) that with llama.cpp. The vector functions
for other processors, `tiles.h`, `avx2.h`, `neon.h`, `names.inc`, `system.h` and `same.h`, come from [the engine for Glimmer](../glimmer/).

## Limits

- The makers' own programs (PrismML's and TernaryNet's versions of llama.cpp) were not run for comparison. The references are
  rewritings of their formulas.
- One processor (Intel, 5th generation Xeon, 4 virtual cores), whose other tenants change the speed by up to a half within minutes. So the tables say at what time
  of the day they were measured, and versions were compared in turns within the same minutes. The versions for other x86 processors ran on the same one.
- openset-llm's numbers are its own, from other processors with twice as many cores and with the version before of the same model.
- One request at a time.
