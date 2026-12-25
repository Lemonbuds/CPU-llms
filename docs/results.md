# Results

State of 24 December 2026. "Server" is a shared cloud machine with 4 virtual cores of a Xeon with AMX, 16 GB of memory (14.3 usable) and no graphics card. All speeds are for one user unless a line says otherwise, and count every token that the
model writes, its reasoning included.

## Speed after a short prompt, server

| Model | This project, tokens/s | Without our changes, tokens/s | Test |
|---|---:|---:|---|
| Muse Glimmer 1.5 30B, Meta's INT4 | **13.2** always the likeliest word, **10.7** sampled | does not fit the memory in llama.cpp [2] | 40 varied tasks, 19,859 tokens in 1,503 s, prompts included |
| Our fourth 3-bit set of the same model, trellis codes | **15.4** always the likeliest word, **15.3** sampled | | the same 40 tasks, another day |
| Lemon Drop 30B 3-bit | **18.3** | | first 20 tasks of HumanEval, prompts included |
| the same in turns with llama.cpp | **15.5** | 2.06 with a drafter, 1.21 without, both with other 3-bit weights [1] | first 10 tasks of HumanEval, prompts included |
| Qwen 3.8 27B, ternary | **14 to 16** story, **20 to 26** code; 19.3 over 12 tasks with prompts | 2.3 and 2.3 in llama.cpp | sampled as the makers advise, quiet night hour |
| the same, reading a text | **115 to 145** | 4 | |
| Inkling 2 Mini, ternary | **20 to 29** story, **25 to 35** code | 5.2 and 5.5, with an ordinary file, because llama.cpp cannot read the ternary one | by day |
| BitNet b1.58 2B | **107.5** | 27.5 for the plain computation in the same program | 48 tokens a reply, 20 runs, the same words in all |

[1] The first ten prompts of HumanEval in turns, full replies, prompts included: this engine 15.5 tokens/s (13.2 and 19.3 in the two blocks), llama.cpp 2.06 with a drafter and 1.21 without. So 7.5 and 12.8 times. llama.cpp had other 3-bit weights, the fastest files that we found,
whose quality we did not measure, and a 2-bit copy of Meta's drafter, because the drafter itself does not fit beside them. These replies repeat the prompt, which helps both drafters, so the ratio holds for these prompts only. [Table and settings](../results/runs/).
[2] Meta's official 4-bit file, 15.7 GB, does not fit the memory: 0.08 over 16 tokens. An earlier version of this page compared the 13.2 with 1.57, from 16 tokens without a drafter; that was not a fair test.

Since these runs reading has become faster on this server in busy hours, when another customer uses the other half of a core: 512 tokens in 5.3 to 5.5 seconds instead of 6.3 to 6.9 with Qwen 3.8, 8.7 instead of 10.9 after 98,304 tokens, and 3.3 instead of 4.2 with
Inkling, old and new in turns, with the same bits. On a quiet core and for writing the speed is the same.

**Raw logs** of these runs, each reply and each pass with its time: [`results/runs`](../results/runs/), which also says for which numbers no log exists.

## Speed with about 130,000 tokens in the context, server

| Model | Tokens before the task | Tokens/s | Right answers | Reading the document once |
|---|---:|---:|---|---|
| Glimmer, INT4 | 127,377 | 10.2 | 18 of 19 checkable tasks; 26 of 26 questions about the document | 55 minutes (later version: 37) |
| **Lemon Drop 30B 3-bit** | 127,377 | **12.0** over 1,540 s; English prose, sampled 8.8; code 21.0 | 19 of 19; 26 of 26 | 37 to 55 minutes |
| A later 3-bit set of ours with trellis codes, the "fourth" | 131,619 | **12.4** over 1,473 s; English prose, sampled 8.2 and 9.1, in turns with INT4's 5.4 and 6.2; code 23.4 | 18 of 19; 28 of 28; 8 of 8 coding tasks | 24 minutes |
| Qwen 3.8 27B, ternary | 131,658 | **13.4**; story 9 to 11, code 13 to 23 | 26 of 26 questions; 5 of 8 coding tasks with thinking | 26 minutes |
| Inkling 2 Mini, ternary | 131,977 | **20.2** | 24 of 24 questions; 1 of 8 coding tasks | 18 minutes |

Read these with care:

- 127,377 tokens are 3,695 fewer than the 131,072 that "128K" stands for.
- In the first two Glimmer rows 8 of the 40 replies were cut at 768 tokens.
- In the speed runs of Lemon Drop the document had been read with Meta's INT4 weights. In a separate run the set read it by itself: again 26 of 26 questions, and 7 of 8 coding tasks passed all hidden tests.
- The fourth set is not faster than Lemon Drop: with a short context, three runs of each in turns, a pass took 345 ms on average against 324. Its gains are 0.65 GB less memory and a smaller distance from the original.
- In the long Lemon Drop run 272 MB, 2% of the weights, still came from the disk in every pass; the threads did not wait for them. With INT4 it was 1.2 GB, and they did.
- llama.cpp was not given a document of this length. At its measured speed it would read Qwen's for nine hours or more.

## Many requests at once, Glimmer INT4, server

| Requests in a pass | Context of each | Tokens/s, all together |
|---:|---|---:|
| 32 | short prompts | 52.4 with all prompt work, about 70 while all write |
| 32 | one shared document of 127,377 tokens | 34.8; up to 51 with a longer queue and 64 requests in a later version |

One of 32 users gets about 1.5 tokens a second then: good for a queue of work, not for a conversation.

## Changing a long context, Glimmer, server

A conversation of 124,000 tokens: two lines replaced in 1.2 s, a chapter in 9.4 minutes; reading everything again takes about 38 minutes. How far the result is from a full rereading is in [the engine's notes](../engines/glimmer/long/README-edit.md).

## Other processors

See [avx512-avx2.md](processors/avx512-avx2.md) and [apple.md](processors/apple.md). On an M1 Max Qwen 3.8 wrote a story at 19.8 and code at 22.6 tokens/s and read at 63, beside other programs; after 131,072 tokens 9.0 and 9.4, and with the search made for Apple's processors since then 12.6 to 15.3 and 13.5 to 14.6. Glimmer INT4 ran there too: about 14 tokens/s in code and 6 to 8 in prose with memory to spare, 1 to 3 while macOS moved memory for other programs.

## Quality

### How far is Lemon Drop from Meta's original?

KL divergence × 1,000 of the next token from the BF16 original, on held-out texts; smaller is closer.

| | Size without embeddings and drafter | 8,704 tokens of text | 5,827 tokens of the model's replies |
|---|---:|---:|---:|
| **Lemon Drop 30B 3-bit** | 11.9 GB | 57.3 | 43.4 |
| Meta's INT4 | 13.1 GB | 67.8 | 40.5 |
| Our fourth 3-bit set | 11.2 GB | **50.6** | **32.8** |
| [Magnitude's IQ3_XXS](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF) | 10.5 GB | 142.7 | 77.1 |

On a third test, 60 conversations of a public collection with 44,281 places, Meta's INT4 is nearer to the original: 71.0 against 94.8 for Lemon Drop. So our set is not nearer in general: it is on plain text, about equal on the model's replies of the second test, and farther on this one. A third set of 13.1 GB, not published, reaches 84.8. The fourth, 12.3 GB in all, reaches 69.0, level with Meta's INT4 (2.2 ± 2.7 nearer). Its codes and how they are found are in the [notes on rounding](../engines/glimmer/rounding/README.md).

### Benchmarks

Beside each score: the same model without our changes, as published by others, and other models. Tests by others were run with other harnesses and settings, so small differences mean nothing.

| Model here | Test | Score | The same model without our changes | Other models |
|---|---|---:|---|---|
| Lemon Drop 30B 3-bit, reasoning low | HumanEval+, all 164 | **93.9%** | 92.7% (INT4) [a] | o1-preview 89.0, Qwen2.5-Coder-32B 87.2, GPT-4o 87.2 [b] |
| | MBPP+, all 378 | **78.6%** | not found | o1-preview 80.2, Qwen2.5-Coder-32B 77.0 [b] |
| Lemon Drop, reasoning high | AIME 2026, all 30 | **93.3%** (79 to 98) | 80.0% (INT4, reasoning low) [a] | Qwen3.6-27B 94.1 [c] |
| | GPQA Diamond, 50 of 198 | **88.0%** (76 to 94) | Glimmer 1.0: 83.5% [d] | Qwen3.8-27B 89.2, Gemma 4 31B 85.7 [c] |
| | LiveCodeBench v6, 40 | **82.5%** (68 to 91) | 66.9% (INT4, reasoning low) [a] | Qwen3.8-27B 90.3, Qwen3.6-27B 83.9 [c] |
| | MMLU-Pro, 70 | **84.3%** (74 to 91) | not found | Qwen3.6-27B 86.2, Gemma 4 31B 85.2 [c] |
| | IFBench, 131 of 300, balanced | **74.2%** (66 to 82) | Glimmer 1.0: 77.0% [d] | Qwen3.8-27B 79.5, Gemma 4 31B 76.0 [c] |
| Qwen 3.8 27B, ternary, without thinking | HumanEval+, all | **87.2%** | the version before, with thinking: 93.9% [e] | as above |
| | MBPP+, all | **76.2%** | the version before, with thinking: 81.2% [e] | as above |
| the same with thinking | HumanEval+, all | **92.7%** (88 to 96) | the version before: 93.9% [e] | as above |
| BitNet b1.58 2B | HumanEval+, all | 37.2% | 38.4% [f] | |
| | GPQA / MMLU-Pro / IFBench / LiveCodeBench / AIME | 23.7 / 26.4 / 16.7 / 4.0 / 0 | not found | chance on GPQA is 25% |
| Qwen2.5-Coder 3B, 4 bits, our kernels on an M1 Max | HumanEval+, all | 78.7% | 80.5% [g] | |
| | GPQA / MMLU-Pro / IFBench / LiveCodeBench / AIME | 26.8 / 32.9 / 19.7 / 17.0 / 0 | 28.3 / 35.2 / – / 10.8 (other tasks) / – [g] | |

Ranges in brackets are 95%. A reply that a limit cut counts as wrong; on HumanEval+ and MBPP+ the code written until then is tested. All scores, limits and sample sizes: [`results/benchmarks.csv`](../results/benchmarks.csv). The same beside published scores, each with its source: [`quality.csv`](../results/quality.csv); speeds: [`speed.csv`](../results/speed.csv).
How the 74.2% on IFBench come about: its 300 questions are sorted by kind of instruction and begin with the easy ones. The sample has all of the first 75 (a quarter of the test; 70 right, 93.3%) and every
fourth of the other 225 (56 questions; 38 right, 67.9%). So the first group weighs 1/4 and the second 3/4: 0.25 × 93.3 + 0.75 × 67.9 = 74.2. Unweighted, 108 of 131 are 82.4%.
Qwen 3.8 with thinking ran once, sampled as its makers advise (medium effort, temperature 1, top-p 0.95, top-k 20), with at most 4,000 tokens of thought and 6,144 in all; no reply was cut, and the mean reply had 1,037 tokens
against 423 without thinking. It solved 11 tasks that it missed without thinking, and missed 2 that it had solved. Against Lemon Drop, 4 tasks only Qwen solves and 6 only Lemon Drop: no difference that this test can show.
We publish no questions and no replies, because GPQA's authors ask that its questions stay off the web.

Sources: [a] [a developer's INT4 test](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit), [b] [EvalPlus](https://evalplus.github.io/leaderboard.html), [c] the cards of [Qwen 3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B), [Qwen 3.6 27B](https://huggingface.co/Qwen/Qwen3.6-27B) and [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it), for Gemma on GPQA and IFBench [d],
[d] [Meta's report on Glimmer 1.0](https://arxiv.org/abs/2610.24628), [e] [together.ai](https://www.together.ai/models/prism-ml-ternary-bonsai-27b), [f] [Microsoft's card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T), [g] [Qwen's report](https://arxiv.org/abs/2409.12186).

## In practice

People read about five tokens a second. With a short context ternary Qwen writes a story of 1,000 words in a minute and a half; llama.cpp takes ten minutes for it on this machine. A page of text is read in five seconds. A document of 130,000 tokens is still a matter of half an hour, so
the engines save its context and load it again in seconds.
