# CPU-LLMs

**Our goal: a model that writes good code and good prose, on an ordinary processor, without a graphics card, at a speed that people can work with, also with a book-length text in its context.**

A 30B model is usually said to need a graphics card. On a small server without one, llama.cpp wrote only 2.1 and 2.3 tokens a second with two such models in our measurements, slower than people read. This repository holds the engines, kernels, compression methods and measurements
that change that, from one research project of December 2026, sorted by processor and by model.

## What we have reached

On 4 virtual cores of a server processor (Xeon with AMX) with 16 GB of memory, one user:

- **6 to 11 times the speed of llama.cpp** on the same machine with Qwen 3.8 27B, and 7.5 times with Muse Glimmer 1.5 30B on ten coding prompts, against the fastest llama.cpp setting that we found, with other 3-bit weights and a drafter ([details](docs/results.md)).
- **Faster than reading speed after a document of 127,000 to 132,000 tokens.** All four large models below still write 10 to 20 tokens a second on average with a long book in the context, and prose alone at 8 or more. People read about five.
- **A 30B model in 3 and 4 bits that does as well as Meta's 4-bit weights on a coding test.** Lemon Drop solved 93.9% of HumanEval+; for Meta's own 4-bit weights another developer published 92.7%, measured with another program.
- **It remembered what it read in our tests.** After a document of 127,000 to 132,000 tokens, Lemon Drop, Qwen and Inkling answered every question that a program can check: 26 of 26, 26 of 26 and 24 of 24.

**One user, one request at a time, on 4 virtual cores of a server (Xeon with AMX) with 16 GB of memory:**

| Model | Tokens a second, short context | After about 130,000 tokens of context | The same model in plain llama.cpp on the same machine | Read more |
|---|---:|---:|---:|---|
| Muse Glimmer 1.5 30B, Meta's own 4-bit weights | 13.2 | 10.2 | does not fit the memory | [engine](engines/glimmer/) |
| **Lemon Drop 30B 3-bit**, our rounding of Muse Glimmer 1.5 30B | 18.3 on short code questions; 15.5 in turns with llama.cpp | 12.0 | 2.1 with a drafter and other 3-bit weights | [model card](models/lemon-drop-30b-3bit/README.md) |
| Qwen 3.8 27B in three values (Ternary Bonsai 2.5 by PrismML) | 14 to 16 in a story, 20 to 26 in code | 13.4 | 2.3 | [engine](engines/ternary/) |
| Inkling 2 Mini in three values (T-Inkling2-Mini by TernaryNet) | 20 to 29 in a story, 25 to 35 in code | 20.2 | 5.2 to 5.5, another file | [engine](engines/ternary/) |
| BitNet b1.58 2B 4T (Microsoft) | 107.5 | not measured | 27.5 with the plain computation of this program, not llama.cpp | [engine](engines/bitnet/) |

People read about five tokens a second. The rows were measured with different texts, so compare within a row and not between rows. Conditions and quality scores are in
[docs/results.md](docs/results.md), raw logs of the runs in [results/runs](results/runs/).

## Apple M3 research update

[32K runs, CPU kernels and a Hebrew vocabulary diagnostic](results/glimmer-m3/) cover three Glimmer GGUFs on a 16 GiB M3. The earlier IQ2 optimization helped two files and slowed one. The newer compiler and draft shortlist have component tests only.

## Hebrew-focused GGUF preview

[LemonGlimmer Hebrew 30B](models/lemon-glimmer-hebrew-30b/) is a separate CPU quantization of Meta’s Glimmer with Hebrew in the calibration set. The 10.74 GB [Standard](https://huggingface.co/Lemonbuds/LemonGlimmer-Hebrew-30B-GGUF/blob/main/LemonGlimmer-Hebrew-30B-Standard.gguf) file uses stock llama.cpp. The 10.46 GB [Split](https://huggingface.co/Lemonbuds/LemonGlimmer-Hebrew-30B-GGUF/blob/main/LemonGlimmer-Hebrew-30B-Split.gguf) file needs a patch. The long-context figures above apply only to the models and engines listed in the table.

## Why run a model this way

- **No graphics card to buy or rent.** The models run in 8 to 16 GB of memory, or 24 GB for Meta's 4-bit weights.
- **Your text stays with you.** After the download the model needs no internet connection and no account.
- **Long documents.** Up to 131,072 tokens. Reading that much takes 18 to 55 minutes once; then the context can be saved and is loaded again in seconds.
- **Open.** The code is under the Apache License 2.0, and the models keep the open licences of their makers.

## How it works

1. **The memory is the limit, so we work with it.** For every pass the processor must read all the weights that it uses. The engines compute while the weights stream in, so that little time is lost between the two.
2. **Several words from one pass.** A small helper guesses the next words and the big model checks them all at once. Only words that the model itself would have written are kept (Glimmer has an option, off by default, that relaxes this for speed).
3. **Fewer bits where they cost little.** Lemon Drop has 3 bits for about half of the weights and 4 for the rest, each matrix fitted to what the 16-bit original computes. **We trained nothing.**
4. **A long context in small numbers.** What was read is kept in 4 or 8 bits, with kernels of its own for searching it.

## Quality beside other models

| Model here | Test | Score | The same model without our changes, published | Other models, published |
|---|---|---:|---|---|
| Lemon Drop 30B 3-bit, reasoning low | HumanEval+, all 164 | **93.9%** | 92.7% (INT4) | o1-preview 89.0, Qwen2.5-Coder-32B 87.2, GPT-4o 87.2 |
| the same, reasoning high | AIME 2026, all 30 | **93.3%** (79 to 98) | 80.0% (INT4, reasoning low) | Qwen3.6-27B 94.1, Gemma 4 31B 89.2 |
| | GPQA Diamond, 50 | **88.0%** (76 to 94) | not found | Qwen3.8-27B 89.2, Gemma 4 31B 85.7 |
| | LiveCodeBench v6, 40 | **82.5%** (68 to 91) | 66.9% (INT4, reasoning low) | Qwen3.8-27B 90.3, Gemma 4 31B 80.0 |
| Qwen 3.8 27B, ternary, with thinking | HumanEval+, all 164 | **92.7%** (88 to 96) | the version before: 93.9% | as above |
| the same, without thinking | HumanEval+, all 164 | **87.2%** (81 to 92) | not found | as above |

In brackets the 95% range of a sample. Published scores come from other programs and settings, so small differences mean nothing. All tests with their sources: [docs/results.md](docs/results.md), as files in [`results/`](results/), and as
[tables to filter on Hugging Face](https://huggingface.co/datasets/Lemonbuds/CPU-LLMs-Benchmarks).

## Which one for my computer?

| Processor | Memory | Take | Guide |
|---|---|---|---|
| Server Xeon with AMX (Sapphire Rapids and later) | 16 GB | Lemon Drop 30B 3-bit, or ternary Qwen 3.8 | [server-amx.md](docs/processors/server-amx.md) |
| Intel or AMD with AVX-512 or AVX2 | 16 GB | ternary Qwen 3.8 | [avx512-avx2.md](docs/processors/avx512-avx2.md) |
| the same | 24 GB or more | Glimmer with Meta's 4-bit weights, or ternary Qwen 3.8 | [avx512-avx2.md](docs/processors/avx512-avx2.md) |
| Apple M1 and later | 16 GB | ternary Qwen 3.8 | [apple.md](docs/processors/apple.md) |
| the same | 24 GB or more | Glimmer with Meta's 4-bit weights, or ternary Qwen 3.8 | [apple.md](docs/processors/apple.md) |

For code that has to be right, Glimmer did best in our tests; on HumanEval+ Qwen 3.8 with thinking is level with it. These commands try a computer:

```sh
python3 engines/ternary/setup.py ~/qwen          # builds the engine, fetches PrismML's 5.9 GB, converts it: Linux or Mac
python3 engines/glimmer/src/setup.py ~/glimmer   # the same for Glimmer with Meta's 4-bit weights: 17 GB, 24 GB of memory
python3 engines/glimmer/src/setup.py ~/lemon-drop --set Lemonbuds/Lemon-Drop-30B-3bit   # Lemon Drop: 14.5 GB, 16 GB of memory
```

All need a C++ compiler and Python 3. On Linux the first and the third have run in full, and the second with one layer of the model; on a Mac, an M1 Max, [the first two models have run as a whole](docs/processors/apple.md),
the second set up with this command. Lemon Drop has run on that Mac too, faster or slower with the memory that other programs left to it.

## What is where

| Directory | What | Processors |
|---|---|---|
| [`engines/glimmer`](engines/glimmer/) | Engine for Muse Glimmer 1.5 with draft trees, 128K of context, changes in the middle of a long context; [`rounding/`](engines/glimmer/rounding/) makes the 3-bit weights | AMX, AVX-512, AVX2, Apple and other ARM |
| [`engines/glimmer-many`](engines/glimmer-many/) | Many requests in one pass of the same model | AMX |
| [`engines/ternary`](engines/ternary/) | Engines for models with weights of three values: Qwen 3.8 27B and Inkling 2 Mini | Qwen: as above. Inkling: AMX |
| [`engines/bitnet`](engines/bitnet/) | BitNet b1.58 2B, and a search for the best word that reads half a bit a weight and works the few candidates left out in full | AVX-512 |
| [`patches/qwen-coder-apple`](patches/qwen-coder-apple/) | Faster 4 and 6-bit kernels for llama.cpp, tested with Qwen2.5-Coder 3B | Apple |
| [`patches/glimmer-apple`](patches/glimmer-apple/) | Kernels for 2 and 3-bit Glimmer files in llama.cpp, long-context attention, reading with Accelerate | Apple |
| [`models/`](models/) | Model cards of weights that we changed | |
| [`docs/`](docs/) | [Methods](docs/methods.md), [results](docs/results.md), [what did not work](docs/dead-ends.md), [work on Apple processors with llama.cpp](docs/apple-llama-cpp.md) | |

## Names

Only weights with new values get a name of ours. **Lemon Drop 30B 3-bit** is Muse Glimmer 1.5 30B by Meta, rounded again from the BF16 original to 3 and 4 bits. It is not a new model, it was
not trained further, and Meta has neither made nor approved it. All other models keep their makers' names, because we only change the order in which their weights lie in memory
or round small helper matrices.

## Limits

- One type of server measured in full. The numbers for other processors come from the same server with instructions switched off, or from made-up models of the right size on a Mac.
- The server is shared, and its speed changes by a third between quiet and busy hours.
- The benchmark scores marked as samples have ranges of 8 to 14 points each way.
- Open: a further 3-bit set, and the 3-bit set on a Mac. They will be added here.

## Licence and thanks

The code is under the [Apache License 2.0](LICENSE). Models keep the licences of their makers, listed in [NOTICE](NOTICE) with everything that this work builds on. Much of the code and text was
written with AI coding agents and checked by the tests in this repository.
