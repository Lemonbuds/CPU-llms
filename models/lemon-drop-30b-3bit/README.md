---
license: apache-2.0
base_model:
- meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
pipeline_tag: text-generation
language:
- en
tags:
- cpu
- 3-bit
- quantized
- long-context
- speculative-decoding
---

# Lemon Drop 30B 3-bit

**This is a 3-bit rounding of [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) by Meta, for fast text generation on processors without a graphics card.** It is not a new model and was not trained further. Meta has neither made nor approved it. It has a name of its own because
its weights have other values than any version that Meta published, and a format that only the [CPU-LLMs engine](https://github.com/Lemonbuds/CPU-llms/tree/main/engines/glimmer) reads: **it does not work with llama.cpp or transformers.**

| | |
|---|---|
| Size | 14.5 GB to download: 12.95 GB of matrices, with the drafter that makes it fast, and tables of words. In memory about 13.6 GB |
| Context | up to 131,072 tokens. On a computer with 16 GB and nothing else running, `chat.py` has room for 65,536 |
| Speed, 4 virtual cores of a Xeon with AMX, one user | 18.3 tokens/s on short coding questions; **12.0** after 127,377 tokens of context |
| Distance from Meta's original (KL × 1000, smaller is closer) | 57.3 on text, 43.4 on the model's replies; Meta's INT4: 67.8 and 40.5. On 60 public conversations 94.8, and Meta's INT4 71.0 |
| Text only | the image part of the original is not included |

## Use

Linux on an x86 processor. A Xeon with AMX (Sapphire Rapids or later) is what it was made for; with AVX-512 or AVX2 it runs, but slower. With 24 GB of memory or more, or on a Mac, Meta's 4-bit weights are the better choice: the engine's `setup.py` fetches them.

One command builds the engine, tests its kernels, fetches these weights (14.5 GB), checks them and opens a conversation. It needs a C++ compiler, g++ 13 or later:

```sh
git clone https://github.com/Lemonbuds/CPU-llms
python3 CPU-llms/engines/glimmer/src/setup.py ~/glimmer --set Lemonbuds/Lemon-Drop-30B-3bit
```

The same by hand:

```sh
git clone https://github.com/Lemonbuds/CPU-llms && cd CPU-llms/engines/glimmer/src
g++ -O3 -march=native -std=c++17 -shared -fPIC engine.cpp -o libglimmer.so -lpthread     # g++ 13 or later
pip install numpy tokenizers huggingface_hub
hf download Lemonbuds/Lemon-Drop-30B-3bit --local-dir ~/lemon-drop                                          # 14.5 GB
python3 chat.py --weights ~/lemon-drop --tokenizer ~/lemon-drop/tokenizer.json --context 131072
```

Close other programs first. If the memory has no room for the context that you ask for, `chat.py` makes it shorter and says so. `sha256sum -c SHA256SUMS` checks the download.

## Quality

| Test | Lemon Drop | Meta's INT4 weights, published | Other models, published |
|---|---:|---|---|
| HumanEval+, all 164, reasoning low | **93.9%** (89 to 97) | [92.7%](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit) | [o1-preview 89.0, Qwen2.5-Coder-32B 87.2, GPT-4o 87.2](https://evalplus.github.io/leaderboard.html) |
| MBPP+, all 378, reasoning low | **78.6%** (74 to 82) | not found | [o1-preview 80.2, Qwen2.5-Coder-32B 77.0](https://evalplus.github.io/leaderboard.html) |
| AIME 2026, all 30, reasoning high | **93.3%** (79 to 98) | 80.0% with reasoning low | [Qwen3.6-27B 94.1](https://huggingface.co/Qwen/Qwen3.6-27B), [Gemma 4 31B 89.2](https://huggingface.co/google/gemma-4-31B-it) |
| GPQA Diamond, 50 questions, reasoning high | **88.0%** (76 to 94) | not found | [Qwen3.8-27B 89.2](https://huggingface.co/Qwen/Qwen3.8-27B), [Gemma 4 31B 85.7](https://arxiv.org/abs/2610.24628) |
| LiveCodeBench v6, 40 problems, reasoning high | **82.5%** (68 to 91) | 66.9% with reasoning low | [Qwen3.8-27B 90.3](https://huggingface.co/Qwen/Qwen3.8-27B), [Gemma 4 31B 80.0](https://huggingface.co/google/gemma-4-31B-it) |
| MMLU-Pro, 70 questions, reasoning high | **84.3%** (74 to 91) | not found | [Qwen3.6-27B 86.2](https://huggingface.co/Qwen/Qwen3.6-27B), [Gemma 4 31B 85.2](https://huggingface.co/google/gemma-4-31B-it) |
| IFBench, balanced sample of 131, reasoning high | **74.2%** (66 to 82) | not found | [Qwen3.8-27B 79.5](https://huggingface.co/Qwen/Qwen3.8-27B), [Gemma 4 31B 76.0](https://arxiv.org/abs/2610.24628) |

Brackets: 95% ranges of samples. Published scores come from other programs and settings, so small differences mean nothing. After a document of 127,377 tokens that the set had read by itself, it answered 26 of 26 questions about it, and 7 of 8 coding tasks passed all their hidden tests.

Speed beside other weights of the same model, on the same machine with one user:

| | Short context | After 127,377 tokens |
|---|---|---:|
| **Lemon Drop 30B 3-bit**, this engine | 18.3 on short coding questions | **12.0** |
| Meta's INT4, this engine | 13.2 on 40 varied tasks | 10.2 on the same 40 tasks |
| llama.cpp with other 3-bit weights (Unsloth's UD-IQ3_XXS) and a drafter, the fastest setting that we found | 2.06 on ten coding prompts, where this engine wrote 15.5 in turns with it: 7.5 times. [Settings and limits](https://github.com/Lemonbuds/CPU-llms/tree/main/results/runs) | not measured |

Distance from the 16-bit original (KL × 1000), beside a published file of similar size: 57.3 on text and 43.4 on replies, against 142.7 and 77.1 for [Magnitude's IQ3_XXS](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF), which is 10.5 GB where this one has 11.9.

On a third test, 60 conversations of a public collection with 44,281 places, Meta's INT4 is nearer to the original: 71.0 against 94.8. If you have 24 GB of memory and want to stay as near to the original as possible, use [Meta's INT4](https://huggingface.co/Lemonbuds/Muse-Glimmer-1.5-30B-INT4-CPU-LLMs).

[All comparisons as tables](https://huggingface.co/datasets/Lemonbuds/CPU-LLMs-Benchmarks). [All results and their conditions](https://github.com/Lemonbuds/CPU-llms/blob/main/docs/results.md).

## How it was made

Every matrix of the 52 layers was fitted by ridge regression to what the BF16 original computes, then rounded with error feedback, with 137,000 tokens of public texts and of the model's own replies. About half of the weights have 3 bits, as an index for two
weights into a book of 64 pairs, the rest 4. The output matrix has 4 bits, the embeddings 8. The drafter is the mean of the two that Meta published, in 3 bits. No gradient step was taken anywhere. [Method, code and what failed](https://github.com/Lemonbuds/CPU-llms/tree/main/engines/glimmer/rounding).

## Limits

- Everything that Meta says about the limits, risks and intended use of Muse Glimmer 1.5 holds here too, and its [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) applies. Like the original, it can state false things with confidence and write unsafe code. It got no safety tests of its own.
- Measured in full on one type of server. This set has not been tried on a desktop processor. On an M1 Max beside other programs it wrote code at 9.8 to 20.2 tokens/s and prose at 2.5 to 4.6, depending on the memory that they left.
- Chosen for English prose and code. Formulas and documents inside a chat were rare in the calibration texts, and there it is somewhat further from the original than INT4.
- On one long mixed document its perplexity is higher than INT4's (27.4 against 21.8), but closer to the original's.
- The speed after 127,377 tokens was measured with a context that Meta's INT4 weights had read; 8 of those 40 replies were cut at 768 tokens.

## Licence

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), as the original. Muse Glimmer 1.5 30B and its drafters: Copyright Meta. The section above says what was changed. Muse and Meta are trademarks of Meta.
