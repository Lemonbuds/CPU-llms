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
| Distance from Meta's original (KL × 1000, smaller is closer) | 57.3 on text, 43.4 on the model's replies; Meta's INT4: 67.8 and 40.5 |
| Text only | the image part of the original is not included |

## Use

Linux on an x86 processor. A Xeon with AMX (Sapphire Rapids or later) is what it was made for; with AVX-512 or AVX2 it runs, but slower. With 24 GB of memory or more, or on a Mac, Meta's 4-bit weights are the better choice: the engine's `setup.py` fetches them.

```sh
git clone https://github.com/Lemonbuds/CPU-llms && cd CPU-llms/engines/glimmer/src
g++ -O3 -march=native -std=c++17 -shared -fPIC engine.cpp -o libglimmer.so -lpthread     # g++ 13 or later
pip install numpy tokenizers huggingface_hub
hf download Lemonbuds/Lemon-Drop-30B-3bit --local-dir ~/lemon-drop                                          # 14.5 GB
python3 chat.py --weights ~/lemon-drop --tokenizer ~/lemon-drop/tokenizer.json --context 131072
```

Close other programs first. If the memory has no room for the context that you ask for, `chat.py` makes it shorter and says so. `sha256sum -c SHA256SUMS` checks the download.

## Quality

| Test | Score | Meta's INT4, as published by others |
|---|---:|---|
| HumanEval+, all 164, reasoning low | 93.9% | [92.7%](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit) |
| MBPP+, all 378, reasoning low | 78.6% | |
| AIME 2026, all 30, reasoning high | 93.3% (79 to 98) | 80.0% with reasoning low |
| GPQA Diamond, 50 questions, reasoning high | 88.0% (76 to 94) | |
| LiveCodeBench v6, 40 problems, reasoning high | 82.5% (68 to 91) | 66.9% with reasoning low |
| MMLU-Pro, 70 questions, reasoning high | 84.3% (74 to 91) | |
| IFBench, balanced sample of 131, reasoning high | 74.2% (66 to 82) | |

Brackets: 95% ranges of samples. The two columns come from different harnesses. After a document of 127,377 tokens that the set had read by itself, it answered 26 of 26 questions about it, and 7 of 8 coding tasks passed all their hidden tests.
[All results and their conditions](https://github.com/Lemonbuds/CPU-llms/blob/main/docs/results.md).

## How it was made

Every matrix of the 52 layers was fitted by ridge regression to what the BF16 original computes, then rounded with error feedback, with 137,000 tokens of public texts and of the model's own replies. About half of the weights have 3 bits, as an index for two
weights into a book of 64 pairs, the rest 4. The output matrix has 4 bits, the embeddings 8, Meta's drafter 3. No gradient step was taken anywhere. [Method, code and what failed](https://github.com/Lemonbuds/CPU-llms/tree/main/engines/glimmer/rounding).

## Limits

- Everything that Meta says about the limits, risks and intended use of Muse Glimmer 1.5 holds here too, and its [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) applies. Like the original, it can state false things with confidence and write unsafe code. It got no safety tests of its own.
- Measured in full on one type of server. Not tried with a whole model on a desktop processor or on a Mac.
- Chosen for English prose and code. Formulas and documents inside a chat were rare in the calibration texts, and there it is somewhat further from the original than INT4.
- On one long mixed document its perplexity is higher than INT4's (27.4 against 21.8), but closer to the original's.
- The speed after 127,377 tokens was measured with a context that Meta's INT4 weights had read; 8 of those 40 replies were cut at 768 tokens.

## Licence

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), as the original. Muse Glimmer 1.5 30B and its drafters: Copyright Meta. The section above says what was changed. Muse and Meta are trademarks of Meta.
