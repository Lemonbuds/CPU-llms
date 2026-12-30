# 🍋 Lemonbuds

**[Get LemonCake](https://github.com/Lemonbuds/LemonCake)** to run local language models on your CPU. Choose a model in your browser or use the CLI and local API.

[Mac download](https://github.com/Lemonbuds/LemonCake/releases/download/lemoncake-v0.5.0a5/Lemoncake-0.5.0a5-arm64.dmg) · [Terminal installer](https://github.com/Lemonbuds/LemonCake/releases/download/lemoncake-v0.5.0a5/install.sh) · [PyPI](https://pypi.org/project/lemoncake/) · [Installation guide](https://github.com/Lemonbuds/LemonCake#readme)

The LemonCake engine is free for personal use and noncommercial research. Commercial use requires a [paid engine license](https://github.com/Lemonbuds/LemonCake/blob/main/ENGINE-LICENSE.txt). Model licenses are separate.

The Mac alpha requires Apple silicon and macOS 13 or later. It has no Apple Developer ID signature or notarization. Use at your own risk.

```sh
pip install lemoncake
lemoncake open
```

## Models

The [Lemonbuds collection](https://huggingface.co/Lemonbuds) is hosted on Hugging Face. Each model has its own license. Review the model card before use.

| Model and downloads | How to run |
| --- | --- |
| [Lemon Drop 30B](https://huggingface.co/Lemonbuds/Lemon-Drop-30B-3bit) | Select Lemon Drop in LemonCake |
| [Lemon Zest 30B](https://huggingface.co/Lemonbuds/Lemon-Zest-30B-3bit) | Select Lemon Zest in LemonCake |
| [Lemon Twist 30B](https://huggingface.co/Lemonbuds/Lemon-Twist-30B-3bit) | Select Lemon Twist in LemonCake |
| [LemonGlimmer Hebrew 30B](https://huggingface.co/Lemonbuds/LemonGlimmer-Hebrew-30B-GGUF) | Separate GGUF download. Follow the model card |

[All model cards](models/) · [Apple M3 benchmark summaries](results/lemoncake-charts/)

## Qwen4 35B-A3B on a Mac, CPU or Metal

The fastest way that we found to serve [Qwen4 35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with stock llama.cpp on an Apple M4 Pro with 48 GB. Most people want the quickest replies, whichever part of the chip makes them, so both are measured.

| Runtime | File | Settings | Code, tokens/s | Prose, tokens/s |
| --- | --- | --- | ---: | ---: |
| Metal | UD-IQ2_XS | MTP 2 + ngram-mod | **75** | 50 |
| Metal | UD-Q4_K_M | MTP 2 + ngram-mod | 64 | 46 |
| CPU | UD-IQ2_XS | MTP 2 + ngram-mod, 8 threads | 19 | 17 |
| CPU | UD-Q4_K_M | no drafting, 10 threads | 7 | 6 |

Metal is about four times as fast. Commands, all settings, long prompts and several users: [results/qwen4-35b-a3b-m4pro](results/qwen4-35b-a3b-m4pro/).

The [Apache 2.0 license](LICENSE) covers this catalog. The model cards specify the terms for the weights.
