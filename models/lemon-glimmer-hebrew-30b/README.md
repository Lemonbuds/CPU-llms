---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
language:
- he
- en
pipeline_tag: text-generation
tags:
- gguf
- cpu
- quantized
- hebrew
- llama.cpp
---

# LemonGlimmer Hebrew 30B

**A Hebrew-focused, mixed-precision quantization of [Meta Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) for CPU inference.** First experimental release from Lemonbuds. We quantized the original BF16 text weights directly, without additional training. The files contain the full text model and tokenizer. Vision and a speculative assistant are excluded.

**גרסה ראשונית של קוונטיזציה עם דגש על עברית להרצה על המעבד.** שילבנו טקסטים בעברית בכיול ובדקנו הבנת הנקרא, חשבון וכתיבה בעברית. הבדיקות מצומצמות ועדיין אין הוכחה לשיפור כללי בעברית. למשתמשים ב־llama.cpp מומלץ להתחיל בקובץ Standard. הקובץ Split דורש שינוי בקוד ההרצה.

## Choose one file

| GGUF | Decimal GB | Runtime |
|---|---:|---|
| LemonGlimmer-Hebrew-30B-Standard.gguf | 10.740 | **Recommended.** Stock llama.cpp at the revision below |
| LemonGlimmer-Hebrew-30B-Split.gguf | 10.457 | Experimental. Requires the supplied CPU patch |

Both files share the same quantized body. Standard uses a Q4_0 output projection. Split stores 20,195 vocabulary rows in Q4_0 and 181,853 in Q2_K, then restores the original token order before sampling. It saves 282,857,024 bytes. Its peak memory was higher on the test server.

## What makes it Hebrew-focused?

Three of ten short calibration excerpts were in Hebrew. The other excerpts included English, code, arithmetic and structured data. We used activation statistics from the original model to weight the rounding error of Q2_K blocks. Both files use Q3_K embeddings, Q6_K key and value projections and a mix of Q2_K and Q3_K in the body.

For Split, we selected higher-precision output rows by token probability across the multilingual calibration set. A separate experiment forcing 776 Hebrew vocabulary rows into the higher-precision group reduced Hebrew distribution error by 88% relative to an English-only selector. Both selectors predicted 30 of 57 Hebrew next tokens correctly. The shipped Split variant uses multilingual selection without that forced list. These small measurements cannot establish a general gain in Hebrew proficiency.

## Run locally

Use a fresh directory containing your chosen GGUF and the release files. Verify the corresponding entry in [SHA256SUMS](SHA256SUMS) with `shasum -a 256` or `sha256sum`. The pinned CPU build needs Git, CMake and a C++ compiler.

```sh
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout --detach 5090ef2882aa8c665218b633b840ef48afd186c0
MODEL=LemonGlimmer-Hebrew-30B-Standard.gguf
# For Split only, uncomment both lines before configuring the build.
# git -C llama.cpp apply "$PWD/llama.patch"
# MODEL=LemonGlimmer-Hebrew-30B-Split.gguf
cmake -S llama.cpp -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_SERVER=ON
cmake --build build --target llama-server -j 4
build/bin/llama-server -m "$MODEL" -ngl 0 --no-op-offload --no-kv-offload \
  -t 4 -tb 4 -np 1 -c 2048 -b 512 -ub 256 --cache-ram 0 --no-context-shift \
  --jinja --reasoning on --reasoning-format deepseek --host 127.0.0.1 --port 8080
```

In another terminal, try a Hebrew question with room for reasoning.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"יש לנו 96 ערכות והיעד הוא 103. כמה חסרות, ומה יקרה אם נקבל עוד 25?"}],"temperature":0,"reasoning_effort":"low","max_tokens":1024}'
```

For Split use [the patch](llama.patch) in a dedicated build. Shared-head drafting and adapters are unsupported. Neither file uses the Lemon Drop engine.

## Early measurements and limits

Four short requests on a Linux AMD EPYC 9V74 host with a four-core quota and 16 GiB memory limit. One request at a time, low reasoning effort, greedy sampling, no draft, 190–242 input tokens and a 256-token output limit.

| File | Correct | Decode tokens/s | Peak chat RSS | Next-token agreement with BF16 |
|---|---:|---:|---:|---:|
| Standard | 3/4 | 2.53 | 12.68 GiB | 183/224 |
| Split | 3/4 | 2.59 | 13.96 GiB | 183/224 |

Decode counts committed tokens after the first and includes reasoning. Both files passed logic, math and JSON. Both reached the limit before a visible Hebrew answer. Standard completed the same Hebrew arithmetic problem correctly in 261 tokens with a larger budget. On a separate Hebrew writing task it calculated the margins correctly but allocated some inventory twice. These are development checks. The speed difference is too small to establish a winner. Next-token agreement comes from a separate short continuation test.

No Apple M3 or long-context qualification has been completed for either release. Allow memory for runtime buffers, cache and the operating system. Verify factual claims and generated code before relying on them.

## Source and licence

[Apache 2.0](LICENSE) · [Changes and attribution](NOTICE) · [Meta usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) · [llama.cpp licence](LICENSE-llama.cpp)

Lemonbuds produced this conversion independently. Meta has not endorsed it.
