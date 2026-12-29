# Short chat requests on Apple M3 with 16 GB

512 input tokens and 128 generated tokens. One warmed request per configuration. Bonsai uses two encodings of the same model. Qwen4 uses different quantizations. Decoding settings also differ, so these numbers cannot isolate engine performance.

| Model | Runtime | First token (s) | Decode (tokens/s) | Total (s) |
|---|---|---:|---:|---:|
| Bonsai 27B | LemonCake CPU | 17.72 | 12.15 | 28.17 |
| Bonsai 27B | llama.cpp CPU | 36.39 | 2.47 | 87.73 |
| Bonsai 27B | llama.cpp Metal | 12.24 | 8.77 | 26.72 |
| T-Qwen4 35B | LemonCake CPU | 10.37 | 9.96 | 23.13 |
| Qwen4 35B UD-IQ1_S | llama.cpp CPU | 115.61 | 0.83 | 268.37 |
| Qwen4 35B UD-IQ1_S | llama.cpp Metal | 5.65 | 12.60 | 15.76 |

Development diagnostic only. Sustained performance and long-context usability remain unverified.

[Other measurements](../lemoncake-charts/) · [LemonCake](https://github.com/Lemonbuds/LemonCake)
