# Repeated document questions on Apple M3 with 16 GB

Qwen4 35B, seconds per request. The document stays fixed for each set of repeated questions. The test uses four synthetic documents. It does not measure edits or general answer quality.

| Input tokens | Full read with checkpoint | Same question, two repeats | Reversed order, two repeats |
|---:|---:|---:|---:|
| 512 | 7.58 | 2.70, 2.29 | 2.11, 1.28 |
| 2048 | 18.32 | 1.15, 1.30 | 1.02, 1.68 |
| 8192 | 62.23 | 1.07, 1.05 | 1.26, 0.98 |
| 32768 | 289.80 | 2.35, 2.02 | 1.82, 2.35 |

Development diagnostic only. Sustained performance and long-context usability remain unverified.

[Other measurements](../lemoncake-charts/) · [LemonCake](https://github.com/Lemonbuds/LemonCake)
