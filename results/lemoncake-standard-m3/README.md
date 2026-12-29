# Bonsai 27B synthetic throughput on Apple M3 with 16 GB

Mean tokens per second and sample standard deviation over three repetitions. PP measures prompt processing and TG measures generation. The sessions ran separately under varying memory pressure. The upstream and PrismML builds use llama-bench. LemonCake uses a separate adapter.

| Session and runtime | PP128 | PP512 | TG128 |
|---|---:|---:|---:|
| Later · LemonCake CPU | 19.01 ± 3.76 | 23.40 ± 0.66 | 3.48 ± 1.78 |
| Later · upstream CPU, auto | 3.52 ± 0.29 | 7.71 ± 0.25 | Incomplete |
| Later · upstream CPU, -lm none | 5.05 ± 2.09 | 9.00 ± 0.54 | 1.20 ± 0.96 |
| Later · upstream Metal | 50.59 ± 1.63 | 23.74 ± 5.61 | 5.84 ± 0.61 |
| Earlier · LemonCake CPU | 28.32 ± 2.52 | 29.15 ± 0.63 | 7.45 ± 1.15 |
| Earlier · PrismML llama.cpp CPU | 12.59 ± 0.82 | 13.31 ± 0.17 | 3.50 ± 2.13 |
| Earlier · PrismML llama.cpp Metal | 26.63 ± 0.68 | 26.71 ± 3.28 | 7.98 ± 0.68 |

Development diagnostic only. Sustained performance and long-context usability remain unverified.

[Other measurements](../lemoncake-charts/) · [LemonCake](https://github.com/Lemonbuds/LemonCake)
