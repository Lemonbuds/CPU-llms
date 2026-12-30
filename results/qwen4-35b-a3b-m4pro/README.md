# Qwen4 35B-A3B on Apple M4 Pro with 48 GB: CPU and Metal

Stock llama.cpp (Homebrew build 13368), [Unsloth's GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), one Apple M4 Pro (10 performance and 4 efficiency cores, 48 GB). The question was simply: which way of serving this model gives the most tokens a second, whether on the CPU or the GPU.

## Fastest command

```sh
llama-server --model Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --alias qwen4-35b-a3b \
  --ctx-size 131072 --n-gpu-layers 99 --jinja --load-mode mmap --lazy-mode on \
  -ot per_layer_token_embd=CPU --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.01 \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2
```

About 75 tokens/s for code, 50 for prose, 64 after an 18,500-token prompt. For the CPU alone, use `--n-gpu-layers 0 -t 8`: about 19 for code.

## Tokens a second, one request

256 generated tokens per reply, sampled at temperature 1.0 (the long prompt greedy), two replies per number, thinking off. "Long" is 18,570 prompt tokens on Metal and 1,990 on the CPU, because the CPU reads only 35 to 65 tokens a second.

| Runtime | File | Drafting | Threads | Code | Prose | Long prompt | 4 requests together |
|---|---|---|---:|---:|---:|---:|---:|
| **Metal** | **UD-IQ2_XS** | **MTP 2 + ngram-mod** | | **75.4** | 49.8 | 64.1 | 108.8 |
| Metal | UD-IQ2_XS | MTP 3 | | 75.8 | 40.8 | 57.1 | 107.8 |
| Metal | UD-IQ2_XS | MTP 2 | | 73.4 | 47.9 | 58.2 | 105.0 |
| Metal | UD-IQ2_XS | MTP 1 | | 63.1 | 49.2 | 57.7 | **125.4** |
| Metal | UD-IQ2_XS | none | | 51.9 | 51.1 | 48.9 | 107.6 |
| Metal | UD-IQ2_XS | DFlash drafter (Q8_0) | | 67.7 | 41.8 | | |
| Metal | UD-Q3_K_XL | MTP 2 + ngram-mod | | 65.9 | 49.2 | 61.1 | 107.3 |
| Metal | UD-Q3_K_XL | MTP 1 | | 63.1 | 50.8 | 54.3 | 110.4 |
| Metal | UD-Q4_K_M | MTP 2 + ngram-mod | | 63.9 | 45.7 | 51.0 | 92.8 |
| Metal | UD-Q4_K_M | MTP 1 | | 58.4 | 49.8 | 50.0 | 102.2 |
| Metal | UD-Q4_K_M | none | | 44.3 | 45.4 | 43.2 | 93.5 |
| CPU | UD-IQ2_XS | MTP 2 + ngram-mod | 8 | **18.8** | 16.5 | **16.6** | 20.5 |
| CPU | UD-IQ2_XS | MTP 2 + ngram-mod | 10 | 17.6 | 13.6 | 11.9 | 19.9 |
| CPU | UD-IQ2_XS | MTP 1 | 10 | 17.7 | **18.5** | 13.2 | 20.7 |
| CPU | UD-IQ2_XS | none | 10 | 13.3 | 15.9 | 14.8 | **30.8** |
| CPU | UD-IQ2_XS | MTP 2 + ngram-mod | 14 | 1.7 | | | |
| CPU | UD-Q4_K_M | none | 10 | 6.7 | 5.8 | 5.2 | 15.8 |
| CPU | UD-Q4_K_M | MTP 2 + ngram-mod | 10 | 5.8 | | | |

Empty cells were not measured. Raw lines: [metal.jsonl](metal.jsonl), [cpu.jsonl](cpu.jsonl). Scripts: [bench.py](bench.py), [sweep.sh](sweep.sh).

## What it shows

- **Metal is about four times as fast as the CPU** on this machine, for every file and setting.
- **Drafting helps code, not prose.** The MTP head's guesses are accepted 80 to 90% of the time in code and 30 to 60% in prose. MTP 2 + ngram-mod is the best for code. For prose, no drafting or MTP 1 is as fast.
- **For several users, MTP 1 on Metal.** It gave the most in total, 125 tokens/s for four requests, about 30 each. On the CPU, drafting costs more than it gives when four requests share the cores.
- **On Metal, 4 bits cost little.** Only about 3B weights are read per token, so UD-Q4_K_M is 15% slower than UD-IQ2_XS with the same drafting. On the CPU it is three times slower.
- **Never use the efficiency cores on the CPU.** 14 threads made the fast cores wait for the slow ones: 1.7 tokens/s instead of 18.8. 8 threads were a little faster than 10.
- Flash attention, a larger `-ub` and the per-layer embeddings on the GPU changed little (within 5%).

## Limits

- One machine, a few replies per number, other programs running. Differences under about 5% are noise.
- Speed only. No quality was measured for any file.
- The second shard of every file from UD-IQ2_XS to UD-Q4_K_M is the same 11.5 GB of per-layer embeddings; a hard link saves the download.
- MLX was not tried: `mlx-lm` 0.32 does not support the `qwen4_moe` architecture.
