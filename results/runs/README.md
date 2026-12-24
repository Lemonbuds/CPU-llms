# Logs of the runs

The runs behind the speeds in [docs/results.md](../../docs/results.md), with one line for every reply and one entry for every pass of the model. They are the programs' own records with these things taken out: the texts and tokens of the replies, and directories.
Tasks in a language other than English are called `second-language`. Times are rounded to milliseconds, and no reply was left out. The replies themselves are not here, so a grade can be read but not checked again; the tasks and the grader are in [`engines/glimmer/bench`](../../engines/glimmer/bench/).

| File | Mode | Replies | Tokens | Seconds | Tokens/s | Right, of those that a program can check |
|---|---|---:|---:|---:|---:|---|
| `glimmer-int4-short` | greedy | 40 | 19,859 | 1,503 | 13.21 | 17 of 19 |
| `glimmer-int4-short` | sample | 40 | 19,579 | 1,839 | 10.65 | 17 of 19 |
| `glimmer-int4-short-first-version` | greedy | 40 | 19,859 | 1,605 | 12.37 | 17 of 19 |
| `glimmer-int4-127k-tasks` | greedy | 40 | 18,225 | 1,791 | 10.18 | 18 of 19 |
| `glimmer-int4-127k-questions` | greedy | 27 | 4,225 | 301 | 14.04 | 26 of 26 |
| `glimmer-int4-127k-questions-busy-host` | greedy | 30 | 5,125 | 594 | 8.63 | 26 of 26 |
| `glimmer-int4-127k-free` | greedy | 3 | 3,600 | 440 | 8.18 |  |
| `lemon-drop-127k-tasks` | greedy | 40 | 18,542 | 1,540 | 12.04 | 19 of 19 |
| `lemon-drop-127k-questions` | greedy | 27 | 4,334 | 312 | 13.88 | 26 of 26 |
| `lemon-drop-127k-free` | greedy | 3 | 3,314 | 376 | 8.82 |  |
| `lemon-drop-127k-sampled` | sample | 6 | 4,254 | 482 | 8.83 |  |
| `lemon-drop-humaneval20` | greedy | 20 | 5,932 | 324 | 18.28 |  |
| `bitnet-m1max-humaneval20` | greedy | 20 | 5,142 | 113 | 45.57 |  |
| `qwen-coder-m1max-humaneval20` | greedy | 20 | 3,738 | 182 | 20.57 |  |
| `qwen-coder-m1max-humaneval20-second-round` | greedy | 20 | 3,738 | 195 | 19.14 |  |
| `many-32-short.log` | 32 requests in a pass | 32 | 6,851 | 131 | 52.4 | |
| `many-32-one-document.log` | 32 requests, one document of 127,377 tokens | 84 | 14,587 | 419 | 34.8 | |
| `many-32-six-documents.log` | 32 requests, six such documents | 144 | 24,384 | 535 | 45.6 | |
| `many-64-one-document.log` | 64 requests, one document | 252 | 43,549 | 853 | 51.1 | |

- The `glimmer-` and `lemon-drop-127k-` runs are `.json` files: settings, weights in memory and from the disk, seconds of each part, then the replies. An entry of `rounds` is seconds since the start, new tokens, ms of the drafter, ms of the model.
- [`replies.csv`](replies.csv) has all replies of all runs of one user in one table; the `humaneval20` runs are only there.
- [`questions.csv`](questions.csv): every question of the public tests by its number, right or wrong, with the length of the reply. IFBench is counted here without the weights that turn 82.4 into 74.2.
- One of the 27 questions about the document, `order`, has no automatic check, so its `right` is empty. We read the reply of the INT4 run by hand and found it right.
- `bitnet.txt`: the output of the BitNet comparison, medians of 20 runs.
- Seconds include the reading of each prompt, but not the reading of the long document, which was done once before.

## What has no log here

| Number | State |
|---|---|
| llama.cpp with Glimmer, 1.57 and 0.08 | the output was not kept; command: `llama-bench -t 4 -n 16`. No drafter |
| Qwen 3.8 and Inkling, all speeds, and llama.cpp with them | not in the archive that this was made from. If they turn up, they will be added |
| llama.cpp with Qwen2.5-Coder on the M1 Max, 18.7 and 17.9; BitNet's plain computation there, 28.0 | only the totals were kept |
| Reading the 127,377 tokens, 37 to 55 minutes | only the totals were kept |
