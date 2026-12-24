# Server processors with AMX

Intel Xeon from Sapphire Rapids on. All full runs of this project were made on such a machine: 4 virtual cores, 16 GB, no graphics card, memory of 53 to 68 GB/s.

## Take

| For | Model | Speed, one user | Memory |
|---|---|---|---|
| Code that has to be right, long documents | [Lemon Drop 30B 3-bit](../../models/lemon-drop-30b-3bit/README.md) | 12.0 tokens/s after 127,377 tokens | 13.6 GB with a short context, 1 GB more for 128K; with exactly 16 GB the chat program has room for 64K |
| Quality exactly as published by Meta | Muse Glimmer 1.5 30B INT4 | 13.2 short; 10.2 after 127,377 tokens, then 1.2 GB of the weights come from the disk in every pass | 14.2 GB and the context |
| Coherent stories and quick reading | Qwen 3.8 27B, ternary | 14 to 26 short, 13.4 after 131,658 tokens | 7.6 GB and 33 KB a token |
| Quick, simple answers | Inkling 2 Mini, ternary | 20 to 35 short, 20.2 after 131,977 tokens | 10 GB and 16 KB a token |
| Tiny, simple text | BitNet b1.58 2B | 107.5 | small |
| Many users at once | [`engines/glimmer-many`](../../engines/glimmer-many/) | 52 in all with 32 requests, prompts included; 34.8 when each asks about the same 127K document | 14.2 GB |

## Build

```sh
g++ -O3 -march=native -std=c++17 -shared -fPIC engine.cpp -o libglimmer.so -lpthread     # in engines/glimmer/src
```

`-march=native` switches AMX on. Four threads are the default, `-DTHREADS=8` or `16` build for more. Only four were measured; two threads against four gave half the speed.

## What limits this machine

One pass of Glimmer reads 11 to 13 GB of weights, whatever is computed with them. A core gets at most 17 GB/s, four cores 68. With up to 16 positions in a pass, reading the memory is 82 to 93% of the
time of the weight kernels. So only fewer bytes a pass or more accepted tokens a pass help, and more memory channels.
AMX matters for reading a text and for passes with more than five positions. See [methods](../methods.md).
