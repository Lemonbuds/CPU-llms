# Ordinary Intel and AMD processors

Nearly every x86 processor since 2013 has AVX2; Ice Lake, Zen 4 and later have AVX-512 with VNNI. The same sources run on all of them and give the same bits; `src/tiles.h` and `src/avx2.h` replace what is missing.

## Take

| Memory | Model | Command |
|---|---|---|
| 16 GB | Qwen 3.8 27B, ternary | `python3 engines/ternary/setup.py DIR` |
| 24 GB or more | the same, or Glimmer with Meta's 4-bit weights | `python3 engines/glimmer/src/setup.py DIR` |

With AVX2, 4-bit weights compute faster than 3-bit ones, although there are more bytes to read. The [3-bit set](../../models/lemon-drop-30b-3bit/README.md) is for computers with 16 GB, and there it is slower than on a server with AMX.

## Speeds

**No desktop processor was timed.** These numbers are from the server, with the compiler told which instructions not to use.

| Qwen 3.8 27B, ternary, 4 threads | Story, tokens/s | Code | Reading a text |
|---|---:|---:|---:|
| AVX-512 | 14.3 | 20.2 | 36 to 42 |
| AVX2 | 6.6 | 8.5 | 15 |
| AVX-512, after 131,658 tokens, busy hour | 6 to 7 | 9 to 11 | |
| AVX2, the same | 3.6 | 5.2 | |

Since then the arithmetic has become faster, with the same results to the last bit. In turns with the version before, in a busy hour: with AVX2 story 7.7 instead of 4.5 tokens/s and code 8.0 instead of 5.8, so 1.7 and 1.4 times as fast; with AVX-512 passes of 6 and 8 words
1.12 and 1.17 times, short ones about the same. The table is from before.

| Glimmer, 3-bit set, first four of 52 layers, ms a pass | 5 positions | 9 | 16 | 96 (reading, three layers) |
|---|---:|---:|---:|---:|
| AMX, for comparison | 10.9 | 11.1 | 11.3 | 43 |
| AVX-512 with VNNI | 12.0 | 16.1 | 26.9 | 171 |
| AVX2 with VNNI | 29.0 | 41.9 | 63.6 | 357 |
| AVX2 | 46.7 | 72.4 | 127 | 749 |

With AVX-512 and up to five positions the memory is the limit, so writing hardly needs AMX. Reading a long text does.

## Try a computer without the model

```sh
cd engines/ternary/checks && g++ -O3 -march=native -std=c++17 -pthread machine.cpp -o machine && ./machine      # a minute; its header has the details
cd engines/glimmer && g++ -O3 -std=c++17 -march=native -Isrc bench/machine.cpp -o machine -lpthread && ./machine /tmp/made-up
```

Both make up a model of the right size, time passes and print a checksum that has to be the same on every processor for the same number of threads. We would like to hear about results that differ.

**Other programs on the computer.** Threads that wait for each other lose half their speed as soon as another program takes one core. Without AMX both engines therefore work in stages that wait
for no thread: Qwen's story ran at 11.5 instead of 7.4 tokens a second beside one busy program (13.4 alone).
