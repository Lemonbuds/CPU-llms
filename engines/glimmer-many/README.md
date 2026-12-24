# Many requests in every pass

`serve_many` puts 32 to 64 requests, each with a context of its own, into every pass of the [engine for Glimmer](../glimmer/). It needs a Xeon with AMX. `engine/` holds the version of the engine's sources that it was written for.

| Requests | Context | Tokens/s, all together |
|---:|---|---:|
| 32 | short prompts | 52.4 with all prompt work, about 70 while all write |
| 32 | one shared document of 127,377 tokens | 34.8; 45 to 46 in a later version with a longer queue |
| 64 | the same | 51.1 |
| 32 | six such documents, two in memory at a time | 45.6 |

Each reply has the same bits as if its request ran alone. Requests share the memory of a common beginning; documents that nobody asks about wait on the disk and come back in about a second.

```sh
./build.sh OUT                                                    # serve_many, libconvert.so and renew_context
python3 engine/convert.py --lib OUT/libconvert.so --out WEIGHTS   # Meta's INT4 weights in this version's format
OUT/serve_many --weights WEIGHTS --jobs LIST --prompts PREFIX --out PREFIX --room-gb 14 --slots 32
```

The options are described at the top of `serve_many.cpp`. The first 16 positions of a pass are nearly free, because the weights are read anyway; the 17th and the 33rd cost a step.

- `lean.h`: products of the weights for 17 to 32 positions. `diskpar.cpp`, `cpuwhile.cpp`: how fast the disk is, alone and beside computing. `smaller_weights.py`, `fresh_weights.py`: weight files without the drafter, and written anew for a fast disk.
