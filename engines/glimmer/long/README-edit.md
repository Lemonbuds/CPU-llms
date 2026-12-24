# Changing a long context in place

> Technical notes of the engine, written while it was built. Seven-character version ids belong to a development history that is not public, and the raw logs of the runs are not in this repository. The overview is in the [main README](../../../README.md).

Muse Glimmer 1.5 on four cores reads a prompt at 50 to 70 tokens a second, so a context of 125K
tokens takes 30 to 40 minutes to read. A saved context loads in under a second, but in the plain
engine any change further back than the last 2,048 tokens means reading everything again. A real
conversation changes its context all the time: a file is edited, an old chapter is dropped, a new
document comes in, a draft is revised.

This directory adds a context that can be changed anywhere. Only the new text is read. Everything
else is moved, not recomputed.

| file | what it is |
|---|---|
| `../src/edit.h` | the engine side: slots of the 13 global layers moved, parked, rounded again; local-layer state written to and restored from a file; keys turned to a new position |
| `../src/context.py` | `Context(Glimmer)`: `edit`, `rewind`, `prompt` (finds what a new prompt shares with the old one), `refresh`, `save`, `load`, the shelf |
| `../bench/test_context.py` | seven tests on the four-layer test model |

## How it works

The model has 52 layers. 39 are local: a position sees the 2,048 positions before it. 13 are global
and see everything, and they use no position at all.

1. **Global layers.** Keys and values of a position do not depend on where the position sits, only
   on the text before it. So when text is cut out or put in, the 8-bit slots of the following text
   are moved (`gx_slots_move`), 0.02 s for 100K slots. The newest slots, which the engine holds in
   BF16, are rounded early when needed (`gx_flat`) and the last few are made BF16 again
   (`gx_place`). While new text is read in the middle, the slots after it are "parked" above the
   context's end, where no pass sees them. Grids that became coarser in between are applied to
   slots that come back (`gx_reround`).
2. **Local layers.** Their state for the newest 2,208 positions is all a pass needs. The "tier" is
   a file that receives this state in chunks of 32 positions while a text is read (60 KB a
   position, 7.5 GB for 125K). To read new text at any place, the 2,208 positions before it are
   restored from the tier in 0.1 to 0.3 s. The keys of these layers carry a rotation by position.
   When a position moved, its keys are turned by the difference (`turn`), and `rope_shift` lets
   the engine continue at shifted positions.
3. **A new prompt.** `Context.prompt(tokens)` compares the new prompt with the context, finds the
   shared pieces of at least 256 tokens in any order, moves them, and reads only the rest.
4. **The shelf.** A piece that leaves the context is stored on disk (7 KB a position for the
   global layers; the local state is in the tier already). When it comes back, at any place, it is
   attached without being read.
5. **`refresh(p, count)`** reads a stretch again where exactness matters more than time.

Two changes to `engine.cpp`: the member `rope_shift`, added in `set_turn`, and the include of
`edit.h`. Passes, drafter and the far kernel are untouched, so a context that is never changed
gives the same bits as before.

## What is approximate

Text after a change keeps keys and values that were computed with the old text before it. A reread
would compute them with the new text. The benchmark measures what this costs against a full
reread of the same state: answers to questions on facts that were changed, removed and added, and
the probabilities of fixed replies (code and story continuations). Two exact engines differ by
0.12 to 0.14 in mean |difference of log p| because of 8-bit rounding (see README.md); that is the
floor here too.

Also: sums in local layers run in chunks of 32 positions, so results after a shift are equal bit
for bit only when the shift is a multiple of 32; otherwise they differ in the last bits.

## Tests (four-layer model)

```
python3 bench/test_context.py build/libglimmer.so <four-layer weights>
```

- stepping back 2,000 positions and reading 300 again: local layers equal, global slots within one
  grid step, best token the same at 98.3%
- 1,024 positions taken out 3,000 before the end: local layers equal, slots moved intact; against
  a fresh read of the shorter text the best token is the same at 95.3%
- 1,024 positions replaced by 704 others: the new part as in a fresh read
- keys turned by 77 positions: error 0.0075 of the largest key
- a new prompt with three changes: 1,104 of 5,804 tokens read
- saved, loaded, changed again: equal
- 1,024 positions taken out and put back 2,000 positions later from the shelf: none read

## The conversation benchmark

One conversation, English by default, with the kinds of material a coding or writing session
holds: `argparse.py`, a chapter block of Frankenstein, `dataclasses.py`, an article in a second language, a
block of Moby Dick, `difflib.py`; later a Sherlock Holmes block and `statistics.py`. Facts are
planted in each part. States:

| state | what happens |
|---|---|
| load | six documents handed over one after the other |
| edit | two lines of the first file change (a planted constant gets a new value) |
| swap | the oldest chapter is dropped, a new chapter comes in |
| replace | the second file is replaced by another file |
| revise | a passage in the middle of a chapter is rewritten |
| return | the newest chapter is dropped and the first chapter, dropped before, comes back |

After every state the model answers questions (320 tokens each, graded on the final reply only):
facts that still hold, facts that changed (the old value counts as wrong), facts that were removed
(must say they are not there), and it scores a fixed code continuation and a fixed story
continuation.

## Results

Machine: 4 vCPU Emerald Rapids with AMX, 14.34 GB. Exact INT4 weights, one request, 8-bit global
keys and values. Raw files in `raw-edit/`.

### The conversation at 124K tokens, changed in place (`raw-edit/f_edit.json`)

| state | tokens in context | update | tokens read | from the shelf | questions right | time to an answer |
|---|---|---|---|---|---|---|
| load | 124,231 | 37.8 min (2,268 s) | 124,231 | | 9 of 10 | 13.9 s |
| edit: two lines change 118K tokens back | 124,231 | **1.2 s** | 24 | | 5 of 5 | 11.4 s |
| swap: oldest chapter out, new chapter in | 122,015 | **9.4 min** (567 s) | 27,944 | | 7 of 7 | 13.4 s |
| replace: a file for another file | 120,448 | **3.7 min** (224 s) | 12,862 | | 6 of 6 | 14.3 s |
| revise: a passage inside a chapter | 120,593 | **28 s** | 1,382 | | 7 of 7 | 15.2 s |
| return: newest chapter out, the first one back | 122,809 | **1.4 s** | 0 | 30,160 | 7 of 7 | 17.7 s |

Without this work each of the five changes is a reread of 28 to 38 minutes (measured: 1,682 s for
the last state on a faster hour of the host, 2,068 s for "replace"). The cost of an update is now
the reading of its new text and nothing else: restoring local state took 0.2 to 0.8 s per update,
moving up to 87K global slots 0.2 s, attaching 30K slots from the shelf 0.45 s.

Questions: 41 of 42 right. The changed constant is answered with its new values in every later
state, facts of removed parts are reported as not stated, facts of the returned chapter are
answered again. The one miss is in the load state, before any change: the model spent its 320
tokens deliberating whether it may repeat a "password" and was cut with the right value in its
reasoning.

Reading speed by depth in the load (tokens a second, per 9,600 tokens): 55.9, 56.5, 57.4, 58.1,
52.5, 49.7, 46.9, 49.2, 48.3, 49.0, 53.3, 48.0, 44.1. The same read on another hour of the host
gave 103 at the start and 54 to 64 later; the host's speed moves more than depth does.

### Against a full reread of the same state

| state | update in place | reread | questions right, in place / reread | fixed reply of 300 tokens: mean abs. difference of log p, same best token, perplexity in place / reread |
|---|---|---|---|---|
| replace (third change) | 224 s | 2,068 s | 6 / 6 of 6 | code 0.085, 97.3%, 4.482 / 4.452; story 0.107, 96.2%, 10.272 / 10.338 |
| return (fifth change) | 1.4 s | 1,682 s | 7 / 7 of 7 | code 0.114, 95.7%, 4.617 / 4.359 |

The floor of the first measure, two exact engines on the same text, is 0.12 to 0.14.

### Longer fixed replies (1,500 tokens of code, up to 1,288 of story)

A reply of 300 tokens moves by 2 to 6% in perplexity for reasons that have nothing to do with the
change (rounding history), so the two reference states were scored again with long replies
(`raw-edit/l_edit.json`, `l_edit_refresh.json`, `l_reread_*.json`).

| state | how the context was made | code: difference of log p, same best token, perplexity | story: the same |
|---|---|---|---|
| replace | read from scratch | 3.681 | 10.219 |
| | changed in place | 0.066, 97.3%, **3.687** | 0.088, 98.1%, **10.251** |
| | in place, last 4,096 tokens read again | 0.067, 97.5%, 3.690 | 0.105, 96.8%, 10.169 |
| return | read from scratch | 3.628 | 14.930 |
| | changed in place | 0.102, 96.0%, **3.757** | 0.212, 90.3%, **15.355** |
| | in place, last 4,096 tokens read again (90 s) | 0.074, 96.8%, **3.661** | 0.185, 90.1%, **14.991** |

Reading of this table:

- After three changes where new text was read in place, nothing is lost: perplexity within 0.3%
  of a full reread, differences below the floor.
- When a chapter comes back from the shelf and the model continues right after it, there is a
  real loss of about 3% in perplexity. The chapter's keys and values were made when one file
  stood before it; now five documents do.
- Reading the last 4,096 tokens again after such a change costs 90 s and closes it to within 1%
  (`session_run.py --refresh 4096`). The story continuation stays a little further from the
  reread token by token (0.185 against a floor of 0.12 to 0.14) at equal perplexity.

So the rule this work suggests: change in place always; after attaching a part from the shelf,
read the last few thousand tokens again. A full reread stays available when exactness is wanted.

A saved context of 124K tokens loads in 1.6 s when its files are in the page cache and in 21 s
from a cold, slow disk.

### The same conversation at 16K tokens (`raw-edit/s_edit.log`, `s_reread.log`)

| state | in place: seconds, tokens read | reread: seconds | questions right, in place / reread | difference of log p, same best token, perplexity in place / reread |
|---|---|---|---|---|
| edit | 1.3, 24 | 267.8 | 5 / 5 of 5 | code 0.102, 95.0%, 7.567 / 7.693 |
| swap | 77.5, 4,458 | 249.8 | 7 / 7 of 7 | code 0.132, 93.0%, 7.346 / 7.168; story 0.143, 92.7%, 18.584 / 19.046 |
| replace | 33.5, 2,077 | 237.9 | 6 / 6 of 6 | code 0.123, 95.7%, 7.328 / 7.334; story 0.118, 94.7%, 18.663 / 18.663 |
| revise | 8.7, 396 | 244.7 | 7 / 7 of 7 | code 0.135, 94.3%, 7.398 / 7.248; story 0.147, 92.7%, 18.468 / 18.590 |

## Costs and limits

- The tier takes 60 KB of disk a position: 7.5 GB for a 125K context, and it grows with every
  text read (10 GB at the end of the conversation above). It is append-only; nothing compacts it
  yet.
- Only about 0.3 GB of memory is free beside the weights at this depth. Everything here works in
  small pieces for that reason (a buffer of 540 MB once got the run killed).
- The shelf matches whole pieces of 256 tokens or more. Smaller changes are read, which is cheap.
- Text after a change is not recomputed. `refresh` exists for that; a background refresh while
  nobody types would make a changed context exact again over time and is not built.
- Reading itself is as fast as before (50 to 60 tokens a second). A wider kernel for reading was
  analysed and set aside: the gain was estimated at 1.5 to 2 times for a large effort, while not
  reading at all gives 10 to 1,000 times.
