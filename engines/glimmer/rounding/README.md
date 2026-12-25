# Muse Glimmer 1.5 rounded again from BF16, to 3 and 4 bits a weight

> Technical notes of the engine, written while it was built. Seven-character version ids belong to a development history that is not public, and the raw logs of the runs are not in this repository. The overview is in the [main README](../../../README.md).

The engine of this directory runs Meta's INT4 weights without changing one of them. They have 14.2 GB, more than the memory has room for beside 128K tokens of
context, so that every pass reads 1.2 GB from the disk, and the time of a pass is the time to read them. These scripts make smaller sets: every matrix is rounded from
Meta's **BF16 original**, in the newest set nearly three quarters of the weights to 3 bits and the rest to 4. The fourth is the best one: the smallest, and the closest to the original of all sets here. Nothing is trained: the new values are
computed from the original's by linear algebra and a search, layer by layer, with 137,000 to 400,000 tokens of text.

| GB | 52 layers | output matrix | drafter | in all | |
|---|---:|---:|---:|---:|---|
| Meta's INT4, with the drafter rounded to 3 bits | 12.48 | 0.66 | 1.08 | 14.2 | |
| First 3-bit set, 22 December | 11.17 | 0.69 | 1.09 | 12.95 | published as [Lemon Drop](https://huggingface.co/Lemonbuds/Lemon-Drop-30B-3bit) |
| Second 3-bit set, 23 December | 10.60 | 0.56 | 1.09 | 12.24 | twice as far from the original, not to be used |
| Third 3-bit set, 24 December | 11.49 | 0.56 | 1.09 | 13.13 | closer to the original than the first on replies, but too large to stay in 14.3 GB of memory with 128K tokens of context |
| **Fourth 3-bit set, 25 December, trellis codes** | 10.66 | 0.55 | 1.09 | **12.30** | **the one to use** |

**These are not Meta's INT4 values.** The set has to be judged by itself, against the BF16 original, and Meta's INT4 is the yardstick: it is not the original
either. Meta's card gives an average loss of 2.0% for it.

## Distance from the original

KL divergence x 1,000 of the next token from Meta's BF16 original, on texts that no calibration has seen. Smaller is closer.

The first yardstick is public: [basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) has 417 conversations with the replies and the probabilities of the BF16 original. Here
the engine itself reads the first 60 of them (44,281 places in replies), each set with its own output matrix, and the kinds are weighted as in all 417.

| | weights in all | mean | chat | code | long | several turns | reasoning | tools |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fourth 3-bit set** | 12.30 GB | **69.0** | 78.7 | 36.1 | 58.2 | 99.0 | 10.7 | 21.5 |
| Third 3-bit set | 13.13 GB | 84.8 | 95.1 | 48.5 | 78.1 | 121.8 | 14.2 | 26.5 |
| First 3-bit set | 12.95 GB | 94.8 | 112.0 | 48.6 | 69.6 | 124.3 | 18.4 | 33.3 |
| Meta's INT4 | 14.21 GB | 71.0 | 81.6 | 32.9 | 56.4 | 105.2 | 12.1 | 18.8 |

Published for all 417 conversations, for graphics cards: Meta's NVFP4 49.1, and [STQ-Basalt](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) 35.3 with 3.5 bits in the MLP and 4
in the attention, 63.8 with 3 and 3.5. The difference between two sets is known to about ±2 to 3.

The second yardstick are texts of this project, all with the original's output matrix, to compare the 52 layers. With its own output matrix each is 1 to 4 higher. The states of our sets come from the engine
itself, those of the original from a program that computes it layer by layer.

| | GB without embeddings and drafter | bare text, 8,704 tokens | that is: prose / code / ten languages | replies of the model, 5,827 tokens |
|---|---:|---:|---:|---:|
| **Fourth 3-bit set** | 11.21 | **50.6** | 47.1 / 72.6 / 38.7 | **32.8** |
| Third 3-bit set | 12.04 | 57.7 | 48.9 / 84.8 / 50.1 | 41.5 |
| First 3-bit set | 11.86 | 57.3 | 49.4 / 88.2 / 45.2 | 43.4 |
| Meta's INT4 | 13.13 | 67.8 | 57.3 / 91.9 / 65.2 | 40.5 |
| [Magnitude's](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF) `IQ3_XXS`, whose scales were tuned by distillation | 10.52 | 142.7 | 115.5 / 198.7 / 141.6 | 77.1 |

Magnitude's own page gives 64.7 for this file on its own texts. The two yardsticks do not order the sets in the same way: on bare text all these 3-bit sets are closer to the original than INT4,
in conversations the older two are not. So a set should be judged by both. The fourth is closer than INT4 on bare text (17.2 ± 2.0) and on replies, and level with it on the public one (2.2 ± 2.7).

## Method

Layer by layer, `convert.py` runs calibration texts through the original and through the model as rounded so far.

1. **Fit.** Every matrix is fitted again by ridge regression. `q`, `k`, `v`, `g`, `gate` and `up` are fitted to give what they gave from the original's inputs. The outputs of
   `o` and `down` are added to the state, so these two are fitted to give what the original's *state* has at this place and the rounded model's has not: they take back a part of
   the errors of all earlier layers. This keeps the errors from growing from layer to layer (see "What the second set taught").
2. **Mix the inputs.** The engine rounds the inputs of a matrix to 8 bits, in groups of 256 with one step each, and a single large input makes this step coarse for the whole group. So the
   inputs are mixed first: in every group a Hadamard transform of the 16 numbers that lie 16 apart, times 1/4. That is four additions a number in the engine, and the error of the 8 bits
   falls to a fifth. The transform is its own inverse, so the weights only have to be mixed in the same way before they are rounded.
3. **A trellis code** (`TRELLIS4` and `TRELLIS3` in `src/codes.h`). The value of a weight is `scale * (now[a] + before[b])`: a is its own symbol, b the symbol of the weight four inputs earlier. With
   4 bits a weight has 16 symbols; with 3 bits two outputs share one of 64 symbols, each with a table of its own. So a weight has 256 possible values and not 16, but which ones can be chosen depends
   on the choice before. The bytes are those of the older formats (2,081 and 1,569 for 4,096 weights), and the engine finds the values with two table lookups.
4. **Search with error feedback** (`kernels/trellis.cpp`). Through every row of a group of 256 inputs a good way is looked for: 16 or 32 of the best beginnings are kept at every step, each with the
   feedback of its own errors (Viterbi's algorithm). The later groups then make up for what is left, as in GPTQ. The scale to start from is tried four or five times for every row, from 1.05 to 1.45
   times the one that gives the values the energy of the weights; no fit afterwards finds the best one. For `down` every group is searched once more when all the others are in place.
5. **The fourth bit where it counts.** The hidden units of the MLP are sorted by what they carry, and a group of 256 of them, or a whole attention matrix, gets 4 bits if that saves
   more than `--price` (KL x 1000 a megabyte; 0.012 is what a megabyte is worth in time, and 0.0175 gives a set that just stays in memory). What an error costs says `sensitivity.txt`, from noise in one kind
   of matrix at a time, times the factors of the next section. Errors are estimated on held-out texts: on the calibration texts error feedback looks up to 3.4 times better than it is.

## What the trellis codes bring

The output matrix of the model (202,048 x 6,656) with the second moments of its inputs, squared error of the scores as a share of their square, the same bytes in every line:

| | 3 bits a weight | 4 bits |
|---|---:|---:|
| Older codes (64 pairs of values; 16 even levels) with error feedback and four sweeps of coordinate descent | .0072 | .0024 |
| Trellis codes, inputs mixed | .0051 | .0014 |

In the layers the squared error is 24% (3 bits) and 36% (4 bits) smaller. In units of a group's mean square it is .0213 and .0060; no code of these sizes can go below .0156 and .0039 for normally
distributed numbers.

How far the states of the rounded model are from the original's, squared and relative, on test texts that no fit has seen:

| after layer | 0 | 1 | 2 | 10 | 20 | 30 | 40 | 51 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Third set, older codes, 11.49 GB in the end | .0029 | .0045 | .0084 | .0137 | .0216 | .0283 | .0313 | .0521 |
| Fourth set, trellis codes, 10.66 GB in the end | .0019 | .0028 | .0055 | .0108 | .0169 | .0233 | .0250 | .0454 |

The last map of the state before the output matrix, fitted by least squares on the calibration texts, takes 0.7 ± 0.1 off the distance on held-out texts (71.9 to 71.2; third set 84.4 to 83.6).


What was tried on the output matrix:

- **Scales**: one instead of four costs 2 to 8% more error, twice as many save 1%.
- **Survivors**: 32 instead of 16 save 3% with 3 bits and nothing worth the time with 4 bits.
- **A longer memory**, the symbols of two earlier weights instead of one: no gain with this number of survivors.
- **The second search**: 2% less error for `down`, half a percent elsewhere. The older sweeps of coordinate descent do not work here, because a changed symbol changes two weights.

## What rounding a matrix really costs

White noise in the weights says too little. One matrix at a time was rounded with the older codes, without the fits, in an otherwise exact model: KL x 1,000 on 6,630 held-out tokens, a third of them bare
text and the others chats.

| | 3 bits | 4 bits | 3 bits, as `sensitivity.txt` predicts it | a megabyte of fourth bits saves |
|---|---:|---:|---:|---:|
| `gate` and `up` of layer 26 / 42 / 48 | 1.58 / 2.64 / 1.30 | 0.49 / 0.91 / 0.41 | 0.37 / 0.58 / 0.31 | 0.031 / 0.050 / 0.025 |
| `down` of layer 26 | 0.98 | 0.33 | 0.48 | 0.037 |
| `down` of layers 42, 45, 48 and 51 together | 4.49 | 1.36 | 1.5 | 0.045 |
| `o` of layer 26 / of 42, 45, 48 and 51 together | 0.36 / 0.96 | 0.11 / 0.30 | 0.15 / 0.6 | 0.068 / 0.046 |
| `q`, `g` of layer 26 | 0.09, 0.07 | 0.035, 0.02 | 0.03, 0.02 | 0.015, 0.013 |

The fits do not repair such a matrix later. With `gate` and `up` of layer 26 in 3 bits, the fit of `down` in the same layer takes back 7% of the damage on texts that it has not seen, and the fits of
`o` and `down` in layers 27, 28 and 29 nothing. Their work is another one: they keep the sum of all small errors from growing.

Whole sets lose less than the sum of such single matrices. Layers 0 to 22 of the first set cost about what `sensitivity.txt` predicts and layers 23 to 51 twice as much (from the sets whose layers
were mixed, see below). So `convert.py` takes the ratios between the kinds of matrices from this table and the size from there: up to layer 17 the prediction as it is, from layer 27 on `gate` and
`up` 2.6 times, `k`, `v` and `g` 2, `o` 1.8, `down` 1.6 and `q` 1.2 times as much, and a ramp in between.

## The output matrix in two parts, and the last map

The output matrix is 5% of the bytes of a pass, and its errors go straight into the scores: with 4 bits it adds 1.6 to the KL divergence x 1,000, with 3 bits as a whole 12.
But an error e in the score of a word moves the distribution only by p (1 - p) e² / 2, p being the word's probability, and most of the 202,048 words are never probable. So
`tables.py order` sorts the words by what their errors cost on 16,384 calibration tokens, and `tables.py output` gives the first 49,216 of them 4 bits and the others 3.
That saves 0.13 GB, 0.7% of the time of a round, for 2.3 ± 0.3 more of the distance (bare text, with the older codes). The engine puts the words back in their places.

**The last map.** What the rounded layers leave wrong in the inputs of the output matrix is partly the same for all tokens. A linear map, again computed by ridge regression, takes
that part back. It costs nothing in the engine, because it goes into the output matrix before the rounding. For the second set it takes back 2.5 ± 0.3 of 132.2 on held-out texts.

## Run

It needs AMX, 14 GB of memory, 30 GB of disk, and reads the 60 GB of the original from Hugging Face, one layer at a time.

```
./build.sh
python convert.py texts.json.gz LAYERS --states STATES --price .0175     # 10 to 12 minutes a layer; the same words again go on after a stop
python tables.py order HEAD texts.json.gz STATES/original.0              # which words get 4 bits; without this step all do. original.0 or original.1: tables.py says which
python tables.py output HEAD LAYERS/final_moments.npy LAYERS/final_fit.npy
python drafter.py ...                                                    # the drafter, from the ones that Meta published: see its first lines
python assemble.py INT4-WEIGHTS OUT --layers LAYERS --head HEAD --drafter DRAFTER      # INT4-WEIGHTS: made by ../src/convert.py, for all that is not given
python pack.py cut OUT PIECES                                            # pieces below 500 MB, and `join` for the way back
```

Every layer reads the states before it and writes those after it into a second file, and says when it is complete, so that a run can be stopped at any time and loses one layer at most.

Nearly all of the time goes into products of 460,000 states with the matrices, and into second moments. Both work on 8-bit numbers with AMX (`kernels/products8.cpp`).
The products are off by 1e-4 of the output's square. The moments round every input to 255 levels between its extremes among 2,048 tokens, which adds 0.1% to their
diagonal, where the damping adds 4% or more; tokens go into them in groups of 64, and what does not fill a group is left out.

`texts.json.gz` is not in this repository, because it mixes public collections with licences of their own; the next section lists them. It has the calibration texts as token ids with their parts: `cal` counts, `dev` is held out, `deep` is held out after 32,768 tokens, `test` and `reply` are
texts of the tests and are only watched, `head` only runs along.

## The calibration texts

386 texts, 459,315 tokens, of which 400,233 count for calibration, most of them in the model's chat frame. English first, because the engine is
meant for code and creative writing in English.

| Part | Source |
|---|---|
| Replies that the model itself wrote (greedy and sampled): code, mathematics, explanations, letters, stories, ten languages | recorded with this engine; none of the 40 test tasks is among them |
| Creative writing, role play, planning, editing, advice, data analysis, reasoning | `smol-magpie-ultra` of [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) |
| Mathematics with formulas | `numina-cot-100k` of SmolTalk |
| Code: Python and other languages | `self-oss-instruct` of SmolTalk, [CodeFeedback](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction) |
| Stories by people | [WritingPrompts](https://huggingface.co/datasets/euclaise/writingprompts), another part than the one that the tests use |
| Documents of 8,000 tokens with a question; summaries, rewriting, system messages | `longalign`, `smol-summarize`, `smol-rewrite`, `systemchats-30k`, `openhermes-100k` of SmolTalk |
| Bare text, windows of rare words among them; one text of 34,268 tokens, put together from it and from chats | [WikiText](https://huggingface.co/datasets/Salesforce/wikitext), [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) in ten languages, the standard libraries of Python and C++ |

The first set had 137,000 tokens for calibration, with hardly any formulas and no documents inside the chat frame, and is worse than INT4 on just these. The second had 216,000. The third and the fourth have those,
the bare texts of the first again, and 126,000 more tokens, nearly all English: creative writing and stories (62,000), roles, advice, editing and planning (22,000), code (28,000), and mathematics,
data analysis and reasoning (8,000), from rows of the same public sets that had not been used. The texts that the tests use only run along, so that their distance can be watched; no choice depends on them.

## How much error feedback may trust its texts

This section and the next two were measured with the older codes. Error feedback uses the second moments of a limited number of tokens, and too little damping fits their accidents. The best damping, as a share of the mean of
the moments' diagonal, depends on the matrix: 0.1 for the matrices with 6,656 inputs, 0.04 for `o` with its 4,096 and 0.5 for `down` with its 19,968. The output
matrix wants 1.6 or more with 3 bits a weight, but with its 4 bits it hardly matters: on held-out texts 2.02, 1.98 and 2.09 (x 1e-4 of the output) with 0.02, 0.4
and 1.6, each after the descent. Afterwards coordinate descent went over all weights again, each time choosing the best level for a weight with all others in place.
Four sweeps got nearly all that eight get. Error in % of the output on held-out texts, 3 bits:

| | Layer 0 | Layer 1 | Layer 4 |
|---|---:|---:|---:|
| `q` | 0.064, descent 0.054 | 0.034, descent 0.028 | 0.182, descent 0.166 |
| `g` | 0.040, descent 0.034 | 0.037, descent 0.031 | 0.073, descent 0.066 |
| `v` | 0.064, descent 0.055 | 0.122, descent 0.105 | |
| `o` | 0.237, descent 0.215 | 0.414, descent 0.381 | 0.956, descent 0.881 |
| `gate` and `up` | 0.107, descent 0.095 | 0.127, descent 0.113 | 0.256, descent 0.237 |
| `down`, damping 0.05 | | | 2.092 (after 32,768 tokens: 2.855) |
| `down`, damping 0.5 | | | 1.953 (2.386), descent 1.831 (2.339) |

Did not help:

- **Made-up inputs for `down`**, because 216,000 tokens are few for 19,968 inputs: mixtures of two real tokens, put through `gate` and `up`, lower its error by 1.4%, real
  ones with noise added by nothing beyond what more damping gives.
- **Leaving out hidden units.** For a loss of 0.5% of the output, 16 neighbouring tokens together need 79%, 81% and 75% of the hidden units in layers 0, 1 and 4.
- **A shift for all tokens alike**, as a bias would make it: before layer 18 the mean difference between the states of the two models explains 0.1% of their squared
  distance on held-out texts.

## What the second set taught

After the 3-bit set of this directory, here the *first* one, a *second* 3-bit set was made on 23 December with 0.7 GB less, more texts, better damping and coordinate descent. On held-out texts each of its matrices is about as close to the original as the first
set's with fewer bits, and the whole model is **twice as far** from it (KL divergence x 1000, the same texts for all):

| | First 3-bit set, 12.95 GB | Second 3-bit set, 12.24 GB | Meta's INT4, 14.21 GB |
|---|---:|---:|---:|
| Bare text, 8,704 tokens | **57.3** | 121.9 | 67.8 |
| 14 replies | 43.4 | 86.1 | **40.5** |

Layers of the two sets can be mixed. The first set's layers 0 to 22 with the second's 23 to 51 give 120.5, the other way round 61.0. The first set's attention with the second's MLP gives 100.9,
the other way round 95.0.

The reason is one step that had been switched off to save a minute a layer: fitting `down` again. It takes back only 1 to 4% of the accumulated difference in a layer, which looked too little to
matter. But a layer adds only a few percent, too. With this step the difference stays level for many layers, without it, it grows from layer to layer:

| Squared distance of the states, % of the original's, on test prose | after layer 9 | 14 | 19 | 24 |
|---|---:|---:|---:|---:|
| First set, with the fit of `down` | 1.83 | 2.01 | 2.02 | 2.66 |
| Second set, without | 1.89 | 2.32 | 2.69 | 3.58 |

Most of a layer's error is not its own. The output of the MLP of layer 26, distance from the original in % (test prose):

| | First set | Second set |
|---|---:|---:|
| The original's matrices on the states as they arrive | 5.70 | 7.48 |
| `gate` and `up` fitted to these states, not rounded | 5.71 | 7.16 |
| ... and rounded | 6.26 | 7.94 |
| ... and `down` fitted (first set only) and rounded | 6.64 | 8.26 |

So a step must be judged by the states some layers later, on texts that no fit has seen. `convert.py` prints their distance after every layer, and the fit of `down` is on.

## A fit needs more text, not a cleverer formula

A fit is better for the texts it was made from than for others. `o` of layer 5, fitted to 274,000 tokens, takes back 5.8% of the difference in its own texts and 2.4% in others; half of the
tokens give 1.4 to 2.0%. Much of what it learns belongs to single words: 8.9% for words that the calibration texts have more than 255 times, 0.5% for words that they do not have. And because
every fit works on what the fits before have left, the errors of the calibration tokens end up 3 to 4 times smaller than those of other texts. In the first set the fit of `down` takes back 4.0%
of the difference on held-out text in layer 8 and 0.3 to 0.5% in layers 41 to 50.

`small_network.py` is a made-up network of 52 layers that does the same: the calibration tokens' errors stay level, those of other texts go on growing, and the fits fade. A way of fitting takes
two minutes there instead of a night. Squared distance of its test texts from the exact network, mean of layers 32 to 51 (the first two lines are from this script, the others from the form it had
before it was tidied up, which gives the same first two lines):

| Way | Test texts |
|---|---:|
| Plain ridge regression, as in `convert.py` | 0.0469 |
| **Twice the tokens** | **0.0389** |
| Other calibration texts after every 13 or every 5 layers | 0.0470, 0.0460 |
| Every fit times the factor that is best on held-out texts | 0.0475 |
| First a fit for what the layer has just added, then one for the rest; the same with three made-up inputs for every real one | 0.0473, no better by layer 14 |
| Old errors count 0.9, 0.7 or 0 times as much in every next layer | 0.0497, 0.0589, 0.0775 |
| Calibration errors made as large as those of held-out texts | 0.0508 |
| Every fit from three fourths of the texts, or from one half, in turn | 0.0510, 0.0557 |
| Calibration errors as if the fit had not seen this token | worse from layer 14 on (0.0360 against 0.0325 after layer 24) |
| Calibration errors from fits without the own fourth of the texts | they explode: what one part has too much, the fits for the others have too little |
| Ridge of `down` 0.3, 3 or 10 instead of 1 | 0.0451 against 0.0410 after layer 34; 0.0468; 0.0511 |
| Without the fit of `o` | 0.0467 against 0.0410 after layer 34 |

So the third and the fourth set have three times the first set's text and plain fits. For the rounding itself more text matters less: `down` of layer 5 has an error of 1.59% of its output on held-out texts
with the moments of 130,000 tokens and 1.53% with 274,000.

## State of these scripts, 25 December 2026

The set to use is the fourth; its results are in [results/runs](../../../results/runs/fourth-set-quality.md) and the README above. It was made with `convert.py` as it is here, about 12 minutes a layer on four
cores, with `--price .0175`, then `tables.py output` (9 minutes) and `assemble.py`. The drafter is the one of the first set, in the older 3-bit codes (`COARSE`): in trellis codes it guessed no
better (4.480 tokens a round against 4.487 at 1,285 places of recorded replies) and took 1.1 ms longer for a draft. `drafter.py` can make both. The first set was made by an earlier form of
`convert.py`, with other codes, less damping, without coordinate descent and with an earlier set of texts; the third with the scripts of commit 7d81dcb and the older codes (`kernels/levels.cpp`,
`pairs.cpp` and `refine.cpp`, which are not needed any more). `measure_original.py` was rewritten from the script that made the measurements and has not run in this form yet.
