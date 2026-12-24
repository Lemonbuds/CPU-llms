# What did not work

Kept so that nobody has to try it again unchanged. Numbers are for Glimmer on the 4-core server unless a line names another model. The engines' own notes have more: [Glimmer](../engines/glimmer/README.md#what-did-not-help), [ternary](../engines/ternary/README.md#did-not-help), [rounding](../engines/glimmer/rounding/README.md), [cache](../engines/glimmer/long/kvstudy/README.md).

| Idea | What happened |
|---|---|
| **Doing less work a token** | |
| Leaving out a layer's feed-forward part | The cheapest one costs 9 times the quality that rounding pays for the same time |
| Leaving out hidden units, chosen afresh in every pass by an oracle | 1.8 times the price of rounding at 10%, much worse beyond; prose suffers most |
| Using the draft of the round before again | Half as many right words as a fresh one |
| A certified output matrix with 16 positions in a pass | Exact, but no faster: the rows need the union of their candidates. It pays with one position, as in BitNet |
| **Fewer bytes** | |
| Codes a little smaller than 4 bits, entropy coding | Unpacking costs more than the reading it saves |
| 3 bits for the whole output matrix | KL × 1000 rises by 12; 4 bits cost 1.6 |
| A second 3-bit set of 12.24 GB | Twice as far from the original, because one fitting step had been switched off |
| Keys and values in 4 to 6 bits, one user | 3.5 to 6% slower and a small loss |
| **More tokens a pass** | |
| Trees of 31 or 63 guesses | 9 and 15% more tokens, but passes 1.2 to 1.6 times as long |
| Other published drafters, mixtures of them, other acceptance rules | At most 2% |
| A draw that prefers guessed words, at a measured price in exactness | Its accounting was wrong together with guesses that know the random numbers (found by an outside review). Done right it is about 2% faster than the exact draw |
| A small language model as a second opinion | Guesses better only where a tree rarely gets to |
| Training the drafter for English | 2% on unseen prose. Given up: this project does not train, and no engine or weight set here uses that drafter |
| Learned guesses for BitNet on an M3 | Fewer passes, but slower than no guesses |
| Two networks that guess for Qwen 3.8 | Slower than the model's own guessing head alone |
| **Memory and threads** | |
| 58 orders of reading memory, large pages, weights kept in the shared cache | One core never gets more than about 17 GB/s |
| Sleeping instead of spinning at barriers | From 10% slower to 20% faster beside another program; stages without barriers gain 50% |
| **Large models on small machines** | |
| Muse Spark Open, 816 billion weights, from the disk | 9 GB of experts are read for every token: at best 14 to 16 seconds a token here |
| The same with experts chosen for code only, in three values | Close in its probabilities, but in five coding tasks only one gave usable code |

## Withdrawn

Some early claims of this project did not survive its own audits and are not repeated here: speed-ups counted on parts of a computation and quoted for a whole model, and matrices "proved" exact on random instead of real states. The rule since then: a speed counts when a whole model writes
text for minutes, and quality is measured against the original model.
