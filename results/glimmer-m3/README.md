# Glimmer on an Apple M3 with 16 GiB

**25 December 2026** · CPU only · Muse Glimmer 1.5 30B · llama.cpp b13550

We measured two different generations of CPU code. The earlier engine completed a 32K test with three sets of weights. The newer compiler and Hebrew vocabulary filter have only component and frozen-state tests. The rates below belong to the earlier engine.

## One request at a time with 32K tokens

Each of eight configurations ran two retrieval requests, one coding request and one writing request. Changing an early quantity had to change the sum of three distant facts. All eight passed both retrieval cases, finished without a cutoff and passed 413 hidden inputs for **one** coding problem. Two blinded model reviewers scored deduplicated writing responses. The six AtomicChat configurations scored 5/6, and both Unsloth configurations scored 6/6. One AtomicChat response requested 14 extra boxes when the fallback plan needed 94. The three 7.95 GB responses used a code wrapper despite the raw-code instruction.

| Weights | Earlier CPU path | IQ2 optimization | With mixed head | Change from earlier to IQ2 |
|---|---:|---:|---:|---:|
| Unsloth UD, 10.74 GB | 1.524 | 1.495 | — | −1.9% |
| AtomicChat U7950, 7.95 GB | 0.925 | 1.166 | 1.073 | +26.1% |
| AtomicChat U9800, 9.80 GB | 0.905 | 1.021 | 1.006 | +12.9% |

Rates count committed tokens per second after first emission, including reasoning, drafting and verification. Divide the combined post-first token count by combined decode seconds for code and writing. The fastest row, UD on the earlier path, produced **0.317 visible tokens/s** including prefix restoration and time to first token. Building that prefix from scratch costs extra.

The earlier path already used FastKV and Accelerate. The IQ2 path adds multi-position kernels and block repairs. Within each weight file, all four input and output sequence hashes matched between these paths. The mixed path also changed the output weights, promoting about 10% of rows to Q5_K by calibration probability. The two AtomicChat files include weight edits as well as different quantization. A comparison across files cannot isolate a quantization effect.

Four CPU threads ran one greedy sequence, low reasoning, DFlash-2 Q4_K_M and a 768-token output budget. Templated inputs were 32,925 tokens for retrieval, 33,012 for code and 33,007 for writing. The window was 33,792. Code and writing resumed a 32,768-token prefix. Retrieval runs differ in cold versus restored processing. Background work, power source and swap varied. These are individual draws. Small timing differences may be noise.

[Eight configurations](m3_32k.csv) · [32 requests](requests.csv) · [Checkpoint names and hashes](models.json)

## What changed in the newer compiler?

A worker processing 128 rows in strips of 16 can pack its input once instead of eight times. On held-out slices, that change won **39 of 40** comparisons by shape, a median speed ratio of **1.120×**. The compiler chooses among exact schedules by format, input dimension and width. Across the same 40 cells, its median ratio was 1.202× including nine fallbacks scored as ties. Reordering arithmetic on its own showed little benefit.

| Component | Reference | Median ratio | Faster cells |
|---|---|---:|---:|
| Mixed projections, first set | Previous dispatcher | 1.090× | 4/6 |
| Mixed projections, different layers | Previous dispatcher | 1.194× | 5/6 |
| Q4_K | Native two-row path | 2.679× | 20/20 |
| Same Q4_K | Ready-packed 8×8 | 1.142× | 14/20 |
| Expanded layout 40 | Compiled path | 1.215× | 46/55 |
| Three-bit layout 41 | Compiled path | 1.010× | 9/15 |
| Same-size layout 42 | Compiled path | 0.927× | 3/15 |

At width four, Q4_K lost all five comparisons with the ready-packed kernel. The expanded IQ3_S head tile grew from 366,080 to 459,264 bytes for 128 rows. Keeping both takes 825,344 bytes. A fixed cached tile gave 0.993× versus the compiler in the repeated mixed test. Reloading weights at the same address requires checking the contents before reuse.

A single worker ran the component tests under severe contention. Load averages sometimes exceeded 200 on eight cores. Tests used cropped real matrices and a mix of captured and synthetic activations. Each ratio divides reference time by candidate time. Each matrix cell receives equal weight after taking the median of paired trials. These tests exclude disk streaming and the whole transformer. Do not combine the ratios into a model speedup.

[Component results](m3_components.csv) · [Compiler and Arm sources](../../patches/glimmer-apple/cpu-next/)

## What a vocabulary cutoff missed in Hebrew

The draft filter keeps the first 32,768 IDs, every 16-row group already present in the committed history, and IDs 200,000–202,047. The target always uses all 202,048 rows. In the first diagnostic, the filter retained the leading candidate at 24/24 English positions, 24/24 Python positions and only **12/24 Hebrew positions**. We therefore protected 750 groups that contain 776 IDs matching a Hebrew byte rule in this tokenizer.

We checked eight other positions per context length, drawn from the **same documents**. Each position contributes its 16 highest-scoring candidates. Repeated IDs count again.

| Archived inputs | Plain top-16 retained | Protected top-16 retained |
|---|---:|---:|
| 32K | 89/128 | 128/128 |
| 128K | 85/128 | 128/128 |
| 138K | 75/128 | 128/128 |
| Total | 249/384 | 384/384 |

The protected mask kept an average of 62,469 rows, skipping 69.08%. The check used frozen **target** hidden states. It cannot establish live draft recall, acceptance, generated Hebrew quality or preservation on new documents. The observed failure concerns this cutoff. It does not identify the training-language mix as the cause.

In a separate timing experiment, the compiler plus protected filter was 2.271× faster at the median across 72 paired trials on six 128-row windows per phase. It won 64/72. We used synthetic Q8_K inputs and real head weights for draft and target. Only the draft skips rows. Timing excludes initial mask construction, input conversion, top-k selection, acceptance, rollback and the rest of the model.

[Initial diagnostic](shortlists.csv) · [Hebrew coverage](m3_hebrew.csv) · [Position counts](coverage_by_position.csv) · [Tokenizer-specific groups](guard.json)

## Recheck the numbers

From the repository root run `python3 -B results/glimmer-m3/verify.py` with Python 3.9 or later. It regenerates compiler decisions from calibration timings, checks the generated schedule, recomputes paired ratios and mask coverage, checks output hashes and recomputes application rates. It cannot regrade the original answers or replay a model from these files. The release excludes prompts, generated text, model states and weights.

- In [requests.csv](requests.csv), a/b are paired retrieval, input counts include the template and reused counts a restored prefix. Times are seconds. Memory is MiB. System swap is shared. Disk counters and logical streamed GB are distinct. In [m3_32k.csv](m3_32k.csv), retention applies only to those two retrieval cases, strict is the code format flag and blind is the mean writing score out of six.
- [Calibration](compiler-cal.csv) and [held-out](compiler-held.csv) calls use microseconds. The [Q4_K trials](q4.csv) compare method 7 with 0 (two-row) and 8 (prepared). The [first](graphs.csv) and [repeat](repeat.csv) graph trials use nanoseconds. Modes 1, 2 and 4 mean previous, compiled and compiled with a cached tile. Bundles check more outputs than rows times positions.
- [Head trials](head.csv) pair compiler/resident/trim settings 000 and 101 within the same input, widths and trial. For the Hebrew table, disjoint means different positions in the same documents. The full vocabulary is the control.

**Open validation.** The new compiler, layouts and draft filtering remain unverified for end-to-end inference at 32K, 128K and 138K. Test full vocabulary first, then change only draft filtering. Keep matched prompts, checkpoint, decoding and budget, and measure acceptance, task quality, swap and elapsed time on a quiet host. The earlier [long-context study](../../docs/apple-llama-cpp.md) used different paths.
