# Kernels for 2 and 3-bit Glimmer files in llama.cpp on Apple processors

Sources for llama.cpp b13550, to be built into its CPU library. They are here for reading and reuse: the scripts that patched and linked a private copy are not included, and we have not built them again from this directory.

The [CPU Next experiments](cpu-next/) add a schedule selector, Arm kernels, numerical checks and a draft vocabulary mask. See the [measurements](../../results/glimmer-m3/) for the distinction between component timings and 32K model runs.

| Directory | What | Measured on an M3, parts only |
|---|---|---|
| `kernel/` | Products with IQ2_S, IQ2_XXS, IQ3_S and IQ3_XXS weights that unpack once for all positions of a pass. `glimmer.cpp` is the first version, which `kernel.cpp` includes | 2.7 times with 3 positions, 1.1 with 1, 1.0 with 16; same bits |
| `fastkv/` | Attention that reads a slab of keys and values once for up to 16 queries. `fastkv.inc` goes in front of `ggml_compute_forward_flash_attn_ext_f16` in `ops.cpp`, which first asks `fastkv::dispatch(params, dst)`; `glimmer_fastkv_mode(1)` switches it on | 2.73 times at 141,312 tokens and 12 positions; same bits |
| `accelerate/` | Reading a text with `cblas_sgemm`: whole numbers below 2²⁴, so that single precision is exact | 1.65 to 2.58 times at 256 positions, 0.97 for IQ2_XXS; same bits |

The csv files hold the raw times. `check.cpp` in each directory compares with the original kernels. [What whole models gained](../../docs/apple-llama-cpp.md).
