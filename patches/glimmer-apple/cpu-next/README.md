# M3 projection experiments

[Measurements and limitations](../../../results/glimmer-m3/) · [Earlier Apple kernels](../)

This source subset includes the schedule selector, Arm IQ and Q4_K kernels, reversible layout experiments, a serial draft vocabulary mask and correctness tests. It omits the private engine wrapper. The kernels are research components for llama.cpp b13550. They do not change a stock installation.

## Replay the compiler

From the repository root, run `python3 -B results/glimmer-m3/verify.py`. The plan uses training timings only. It requires at least a 1.05× median speed ratio and 65% paired wins, then prefers a simpler schedule within 2% of the best. Unknown shapes select the previous path. To inspect a generated plan in a new directory, run

```sh
d=$(mktemp -d)
cp results/glimmer-m3/compiler-cal.csv "$d/trials.csv"
python3 patches/glimmer-apple/cpu-next/compiler/plan.py "$d" "$d/generated"
diff patches/glimmer-apple/cpu-next/compiler/choices.h "$d/generated/choices.h"
```

## Verify numerical behavior on Apple M3

Use a CPU build with Arm dot product and I8MM, shared libraries and the original two-row Q4_K implementation. No model download is needed.

```sh
git clone --depth 1 --branch b13550 https://github.com/ggml-org/llama.cpp.git llama-b13550
export LLAMA_SRC="$PWD/llama-b13550"
export LLAMA_LIB="$LLAMA_SRC/build/bin"
cmake -S "$LLAMA_SRC" -B "$LLAMA_SRC/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_METAL=OFF -DGGML_NATIVE=ON
cmake --build "$LLAMA_SRC/build" --target ggml-cpu -j 4
sh patches/glimmer-apple/cpu-next/check.sh
```

The checks use generated inputs, compare 118,800 IQ and 16,000 Q4_K outputs against the CPU reference and test rejected layouts. Only the IQ and Q4_K kernels receive numerical checks from this command. It also syntax-checks the layout and mask headers.

For integration, reset each worker's panel and Q4_K state at the start of each matrix operation. Retain the original path for unsupported strides, widths or CPUs. Only use Q4_K with native two-row operands. Never reuse a pointer as proof that weights are unchanged. A streaming backend can overwrite an existing buffer.

The vocabulary mask has global state for one serial sequence. Initialize it with committed IDs plus one representative per protected group from the matching tokenizer, append only committed IDs, and change masks between synchronous graphs. Gate the filter on the draft phase only. Use full target scoring. The mask changes proposal scores, so measure acceptance separately.
