#!/bin/sh
# Use a local CPU-only llama.cpp b13550 build with Arm dot product + I8MM.
set -eu
cd "$(dirname "$0")"
: "${LLAMA_SRC:?set LLAMA_SRC to the absolute path of llama.cpp b13550}"
: "${LLAMA_LIB:?set LLAMA_LIB to the absolute library directory}"
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
export DYLD_LIBRARY_PATH="$LLAMA_LIB${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
for test in verify q4check; do
  clang++ -std=c++17 -O2 -mcpu=native+dotprod+i8mm+nosve+nosme \
    -I"$LLAMA_SRC/ggml/include" -I"$LLAMA_SRC/ggml/src" \
    "compiler/$test.cpp" -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" \
    -lggml-cpu -lggml-base -o "$d/$test"
done
clang++ -std=c++17 -O2 -mcpu=native+dotprod+i8mm+nosve+nosme \
  -I"$LLAMA_SRC/ggml/include" -I"$LLAMA_SRC/ggml/src" \
  -fsyntax-only -x c++ - <<'CPP'
#include "layout/layout.h"
#include "vocab.h"
#include "compiler/choices.h"
CPP
"$d/verify"
python3 - "$d" <<'PY'
from pathlib import Path
import random, struct, sys
d = Path(sys.argv[1])
rng = random.Random(401)
blocks = b''.join(struct.pack('<ee', 0.015625, 0.03125) +
                  bytes(rng.randrange(256) for _ in range(140))
                  for _ in range(128 * 26))
(d/'q4.bin').write_bytes(blocks)
PY
(cd "$d" && echo "fixture q4.bin 6656 128 0 127" | ./q4check > checks.csv)
awk -F, 'NR>1 {n+=$7; bad+=$8} END {print "Q4_K comparisons",n,"differences",bad; exit (NR!=41 || bad!=0)}' "$d/checks.csv"
