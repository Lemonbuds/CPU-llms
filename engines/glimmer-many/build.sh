#!/bin/sh
# Builds serve_many, the model converter and the converter of saved contexts: ./build.sh [OUT]     (default ./bin)
# For --compact the engine reads grids.bin from the directory of the weights: copy engine/grids.bin there.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/bin}
FLAGS="-O3 -march=native -std=c++17 -pthread -I$HERE/engine"
mkdir -p "$OUT"
g++ $FLAGS -DFAR_HELP=1 -DONE_SCRATCH=1 "$HERE/serve_many.cpp" -o "$OUT/serve_many"
g++ $FLAGS -shared -fPIC "$HERE/engine/convert.cpp" -o "$OUT/libconvert.so"
g++ $FLAGS "$HERE/engine/long/renew_context.cpp" -o "$OUT/renew_context"
echo "built in $OUT"
