#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
l=$1
"${PYTHON:-python3}" "$src/modify.py"
clang++ -std=c++17 -O3 -mcpu=native -Wno-deprecated-declarations "$src/run.cc" -iquote . -iquote "$l" -L"$l" -Wl,-rpath,"$l" -lllama -lggml -lggml-base -lggml-cpu -framework Accelerate -o run
