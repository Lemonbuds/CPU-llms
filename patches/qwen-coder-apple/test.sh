#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
l=$1
clang++ -std=c++17 -O3 -mcpu=native "$src/test.cc" -iquote "$l" -L"$l" -Wl,-rpath,"$l" -lggml-cpu -lggml-base -o test_dots
DYLD_LIBRARY_PATH="$PWD/combo" ./test_dots
