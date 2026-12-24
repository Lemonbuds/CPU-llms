#!/bin/bash
# For Apple silicon. Build in a new directory without changing any installed libraries.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PYTHON=${PYTHON:-python3}
test "$(uname -m)" = arm64
export CMAKE=${CMAKE:-cmake}
"$CMAKE" --version | head -1
work=$(mktemp -d "${TMPDIR:-/tmp}/qdecode.XXXXXXXX")
echo "Output in $work"
cd "$work"
if [[ -z "${LLAMA_DIR:-}" ]]; then
    sed '/^fetch_model()/,$d' "$here/base/prepare.sh" >runtime.sh
    bash runtime.sh
    export LLAMA_DIR="$work/runtime"
fi
if [[ -z "${MODEL:-}" ]];then
    sed -n '/^fetch_model() {/,/^}/p;/^fetch_model 3 /p' "$here/base/prepare.sh" >model.sh
    bash -e model.sh
else
    ln -s "$MODEL" 3.gguf
fi
echo '724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7  3.gguf' | shasum -a256 -c -
if [[ -z "${TARBALL:-}" ]];then
    TARBALL="$work/b13550.tar.gz"
    curl -fsSL --retry 3 https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13550 -o "$TARBALL"
fi
bash "$here/native.sh" "$TARBALL"
bash "$here/build.sh" "$LLAMA_DIR"
bash "$here/tile.sh" "$work/source" "$LLAMA_DIR"
bash "$here/dots.sh"
bash "$here/test.sh" "$LLAMA_DIR"
clang++ -std=c++17 -O3 "$here/weights.cc" -iquote "$LLAMA_DIR" -L"$LLAMA_DIR" -Wl,-rpath,"$LLAMA_DIR" -lggml-base -o weights
./weights 3.gguf | diff -u "$here/results/weights.csv" -
mkdir results
cp "$here/results/design.json" results/
echo "Ready in $work"
