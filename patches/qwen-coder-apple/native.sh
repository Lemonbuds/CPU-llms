#!/bin/bash
# b13550 CPU backend compiled for the local ARM CPU, independent of the rest of the binary release.
set -euo pipefail
cm=${CMAKE:-cmake}
test "$(uname -m)" = arm64
test c4a93f7b43cf8cc24971dd6f6463c0c2906288efe7f7c09697bca67f922e5f98 = "$(shasum -a256 "$1" | cut -c1-64)"
mkdir source
tar -xzf "$1" -C source --strip-components=1
"$cm" -S source -B cpu -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON -DGGML_OPENMP=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_CCACHE=OFF
"$cm" --build cpu --target ggml-cpu --parallel 4
mkdir native
cp -L cpu/bin/libggml-cpu.1.dylib native/
