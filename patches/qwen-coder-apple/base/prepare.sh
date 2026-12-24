#!/bin/bash
# Called inside an empty run directory by rerun.sh.
set -euo pipefail
if [[ -z "${LLAMA_DIR:-}" ]];then
    LLAMA_DIR="$PWD/runtime"
    mkdir "$LLAMA_DIR"
    curl -fLsS --retry 3 https://github.com/ggml-org/llama.cpp/releases/download/b13550/llama-b13550-bin-macos-arm64.tar.gz -o release.tgz
    echo '4c187006461715dba4b1e19cbafae12ceeb2da7ab8faaf776dfc65206a4aea91  release.tgz' | shasum -a 256 -c -
    tar -xzf release.tgz -C "$LLAMA_DIR" --strip-components 1
    for name in include/llama.h ggml/include/{ggml,ggml-cpp,ggml-alloc,ggml-backend,ggml-opt,ggml-cpu,gguf}.h;do
        curl -fsSL --retry 3 "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13550/$name" -o "$LLAMA_DIR/${name##*/}"
    done
fi
fetch_model() {
    local s=$1 rev=$2 hash=$3
    curl -fLsS --retry 3 "https://huggingface.co/Qwen/Qwen2.5-Coder-${s}B-Instruct-GGUF/resolve/$rev/qwen2.5-coder-${s}b-instruct-q4_k_m.gguf" -o "$s.gguf"
    echo "$hash  $s.gguf" | shasum -a256 -c -
}
fetch_model 0.5 ebb2015119c907b064c512bf053e945850b5875f 1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32
fetch_model 1.5 f86cb2c1fa58255f8052cc32aeede1b7482d4361 cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046
fetch_model 3 f74adce6aa16316c625447af059dbebe4983757c 724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7
