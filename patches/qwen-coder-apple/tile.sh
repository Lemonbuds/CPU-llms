#!/bin/bash
# Build the experimental backend separately. Keep the original installation untouched.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
s="$1/ggml"
l="$2"
mkdir -p tile
sed -e "/^struct ggml_backend_blas_context/i\\
#include \"tile.inc\"
" -e "/const size_t  desired_wsize/a\\
#include \"hook.inc\"
" "$s/src/ggml-blas/ggml-blas.cpp" >tile/blas.cpp
test "$(grep -c 'hook.inc' tile/blas.cpp)" = 1
clang++ -std=c++17 -O3 -mcpu=native -dynamiclib -fvisibility=hidden \
 -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_BLAS_USE_ACCELERATE \
 -DACCELERATE_LAPACK_ILP64 -DACCELERATE_NEW_LAPACK -DGGML_SCHED_MAX_COPIES=4 \
 -I"$s/src" -I"$s/include" -I"$here" -L"$l" -lggml-base -framework Accelerate \
 -install_name @rpath/libggml-blas.1.dylib -compatibility_version 1.0.0 -current_version 1.3.0 \
 tile/blas.cpp -o tile/libggml-blas.1.dylib
