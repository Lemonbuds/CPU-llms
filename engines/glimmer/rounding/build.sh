#!/bin/bash
# The kernels of the rounding as shared libraries beside the scripts. They need AMX (int8 and BF16) and AVX-512 with VBMI.
set -e
cd "$(dirname "$0")"
F="-O3 -march=native -std=c++17 -shared -fPIC"
for k in products products8 pairs levels refine; do g++ $F kernels/$k.cpp -o lib$k.so -lpthread & done
g++ $F ../src/convert.cpp -o libconvert.so -lpthread &
wait
