#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=source/ggml/src/ggml-cpu/arch/arm
cp "$here/dots.inc" "$dir/"
"${PYTHON:-python3}" - "$dir/quants.c" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1]);s=p.read_text()
assert 'dots.inc' not in s
for b,flag in [(4,1),(6,2)]:
    i=s.index(f'void ggml_vec_dot_q{b}_K_q8_K(')
    j=s.index('{',i)+1
    s=s[:i]+('#include "dots.inc"\n' if b==4 else '')+s[i:j]+f'''
    if(nrc==1 && (q_modes&{flag})){{
        *s=qdot{b}(n,vx,vy);
        return;
    }}''' +s[j:]
p.write_text(s)
PY
"${CMAKE:-cmake}" --build cpu --target ggml-cpu --parallel 3
mkdir combo
cp -L cpu/bin/libggml-cpu.1.dylib tile/libggml-blas.1.dylib combo/
