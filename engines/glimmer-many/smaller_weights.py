#!/usr/bin/env python3
"""The attention matrices of the target (q, gate and o of every layer) in the smaller of the engine's two lossless codes.

engine/convert.py writes these 156 matrices as PACKED (4.10 bits a weight), which is faster to use, and all others as
TABLED (3.93 bits). Both hold Meta's INT4 values exactly. When a run has to read matrices from the disk in every pass because the keys and
values of a long context leave too little memory, bytes cost more than cycles: 14 MB less in memory is one matrix less to read per pass.
This writes the same 156 matrices as TABLED into a second file and an index that takes them from there and everything else from the
directory of the first conversion, in the order of a pass (the engine reads streamed matrices in the order of the index).

  python3 smaller_weights.py --engine DIR_WITH_convert.py_checkpoint.py --lib libconvert.so --from CONVERTED_DIR --out NEW_DIR

NEW_DIR gets attention.bin, index.txt and links to the other files of CONVERTED_DIR. Reads the published checkpoint from Hugging Face
through the engine's own checkpoint.py and encodes with its own encoder (libconvert.so), both unchanged.
"""
import argparse, ctypes, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
for n in ("engine", "lib", "from", "out"): ap.add_argument("--" + n, required=True)
ap.add_argument("--revision", default="main"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--no-drafter", action="store_true", help="leave the drafter's matrices out of the index")
a = ap.parse_args(); src = getattr(a, "from"); os.makedirs(a.out, exist_ok=True); t0 = time.time()
sys.path.insert(0, a.engine)
from checkpoint import TARGET, Checkpoint                                          # the engine's reader of the published files

PACKED, TABLED = 0, 1; PRE = "model.language_model."; NAMES = {"q": "self_attn.q_proj", "g": "self_attn.gate_proj", "o": "self_attn.o_proj"}


class M(ctypes.Structure): _fields_ = [("p", ctypes.c_void_p), ("s", ctypes.c_void_p), ("o", ctypes.c_void_p)]
size = ctypes.c_size_t; lib = ctypes.CDLL(a.lib); lib.encode.restype = size
lib.encode.argtypes = [ctypes.POINTER(M), ctypes.c_int, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, size] + [ctypes.POINTER(size)] * 3
buf = np.empty(64 << 20, np.uint8); ck = Checkpoint(TARGET, a.revision); out = open(os.path.join(a.out, "attention.bin"), "wb"); total = {PACKED: 0, TABLED: 0}; before = 0

lines, current = [], None
for line in open(os.path.join(src, "index.txt")):
    p = line.split()
    if not p: continue
    if p[0] == "file": current = p[1]; continue
    if p[0] in ("layers", "vec"): lines.append((None, line.strip())); continue
    if a.no_drafter and p[1].startswith("D."): continue
    kind = p[1].rsplit(".", 1)[-1] if p[1][0] == "L" else ""
    if kind not in NAMES: lines.append((current, line.strip())); continue
    m = [np.ascontiguousarray(x) for x in ck.int4(f"{PRE}layers.{p[1][1:].split('.')[0]}.{NAMES[kind]}")]; N, K = m[0].shape[0], m[0].shape[1] * 2
    assert (N, K) == (int(p[3]), int(p[4])), p[1]
    c = (M * 1)(M(*[x.ctypes.data for x in m])); places = [size(), size(), size()]; code = TABLED
    n = lib.encode(c, 1, N, K, code, a.threads, buf.ctypes.data, buf.nbytes, *map(ctypes.byref, places))
    if n == 0: code = PACKED; n = lib.encode(c, 1, N, K, code, a.threads, buf.ctypes.data, buf.nbytes, *map(ctypes.byref, places))      # too many rare symbols in one place
    assert n > 0, p[1]
    lines.append(("attention.bin", " ".join(map(str, [p[0], p[1], code, N, K, out.tell(), n] + [x.value for x in places]))))
    out.write(buf[:n]); out.write(bytes(-n % 4096)); total[code] += n; before += int(p[6])
    if kind == "o" and int(p[1][1:].split(".")[0]) % 13 == 12: print(f"{time.time() - t0:5.0f}s {p[1]}: {sum(total.values()) / 1e9:.3f} GB written, {before / 1e9:.3f} GB before", flush=True)
out.close()
with open(os.path.join(a.out, "index.txt"), "w") as f:
    current = None
    for name, line in lines:
        if name is not None and name != current: f.write(f"file {name}\n"); current = name
        f.write(line + "\n")
for name in sorted({n for n, _ in lines if n and n != "attention.bin"} | {"embed.bin", "small.bin", "books.bin", "grids.bin"}):
    if os.path.exists(os.path.join(src, name)) and not os.path.lexists(os.path.join(a.out, name)): os.symlink(os.path.realpath(os.path.join(src, name)), os.path.join(a.out, name))
print(f"bytes of the attention matrices: {before} before, {sum(total.values())} now ({total[TABLED]} TABLED, {total[PACKED]} PACKED)")
