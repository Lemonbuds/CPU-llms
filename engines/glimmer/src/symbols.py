#!/usr/bin/env python3
"""The table of frequent symbols in symbols.inc, counted over a sample of the model's matrices.   python symbols.py --lib libconvert.so > symbols.inc"""
import argparse, ctypes, sys
import numpy as np
from checkpoint import DRAFT, TARGET, Checkpoint

ap = argparse.ArgumentParser(); ap.add_argument("--lib", required=True); a = ap.parse_args()
class M(ctypes.Structure): _fields_ = [("p", ctypes.c_void_p), ("s", ctypes.c_void_p), ("o", ctypes.c_void_p)]
lib = ctypes.CDLL(a.lib); lib.count.restype = None; lib.count.argtypes = [ctypes.POINTER(M), ctypes.c_int, ctypes.c_long, ctypes.c_long, ctypes.c_long, ctypes.c_void_p]
h = np.zeros(256, np.int64); t, d = Checkpoint(TARGET), Checkpoint(DRAFT); p = "model.language_model.layers.%d."
ATTENTION = ["self_attn.%s_proj" % k for k in ("q", "gate", "k", "v", "o")]; FEED = ["mlp.%s_proj" % k for k in ("gate", "up", "down")]
names = [(t, [p % l + n]) for l in (3, 16, 29, 42) for n in ATTENTION] + [(t, [p % l + n for n in g]) for l in (3, 16, 29, 42) for g in (FEED[:2], FEED[2:])] + [(t, ["lm_head"]), (d, ["fc"])]
names += [(d, ["layers.%d.%s" % (l, n)]) for l in (1, 3) for n in ATTENTION if "gate" not in n] + [(d, ["layers.%d.%s" % (l, n) for n in g]) for l in (1, 3) for g in (FEED[:2], FEED[2:])]
for c, group in names:
    m = [[np.ascontiguousarray(x) for x in c.int4(n)] for n in group]; s = (M * len(m))(*[M(*[x.ctypes.data for x in y]) for y in m])
    lib.count(s, len(m), m[0][0].shape[0], m[0][0].shape[1] * 2, 9, h.ctypes.data)
order = np.argsort(-h, kind="stable"); q = h[order] / h.sum(); print("the 116 most frequent symbols cover %.4f; entropy of a symbol %.3f bits" % (q[:116].sum(), -(q[q > 0] * np.log2(q[q > 0])).sum()), file=sys.stderr)
s = [int(x) for x in order[:116]] + [0] * 12; print(",\n".join("    " + ", ".join("%3d" % x for x in s[i:i + 16]) for i in range(0, 128, 16)))
