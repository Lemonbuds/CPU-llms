#!/usr/bin/env python3
"""A saved 8-bit context in a packed format, without reading the text again.

  python convert_context.py --lib libglimmer_dump.so --weights DIR --context SAVED --kv kv.bin --compact 55 --out DIR

The engine (built with -DFAR_DUMP) is opened with the packed format and gets the old slots from the recording of their BF16 keys and values (read_dump.py),
through its own age(): the units are those that it would have made while reading. The rings and counters come from the saved context."""
import argparse, ctypes, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from glimmer import Glimmer

ap = argparse.ArgumentParser()
for n in ("lib", "weights", "context", "kv", "out"): ap.add_argument("--" + n, required=True)
ap.add_argument("--compact", type=int, required=True); ap.add_argument("--cap", type=int, default=131072); a = ap.parse_args()
g = Glimmer(a.lib, a.weights, a.cap, back=0, compact=a.compact); print(g.plan(), flush=True)
g.c.gx_convert.restype = ctypes.c_int; g.c.gx_convert.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]; t0 = time.time()
if not g.c.gx_convert(g.e, a.context.encode(), a.kv.encode()): sys.exit("the context does not fit this engine, or the recording is too short")
g.tokens = np.load(os.path.join(a.context, "tokens.npy")).tolist(); assert g.n == len(g.tokens); g.save(a.out)
print(f"{g.n} tokens in format {a.compact}: {time.time() - t0:.0f} s; global.bin {os.path.getsize(os.path.join(a.out, 'global.bin')) / 1e6:.0f} MB")
