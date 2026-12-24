#!/usr/bin/env python3
"""Read a long prompt with an engine built with -DFAR_DUMP and keep, beside the context, what a study of key/value formats needs:

  KV file   the BF16 keys and values of every slot of the 13 global layers, written when 512 slots leave the BF16 ring for 8 bits
            [step of 512 slots][layer 0..12][head 0..1][unit of 64 slots 0..7]{keys uint16 [128][64], values uint16 [64][128]}   (6.8 MB a step)
  Q file    for one pass in every --every: the queries of its first 16 positions, what the newest slots gave them, and the kernel's result
            records of int32[8] {layer, head, side, n_ctx, border, w, i0, n} then float32 q[n][128], near[n][129] (sum of values, then total), out[n][128], total[n]

  python read_dump.py --lib libglimmer_dump.so --weights DIR --tokens tokens.npy --dir CONTEXT --kv kv.bin --q q.bin [--every 16] [--save 9600] [--limit N]

A run that was interrupted goes on from the last save; the KV file is cut back to that point."""
import argparse, ctypes, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from glimmer import Glimmer

STEP_BYTES = 13 * 2 * 8 * 2 * 8192 * 2
ap = argparse.ArgumentParser()
for n in ("lib", "weights", "tokens", "dir", "kv", "q"): ap.add_argument("--" + n, required=True)
ap.add_argument("--context", type=int, default=131072); ap.add_argument("--every", type=int, default=16); ap.add_argument("--save", type=int, default=9600); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args(); t = np.load(a.tokens).tolist(); t = t[:a.limit] if a.limit else t
g = Glimmer(a.lib, a.weights, a.context, back=0); print(g.plan(), flush=True)
g.c.gx_dump.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]; g.c.gx_dump_on.argtypes = [ctypes.c_void_p, ctypes.c_int]
if os.path.exists(os.path.join(a.dir, "state.bin")):
    g.load(a.dir); print("continuing from", g.n, flush=True); assert g.tokens == t[:g.n]
    with open(a.kv, "r+b") as f: f.truncate(g.n // 512 * STEP_BYTES)
elif os.path.exists(a.kv): os.remove(a.kv)
g.c.gx_dump(g.e, a.kv.encode(), a.q.encode()); state = dict(saved=g.n, mark=g.n, time=time.time()); start = time.time(); first = g.n; g.clock()


def on_pass(n):
    g.c.gx_dump_on(g.e, int(n // 96 % a.every == 0))
    if n - state["saved"] >= a.save or n == len(t):
        now = time.time(); c = g.clock(); s = sum(c.values()) - c["waiting for the disk (part of barrier)"]
        print(f"{n:7d} positions, {(n - state['mark']) / (now - state['time']):6.1f} tokens/s since the last save; attention {c['attention'] / s:.0%} of the pass time; " + ", ".join(f"{k} {v / s:.0%}" for k, v in c.items() if v / s > 0.03), flush=True)
        g.save(a.dir, state["saved"]); state.update(saved=n, mark=n, time=time.time())


g.tokens = t[:g.n]; g.c.gx_dump_on(g.e, 1); g.prefill(t[g.n:], on_pass=on_pass); g.c.gx_dump(g.e, None, None)
print(f"{len(t) - first} tokens in {time.time() - start:.0f} s")
