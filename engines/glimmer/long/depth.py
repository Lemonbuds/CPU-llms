#!/usr/bin/env python3
"""How well is the same stretch of text predicted after more and more of the context that stands before it? One engine setting per call.

  python depth.py --lib libglimmer.so --weights DIR --tokens prefix.npy --at 124800 --depths 2048,8192,16384 --out depth.npz [--exact] [--compact 0|1]
                  [--count 2500] [--context 32768] [--head 0] [--full scores.npz]

--head N: every context starts with the first N tokens of the file (the frame of the chat) instead of the bare start token; text inside a user
message is predicted differently from bare text, so only contexts with the same frame can be compared. --full: scores of the whole file from
prefill.py --score, shown for the same tokens.
--exact uses the reference attention (BF16 cache, the old arithmetic); --compact 1 forces the INT8 cache of the global layers, 0 the BF16 one.
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from glimmer import Glimmer
ap = argparse.ArgumentParser()
for n in ("lib", "weights", "tokens", "out"): ap.add_argument("--" + n, required=True)
ap.add_argument("--at", type=int, required=True); ap.add_argument("--depths", default="2048,8192,16384"); ap.add_argument("--count", type=int, default=2500)
ap.add_argument("--context", type=int, default=32768); ap.add_argument("--exact", action="store_true"); ap.add_argument("--compact", type=int, default=-1); ap.add_argument("--head", type=int, default=0); ap.add_argument("--full", default=""); ap.add_argument("--levels", default="")
a = ap.parse_args(); t = np.load(a.tokens); n = a.at; text = t[n - 1:n + a.count]; out = {}
g = Glimmer(a.lib, a.weights, a.context, back=0, compact=a.compact); print(g.plan(), flush=True)
if a.exact: g.exact(True)
if a.levels: g.c.gx_levels(*[int(x) for x in a.levels.split(",")])     # a measurement: INT8 cache on coarser grids, keys,values (7 = 4 bits, 15 = 5, 31 = 6)
for d in [int(x) for x in a.depths.split(",")]:
    g.rewind(0); t0 = time.time(); g.prefill((t[:a.head].tolist() if a.head else [200000]) + t[n - 1 - d:n - 1].tolist(), drafter=False); t1 = time.time(); lp, top = g.score_more(text)
    out[f"lp{d}"] = lp; out[f"top{d}"] = top[:, 0]; np.savez(a.out, tokens=text, **out)
    print(f"{d:7d} tokens before: perplexity {np.exp(-lp.mean()):.3f}, best token right {(top[:, 0] == text[1:]).mean():.1%}; read in {t1 - t0:.0f} s, scored in {time.time() - t1:.0f} s", flush=True)
if a.full:
    z = np.load(a.full); lp = z["lp"][n - 1:n - 1 + a.count]; print(f"{n - 1:7d} tokens before (everything): perplexity {np.exp(-lp.mean()):.3f}, best token right {(z['top'][n - 1:n - 1 + a.count] == text[1:]).mean():.1%}")
