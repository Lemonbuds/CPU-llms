#!/usr/bin/env python3
"""Log probabilities and best tokens of a text, for comparing engines and modes.

  python score_text.py --lib libglimmer.so --weights DIR --tokens text.npy --count 6000 --context 8192 --out a.npz [--exact] [--back 0] [--old]

--old: the library is the engine before the long context (no gx_open2). --exact: the reference arithmetic at any length.
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
ap = argparse.ArgumentParser()
for n in ("lib", "weights", "tokens", "out"): ap.add_argument("--" + n, required=True)
ap.add_argument("--count", type=int, default=6000); ap.add_argument("--start", type=int, default=0); ap.add_argument("--context", type=int, default=8192); ap.add_argument("--back", type=int, default=2048)
ap.add_argument("--exact", action="store_true"); ap.add_argument("--old", action="store_true"); ap.add_argument("--compact", type=int, default=-1)
a = ap.parse_args(); t = np.load(a.tokens)[a.start:a.start + a.count]
if a.old:
    import glimmer_old as G; g = G.Glimmer(a.lib, a.weights, a.context)
else:
    import glimmer as G; g = G.Glimmer(a.lib, a.weights, a.context, back=a.back, compact=a.compact); g.exact(a.exact)
print(g.plan(), flush=True); t0 = time.time(); lp, top = g.score(t); s = time.time() - t0
np.savez(a.out, logp=lp, top=top, tokens=t); print(f"{len(t)} tokens in {s:.0f} s, perplexity {np.exp(-lp.mean()):.4f}, long calls {0 if a.old else g.c.gx_long_calls(g.e)}")
