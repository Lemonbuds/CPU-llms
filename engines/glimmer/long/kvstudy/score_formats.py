#!/usr/bin/env python3
"""Whole-model effect of key/value formats: the same tokens scored after contexts that differ only in the old slots of the global layers (make_context.py).

  python score_formats.py --lib libglimmer.so --weights NO_DRAFTER_DIR --out DIR [--tokens tokens.npy --count 9600] [--qa run.json ...] CONTEXT...

--tokens: the text goes on after the context with the next --count tokens of this file (the document itself, for a context cut before its end).
--qa: recorded questions and replies (long/ask.py), each scored after the context: the reply's tokens are given, their log probabilities noted.
Writes DIR/<name of context>.npz with lp and top for every scored position (and where the replies begin). Compare with compare_scores.py."""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from glimmer import Glimmer

ap = argparse.ArgumentParser(); ap.add_argument("--lib", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tokens", default=""); ap.add_argument("--count", type=int, default=9600)
ap.add_argument("--qa", action="append", default=[]); ap.add_argument("--context", type=int, default=131072); ap.add_argument("--compact", type=int, default=0); ap.add_argument("contexts", nargs="+")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); g = Glimmer(a.lib, a.weights, a.context, back=0, compact=a.compact); print(g.plan(), flush=True)
qa = [r for f in a.qa for r in json.load(open(f))["runs"]]
for c in a.contexts:
    name = os.path.basename(c.rstrip("/")); f = os.path.join(a.out, name + ".npz")
    if os.path.exists(f): continue
    t0 = time.time(); g.load(c); n = g.n; lp, top, part = [], [], []
    if a.tokens:
        t = np.load(a.tokens); assert t[:n].tolist() == g.tokens; l, b = g.score_more(t[n:n + a.count + 1]); lp.append(l); top.append(b[:, 0]); part.append(np.zeros(len(l), np.int32))
    for i, r in enumerate(qa):
        g.load(c, ring_only=True); l, b = g.score_more(r["ids"] + r["tokens"]); k = len(r["ids"]) - 1; lp.append(l[k:]); top.append(b[k:, 0]); part.append(np.full(len(l) - k, i + 1, np.int32))
    lp, top, part = np.concatenate(lp), np.concatenate(top), np.concatenate(part); np.savez(f, lp=lp, top=top, part=part)
    print(f"{name}: {len(lp)} positions after {n} tokens in {time.time() - t0:.0f} s; mean log probability {lp.mean():.4f}", flush=True)
