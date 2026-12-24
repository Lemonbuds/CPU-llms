#!/usr/bin/env python3
"""Does the model use a context of 125,000 tokens? The same stretch of text is scored twice: after the whole saved context, and after only the last
tokens of it. If the long context is intact and used, the text is predicted better with it.

  python context_benefit.py --lib libglimmer.so --weights DIR --dir CONTEXT_AT_124800 --tokens prefix.npy --out benefit.npz [--count 2500] [--short 2048]
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from glimmer import Glimmer
ap = argparse.ArgumentParser()
for n in ("lib", "weights", "dir", "tokens", "out"): ap.add_argument("--" + n, required=True)
ap.add_argument("--count", type=int, default=2500); ap.add_argument("--short", type=int, default=2048); ap.add_argument("--context", type=int, default=131072)
a = ap.parse_args(); t = np.load(a.tokens); g = Glimmer(a.lib, a.weights, a.context, back=0); print(g.plan(), flush=True)
g.load(a.dir); n = g.n; assert g.tokens == t[:n].tolist(); text = t[n - 1:n + a.count]      # the first of them is the last token of the context: fed again it would be twice there
t0 = time.time(); g.rewind(n - 1); long_lp, long_top = g.score_more(text); s1 = time.time() - t0
g.rewind(0); g.prefill([200000] + t[n - 1 - a.short:n - 1].tolist(), drafter=False); t0 = time.time(); short_lp, short_top = g.score_more(text); s2 = time.time() - t0
np.savez(a.out, long=long_lp, short=short_lp, long_top=long_top[:, 0], short_top=short_top[:, 0], tokens=text)
hit = lambda top: (top[:, 0] == text[1:]).mean()
print(f"{len(long_lp)} tokens after {n - 1} tokens of context: perplexity {np.exp(-long_lp.mean()):.3f}, best token right {hit(long_top):.1%}, {len(long_lp) / s1:.1f} tokens/s")
print(f"the same tokens after {a.short} tokens of context: perplexity {np.exp(-short_lp.mean()):.3f}, best token right {hit(short_top):.1%}, {len(short_lp) / s2:.1f} tokens/s")
