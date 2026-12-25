#!/usr/bin/env python3
"""Read a long prompt once and keep the context on disk. A run that was interrupted goes on from the last save.

  python prefill.py --lib libglimmer.so --weights DIR --tokens prefix.npy --dir CONTEXT [--context 131072] [--every 9600] [--spare-gb 0]
                    [--score] [--keep 9600,38400,...] [--compact 2] [--sample 0]

--spare-gb: memory left unused (for other programs). Prints the speed of every stretch between two saves.
--score: also note how well every token was predicted from all that stands before it (CONTEXT/scores.npz, and the perplexity of every stretch): a
check of the long context at every depth. --keep: copies of the context at these positions (multiples of --every), as CONTEXT.<position>.
--sample 1024: the attention looks at a sample of the text in so many draws once there are 16384 tokens (src/sample.h). Behind 131,072 tokens a pass is 5% shorter
with AMX and 17% on an M1 Max. 0: at all of it. The saved context has the same form either way.
"""
import argparse, os, shutil, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from glimmer import Glimmer, free_memory, RESERVE
ap = argparse.ArgumentParser()
for n in ("lib", "weights", "tokens", "dir"): ap.add_argument("--" + n, required=True)
ap.add_argument("--context", type=int, default=131072); ap.add_argument("--every", type=int, default=9600); ap.add_argument("--spare-gb", type=float, default=0); ap.add_argument("--exact", action="store_true"); ap.add_argument("--sample", type=int, default=0); ap.add_argument("--back", type=int, default=0); ap.add_argument("--score", action="store_true"); ap.add_argument("--keep", default=""); ap.add_argument("--compact", type=int, default=-1)
a = ap.parse_args(); t = np.load(a.tokens).tolist()
g = Glimmer(a.lib, a.weights, a.context, room=int(free_memory() - RESERVE - a.spare_gb * 2 ** 30), back=a.back, compact=a.compact)
g.exact(a.exact)
if a.sample and not a.exact: g.sample(a.sample)
print(g.plan(), flush=True)
if os.path.exists(os.path.join(a.dir, "state.bin")):
    g.load(a.dir); print("continuing from", g.n, flush=True); assert g.tokens == t[:g.n]
state = dict(saved=g.n, mark=g.n, time=time.time()); start = time.time(); first = g.n; g.clock()


def on_pass(n):
    if n - state["saved"] >= a.every or n == len(t):
        now = time.time(); c = g.clock(); s = sum(c.values()) - c["waiting for the disk (part of barrier)"]
        print(f"{n:7d} positions, {(n - state['mark']) / (now - state['time']):6.1f} tokens/s since the last save; attention {c['attention'] / s:.0%} of the pass time", flush=True)
        g.save(a.dir, state["saved"]); state.update(saved=n, mark=n, time=time.time())


g.tokens = t[:g.n]
if a.score:
    keep = [int(x) for x in a.keep.split(",") if x]; f = os.path.join(a.dir, "scores.npz"); os.makedirs(a.dir, exist_ok=True)
    lp, top = (lambda z: (z["lp"][:g.n], z["top"][:g.n]))(np.load(f)) if g.n else (np.zeros(0), np.zeros(0, np.int32))      # lp[i]: token i + 1
    end = len(t) - 2048 - 2 * 96                                                   # the rest is read with the drafter, as a prompt is
    while g.n < end:
        n = g.n; stop = min(n + a.every, end); t0 = time.time(); l, b = g.score_more(t[n:stop + 1]); g.tokens = t[:stop]; lp = np.concatenate([lp, l]); top = np.concatenate([top, b[:, 0]])
        print(f"{stop:7d} positions, {(stop - n) / (time.time() - t0):6.1f} tokens/s; this stretch: perplexity {np.exp(-l.mean()):.3f}, best token right {(b[:, 0] == np.array(t[n + 1:stop + 1])).mean():.1%}", flush=True)
        np.savez(f, lp=lp, top=top); g.save(a.dir, n); state.update(saved=stop, mark=stop, time=time.time())
        if stop in keep: shutil.copytree(a.dir, f"{a.dir.rstrip('/')}.{stop}", dirs_exist_ok=True)
g.prefill(t[g.n:], on_pass=on_pass)
print(f"{len(t) - first} tokens in {time.time() - start:.0f} s")
