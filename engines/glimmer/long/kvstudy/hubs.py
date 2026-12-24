#!/usr/bin/env python3
"""Do the same old slots get the large attention weights again and again? If so, a few slots could keep more bits than the rest.

  python hubs.py KV Q CONTEXT [--layers 0,6,12]

For every recorded pass in the order of the text (16 positions, 256 queries a head): the old slots whose weight is above 1/64, 1/256 or 1/1024 of a query's
total, how much of that weight lies on slots that (a) had such a weight in an earlier recorded pass, (b) are among the newest `--recent` old slots, and how
many slots (a) are. Only one position in 96 is recorded, so (a) is a lower bound of what a running count of every position would find."""
import argparse, sys
import numpy as np
from kvlib import *

ap = argparse.ArgumentParser(); ap.add_argument("kv"); ap.add_argument("q"); ap.add_argument("context"); ap.add_argument("--layers", default="0,3,6,9,12"); ap.add_argument("--recent", type=int, default=4096); ap.add_argument("--from-border", type=int, default=60000)
a = ap.parse_args(); d = Dump(a.kv, a.context); layers = [int(x) for x in a.layers.split(",")]; recs = records(a.q, {4 * l + 3 for l in layers}); T = (64, 256, 1024)
for l in layers:
    for h in range(2):
        K = d.keys(l, h) - d.mean[l, h]; mine = [x for x in recs if x["layer"] == 4 * l + 3 and x["head"] == h and x["border"] >= 2048]; borders = sorted({x["border"] for x in mine})
        if not mine: continue
        seen = {t: np.zeros(len(K), bool) for t in T}; tot = {t: [0.0, 0.0, 0.0, 0.0, 0.0] for t in T}       # weight above the threshold; of it on seen, recent, either; queries
        for b in borders:
            q = np.concatenate([x["q"] for x in mine if x["border"] == b]); nt = np.concatenate([x["near_total"] for x in mine if x["border"] == b])
            w = np.exp2((K[:b] @ q.T) * np.float32(SCORE)); p = w / (w.sum(0, dtype=np.float64) + nt).astype(np.float32)[None, :]; rec = np.zeros(b, bool); rec[max(0, b - a.recent):] = True
            for t in T:
                m = p > 1 / t; pm = (p * m).sum(1, dtype=np.float64)                     # per slot, over the queries
                if b >= a.from_border: x = tot[t]; x[0] += pm.sum(); x[1] += pm[seen[t][:b]].sum(); x[2] += pm[rec].sum(); x[3] += pm[seen[t][:b] | rec].sum(); x[4] += q.shape[0]
                seen[t][:b] |= m.any(1)
        print(f"layer {4 * l + 3} head {h}: " + "; ".join(f"above 1/{t}: weight {tot[t][0] / tot[t][4]:.3f} a query, on seen slots {tot[t][1] / max(tot[t][0], 1e-30):.0%}, on the newest {a.recent} {tot[t][2] / max(tot[t][0], 1e-30):.0%}, either {tot[t][3] / max(tot[t][0], 1e-30):.0%}, seen slots {seen[t].mean():.2%} of all" for t in T), flush=True)
