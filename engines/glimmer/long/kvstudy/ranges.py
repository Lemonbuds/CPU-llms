"""How many bits the numbers of a saved 8-bit context need when every unit of 64 slots says for itself how wide its numbers are: for every unit and group of
four dimensions (a packed row of far.h) the largest difference between two of its numbers in one dimension. Nothing is lost up to 8 bits; a cap below that
rounds the wide groups only.

    python3 ranges.py KV CONTEXT [--layers 0,3,6,9,12]
"""
import argparse, sys
import numpy as np
from kvlib import *

ap = argparse.ArgumentParser(); ap.add_argument("kv"); ap.add_argument("context"); ap.add_argument("--layers", default="0,1,2,3,4,5,6,7,8,9,10,11,12"); ap.add_argument("--n", type=int, default=0); a = ap.parse_args()
d = Dump(a.kv, a.context); n = a.n or d.n; rows = []
print("bits a number with tables (least number and step a dimension and unit, width a group): by cap. In brackets: share of groups cut by the cap and the root mean square of the error they get, in grid units.")
tot = {}
for l in (int(x) for x in a.layers.split(",")):
    for h in range(2):
        out = []
        for name, x in zip("kv", d.codes(l, h, n)):
            y = x.reshape(-1, SLOTS, HD).astype(np.int16); r = (y.max(1) - y.min(1)); g = r.reshape(len(r), HD // 4, 4).max(2)              # [unit][group]
            need = np.maximum(np.ceil(np.log2(g + 1)), 0); line = "L%-2d %s%d: range of a dimension in a unit: median %3d, 90%% %3d, 99%% %3d, most %3d; bits needed: " % (l, name, h, np.median(r), np.percentile(r, 90), np.percentile(r, 99), r.max())
            line += " ".join("%d:%2.0f%%" % (b, 100 * (need == b).mean()) for b in range(2, 9))
            for cap in (8, 7, 6, 5, 4):
                for base in (4, 3, 2):
                    w = np.clip(need, base, cap); bits = w.mean() + (8 + 8 + 2) / SLOTS; cut = need > cap
                    step = np.where(r.reshape(len(r), HD // 4, 4) > 2 ** cap - 1, np.ceil(r.reshape(len(r), HD // 4, 4) * 16 / (2 ** cap - 1)) / 16, 0); err = np.sqrt((step ** 2 / 12).mean())
                    tot.setdefault((name, cap, base), []).append((bits, cut.mean(), err))
            out.append(line)
        print("\n".join(out)); sys.stdout.flush()
print("\nmean over heads:")
for name in "kv":
    for cap in (8, 7, 6, 5, 4):
        print("  %s cap %d:" % (name, cap), "; ".join("least width %d: %.2f bits" % (base, np.mean([x[0] for x in tot[(name, cap, base)]])) for base in (4, 3, 2)), " [cut %.1f%% of groups, error %.3f grid units against 0.289 of the 8-bit rounding itself]" % (100 * np.mean([x[1] for x in tot[(name, cap, 4)]]), np.sqrt(np.mean([x[2] ** 2 for x in tot[(name, cap, 4)]]))))
