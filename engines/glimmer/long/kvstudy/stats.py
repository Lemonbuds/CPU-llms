#!/usr/bin/env python3
"""What the keys, values and attention of the global layers look like, from the recordings of read_dump.py.

  python stats.py KV Q CONTEXT [--layers 0,6,12] [--out stats.json]

Per layer and key/value head: size of the numbers by dimension against the largest one (what a fixed grid pays for), how much that size changes along the
text, how alike neighbouring positions are, the entropy of the 8-bit codes, and how the attention weights of real queries spread over the old positions."""
import argparse, json, sys
import numpy as np
from kvlib import *

ap = argparse.ArgumentParser(); ap.add_argument("kv"); ap.add_argument("q"); ap.add_argument("context"); ap.add_argument("--layers", default=""); ap.add_argument("--out", default=""); ap.add_argument("--passes", type=int, default=6)
a = ap.parse_args(); d = Dump(a.kv, a.context); layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(d.layers))
recs = records(a.q, {4 * l + 3 for l in layers}); out = {}


def entropy(codes):
    """Zero-order entropy in bits of int8 codes [n][HD], one table per dimension."""
    h = 0.0
    for j in range(codes.shape[1]):
        c = np.bincount(codes[:, j].astype(np.int16) + 128, minlength=256).astype(np.float64); p = c[c > 0] / c.sum(); h -= (p * np.log2(p)).sum()
    return h / codes.shape[1]


for l in layers:
    for h in range(2):
        K = d.keys(l, h) - d.mean[l, h]; V = d.values(l, h); n = len(K); r = {}
        for name, x, g in (("k", K, d.grid_k[l, h]), ("v", V, d.grid_v[l, h])):
            rms = np.sqrt((x ** 2).mean(0)); top = np.abs(x).max(0); step = 1 / g
            blocks = np.sqrt((x[:n // 512 * 512].reshape(-1, 512, HD) ** 2).mean(1)) / rms            # [block][dim]
            lag = ((x[1:] * x[:-1]).mean(0) - x[1:].mean(0) * x[:-1].mean(0)) / x.var(0)
            c8 = np.rint(x * g).clip(-127, 127).astype(np.int8)
            rng = {B: float(np.mean((x[:n // B * B].reshape(-1, B, HD).max(1) - x[:n // B * B].reshape(-1, B, HD).min(1)) / (2 * top))) for B in (32, 64, 512)}
            r[name] = dict(rms=float(np.sqrt((x ** 2).mean())), top_over_rms=[float(np.median(top / rms)), float((top / rms).max())], step_over_rms=float(np.median(step / rms)),
                           error_8bit=float(np.sqrt(((c8 / g - x) ** 2).mean() / (x ** 2).mean())), block_rms=[float(np.percentile(blocks, p)) for p in (1, 10, 50, 90, 99, 100)],
                           lag1=float(np.median(lag)), block_range=rng, entropy8=entropy(c8), kurtosis=float(np.median((x ** 4).mean(0) / (x ** 2).mean(0) ** 2)))
        # attention of real queries
        mine = [x for x in recs if x["layer"] == 4 * l + 3 and x["head"] == h and x["border"] >= 4096]; borders = sorted({x["border"] for x in mine}); pick = borders[::max(1, len(borders) // a.passes)][-a.passes:]
        if not mine: print("  no recorded queries (a reading pass leaves out the attention of the last layer)"); continue
        A = dict(share=[], neff=[], over64=[], over256=[], over1024=[], mass64=[], mass256=[], mass1024=[], near2k=[], near8k=[], near32k=[], border=[])
        for b in pick:
            q = np.concatenate([x["q"] for x in mine if x["border"] == b]); nt = np.concatenate([x["near_total"] for x in mine if x["border"] == b])
            s = (K[:b] @ q.T) * np.float32(SCORE); w = np.exp2(s); z = w.sum(0, dtype=np.float64); p = w / (z + nt)[None, :].astype(np.float32)      # share of all attention
            A["share"] += (z / (z + nt)).tolist(); A["neff"] += (z ** 2 / (w.astype(np.float64) ** 2).sum(0)).tolist(); A["border"] += [b] * len(z)
            for t in (64, 256, 1024): m = p > 1 / t; A["over%d" % t] += m.sum(0).tolist(); A["mass%d" % t] += (p * m).sum(0, dtype=np.float64).tolist()
            for name, back in (("near2k", 2048), ("near8k", 8192), ("near32k", 32768)): A[name] += (w[max(0, b - back):].sum(0, dtype=np.float64) / z).tolist()
        r["attention"] = {k: [float(np.percentile(v, p)) for p in (10, 50, 90)] + [float(np.mean(v))] for k, v in A.items() if k != "border"}; r["queries"] = len(A["share"])
        out["%d.%d" % (l, h)] = r
        print(f"layer {4 * l + 3} head {h}: keys top/rms {r['k']['top_over_rms'][0]:.1f} (max {r['k']['top_over_rms'][1]:.1f}), 8-bit error {r['k']['error_8bit']:.2%}, entropy {r['k']['entropy8']:.2f} bits, block rms 10/50/90/100% {r['k']['block_rms'][1]:.2f} {r['k']['block_rms'][2]:.2f} {r['k']['block_rms'][3]:.2f} {r['k']['block_rms'][5]:.2f}, lag1 {r['k']['lag1']:.2f}, range32/64/512 {r['k']['block_range'][32]:.2f} {r['k']['block_range'][64]:.2f} {r['k']['block_range'][512]:.2f}, kurt {r['k']['kurtosis']:.1f}")
        print(f"                 values top/rms {r['v']['top_over_rms'][0]:.1f} (max {r['v']['top_over_rms'][1]:.1f}), 8-bit error {r['v']['error_8bit']:.2%}, entropy {r['v']['entropy8']:.2f} bits, block rms 10/50/90/100% {r['v']['block_rms'][1]:.2f} {r['v']['block_rms'][2]:.2f} {r['v']['block_rms'][3]:.2f} {r['v']['block_rms'][5]:.2f}, lag1 {r['v']['lag1']:.2f}, range32/64/512 {r['v']['block_range'][32]:.2f} {r['v']['block_range'][64]:.2f} {r['v']['block_range'][512]:.2f}, kurt {r['v']['kurtosis']:.1f}")
        at = r["attention"]
        print(f"                 attention ({r['queries']} queries; 10%, median, 90%, mean): share of old slots {at['share'][0]:.2f} {at['share'][1]:.2f} {at['share'][2]:.2f}; effective slots {at['neff'][0]:.0f} {at['neff'][1]:.0f} {at['neff'][2]:.0f}; slots above 1/64 {at['over64'][1]:.0f} {at['over64'][2]:.0f} with mass {at['mass64'][3]:.2f}; above 1/256 {at['over256'][1]:.0f} {at['over256'][2]:.0f} mass {at['mass256'][3]:.2f}; above 1/1024 {at['over1024'][1]:.0f} {at['over1024'][2]:.0f} mass {at['mass1024'][3]:.2f}; mass in last 2K/8K/32K {at['near2k'][3]:.2f} {at['near8k'][3]:.2f} {at['near32k'][3]:.2f}", flush=True)
if a.out: json.dump(out, open(a.out, "w"), indent=1)
