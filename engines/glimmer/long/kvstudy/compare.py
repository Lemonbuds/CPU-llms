#!/usr/bin/env python3
"""Formats for old keys and values against exact attention, on recorded keys, values and real queries of a long document.

  python compare.py KV Q CONTEXT --layers 0,3,6,9,12 --out results.json [--passes 8] [--set NAME]

For every format: bits per number, relative error of keys and of values, and for the queries of some passes (256 each, deepest first) the relative error of
the attention output (root mean square, median, 99th percentile), the mean and spread of the error of the log of the total weight, against attention over
the BF16 numbers. `c0` is the saved context's own 8-bit units computed in float, `engine` what far.h itself returned in the run."""
import argparse, json, sys, time
import numpy as np
from kvlib import *
import codecs_ as C

ap = argparse.ArgumentParser(); ap.add_argument("kv"); ap.add_argument("q"); ap.add_argument("context"); ap.add_argument("--layers", default="0,3,6,9,12"); ap.add_argument("--out", default=""); ap.add_argument("--passes", type=int, default=8); ap.add_argument("--set", default="main"); ap.add_argument("--min-border", type=int, default=30000)
a = ap.parse_args(); d = Dump(a.kv, a.context); layers = [int(x) for x in a.layers.split(",")]; recs = records(a.q, {4 * l + 3 for l in layers})

S = {}
S["main"] = [("fixed8", lambda k, v: (C.fixed(k, 8), C.fixed(v, 8, 1.5))), ("fixed7", lambda k, v: (C.fixed(k, 7), C.fixed(v, 7, 1.5))), ("fixed6", lambda k, v: (C.fixed(k, 6), C.fixed(v, 6, 1.5))), ("fixed5", lambda k, v: (C.fixed(k, 5), C.fixed(v, 5, 1.5))), ("fixed4", lambda k, v: (C.fixed(k, 4), C.fixed(v, 4, 1.5))),
             ("rms4x6", lambda k, v: (C.fixed_rms(k, 6, 4), C.fixed_rms(v, 6, 4))), ("rms5x6", lambda k, v: (C.fixed_rms(k, 6, 5), C.fixed_rms(v, 6, 5))), ("rms4x5", lambda k, v: (C.fixed_rms(k, 5, 4), C.fixed_rms(v, 5, 4))),
             ("time32x4", lambda k, v: (C.block(k, 4, 32), C.block(v, 4, 32))), ("time64x4", lambda k, v: (C.block(k, 4, 64), C.block(v, 4, 64))), ("time512x4", lambda k, v: (C.block(k, 4, 512), C.block(v, 4, 512))),
             ("time32x5", lambda k, v: (C.block(k, 5, 32), C.block(v, 5, 32))), ("time64x5", lambda k, v: (C.block(k, 5, 64), C.block(v, 5, 64))), ("time64x6", lambda k, v: (C.block(k, 6, 64), C.block(v, 6, 64))), ("time512x6", lambda k, v: (C.block(k, 6, 512), C.block(v, 6, 512))),
             ("token32x4", lambda k, v: (C.token(k, 4, 32, "minrange"), C.token(v, 4, 32, "minrange"))), ("vector4", lambda k, v: (C.token(k, 4), C.token(v, 4))), ("vector6", lambda k, v: (C.token(k, 6), C.token(v, 6))), ("vector8", lambda k, v: (C.token(k, 8), C.token(v, 8))),
             ("kivi4", lambda k, v: (C.block(k, 4, 32), C.token(v, 4, 32, "minrange"))),
             ("shift64x6", lambda k, v: (C.shift(k, 6, 64), C.shift(v, 6, 64))), ("shift64x5", lambda k, v: (C.shift(k, 5, 64), C.shift(v, 5, 64))), ("shiftd64x5", lambda k, v: (C.shift(k, 5, 64, per_dim=True), C.shift(v, 5, 64, per_dim=True))), ("shiftd64x4", lambda k, v: (C.shift(k, 4, 64, per_dim=True), C.shift(v, 4, 64, per_dim=True))),
             ("unit4", lambda k, v: (C.unit(k, 4, GK), C.unit(v, 4, GV))), ("unit5", lambda k, v: (C.unit(k, 5, GK), C.unit(v, 5, GV))), ("unit6", lambda k, v: (C.unit(k, 6, GK), C.unit(v, 6, GV))),
             ("unit5/4", lambda k, v: (C.unit(k, 5, GK), C.unit(v, 4, GV))), ("unit4/5", lambda k, v: (C.unit(k, 4, GK), C.unit(v, 5, GV))), ("unit6/4", lambda k, v: (C.unit(k, 6, GK), C.unit(v, 4, GV))), ("unit4/6", lambda k, v: (C.unit(k, 4, GK), C.unit(v, 6, GV))),
             ("lloyd4", lambda k, v: (C.lloyd(k, 4), C.lloyd(v, 4))), ("lloyd5", lambda k, v: (C.lloyd(k, 5), C.lloyd(v, 5))), ("lloyd6", lambda k, v: (C.lloyd(k, 6), C.lloyd(v, 6))),
             ("k:time32x4", lambda k, v: (C.block(k, 4, 32), C.keep(v))), ("v:time32x4", lambda k, v: (C.keep(k), C.block(v, 4, 32))), ("k:fixed4", lambda k, v: (C.fixed(k, 4), C.keep(v))), ("v:fixed4", lambda k, v: (C.keep(k), C.fixed(v, 4, 1.5)))]
formats = S[a.set]; res = {}; t0 = time.time()


def measure(kc, v, q, nt, ns, borders, y, zt, var=None):
    """Attention with the given keys and values for queries with their own borders; against the exact output y and total zt. var: [HD] mean squared error of
    the keys by dimension."""
    out = np.empty_like(y); tot = np.empty_like(zt); kept = {}
    for b in sorted(set(borders)):
        m = borders == b; N, Z = attend(kc[:b], v[:b], q[m]); kept[b] = (N, Z); out[m] = (N + ns[m]) / (Z + nt[m])[:, None]; tot[m] = Z + nt[m]
    rel = np.linalg.norm(out - y, axis=1) / np.linalg.norm(y, axis=1); dl = np.log(tot / zt)
    r = dict(rms=float(np.sqrt((rel ** 2).mean())), median=float(np.median(rel)), p99=float(np.percentile(rel, 99)), mass_mean=float(dl.mean()), mass_rms=float(np.sqrt((dl ** 2).mean())))
    if var is not None:                                                             # the same with the old slots' weights divided by what the rounding of the keys adds to them on average
        f = np.exp(-0.5 * (q.astype(np.float64) ** 2 @ var) / HD); out2 = np.empty_like(y); tot2 = np.empty_like(zt)
        for b in sorted(set(borders)):
            m = borders == b; N, Z = kept[b]; out2[m] = (N * f[m][:, None] + ns[m]) / (Z * f[m] + nt[m])[:, None]; tot2[m] = Z * f[m] + nt[m]
        rel2 = np.linalg.norm(out2 - y, axis=1) / np.linalg.norm(y, axis=1); dl2 = np.log(tot2 / zt); r.update(rms_c=float(np.sqrt((rel2 ** 2).mean())), mass_mean_c=float(dl2.mean()), mass_rms_c=float(np.sqrt((dl2 ** 2).mean())))
    return r, rel


for l in layers:
    for h in range(2):
        K = d.keys(l, h) - d.mean[l, h]; V = d.values(l, h); GK, GV = d.grid_k[l, h], d.grid_v[l, h]; mine = [x for x in recs if x["layer"] == 4 * l + 3 and x["head"] == h and x["border"] >= a.min_border]
        if not mine: print(f"layer {4 * l + 3} head {h}: no recorded queries (a reading pass leaves out the attention of the last layer)"); continue
        bs = sorted({x["border"] for x in mine}); half = max(1, a.passes // 2); pick = sorted(set(bs[-half:] + bs[::max(1, len(bs) // half)][:half])); use = [x for x in mine if x["border"] in pick]
        q = np.concatenate([x["q"] for x in use]); ns = np.concatenate([x["near"] for x in use]).astype(np.float64); nt = np.concatenate([x["near_total"] for x in use]).astype(np.float64); eng = np.concatenate([x["out"] for x in use]); borders = np.concatenate([[x["border"]] * len(x["q"]) for x in use])
        y = np.empty((len(q), HD)); zt = np.empty(len(q))
        for b in pick: m = borders == b; N, Z = attend(K[:b], V[:b], q[m]); y[m] = (N + ns[m]) / (Z + nt[m])[:, None]; zt[m] = Z + nt[m]
        r = res["%d.%d" % (l, h)] = {}; rel = np.linalg.norm(eng - y, axis=1) / np.linalg.norm(y, axis=1); r["engine"] = dict(rms=float(np.sqrt((rel ** 2).mean())), median=float(np.median(rel)), p99=float(np.percentile(rel, 99)))
        k8, v8 = d.units(l, h); r["c0"], _ = measure(k8, v8, q, nt, ns, borders, y, zt, ((k8 - K[:len(k8)]).astype(np.float64) ** 2).mean(0)); n8 = len(k8); r["c0"].update(bits_k=8, bits_v=8, err_k=float(np.sqrt(((k8 - K[:n8]) ** 2).mean() / (K ** 2).mean())), err_v=float(np.sqrt(((v8 - V[:n8]) ** 2).mean() / (V ** 2).mean())))
        for name, f in formats:
            (kq, bk), (vq, bv) = f(K, V); m, _ = measure(kq, vq, q, nt, ns, borders, y, zt, ((kq - K).astype(np.float64) ** 2).mean(0)); m.update(bits_k=bk, bits_v=bv, err_k=float(np.sqrt(((kq - K) ** 2).mean() / (K ** 2).mean())), err_v=float(np.sqrt(((vq - V) ** 2).mean() / (V ** 2).mean()))); r[name] = m
        print(f"layer {4 * l + 3} head {h}: {len(q)} queries at {pick}; engine {r['engine']['rms']:.4f}; " + "; ".join(f"{n} {x['rms']:.4f}" for n, x in r.items() if n != "engine"), f"[{time.time() - t0:.0f} s]", flush=True)
        if a.out: json.dump(res, open(a.out, "w"), indent=1)
names = ["engine", "c0"] + [n for n, _ in formats]; print("\nall heads, root mean square over heads of the per-head numbers:")
print(f"{'format':12s} {'bits k':>6s} {'bits v':>6s} {'err k':>7s} {'err v':>7s} {'out rms':>8s} {'median':>8s} {'p99':>8s} {'mass':>8s} {'mass rms':>8s}  worst head            with the mass correction: out rms, mass, mass rms")
for n in names:
    x = [r[n] for r in res.values()]; g = lambda key: float(np.sqrt(np.mean([y.get(key, 0) ** 2 for y in x]))); w = max(res, key=lambda k: res[k][n]["rms"])
    print(f"{n:12s} {x[0].get('bits_k', 8):6.2f} {x[0].get('bits_v', 8):6.2f} {g('err_k'):7.4f} {g('err_v'):7.4f} {g('rms'):8.4f} {g('median'):8.4f} {g('p99'):8.4f} {np.mean([y.get('mass_mean', 0) for y in x]):+8.4f} {g('mass_rms'):8.4f}  {w} {res[w][n]['rms']:.4f}   corrected: {g('rms_c'):.4f} {np.mean([y.get('mass_mean_c', 0) for y in x]):+.4f} {g('mass_rms_c'):.4f}")
