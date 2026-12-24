#!/usr/bin/env python3
"""Decisions and time of the certified head on real states, against the dense BF16 product of the same rows.

  python check_head.py --weights model.safetensors --tensor lm_head.weight --states forced.npz --s 512 --g 16 --k 128 --planes 7,6,13 --count 64

states.py and states_glimmer.py write forced.npz: `calib` is used to fit the gauge, `prose`, `code` and `langs` are the test sets.
The dense head returns the lowest-numbered argmax of the float64 product, so equal ids mean equal decisions.
"""
import argparse, ctypes as C, os, pickle
import numpy as np, torch
import bitnet, cert

ap = argparse.ArgumentParser()
for n in ("weights", "tensor", "states"): ap.add_argument("--" + n, required=True)
for n, v in (("s", 512), ("g", 16), ("k", 128), ("count", 64), ("threads", 4)): ap.add_argument("--" + n, type=int, default=v)
ap.add_argument("--planes", default="7,6,13"); ap.add_argument("--gauge", default="", help="file that keeps the fitted gauge between runs")
a = ap.parse_args(); torch.set_num_threads(a.threads); p = lambda x: x.ctypes.data_as(C.c_void_p)
L = C.CDLL(bitnet.build("heads.c")); L.heads_pool.restype = C.c_void_p; L.head_new.restype = C.c_void_p; pool = C.c_void_p(L.heads_pool(a.threads))
E = np.ascontiguousarray(bitnet.Safetensors(a.weights)[a.tensor]); V, d = E.shape; S = np.load(a.states); dense = C.c_void_p(L.head_new(p(E), V, d))
if a.gauge and os.path.exists(a.gauge): G = pickle.load(open(a.gauge, "rb"))
else:
    G = cert.fit(E, S["calib"], (a.k,))
    if a.gauge: pickle.dump(G, open(a.gauge, "wb"))
h = cert.Head(L, pool, E, G, a.s, a.g, a.k, tuple(map(int, a.planes.split(",")))); rng = np.random.default_rng(3); wrong = 0
for x in ("prose", "code", "langs"):
    n = min(a.count, len(S[x])); H = np.ascontiguousarray(S[x][rng.permutation(len(S[x]))[:n]], np.float32); ref = np.empty(n, np.int32); ms0 = np.empty(n)
    L.head_run(dense, pool, p(H), n, 0, p(ref), p(ms0)); out, ms, info = h.run(H); bad = int((out != ref).sum()); wrong += bad
    print(f"{x:6s} {bad} of {n} decisions differ; ms median {np.median(ms):.2f} mean {ms.mean():.2f}, dense {np.median(ms0):.1f}; rows left after stage 1 {info[:, 1].mean():.0f}, scored exactly {info[:, 2].mean():.0f}; {info[:, 0].mean() / 1e6:.0f} MB read a decision", flush=True)
raise SystemExit(wrong > 0)
