#!/usr/bin/env python3
"""Time of a whole BitNet b1.58 2B 4T token: dense body and head against the body that skips zeros and the certified head.

  python bench_bitnet.py --model DIR --states DIR --rounds 5 --count 48

--states holds forced.npz and forced_ids.json of states.py. Every round runs every arm on every prompt in random order. The tokens of the first
arm are the reference for all the others; the arm with an int8 head is allowed to differ.
"""
import argparse, json, os
import numpy as np
from bitnet import *

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--states", required=True); ap.add_argument("--rounds", type=int, default=5); ap.add_argument("--count", type=int, default=48); ap.add_argument("--gauge", default="")
a = ap.parse_args(); b = BitNet(a.model, threads=4, kv_cap=1024); b.L.head_build_int8(b.head)
G = None
if a.gauge and os.path.exists(a.gauge): import pickle; G = pickle.load(open(a.gauge, "rb"))
b.certify(None if G else np.load(os.path.join(a.states, "forced.npz"))["calib"], gauge=G, k=128, g=10, planes=(3, 3, 5))
ids = json.load(open(os.path.join(a.states, "forced_ids.json"))); prompts = [[128000] + ids[k][i][:47] for k, i in (("prose", 1), ("prose", 3), ("code", 0), ("langs", 2))]
arms = {"2-bit body, dense BF16 head": (TWO, 0, 0, 12), "2-bit body, int8 head": (TWO, 0, 1, 12), "1.6-bit body, dense BF16 head": (THREE, 0, 0, 12),
        "1.6-bit body that skips zeros, dense BF16 head": (THREE, 1, 0, 12), "1.6-bit body that skips zeros, certified head": (THREE, 1, 2, 12), "2-bit body that skips zeros, certified head": (TWO, 1, 2, 12)}
first = next(iter(arms)); ref = []
for p in prompts: b.mode(*arms[first]); ref.append(b.generate(p, a.count)[0])
T = {x: [] for x in arms}; same = dict.fromkeys(arms, 0); rng = np.random.default_rng(5)
for _ in range(a.rounds):
    for i in rng.permutation(len(prompts)):
        for x in rng.permutation(list(arms)): b.mode(*arms[x]); out, ms, _, _ = b.generate(prompts[i], a.count); T[x].append(ms.mean()); same[x] += bool((out == ref[i]).all())
for x, t in T.items(): print(f"{x:48s} {np.median(t):6.2f} ms a token [{min(t):.2f}..{max(t):.2f}], {1000 / np.median(t):5.1f} tokens/s, same tokens as the first arm in {same[x]} of {len(t)} runs", flush=True)
