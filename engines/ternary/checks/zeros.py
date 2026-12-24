"""Share of zeros in the experts' weights and their entropy: what a format like BITCOS (arXiv 2609.16338, 2 - z bits a weight) could save on this model.

usage: python zeros.py MODEL.gguf    (two experts of every layer)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "inkling")); from reference import Reference

r, found, pick = Reference(sys.argv[1]), {}, np.random.default_rng(1)
for name in [n for n in r.g.tensors if "_exps" in n]:
    for e in pick.choice(128, 2, replace=False):
        w = r.matrix(name, int(e)).reshape(-1, 128); step = np.where(w != 0, np.abs(w), np.inf).min(1, keepdims=True); step[~np.isfinite(step)] = 1
        found.setdefault(r.g.tensors[name][1], []).append(np.bincount((np.rint(w / step).astype(int) + 2).clip(0, 4).ravel(), minlength=5) / w.size)
for kind, c in found.items():
    c = np.array(c); entropy = [-(p[p > 0] * np.log2(p[p > 0])).sum() for p in c]
    print({63: "three values", 64: "five values"}[kind], len(c), "matrices: shares of -2 to 2", c.mean(0).round(3), f"zeros {c[:, 2].min():.3f} to {c[:, 2].max():.3f}, entropy {np.mean(entropy):.3f} bits, stored in {({63: 28 / 128, 64: 40 / 128}[kind]) * 8 - 16 / 128:.3f}")
