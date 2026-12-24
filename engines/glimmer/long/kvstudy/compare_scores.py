#!/usr/bin/env python3
"""Distances between the scores of score_formats.py:  python compare_scores.py REFERENCE.npz OTHER.npz ...   (mean |difference of log probability|, its signed
mean with a standard error, share above 1 nat, same first choice as the reference; also for document text and replies apart)."""
import sys
import numpy as np
ref = np.load(sys.argv[1])
print(f"{'':28s} {'positions':>9s} {'mean |d|':>9s} {'signed':>9s} {'+-':>7s} {'>1 nat':>7s} {'same top':>8s} {'text |d|':>9s} {'replies |d|':>11s} {'log p':>8s}")
for f in sys.argv[1:]:
    x = np.load(f); d = x["lp"] - ref["lp"]; t = ref["part"] == 0; m = lambda v: float(np.mean(v)) if len(v) else float("nan")
    print(f"{f.split('/')[-1][:-4]:28s} {len(d):9d} {np.abs(d).mean():9.4f} {d.mean():+9.4f} {d.std() / np.sqrt(len(d)):7.4f} {(np.abs(d) > 1).mean():7.2%} {(x['top'] == ref['top']).mean():8.2%} {m(np.abs(d[t])):9.4f} {m(np.abs(d[~t])):11.4f} {x['lp'].mean():8.4f}")
