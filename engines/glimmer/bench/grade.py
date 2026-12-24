#!/usr/bin/env python3
"""Texts, checks and speeds of one or more runs of run_tasks.py.   python grade.py --tokenizer tokenizer.json --tasks tasks.json RUN.json ... [--texts DIR]"""
import argparse, collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from glimmer import open_tokenizer
from tasks import check
ap = argparse.ArgumentParser(); ap.add_argument("--tokenizer", required=True); ap.add_argument("--tasks", required=True); ap.add_argument("--texts", default=""); ap.add_argument("runs", nargs="+")
a = ap.parse_args(); tok = open_tokenizer(a.tokenizer); T = {t["name"]: t for t in json.load(open(a.tasks))}
for f in a.runs:
    d = json.load(open(f)); R = d["runs"]; score = collections.defaultdict(list); speed = collections.defaultdict(lambda: [0, 0.0]); ended = 0
    for r in R:
        text = tok.decode(r["tokens"], skip_special_tokens=False); ok = check(T[r["name"]], text); score[r["mode"], r["kind"]].append(ok); ended += r["tokens"][-1] in (200001, 200008)
        s = speed[r["mode"], r["kind"]]; s[0] += len(r["tokens"]); s[1] += r["end"] - r["start"]
        if ok is False: print("   not right:", r["name"], r["mode"], "" if r["tokens"][-1] in (200001, 200008) else "(cut at the length limit)")
        if a.texts: os.makedirs(a.texts, exist_ok=True); open(os.path.join(a.texts, f"{r['name']}.{r['mode']}.txt"), "w", encoding="utf-8").write(text)
    n = sum(len(r["tokens"]) for r in R); sec = R[-1]["end"] - R[0]["start"]
    print(f"{f}: {len(R)} replies, {n} tokens in {sec:.0f} s, {n / sec:.2f} tokens/s with everything, {ended} replies ended by the model")
    for k in sorted(speed): c = [x for x in score[k] if x is not None]; print("   %-7s %-5s %6d tokens, %5.2f tokens/s%s" % (*k, speed[k][0], speed[k][0] / speed[k][1], f", {sum(c)} of {len(c)} right" if c else ""))
    ev = [(x[0], x[1]) for r in R for x in r["rounds"]] + [(r["start"] + 1e-6, 1) for r in R]; ev.sort(); t = np.array([e[0] for e in ev]); c = np.cumsum([e[1] for e in ev])
    if sec > 130: w = [(np.interp(s + 120, t, c) - np.interp(s, t, c)) / 120 for s in np.arange(t[0], t[-1] - 120, 5)]; print(f"   any 120 seconds of the run: slowest {min(w):.2f}, middle {np.median(w):.2f}, fastest {max(w):.2f} tokens/s")
