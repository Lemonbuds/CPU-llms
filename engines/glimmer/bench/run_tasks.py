#!/usr/bin/env python3
"""One conversation after the other, one stream, over all tasks. Every second of the run counts, also reading the prompts.

  python run_tasks.py --lib libglimmer.so --weights DIR --tasks tasks.json --out run.json [--mode greedy|sample|both] [--width 15] [--count 768] [--resume]

Greedy takes the best token; sample is temperature 1, top-k 64, top-p 0.95, the seed is the number of the task. The start of a prompt that
the context already has (the system message) is not read again. --width 0 is plain decoding, one token per pass. --resume goes on after the
last reply in --out, for a computer that restarted; the time of the run goes on as well, and "clock" then belongs to the last part only.
Texts and checks are added by grade.py, so that no tokenizer has to share the memory with the model.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from glimmer import Glimmer, Pick, generate

ap = argparse.ArgumentParser()
for n in ("lib", "weights", "tasks", "out"): ap.add_argument("--" + n, required=True)
ap.add_argument("--mode", default="both"); ap.add_argument("--width", type=int, default=15); ap.add_argument("--count", type=int, default=768); ap.add_argument("--only", default=""); ap.add_argument("--context", type=int, default=2048); ap.add_argument("--resume", action="store_true")
a = ap.parse_args(); T = json.load(open(a.tasks)); g = Glimmer(a.lib, a.weights, a.context); runs = []; plan = g.plan(); print(plan, flush=True)
jobs = [(i, t, m) for m in (("greedy", "sample") if a.mode == "both" else (a.mode,)) for i, t in enumerate(T) if not a.only or t["name"] in a.only.split(",")]
g.clock(); start = time.perf_counter(); total = 0
if a.resume and os.path.exists(a.out):
    runs = json.load(open(a.out))["runs"]; total = sum(len(r["tokens"]) for r in runs); start -= runs[-1]["end"]
    print("going on after", len(runs), "of", len(jobs), "replies", flush=True)
for i, t, m in jobs[len(runs):]:
    t0 = time.perf_counter() - start; rounds = []
    out = generate(g, t["ids"], min(a.count, a.context - len(t["ids"]) - 32), a.width, Pick(1.0 if m == "sample" else 0.0, seed=i), on_round=lambda n, d, v: rounds.append((round(time.perf_counter() - start, 4), n, round(d * 1e3, 1), round(v * 1e3, 1))))
    t1 = time.perf_counter() - start; decode = sum(r[2] + r[3] for r in rounds) / 1e3; total += len(out)
    runs.append(dict(name=t["name"], kind=t["kind"], mode=m, prompt=len(t["ids"]), start=t0, end=t1, decode=decode, tokens=out, rounds=rounds))
    print("%7.1f s  %-16s %-6s prompt %4d, reply %4d tokens, %.2f a round, %5.2f tok/s, with the prompt %5.2f; so far %6d tokens, %5.2f tok/s" % (t1, t["name"], m, len(t["ids"]), len(out), (len(out) - 1) / max(1, len(rounds)), (len(out) - 1) / max(decode, 1e-9), len(out) / (t1 - t0), total, total / t1), flush=True)
    with open(a.out + ".new", "w") as f: json.dump(dict(width=a.width, plan=plan, seconds=t1, total=total, clock=g.clock(False), runs=runs), f)
    os.replace(a.out + ".new", a.out)
