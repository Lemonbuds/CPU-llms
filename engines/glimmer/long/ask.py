#!/usr/bin/env python3
"""Questions about a long document whose context was saved by prefill.py: every reply is generated after the whole document, one after the other.

  python ask.py --lib libglimmer.so --weights DIR --dir CONTEXT --questions questions.json --tokenizer tokenizer.json --out run.json
                [--only name,name] [--kinds needle,calc,open] [--count 1200] [--width 15] [--mode greedy|sample] [--compact 2]

Before each question the ring of the local layers is read back from the saved context (a fraction of a second), the long part stays in memory.
Prints, for each reply, the tokens per second while generating and with the reading of the question, and whether a planted fact was found.
The tokenizer runs in a process of its own before the engine takes the memory: at 128K every 0.1 GB less for the weights costs about 35 ms a pass.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from glimmer import Glimmer, Pick, generate
import tok as TK

ap = argparse.ArgumentParser()
for n in ("lib", "weights", "dir", "questions", "tokenizer", "out"): ap.add_argument("--" + n, required=True)
ap.add_argument("--only", default=""); ap.add_argument("--kinds", default="needle,calc,open"); ap.add_argument("--count", type=int, default=1200); ap.add_argument("--width", type=int, default=15)
ap.add_argument("--mode", default="greedy"); ap.add_argument("--context", type=int, default=131072); ap.add_argument("--needle-count", type=int, default=160); ap.add_argument("--compact", type=int, default=-1)
a = ap.parse_args(); Q = [q for q in json.load(open(a.questions)) if q["kind"] in a.kinds.split(",") and (not a.only or q["name"] in a.only.split(","))]
tok = TK.Small(a.tokenizer, [q["text"] + "<|eot|><|start|>assistant" for q in Q]); ids = {q["name"]: i for q, i in zip(Q, tok.ids)}
g = Glimmer(a.lib, a.weights, a.context, back=0, compact=a.compact); plan = g.plan(); print(plan, flush=True)
t0 = time.time(); g.load(a.dir); n0 = g.n; prefix = list(g.tokens); print(f"context of {n0} tokens loaded in {time.time() - t0:.1f} s", flush=True)
runs = []; g.clock(); start = time.perf_counter(); total = 0
for i, q in enumerate(Q):
    t0 = time.perf_counter() - start
    if i: g.load(a.dir, ring_only=True)
    rounds = []; count = min(a.needle_count if q["kind"] == "needle" else a.count, a.context - n0 - len(ids[q["name"]]) - 40)
    out = generate(g, prefix + ids[q["name"]], count, a.width, Pick(1.0 if a.mode == "sample" else 0.0, seed=i), on_round=lambda n, d, v: rounds.append((round(time.perf_counter() - start, 4), n, round(d * 1e3, 1), round(v * 1e3, 1))))
    t1 = time.perf_counter() - start; decode = sum(r[2] + r[3] for r in rounds) / 1e3; total += len(out); text = tok.decode(out)
    reply = text.split("<|message|>")[-1]; found = None if not q["answers"] else any(x.lower() in reply.lower() for x in q["answers"])
    runs.append(dict(name=q["name"], kind=q["kind"], mode=a.mode, question=len(ids[q["name"]]), position=q["position"], start=t0, end=t1, decode=decode, tokens=out, rounds=rounds, text=text, found=found))
    print("%7.1f s  %-13s %-6s reply %4d tokens, %.2f a round, %5.2f tok/s, with the question %5.2f; %s | %s" % (t1, q["name"], q["kind"], len(out), (len(out) - 1) / max(1, len(rounds)), (len(out) - 1) / max(decode, 1e-9), len(out) / (t1 - t0),
          {None: "open", True: "RIGHT", False: "WRONG"}[found], reply.replace("\n", " ")[:110]), flush=True)
    json.dump(dict(width=a.width, plan=plan, context=n0, seconds=t1, total=total, clock=g.clock(False), runs=runs), open(a.out, "w"), ensure_ascii=False)
c = [r["found"] for r in runs if r["found"] is not None]; dec = sum(r["decode"] for r in runs)
print(f"{len(runs)} replies after {n0} tokens of context: {total} tokens in {t1:.0f} s = {total / t1:.2f} tokens/s with everything, {sum(len(r['tokens']) - 1 for r in runs) / dec:.2f} while generating; {sum(c)} of {len(c)} checked answers right")
ev = sorted([(x[0], x[1]) for r in runs for x in r["rounds"]]); t = np.array([e[0] for e in ev]); cum = np.cumsum([e[1] for e in ev])
if t1 > 130: w = [(np.interp(s + 120, t, cum) - np.interp(s, t, cum)) / 120 for s in np.arange(t[0], t[-1] - 120, 5)]; print(f"any 120 seconds of the run: slowest {min(w):.2f}, middle {np.median(w):.2f}, fastest {max(w):.2f} tokens/s")
