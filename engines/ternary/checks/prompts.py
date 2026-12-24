"""Speed on somebody else's prompts: one user, a new text for each, without thinking.

usage: python prompts.py inkling|bonsai MODEL_DIRECTORY LIBRARY TOKENIZER.json PROMPTS.jsonl OUT.json [--tokens 256] [--temperature 0] [--guesses 15] [--only ID,ID]

PROMPTS.jsonl: a line for each with "id" and "messages" (a system message or none, and one of the user), such as bench/prompts24.jsonl of
https://github.com/opensetlabs/openset-llm, with which its numbers were measured: 256 tokens for each prompt, always the likeliest word."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import engines

p = argparse.ArgumentParser()
for x in ("which", "model", "library", "tokenizer", "prompts", "out"): p.add_argument(x)
p.add_argument("--tokens", type=int, default=256); p.add_argument("--temperature", type=float, default=0); p.add_argument("--guesses", type=int, default=15); p.add_argument("--only"); a = p.parse_args()
m = engines.load(a.which, a.model, a.library, 16384, a.tokenizer); rows = []; m.cut(); m.write(m.prompt("Say hi."), 8)
for line in open(a.prompts):
    d = json.loads(line)
    if a.only and d["id"] not in a.only.split(","): continue
    said = {x["role"]: x["content"] for x in d["messages"]}; ids = m.prompt(said["user"], system=said.get("system")); m.cut(); m.report[:] = 0; w, when = m.write(ids, a.tokens, temperature=a.temperature, seed=1, guesses=a.guesses); r = m.report.copy()
    row = dict(id=d["id"], prompt=len(ids), tokens=len(w), reading=len(ids) / when[0], writing=(len(w) - 1) / (when[-1] - when[0]), passes=int(r[0]), positions=r[1] / r[0], kept=(len(w) - 1) / r[0], ms=(when[-1] - when[0]) * 1000 / r[0], seconds=float(when[-1]), counts=r[len(r) // 3 + 2:][:len(r) // 3].tolist(), times=r[-(len(r) // 3):].tolist(), ids=ids, words=w)
    rows.append(row); json.dump(rows, open(a.out, "w")); print(" ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{v}" if k == "id" else f"{k} {v}" for k, v in row.items() if k not in ("ids", "words", "counts", "times")), flush=True)
speed = np.array([x["writing"] for x in rows]); n, t = sum(x["tokens"] - 1 for x in rows), sum((x["tokens"] - 1) / x["writing"] for x in rows); c, s = (np.array([x[k] for x in rows]).sum(0) for k in ("counts", "times"))
print(f"{len(rows)} prompts: median {np.median(speed):.2f} tokens/s, from {speed.min():.2f} to {speed.max():.2f}; all together {n / t:.2f}; reading {sum(x['prompt'] for x in rows) / sum(x['prompt'] / x['reading'] for x in rows):.1f}; ms by positions:", *(f"{k + 1}: {s[k] / c[k]:.0f} ({int(c[k])})" for k in range(len(c)) if c[k])); os._exit(0)
