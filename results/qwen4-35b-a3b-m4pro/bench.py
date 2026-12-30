"""Decode and prefill speed of a running llama-server, through its /completion API.

python3 bench.py PORT TAG [quick]

Code and prose prompts (256 generated tokens, two seeds), one long prompt
(LONG_LINES lines of log text, 900 by default, about 18,500 tokens) and four
concurrent requests. Thinking is switched off in the prompt. One JSON line per case.
"""
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
TAG = sys.argv[2] if len(sys.argv) > 2 else "run"
QUICK = len(sys.argv) > 3
URL = f"http://127.0.0.1:{PORT}/completion"


def chat(user):
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


CODE = chat("Write a Python class implementing an LRU cache with get/put, O(1) ops, type hints and docstrings, plus pytest tests.")
PROSE = chat("Write a 600-word short story about a lighthouse keeper who finds a message in a bottle.")
LINES = int(os.environ.get("LONG_LINES", "900"))
FILLER = " ".join(f"Line {i}: the quick brown fox jumps over the lazy dog near river {i % 37}." for i in range(LINES))
LONG = chat("Here is a log:\n" + FILLER + "\nSummarize the log in 5 bullet points.")


def run(prompt, temp, n=256, seed=1):
    body = {"prompt": prompt, "n_predict": n, "temperature": temp, "top_p": 0.95, "top_k": 20,
            "seed": seed, "cache_prompt": False, "ignore_eos": True}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=3600))
    t = d["timings"]
    return {"pp_tok": t["prompt_n"], "pp_tps": t["prompt_per_second"], "tg_tok": t["predicted_n"],
            "tg_tps": t["predicted_per_second"], "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted")}


def show(case, rs):
    acc = [r["draft_acc"] / r["draft_n"] for r in rs if r.get("draft_n")]
    print(json.dumps({"tag": TAG, "case": case,
                      "tg_tps": round(sum(r["tg_tps"] for r in rs) / len(rs), 1),
                      "pp_tps": round(sum(r["pp_tps"] for r in rs) / len(rs), 1),
                      "pp_tok": rs[0]["pp_tok"],
                      "accept": round(sum(acc) / len(acc), 2) if acc else None}), flush=True)


run(CODE, 0, n=16)  # warm-up
for name, prompt in [("code", CODE), ("prose", PROSE)]:
    for temp in ((1.0,) if QUICK else (0.0, 1.0)):
        show(f"{name}_t{temp}", [run(prompt, temp, seed=s) for s in (1, 2)])
show("long_ctx_code_t0", [run(LONG, 0)])

for conc in ((4,) if QUICK else (2, 4)):
    start = time.time()
    with cf.ThreadPoolExecutor(conc) as ex:
        rs = list(ex.map(lambda s: run(CODE, 1.0, seed=s), range(conc)))
    wall = time.time() - start
    print(json.dumps({"tag": TAG, "case": f"concurrent_{conc}",
                      "per_req_tg_tps": round(sum(r["tg_tps"] for r in rs) / conc, 1),
                      "aggregate_tps_wall": round(sum(r["tg_tok"] for r in rs) / wall, 1)}), flush=True)
