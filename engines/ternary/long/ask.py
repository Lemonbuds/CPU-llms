"""Asks the questions of build.py about the document, each from the same saved context.

usage: python ask.py inkling|bonsai MODEL_DIRECTORY LIBRARY TOKENIZER.json DOCUMENT_DIRECTORY CONTEXT_TOKENS OUT.json [SEED] [NAME,NAME ...] [EFFORT]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import engines

which, model, library, tokenizer, where, room, out = sys.argv[1:8]; seed = int(sys.argv[8]) if len(sys.argv) > 8 else 1; only = sys.argv[9].split(",") if len(sys.argv) > 9 and sys.argv[9] else None; effort = sys.argv[10] if len(sys.argv) > 10 else None; effort = float(effort) if effort and which == "inkling" else effort
m = engines.load(which, model, library, int(room), tokenizer); m.load(f"{where}/context.bin"); m.mark(); rows = []
plain = lambda s: s.lower().replace(",", "").replace("\u202f", " ").replace("\u2011", "-").replace("\u2013", "-")
for q in json.load(open(f"{where}/questions.json")):
    if only and q["name"] not in only: continue
    m.back(); m.report[:] = 0; t0 = time.time(); w, when = m.write(m.rest(q["text"], effort), 3000, seed=seed, **engines.module(which).taste(effort)); seconds = time.time() - t0; passes = max(float(m.report[0]), 1); thought, answer = m.parts(w)
    right = any(plain(x) in plain(answer) for x in q["answers"]) if q["answers"] else None      # any of the ways to write the answer; None: to be read by a person
    rows.append(dict(q, answer=answer, thought=thought, right=right, tokens=len(w), seconds=round(seconds, 2), first=round(float(when[0]), 2), rate=round(len(w) / seconds, 1), kept=round((len(w) - 1) / passes, 2), positions=round(float(m.report[1]) / passes, 2)))
    json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1); print({k: v for k, v in rows[-1].items() if k in ("name", "right", "tokens", "seconds", "first", "rate", "kept", "positions")}, "|", answer[:120].replace("\n", " "), flush=True)
n, seconds = sum(x["tokens"] for x in rows), sum(x["seconds"] for x in rows); checked = [x["right"] for x in rows if x["right"] is not None]; print(sum(checked), "of", len(checked), "checked answers right;", n, "tokens in", round(seconds, 1), "s,", round(n / seconds, 2), "tokens/s with the questions", flush=True); os._exit(0)
