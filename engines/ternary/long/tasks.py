"""The coding and writing tasks of the Glimmer tests, after a document (each from the same saved context) or without one. The code is run against the tests.

usage: python tasks.py inkling|bonsai MODEL_DIRECTORY LIBRARY TOKENIZER.json TASKS OUT.json [--document DIRECTORY] [--room TOKENS] [--effort X] [--think TOKENS] [--seed 1] [--only NAME,NAME ...]

TASKS: a directory with useful.json and grade.py (../glimmer/long/useful). effort: how much the model thinks. Inkling: 0 to 0.99, 0.2 by
default; after a document, whose first line says it, only 0 has an effect: the reply then starts without thinking. Bonsai: medium, xhigh, or no thinking, and
--think ends a thought that becomes longer than that. Words are drawn as the makers advise."""
import argparse, json, os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import engines

p = argparse.ArgumentParser()
for x in ("which", "model", "library", "tokenizer", "tasks", "out"): p.add_argument(x)
p.add_argument("--document"); p.add_argument("--room", type=int, default=32768); p.add_argument("--effort"); p.add_argument("--think", type=int); p.add_argument("--seed", type=int, default=1); p.add_argument("--only"); p.add_argument("--most", type=int, default=12000); a = p.parse_args()
sys.path.insert(0, a.tasks); import grade
m = engines.load(a.which, a.model, a.library, a.room, a.tokenizer); rows = []; effort = float(a.effort or .2) if a.which == "inkling" else a.effort
if a.document: m.load(f"{a.document}/context.bin"); m.mark()
for t in json.load(open(f"{a.tasks}/useful.json")):
    if a.only and t["name"] not in a.only.split(","): continue
    if a.document: m.back(); ids = m.rest(t["text"], effort)
    else:
        if t["name"] in ("scene-crossover", "letter-elizabeth"): continue          # about people of the document
        m.cut(0); ids = m.prompt(t["text"].replace("This task has nothing to do with the documents.\n\n", "").replace(" whose source is in Document 2", "").replace(" in Document 2", ""), effort=effort)
    draw = {**engines.module(a.which).taste(effort, t["kind"] == "code"), **({"think": a.think} if a.think else {})}; start = m.pos; m.report[:] = 0; m.spent(); w, when = m.write(ids, a.most, seed=a.seed, **draw); s = (m.spent() * 1000).tolist(); passes = max(float(m.report[0]), 1); thought, answer = m.parts(w); at = len(m.words.encode(thought).ids); time = float(when[-1] - when[0])
    row = dict(name=t["name"], kind=t["kind"], start=start, seed=a.seed, draw=draw, prompt=len(ids), tokens=len(w), thinking=at, seconds=round(float(when[-1]), 1), rate=round((len(w) - 1) / time, 1), answer_after=round(float(when[min(at, len(w) - 1)]), 1), ended=w[-1] in m.end, words=len(answer.split()),
               kept=round((len(w) - 1) / passes, 2), positions=round(float(m.report[1]) / passes, 2), round_ms=round(time * 1000 / passes, 1), attention_ms=round(s[m.PARTS.index("attention")] / passes, 1), text=answer, thought=thought)
    if t["kind"] == "code":
        code = grade.code_of(answer); row.update(passed=0, failed=None, failures=["no code"])
        if code:
            with tempfile.TemporaryDirectory() as d:
                open(d + "/solution.py", "w").write(code); open(d + "/test.py", "w").write(grade.HEAD + grade.TESTS[t["name"]] + grade.TAIL)
                try: r = subprocess.run([sys.executable, "-I", "test.py"], cwd=d, capture_output=True, text=True, timeout=120); said = r.stdout + ("" if "RESULT" in r.stdout else "\nFAIL crash | " + r.stderr[-300:])
                except subprocess.TimeoutExpired: said = "FAIL timeout"
            r = re.search(r"RESULT (\d+) (\d+)", said); row.update(passed=int(r[1]) if r else 0, failed=int(r[2]) if r else None, failures=[l for l in said.splitlines() if l.startswith("FAIL")])
    rows.append(row); json.dump(rows, open(a.out, "w"), ensure_ascii=False, indent=1); print({k: v for k, v in row.items() if k not in ("text", "thought")}, flush=True)
n, seconds = sum(x["tokens"] for x in rows), sum(x["seconds"] for x in rows); print(n, "tokens in", round(seconds, 1), "s,", round(n / seconds, 2), "tokens/s with the prompts", flush=True); os._exit(0)
