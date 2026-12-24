"""Answers the questions of a benchmark, one at a time, for scoring elsewhere: always with the likeliest word and without thinking, or, with --effort, after a
thought and with words drawn as the makers advise. Goes on where it was stopped.

usage: python answers.py inkling|bonsai MODEL_DIRECTORY LIBRARY TOKENIZER.json QUESTIONS.json TEST OUT.jsonl [--first N] [--most 2048] [--presence X] [--effort X] [--think TOKENS]

QUESTIONS.json: a list of {"bench": TEST, "id": .., "prompt": the user's message, "code": true where the answer is one Python script}. For those a reply
without a thought is opened as EvalPlus does it, and ends where the script ends. presence: what the scores of words lose that the reply has already, without a
thought 0 by default. effort, think: as in ../long/tasks.py. OUT.jsonl: a line for each answer:
bench, id, n and prompt_n (tokens of the reply and the question), thinking (those of the thought), finished (false: cut at `most`), seconds, first (seconds
until the first word), text (without the thought)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import engines

p = argparse.ArgumentParser()
for x in ("which", "model", "library", "tokenizer", "questions", "test", "out"): p.add_argument(x)
p.add_argument("--first", type=int); p.add_argument("--most", type=int, default=2048); p.add_argument("--presence", type=float, default=0); p.add_argument("--effort"); p.add_argument("--think", type=int); a = p.parse_args()
OPENING = "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:\n```python\n"
done = {(r["bench"], r["id"]) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set(); todo = [q for q in json.load(open(a.questions)) if q["bench"] == a.test][:a.first]; todo = [q for q in todo if (q["bench"], q["id"]) not in done]
m = engines.load(a.which, a.model, a.library, 8192, a.tokenizer); fence = [m.words.token_to_id("```")]; words = seconds = 0
effort = float(a.effort or 0) if a.which == "inkling" else a.effort; draw = {**engines.module(a.which).taste(effort), **({"think": a.think} if a.think else {})} if effort else dict(temperature=0, **({"presence": a.presence} if a.presence else {}))
with open(a.out, "a") as out:
    for k, q in enumerate(todo):
        opened = q.get("code") and not effort; ids = list(m.prompt(q["prompt"], effort=effort)) + (list(m.words.encode(OPENING).ids) if opened else []); stops = m.end + (fence if opened else [])
        m.cut(); t = time.time(); w, when = m.write(ids, a.most, stops=stops, seed=1, **draw); t = time.time() - t; ended = len(w) < a.most or w[-1] in stops; words += len(w); seconds += t
        if effort: thought, text = m.parts(w); thinking = len(m.words.encode(thought).ids)
        else: text = m.words.decode(w[:-1] + ([] if ended else w[-1:]), skip_special_tokens=False); text = OPENING + text.rstrip("\n") + "\n```" if opened else text; thinking = 0
        out.write(json.dumps(dict(bench=q["bench"], id=q["id"], n=len(w), prompt_n=len(ids), thinking=thinking, finished=ended, seconds=round(t, 2), first=round(float(when[0]), 2), text=text), ensure_ascii=False) + "\n"); out.flush()
        if k % 10 == 9 or k + 1 == len(todo): print(f"{k + 1} of {len(todo)}: {words} tokens in {seconds:.0f} s, {words / seconds:.1f}/s with the questions", flush=True)
os._exit(0)
