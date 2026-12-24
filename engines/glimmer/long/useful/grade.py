#!/usr/bin/env python3
"""Runs the code of the replies and measures what a user feels.   python grade.py RUN.json TOKENIZER.json [--out DIR]

For every reply: seconds until the answer starts (the thinking before it included), seconds until it is complete, tokens of thinking and of the
answer, whether it ended by itself. Coding tasks: the last ```python block of the answer is saved as solution.py and the task's test program is run
on it in a fresh directory (each check counts on its own). Writing tasks: number of words (and lines, for the sonnet). Writes DIR/<task>.md with
the whole answer and DIR/summary.json."""
import argparse, json, os, re, subprocess, sys, tempfile
HEAD = "import sys, os, traceback\nsys.path.insert(0, os.getcwd())\nok = bad = 0\ndef check(name, f):\n    global ok, bad\n    try:\n        r = f()\n        assert r is None or r is True, r\n        ok += 1\n    except BaseException as e:\n        bad += 1; print('FAIL', name, '|', type(e).__name__, str(e)[:160])\ndef raises(exc, f, *a, **k):\n    try: f(*a, **k)\n    except exc: return True\n    except BaseException as e: raise AssertionError('raised %s, not %s' % (type(e).__name__, exc))\n    raise AssertionError('did not raise')\ntry:\n    import solution as S\nexcept BaseException as e:\n    print('FAIL import |', type(e).__name__, str(e)[:200]); print('RESULT 0 1'); sys.exit()\n"
TAIL = "\nprint('RESULT', ok, bad)\n"
TESTS = {}
TESTS["cli-parser"] = r'''
import contextlib, io
P = S.build_parser
def parse(*a): return P().parse_args(list(a))
def fails(*a):
    with contextlib.redirect_stderr(io.StringIO()):
        return raises(SystemExit, P().parse_args, list(a))
check("add defaults", lambda: (lambda n: n.command == "add" and n.text == "buy milk" and n.priority == 3 and n.tag == [] and n.db == "todo.json" and n.verbose == 0)(parse("add", "buy milk")))
check("add options", lambda: (lambda n: n.priority == 5 and n.tag == ["home", "urgent"])(parse("add", "x", "--priority", "5", "--tag", "home", "--tag", "urgent")))
check("priority range", lambda: fails("add", "x", "--priority", "9"))
check("priority int", lambda: fails("add", "x", "--priority", "high"))
check("global db", lambda: parse("--db", "a.json", "list").db == "a.json")
check("verbose count", lambda: parse("-vv", "list").verbose == 2 and parse("-v", "--verbose", "-v", "list").verbose == 3)
check("list defaults", lambda: (lambda n: n.command == "list" and n.all is False and n.sort == "date")(parse("list")))
check("list options", lambda: (lambda n: n.all is True and n.sort == "priority")(parse("list", "--all", "--sort", "priority")))
check("sort choices", lambda: fails("list", "--sort", "name"))
check("done ids", lambda: (lambda n: n.command == "done" and n.id == [3, 4, 5])(parse("done", "3", "4", "5")) if hasattr(parse("done", "1"), "id") else (lambda n: [3, 4, 5] in vars(n).values())(parse("done", "3", "4", "5")))
check("done needs id", lambda: fails("done"))
check("done int", lambda: fails("done", "abc"))
check("no command", lambda: fails())
check("unknown command", lambda: fails("remove", "1"))
'''
TESTS["trimmed-mean"] = r'''
import statistics, math
t, w = S.trimmed_mean, S.winsorized_mean
D = [1, 2, 3, 4, 100, 6, 7, 8, 9, 10]
check("basic", lambda: math.isclose(t(D, 0.1), sum(sorted(D)[1:-1]) / 8))
check("default", lambda: math.isclose(t(D), sum(sorted(D)[1:-1]) / 8))
check("zero", lambda: math.isclose(t(D, 0), sum(D) / 10))
check("0.2", lambda: math.isclose(t(D, 0.2), sum(sorted(D)[2:-2]) / 6))
check("truncation", lambda: math.isclose(t([5, 1, 9], 0.3), 5.0))
check("float type", lambda: isinstance(t([1, 2, 3], 0), float))
check("iterator", lambda: math.isclose(t(iter(D), 0.1), sum(sorted(D)[1:-1]) / 8))
check("generator", lambda: math.isclose(t((x for x in [4, 2]), 0), 3.0))
check("empty", lambda: raises(statistics.StatisticsError, t, []))
check("empty iterator", lambda: raises(statistics.StatisticsError, t, iter([])))
check("bad proportion high", lambda: raises(ValueError, t, D, 0.5))
check("bad proportion negative", lambda: raises(ValueError, t, D, -0.1))
check("input not changed", lambda: (lambda d: (t(d, 0.2), d == [3, 1, 2, 9, 0])[1])([3, 1, 2, 9, 0]))
check("winsor basic", lambda: math.isclose(w(D, 0.1), (2 + 2 + 3 + 4 + 6 + 7 + 8 + 9 + 10 + 10) / 10))
check("winsor zero", lambda: math.isclose(w(D, 0), sum(D) / 10))
check("winsor 0.2", lambda: math.isclose(w(D, 0.2), (3 * 3 + 4 + 6 + 7 + 8 + 9 * 3) / 10))
check("winsor empty", lambda: raises(statistics.StatisticsError, w, []))
check("winsor bad", lambda: raises(ValueError, w, D, 0.7))
'''
TESTS["ttl-cache"] = r'''
class Clock:
    def __init__(self): self.t = 100.0
    def __call__(self): return self.t
def make(cap=2, ttl=10):
    c = Clock(); return S.TTLCache(cap, ttl, clock=c), c
def t_basic():
    k, c = make(); k.set("a", 1); assert k.get("a") == 1 and k.get("b") is None and k.get("b", 7) == 7 and len(k) == 1 and "a" in k and "b" not in k
def t_lru():
    k, c = make(); k.set("a", 1); k.set("b", 2); k.get("a"); k.set("c", 3); assert k.get("b") is None and k.get("a") == 1 and k.get("c") == 3 and len(k) == 2
def t_update():
    k, c = make(); k.set("a", 1); k.set("b", 2); k.set("a", 5); k.set("c", 3); assert k.get("a") == 5 and "b" not in k
def t_expire():
    k, c = make(); k.set("a", 1); c.t += 9.9; assert k.get("a") == 1; c.t += 0.2; assert k.get("a") is None and len(k) == 0 and "a" not in k
def t_get_no_refresh():
    k, c = make(); k.set("a", 1); c.t += 6; k.get("a"); c.t += 6; assert k.get("a", "gone") == "gone"
def t_set_refresh():
    k, c = make(); k.set("a", 1); c.t += 6; k.set("a", 2); c.t += 6; assert k.get("a") == 2
def t_expired_first():
    k, c = make(); k.set("a", 1); c.t += 5; k.set("b", 2); k.get("a"); c.t += 6; k.set("c", 3); assert k.get("b") == 2 and k.get("c") == 3 and "a" not in k and len(k) == 2
def t_delete():
    k, c = make(); k.set("a", 1); assert k.delete("a") is True and k.delete("a") is False and len(k) == 0; k.set("b", 1); c.t += 11; assert k.delete("b") is False
def t_len_expired():
    k, c = make(5); [k.set(i, i) for i in range(3)]; c.t += 5; k.set(9, 9); c.t += 6; assert len(k) == 1
def t_none_value():
    k, c = make(); k.set("a", None); assert "a" in k and k.get("a", 5) is None
def t_speed():
    import time; k = S.TTLCache(50000, 1000); t0 = time.time()
    for i in range(200000): k.set(i, i); k.get(i - 100)
    assert time.time() - t0 < 5 and len(k) == 50000
for f in (t_basic, t_lru, t_update, t_expire, t_get_no_refresh, t_set_refresh, t_expired_first, t_delete, t_len_expired, t_none_value, t_speed): check(f.__name__, f)
'''
TESTS["log-report"] = r'''
L = ["2026-03-14T09:26:53Z GET /api/users/42 200 123ms", "2026-03-14T09:27:00Z POST /api/users 201 80ms", "garbage line", "2026-03-14T10:00:01Z GET /api/users/7/orders/19 500 950ms",
     "2026-03-14T10:05:00Z GET /static/app.js 304 5ms", "2026-03-14T10:59:59Z DELETE /api/users/42 404 123ms", "", "2026-03-14T11:00:00Z GET /health 200 1ms", "2026-03-14T09:26:53Z GET /x 200 fast"]
R = S.summarize(L)
check("requests", lambda: R["requests"] == 6)
check("malformed", lambda: R["malformed"] == 3)
check("status classes", lambda: R["by_status_class"] == {"2xx": 3, "5xx": 1, "3xx": 1, "4xx": 1})
check("slowest", lambda: [tuple(x) for x in R["slowest"]] == [("/api/users/:id/orders/:id", 950), ("/api/users/:id", 123), ("/api/users/:id", 123)])
check("p95", lambda: R["p95_ms"] == 950)
check("busiest hour", lambda: R["busiest_hour"] == "2026-03-14T10")
check("tie earliest hour", lambda: S.summarize(["2026-03-15T08:00:00Z GET /a 200 1ms", "2026-03-14T23:00:00Z GET /a 200 1ms"])["busiest_hour"] == "2026-03-14T23")
E = S.summarize([])
check("empty", lambda: E["requests"] == 0 and E["malformed"] == 0 and E["p95_ms"] is None and E["busiest_hour"] is None and list(E["slowest"]) == [] and E["by_status_class"] == {})
check("p95 nearest rank", lambda: S.summarize(["2026-01-01T00:00:%02dZ GET /a 200 %dms" % (i, i + 1) for i in range(20)])["p95_ms"] == 19)
check("p95 of one", lambda: S.summarize(["2026-01-01T00:00:00Z GET /a 200 7ms"])["p95_ms"] == 7)
check("generator input", lambda: S.summarize(x for x in L)["requests"] == 6)
check("fewer than three", lambda: [tuple(x) for x in S.summarize(L[:2])["slowest"]] == [("/api/users/:id", 123), ("/api/users", 80)])
check("digits only segments", lambda: tuple(S.summarize(["2026-01-01T00:00:00Z GET /v2/items/123abc/9 200 7ms"])["slowest"][0]) == ("/v2/items/123abc/:id", 7))
'''
TESTS["calculator"] = r'''
import math
e = S.evaluate
def eq(x, v): return lambda: math.isclose(e(x), v, rel_tol=1e-9, abs_tol=1e-12)
for x, v in [("1 + 2 * 3", 7), ("(1 + 2) * 3", 9), ("2 ** 3 ** 2", 512), ("-2 ** 2", -4), ("2 ** -1", 0.5), ("10 / 4", 2.5), ("  .5 + 2.5 ", 3), ("--3", 3), ("-(2 + 3) * -2", 10), ("+4 - -4", 8),
             ("sqrt(16) + abs(-3)", 7), ("min(3, 1, 2) + max(4, 9)", 10), ("max(1, min(5, 2 * 3), sqrt(4))", 5), ("2*(3+(4-1))**2", 72), ("7 - 2 - 1", 4), ("100 / 10 / 5", 2), ("3.25", 3.25),
             ("\t2\n*\n3", 6), ("abs(min(-1, -7))", 7), ("(((1)))", 1), ("2 ** 0.5 ** 2", 2 ** 0.25), ("1 - 2 * 3 + 4 / 2", -3)]: check(x, eq(x, v))
check("returns float", lambda: isinstance(e("1 + 1"), float))
check("zero division", lambda: raises(ZeroDivisionError, e, "1 / (2 - 2)"))
for x in ["", "   ", "1 +", "(1 + 2", "1 + 2)", "2 3", "foo(1)", "x + 1", "1 + * 2", "sqrt()", "1 2 +", "3 $ 4", "__import__('os')", "min()", "()", "1..2"]: check("bad " + repr(x), (lambda x: lambda: raises(ValueError, e, x))(x))
'''
TESTS["fix-bugs"] = r'''
m, f, c = S.merge_busy, S.free_slots, S.first_common_slot
def tup(x): return [tuple(i) for i in x]
check("merge simple", lambda: tup(m([(60, 120), (100, 180), (300, 330)])) == [(60, 180), (300, 330)])
check("merge contained", lambda: tup(m([(60, 300), (100, 120)])) == [(60, 300)])
check("merge touching", lambda: tup(m([(60, 120), (120, 150)])) == [(60, 150)])
check("merge unsorted", lambda: tup(m([(300, 330), (60, 120)])) == [(60, 120), (300, 330)])
check("merge tuples", lambda: all(isinstance(i, tuple) for i in m([(1, 2), (5, 6)])))
check("merge no mutation", lambda: (lambda a: (m(a), a == [(300, 330), (60, 120), (100, 110)])[1])([(300, 330), (60, 120), (100, 110)]))
check("merge empty", lambda: list(m([])) == [])
check("free basic", lambda: tup(f([(600, 660), (720, 780)], 540, 1020, 30)) == [(540, 600), (660, 720), (780, 1020)])
check("free exact gap", lambda: tup(f([(570, 600)], 540, 630, 30)) == [(540, 570), (600, 630)])
check("free too short", lambda: tup(f([(560, 600)], 540, 620, 30)) == [])
check("free busy before day", lambda: tup(f([(0, 560), (600, 660)], 540, 720, 30)) == [(560, 600), (660, 720)])
check("free busy after day", lambda: tup(f([(700, 900)], 540, 720, 30)) == [(540, 700)])
check("free busy outside", lambda: tup(f([(0, 100), (1100, 1200)], 540, 720, 60)) == [(540, 720)])
check("free busy covers", lambda: tup(f([(0, 1440)], 540, 720, 30)) == [])
check("free contained", lambda: tup(f([(600, 900), (610, 620)], 540, 960, 30)) == [(540, 600), (900, 960)])
check("free none busy", lambda: tup(f([], 540, 600, 60)) == [(540, 600)])
check("common basic", lambda: tuple(c([[(540, 600)], [(600, 660), (690, 720)]], 540, 1020, 30)) == (660, 690))
check("common length", lambda: tuple(c([[(540, 600)], [(630, 700)]], 540, 1020, 20)) == (600, 620))
check("common none", lambda: c([[(540, 800)], [(790, 1020)]], 540, 1020, 15) is None)
check("common empty calendars", lambda: tuple(c([[], []], 540, 1020, 45)) == (540, 585))
check("common no mutation", lambda: (lambda a: (c(a, 0, 100, 10), a == [[(50, 60), (10, 20)], [(5, 8)]])[1])([[(50, 60), (10, 20)], [(5, 8)]]))
'''
TESTS["sqlite-orders"] = r'''
import sqlite3
def db():
    c = sqlite3.connect(":memory:"); S.create_schema(c)
    c.executemany("INSERT INTO customers(id, name, country) VALUES (?, ?, ?)", [(1, "Ada", "UK"), (2, "Bo", "SE"), (3, "Cy", "UK"), (4, "Di", "SE"), (5, "Ed", "UK")]); c.commit(); return c
def fill(c):
    for cu, a, d in [(1, 1000, "2026-01-05"), (1, 500, "2026-02-01"), (2, 1500, "2026-01-20"), (3, 700, "2026-02-10"), (3, 800, "2026-03-01"), (4, 100, "2025-12-31")]: S.add_order(c, cu, a, d)
    return c
check("schema columns", lambda: [r[1] for r in db().execute("PRAGMA table_info(orders)")] == ["id", "customer_id", "amount_cents", "created"] and [r[1] for r in db().execute("PRAGMA table_info(customers)")] == ["id", "name", "country"])
check("add returns ids", lambda: (lambda c: (S.add_order(c, 1, 5, "2026-01-01"), S.add_order(c, 2, 5, "2026-01-01")))(db()) == (1, 2))
check("add stored", lambda: (lambda c: c.execute("SELECT customer_id, amount_cents, created FROM orders").fetchall())(fill(db()))[0] == (1, 1000, "2026-01-05"))
check("unknown customer", lambda: raises(ValueError, S.add_order, db(), 99, 100, "2026-01-01"))
check("zero amount", lambda: raises(ValueError, S.add_order, db(), 1, 0, "2026-01-01"))
check("negative amount", lambda: raises(ValueError, S.add_order, db(), 1, -5, "2026-01-01"))
check("top all", lambda: [tuple(r) for r in S.top_customers(fill(db()), 10)] == [("Ada", 1500, 2), ("Bo", 1500, 1), ("Cy", 1500, 2), ("Di", 100, 1)])
check("top n", lambda: [tuple(r) for r in S.top_customers(fill(db()), 2)] == [("Ada", 1500, 2), ("Bo", 1500, 1)])
check("top since", lambda: [tuple(r) for r in S.top_customers(fill(db()), 5, since="2026-02-01")] == [("Cy", 1500, 2), ("Ada", 500, 1)])
check("top empty", lambda: list(S.top_customers(db(), 3)) == [])
check("monthly UK", lambda: dict(S.monthly_revenue(fill(db()), "UK")) == {"2026-01": 1000, "2026-02": 1200, "2026-03": 800})
check("monthly SE", lambda: dict(S.monthly_revenue(fill(db()), "SE")) == {"2025-12": 100, "2026-01": 1500})
check("monthly none", lambda: dict(S.monthly_revenue(fill(db()), "FR")) == {})
check("injection safe", lambda: dict(S.monthly_revenue(fill(db()), "UK' OR '1'='1")) == {})
'''
TESTS["dependency-order"] = r'''
o = S.install_order
check("simple", lambda: o({"app": ["lib", "util"], "lib": ["core"], "util": ["core"], "core": []}) == ["core", "lib", "util", "app"])
check("alphabetical", lambda: o({"c": [], "a": [], "b": []}) == ["a", "b", "c"])
check("ready ties", lambda: o({"z": [], "a": ["z"], "m": [], "b": ["m"]}) == ["m", "b", "z", "a"])
check("implicit package", lambda: o({"app": ["ghost"]}) == ["ghost", "app"])
check("implicit order", lambda: o({"b": ["x"], "a": ["y"]}) == ["x", "b", "y", "a"])
check("empty", lambda: o({}) == [])
check("duplicate deps", lambda: o({"a": ["b", "b"], "b": []}) == ["b", "a"])
check("no mutation", lambda: (lambda d: (o(d), d == {"a": ["b"], "b": []})[1])({"a": ["b"], "b": []}))
def cyc(d, names):
    try: o(d)
    except ValueError as e:
        import re; m = re.search(r"(\w+(?: -> \w+)+)", str(e)); assert m, str(e); p = m.group(1).split(" -> "); assert p[0] == p[-1] and set(p) == set(names) and len(p) == len(names) + 1, p
        assert all(p[i + 1] in d[p[i]] for i in range(len(p) - 1)), p; return True
    raise AssertionError("no error")
check("cycle 3", lambda: cyc({"a": ["b"], "b": ["c"], "c": ["a"], "d": []}, "abc"))
check("self cycle", lambda: cyc({"a": ["a"]}, "a"))
check("cycle behind chain", lambda: cyc({"x": ["y"], "y": ["p"], "p": ["q"], "q": ["p"]}, "pq"))
def chain():
    n = 100000; d = {"p%06d" % i: ["p%06d" % (i - 1)] for i in range(1, n)}; d["p000000"] = []; r = o(d); assert len(r) == n and r[0] == "p000000" and r[-1] == "p%06d" % (n - 1)
check("long chain", chain)
def wide():
    import time; d = {"r": ["n%05d" % i for i in range(50000)]}; t = time.time(); r = o(d); assert r[-1] == "r" and r[0] == "n00000" and time.time() - t < 10
check("wide", wide)
'''
def code_of(answer):
    b = re.findall(r"```(?:python|py)?\s*\n(.*?)```", answer, re.S); return max(b, key=len) if b else None
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("tokenizer"); ap.add_argument("--out", default="replies"); ap.add_argument("--tasks", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "useful.json")); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = json.load(open(a.run)); TASKS = {q["name"]: q["text"] for q in json.load(open(a.tasks))}; tk = json.load(open(a.tokenizer)); ids = {t["content"]: t["id"] for t in tk["added_tokens"]}; MSG, EOT = ids["<|message|>"], ids["<|eot|>"]; rows = []
    for r in d["runs"]:
        t = r["tokens"]; at = [i for i, x in enumerate(t) if x == MSG]; start = at[-1] if len(at) >= 2 else None; done = t[-1] == EOT and start is not None
        when = lambda i: next(x[0] for x, c in zip(r["rounds"], __import__("itertools").accumulate(x[1] for x in r["rounds"])) if c > i) - r["start"]
        text = r["text"]; parts = text.split("<|message|>"); answer = parts[-1].replace("<|eot|>", "").strip() if start is not None else ""; thinking = parts[1].split("<|eot|>")[0].strip() if len(parts) > 1 else ""
        row = dict(name=r["name"], kind=r["kind"], tokens=len(t), thinking_tokens=start if start is not None else len(t), answer_tokens=len(t) - start if start is not None else 0, ended=done,
                   seconds_to_answer=round(when(start), 1) if start is not None else None, seconds_total=round(r["end"] - r["start"], 1), words=len(answer.split()))
        if r["kind"] == "code":
            src = code_of(answer); row.update(passed=0, failed=None, failures=["no code block in the answer"])
            if src:
                with tempfile.TemporaryDirectory() as tmp:
                    open(os.path.join(tmp, "solution.py"), "w").write(src); open(os.path.join(tmp, "test.py"), "w").write(HEAD + TESTS[r["name"]] + TAIL)
                    try: p = subprocess.run([sys.executable, "-I", "test.py"], cwd=tmp, capture_output=True, text=True, timeout=120); out = p.stdout + ("" if "RESULT" in p.stdout else "\nFAIL crash | " + p.stderr[-300:])
                    except subprocess.TimeoutExpired: out = "FAIL timeout | 120 s"
                m = re.search(r"RESULT (\d+) (\d+)", out); row.update(passed=int(m.group(1)) if m else 0, failed=int(m.group(2)) if m else None, failures=[l for l in out.splitlines() if l.startswith("FAIL")])
        else: row["lines"] = len([l for l in answer.splitlines() if l.strip()])
        rows.append(row)
        open(os.path.join(a.out, r["name"] + ".md"), "w").write(f"# {r['name']}\n\n**Task**\n\n{TASKS.get(r['name'], '')}\n\n**Answer** ({row['answer_tokens']} tokens, started after {row['seconds_to_answer']} s, complete after {row['seconds_total']} s, {'ended by itself' if done else 'CUT at the token limit'})\n\n{answer}\n\n<details><summary>Thinking ({row['thinking_tokens']} tokens)</summary>\n\n{thinking}\n\n</details>\n")
        print("%-17s %-5s think %4d tok, answer %4d tok | answer starts %6s s, complete %6.1f s | %s | %s" % (row["name"], row["kind"], row["thinking_tokens"], row["answer_tokens"], row["seconds_to_answer"], row["seconds_total"], "ended" if done else "CUT  ",
              ("%d of %s checks pass %s" % (row["passed"], row["passed"] + row["failed"] if row["failed"] is not None else "?", "; ".join(row["failures"])[:300])) if r["kind"] == "code" else "%d words, %d lines" % (row["words"], row["lines"])))
    json.dump(rows, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
