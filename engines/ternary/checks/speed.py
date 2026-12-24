"""How fast Qwen 3.8 is on this computer: with a short context and, if asked, after a long document.

usage: python speed.py DIRECTORY [--document TEXT.txt [--tokens 131072] [--keep CONTEXT.bin]] [--words 400] [--library FILE]

DIRECTORY: what ../setup.py made. document: any long text, such as a book. Its first `tokens` tokens are read, which takes from half an hour to some hours, and then
the same story and the same code are written after it. keep: where to save the context, 4.7 GB for 131,072 tokens; if the file is there already, it is loaded and
nothing is read. Needs 8 GB of free memory, after such a document 12.4.

The words are drawn from a fixed seed. So all computers write the same ones, which the number behind them shows; only those with AMX write others, because they read
a text with other roundings."""
import argparse, hashlib, os, platform, resource, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import engines

p = argparse.ArgumentParser(); p.add_argument("directory"); p.add_argument("--library"); p.add_argument("--document"); p.add_argument("--tokens", type=int, default=131072); p.add_argument("--keep"); p.add_argument("--words", type=int, default=400); a = p.parse_args()
TASKS = {"story": "Write the opening of a short story about a lighthouse keeper who finds a door in the cliff. About 400 words.", "code": "Write a Python function that parses an INI file into nested dictionaries. Then show how it is used."}
kind = engines.module("bonsai"); m = engines.load("bonsai", a.directory, a.library or f"{a.directory}/bonsai.so", (a.tokens if a.document else 0) + 8192, f"{a.directory}/tokenizer.json")
gigabytes = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)


def write(where, ask):
    for name, text in TASKS.items():
        w, when = m.write(ask(name, text), a.words, seed=5, **kind.taste(None, name == "code")); n = max(m.report[0], 1); ms = (when[-1] - when[0]) * 1000
        print(f"{where}: {name:5} {(len(w) - 1) / ms * 1000:5.1f} tokens a second; {len(w)} tokens, first after {when[0]:.1f} s, {ms / n:.0f} ms a pass of {m.report[1] / n:.1f} positions, of which {(len(w) - 1) / n:.1f} are kept; words {hashlib.sha256(str(list(map(int, w))).encode()).hexdigest()[:8]}", flush=True)


def read(ids, say):
    start = last = time.time(); before = 0
    for i in range(0, len(ids), m.most):
        done = min(i + m.most, len(ids)); m.step(ids[i:done], 0, later=len(ids) - done)
        if done - before >= say or done == len(ids): now = time.time(); print(f"read {done} tokens in {now - start:.0f} s, the last {done - before} at {(done - before) / (now - last):.1f} a second", flush=True); before, last = done, now


def new(name, text): m.cut(); m.report[:] = 0; return m.prompt(text)
def after(name, text): m.back(); m.report[:] = 0; return m.rest("\n</document>\n\nThis task has nothing to do with the document.\n\n" + text)


print(platform.system(), platform.machine(), platform.processor() or "", flush=True); new("", ""); m.write(m.prompt("Hello!"), 8, seed=1); m.cut(); read(list(m.words.encode(open(os.path.join(engines.HERE, "README.md"), encoding="utf-8").read()).ids)[:2048], 2048); write("short context", new)
if a.document:
    m.cut()
    if a.keep and os.path.exists(a.keep): m.load(a.keep)
    else:
        ids = list(m.words.encode(kind.opening("<document>\n" + open(a.document, encoding="utf-8").read())).ids); assert len(ids) >= a.tokens, f"the document has only {len(ids)} tokens"; read(ids[:a.tokens], 8192)
        if a.keep: m.save(a.keep)
    m.mark(); write(f"after {m.pos} tokens", after)
print(f"{gigabytes():.1f} GB of memory at most, with the weights"); os._exit(0)
