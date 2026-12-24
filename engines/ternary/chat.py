"""A conversation with one of the models in the terminal. The words appear as they are written; after a reply come its speed and length.

usage: python chat.py inkling|bonsai MODEL_DIRECTORY [LIBRARY TOKENIZER.json] [--context 16384] [--effort X] [--think TOKENS] [--system TEXT] [--document CONTEXT.bin] [--seed 1] [--code] [--plain]

Where setup.py made the directory, the library and the tokenizer are in it. An empty line sends a message, so that it can have several lines; an empty message ends the conversation. effort and think: as in long/tasks.py; without
effort the reply comes without thinking. document: a context that was saved with save(), such as long/read.py writes; the first message then belongs to it.
code: for replies that are programs; words may come back at no cost. plain: always the likeliest word."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import engines

p = argparse.ArgumentParser()
for x in ("which", "model"): p.add_argument(x)
for x in ("library", "tokenizer"): p.add_argument(x, nargs="?")
p.add_argument("--context", type=int, default=16384); p.add_argument("--effort"); p.add_argument("--think", type=int); p.add_argument("--system"); p.add_argument("--document"); p.add_argument("--seed", type=int, default=1); p.add_argument("--code", action="store_true"); p.add_argument("--plain", action="store_true"); a = p.parse_args()
a.library = a.library or f"{a.model}/{a.which}.so"; a.tokenizer = a.tokenizer or f"{a.model}/tokenizer.json"; kind = engines.module(a.which); effort = (float(a.effort or 0) if a.which == "inkling" else a.effort); m = engines.load(a.which, a.model, a.library, a.context, a.tokenizer); draw = {**kind.taste(effort, a.code), **({"temperature": 0} if a.plain else {}), **({"think": a.think} if a.think else {})}
if a.document: m.load(a.document)


def message():
    lines = []; print("\n> ", end="", flush=True)
    for line in sys.stdin:
        if not line.strip(): break
        lines.append(line)
    return "".join(lines).strip()


class Show:
    """Prints what is new of a reply; a character that is not complete yet waits."""
    def __init__(self): self.said = ""
    def __call__(self, words):
        thought, answer = m.parts(words, bool(effort)); text = "\n".join(x for x in (thought and "[" + thought, thought and answer and "]\n", answer) if x).rstrip("\ufffd")
        if text.startswith(self.said): print(text[len(self.said):], end="", flush=True); self.said = text


turn = 0
while text := message():
    ids = m.rest(text, effort) if a.document and not turn else m.prompt(text, system=a.system, effort=effort) if not turn else m.more(text, effort)
    if m.pos + len(ids) + 64 > a.context: print("The context is full."); break
    show = Show(); w, when = m.write(ids, a.context - m.pos - len(ids) - 1, seed=a.seed + turn, live=show, **draw); show(w); turn += 1
    print(f"\n[{len(ids)} tokens read in {when[0]:.1f} s, {len(w)} written at {(len(w) - 1) / max(when[-1] - when[0], 1e-9):.1f} a second, {m.pos} in the context]", flush=True)
os._exit(0)
