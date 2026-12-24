"""Speed, and the proof that guesses change nothing. First the numbers of the model: a text in passes of 1 to 16 positions, each after the leftovers of another
text, must give the same logits to the last bit. Then a story and code, written with guesses, with a drafter that does not know the random numbers of the draw,
and without guesses, from the same seed.

usage: python same.py inkling|bonsai MODEL_DIRECTORY LIBRARY TOKENIZER.json [--document DIRECTORY] [--room TOKENS] [--tokens 200] [--effort X]

DIRECTORY: with the context that ../long/read.py saved, in which case everything is written after that document. effort: how much the model thinks (its wrapper
says what it can be); none by default."""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import engines

p = argparse.ArgumentParser()
for x in ("which", "model", "library", "tokenizer"): p.add_argument(x)
p.add_argument("--document"); p.add_argument("--room", type=int); p.add_argument("--tokens", type=int, default=200); p.add_argument("--effort"); p.add_argument("--only"); a = p.parse_args()
m = engines.load(a.which, a.model, a.library, a.room or (147456 if a.document else 4096), a.tokenizer); effort = (float(a.effort or 0) if a.which == "inkling" else a.effort); draw = engines.module(a.which).taste(effort)
if a.document: m.load(a.document + "/context.bin"); m.mark()
else:
    ids = m.prompt("Tell me about the sea."); most = 16 if a.which == "bonsai" else 8; text = m.words.encode(" The fog rolled in from the sea and the old man climbed the stairs, counting each one as he always did.").ids[:most]; first = None; apart = []
    for size in [1, 1] + list(range(2, most + 1)):
        m.cut(); m.step(ids[::-1]); m.step(text[::-1], most); m.cut(); y = np.concatenate([m.step(ids)] + [m.step(text[k:k + size], len(text[k:k + size])) for k in range(0, most, size)]); first = y if first is None else first
        if not np.array_equal(y, first): apart.append(f"{size} (by {np.abs(y - first).max():.1e})")
    print(f"numbers: passes of 1 to {most} positions " + ("give the same logits to the last bit" if not apart else "DIFFER: " + ", ".join(apart)), flush=True)
    if "presence" in draw:                                                         # the likeliest word where those that the reply has already lose something, once from the logits by the plain rule
        m.cut(); y, plain = m.step(ids)[0], []
        for _ in range(40): y[list(set(plain))] -= draw["presence"]; plain.append(int(y.argmax())); y = m.step(plain[-1:])[0]
        m.cut(); w, _ = m.write(ids, 40, temperature=0, presence=draw["presence"]); print("presence: 40 words with guesses are " + ("those of the plain rule" if w == plain else "NOT those of the plain rule"), flush=True)
for name, text in (("story", "Write the opening of a short story about a lighthouse keeper who finds a door in the cliff. About 400 words."), ("code", "Write a Python function that parses an INI file into nested dictionaries, with comments, quoted values and line continuations. Then show three short tests.")):
    if a.only and name != a.only: continue
    ids = m.rest("This task has nothing to do with the documents.\n\n" + text, effort) if a.document else m.prompt(text, effort=effort); first = None; fresh = m.back if a.document else m.cut
    if not a.document: m.write(ids, 30, seed=5)                                     # the first pass after loading is slower
    for way, guesses, foresee in (("guesses", 15, 1), ("guesses without the random numbers", 15, 0), ("no guesses", 0, 1)):
        m.pace(foresee=foresee); fresh(); m.report[:] = 0; m.spent(); w, when = m.write(ids, a.tokens, seed=5, guesses=guesses, **draw); s = m.spent() * 1000; first = first or w; r = m.report; time = when[-1] - when[0]; same = next((i for i, (x, y) in enumerate(zip(w, first)) if x != y), len(w))
        print(f"{name}, {way}: first word after {when[0]:.2f} s, {(len(w) - 1) / time:.1f} tokens/s, {time * 1000 / r[0]:.1f} ms a pass of {r[1] / r[0]:.2f} positions, {(len(w) - 1) / r[0]:.2f} of them kept; {same} of {len(first)} tokens the same |", " ".join(f"{k} {x / r[0]:.1f}" for k, x in zip(m.PARTS, s) if x / r[0] >= .1), flush=True)
os._exit(0)
