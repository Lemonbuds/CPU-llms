"""How fast an ordinary llama.cpp writes the story and the code of same.py: the same tokens go in, and the words are drawn in the same way.

usage: python ordinary.py inkling|bonsai http://127.0.0.1:PORT TOKENIZER.json [--tokens 200] [--effort X]

Start llama-server with the model before, for example `llama-server -m MODEL.gguf -c 16384 -t 4 -np 1 --port 8090`, with `-md DRAFTER.gguf` for guesses."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import engines

p = argparse.ArgumentParser()
for x in ("which", "url", "tokenizer"): p.add_argument(x)
p.add_argument("--tokens", type=int, default=200); p.add_argument("--effort"); p.add_argument("--only"); a = p.parse_args(); m = engines.load(a.which, a.url, "", 0, a.tokenizer); effort = (float(a.effort or 0) if a.which == "inkling" else a.effort)
for name, text in (("story", "Write the opening of a short story about a lighthouse keeper who finds a door in the cliff. About 400 words."), ("code", "Write a Python function that parses an INI file into nested dictionaries, with comments, quoted values and line continuations. Then show three short tests.")):
    if a.only and name != a.only: continue
    ids = m.prompt(text, effort=effort); m.report[:] = 0; w, when = m.write(ids, a.tokens, seed=5, stops=[], **engines.module(a.which).taste(effort)); t, r = m.timings, m.report; thought, said = m.parts(w)
    print(f"{name}: prompt {t['prompt_per_second']:.1f} tokens/s, writing {t['predicted_per_second']:.2f} tokens/s, {t['predicted_ms'] / r[0]:.0f} ms a pass of {r[1] / r[0]:.2f} positions, {t['predicted_n'] / r[0]:.2f} of them kept | {(said or thought)[:90]!r}", flush=True)
