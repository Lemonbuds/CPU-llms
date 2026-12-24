"""The long document of the Glimmer tests (../../glimmer/long/build_doc.py) in the words and the chat frame of Inkling or Bonsai.

usage: python build.py inkling|bonsai --tokenizer tokenizer.json --data DIR --out DIR --tokens 132700 [--effort X]

effort: how much the model thinks, said in the first line: for Inkling 0 to 0.99 (0.2 by default), for Bonsai low, medium or xhigh.

DIR holds pg84.txt and pg2701.txt (Project Gutenberg: Frankenstein, Moby Dick). Writes prefix.npy, the tokens up to the end of the document, questions.json and document.txt."""
import os, runpy, sys, types
import numpy as np
from tokenizers import Tokenizer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); import engines

words = types.ModuleType("tok"); words.load = lambda path: Tokenizer.from_file(path).compile(); words.ids = lambda t, s: list(t.encode(s).ids)
frame = types.ModuleType("tasks"); frame.SYSTEM = "%s%s"; sys.modules.update(tok=words, tasks=frame); which = sys.argv.pop(1); effort = "0.2" if which == "inkling" else None
if "--effort" in sys.argv: i = sys.argv.index("--effort"); effort = sys.argv[i + 1]; del sys.argv[i:i + 2]
g = runpy.run_path(os.path.join(HERE, "..", "..", "glimmer", "long", "build_doc.py"), run_name="__main__")
prefix = words.ids(g["tok"], engines.module(which).opening(f"{g['intro']}{g['text']}\n</documents>\n\n", effort=float(effort) if which == "inkling" else effort))
np.save(os.path.join(g["a"].out, "prefix.npy"), np.array(prefix, np.int32)); print(len(prefix), "tokens in the frame of", which)
