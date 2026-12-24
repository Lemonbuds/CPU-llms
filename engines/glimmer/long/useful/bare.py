#!/usr/bin/env python3
"""The tasks of tasks.py for a model that has nothing in its context: no documents, only the system message and the task.

  python bare.py tasks TOKENIZER.json > bare.json          the prompts with their token ids, for ../../bench/run_tasks.py
  python bare.py texts TOKENIZER.json RUN.json OUT.json    adds the replies' texts to a run, in the form that grade.py reads

The four tasks that lean on the documents are worded for the model's own knowledge instead (argparse and statistics of the standard library, the
two novels). useful.json must then be bare.json for grade.py: pass it with --tasks."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tok as TK
from tasks import T
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench"))
SWAP = {"Using the argparse module whose source is in Document 3, write": "Using Python's argparse module, write",
        "In the style of the statistics module in Document 3 (same error type": "In the style of Python's statistics module (same error type",
        "Documents 1 and 4 are two novels. Write": "Think of the novels Frankenstein and Moby-Dick. Write",
        "In the voice and manner of the letters in Document 1, write": "In the voice and manner of the letters in the novel Frankenstein, write",
        "Use details of the family and of Geneva that Document 1 gives.": "Use details of the family and of Geneva that the novel gives.",
        "This task has nothing to do with the documents.\n\n": ""}
def bare():
    out = []
    for q in T:
        t = q["text"]
        for a, b in SWAP.items(): t = t.replace(a, b)
        assert "ocument" not in t, t; out.append(dict(q, text=t))
    return out
if __name__ == "__main__":
    if sys.argv[1] == "tasks":
        from tasks import T as _; import importlib.util
        s = importlib.util.spec_from_file_location("bt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench", "tasks.py")); src = open(s.origin).read(); SYSTEM = src.split('SYSTEM = """', 1)[1].split('"""', 1)[0]
        B = bare(); t = TK.load(sys.argv[2])
        for q in B: q["ids"] = [200000] + TK.ids(t, SYSTEM % (16, q["text"]))
        print(json.dumps(B, ensure_ascii=False))
    else:
        d = json.load(open(sys.argv[3])); s = TK.Small(sys.argv[2], [])
        for r in d["runs"]: r["text"] = s.decode(r["tokens"])
        json.dump(d, open(sys.argv[4], "w"), ensure_ascii=False)
