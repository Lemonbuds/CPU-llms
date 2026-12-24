"""The tokenizer, with either interface of the `tokenizers` package (1.0 compiles a tokenizer before use), and a small stand-in for programs that need the
memory: a loaded tokenizer takes 0.25 GB, which an engine at the memory limit pays for with 0.1 s of disk reads a pass."""
import json, os, subprocess, sys

import numpy as np


def load(path):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(path); return t.compile() if hasattr(t, "compile") else t


def ids(tok, text):
    e = tok.encode(text, add_special_tokens=False); return list(getattr(e, "ids", e))


class Small:
    """Encodes a given list of texts in a process of its own, which is gone afterwards, and decodes from a table of the tokens' bytes (3 MB)."""

    def __init__(self, path, texts):
        here = os.path.dirname(os.path.abspath(__file__)); code = "import sys, json; sys.path.insert(0, sys.argv[1]); import tok; t = tok.load(sys.argv[2]); print(json.dumps([tok.ids(t, x) for x in json.load(sys.stdin)]))"
        r = subprocess.run([sys.executable, "-c", code, here, str(path)], input=json.dumps(list(texts)), stdout=subprocess.PIPE, text=True, check=True); self.ids = json.loads(r.stdout)
        code = "import sys; sys.path.insert(0, sys.argv[1]); import tok; tok.table(sys.argv[2])"
        b = subprocess.run([sys.executable, "-c", code, here, str(path)], stdout=subprocess.PIPE, check=True).stdout; n = int.from_bytes(b[:8], "little"); self.at = np.frombuffer(b, np.int64, n + 1, 8); self.bytes = b[8 * (n + 2):]

    def decode(self, tokens):
        return b"".join(self.bytes[self.at[t]:self.at[t + 1]] for t in tokens).decode("utf-8", "replace")


def table(path):
    """Writes the bytes of all tokens to the standard output: their number, where each one starts, the bytes."""
    j = json.load(open(path, encoding="utf-8")); v = {i: s for s, i in j["model"]["vocab"].items()}; special = {t["id"]: t["content"] for t in j["added_tokens"]}
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]; other = [b for b in range(256) if b not in visible]; byte = {chr(b): b for b in visible} | {chr(256 + i): b for i, b in enumerate(other)}      # the letters that byte-level tokenizers use for bytes
    n = max([*v, *special]) + 1; x = [special[i].encode() if i in special else bytes(byte[c] for c in v[i]) if i in v else b"" for i in range(n)]
    sys.stdout.buffer.write(n.to_bytes(8, "little") + np.cumsum([0] + [len(b) for b in x]).astype(np.int64).tobytes() + b"".join(x))
