#!/usr/bin/env python
"""Collect the vectors that reach the vocabulary head of a Qwen checkpoint, on public text.

  python states.py --model DIR --data DATADIR --out OUTDIR

DATADIR is filled by texts.py. Writes OUTDIR/states.npz with one float32 array per set and OUTDIR/meta.json.

Calibration (only used to fit the rotation gauge):
  calib   WikiText-2 train, Python library source, ten languages of OPUS-100 validation
Tests (never used for fitting):
  prose   WikiText-2 test
  code    other Python library source
  langs   ten languages of OPUS-100 test
  greedy  greedy generation from WikiText-2 test prompts
  sampled temperature-1 sampling from the twelve English prompts below
  mixed   temperature-1 sampling from the file given with --prompts-other (other languages, code)
Nothing here measures time.
"""
import argparse, glob, json, os, time
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

LANGS = ("he", "ar", "zh", "ru", "fr", "de", "es", "ja", "hi", "tr")
PROMPTS = [
    "Once upon a time, in a small village by the sea,",
    "The history of the Roman Empire begins",
    "To make a good loaf of bread, you need",
    "Dear Anna,\n\nI hope this letter finds you well.",
    "Scientists announced today that",
    "The two friends had not spoken for years, but",
    "In mathematics, a prime number is",
    "The weather forecast for the weekend says",
    "She opened the old wooden door and",
    "The main advantage of electric cars is",
    "Q: What is the capital of Australia?\nA:",
    "def fibonacci(n):",
]


def texts(data):
    """Every text set as {name: [(source, text, token limit)]}. Shared with the BitNet collector."""
    rd = lambda n: open(os.path.join(data, n), encoding="utf-8").read()
    code = json.load(open(os.path.join(data, "code.json"), encoding="utf-8"))
    return {
        "calib": [("wikitext-2 train", rd("wiki_train.txt")[:200000], 8000),
                  ("python library A", "\n".join(code["calib"]), 5000)]
                 + [("opus-100 validation " + l, rd(f"opus_validation_{l}.txt")[:20000], 600) for l in LANGS],
        "prose": [("wikitext-2 test", rd("wiki_test.txt")[:60000], 4096)],
        "code": [("python library B", "\n".join(code["test"]), 2048)],
        "langs": [("opus-100 test " + l, rd(f"opus_test_{l}.txt")[:20000], 256) for l in LANGS],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--prompts-other", required=True, help="a JSON file with prompts in other languages and code")
    ap.add_argument("--window", type=int, default=512); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json")); tok = tok.compile() if hasattr(tok, "compile") else tok
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    body, head = model.model, model.lm_head
    out, meta = {}, {"model": os.path.basename(a.model.rstrip("/")), "torch": torch.__version__, "sets": {}}
    t0 = time.time()

    @torch.no_grad()
    def forced(parts):
        xs = []
        for _, text, limit in parts:
            ids = tok.encode(text, add_special_tokens=False).ids[:limit]
            for s in range(0, len(ids), a.window):
                w = ids[s:s + a.window]
                if len(w) >= 8:
                    xs.append(body(torch.tensor([w])).last_hidden_state[0].numpy().astype(np.float32))
        return np.concatenate(xs)

    @torch.no_grad()
    def generate(prompts, n, seed=None):
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        xs = []
        for ids in prompts:
            o = body(torch.tensor([ids]), use_cache=True)
            past, h = o.past_key_values, o.last_hidden_state[0, -1]
            for _ in range(n):
                xs.append(h.numpy().astype(np.float32).copy())
                z = head(h)
                nxt = int(z.argmax()) if g is None else int(torch.multinomial(torch.softmax(z.double(), -1), 1, generator=g))
                o = body(torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
                past, h = o.past_key_values, o.last_hidden_state[0, -1]
        return np.stack(xs)

    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    T = texts(a.data)
    for name, parts in T.items():
        out[name] = forced(parts); print(name, out[name].shape, f"{time.time()-t0:.0f}s", flush=True)
    wt = enc(T["prose"][0][1])
    out["greedy"] = generate([wt[k * 997:k * 997 + 48] for k in range(2)], 256); print("greedy", f"{time.time()-t0:.0f}s", flush=True)
    out["sampled"] = generate([enc(p) for p in PROMPTS], 64, 20261221); print("sampled", f"{time.time()-t0:.0f}s", flush=True)
    out["mixed"] = generate([enc(p) for p in json.load(open(a.prompts_other, encoding="utf-8"))], 64, 20261222)
    meta["sets"] = {k: int(len(v)) for k, v in out.items()}
    meta["sources"] = {k: [[s, l] for s, _, l in v] for k, v in T.items()}
    np.savez(os.path.join(a.out, "states.npz"), **out)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("saved", meta["sets"], f"{time.time()-t0:.0f}s")
