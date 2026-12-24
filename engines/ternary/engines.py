"""Both engines behind one door, for the checks: their classes have the same methods (inkling/inkling.py, bonsai/bonsai.py). And the same models in an
ordinary llama.cpp, to compare with."""
import importlib, inspect, json, os, sys, threading, urllib.request
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "inkling"), os.path.join(HERE, "bonsai")]


def module(which): assert which in ("inkling", "bonsai"), "inkling or bonsai?"; return importlib.import_module(which)


def load(which, directory, library, context, tokenizer=None, **more):
    """directory: the converted model; or http://..., where a llama-server has the model loaded: then `library` and `context` mean nothing."""
    kind = getattr(module(which), which.capitalize()); return ordinary(kind)(directory, tokenizer) if directory.startswith("http") else kind(directory, context, library, tokenizer, **more)


def words(tokenizer):
    """The words of a model from its tokenizer.json. Since version 1.0 of the package `tokenizers` they have to be compiled, before there was no such step. Both give the same numbers."""
    from tokenizers import Tokenizer; t = Tokenizer.from_file(tokenizer); return t.compile() if hasattr(t, "compile") else t


def follow(call, out, when, live):
    """Runs call(), which fills out and when, and tells live(words) about ten times a second what is there."""
    result = []; t = threading.Thread(target=lambda: result.append(call())); t.start(); seen = 0
    while t.is_alive():
        t.join(.1); n = int((when > 0).argmin()) if (when <= 0).any() else len(when)
        if n > seen: live(out[:n].tolist()); seen = n
    return result[0]


def ordinary(kind):
    """The class `kind` with a llama-server as its engine: the same tokens go in, and the words are drawn with the same settings. It starts every text anew."""
    class Ordinary(kind):
        PARTS, pos = ["attention"], 0
        def __init__(self, url, tokenizer): self.url = url.rstrip("/"); self.report = np.zeros(50); self.read(tokenizer)
        def cut(self, pos=0): assert pos == 0
        def spent(self, clear=True): return np.zeros(1)
        def write(self, tokens, most=4096, seed=0, stops=None, **draw):
            usual = {k: v.default for k, v in inspect.signature(kind.write).parameters.items() if k in ("temperature", "top_p", "min_p", "top_k")}; draw = {**usual, **draw}; draw.pop("guesses", 0); presence = draw.pop("presence", 0)      # llama.cpp counts the words of the message too, not only those of the reply
            ask = dict(draw, top_k=draw["top_k"] if draw["top_k"] < 1 << 20 else 0, prompt=[int(t) for t in tokens], n_predict=most, seed=seed, cache_prompt=False, return_tokens=True, samplers=["penalties"] * bool(presence) + ["top_k", "top_p", "min_p", "temperature"], presence_penalty=presence, repeat_last_n=len(tokens) + most, ignore_eos=stops == [])
            r = json.load(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(urllib.request.Request(self.url + "/completion", json.dumps(ask).encode(), {"Content-Type": "application/json"}))); t, n = r["timings"], len(r["tokens"])
            tried, right = t.get("draft_n", 0), t.get("draft_n_accepted", 0); self.report[0] += t["predicted_n"] - right; self.report[1] += t["predicted_n"] - right + tried; self.timings = t
            return r["tokens"], (t["prompt_ms"] + np.linspace(0, t["predicted_ms"], n)) / 1000
    return Ordinary
