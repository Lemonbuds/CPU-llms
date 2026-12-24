"""The proposal of the literature review: keep the winner of the vocabulary as long as a Cauchy-Schwarz bound proves that the change of the state cannot have
overturned it. How often would the proof succeed, and how many words does it exclude?

usage: python bound.py MODEL.gguf MODEL_DIRECTORY LIBRARY TOKENIZER.json    (writes six replies first; needs 11 GB)"""
import ctypes, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "inkling")); from inkling import Inkling; from reference import Reference, WORDS, D

prompts = ["Write a short story, about 500 words, about a clockmaker whose last customer brings a clock that runs backwards. Use dialogue.", "Continue this scene in about 500 words, close third person, past tense:\n\nThe ferry was late, and Marguerite had already read every notice on the wall twice.",
           "Write a Python class LRUCache with get, put and a method that returns the hit rate. Include docstrings, type hints and five unit tests.", "Write a JavaScript module that debounces and throttles functions, with cancel and flush methods, and an example of use for each.",
           "Explain to a curious teenager why the sky is blue and sunsets are red, in four paragraphs.", "Write a poem in five quatrains about a train station at night, with a loose rhyme scheme."]
m = Inkling(sys.argv[2], 4096, sys.argv[3], sys.argv[4]); now, before, near = [], [], []
for i, text in enumerate(prompts):
    m.cut(0); ids = m.prompt(text, effort=0.); w, _ = m.write(ids, 420, seed=100 + i); ids = (ids + w)[-400:]; m.cut(0); m.step(ids, len(ids)); s = np.ctypeslib.as_array(m.lib.inkling_last(m.m), (len(ids), D)).copy()
    for p in range(300, len(ids)): c = s[p - 256:p]; now.append(s[p]); before.append(s[p - 1]); near.append(c[np.argmin(((c - s[p]) ** 2).sum(1))])
now, before, near = map(np.stack, (now, before, near)); r = Reference(sys.argv[1]); raw, row = r.g.raw("output.weight"), D * 22 // 32; scores, norms = {"now": [], "before": [], "near": []}, []
for a in range(0, WORDS, 8192):
    n = min(8192, WORDS - a); part = np.ascontiguousarray(raw[a * row:(a + n) * row]); w = np.empty((n, D), np.float32); r.lib.plain_floats(6, part.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(n * D), w.ctypes.data_as(ctypes.c_void_p)); norms.append(np.sqrt((w * w).sum(1)))
    for k, x in (("now", now), ("before", before), ("near", near)): scores[k].append(x @ w.T)
norms = np.concatenate(norms); scores = {k: np.concatenate(v, 1) for k, v in scores.items()}; k = np.arange(len(now))
for name, q, z in (("the state one word earlier", before, scores["before"]), ("the most similar of the 256 states before", near, scores["near"])):
    d = np.linalg.norm(now - q, axis=1); a = z.argmax(1); needed = (norms[a][:, None] + norms[None]) * d[:, None]; out = z[k, a][:, None] - z > needed; out[k, a] = True; two = np.partition(z, -2, 1)[:, -2:]
    print(f"{name}: moved by {np.median(d / np.linalg.norm(q, axis=1)):.2f} of its length; lead {np.median(two[:, 1] - two[:, 0]):.1f}, needed {np.median(needed.min(1)):.1f}; winner proved for {out.all(1).sum()} of {len(z)}; words excluded {out.mean():.1e}; winner really the same {(scores['now'].argmax(1) == a).mean():.3f}", flush=True)
os._exit(0)
