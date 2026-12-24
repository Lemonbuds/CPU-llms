"""How closely an engine agrees with the FP32 reference on a text.

usage: python agree.py inkling|bonsai MODEL_DIRECTORY LIBRARY TOKENS.npy LOGITS.npy [PASSES]    (LOGITS.npy: made by its reference.py from TOKENS.npy, [n, words])

PASSES: sizes of the passes in which the engine reads the text, 1024,8,3,1 by default. Short passes score only the end of the text."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import engines

ids, ref = np.load(sys.argv[4]), np.load(sys.argv[5], mmap_mode="r"); n = len(ids); m = engines.load(*sys.argv[1:4], 4096, drafter=False); most = m.most
def log_softmax(z): z = z.astype(np.float32); z -= z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
for size in [int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "1024,8,3,1").split(",")]:
    size = min(size, most); first = max(0, n - 376) if size > 16 else n - min(24 * size, 240, n - 1); m.cut(0); kl, a_, b_, same = [], [], [], []       # the texts are scored from `first` on
    if size > 16: parts = [m.step(ids[i:i + size], min(len(ids[i:i + size]), max(0, i + size - first))) for i in range(0, n, size)]
    else:
        for i in range(0, first, most): m.step(ids[i:min(i + most, first)], 0)
        parts = [m.step(ids[i:i + size], min(size, n - i)) for i in range(first, n, size)]
    out = np.concatenate(parts); first = n - len(out)
    for i in range(0, len(out), 32):
        a, b = log_softmax(np.asarray(ref[first + i:first + min(i + 32, len(out))])), log_softmax(out[i:i + 32]); kl.append((np.exp(a) * (a - b)).sum(1)); same.append(a.argmax(1) == b.argmax(1)); k = min(len(a), n - 1 - first - i); y = ids[first + i + 1:first + i + 1 + k]; a_.append(-a[np.arange(k), y]); b_.append(-b[np.arange(k), y])
    kl, a_, b_, same = map(np.concatenate, (kl, a_, b_, same)); print(f"passes of {size}: positions {first} to {n}: loss of the reference {a_.mean():.4f}, of the engine {b_.mean():.4f} (difference {(b_ - a_).mean():+.4f} +- {(b_ - a_).std() / len(a_) ** .5:.4f}), KL mean {kl.mean():.5f}, largest {kl.max():.3f}, same first choice {same.mean():.3f}", flush=True)
os._exit(0)
