#!/usr/bin/env python3
"""Convert Muse Glimmer 1.5 INT4 and its DFlash-2 INT4 drafter to the engine's format, reading the checkpoints by HTTP ranges.

  python convert.py --lib libconvert.so --out DIR [--drafter-bits 3] [--plain] [--threads 4]

It needs 3 GB of memory. If it is interrupted, the same command goes on after the last matrix that was finished (progress.json).

The target is not re-quantised: the 4-bit codes, scales and offsets are the published ones, and the encoder decodes every double block again and
compares it. The drafter is rounded to 3 bits, and its twelve small BF16 matrices (convolution and selector projections) are stored as sums of two such
matrices, its two selector codebooks as INT8. The drafter only proposes tokens, so this changes how many of them are right, never the output.

Output: weights.bin       the target's matrices in the order of a pass, TABLED where it pays (smaller); the engine unpacks as many as memory allows
        drafter.bin       the drafter's matrices
        embed.bin         rows of the embedding table: 3328 bytes of codes, 26 FP16 scales, 26 FP16 offsets
        small.bin         float32 vectors (norms, convolution base kernels); books.bin: INT8 codebooks
        grids.bin         a copy of the file here: what the keys, values and queries of the global layers are like, for the cache of long contexts
        index.txt         where everything is: `mat|disk NAME CODE OUTPUTS INPUTS OFFSET BYTES GAP SIDE RECORDS` after the `file` it belongs to. The
                          matrices do not all fit into 14.3 GB, so the engine leaves some of those marked `disk` (the attention outputs, 14 MB each) in the
                          file and reads them again on every pass. How many depends on the memory and on the speed of the disk.
"""
import argparse, ctypes, json, os, shutil, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from checkpoint import DRAFT, TARGET, Checkpoint

PRE, D, F, V, LAYERS = "model.language_model.", 6656, 19968, 202048, 52
PACKED, TABLED, COARSE = 0, 1, 2                 # as in codes.h

ap = argparse.ArgumentParser()
ap.add_argument("--lib", required=True); ap.add_argument("--out", required=True); ap.add_argument("--revision", default="main")
ap.add_argument("--drafter-bits", type=int, default=3, choices=(3, 4), help="4: as published, 0.3 GB more. For computers with enough memory")
ap.add_argument("--plain", action="store_true", help="all matrices as PACKED: 0.5 GB more on the disk, and nothing to unpack when the engine loads. For computers whose memory holds them all")
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--layers", type=int, default=LAYERS, help="convert only the first layers (for tests)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
DRAFTER, EXACT = COARSE if a.drafter_bits == 3 else PACKED, PACKED if a.plain else TABLED


def rtn(w):
    """INT4 codes, FP16 scale and offset of a float matrix (groups of 256), and what is left over."""
    g = w.reshape(len(w), -1, 256); lo, hi = g.min(-1), g.max(-1); s = np.maximum((hi - lo) / 15, 2.0 ** -24).astype(np.float16); o = (lo / s.astype(np.float32)).astype(np.float16)
    q = np.clip(np.rint(g / s[..., None].astype(np.float32) - o[..., None].astype(np.float32)), 0, 15); r = g - (q + o[..., None].astype(np.float32)) * s[..., None].astype(np.float32)
    q = q.astype(np.uint8).reshape(len(w), -1); return [q[:, ::2] | q[:, 1::2] << 4, s.view(np.uint16), o.view(np.uint16)], r.reshape(w.shape)


class M(ctypes.Structure): _fields_ = [("p", ctypes.c_void_p), ("s", ctypes.c_void_p), ("o", ctypes.c_void_p)]
size = ctypes.c_size_t; lib = ctypes.CDLL(a.lib); lib.encode.restype = size
lib.encode.argtypes = [ctypes.POINTER(M), ctypes.c_int, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, size] + [ctypes.POINTER(size)] * 3
index, vectors, nsmall, out, total, finished = [], [], 0, None, {}, 0
buf = np.empty(760 << 20, np.uint8); PROGRESS = os.path.join(a.out, "progress.json"); WHAT = [a.revision, a.drafter_bits, a.plain, a.layers]


def reopen(name, size):
    f = open(os.path.join(a.out, name), "r+b"); f.truncate(size); f.seek(size); return f


if os.path.exists(PROGRESS) and (x := json.load(open(PROGRESS)))["what"] == WHAT:
    index, vectors, nsmall, finished, total = x["index"], x["vectors"], x["small"], x["jobs"], {int(k): n for k, n in x["total"].items()}
    small, out = reopen("small.bin", 4 * nsmall), reopen(x["file"], x["size"]) if x["file"] else None; print(f"going on after {finished} tensors")
else: small = open(os.path.join(a.out, "small.bin"), "wb")


def record(jobs):
    """What is on the disk now is complete up to this job."""
    for f in (small, out):
        if f: f.flush(); os.fsync(f.fileno())
    with open(PROGRESS + ".new", "w") as f: json.dump(dict(what=WHAT, jobs=jobs, index=index, vectors=vectors, small=nsmall, total=total, file=out and os.path.basename(out.name), size=out.tell() if out else 0), f)
    os.replace(PROGRESS + ".new", PROGRESS)


def file(name):
    global out
    if out: out.close()
    out = open(os.path.join(a.out, name), "wb"); index.append("file " + name)


def matrix(name, mats, code):
    """mats: matrices of equal shape whose strips alternate."""
    N, K = mats[0][0].shape[0], mats[0][0].shape[1] * 2; mats = [[np.ascontiguousarray(x) for x in m] for m in mats]
    c = (M * len(mats))(*[M(*[x.ctypes.data for x in m]) for m in mats]); places = [size(), size(), size()]             # gap, side, records
    encode = lambda code: lib.encode(c, len(mats), N, K, code, a.threads, buf.ctypes.data, buf.nbytes, *map(ctypes.byref, places))
    n = encode(code)
    if n == 0 and code == TABLED: code = PACKED; n = encode(code)             # too many rare symbols in one place
    assert n > 0, name
    index.append(" ".join(map(str, ["disk" if name[0] == "L" and name.endswith(".o") else "mat", name, code, N * len(mats), K, out.tell(), n] + [x.value for x in places])))
    out.write(buf[:n]); out.write(bytes(-n % 4096)); total[code] = total.get(code, 0) + n


def vector(name, x):
    global nsmall
    x = np.ascontiguousarray(x, np.float32).ravel(); vectors.append(f"vec {name} {x.size} {nsmall}"); small.write(x.tobytes()); nsmall += x.size


ck, dr = Checkpoint(TARGET, a.revision), Checkpoint(DRAFT, a.revision); print(f"{time.time()-t0:5.0f}s headers read", flush=True)
jobs = [(lambda: "weights.bin", file)]            # (loader, writer), loaded ahead by a few threads and written in order
for l in range(a.layers):
    p = f"{PRE}layers.{l}."
    for n, s in (("q", "self_attn.q_proj"), ("g", "self_attn.gate_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"), ("o", "self_attn.o_proj")):
        jobs.append((lambda s=p + s: [ck.int4(s)], lambda m, n=f"L{l}.{n}": matrix(n, m, EXACT)))
    jobs.append((lambda p=p: [ck.int4(p + "mlp.gate_proj"), ck.int4(p + "mlp.up_proj")], lambda m, n=f"L{l}.gu": matrix(n, m, EXACT)))
    jobs.append((lambda p=p: [ck.int4(p + "mlp.down_proj")], lambda m, n=f"L{l}.d": matrix(n, m, EXACT)))
    for n, s in (("n1", "input_layernorm"), ("n2", "post_attention_layernorm"), ("n3", "pre_feedforward_layernorm"), ("n4", "post_feedforward_layernorm")):
        jobs.append((lambda s=p + s + ".weight": ck.bf16(s), lambda x, n=f"L{l}.{n}": vector(n, x)))
jobs.append((lambda: ck.bf16(PRE + "norm.weight"), lambda x: vector("norm", x)))
jobs.append((lambda: [ck.int4("lm_head")], lambda m: matrix("head", m, EXACT)))

jobs.append((lambda: "drafter.bin", file)); jobs.append((lambda: [dr.int4("fc")], lambda m: matrix("D.fc", m, DRAFTER)))
jobs.append((lambda: dr.bf16("hidden_norm.weight"), lambda x: vector("D.hidden_norm", x)))
jobs.append((lambda: dr.bf16("norm.weight"), lambda x: vector("D.norm", x)))


def two_int4(name):
    def write(w):
        for i in (1, 2): m, w = rtn(w); matrix(f"{name}{i}", [m], DRAFTER)
    return write


for l in range(5):
    p = f"layers.{l}."
    jobs.append((lambda s=p + "attention_conv.kernel_projection.weight": dr.bf16(s), two_int4(f"D{l}.ca")))
    for n, s in (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"), ("o", "self_attn.o_proj")):
        jobs.append((lambda s=p + s: [dr.int4(s)], lambda m, n=f"D{l}.{n}": matrix(n, m, DRAFTER)))
    jobs.append((lambda s=p + "mlp_conv.kernel_projection.weight": dr.bf16(s), two_int4(f"D{l}.cm")))
    jobs.append((lambda p=p: [dr.int4(p + "mlp.gate_proj"), dr.int4(p + "mlp.up_proj")], lambda m, n=f"D{l}.gu": matrix(n, m, DRAFTER)))
    jobs.append((lambda p=p: [dr.int4(p + "mlp.down_proj")], lambda m, n=f"D{l}.d": matrix(n, m, DRAFTER)))
    for n, s in (("n1", "input_layernorm.weight"), ("n2", "post_attention_layernorm.weight"), ("qn", "self_attn.q_norm.weight"), ("kn", "self_attn.k_norm.weight"),
                 ("ba", "attention_conv.base_kernel"), ("bm", "mlp_conv.base_kernel")):
        jobs.append((lambda s=p + s: dr.bf16(s), lambda x, n=f"D{l}.{n}": vector(n, x)))
jobs.append((lambda: dr.bf16("candidate_selector.hidden_projection.weight"), two_int4("D.hp")))


def books():
    r = []
    for n in ("predecessor", "successor"):
        w = dr.bf16(f"candidate_selector.{n}_codebook"); s = np.abs(w).max(1) / 127; r.append((np.rint(w / np.maximum(s, 1e-12)[:, None]).astype(np.int8), s.astype(np.float32)))
    return r


def write_books(r):
    with open(os.path.join(a.out, "books.bin"), "wb") as f:
        for q, s in r: assert q.shape == (V, 256); f.write(q.tobytes()); f.write(s.tobytes())


def write_embed(m):
    q, s, o = m; assert q.shape == (V, D // 2)
    np.concatenate([q, s.view(np.uint8), o.view(np.uint8)], 1).tofile(os.path.join(a.out, "embed.bin"))


jobs.append((books, write_books)); jobs.append((lambda: ck.int4(PRE + "embed_tokens"), write_embed))
gate = threading.Semaphore(8)                   # at most eight loaded tensors in memory
with ThreadPoolExecutor(6) as ex:
    def load(f): gate.acquire(); return f()
    fut = [ex.submit(load, j[0]) for j in jobs[finished:]]
    for i, j in enumerate(jobs[finished:], finished):
        try: x = fut[i - finished].result()
        except Exception as e:                      # no connection: what is there stays, the next run goes on from here
            print("stopped:", e, "- the same command goes on from here"); sys.stdout.flush(); os._exit(1)
        j[1](x); fut[i - finished] = x = None; gate.release(); record(i + 1)
        if i % 44 == 43 or i + 1 == len(jobs): print(f"{time.time()-t0:5.0f}s {i+1}/{len(jobs)} tensors, {sum(total.values())/1e9:.2f} GB of codes", flush=True)
out.close(); small.close(); shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grids.bin"), a.out)
open(os.path.join(a.out, "index.txt"), "w").write("\n".join([f"layers {a.layers}"] + index + vectors) + "\n"); os.remove(PROGRESS)
print("bytes by code (packed, tabled, coarse):", [total.get(k, 0) for k in range(3)], "sum", sum(total.values()))
