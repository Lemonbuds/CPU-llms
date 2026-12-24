#!/usr/bin/env python3
"""A context for the engine's 16-bit cache (compact = 0, weights without the drafter) from the recordings of read_dump.py, with the old slots of the global
layers passed through a key/value format first. The engine's float attention then shows what a format does to the whole model, with nothing else changed.

  python make_context.py KV CONTEXT OUT [--format NAME] [--n 115200]

CONTEXT: the directory that the reading saved at position n (its ring of the local layers, its newest global slots). Slots before the last multiple of 512
are the old ones and get the format; the newer ones stay as they are, as in far.h. --format bf16 changes nothing: the reference."""
import argparse, os, shutil, struct, sys
import numpy as np
from kvlib import *
import codecs_ as C

# A format: (keys without the mean, values, the head's grids) -> the keys and values that the model then sees. "far8" is not here: it takes the units that the
# engine itself saved.
def _unit(kb, vb): return lambda k, v, gk, gv: (C.unit(k, kb, gk)[0], C.unit(v, vb, gv)[0])


FORMATS = {
    "bf16": lambda k, v, gk, gv: (k, v),
    "fixed12": lambda k, v, gk, gv: (np.rint(k * gk * 16) / (gk * 16), np.rint(v * gv * 16) / (gv * 16)),      # the head's grid 16 times finer: a change far below the 8-bit one, to see what any small change does
    "fixed8": lambda k, v, gk, gv: (np.rint(k * gk) / gk, np.rint(v * gv) / gv),
    "shift8": lambda k, v, gk, gv: ((np.floor(k * gk) + .5) / gk, (np.floor(v * gv) + .5) / gv),                  # the same step as 8 bits, the levels half a step aside: errors as large, but other ones
    "fixed7": lambda k, v, gk, gv: (np.rint(k * gk / 2) * 2 / gk, np.rint(v * gv / 2) * 2 / gv),
    "fixed6": lambda k, v, gk, gv: (np.rint(k * gk / 4) * 4 / gk, np.rint(v * gv / 4) * 4 / gv),
    "fixed5": lambda k, v, gk, gv: (np.rint(k * gk / 8) * 8 / gk, np.rint(v * gv / 8) * 8 / gv),
    "fixed4": lambda k, v, gk, gv: (np.rint(k * gk / 16) * 16 / gk, np.rint(v * gv / 16) * 16 / gv),
    "time32x4": lambda k, v, gk, gv: (C.block(k, 4, 32)[0], C.block(v, 4, 32)[0]),
    "time64x4": lambda k, v, gk, gv: (C.block(k, 4, 64)[0], C.block(v, 4, 64)[0]),
    "time64x5": lambda k, v, gk, gv: (C.block(k, 5, 64)[0], C.block(v, 5, 64)[0]),
    "time64x6": lambda k, v, gk, gv: (C.block(k, 6, 64)[0], C.block(v, 6, 64)[0]),
    "vector4": lambda k, v, gk, gv: (C.token(k, 4)[0], C.token(v, 4)[0]),
    "kivi4": lambda k, v, gk, gv: (C.block(k, 4, 32)[0], C.token(v, 4, 32, "minrange")[0]),
    "unit4": _unit(4, 4), "unit5": _unit(5, 5), "unit6": _unit(6, 6), "unit5-4": _unit(5, 4), "unit4-5": _unit(4, 5), "unit6-4": _unit(6, 4), "unit6-5": _unit(6, 5), "unit5-6": _unit(5, 6), "unit4-6": _unit(4, 6),
}


def to_bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32); return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)       # round to nearest even, as VCVTNE2PS2BF16


def chunks(k, v):
    """[slots][HD] keys and values, slots a multiple of 32, in the layout of the engine's 16-bit cache: [chunk of 32 slots][8192] uint16."""
    n = len(k) // 32; kk = to_bf16(k).reshape(n, 2, 16, 64, 2).transpose(0, 1, 3, 2, 4).reshape(n, 4096); vv = to_bf16(v).reshape(n, 16, 2, HD).transpose(0, 1, 3, 2).reshape(n, 4096)
    return np.concatenate([kk, vv], 1)


def newest(context, layers, first, n):
    """Keys and values [head][n - first][HD] of slots first..n-1 from the BF16 ring of a saved 8-bit context."""
    size = os.path.getsize(context + "/recent.bin"); at = 4096 * (layers * 2 * 3 * HD * 4 // 4096 + 1); fresh = (size - at) // (layers * 2 * 2 * HD * 2)
    r = np.fromfile(context + "/recent.bin", np.uint16, offset=at).reshape(layers * 2, 2, fresh * HD); s = np.arange(first, n) % fresh
    k = r[:, 0].reshape(layers * 2, fresh // SLOTS, HD, SLOTS).transpose(0, 1, 3, 2).reshape(layers * 2, fresh, HD)[:, s]; v = r[:, 1].reshape(layers * 2, fresh, HD)[:, s]
    return bf16(k), bf16(v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("kv"); ap.add_argument("context"); ap.add_argument("out"); ap.add_argument("--format", default="bf16"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--cap", type=int, default=131072); ap.add_argument("--drafter-heads", type=int, default=40)
    ap.add_argument("--units", default="")       # for far8: the context whose global.bin has the 8-bit units, if CONTEXT is a checkpoint without one (the same slots, if no grid became coarser since)
    a = ap.parse_args(); d = Dump(a.kv, a.context); u = Dump(a.kv, a.units or a.context); st = list(struct.unpack("13i", open(a.context + "/state.bin", "rb").read(52))); n = a.n or st[1]; assert st[1] == n, (st[1], n); old = n // FAR * FAR; assert old <= d.n
    os.makedirs(a.out, exist_ok=True); layers_all = st[7]; local_heads = 2 * (layers_all - d.layers); nk, nv = newest(a.context, d.layers, old, n); pad = -n % 32; f = FORMATS.get(a.format)
    with open(a.out + "/global.bin", "wb") as g:
        for l in range(d.layers):
            for h in range(2):
                if a.format == "far8": k, v = u.units(l, h, old)
                else: k = d.keys(l, h, old // FAR) - d.mean[l, h]; v = d.values(l, h, old // FAR); k, v = f(k, v, d.grid_k[l, h], d.grid_v[l, h])
                k = k + d.mean[l, h]
                k = np.concatenate([k, nk[2 * l + h], np.zeros((pad, HD), np.float32)]); v = np.concatenate([v, nv[2 * l + h], np.zeros((pad, HD), np.float32)])
                g.seek((2 * l + h) * (a.cap // 32) * 16384); g.write(chunks(k, v).tobytes())
    # the ring of the local layers: the engine without the drafter has no drafter heads in a chunk
    ring = st[5]; old_stride = (local_heads + a.drafter_heads + 1) * 64 * HD - 32 * HD; new_stride = (local_heads + 1) * 64 * HD - 32 * HD
    x = np.fromfile(a.context + "/local.bin", np.uint16).reshape(ring // 32, old_stride); x[:, :new_stride].tofile(a.out + "/local.bin")
    shutil.copy(a.context + "/features.bin", a.out + "/features.bin"); st[9], st[10], st[11], st[12] = 16384, 0, 0, 0; open(a.out + "/state.bin", "wb").write(struct.pack("13i", *st))
    t = np.load(a.context + "/tokens.npy")[:n]; np.save(a.out + "/tokens.npy", t); print(a.out, a.format, n, "slots,", old, "old")
