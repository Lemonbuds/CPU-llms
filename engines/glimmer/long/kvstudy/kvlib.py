"""Tools for the study of key/value formats: the recordings of read_dump.py, exact attention over them, and the units of a saved 8-bit context."""
import numpy as np

HD, SLOTS, FAR = 128, 64, 512
SCORE = 1.44269504 / 11.3137085                 # log2(e) / sqrt(HD): scores are in powers of two, as in far.h
LN2 = 0.6931471805599453


def bf16(u):
    return (np.ascontiguousarray(u).astype(np.uint32) << 16).view(np.float32)


class Dump:
    """KV file of read_dump.py and, if given, the context that the same reading saved (its grids and 8-bit units)."""

    def __init__(self, kv, context=None, layers=13, cap=131072):
        size = layers * 2 * 8 * 2 * 8192
        m = np.memmap(kv, np.uint16, "r"); self.steps = m.size // size; self.kv = m[:self.steps * size].reshape(self.steps, layers, 2, 8, 2, 8192)
        self.n, self.layers, self.context, self.cap = self.steps * FAR, layers, context, cap
        if context:
            g = np.fromfile(context + "/recent.bin", np.float32, layers * 2 * 3 * HD).reshape(layers, 2, 3, HD)
            self.grid_k, self.grid_v, self.mean = g[:, :, 0], g[:, :, 1], g[:, :, 2]

    def keys(self, layer, head, steps=None):
        """[slots][HD] float32, as the model made them (normalised, the mean still in)."""
        x = np.ascontiguousarray(self.kv[:steps, layer, head, :, 0, :]); return bf16(x.reshape(-1, HD, SLOTS).transpose(0, 2, 1).reshape(-1, HD))

    def values(self, layer, head, steps=None):
        return bf16(np.ascontiguousarray(self.kv[:steps, layer, head, :, 1, :]).reshape(-1, HD))

    def units(self, layer, head, n=None):
        """The saved context's 8-bit keys and values as floats: (keys without the mean, values), [slots][HD]."""
        k, v = self.codes(layer, head, n); return k.astype(np.float32) / self.grid_k[layer, head], v.astype(np.float32) / self.grid_v[layer, head]

    def codes(self, layer, head, n=None):
        """The saved context's 8-bit keys and values as the integers they are, [slots][HD] int8."""
        n = self.n if n is None else n; u = n // SLOTS; per = self.cap // SLOTS * 2 * SLOTS * HD
        b = np.fromfile(self.context + "/global.bin", np.int8, u * 2 * SLOTS * HD, offset=(layer * 2 + head) * per).reshape(u, 2, SLOTS * HD)
        slot, i = np.meshgrid(np.arange(SLOTS), np.arange(HD), indexing="ij")
        kp = slot // 16 * 2048 + i // 64 * 1024 + i % 64 // 4 * 64 + slot % 16 * 4 + i % 4
        vp = i // 16 * 1024 + (slot // 4 % 4 * 4 + slot // 16) * 64 + i % 16 * 4 + slot % 4
        return b[:, 0, :][:, kp].reshape(-1, HD), b[:, 1, :][:, vp].reshape(-1, HD)


def records(path, layers=None):
    """Q file of read_dump.py: dicts with layer (model layer), head, side, n_ctx, border, w, i0, q, near (sum of values), near_total, out, total."""
    out = []; f = open(path, "rb")
    while True:
        h = np.fromfile(f, np.int32, 8)
        if len(h) < 8: break
        layer, head, side, n_ctx, border, w, i0, n = (int(x) for x in h); x = np.fromfile(f, np.float32, n * (3 * HD + 2))
        if len(x) < n * (3 * HD + 2): break
        if layers is not None and layer not in layers: continue
        q = x[:n * HD].reshape(n, HD); near = x[n * HD:n * (2 * HD + 1)].reshape(n, HD + 1); o = x[n * (2 * HD + 1):n * (3 * HD + 1)].reshape(n, HD)
        out.append(dict(layer=layer, head=head, side=side, n_ctx=n_ctx, border=border, w=w, i0=i0, q=q, near=near[:, :HD], near_total=near[:, HD], out=o, total=x[n * (3 * HD + 1):]))
    return out


def attend(kc, v, q, shift=None):
    """Sums over slots: kc [slots][HD] keys without the mean, v values, q [queries][HD]. Returns (sum of weight x value [queries][HD], sum of weights [queries]) in
    float64. shift: [slots or 1][queries], subtracted from the scores (powers of two)."""
    s = (kc @ q.T) * np.float32(SCORE)
    if shift is not None: s -= shift
    w = np.exp2(s); return (w.T @ v).astype(np.float64), w.sum(0, dtype=np.float64)
