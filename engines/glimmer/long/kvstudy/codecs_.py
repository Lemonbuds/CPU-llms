"""Formats for the keys and values of old slots, as functions from float arrays [slots][128] to what the format would give back and its bits per number.
Keys come without the mean of their head. Everything is simulated in float: this measures what a format does to attention, not how fast it is."""
import numpy as np

HD = 128


def _levels(bits): return 2 ** (bits - 1) - 1


def fixed(x, bits, margin=1.2, top=None):
    """One grid per dimension for all slots, wide enough for the largest number times margin (far.h with bits = 8)."""
    L = _levels(bits); step = margin * (np.abs(x).max(0) if top is None else top) / L; return np.clip(np.rint(x / step), -L, L) * step, bits


def fixed_rms(x, bits, reach=4.0):
    """One grid per dimension that reaches `reach` times its root mean square; larger numbers are cut off."""
    L = _levels(bits); step = reach * np.sqrt((x ** 2).mean(0)) / L; return np.clip(np.rint(x / step), -L, L) * step, bits


def block(x, bits, B=32, mode="minrange", meta=16):
    """A grid per dimension and block of B neighbouring slots. minrange: least number and range / (2^bits - 1), the document's proposal; sym: largest size."""
    n = len(x) // B * B; y = x[:n].reshape(-1, B, HD)
    if mode == "minrange":
        lo = y.min(1, keepdims=True); step = np.maximum(y.max(1, keepdims=True) - lo, 1e-12) / (2 ** bits - 1); z = lo + np.rint((y - lo) / step) * step; m = 2 * meta
    else:
        L = _levels(bits); step = np.maximum(np.abs(y).max(1, keepdims=True), 1e-12) / L; z = np.rint(y / step) * step; m = meta
    return np.concatenate([z.reshape(n, HD), x[n:]]), bits + m / B


def token(x, bits, G=128, mode="sym", meta=16):
    """A grid per slot and group of G neighbouring dimensions (G = 128: one scale per vector, the first INT8 cache; G = 32 minrange: KIVI's values)."""
    y = x.reshape(len(x), HD // G, G)
    if mode == "minrange":
        lo = y.min(2, keepdims=True); step = np.maximum(y.max(2, keepdims=True) - lo, 1e-12) / (2 ** bits - 1); z = lo + np.rint((y - lo) / step) * step; m = 2 * meta
    else:
        L = _levels(bits); step = np.maximum(np.abs(y).max(2, keepdims=True), 1e-12) / L; z = np.rint(y / step) * step; m = meta
    return z.reshape(x.shape), bits + m / G


def shift(x, bits, B=64, reach=4.0, per_dim=False, most=3):
    """A fine grid per dimension (reach times its root mean square), made coarser by a power of two for a block of B slots whose numbers do not fit: one
    shift for the whole block, or one per dimension. Nothing is cut off up to 2^most times the reach."""
    L = _levels(bits); step = reach * np.sqrt((x ** 2).mean(0)) / L; n = len(x) // B * B; y = x[:n].reshape(-1, B, HD) / step
    r = np.abs(y).max(1, keepdims=True) if per_dim else np.abs(y).max((1, 2), keepdims=True); s = 2.0 ** np.clip(np.ceil(np.log2(np.maximum(r / L, 1e-9))), 0, most)
    z = np.clip(np.rint(y / s), -L, L) * s * step; return np.concatenate([z.reshape(n, HD), x[n:]]), bits + (2 if per_dim else 2 / HD) / B


def lloyd(x, bits, sample=400000, rounds=25, seed=0):
    """One table of 2^bits levels for all dimensions, each divided by its root mean square: the least squared error that a fixed table can have (Lloyd-Max)."""
    rms = np.sqrt((x ** 2).mean(0)); z = x / rms; r = np.random.default_rng(seed); s = np.sort(r.choice(z.reshape(-1), min(sample, z.size), replace=False)); k = 2 ** bits
    c = s[((np.arange(k) + .5) / k * len(s)).astype(int)]
    for _ in range(rounds):
        e = np.searchsorted(s, (c[1:] + c[:-1]) / 2); e = np.concatenate([[0], e, [len(s)]]); c = np.array([s[e[i]:e[i + 1]].mean() if e[i + 1] > e[i] else c[i] for i in range(k)])
    i = np.searchsorted((c[1:] + c[:-1]) / 2, z); return c[i].astype(np.float32) * rms, bits


REACH = 119 / 127      # a packed cache keeps its grid that much coarser (far.h, LIMIT_PACKED), so that the levels of a unit stay bytes


def unit_levels(lo, st, c):
    """What far.h's decode() makes of code c: the least number, the low four bits through a table, and the step once for bit 4 and twice for bit 5."""
    return lo + (((c & 15) * st + 8) >> 4) + (c >> 4) * st


def unit(x, bits, g, B=64):
    """The packed units of far.h (pack_one, decode): codes of `bits` bits with a least number and a step for every dimension and block of 64 slots, both on
    the head's grid g, the step in sixteenths. The same integers as the C++ makes. Two bytes of tables for every dimension and block."""
    g = g * REACH; n = len(x) // B * B; y = (x[:n] * g).astype(np.float32).reshape(-1, B, HD); L = 2 ** bits - 1
    lo = np.clip(np.floor(y.min(1, keepdims=True)), -127, 127).astype(np.int32); st = np.clip(np.ceil((y.max(1, keepdims=True) - lo) * 16 / L), 1, 255).astype(np.int32)
    c = np.clip(np.rint((y - lo) * 16 / st), 0, L).astype(np.int32); best = unit_levels(lo, st, c); err = np.abs(y - best)
    for d in (-1, 1):                                                               # the nearest of the decoder's own levels: the neighbours of the nearest ideal one
        c2 = np.clip(c + d, 0, L); z = unit_levels(lo, st, c2); e = np.abs(y - z); take = e < err; best = np.where(take, z, best); err = np.where(take, e, err)
    return np.concatenate([best.reshape(n, HD) / g, x[n:]]).astype(np.float32), bits + 16 / B


def keep(x, bits=16): return x, bits
