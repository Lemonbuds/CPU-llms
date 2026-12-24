"""Inkling 2 Mini in plain NumPy, FP32, straight from the GGUF file: the reference for inkling.cpp. Written after inkling2.cpp and inkling2-loop.cpp of
TernaryNet's llama.cpp (branch inkling). Everything is computed for all positions at once, without a cache.

usage: python -I reference.py MODEL.gguf TOKENS.npy OUT.npy [TRACE.npy]
OUT: the logits of all positions, [n, 200058]. TRACE: the state after the attention and after the experts of all 48 layer runs and the last one, [97, n, 2304]"""
import ctypes, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from gguf_file import GGUF

LAYERS, D, HEADS, KV, HD, EXPERTS, CHOSEN, FF, WINDOW, REL, WORDS = 24, 2304, 24, 8, 128, 128, 8, 1152, 1024, 16, 200058
START, END, PASSES, BLOCK = 6, 18, 3, 6                                             # layers 6 to 17 run three times; a new stream of states starts at every sixth layer
CLIP, REL_CLIP, FLOOR, ALPHA, CAP = 22.627417, 8.0, 8192, 0.1, 30.0
BITS = {63: 28 / 128, 64: 40 / 128, 6: 22 / 32}


class Reference:
    def __init__(self, path, library=None):
        self.g = GGUF(path); self.lib = ctypes.CDLL(library or os.path.join(HERE, "plain.so")); self.kept = {}

    def matrix(self, name, index=0):
        """A matrix [rows, columns] in FP32; index: the expert."""
        sizes, kind, _ = self.g.tensors[name]; columns, rows = sizes[:2] if len(sizes) > 1 else (sizes[0], 1); n = rows * columns; raw = self.g.raw(name)
        if kind == 0: return raw[index * n * 4:(index + 1) * n * 4].view(np.float32).reshape(rows, columns)
        if kind == 30: w = np.zeros((n, 2), np.uint16); w[:, 1] = raw[:n * 2].view(np.uint16); return w.view(np.float32).reshape(rows, columns)
        size = int(n * BITS[kind]); part = np.ascontiguousarray(raw[index * size:(index + 1) * size]); out = np.empty((rows, columns), np.float32)
        self.lib.plain_floats(kind, part.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(n), out.ctypes.data_as(ctypes.c_void_p)); return out

    def w(self, name):                                                              # the small matrices, kept
        if name not in self.kept: self.kept[name] = self.matrix(name if name in self.g.tensors else name + ".weight")
        return self.kept[name]


def rms(x): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
def sigmoid(x): return 1 / (1 + np.exp(-x))


def mix(states, queries):
    """Every query [D] picks from the states [n, D] of the same position by attention: [n, queries, D]."""
    s = np.stack([rms(x) for x in states], 1); a = np.einsum("nsd,qd->nqs", s, queries) / np.sqrt(D); a = np.exp(a - a.max(-1, keepdims=True)); return np.einsum("nqs,nsd->nqd", a / a.sum(-1, keepdims=True), s)


def convolve(x, w, taps=None):
    """x + a sum over this and the last three positions, per channel; taps [n, heads, 4]: more weights, made from the input, lag 0 first."""
    n, c = x.shape; p = np.concatenate([np.zeros((3, c), np.float32), x]); y = x + sum(p[i:n + i] * w[:, i] for i in range(4))
    if taps is not None: y = y + sum(p[3 - lag:n + 3 - lag] * np.repeat(taps[:, :, lag], c // taps.shape[1], 1) for lag in range(4))
    return y / np.sqrt((8 if taps is not None else 4) + 1)


def hadamard(x, signs, n):
    """x times signs, then the normalised Walsh-Hadamard transform of every n values."""
    y = (x * signs).reshape(-1, n); step = 1
    while step < n: y = y.reshape(-1, 2, step); y = np.concatenate([y[:, :1] + y[:, 1:], y[:, :1] - y[:, 1:]], 1); step *= 2
    return y.reshape(x.shape) / np.float32(np.sqrt(n))


def clip(x, most): return x * np.minimum(1, most / (np.sqrt((x * x).sum(-1, keepdims=True)) + 1e-6))


def run(r, tokens, say=print, trace=None):
    n = len(tokens); w = r.w; t0 = time.time(); e = r.matrix("token_embd.weight"); x = rms(e[tokens]) * w("token_embd_norm")[0]; del e; blocks = []
    place = np.arange(n); distance = place[:, None] - place[None]; tau = (1 + ALPHA * np.log(np.maximum(1, (place + 1) / FLOOR))).astype(np.float32)

    def control(x, message, b, name):
        g = np.concatenate([rms(x), rms(message)], -1) @ w(f"{b}loop_{name}_ctrl_down").T
        return x - np.tanh(g @ w(f"{b}loop_{name}_ctrl_forget").T) * x + np.tanh(g @ w(f"{b}loop_{name}_ctrl_gain").T) * message

    def layer(l, x, blocks, messages=None):
        b = f"blk.{l}."; full = l % 6 == 5; before = x; norm = lambda y, name: rms(y) * w(b + name)[0]
        q = k = v = x
        if l: y = mix(blocks + [x], w(b + "attn_res_query")); q, k, v = (y[:, 0], y[:, 1], y[:, 2]) if full else (y[:, 0],) * 3
        if messages is not None: q, k, v = (control(y, messages[:, j], b, name) for j, (y, name) in enumerate(zip((q, k, v), "qkv")))
        q, k, v = (norm(q, "attn_q_inp_norm"), norm(k, "attn_k_inp_norm"), norm(v, "attn_v_inp_norm")) if full else (norm(y, "attn_norm") for y in (q, k, v))
        taps = (lambda y, name: (y @ w(b + name).T).reshape(n, KV, 4)) if full else (lambda y, name: None)
        Q = (q @ w(b + "attn_q").T).reshape(n, HEADS, HD) * w(b + "attn_q_clip"); Q = clip(Q, CLIP); R = clip((q @ w(b + "attn_rel").T).reshape(n, HEADS, REL) * w(b + "attn_rel_clip"), REL_CLIP)
        if full: Q, R = Q * tau[:, None, None], R * tau[:, None, None]
        K = clip(convolve(k @ w(b + "attn_k").T, w(b + "attn_k_conv"), taps(k, "attn_k_conv_proj")).reshape(n, KV, HD), CLIP); V = rms(convolve(v @ w(b + "attn_v").T, w(b + "attn_v_conv"), taps(v, "attn_v_conv_proj")).reshape(n, KV, HD))
        sink = q @ w(b + "attn_sink_proj").T; table = np.concatenate([R @ w(b + "attn_rel_bias").T, np.zeros((n, HEADS, 1), np.float32)], -1); out = np.empty((n, HEADS, HD), np.float32)
        seen = (distance >= 0) & (full | (distance < WINDOW)); at = np.where(seen & (distance < WINDOW), distance, WINDOW)
        for h in range(HEADS):
            s = np.where(seen, Q[:, h] @ K[:, h // 3].T / np.sqrt(HD) + np.take_along_axis(table[:, h], at, 1), -np.inf); t = sink[:, h:h + 1]; top = np.maximum(s.max(-1, keepdims=True), t)
            s = np.exp(s - top); out[:, h] = s @ V[:, h // 3] / (s.sum(-1, keepdims=True) + np.exp(t - top))
        y = convolve((out.reshape(n, -1) * sigmoid(q @ w(b + "attn_gate").T)) @ w(b + "attn_output").T, w(b + "attn_post_conv"))
        if l % BLOCK == 0: blocks.append(before); x = y
        else: x = before + y
        if trace is not None: trace.append(x)
        f = mix(blocks + [x], w(b + "ffn_res_query"))[:, 0]
        if messages is not None: f = control(f, messages[:, 3], b, "ffn")
        f = norm(f, "ffn_norm"); p = sigmoid(f @ w(b + "ffn_gate_inp").T); best = np.argsort(-(p + w(b + "exp_probs_b.bias")[0]), 1, kind="stable")[:, :CHOSEN]
        share = np.take_along_axis(p, best, 1); share = share / share.sum(1, keepdims=True) * 8; z = hadamard(f, w(b + "ffn_rot_lat_signs")[0], 256); add = np.zeros_like(x); used = np.unique(best)
        for c in used:
            row, rank = np.nonzero(best == c); g = z[row] @ r.matrix(b + "ffn_gate_up_exps.weight", c).T; g, u = g[:, :FF], g[:, FF:]
            a = 4 * np.tanh(g / 4) * sigmoid(g) * 25 * np.tanh(u / 25); add[row] += share[row, rank][:, None] * (hadamard(a, w(b + "ffn_rot_ff_signs")[0], 128) @ r.matrix(b + "ffn_down_exps.weight", c).T)
        x = x + convolve(add, w(b + "ffn_post_conv"))
        if trace is not None: trace.append(x)
        say(f"layer {l} {time.time() - t0:.0f} s, {len(used)} experts, mean square {np.square(x).mean():.4f}, largest value {np.abs(x).max():.1f}", flush=True); return x

    for l in range(START): x = layer(l, x, blocks)
    first, start = x, list(blocks); bank = None
    for turn in range(PASSES):
        if turn: bank = blocks[len(start) + 1:] + [x]; x, blocks = first, list(start)
        for l in range(START, END): x = layer(l, x, blocks, None if bank is None else mix(bank, w(f"blk.{l}.loop_msg_query")))
    for l in range(END, LAYERS): x = layer(l, x, blocks)
    last = rms(mix(blocks + [x], w("output_res_query"))[:, 0]) * w("output_norm")[0]
    if trace is not None: trace.append(last)
    return CAP * np.tanh(last @ r.matrix("output.weight")[:WORDS].T / CAP)


if __name__ == "__main__":
    trace = [] if len(sys.argv) > 4 else None; np.save(sys.argv[3], run(Reference(sys.argv[1]), np.load(sys.argv[2]), trace=trace).astype(np.float32))
    if trace: np.save(sys.argv[4], np.stack(trace).astype(np.float32))
