"""Ternary Bonsai 2.5 27B (Qwen 3.8 27B with weights of three values) in plain NumPy, FP32, straight from the GGUF file: the reference for bonsai.cpp. Written
after modeling_qwen3_5.py of Transformers and runtime.py of the published loader. Everything is computed for all positions at once, without a cache.

usage: python -I reference.py MODEL.gguf TOKENS.npy OUT.npy [TRACE.npy]
OUT: the logits of all positions, [n, 248320]. TRACE: the state after every layer and the normalised last one, [65, n, 5120]"""
import ctypes, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from gguf_file import GGUF

LAYERS, D, FF, WORDS, HEADS, KV, HD, KEYS, VALUES, SIZE, EPS = 64, 5120, 17408, 248320, 24, 4, 256, 16, 48, 128, 1e-6


class Reference:
    def __init__(self, path, library=None):
        self.g = GGUF(path); self.lib = ctypes.CDLL(library or os.path.join(HERE, "plain.so")); at = 0; self.signs = {}
        for n in self.g.meta["prism.hadamard.sign_widths"]: self.signs[n] = np.array(self.g.meta["prism.hadamard.sign_values"][at:at + n], np.float32); at += n

    def matrix(self, name, first=0, count=None):
        """Rows [first, first + count) of a matrix in FP32."""
        sizes, kind, _ = self.g.tensors[name]; columns, rows = sizes[:2] if len(sizes) > 1 else (sizes[0], 1); count = rows if count is None else min(count, rows - first); raw = self.g.raw(name)
        if kind == 0: return raw[first * columns * 4:(first + count) * columns * 4].view(np.float32).reshape(count, columns)
        assert kind == 143; size = columns // 128 * 28; part = np.ascontiguousarray(raw[first * size:(first + count) * size]); out = np.empty((count, columns), np.float32)
        self.lib.plain_floats(part.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(count * columns), out.ctypes.data_as(ctypes.c_void_p)); return out

    def rotate(self, x, back=False):
        """What the folded matrices expect: x times signs, then the normalised Walsh-Hadamard transform of every 1024 values. back: the inverse."""
        s = self.signs[x.shape[-1]]; y = (x if back else x * s).reshape(-1, 1024); step = 1
        while step < 1024: y = y.reshape(-1, 2, step); y = np.concatenate([y[:, :1] + y[:, 1:], y[:, :1] - y[:, 1:]], 1); step *= 2
        y = y.reshape(x.shape) / np.float32(32); return y * s if back else y


def norm(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w
def unit(x): return x / np.sqrt((x * x).sum(-1, keepdims=True) + EPS)
def sigmoid(x): return 1 / (1 + np.exp(-x))
def silu(x): return x * sigmoid(x)


def run(r, tokens, say=print, trace=None):
    n = len(tokens); t0 = time.time(); x = r.rotate(np.concatenate([r.matrix("token_embd.weight", t, 1) for t in tokens]), back=True); place = np.arange(n, dtype=np.float32)
    turn = place[:, None] * (1e7 ** (-np.arange(32, dtype=np.float32) / 32)); cos, sin = np.cos(turn)[:, None], np.sin(turn)[:, None]; point = lambda a: a.ctypes.data_as(ctypes.c_void_p)

    def attention(b, h):
        z = r.rotate(h); q = (z @ r.matrix(b + "attn_q.weight").T).reshape(n, HEADS, 2 * HD); q, gate = q[..., :HD], q[..., HD:]; q = norm(q, r.matrix(b + "attn_q_norm.weight")[0])
        k = norm((z @ r.matrix(b + "attn_k.weight").T).reshape(n, KV, HD), r.matrix(b + "attn_k_norm.weight")[0]); v = (z @ r.matrix(b + "attn_v.weight").T).reshape(n, KV, HD)
        turned = lambda y: np.concatenate([y[..., :32] * cos - y[..., 32:64] * sin, y[..., 32:64] * cos + y[..., :32] * sin, y[..., 64:]], -1); q, k = turned(q), turned(k); out = np.empty((n, HEADS, HD), np.float32); later = np.triu(np.ones((n, n), bool), 1)
        for i in range(HEADS):
            s = q[:, i] @ k[:, i // (HEADS // KV)].T / 16; s[later] = -np.inf; s = np.exp(s - s.max(-1, keepdims=True)); out[:, i] = (s / s.sum(-1, keepdims=True)) @ v[:, i // (HEADS // KV)]
        return r.rotate((out * sigmoid(gate)).reshape(n, -1)) @ r.matrix(b + "attn_output.weight").T

    def delta(b, h):                                                                # in the file's order of value heads: head j of key head i is number 16 j + i
        z = r.rotate(h); y = z @ r.matrix(b + "attn_qkv.weight").T; w = r.matrix(b + "ssm_conv1d.weight"); past = np.concatenate([np.zeros((3, y.shape[1]), np.float32), y]); y = silu(sum(past[i:n + i] * w[:, i] for i in range(4)))
        q, k, v = unit(y[:, :2048].reshape(n, KEYS, SIZE)), unit(y[:, 2048:4096].reshape(n, KEYS, SIZE)), np.ascontiguousarray(y[:, 4096:].reshape(n, VALUES, SIZE))
        a = h @ r.matrix(b + "ssm_alpha.weight").T + r.matrix(b + "ssm_dt.bias")[0]; decay = np.exp(r.matrix(b + "ssm_a")[0] * np.logaddexp(0, a)).astype(np.float32); beta = sigmoid(h @ r.matrix(b + "ssm_beta.weight").T).astype(np.float32); out = np.empty((n, VALUES, SIZE), np.float32)
        r.lib.plain_delta(n, point(q), point(k), point(v), point(decay), point(beta), point(out)); gate = (z @ r.matrix(b + "attn_gate.weight").T).reshape(n, VALUES, SIZE)
        y = norm(out, r.matrix(b + "ssm_norm.weight")[0]) * silu(gate); return r.rotate(y.reshape(n, 3, KEYS, SIZE).transpose(0, 2, 1, 3).reshape(n, -1)) @ r.matrix(b + "ssm_out.weight").T

    for l in range(LAYERS):
        b = f"blk.{l}."; h = norm(x, r.matrix(b + "attn_norm.weight")[0]); x = x + (attention if l % 4 == 3 else delta)(b, h)
        z = r.rotate(norm(x, r.matrix(b + "post_attention_norm.weight")[0])); x = x + r.rotate(silu(z @ r.matrix(b + "ffn_gate.weight").T) * (z @ r.matrix(b + "ffn_up.weight").T)) @ r.matrix(b + "ffn_down.weight").T
        if trace is not None: trace.append(x)
        say(f"layer {l} {time.time() - t0:.0f} s, mean square {np.square(x).mean():.4f}, largest value {np.abs(x).max():.1f}", flush=True)
    last = norm(x, r.matrix("output_norm.weight")[0]); z = r.rotate(last)
    if trace is not None: trace.append(last)
    return np.concatenate([z @ r.matrix("output.weight", f, 8192).T for f in range(0, WORDS, 8192)], 1)


if __name__ == "__main__":
    trace = [] if len(sys.argv) > 4 else None; np.save(sys.argv[3], run(Reference(sys.argv[1]), np.load(sys.argv[2]), trace=trace).astype(np.float32))
    if trace: np.save(sys.argv[4], np.stack(trace).astype(np.float32))
