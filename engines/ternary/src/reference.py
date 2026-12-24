"""Maple-Preview in plain NumPy, FP32, straight from the GGUF file: the reference for maple.cpp. Written after the published modeling_maple.py.

usage: python -I reference.py MODEL.gguf TOKENS.npy OUT.npy    OUT: the logits of all positions, [n, 151936]"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_file import GGUF

LAYERS, D, HEADS, KV, HD, EXPERTS, CHOSEN, FF, WINDOW = 24, 2048, 16, 4, 128, 256, 8, 512, 512


def matrix(g, name, index=0):
    """One matrix of type TQ2_0, [rows, columns] in FP32; `index`: the expert."""
    sizes = g.tensors[name][0]; columns, rows = sizes[:2]; blocks = columns // 256; n = rows * blocks * 66
    raw = g.raw(name)[index * n:(index + 1) * n].reshape(rows, blocks, 66); scale = raw[:, :, 64:].copy().view(np.float16).astype(np.float32); code = raw[:, :, :64].reshape(rows, blocks, 2, 1, 32)
    w = (code >> np.array([0, 2, 4, 6], np.uint8)[:, None]) & 3                    # [rows, blocks, 2, 4, 32]: weight 128 j + 32 k + m
    return ((w.reshape(rows, blocks, 256).astype(np.float32) - 1) * scale).reshape(rows, columns)


def rms(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w


def run(g, tokens, say=print):
    n = len(tokens); x = np.frombuffer(g.raw("token_embd.weight"), np.float16)[:151936 * D].reshape(-1, D)[tokens].astype(np.float32); t0 = time.time()
    angle = np.arange(n)[:, None] * 10000.0 ** (-2 * np.arange(32) / 64); c, s = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    def turn(v): a, b = v[..., :32], v[..., 32:64]; return np.concatenate([a * c - b * s, b * c + a * s, v[..., 64:]], -1)
    i, j = np.arange(n)[:, None], np.arange(n)[None]
    for l in range(LAYERS):
        b = f"blk.{l}."; full = l % 4 == 3; f = lambda name: g.floats(b + name + ".weight"); y = rms(x, f("attn_norm"))
        heads = lambda name, count: (y @ matrix(g, b + name + ".weight").T).reshape(n, count, HD).transpose(1, 0, 2)
        q, k, v = rms(heads("attn_q", HEADS), f("attn_q_norm")), rms(heads("attn_k", KV), f("attn_k_norm")), heads("attn_v", KV)
        if not full: q, k = turn(q), turn(k)
        seen = (j <= i) & (full | (i - j <= WINDOW)); o = np.empty((n, HEADS, HD), np.float32)
        for h in range(HEADS):
            a = np.where(seen, q[h] @ k[h // 4].T / np.sqrt(HD), -np.inf); a = np.exp(a - a.max(-1, keepdims=True)); o[:, h] = a / a.sum(-1, keepdims=True) @ v[h // 4]
        x = x + o.reshape(n, D) @ matrix(g, b + "attn_output.weight").T; y = rms(x, f("ffn_norm")); r = y @ f("ffn_gate_inp").reshape(EXPERTS, D).T
        best = np.argsort(-r, 1, kind="stable")[:, :CHOSEN]; w = np.take_along_axis(r, best, 1); w = np.exp(w - w.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); add = np.zeros_like(x)
        for e in np.unique(best):
            p, rank = np.nonzero(best == e); z = y[p]; gate = np.minimum(z @ matrix(g, b + "ffn_gate_exps.weight", e).T, 7); up = np.clip(z @ matrix(g, b + "ffn_up_exps.weight", e).T, -7, 7)
            add[p] += w[p, rank][:, None] * ((gate / (1 + np.exp(-gate)) * up) @ matrix(g, b + "ffn_down_exps.weight", e).T)
        x = x + add; say(f"layer {l} {time.time() - t0:.0f} s, {len(np.unique(best))} experts, largest value {np.abs(x).max():.1f}, mean square {np.square(x).mean():.3f}", flush=True)
    return rms(x, g.floats("output_norm.weight")) @ np.frombuffer(g.raw("output.weight"), np.float16)[:151936 * D].reshape(-1, D).astype(np.float32).T


if __name__ == "__main__": np.save(sys.argv[3], run(GGUF(sys.argv[1]), np.load(sys.argv[2])).astype(np.float32))
