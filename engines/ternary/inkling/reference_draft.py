"""A DFlash-2 drafter in plain NumPy, FP32: the reference for draft.h. For Inkling 2 Mini (huggingface.co/incoai/Inkling-2-Mini-DFlash2) or, with theta=1e7 and
cap=0, for Qwen 3.8 27B (huggingface.co/incoai/Qwen3.8-27B-DFlash2).

It guesses the seven tokens after the newest one, all at once. What it knows of the text are some states of the big model for every token before the newest
one. Inkling: the state before layer runs 5, 23 and 41 and the last one, after its norm. Which states, and that the embeddings go through the big model's norm,
is said by sglang_inkling_dflash2.py next to the drafter's weights and by SGLang's inkling2.py. Qwen: the states after layers 5, 19, 33, 47 and 61."""
import json, struct
import numpy as np
from reference import rms

HEADS, KV, HD, LAYERS, BLOCK, WINDOW, MASK, TOP, FEATURES = 32, 8, 128, 5, 8, 2048, 200056, 16, (9, 45, 81, 96)      # MASK, FEATURES: for Inkling; rows of reference.py's trace


class Tensors:
    """A safetensors file in BF16."""
    def __init__(self, path):
        with open(path, "rb") as f: n = struct.unpack("<Q", f.read(8))[0]; self.head = json.loads(f.read(n))
        self.head.pop("__metadata__", None); self.raw = np.memmap(path, np.uint8, "r", 8 + n)

    def __call__(self, name, rows=None):
        t = self.head[name]; assert t["dtype"] == "BF16"; a, b = t["data_offsets"]; w = self.raw[a:b].view(np.uint16).reshape(t["shape"]); w = w if rows is None else w[rows]
        return (w.astype(np.uint32) << 16).view(np.float32)


def rope(x, at, theta):
    """x: [n, heads, 128]; the pairs of dimensions are i and i + 64."""
    f = np.asarray(at)[:, None] * theta ** (-np.arange(0, HD, 2) / HD); c, s = np.cos(f)[:, None].astype(np.float32), np.sin(f)[:, None].astype(np.float32); a, b = x[..., :64], x[..., 64:]
    return np.concatenate([a * c - b * s, a * s + b * c], -1)


class Draft:
    def __init__(self, path, theta=10000.0, cap=30.0): self.t, self.kept, self.theta, self.cap = Tensors(path), {}, theta, cap
    def w(self, name):
        if name not in self.kept: self.kept[name] = self.t(name + ".weight" if name + ".weight" in self.t.head else name)
        return self.kept[name]

    def inject(self, features):
        """features [n, 4 or 5, D] of positions 0 .. n - 1: the keys and values of all layers."""
        n = len(features); x = rms(features.reshape(n, -1) @ self.w("fc").T) * self.w("hidden_norm"); out = []
        for l in range(LAYERS):
            b = f"layers.{l}.self_attn."; k = (x @ self.w(b + "k_proj").T).reshape(n, KV, HD); out.append((rope(rms(k) * self.w(b + "k_norm"), np.arange(n), self.theta), (x @ self.w(b + "v_proj").T).reshape(n, KV, HD)))
        return out

    def states(self, cache, first, mask):
        """The last states [7, D] of the seven guesses after the newest token, whose position is that after the cache. first, mask: embeddings after the norm."""
        D = len(first); n = len(cache[0][0]); at = n + np.arange(BLOCK); e = np.stack([first] + [mask] * (BLOCK - 1)); lo = max(0, n - WINDOW)
        def convolve(x, p, name, side):
            w = self.w(name + ".base_kernel")[side] + np.repeat((p @ self.w(name + ".kernel_projection").T).reshape(BLOCK, 2, 2, -1)[:, side], 16, -1); return w[:, 0] * x + w[:, 1] * np.concatenate([np.zeros((1, D), np.float32), x[:-1]])
        for l in range(LAYERS):
            b = f"layers.{l}."; a = b + "self_attn."; p = rms(e) * self.w(b + "input_layernorm"); x = convolve(p, p, b + "attention_conv", 0)
            q = rope(rms((x @ self.w(a + "q_proj").T).reshape(BLOCK, HEADS, HD)) * self.w(a + "q_norm"), at, self.theta); k = rope(rms((x @ self.w(a + "k_proj").T).reshape(BLOCK, KV, HD)) * self.w(a + "k_norm"), at, self.theta); v = (x @ self.w(a + "v_proj").T).reshape(BLOCK, KV, HD)
            k, v = (np.repeat(np.concatenate([old[lo:], new]), HEADS // KV, 1) for old, new in zip(cache[l], (k, v))); s = q.transpose(1, 0, 2) @ k.transpose(1, 2, 0) / np.float32(np.sqrt(HD)); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
            e = e + convolve((s @ v.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(BLOCK, -1) @ self.w(a + "o_proj").T, p, b + "attention_conv", 1)
            p = rms(e) * self.w(b + "post_attention_layernorm"); x = convolve(p, p, b + "mlp_conv", 0); g = x @ self.w(b + "mlp.gate_proj").T; e = e + convolve((g / (1 + np.exp(-g)) * (x @ self.w(b + "mlp.up_proj").T)) @ self.w(b + "mlp.down_proj").T, p, b + "mlp_conv", 1)
        return (rms(e) * self.w("norm"))[1:]

    def scores(self, states, logits, before):
        """The 16 best words of every guess by logits [7, words] (before tanh), and their scores after each of the words `before[level]`: lists of (words, [before, 16])."""
        out = []
        for l in range(BLOCK - 1):
            best = np.argsort(-logits[l], kind="stable")[:TOP]; h = self.w("candidate_selector.hidden_projection") @ states[l]; q, s = self.t("candidate_selector.predecessor_codebook", before[l] if before else best), self.t("candidate_selector.successor_codebook", best)
            z = logits[l][best] + (q * h) @ s.T; out.append((best, self.cap * np.tanh(z / self.cap) if self.cap else z))
        return out
