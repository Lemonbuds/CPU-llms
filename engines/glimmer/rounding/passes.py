"""Muse Glimmer's layers over all calibration texts at once: products on AMX (kernels/products.cpp, products8.cpp), attention, norms, and sums over tokens.

States are [tokens, 6656] in BF16 for all texts one after the other; `Layout` knows where each text lies. Every step takes and gives BF16 rows."""
import ctypes
from pathlib import Path

import numpy as np
import torch

WIDTH, HIDDEN, HEADS, HEAD, WINDOW = 6656, 19968, 32, 128, 2048
BF16, THREADS = torch.bfloat16, 4
MATRICES = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", g="self_attn.gate_proj", o="self_attn.o_proj",
                gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj")
# before and after the attention, before and after the MLP; each with its epsilon
NORMS = dict(a=("input_layernorm", 1e-5), b=("post_attention_layernorm", 1e-8), c=("pre_feedforward_layernorm", 1e-5), d=("post_feedforward_layernorm", 1e-8))

here = Path(__file__).resolve().parent
P, L, I, F = ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_float
products, products8 = (ctypes.CDLL(str(here / f"lib{name}.so")) for name in ("products", "products8"))
products.pack.argtypes = [P, L, L, P, I]
products.mm.argtypes = [P, L, L, P, L, P, I]
products.norms.argtypes = [P, L, L, P, F, P, P, I]
products.swiglu.argtypes = [P, P, L, P, I]
products.scale.argtypes = [P, P, P, L, L, P, I]
products.missing.argtypes = [P, P, P, P, P, L, L, P, I]
products.inverse_rms.argtypes = [P, L, L, P, I]
products.units.argtypes = [P, P, P, L, L, P, I]
products.attend.argtypes = [P, P, P, P, L, L, I, L, P, I]
products.take.argtypes = products.put.argtypes = [P, P, L, L, P, I]
products8.pack8.argtypes = [P, L, L, P, P, I]
products8.mm8.argtypes = [P, L, L, I, P, P, L, P, I]
products8.moments8.argtypes = [P, P, L, L, L, P, I]
products8.mirror.argtypes = [P, L, I]
products8.mix_rows.argtypes = products8.mix_rows16.argtypes = products8.mix_columns.argtypes = [P, L, L, I]


class Packed:
    """A matrix [outputs, inputs] ready for products, its weights and the activations rounded to 8 bits: twice as fast as BF16, and the squared error of the
    output is 1e-4 of its square, far below that of 3 or 4 bits. mixed: the weights are those for mixed inputs, and every product mixes the inputs it gets."""

    def __init__(self, weights, mixed=False):
        weights, self.mixed = weights.to(BF16).contiguous(), mixed
        self.outputs, self.inputs = weights.shape
        self.codes = torch.empty(self.outputs * self.inputs, dtype=torch.int8)
        self.scales = torch.empty(self.outputs * self.inputs // 256)
        products8.pack8(weights.data_ptr(), self.outputs, self.inputs, self.codes.data_ptr(), self.scales.data_ptr(), THREADS)

    def __call__(self, x):
        assert x.dtype == BF16 and x.is_contiguous() and x.shape[1] == self.inputs
        y = torch.empty(len(x), self.outputs, dtype=BF16)
        products8.mm8(x.data_ptr(), len(x), self.inputs, self.mixed, self.codes.data_ptr(), self.scales.data_ptr(), self.outputs, y.data_ptr(), THREADS)
        return y


def mix(x):
    """The rows of x, BF16 or not, mixed in place: in every group of 256 numbers a Hadamard transform of those that lie 16 apart, times 1/4. The engine does this to
    the inputs of a matrix in a trellis code before it rounds them to 8 bits, so that no single one sets the step of its group. It is its own inverse and symmetric:
    the weights for mixed inputs are the mixed rows of the weights."""
    assert x.is_contiguous()
    (products8.mix_rows16 if x.dtype == BF16 else products8.mix_rows)(x.data_ptr(), len(x), x.shape[1], THREADS)
    return x


def mix_moments(h):
    """The mean of x x^T for mixed inputs, in place."""
    products8.mix_columns(h.data_ptr(), len(h), len(h), THREADS)
    return mix(h)


class Exact:
    """The same in BF16, for reference values."""

    def __init__(self, weights):
        weights = weights.to(BF16).contiguous()
        self.outputs, self.inputs = weights.shape
        self.values = torch.empty(self.outputs * self.inputs, dtype=BF16)
        products.pack(weights.data_ptr(), self.outputs, self.inputs, self.values.data_ptr(), THREADS)

    def __call__(self, x):
        assert x.dtype == BF16 and x.is_contiguous() and x.shape[1] == self.inputs
        y = torch.empty(len(x), self.outputs, dtype=BF16)
        products.mm(x.data_ptr(), len(x), self.inputs, self.values.data_ptr(), self.outputs, y.data_ptr(), THREADS)
        return y


def take(x, places):
    """x[places] for the rows of BF16 states, copied by all threads."""
    places = places.contiguous()
    y = torch.empty(len(places), x.shape[1], dtype=BF16)
    products.take(x.data_ptr(), places.data_ptr(), len(places), x.shape[1], y.data_ptr(), THREADS)
    return y


def put(x, places, y):
    """x[places] = y"""
    places = places.contiguous()
    assert y.dtype == BF16 and y.is_contiguous() and y.shape == (len(places), x.shape[1])
    products.put(y.data_ptr(), places.data_ptr(), len(places), x.shape[1], x.data_ptr(), THREADS)
    return y


def norm(x, weight, epsilon, add=None):
    """RMS norm with the weight 1 + weight, plus `add`."""
    y, factor = torch.empty_like(x), (1 + weight.float()).contiguous()
    products.norms(x.data_ptr(), len(x), x.shape[1], factor.data_ptr(), epsilon, None if add is None else add.data_ptr(), y.data_ptr(), THREADS)
    return y


def scaled(x, factor, less=None):
    """(x - less) * factor, with a factor for every row."""
    y = torch.empty_like(x)
    products.scale(x.data_ptr(), None if less is None else less.data_ptr(), factor.data_ptr(), len(x), x.shape[1], y.data_ptr(), THREADS)
    return y


def missing(a, b, weight, y, factor):
    """(a - b) * weight - y * factor: a weight for every column, a factor for every row."""
    z = torch.empty_like(a)
    products.missing(a.data_ptr(), b.data_ptr(), weight.data_ptr(), y.data_ptr(), factor.data_ptr(), len(a), a.shape[1], z.data_ptr(), THREADS)
    return z


def inverse_rms(x):
    f = torch.empty(len(x), 1)
    products.inverse_rms(x.data_ptr(), len(x), x.shape[1], f.data_ptr(), THREADS)
    return f


def swiglu(gate, up):
    y = torch.empty_like(gate)
    products.swiglu(gate.data_ptr(), up.data_ptr(), gate.numel(), y.data_ptr(), THREADS)
    return y


def add_units(gate, up, factor, sums):
    """Adds to sums [5, hidden units] the squares over rows, each times its factor, of: what noise in a unit's gate and in its up does to its value, gate, up, and
    the value itself."""
    products.units(gate.data_ptr(), up.data_ptr(), factor.data_ptr(), len(gate), gate.shape[1], sums.data_ptr(), THREADS)


class Part:
    """A part of a text that is longer than a batch, from the token `before` on. The keys and values of the earlier parts are kept from one part to the next."""
    kept = {}

    def __init__(self, before, length):
        self.before, self.length = before, length


class Layout:
    """Where the texts lie in the flat arrays. `parts`: batches of about 8,192 tokens as (places, lengths of its texts), and the parts of longer texts as
    (places, Part), one after the other."""

    def __init__(self, texts, batch=8192):
        lengths = [len(t) for t in texts]
        self.start = np.cumsum([0] + lengths)
        self.ids = torch.tensor([t for text in texts for t in text])
        self.tokens = int(self.start[-1])
        span = lambda i: torch.arange(self.start[i], self.start[i + 1])
        self.parts, group = [], []
        by_length = sorted(range(len(texts)), key=lambda i: lengths[i])

        def close():
            if group:
                self.parts.append((torch.cat([span(i) for i in group]), [lengths[i] for i in group]))
                group.clear()

        for i in by_length:
            if lengths[i] > batch:
                continue
            if (len(group) + 1) * lengths[i] > batch:
                close()
            group.append(i)
        close()
        for i in by_length:
            if lengths[i] > batch:
                self.parts += [(span(i)[a:a + batch], Part(a, lengths[i])) for a in range(0, lengths[i], batch)]


def attention(q, k, v, g, lengths, local):
    """Gated attention [tokens, 4096]. local: only the last 2,048 tokens and with rotary positions; a global layer sees all of the text and has none."""
    out = torch.empty_like(q)
    if isinstance(lengths, Part):
        part = lengths
        new = lambda: torch.empty(part.length, k.shape[1], dtype=BF16)
        keys, values = Part.kept.setdefault(part.length, (new(), new()))
        end = part.before + len(q)
        keys[part.before:end], values[part.before:end] = k, v
        products.attend(q.data_ptr(), keys.data_ptr(), values.data_ptr(), g.data_ptr(), part.before, len(q), local, WINDOW, out.data_ptr(), THREADS)
        return out
    assert sum(lengths) == len(q) and max(lengths) <= WINDOW
    first = 0
    for n in lengths:
        products.attend(*(x.data_ptr() + 2 * first * x.shape[1] for x in (q, k, v, g)), 0, n, local, WINDOW, out.data_ptr() + 2 * first * out.shape[1], THREADS)
        first += n
    return out


def attend(matrices, x, lengths, layer):
    return attention(*(matrices[m](x) for m in "qkvg"), lengths, layer % 4 != 3)


def run_layer(states, after, matrices, norms, layer, layout):
    """The states after a layer from those before it. Both may be the same memory."""
    m, n = matrices, norms
    for places, lengths in layout.parts:
        h = take(states, places)
        h = norm(m["o"](attend(m, norm(h, *n["a"]), lengths, layer)), *n["b"], h)
        x = norm(h, *n["c"])
        put(after, places, norm(m["down"](swiglu(m["gate"](x), m["up"](x))), *n["d"], h))


class Gram:
    """The mean of x x^T over rows. Rows come in groups of 64; what does not fill one is left out."""

    def __init__(self, size):
        self.sum, self.rows = torch.zeros(size, size), 0

    def add(self, x):
        n = len(x) // 64 * 64
        x = x[:n].to(BF16).contiguous()
        products8.moments8(x.data_ptr(), x.data_ptr(), n, x.shape[1], x.shape[1], self.sum.data_ptr(), THREADS)
        self.rows += n

    def mean(self):
        products8.mirror(self.sum.data_ptr(), len(self.sum), THREADS)
        return self.sum.div_(self.rows)


class Cross:
    """The mean of x y^T over the same rows."""

    def __init__(self, inputs, outputs):
        self.sum, self.rows = torch.zeros(inputs, outputs), 0

    def add(self, x, y):
        n = len(x) // 64 * 64
        x, y = x[:n].to(BF16).contiguous(), y[:n].to(BF16).contiguous()
        products8.moments8(x.data_ptr(), y.data_ptr(), n, x.shape[1], y.shape[1], self.sum.data_ptr(), THREADS)
        self.rows += n

    def mean(self):
        return self.sum.div_(self.rows)
