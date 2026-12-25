"""The DFlash-2 drafter of Muse Glimmer 1.5 with 3 bits a weight, rounded on recorded features of the target.

  python drafter.py FEATURES OUT [--full .5 | --trained FILE.safetensors] [--blocks 48]

Meta published two drafters, in BF16 and in INT4, from two trainings: they differ by up to 45% in a matrix and are equally good. The mean of their weights is a
little better than either (--full: the share of the BF16 one). --trained takes another drafter instead: a local file with the published names, in BF16. As in
convert.py two sets of states go through the layers, one of the drafter as it is and one of the rounded drafter; every matrix is fitted again to the rounded
drafter's inputs, and rounded to a trellis code with error feedback on them.

FEATURES has for every text NAME.tok (int32: length of the prompt, length of the text, the tokens) and NAME.feat (float16 [tokens - 1, 5, 6656]: the target's
states after layers 2, 14, 26, 38 and 50), or, as the training of a drafter leaves them, NAME.json (n0: length of the prompt, tokens) and NAME.h (BF16
[tokens - 1, 6656]: these states after the drafter's first matrix and norm). From the second form that first matrix, D.fc, cannot be rounded: it is the same in a
drafter whose layers alone were trained, so take it from the last set. Every sixth text is held out. A draft is a block of 16 places, and errors at its first places count more, because the
later ones are used less often. OUT gets a file for every matrix, small.bin (the vectors), books.bin (the pair vectors) and states.pt (the last states)."""
import argparse, json, math, random, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from feedback import GROUP, explained, factor_, refined, ridge, rounded
from passes import BF16, HEAD, HEADS, HIDDEN, THREADS, WIDTH, Cross, Gram, Packed, mix, mix_moments, swiglu
from store import Store

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from checkpoint import get

FULL = "Muse-Glimmer-1.5-30B-assistant", "f8417c127ef82fd30337acd210ea2a89c9f9f65c"
INT4 = "Muse-Glimmer-1.5-30B-INT4-assistant", "1966a87abdb368b106ae19d1382667ecf6d0b928"
LAYERS, BLOCK, KEYS, PART = 5, 16, 8, 416           # KEYS: heads of keys and values; PART: directions of a state that share a number of the dynamic convolution
MASK = 201818                                       # the token of a place that is still to be drafted
MATRICES = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj", gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj",
                ca="attention_conv.kernel_projection", cm="mlp_conv.kernel_projection")
VECTORS = dict(n1="input_layernorm.weight", n2="post_attention_layernorm.weight", qn="self_attn.q_norm.weight", kn="self_attn.k_norm.weight",
               ba="attention_conv.base_kernel", bm="mlp_conv.base_kernel")
ROWS = 6144
FREQUENCIES = 1.0 / 500000.0 ** (torch.arange(0, HEAD, 2).float() / HEAD)
start_time = time.time()


def say(*words):
    print(f"{time.time() - start_time:6.1f} s ", *words, flush=True)


class Published:
    """A published drafter: tensors by HTTP ranges, INT4 matrices as floats."""

    def __init__(self, repo):
        self.repo = repo
        size = struct.unpack("<Q", self.read(0, 8))[0]
        self.base, self.head = 8 + size, json.loads(self.read(8, 8 + size))

    def read(self, a, e):
        return get(*self.repo, "model.safetensors", a, e)

    def raw(self, name):
        start, end = self.head[name]["data_offsets"]
        out = np.empty(end - start, np.uint8)
        step = 32 << 20

        def one(a):
            part = self.read(self.base + a, self.base + min(end, a + step))
            out[a - start:a - start + len(part)] = np.frombuffer(part, np.uint8)

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(one, range(start, end, step)))
        return torch.from_numpy(out)

    def tensor(self, name):
        if name in self.head:
            return self.raw(name).view(BF16).view(self.head[name]["shape"]).float()
        name = name.removesuffix(".weight")
        n, k = self.head[name + ".weight_packed"]["shape"]
        codes = self.raw(name + ".weight_packed").view(n, k)
        codes = torch.stack([codes & 15, codes >> 4], -1).view(n, -1, GROUP).float()
        scale, offset = (self.raw(f"{name}.weight_{x}").view(torch.float16).view(n, -1, 1).float() for x in ("scale", "offset"))
        return ((codes + offset) * scale).view(n, 2 * k)


class Local(Published):
    """The same from a file of this machine; `repo` is its path."""

    def read(self, a, e):
        with open(self.repo, "rb") as f:
            f.seek(a)
            return f.read(e - a)


class Mean:
    """What is rounded: the mean of the published drafters, or a trained one."""

    def __init__(self, share, trained=None):
        self.parts = [(Local(trained), 1)] if trained else [(Published(p), s) for p, s in ((FULL, share), (INT4, 1 - share)) if s]

    def tensor(self, name):
        return sum(p.tensor(name) * s for p, s in self.parts)

    def matrices(self, layer):
        return {k: self.tensor(f"layers.{layer}.{name}.weight").to(BF16) for k, name in MATRICES.items()}

    def vectors(self, layer):
        return {k: self.tensor(f"layers.{layer}.{name}") for k, name in VECTORS.items()}


class Texts:
    """All recorded texts one after the other: `context` places of features, and `places` places in blocks that begin at random places of the replies."""

    def __init__(self, folder, blocks):
        self.all, self.context, self.places, choice = [], 0, 0, random.Random(5)
        files = sorted(Path(folder).glob("*.tok"))
        self.ready = not files                       # the recordings have the inputs of the context, not the features that they are made from
        for f in files or sorted(Path(folder).glob("*.json")):
            if self.ready:
                x = json.loads(f.read_text())
                prompt, ids = x["n0"], x["tokens"]
                length = len(ids)
            else:
                prompt, length, *ids = np.fromfile(f, np.int32).tolist()
            at = sorted(choice.sample(range(prompt, length - 2), min(blocks, (length - 2 - prompt) // 2 * 2)))
            text = argparse.Namespace(features=f.with_suffix(".h" if self.ready else ".feat"), ids=np.array(ids), at=torch.tensor(at), length=length,
                                      context=slice(self.context, self.context + length - 1), blocks=slice(self.places, self.places + BLOCK * len(at)))
            self.all.append(text)
            self.context, self.places = text.context.stop, text.blocks.stop
        self.fit, self.held = ([t for i, t in enumerate(self.all) if (i % 6 == 5) == held] for held in (False, True))

    def features(self, text):
        if self.ready:
            return torch.from_file(str(text.features), size=(text.length - 1) * WIDTH, dtype=BF16).view(-1, WIDTH)
        x = np.fromfile(text.features, np.float16).reshape(text.length - 1, -1)
        return torch.from_numpy(x).float().to(BF16)

    def distance(self, x, y, axis):
        apart = sum(float((x[getattr(t, axis)].float() - y[getattr(t, axis)].float()).pow(2).sum()) for t in self.held)
        return apart / sum(float(y[getattr(t, axis)].float().pow(2).sum()) for t in self.held)


def rms(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


def rope(x, position):
    angle = position[..., None].float() * FREQUENCIES
    c, s, u, v = angle.cos(), angle.sin(), x[..., :HEAD // 2], x[..., HEAD // 2:]
    return torch.cat([u * c - v * s, v * c + u * s], -1)


def convolved(x, base, dynamic, side):
    """Every place of a block with the one before it. x [blocks, 16, 6656], base [2, 2, 6656], dynamic [blocks, 16, 2, 2, 416]; side: before or after the matrices."""
    kernel = base[side] + dynamic[:, :, side].repeat_interleave(WIDTH // PART, -1)
    y = kernel[:, :, 0] * x
    y[:, 1:] += kernel[:, 1:, 1] * x[:, :-1]
    return y


def bf16(x):
    return x.to(BF16).contiguous()


def entered(kernel, weight, base, states):
    """The inputs of the attention or of the MLP, and the dynamic part of its convolution."""
    x = rms(states.float()) * weight
    dynamic = kernel(bf16(x)).float().view(-1, BLOCK, 2, 2, PART)
    return bf16(convolved(x.view(-1, BLOCK, WIDTH), base, dynamic, 0).view(-1, WIDTH)), dynamic


def added(states, y, base, dynamic):
    return bf16(states.float() + convolved(y.float().view(-1, BLOCK, WIDTH), base, dynamic, 1).view(-1, WIDTH))


def attention(m, v, x, context, at):
    """Blocks that begin at the places `at` of one text see its context before them, and themselves. Returns the inputs of o."""
    n, length = len(at), int(at.max())
    context = context[:length].contiguous()
    keys = rope(rms(m["k"](context).float().view(length, KEYS, HEAD)) * v["kn"], torch.arange(length)[:, None])
    values = m["v"](context).float().view(length, KEYS, HEAD)
    places = (at[:, None] + torch.arange(BLOCK))[:, :, None]
    q = rope(rms(m["q"](x).float().view(n, BLOCK, HEADS, HEAD)) * v["qn"], places).view(n, BLOCK, KEYS, -1, HEAD).permute(2, 0, 1, 3, 4).reshape(KEYS, n, -1, HEAD)
    own_keys = rope(rms(m["k"](x).float().view(n, BLOCK, KEYS, HEAD)) * v["kn"], places).permute(2, 0, 3, 1)
    own_values = m["v"](x).float().view(n, BLOCK, KEYS, HEAD).permute(2, 0, 1, 3)
    far = torch.bmm(q.reshape(KEYS, -1, HEAD), keys.permute(1, 2, 0)).view(KEYS, n, -1, length)
    far.masked_fill_((torch.arange(length)[None] >= at[:, None])[None, :, None], -1e30)
    p = torch.softmax(torch.cat([far, torch.matmul(q, own_keys)], -1).div_(math.sqrt(HEAD)), -1)
    y = torch.bmm(p[..., :length].reshape(KEYS, -1, length), values.permute(1, 0, 2)).view(KEYS, n, -1, HEAD) + torch.matmul(p[..., length:], own_values)
    return bf16(y.view(KEYS, n, BLOCK, -1, HEAD).permute(1, 2, 0, 3, 4).reshape(-1, HEADS * HEAD))


class Rounding:
    def __init__(self, a):
        self.a, self.texts, self.source, self.store = a, Texts(a.features, a.blocks), Mean(a.full, a.trained), Store(a.out)
        n = self.texts.places
        self.weight = torch.tensor([0.5] + [a.slope ** i for i in range(BLOCK - 1)]).sqrt().repeat(n // BLOCK)[:, None]
        self.fit = torch.zeros(n, dtype=torch.bool)
        for t in self.texts.fit:
            self.fit[t.blocks] = True
        self.parts = [slice(i, min(n, i + ROWS)) for i in range(0, n, ROWS)]
        self.gains = {}
        say(len(self.texts.all), "texts,", self.texts.context, "places of context,", n // BLOCK, "blocks")

    def moments(self, inputs, outputs, pairs):
        """The means of x x^T and x y^T over the calibration places, and x and y of the held-out ones. pairs: x and y of a part."""
        h, c, held = Gram(inputs), Cross(inputs, outputs), ([], [])
        for part in self.parts:
            x, y = (z.float() * self.weight[part] for z in pairs(part))
            use = self.fit[part]
            h.add(bf16(x[use]))
            c.add(bf16(x[use]), bf16(y[use]))
            for to, z in zip(held, (x, y)):
                to.append(bf16(z[~use]))
        return h.mean(), c.mean(), [torch.cat(z) for z in held]

    def round(self, name, w, h, damp, apart=16, store=True):
        """3 bits everywhere, but for the matrix of the features (4 bits: `apart` 0). Returns the values, for mixed inputs, and the part with 4 bits. h is mixed in
        place: with the many inputs of down there is no room for a copy."""
        w, h, fine = mix(w.clone().contiguous()), mix_moments(h), 0 if apart else w.shape[1] // GROUP
        values, four, three = rounded(w, factor_(h.clone(), damp), fine, apart or 16)
        values = refined(w, values, h, damp, four, three, apart or 16)
        if store:
            self.store.write(name, *w.shape, *(four if fine else three))
        return values, four

    def twice(self, name, w):
        """A small matrix as the sum of two with 3 bits: the second one rounds what the first one leaves."""
        w, total = mix(w.float().contiguous()), 0
        for i in "12":
            values, _, three = rounded(w - total, torch.eye(w.shape[1]), 0)
            self.store.write(name + i, *w.shape, *three)
            total = total + values
        return Packed(total, mixed=True)

    def context(self):
        """The inputs of the context's keys and values."""
        texts = self.texts
        if texts.ready:
            self.original_context = self.new_context = torch.cat([texts.features(t) for t in texts.all])
        else:
            self.round_context()
        h = Gram(WIDTH)
        for t in texts.fit:
            h.add(self.new_context[t.context])
        self.context_moments = h.mean()
        self.context_moments *= 0.75 / float(torch.diagonal(self.context_moments).mean())       # three quarters of all keys and values

    def round_context(self):
        """One matrix makes them from the features of five layers."""
        texts, w, norm = self.texts, self.source.tensor("fc.weight"), self.source.tensor("hidden_norm.weight")
        exact, grams = Packed(w), [Gram(WIDTH) for _ in range(5)]
        self.original_context, self.new_context = (torch.empty(texts.context, WIDTH, dtype=BF16) for _ in range(2))
        for t in texts.all:
            x = texts.features(t)
            y = exact(x).float()
            self.original_context[t.context] = bf16(rms(y) * norm)
            if t in texts.fit:
                f = torch.rsqrt(y.pow(2).mean(1, keepdim=True))
                for g, part in zip(grams, x.split(WIDTH, 1)):
                    g.add(bf16(part.float() * f))
        parts = [self.round("", w[:, i * WIDTH:(i + 1) * WIDTH].contiguous(), g.mean(), self.a.damp, apart=0, store=False) for i, g in enumerate(grams)]
        self.store.write("D.fc", *w.shape, *(torch.cat(x) for x in zip(*(four for _, four in parts))))
        new = Packed(torch.cat([v for v, _ in parts], 1), mixed=True)
        for t in texts.all:
            self.new_context[t.context] = bf16(rms(new(texts.features(t)).float()) * norm)
        say(f"context: distance {texts.distance(self.new_context, self.original_context, 'context'):.5f}")

    def first(self, table):
        """The states of all blocks before the first layer: the last token of the context, and 15 places to fill."""
        rows = np.memmap(table, np.uint8, "r").reshape(-1, WIDTH + 64)

        def embedding(ids):
            r = np.array(rows[ids])
            scale = np.frombuffer(r[:, WIDTH:WIDTH + 2 * WIDTH // GROUP].tobytes(), np.float16).reshape(len(r), -1, 1).astype(np.float32)
            return bf16(torch.from_numpy((r[:, :WIDTH].view(np.int8).astype(np.float32).reshape(len(r), -1, GROUP) * scale).reshape(len(r), WIDTH)))

        states = embedding([MASK]).expand(self.texts.places, WIDTH).clone()
        for t in self.texts.all:
            states[t.blocks][::BLOCK] = embedding(t.ids[t.at.numpy()])
        return states

    def layer(self, l, original, new):
        a, texts, name = self.a, self.texts, f"D{l}."
        v, w, gains = self.source.vectors(l), self.source.matrices(l), {}
        exact, ours = {k: Packed(x) for k, x in w.items()}, {}
        for k in ("ca", "cm"):
            ours[k] = self.twice(name + k, w[k])
        shape = texts.places, WIDTH
        blocks = texts.places // BLOCK, BLOCK, 2, 2, PART
        x0, x1, k0, k1 = torch.empty(shape, dtype=BF16), torch.empty(shape, dtype=BF16), torch.empty(blocks), torch.empty(blocks)
        in_blocks = lambda part: slice(part.start // BLOCK, part.stop // BLOCK)

        def enter(kernel, weight, base):
            for part in self.parts:
                x0[part], k0[in_blocks(part)] = entered(exact[kernel], v[weight], v[base], original[part])
                x1[part], k1[in_blocks(part)] = entered(ours[kernel], v[weight], v[base], new[part])

        def corrected(k, h, c, held, strength, w):
            fit = ridge(h, c, strength)
            gains[k] = explained(*held, fit)
            return fit

        # the inputs of the attention
        enter("ca", "n1", "ba")
        h, c, held = self.moments(WIDTH, WIDTH, lambda p: (x1[p], x0[p].float() - x1[p].float()))
        q = w["q"].float()
        if l:
            q = q + q @ corrected("q", h, c, held, a.ridge, q)
        both = self.context_moments + h * (0.25 / float(torch.diagonal(h).mean()))
        ours["q"] = Packed(self.round(name + "q", q, h, a.damp)[0], mixed=True)
        for k in "kv":
            ours[k] = Packed(self.round(name + k, w[k].float(), both.clone(), a.damp)[0], mixed=True)
        del both, c, h, held

        # its output; from here on the errors count by the size of the states that they are added to
        z0, z1 = (torch.empty(texts.places, HEADS * HEAD, dtype=BF16) for _ in range(2))
        for t in texts.all:
            z0[t.blocks] = attention(exact, v, x0[t.blocks].contiguous(), self.original_context[t.context], t.at)
            z1[t.blocks] = attention(ours, v, x1[t.blocks].contiguous(), self.new_context[t.context], t.at)
        plain = self.weight
        self.weight = plain * torch.rsqrt(original.float().pow(2).mean(1, keepdim=True))
        h, c, held = self.moments(HEADS * HEAD, WIDTH, lambda p: (z1[p], exact["o"](z0[p].contiguous()).float() - exact["o"](z1[p].contiguous()).float()))
        o = w["o"].float() + corrected("o", h, c, held, a.ridge_output, w["o"])
        ours["o"] = Packed(self.round(name + "o", o, h, a.damp)[0], mixed=True)
        for p in self.parts:
            original[p] = added(original[p], exact["o"](z0[p].contiguous()), v["ba"], k0[in_blocks(p)])
            new[p] = added(new[p], ours["o"](z1[p].contiguous()), v["ba"], k1[in_blocks(p)])
        del z0, z1, c, h, held
        half = texts.distance(new, original, "blocks")

        # the inputs of the MLP, and what every hidden unit carries
        self.weight = plain * torch.rsqrt(original.float().pow(2).mean(1, keepdim=True))
        enter("cm", "n2", "bm")
        carried = torch.zeros(HIDDEN)
        for p in self.parts:
            x = x0[p][::7].contiguous()
            carried += (swiglu(exact["gate"](x), exact["up"](x)).float() * self.weight[p][::7]).pow_(2).sum(0)
        order = torch.argsort(carried * w["down"].float().pow(2).sum(0), descending=True)
        h, c, held = self.moments(WIDTH, WIDTH, lambda p: (x1[p], x0[p].float() - x1[p].float()))
        fit = corrected("gu", h, c, held, a.ridge, None)
        both = torch.empty(2 * HIDDEN, WIDTH)        # a row of gate, then the same one of up
        for i, k in enumerate(("gate", "up")):
            x = w[k][order].float()
            both[i::2] = x + x @ fit
        del c, fit, held, x, w["gate"], w["up"]
        values = self.round(name + "gu", both, h, a.damp, apart=1)[0]
        ours["gate"], ours["up"] = Packed(values[::2], mixed=True), Packed(values[1::2], mixed=True)
        del both, h, values

        # the inputs of down
        down = w["down"][:, order].float()
        sorted_, hidden = Packed(down), lambda m, x: swiglu(m["gate"](x.contiguous()), m["up"](x.contiguous()))

        def pairs(p):
            x = hidden(ours, x1[p])
            return x, exact["down"](hidden(exact, x0[p])).float() - sorted_(x).float()

        h, c, held = self.moments(HIDDEN, WIDTH, pairs)
        down += corrected("down", h, c, held, a.ridge_down, None)
        del c, held
        ours["down"] = Packed(self.round(name + "d", down, h, a.damp_down)[0], mixed=True)
        del down, h
        for p in self.parts:
            original[p] = added(original[p], exact["down"](hidden(exact, x0[p])), v["bm"], k0[in_blocks(p)])
            new[p] = added(new[p], ours["down"](hidden(ours, x1[p])), v["bm"], k1[in_blocks(p)])
        self.weight = plain
        say(f"layer {l}: distance on held-out texts {half:.5f} after the attention, {texts.distance(new, original, 'blocks'):.5f} after the layer; fits give",
            " ".join(f"{k} {x:.3f}" for k, x in gains.items()))
        return v

    def run(self):
        a, out = self.a, Path(self.a.out)
        self.context()
        original = self.first(a.embeddings)
        new, vectors = original.clone(), {"D.hidden_norm": self.source.tensor("hidden_norm.weight"), "D.norm": self.source.tensor("norm.weight")}
        for l in range(LAYERS):
            vectors.update({f"D{l}.{k}": x for k, x in self.layer(l, original, new).items()})
        self.twice("D.hp", self.source.tensor("candidate_selector.hidden_projection.weight"))
        last = bf16(rms(new.float()) * vectors["D.norm"])
        torch.save(last, out / "states.pt")

        # the vectors take their places in a copy of the base's small.bin
        small, places = np.fromfile(a.base / "small.bin", np.float32), {}
        for line in (x.split() for x in open(a.base / "index.txt")):
            if line[0] == "vec":
                places[line[1]] = int(line[3])
        for name, x in vectors.items():
            small[places[name]:places[name] + x.numel()] = x.numpy().ravel()
        small.tofile(out / "small.bin")
        with open(out / "books.bin", "wb") as f:
            for name in ("predecessor", "successor"):
                x = self.source.tensor(f"candidate_selector.{name}_codebook").numpy()
                scale = np.abs(x).max(1) / 127
                np.rint(x / np.maximum(scale, 1e-12)[:, None]).astype(np.int8).tofile(f)
                scale.astype(np.float32).tofile(f)
        say(f"done, {self.store.bytes / 1e9:.3f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features")
    ap.add_argument("out")
    ap.add_argument("--base", type=Path, required=True, help="a complete weights directory, for the places of the vectors")
    ap.add_argument("--embeddings", required=True, help="embed8.bin")
    ap.add_argument("--full", type=float, default=0.5)
    ap.add_argument("--trained", help="a drafter in BF16 to round instead of the published ones")
    ap.add_argument("--blocks", type=int, default=48, help="of every text")
    ap.add_argument("--slope", type=float, default=0.9, help="what a place of a block counts against the one before")
    ap.add_argument("--damp", type=float, default=0.03)
    ap.add_argument("--damp-down", type=float, default=0.05)
    ap.add_argument("--ridge", type=float, default=0.3)
    ap.add_argument("--ridge-output", type=float, default=1.0)
    ap.add_argument("--ridge-down", type=float, default=1.0)
    torch.set_num_threads(THREADS)
    torch.set_grad_enabled(False)
    Rounding(ap.parse_args()).run()
