"""Muse Glimmer 1.5 from its BF16 original to 3 and 4 bits a weight, layer by layer.

  python convert.py texts.json.gz OUT [--start 16] [--resume] [--price .012]

Two sets of states of the same texts go through the layers: those of the original and those of the rounded model. Every matrix is first fitted again, so that
from the rounded model's inputs it gives what the original has at this place (a ridge regression towards its own weights), which takes back a part of all
earlier errors, and is then rounded with error feedback and coordinate descent on these inputs. Tokens count by 1 / rms of the output that is normalised next.

3 bits is the rule. A fourth bit goes where it saves the most: sensitivity.txt has what relative noise in every matrix costs in KL divergence, and a group of
256 hidden units (rows of gate and up, columns of down) or a whole attention matrix gets it if that saves more than `price` (KL x 1000) a megabyte. The hidden
units are sorted for this, the most important first. Rounding errors are estimated on held-out texts, because on the calibration texts themselves error
feedback looks up to 3.4 times better than it is.

Memory: 13 GB with 250,000 tokens; disk: 27 KB a token for the states, 0.22 GB a layer for the result and 2.4 GB for two layers of the original."""
import argparse, gzip, json, os, resource, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from feedback import GROUP, explained, factor_, mean_square, missed, refined, ridge, rounded, unexplained
from original import Fetch, embedded, tensors
from pack import available, wait_for
from passes import (BF16, HEADS, HEAD, HIDDEN, MATRICES, NORMS, THREADS, WIDTH, Cross, Gram, Layout, Packed, add_units, attend, here, inverse_rms, missing,
                    norm, put, run_layer, scaled, swiglu, take)
from store import Store

LAYERS = 52
# KL x 1000 of the whole model for noise of 1% in all matrices of a kind, measured by adding it; sensitivity.txt divides it among the layers
MEASURED = dict(q=6.33, k=12.63, v=7.32, g=16.80, o=16.82, gate=24.73, up=12.70, down=37.03)
# What rounding really costs, as a multiple of what the noise of sensitivity.txt predicts. The ratios between the matrices come from single ones of layers 26, 42 and
# 48, rounded alone: KL on 6,630 held-out tokens. The size comes from mixing the layers of two finished sets: layers 0 to 22 cost what was predicted, the later ones
# twice as much. The fits of later layers do not take that back: on texts that they have not seen it is 7%. Between EARLY and LATE the factor grows.
REAL = dict(q=1.2, k=2.0, v=2.0, g=2.0, o=1.8, gate=2.6, up=2.6, down=1.6)
EARLY, LATE = 17, 27
DESCENT = 0.9                                       # what coordinate descent leaves of the error
COARSE, FINE = 0.0310 * DESCENT, 0.0104 * DESCENT   # squared error of 3 and of 4 bits, in units of a group's mean square
SAVED = 1 - FINE / COARSE
JOINT = 0.82                                        # noise in gate and up together against the sum of both alone
THIRDS = 512                                        # rows of gate and up that share a choice of bits: 256 hidden units
start_time = time.time()


def say(*words):
    print(f"{time.time() - start_time:6.1f} s ", *words, flush=True)


def sensitivities():
    """By matrix and layer: what an error as large as the matrix itself costs, in KL x 1000. The noise of sensitivity.txt, smoothed over three neighbouring layers,
    times REAL."""
    rows = [line.split() for line in open(here / "sensitivity.txt") if not line.startswith("#")]
    table = {}
    for m, name in enumerate(MATRICES):
        log = np.log([float(r[1 + m]) for r in rows])
        smooth = [float(np.exp(np.mean(log[max(0, l - 1):l + 2]))) for l in range(LAYERS)]
        table[name] = [100 * x * MEASURED[name] / sum(smooth) * np.interp(l, (EARLY, LATE), (1, REAL[name])) for l, x in enumerate(smooth)]
    return table


class States:
    """The states of the original and of the rounded model before the next layer. They lie on the disk; `save` keeps a copy elsewhere to go on from."""
    PIECE = 30000                                    # tokens in a file of the copy

    def __init__(self, folder, copy, tokens):
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.copy, self.tokens = Path(copy), tokens
        self.original, self.rounded = (self.map(Path(folder) / k) for k in ("original", "rounded"))

    def map(self, path):
        return torch.from_numpy(np.memmap(path, np.int16, "w+", shape=(self.tokens, WIDTH))).view(BF16)

    def pieces(self):
        for name in ("original", "rounded"):
            x = getattr(self, name).view(torch.int16).numpy()
            for i in range(0, self.tokens, self.PIECE):
                yield self.copy / f"{name}.{i // self.PIECE:03d}", x[i:i + self.PIECE]

    def save(self, layer, stored):
        """Returns whether it worked: a full disk is no reason to stop."""
        try:
            self.copy.mkdir(parents=True, exist_ok=True)
            (self.copy / "complete").unlink(missing_ok=True)
            before = available()
            for path, x in self.pieces():
                wait_for(4 << 30)                    # a network folder keeps in memory what it has not sent yet
                with open(path, "wb") as f:
                    x.tofile(f)
                    f.flush()
                    os.fsync(f.fileno())
            wait_for(before - (3 << 30), 300)
            (self.copy / "complete").write_text(f"{layer} {self.tokens} {stored}")
        except OSError as e:
            say("no copy of the states:", e)
            return False
        return True

    def load(self):
        layer, tokens, stored = map(int, (self.copy / "complete").read_text().split())
        if tokens != self.tokens:
            raise ValueError("the saved states are those of other texts")

        def read(piece):
            path, x = piece
            x[:] = np.fromfile(path, np.int16).reshape(-1, WIDTH)

        with ThreadPoolExecutor(6) as pool:          # a network folder is slow for one reader
            list(pool.map(read, self.pieces()))
        return layer, stored


class Conversion:
    def __init__(self, a):
        texts = json.load(gzip.open(a.texts) if a.texts.endswith(".gz") else open(a.texts))
        self.a, self.layout, self.store = a, Layout([t["ids"] for t in texts]), Store(a.out)
        kind = np.concatenate([[k] * n for t in texts for k, n in t["parts"]])
        self.fit, self.held = torch.from_numpy(kind == "cal"), torch.from_numpy(kind == "dev")
        self.sets = {k: torch.from_numpy(np.flatnonzero(kind == k)) for k in dict.fromkeys(["cal", "dev", "deep", *kind]) if k != "head"}
        self.sets["cal"] = self.sets["cal"][::4]
        self.states = States(a.states, a.copy, self.layout.tokens)
        self.cost, self.expected = sensitivities(), 0.0
        say(self.layout.tokens, "tokens,", int(self.fit.sum()), "for calibration;", {k: len(v) for k, v in self.sets.items()})

    def batches(self):
        """Places and lengths of the texts of a batch, and which of its rows are for calibration and which are held out."""
        for places, lengths in self.layout.parts:
            yield places, lengths, self.fit[places].nonzero()[:, 0], self.held[places].nonzero()[:, 0]

    def distance(self):
        """The squared distance of the rounded model's states from the original's, relative to those, by set."""
        text = []
        for name, at in self.sets.items():
            if not len(at):
                continue
            apart = all_ = 0.0
            for i in at.split(4096):
                x, y = self.states.rounded[i].float(), self.states.original[i].float()
                apart += float((x - y).pow_(2).sum())
                all_ += float(y.pow_(2).sum())
            text.append(f"{name} {apart / all_:.5f}")
        return ", ".join(text)

    def run(self):
        a, states = self.a, self.states
        if a.resume:
            at, self.store.bytes = states.load()
            say(f"states before layer {at} read: {self.distance()}")
        else:
            at = 0
            states.original[:] = embedded(self.layout.ids, Path(a.states) / "embedding_rows.pt")
            states.rounded[:] = states.original
            say("embedded")
        fetch = Fetch(range(at, a.last + 1), Path(a.states) / "layers")
        for l in range(at, a.last + 1):
            published = fetch.get()
            norms = {k: (published.pop(name + ".weight"), epsilon) for k, (name, epsilon) in NORMS.items()}
            weights = {k: published.pop(name + ".weight") for k, name in MATRICES.items()}
            if l < a.start:                          # rounded already
                run_layer(states.original, {k: Packed(w) for k, w in weights.items()}, norms, l, self.layout)
                run_layer(states.rounded, self.store.layer(l), norms, l, self.layout)
                say(f"layer {l} run: {self.distance()}")
            else:
                Layer(self, l, weights, norms).convert()
                torch.save({k: w for k, (w, _) in norms.items()}, self.store.folder / f"L{l}.norms.pt")
            if l + 1 == a.start or l >= a.start and (l + 1) % a.every == 0 and l < a.last:
                if states.save(l + 1, self.store.bytes):
                    say(f"states before layer {l + 1} saved")
        if a.last == LAYERS - 1:
            self.final_moments()

    def final_moments(self):
        """For tables.py: the mean of x x^T over the inputs of the output matrix, each scaled to a root mean square of 1, and the map that gives what they
        lack of the original's."""
        weight = tensors("norm.")["weight"].float() - 1                         # this norm has no 1 beside its weight
        h, c, held = Gram(WIDTH), Cross(WIDTH, WIDTH), ([], [])
        for p, _, rows, v in self.batches():
            x, x0 = (norm(take(states, p), weight, 1e-5) for states in (self.states.rounded, self.states.original))
            f = inverse_rms(x)
            some = take(x, rows)
            inputs = scaled(some, f[rows])
            h.add(inputs)
            c.add(inputs, scaled(take(x0, rows), f[rows], less=some))
            if len(v):
                some = take(x, v)
                held[0].append(scaled(some, f[v]))
                held[1].append(scaled(take(x0, v), f[v], less=some))
        h = h.mean()
        np.save(self.store.folder / "final_moments.npy", h.numpy())
        fit = ridge(h, c.mean(), self.a.ridge)
        np.save(self.store.folder / "final_fit.npy", fit.numpy())
        say(f"inputs of the output matrix: the fit gives {explained(*(torch.cat(x) for x in held), fit):.4f}")
        say("done")


class Layer:
    """One layer: `weights` of the original (taken away as soon as they have been rounded), `exact` and `new` its matrices and the rounded ones for products."""

    def __init__(self, job, number, weights, norms):
        self.job, self.l, self.weights, self.norms = job, number, weights, norms
        self.exact, self.new = {k: Packed(w) for k, w in weights.items()}, {}
        self.seconds, self.bits, self.kl, self.fits, self.descent, self.at = {}, {}, {}, {}, {}, time.time()
        tokens = job.layout.tokens
        self.count_attention, self.count_mlp = torch.zeros(tokens, 1), torch.zeros(tokens, 1)      # how much every token counts: 1 / rms of the output

    def lap(self, name):
        now = time.time()
        self.seconds[name] = self.seconds.get(name, 0) + now - self.at
        self.at = now

    def drop(self, *names):
        for n in names:
            self.weights.pop(n, None)
            self.exact.pop(n, None)

    def convert(self):
        self.attention_inputs()
        self.attention_output()
        order = self.gate_and_up()
        self.down(order)
        self.finish()

    def fitted(self, name, h, c, strength, held):
        """What to add to the weights, from the inputs' h and their products c with what is missing at the output; `held`: inputs and missing outputs of held-out
        tokens."""
        fit = ridge(h, c, strength)
        self.fits[name] = explained(*(x[::4] for x in held), fit)      # only to be shown
        return fit

    def descended(self, name, w, h, damp, result, held, apart=16):
        """Coordinate descent from the result of error feedback. self.descent: what it leaves of the error at the output of held-out tokens."""
        values, even, pair = result
        some = held[::max(1, len(held) // 2048)]
        before = missed(w, values, some)
        refined(w, values, h, damp, even, pair, apart, self.job.a.sweeps)
        self.descent[name] = missed(w, values, some) / before
        return result

    def whole(self, name, w, h, u, damp, held, left, total):
        """An attention matrix, all of it with 3 or with 4 bits. left: what the inputs leave unexplained by group; total: energy of its output."""
        job, square = self.job, mean_square(w).sum(0)
        cost = job.cost[name][self.l] * COARSE * float(square @ left) / total
        fine = name in "kv" or cost * SAVED / (w.numel() / 8e6) > job.a.price
        values, even, pair = self.descended(name, w, h, damp, rounded(w, u, len(u) // GROUP if fine else 0), held)
        self.bits[name], self.kl[name] = int(fine), cost * (1 - SAVED if fine else 1)
        job.store.write(f"L{self.l}.{name}", *w.shape, *(even if fine else pair), fine)
        self.new[name] = Packed(values)

    def attention_inputs(self):
        """q, k, v and g have the same inputs, and one fit serves all of them: it gives the original's inputs from those of the rounded model."""
        job, a, norms = self.job, self.job.a, self.norms
        original, new = job.states.original, job.states.rounded
        h, c, held = Gram(WIDTH), Cross(WIDTH, WIDTH), ([], [])
        for p, lengths, rows, v in job.batches():
            h0 = take(original, p)
            x0 = norm(h0, *norms["a"])
            y = self.exact["o"](attend(self.exact, x0, lengths, self.l))
            f = self.count_attention[p] = inverse_rms(y)
            x = norm(take(new, p), *norms["a"])
            some = take(x, rows)
            inputs = scaled(some, f[rows])
            h.add(inputs)
            c.add(inputs, scaled(take(x0, rows), f[rows], less=some))
            put(original, p, norm(y, *norms["b"], h0))
            if len(v):
                some = take(x, v)
                held[0].append(scaled(some, f[v]))
                held[1].append(scaled(take(x0, v), f[v], less=some))
        h, c, held = h.mean(), c.mean(), [torch.cat(x) for x in held]
        self.lap("moments")
        fit = self.fitted("qgkv", h, c, a.ridge, held)
        del c
        w = {k: self.weights[k].float() for k in "qgkv"}
        w = {k: x + x @ fit for k, x in w.items()}
        total = {k: float(((x @ h) * x).sum()) for k, x in w.items()}
        u = factor_(h.clone(), a.damp)
        left, _ = unexplained(u, held[0])
        self.lap("factor")
        for k in "qgkv":
            self.whole(k, w.pop(k), h, u, a.damp, held[0], left, total[k])
        self.drop(*"qgkv")
        self.lap("round")

    def attention_output(self):
        """o, on the outputs of the rounded attention; from here on the rounded model has its own states after the attention."""
        job, a, norms = self.job, self.job.a, self.norms
        original, new = job.states.original, job.states.rounded
        gain = 1 + norms["b"][0].float()
        h, c, held = Gram(HEADS * HEAD), Cross(HEADS * HEAD, WIDTH), ([], [])
        self.attended = torch.empty(job.layout.tokens, HEADS * HEAD, dtype=BF16)
        for p, lengths, rows, v in job.batches():
            x = put(self.attended, p, attend(self.new, norm(take(new, p), *norms["a"]), lengths, self.l))
            f = self.count_attention[p]

            def pair(i):
                """The inputs of o, and what of the original's states its output has to add."""
                y = take(x, i)
                return scaled(y, f[i]), missing(take(original, p[i]), take(new, p[i]), 1 / gain, self.exact["o"](y), f[i])

            inputs, target = pair(rows)
            h.add(inputs)
            c.add(inputs, target)
            if len(v):
                for part, y in zip(held, pair(v)):
                    part.append(y)
        h, c, held = h.mean(), c.mean(), [torch.cat(x) for x in held]
        self.lap("moments")
        w = self.weights["o"].float()
        w = w + self.fitted("o", h, c, a.ridge_output, held)
        total = float(((w @ h) * w).sum())
        u = factor_(h.clone(), a.damp_output)
        left, _ = unexplained(u, held[0])
        self.lap("factor")
        self.whole("o", w, h, u, a.damp_output, held[0], left, total)
        self.drop("o")
        self.lap("round")

    def gate_and_up(self):
        """Both have the same inputs. Returns the order of the hidden units, the most important first."""
        job, a, norms, l = self.job, self.job.a, self.norms, self.l
        original, new = job.states.original, job.states.rounded
        h, c, held = Gram(WIDTH), Cross(WIDTH, WIDTH), ([], [])
        # what noise in a hidden unit's gate and up does to its value, their own energies, and that of the value; from every fifth token
        unit, seen = torch.zeros(5, HIDDEN), 0
        for p, _, rows, v in job.batches():
            h0 = take(original, p)
            x = norm(put(new, p, norm(self.new["o"](take(self.attended, p)), *norms["b"], take(new, p))), *norms["c"])
            x0 = norm(h0, *norms["c"])
            gate, up = self.exact["gate"](x0), self.exact["up"](x0)
            y = self.exact["down"](swiglu(gate, up))
            f = self.count_mlp[p] = inverse_rms(y)
            some = take(x, rows)
            inputs = scaled(some, f[rows])
            h.add(inputs)
            c.add(inputs, scaled(take(x0, rows), f[rows], less=some))
            put(original, p, norm(y, *norms["d"], h0))
            if len(v):
                some = take(x, v)
                held[0].append(scaled(some, f[v]))
                held[1].append(scaled(take(x0, v), f[v], less=some))
            rows = rows[::5]
            add_units(take(gate, rows), take(up, rows), f[rows], unit)
            seen += len(rows)
        del self.attended, gate, up, y, x, x0, h0, some, inputs
        unit = dict(zip(("gate", "up", "gate energy", "up energy", "value"), unit))
        h, c, held = h.mean(), c.mean(), [torch.cat(x) for x in held]
        self.lap("moments")
        column = self.weights["down"].float().pow(2).sum(0)
        order = torch.argsort(unit["value"] * column, descending=True)
        torch.save(order, job.store.folder / f"L{l}.order.pt")
        fit = self.fitted("gu", h, c, a.ridge, held)
        del c
        u = factor_(h.clone(), a.damp)
        held = held[0]
        left, _ = unexplained(u, held)
        self.lap("factor")
        w, cost = torch.empty(2 * HIDDEN, WIDTH), 0       # a row of gate, then the same one of up
        for i, k in enumerate(("gate", "up")):
            x = self.weights[k][order].float()
            w[i::2] = x + x @ fit
            weight = unit[k] * column
            per_row = job.cost[k][l] * COARSE * JOINT * weight[order] / float((weight * unit[k + " energy"]).sum() / seen)
            cost = cost + per_row * (mean_square(w[i::2].contiguous()) @ left)
        del x, fit
        cost = cost.view(-1, GROUP).sum(1)
        fine = int((cost * SAVED / (THIRDS * WIDTH / 8e6) > a.price).sum())
        self.bits["gu"], self.kl["gu"] = fine, float(cost[:fine].sum() * (1 - SAVED) + cost[fine:].sum())
        n, values = THIRDS * fine, torch.empty(2 * HIDDEN, WIDTH)
        if n:
            values[:n], even, _ = self.descended("gu", w[:n], h, a.damp, rounded(w[:n], u, WIDTH // GROUP), held)
            # the engine wants 16 rows of gate, then the same 16 of up
            rows = torch.arange(n).view(-1, 32)[:, [*range(0, 32, 2), *range(1, 32, 2)]].reshape(-1)
            job.store.write(f"L{l}.gu", n, WIDTH, *(x[:, rows] for x in even), True)
            del even
        if n < 2 * HIDDEN:
            values[n:], _, pair = self.descended("gu2", w[n:], h, a.damp, rounded(w[n:], u, 0, apart=1), held, apart=1)
            job.store.write(f"L{l}.gu2" if n else f"L{l}.gu", 2 * HIDDEN - n, WIDTH, *pair, False)
            del pair
        del u, h, w
        self.drop("gate", "up")
        self.new["gate"], self.new["up"] = Packed(values[::2]), Packed(values[1::2])
        self.lap("round")
        return order

    def values(self, places):
        """The values of the rounded model's hidden units, the inputs of down."""
        x = norm(take(self.job.states.rounded, places), *self.norms["c"])
        return swiglu(self.new["gate"](x), self.new["up"](x))

    def down(self, order):
        job, a, l = self.job, self.job.a, self.l
        original, new = job.states.original, job.states.rounded
        gain, fit = 1 + self.norms["d"][0].float(), l < a.fit_down
        w = self.weights["down"][:, order].float()
        self.drop("down")
        exact = Packed(w) if fit else None

        def pair(places, rows):
            """The inputs of down, and for a fit what of the original's states its output has to add."""
            x, f, at = self.values(places[rows]), self.count_mlp[places[rows]], places[rows]
            return scaled(x, f), missing(take(original, at), take(new, at), 1 / gain, exact(x), f) if fit else None

        def moments():
            h, c = Gram(HIDDEN), Cross(HIDDEN, WIDTH) if fit else None
            for p, _, rows, _ in job.batches():
                x, y = pair(p, rows)
                h.add(x)
                if fit:
                    c.add(x, y)
            return h.mean(), c.mean() if fit else None

        h, c = moments()
        self.lap("moments")
        held = [pair(p, v[::2]) for p, _, _, v in job.batches() if len(v)]      # every second held-out token
        inputs = torch.cat([x for x, _ in held])
        if fit:
            target = torch.cat([y for _, y in held])
            w += self.fitted("down", h, c, a.ridge_down, (inputs, target))
            del target
        del held, c, exact
        self.lap("fit of down")
        u = factor_(h.clone(), a.damp_down)
        left, _ = unexplained(u, inputs[::3])       # sums over 256 inputs: a third of the tokens is enough to choose the groups
        self.lap("factor")
        cost = job.cost["down"][l] * COARSE * mean_square(w).sum(0) * left / WIDTH
        fine = int((cost * SAVED / (GROUP * WIDTH / 8e6) > a.price).sum())
        self.bits["down"], self.kl["down"] = fine, float(cost[:fine].sum() * (1 - SAVED) + cost[fine:].sum())
        result = rounded(w, u, fine)
        del u
        values, even, pair = self.descended("down", w, h, a.damp_down, result, inputs)
        del h, w, inputs, result
        if fine:
            job.store.write(f"L{l}.d", WIDTH, GROUP * fine, *even, True)
        if fine < HIDDEN // GROUP:
            job.store.write(f"L{l}.d2" if fine else f"L{l}.d", WIDTH, HIDDEN - GROUP * fine, *pair, False)
        self.new["down"] = Packed(values)
        self.lap("round")

    def finish(self):
        job, new = self.job, self.job.states.rounded
        for p, _ in job.layout.parts:
            put(new, p, norm(self.new["down"](self.values(p)), *self.norms["d"], take(new, p)))
        self.lap("rest")
        job.expected += sum(self.kl.values())
        show = lambda d, digits: " ".join(f"{k} {v:.{digits}f}" for k, v in d.items())
        say(f"layer {self.l}: distance {job.distance()}; 4 bits {show(self.bits, 0)}; {job.store.bytes / 1e9:.3f} GB so far; fits give {show(self.fits, 4)}; "
            f"descent leaves {show(self.descent, 3)}; "
            f"expected KL {show(self.kl, 2)}, of these layers {job.expected:.2f}; seconds {show(self.seconds, 0)}; "
            f"largest memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 976562.5:.1f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("texts", help="made by texts.py: a list of texts, each with its token `ids` and its `parts` as [kind, tokens]. Kinds: cal, for calibration; "
                    "dev, held out; deep, held out after a long context; head runs along and does not count; the distance of any other kind is shown, and nothing is chosen by it")
    ap.add_argument("out")
    ap.add_argument("--states", default="states", help="folder for the states and the layers of the original")
    ap.add_argument("--copy", default="states-copy", help="folder for a copy of the states to go on from")
    ap.add_argument("--start", type=int, default=0, help="the layers before this one are in OUT already and are only run")
    ap.add_argument("--last", type=int, default=LAYERS - 1)
    ap.add_argument("--every", type=int, default=6, help="layers from one copy of the states to the next")
    ap.add_argument("--resume", action="store_true", help="go on from the copy of the states")
    ap.add_argument("--price", type=float, default=0.012, help="KL x 1000 that a megabyte has to save")
    ap.add_argument("--ridge", type=float, default=0.15)
    ap.add_argument("--ridge-output", type=float, default=1.0)
    ap.add_argument("--ridge-down", type=float, default=1.0)
    ap.add_argument("--fit-down", type=int, default=LAYERS, help="fit down again in the layers before this one. It costs a minute a layer. Without it nothing "
                    "takes back what the rounding of gate and up has just added, and the whole model ends up twice as far from the original")
    ap.add_argument("--sweeps", type=int, default=4, help="of the coordinate descent over every matrix")
    ap.add_argument("--damp", type=float, default=0.1, help="for the matrices with 6,656 inputs, as a share of the mean of the moments' diagonal")
    ap.add_argument("--damp-output", type=float, default=0.04, help="for the output matrix of the attention, with 4,096 inputs")
    ap.add_argument("--damp-down", type=float, default=0.5, help="for down: 19,968 inputs are many for 216,000 tokens")
    torch.set_num_threads(THREADS)
    torch.set_grad_enabled(False)
    Conversion(ap.parse_args()).run()
