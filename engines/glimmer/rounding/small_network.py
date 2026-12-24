"""A made-up network of 52 layers, rounded layer by layer as convert.py does it: to try in two minutes on one core what takes a night with the real one.

  python small_network.py plain [--tokens 2] [--ridge-output 1] [--ridge-down 1] [--ridge-inputs 0.15]

It behaves like the real conversion: the errors of the calibration tokens soon stay level, those of other texts go on growing, and the fits, which take back 8% of
these in layer 4, take back almost nothing in layer 50. The first argument says how the fits are made:

  plain      as in convert.py
  none       without the fit of down
  shrink     every fit times the factor that is best on held-out texts
  scaled     after every layer the errors of the calibration tokens are made as large as those of held-out texts, as they were to each other after layer 4
  left-out   the errors of the calibration tokens are what they would be if the fit had not seen this token (known without another fit in a ridge regression)
  folds4     the same for every fourth of the texts, each with a fit of its own from the other three; folds4r: other fourths for every fit
  half2      every fit uses only one half of the texts, in turn; without4: all but one fourth, in turn
  forget.9   what is left of old errors counts 0.9 times as much in the next layer
  fresh13    other calibration texts after every 13 layers

Printed are squared distances of the states from those of the unrounded network, as a share of its own, and what the fits of o and down take back of the difference."""
import argparse

import numpy as np
import torch

WIDTH, HIDDEN, HEADS, LAYERS, WORDS, LENGTH = 256, 768, 160, 52, 4000, 260
STEP = 0.35                                          # size of what a layer adds to the state
NOISE = 0.008                                        # squared error of a rounded matrix at its output
REACH = torch.tensor([0.0, 0.5, 0.8, 0.95])          # of the four attention heads, each a fixed average of the tokens before
CAL, DEV, TEST = range(3)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("way")
ap.add_argument("--tokens", type=float, default=1, help="times 10,400 for calibration")
ap.add_argument("--ridge-output", type=float, default=1)
ap.add_argument("--ridge-down", type=float, default=1)
ap.add_argument("--ridge-inputs", type=float, default=0.15)
a = ap.parse_args()
number = lambda name: float(a.way[len(name):].rstrip("r")) if a.way.startswith(name) and a.way != name else 0
torch.set_num_threads(1)
torch.set_grad_enabled(False)
made, rounding, choice = (torch.Generator().manual_seed(s) for s in (1, 100, 7))
words = np.random.default_rng(5)


def random(*shape, source=made):
    return torch.randn(*shape, generator=source)


def norm(x):
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


def texts(count):
    """Words by Zipf's law, and 60 that every text has for itself."""
    law = 1 / np.arange(1, WORDS + 1)
    law /= law.sum()
    out = []
    for _ in range(count):
        p = law * 0.7
        p[words.choice(WORDS, 60)] += 0.3 / 60
        out.append(words.choice(WORDS, LENGTH, p=p / p.sum()))
    return torch.from_numpy(np.stack(out))


def attend(v):
    v = v.view(-1, LENGTH, 4, HEADS // 4)
    out, state = torch.empty_like(v), torch.zeros_like(v[:, 0])
    for t in range(LENGTH):
        state = state * REACH[:, None] + v[:, t] * (1 - REACH[:, None])
        out[:, t] = state
    return out.reshape(-1, HEADS)


def values(both):
    """The hidden units: gate and up in one matrix."""
    return torch.nn.functional.silu(both[:, :HIDDEN]) * both[:, HIDDEN:]


def ridge(x, y, strength):
    h = x.T @ x / len(x)
    d = torch.diagonal(h)
    return torch.linalg.solve(h + torch.diag(strength * d + 1e-3 * d.mean()), x.T @ y / len(x)).T


def rounded(w, x):
    """Noise as error feedback leaves it: spread evenly over the directions of the inputs, as far as the damping lets it."""
    h = x.T @ x / len(x)
    e, q = torch.linalg.eigh(h + 0.1 * torch.diagonal(h).mean() * torch.eye(len(h)))
    noise = random(*w.shape, source=rounding) @ (q / e.sqrt()) @ q.T
    energy = lambda m: float(((m @ h) * m).sum())
    return w + noise * (NOISE * energy(w) / energy(noise)) ** 0.5


class Network:
    def __init__(self):
        table = random(WORDS, WIDTH) * torch.logspace(0, -1.2, WIDTH)
        self.table, self.layers = norm(table @ torch.linalg.qr(random(WIDTH, WIDTH))[0]), []
        self.count = int(40 * a.tokens)
        ids = torch.cat([texts(self.count), texts(8), texts(24)])
        self.text = torch.arange(len(ids)).repeat_interleave(LENGTH)
        kind = torch.tensor([CAL] * self.count + [DEV] * 8 + [TEST] * 24)[self.text]
        self.cal, self.dev, self.test = (torch.nonzero(kind == k)[:, 0] for k in (CAL, DEV, TEST))
        self.exact = self.table[ids.view(-1)].clone()
        self.new, self.fits, self.ratio = self.exact.clone(), 0, None

    def fit(self, x, y, strength):
        """The fit, what the outputs of the calibration tokens get more because of the way it was made, and the share of y it gives on the test texts."""
        self.fits += 1
        cal, part, more = self.cal, self.text[self.cal], None
        if n := int(number("half")):
            cal = cal[part % n == self.fits % n]
        if n := int(number("without")):
            cal = cal[part % n != self.fits % n]
        fit = ridge(x[cal], y[cal], strength)
        if a.way == "shrink":
            given = x[self.dev] @ fit.T
            if given.any():
                fit = fit * ((given * y[self.dev]).sum() / given.pow(2).sum())
        if n := int(number("folds")):
            fold = torch.randint(n, (int(self.text[-1]) + 1,), generator=choice)[part] if a.way.endswith("r") else part % n
            more = torch.zeros(len(x), y.shape[1])
            for k in range(n):
                own = self.cal[fold == k]
                more[own] = x[own] @ (ridge(x[self.cal[fold != k]], y[self.cal[fold != k]], strength) - fit).T
        if a.way == "left-out":
            c = x[self.cal]
            h = c.T @ c / len(c)
            d = torch.diagonal(h)
            influence = ((c @ torch.linalg.inv(h + torch.diag(strength * d + 1e-3 * d.mean()))) * c).sum(1, keepdim=True) / len(c)
            more = torch.zeros(len(x), y.shape[1])
            more[self.cal] = (c @ fit.T - y[self.cal]) * influence / (1 - influence)
        rest = y[self.test] - x[self.test] @ fit.T
        return fit, more, 1 - float(rest.pow(2).sum() / y[self.test].pow(2).sum())

    def inputs(self, w):
        """A matrix that reads the state: fitted to give what it gave from the original's state, and rounded. Its outputs in both networks."""
        x0, x1 = norm(self.exact), norm(self.new)
        fit, more, _ = self.fit(x1, x0 - x1, a.ridge_inputs)
        new = rounded(w + w @ fit, x1[self.cal])
        y = x1 @ new.T
        return new, x0 @ w.T, y if more is None else y + more @ w.T

    def outputs(self, w, z0, z1, strength):
        """A matrix that writes to the state: fitted to give what the original's state has at this place, and rounded. Both states go on."""
        y0 = z0 @ w.T
        factor = 1 / y0.pow(2).mean(1, keepdim=True).sqrt()
        after, new, more, share = self.exact + STEP * y0 * factor, w, None, 0.0
        if strength is not None:
            fit, more, share = self.fit(z1 * factor, (after - self.new) / STEP - z1 @ w.T * factor, strength)
            new = w + fit
        new = rounded(new, (z1 * factor)[self.cal])
        y1 = z1 @ new.T
        self.exact, self.new = after, self.new + STEP * norm(y1 if more is None else y1 + more / factor)
        return new, share

    def layer(self, l):
        value, output = random(HEADS, WIDTH) / WIDTH ** 0.5, random(WIDTH, HEADS) / HEADS ** 0.5
        both, down = random(2, HIDDEN, WIDTH).view(-1, WIDTH) / WIDTH ** 0.5, random(WIDTH, HIDDEN) / HIDDEN ** 0.5
        new_value, v0, v1 = self.inputs(value)
        new_output, of_o = self.outputs(output, attend(v0), attend(v1), a.ridge_output)
        new_both, b0, b1 = self.inputs(both)
        new_down, of_down = self.outputs(down, values(b0), values(b1), None if a.way == "none" else a.ridge_down)
        self.layers.append((value, new_value, output, new_output, both, new_both, down, new_down))
        if l == 4:
            self.ratio = self.distance(self.dev) / self.distance(self.cal)
        error = self.new[self.cal] - self.exact[self.cal]
        if a.way == "scaled" and l > 4:
            self.new[self.cal] = self.exact[self.cal] + error * (self.distance(self.dev) / self.distance(self.cal) / self.ratio) ** 0.5
        if a.way.startswith("forget"):
            self.exact[self.cal] = self.new[self.cal] - number("forget") * error
        return of_o, of_down

    def refresh(self):
        """Other calibration texts, run through all layers so far."""
        x = self.table[texts(self.count).view(-1)].clone()
        for new in (0, 1):
            y = x.clone()
            for matrices in self.layers:
                value, output, both, down = matrices[new::2]
                y += STEP * norm(attend(norm(y) @ value.T) @ output.T)
                y += STEP * norm(values(norm(y) @ both.T) @ down.T)
            (self.new if new else self.exact)[self.cal] = y

    def distance(self, at):
        return float((self.new[at] - self.exact[at]).pow(2).sum() / self.exact[at].pow(2).sum())


network, last = Network(), []
for l in range(LAYERS):
    if l and number("fresh") and l % int(number("fresh")) == 0:
        network.refresh()
    shares = network.layer(l)
    now = [network.distance(at) for at in (network.cal, network.dev, network.test)]
    last.append(now)
    if l in (0, 4, 14, 24, 34, 44, 51):
        print(f"layer {l:2d}: calibration {now[0]:.5f}, held out {now[1]:.5f}, test {now[2]:.5f}; on test texts o takes back {shares[0]:.4f}, down {shares[1]:.4f}", flush=True)
print(f"{a.way}, {a.tokens:g} times the tokens, mean of layers 32 to 51: calibration %.5f, held out %.5f, test %.5f" % tuple(np.mean(last[32:], 0)))
