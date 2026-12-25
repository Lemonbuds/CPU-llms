"""The two tables of Muse Glimmer 1.5 from the BF16 original.

  python tables.py embeddings OUT             embed8.bin: the embeddings with 8 bits a weight. Those of the INT4 checkpoint have 5% squared error
  python tables.py order OUT TEXTS STATES     words.npy: all words, those first whose scores matter most
  python tables.py output OUT MOMENTS.npy [FIT.npy]
                                              head.bin, head.txt: the output matrix with 4 bits a weight; norm.npy: the norm before it.
                                              If OUT has words.npy, head has the first quarter of the words in that order, and head2.bin the others with 3 bits

convert.py writes MOMENTS and FIT, final_moments.npy and final_fit.npy, after the last layer. With the second one the output matrix takes back a part of the
error that all layers have left in its inputs. TEXTS are its texts, and STATES is its file with the original's last states: `original.0` or
`original.1` in its --states, by the last number in the file `complete` beside them. The output matrix takes
12 GB of memory."""
import gzip, json, sys
from pathlib import Path

import numpy as np
import torch

from feedback import GROUP, factor_, refined, rounded
from original import tensors
from passes import BF16, THREADS, WIDTH, mix, mix_moments
from store import Store

DAMP, DAMP_PAIRS, ROWS = 0.4, 1.6, 8192
OFTEN = 49216                                       # words with 4 bits, if the others have 3. The number of the others is a multiple of 128, a set of the engine


def embeddings(out):
    """Rows of 6,656 codes, 26 scales in FP16 and 12 zero bytes."""
    table = tensors("embed_tokens.")["weight"]
    error = 0.0
    with open(out / "embed8.bin", "wb") as f:
        for part in table.split(ROWS):
            x = part.float().view(-1, WIDTH // GROUP, GROUP)
            top = x.abs().amax(2)
            scale = (top / 127).half()
            up = torch.nextafter(scale, torch.tensor(float("inf"), dtype=torch.half))
            scale = torch.where(scale.float() * 127 < top, up, scale)             # so that no code is beyond 127
            codes = torch.round(x / scale.float()[:, :, None].clamp(min=1e-12))
            error += float(((codes * scale.float()[:, :, None] - x).pow(2).sum((1, 2)) / x.pow(2).sum((1, 2))).sum())
            row = np.zeros((len(x), WIDTH + 64), np.uint8)
            row[:, :WIDTH] = codes.view(-1, WIDTH).to(torch.int8).numpy().view(np.uint8)
            row[:, WIDTH:WIDTH + 2 * WIDTH // GROUP] = scale.numpy().view(np.uint8).reshape(len(x), -1)
            row.tofile(f)
    print(f"{len(table)} rows, relative squared error {error / len(table):.1e}")


def order(out, texts, states, sample=16384):
    """An error e of a word's score moves the distribution by p (1 - p) e^2 / 2, p the probability of the word, and the errors of a rounded row are in proportion
    to its scores. So the words are in order of the mean of p (1 - p) times the mean squared score, over calibration tokens."""
    kinds = np.concatenate([[k] * n for t in json.load(gzip.open(texts)) for k, n in t["parts"]])
    x = np.memmap(states, np.int16, "r").reshape(len(kinds), WIDTH)
    places = np.flatnonzero(kinds == "cal")
    x = torch.from_numpy(np.array(x[places[::len(places) // sample]])).view(BF16).float()
    x = (x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + 1e-5) * tensors("norm.")["weight"].float()).to(BF16)
    table = tensors("lm_head.", root="")["weight"]
    use, energy = (torch.zeros(len(table), dtype=torch.double) for _ in range(2))
    for part in x.split(512):
        z = torch.nn.functional.linear(part, table).float()
        energy += z.pow(2).double().sum(0)
        p = torch.softmax(20 * torch.tanh(z * (0.19611613513818404 / 20)), 1)
        use += (p * (1 - p)).double().sum(0)
    words = torch.argsort(use * energy, descending=True, stable=True)
    np.save(out / "words.npy", words.int().numpy())
    use = use[words].cumsum(0) / use.sum()
    print(f"{len(x)} tokens; share of p (1 - p) that is left after the first words:", ", ".join(f"{n} {1 - float(use[n - 1]):.4f}" for n in (16384, 32768, OFTEN, 65536, 98304)))


def output(out, moments, fit=None):
    h, fit = mix_moments(torch.from_numpy(np.load(moments))), torch.from_numpy(np.load(fit)) if fit else None
    table = tensors("lm_head.", root="")["weight"]
    words = torch.from_numpy(np.load(out / "words.npy")).long() if (out / "words.npy").exists() else None
    often = len(table) if words is None else OFTEN
    for name, first, end, damp in (("head", 0, often, DAMP), ("head2", often, len(table), DAMP_PAIRS)):
        if first == end:
            continue
        u, fine, parts = factor_(h.clone(), damp), WIDTH // GROUP if name == "head" else 0, []
        before = after = whole = 0.0
        for a in range(first, end, ROWS):
            e = min(a + ROWS, end)
            w = table[a:e].float().contiguous() if words is None else table[words[a:e]].float()
            if fit is not None:
                w += w @ fit
            mix(w)
            if len(w) % 32:
                raise ValueError("the rows come in groups of 32")
            cost = lambda v: float((((v - w) @ h) * (v - w)).sum())
            values, four, three = rounded(w, u, fine)
            before += cost(values)
            values = refined(w, values, h, damp, four, three)
            after += cost(values)
            whole += float(((w @ h) * w).sum())
            parts.append(four if fine else three)
        Store(out).write(name, end - first, WIDTH, *(torch.cat(x, 1) for x in zip(*parts)))
        print(f"{name}, squared error of the scores: {before / whole:.2e} after error feedback, {after / whole:.2e} after the second search", flush=True)
    np.save(out / "norm.npy", tensors("norm.")["weight"].float().numpy())


if __name__ == "__main__":
    actions = {"embeddings": embeddings, "order": order, "output": output}
    if len(sys.argv) < 3 or sys.argv[1] not in actions:
        sys.exit(__doc__)
    torch.set_num_threads(THREADS)
    torch.set_grad_enabled(False)
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    actions[sys.argv[1]](Path(sys.argv[2]), *sys.argv[3:])
