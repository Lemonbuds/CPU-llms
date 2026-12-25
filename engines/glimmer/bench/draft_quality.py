#!/usr/bin/env python3
"""How many words does the drafter foresee, as the engine computes it? With recorded features of the target, so that a model of four layers is enough.

  python draft_quality.py LIB WEIGHTS FEATURES [--every 4] [--texts 14] [--save OUT.npz | --against OTHER.npz]

FEATURES holds NAME.tok and NAME.feat for every text, in the form that rounding/drafter.py reads: a prompt with the target's own reply, and the target's states
at the five layers that the drafter looks at. The texts are those that drafter.py holds out, every sixth. A pass over the text puts features of the engine's own
into its buffer. They are written over with the recorded ones before the drafter takes them, so it does not matter which target WEIGHTS has.

At every fourth place of a reply the drafter's tree of 15 nodes is compared with the words that followed. The number printed is what a round would give: the
words that the tree foresaw in a row, and one more. --against compares with a saved run, place by place."""
import argparse, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from glimmer import BLOCK, Glimmer, best_first

WIDTH, LAYERS, PASS = 6656, 5, 96                   # LAYERS: those whose states the drafter gets


def foreseen(tokens, parents, text):
    """How many words of `text` lie on one path of the tree, from its root on."""
    node, n = -1, 0
    while True:
        node = next((j for j, (t, p) in enumerate(zip(tokens, parents)) if p == node and t == text[n]), None)
        if node is None:
            return n
        n += 1


def take(g, tokens, features):
    """Commits tokens and gives the drafter these features of them."""
    for a in range(0, len(tokens), PASS):
        part = np.ascontiguousarray(tokens[a:a + PASS])
        need = np.zeros(len(part), np.uint8)
        need[-1] = 1
        g.forward(part, need=need)
        g.commit(np.arange(len(part)))
        g.features(len(part))[:] = features[a:a + PASS]
        g.inject()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lib")
    ap.add_argument("weights")
    ap.add_argument("features", type=Path)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--texts", type=int, default=1000)
    ap.add_argument("--save")
    ap.add_argument("--against")
    a = ap.parse_args()
    g, rows, spent = Glimmer(a.lib, a.weights, 4096), [], 0.0
    for name in sorted(a.features.glob("*.tok"))[5::6][:a.texts]:
        prompt, n, *text = np.fromfile(name, np.int32)
        text = np.array(text, np.int32)
        features = np.fromfile(name.with_suffix(".feat"), np.float16).reshape(n - 1, LAYERS, WIDTH)
        g.rewind(0)
        take(g, text[:prompt], features[:prompt])
        for p in range(prompt, n - BLOCK, a.every):
            start = time.perf_counter()
            g.draft(int(text[p]))
            tokens, parents, _ = best_first(g.children, int(text[p]), BLOCK - 1)
            spent += time.perf_counter() - start
            rows.append((int(name.stem), p, foreseen(tokens, parents, text[p + 1:].tolist()) + 1))
            take(g, text[p:p + a.every], features[p:p + a.every])
        print(f"{name.stem}: {len(rows)} drafts", flush=True)
    rows = np.array(rows)
    print(f"{len(rows)} drafts of {spent / len(rows) * 1e3:.1f} ms, {rows[:, 2].mean():.3f} tokens a round")
    if a.save:
        np.savez(a.save, rows=rows)
    if a.against:
        other = np.load(a.against)["rows"]
        if not np.array_equal(other[:, :2], rows[:, :2]):
            sys.exit("the other run has other places")
        d = rows[:, 2] - other[:, 2]
        print(f"{d.mean():+.3f} +- {d.std() / len(d) ** .5:.3f} against the other run, the same number at {(d == 0).mean():.1%} of the places")


main()
