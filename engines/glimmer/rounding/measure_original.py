"""Final states of the BF16 original of Muse Glimmer 1.5 on given texts, layer by layer from the network: 7 minutes for 11,000 tokens, 13 GB of memory at most.

  python measure_original.py TEXTS.json OUT.f32 [--work DIR]

TEXTS.json: a list of token lists. OUT.f32: [tokens, 6656] float32, all texts one after the other, before the last norm."""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

from original import Fetch, embedded
from passes import MATRICES, NORMS, THREADS, Exact, Layout, run_layer

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("texts")
ap.add_argument("out")
ap.add_argument("--work", type=Path, default=Path("original-layers"))
a = ap.parse_args()
torch.set_num_threads(THREADS)
torch.set_grad_enabled(False)
layout = Layout(json.load(open(a.texts)), batch=4096)
a.work.mkdir(parents=True, exist_ok=True)
states, start = embedded(layout.ids, a.work / "embedding_rows.pt"), time.time()
fetch = Fetch(range(52), a.work)
for l in range(52):
    weights = fetch.get()
    norms = {k: (weights[name + ".weight"], epsilon) for k, (name, epsilon) in NORMS.items()}
    run_layer(states, states, {k: Exact(weights[name + ".weight"]) for k, name in MATRICES.items()}, norms, l, layout)
    print(f"layer {l}, {time.time() - start:.0f} s", flush=True)
with open(a.out, "wb") as f:
    for x in states.split(4096):
        x.float().numpy().tofile(f)
