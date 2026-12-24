"""The published BF16 checkpoint of Muse Glimmer 1.5, one layer at a time.

  python original.py LAYER DIR      writes DIR/L<LAYER>.pt

The whole model has 60 GB and never lies on the disk: a layer (1.2 GB) is read by HTTP ranges, used and deleted."""
import json, os, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from checkpoint import get

REPO, REVISION = "Muse-Glimmer-1.5-30B", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
PREFIX = "model.language_model."
STEP = 64 << 20                                     # bytes of one request


def tensors(prefix, root=PREFIX):
    """All tensors whose names begin with root + prefix, in BF16, by the rest of their names."""
    where = json.loads(get(REPO, REVISION, "model.safetensors.index.json"))["weight_map"]
    names = [n for n in where if n.startswith(root + prefix)]
    heads = {}
    for file in {where[n] for n in names}:
        size = struct.unpack("<Q", get(REPO, REVISION, file, 0, 8))[0]
        heads[file] = 8 + size, json.loads(get(REPO, REVISION, file, 8, 8 + size))
    out, jobs = {}, []
    for name in names:
        base, head = heads[where[name]]
        assert head[name]["dtype"] == "BF16", name
        start, end = head[name]["data_offsets"]
        data = torch.empty((end - start) // 2, dtype=torch.bfloat16)
        out[name[len(root + prefix):]] = data.view(head[name]["shape"])
        raw = data.view(torch.uint8).numpy()
        for a in range(start, end, STEP):
            e = min(end, a + STEP)
            jobs.append((where[name], base + a, base + e, raw[a - start:e - start]))

    def run(job):
        file, a, e, to = job
        to[:] = np.frombuffer(get(REPO, REVISION, file, a, e), np.uint8)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(run, jobs))
    return out


class Fetch:
    """The given layers in turn; the next one is on its way while the last one is in use, in a process of its own, so that its memory is given back."""

    def __init__(self, layers, folder):
        self.folder, self.left, self.under_way = Path(folder), list(layers), None
        self.folder.mkdir(parents=True, exist_ok=True)
        self.start_next()

    def path(self, layer):
        return self.folder / f"L{layer}.pt"

    def start_next(self):
        self.under_way = None
        if self.left and not self.path(self.left[0]).exists():
            self.under_way = subprocess.Popen([sys.executable, __file__, str(self.left[0]), str(self.folder)], stdout=subprocess.DEVNULL)

    def get(self):
        layer = self.left.pop(0)
        if self.under_way and self.under_way.wait() != 0:
            raise IOError(f"layer {layer} could not be read")
        weights = torch.load(self.path(layer))
        self.path(layer).unlink()
        self.start_next()
        return weights


def embedded(ids, cache):
    """The first states of the tokens `ids`: their rows of the embedding table, each scaled to a root mean square of 1. The rows are kept in the file `cache`."""
    if not os.path.exists(cache):
        table = tensors("embed_tokens.")["weight"]
        used = torch.unique(ids)
        torch.save((used, table[used].clone()), cache)
        del table
    used, rows = torch.load(cache)
    at = torch.searchsorted(used, ids).clamp(max=len(used) - 1)
    if not torch.equal(used[at], ids):
        raise ValueError(f"{cache} was made for other texts")
    out = torch.empty(len(ids), rows.shape[1], dtype=torch.bfloat16)
    for i in range(0, len(ids), 4096):
        x = rows[at[i:i + 4096]].float()
        out[i:i + 4096] = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + 1e-5, -0.5)
    return out


if __name__ == "__main__":
    layer, folder = int(sys.argv[1]), Path(sys.argv[2])
    start = time.time()
    weights = tensors(f"layers.{layer}.")
    part = folder / f"L{layer}.part"
    torch.save(weights, part)
    part.rename(folder / f"L{layer}.pt")
    print(f"layer {layer}: {sum(w.numel() for w in weights.values()) * 2e-9:.1f} GB in {time.time() - start:.0f} s")
