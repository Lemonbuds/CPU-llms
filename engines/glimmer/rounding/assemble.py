"""A weights directory for the engine from the parts that the scripts of this folder wrote. It holds links and an index, no copies.

  python assemble.py BASE OUT [--layers DIR] [--head DIR] [--drafter DIR]

BASE is a complete directory, made by src/convert.py: the embedding table and everything that is not given come from it.
pack.py makes one long file of the result, for another machine."""
import argparse, os
from pathlib import Path

import numpy as np
import torch

LAYERS = 52
DRAFTER = ["D.fc", *(f"D{l}.{k}" for l in range(5) for k in ("ca1", "ca2", "q", "k", "v", "o", "cm1", "cm2", "gu", "d")), "D.hp1", "D.hp2"]
TABLES = ("embed.bin", "embed8.bin", "books.bin", "grids.bin", "draft_head.bin")


def part(folder, link, name, kind="mat"):
    """The lines of the index for a matrix in a file of its own."""
    label, code, outputs, inputs, size, *rest = (folder / f"{name}.txt").read_text().split()
    if os.path.getsize(folder / f"{name}.bin") < int(size):
        raise ValueError(f"{name}.bin is too short")
    return [f"file {link}/{name}.bin", " ".join([kind, label, code, outputs, inputs, "0", size, *rest])]


def link(target, name):
    name.unlink(missing_ok=True)
    name.symlink_to(Path(target).resolve())


def places(base):
    """Where the vectors of the target and of the drafter lie in small.bin: first number and how many."""
    lines = [l.split() for l in open(base / "index.txt")]
    return {l[1]: (int(l[3]), int(np.prod([int(x) for x in l[2].split("x")]))) for l in lines if l[0] == "vec"}


def vectors(base, layers, head, drafter, out):
    """small.bin. The norms belong to the matrices: Meta trained the INT4 model on, and its norms are not those of the original, from which the new layers and the
    new output matrix come. Returns lines for the index."""
    at, ours = places(base), np.fromfile(base / "small.bin", np.float32)
    if layers:
        for l in range(LAYERS):
            norms = torch.load(layers / f"L{l}.norms.pt")
            for i, k in enumerate("abcd"):
                start, n = at[f"L{l}.n{i + 1}"]
                ours[start:start + n] = norms[k].float().numpy()
    if head:
        start, n = at["norm"]
        ours[start:start + n] = np.load(head / "norm.npy")
    if drafter:
        if "D.hidden_norm" not in at:
            raise ValueError(f"{base} was made without a drafter, so nothing says where its vectors are")
        theirs = np.fromfile(drafter / "small.bin", np.float32)
        for name, (start, n) in at.items():
            if name[0] == "D":
                ours[start:start + n] = theirs[start:start + n]
    lines = []
    if head and (head / "head2.txt").exists():     # an output matrix in two parts: the order of the words, which floats hold exactly
        words = np.load(head / "words.npy")
        lines.append(f"vec words {len(words)} {len(ours)}")
        ours = np.concatenate([ours, words.astype(np.float32)])
    (out / "small.bin").unlink(missing_ok=True)
    ours.tofile(out / "small.bin")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", type=Path)
    ap.add_argument("out", type=Path)
    for name in ("layers", "head", "drafter"):
        ap.add_argument(f"--{name}", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    new = []
    if a.drafter:
        for name in DRAFTER:
            new += part(a.drafter, "drafter", name)
    if a.layers:
        for l in range(LAYERS):
            # the attention outputs are the first that a pass may read from the disk when the memory is short: "disk"
            for k in ("q", "g", "k", "v", "o", "gu", "gu2", "d", "d2"):
                if k[-1] != "2" or (a.layers / f"L{l}.{k}.txt").exists():
                    new += part(a.layers, "layers", f"L{l}.{k}", "disk" if k == "o" else "mat")
    if a.head:
        for name in ("head", "head2"):
            if name == "head" or (a.head / f"{name}.txt").exists():
                new += part(a.head, "head", name)
    given = {line.split()[1] for line in new if not line.startswith("file")}
    replaced = lambda name: name in given or bool(a.layers) and name[0] == "L" or bool(a.head) and name == "head2"
    index, file, kept = [], None, set()
    for line in (l.split() for l in open(a.base / "index.txt")):
        if line[0] == "file":
            file = line[1]
        elif line[0] in ("mat", "disk"):
            if not replaced(line[1]):
                if file not in kept:
                    index.append(f"file {file}")
                    kept.add(file)
                index.append(" ".join(line))
        elif not (a.head and line[1] == "words"):
            index.append(" ".join(line))
    index += vectors(a.base, a.layers, a.head, a.drafter, a.out)
    head = [l for l in index if l.startswith("layers")]
    (a.out / "index.txt").write_text("\n".join(head + new + [l for l in index if l not in head]) + "\n")
    for name in {f.split("/")[0] for f in kept} | set(TABLES):
        if (a.base / name).exists():
            link(a.base / name, a.out / name)
    for name in ("layers", "head", "drafter"):
        if getattr(a, name):
            link(getattr(a, name), a.out / name)
    if a.drafter:
        for name in ("books.bin", "draft_head.bin"):
            if (a.drafter / name).exists():
                link(a.drafter / name, a.out / name)
    if not (a.base / "grids.bin").exists():
        link(Path(__file__).resolve().parent.parent / "src/grids.bin", a.out / "grids.bin")
    sizes = [int(l.split()[6]) for l in open(a.out / "index.txt") if l.split()[0] in ("mat", "disk")]
    print(f"{a.out}: {len(sizes)} matrices, {sum(sizes) / 1e9:.3f} GB")


main()
