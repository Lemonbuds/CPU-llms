"""A test model of the first layers of a converted model: links to its files and a shorter index. It checks the whole engine in seconds and in 1.6 GB.

    python bench/small_model.py CONVERTED_DIR NEW_DIR [--layers 4] [--no-drafter]

Four layers are the least with all kinds of attention: every fourth layer sees the whole context, the others a window.
"""
import argparse, os

ap = argparse.ArgumentParser()
ap.add_argument("source")
ap.add_argument("out")
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--no-drafter", action="store_true")
a = ap.parse_args()

source = os.path.abspath(a.source)
os.makedirs(a.out)
for name in os.listdir(source):
    if name != "index.txt" and not (a.no_drafter and name == "drafter.bin"):
        os.symlink(os.path.join(source, name), os.path.join(a.out, name))

lines = []
for line in open(os.path.join(source, "index.txt")):
    kind, name = line.split()[:2]                                                 # names: L7.q is a matrix of layer 7, D2.q one of the drafter
    if kind == "layers":
        line = f"layers {a.layers}\n"
    elif name[0] == "L" and int(name[1:].split(".")[0]) >= a.layers:
        continue
    elif a.no_drafter and (name[0] == "D" or name == "drafter.bin"):
        continue
    lines.append(line)
open(os.path.join(a.out, "index.txt"), "w").writelines(lines)
print(f"{a.out}: {a.layers} layers{', no drafter' if a.no_drafter else ' and the drafter'}")
