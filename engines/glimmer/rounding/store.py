"""Rounded matrices in the engine's formats, each in a file of its own, NAME.bin, with its line for the index in NAME.txt. assemble.py puts them together."""
import ctypes
from pathlib import Path

import numpy as np
import torch

from passes import THREADS, WIDTH, Packed, here


class Store:
    FOUR, THREE = 4, 5                               # the trellis codes of 4 and 3 bits in src/codes.h

    def __init__(self, folder):
        self.folder, self.bytes = Path(folder), 0
        self.folder.mkdir(parents=True, exist_ok=True)
        P, L, I, S = ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_size_t
        size = ctypes.POINTER(S)
        self.lib = ctypes.CDLL(str(here / "libconvert.so"))
        self.lib.encode_indices.restype = S
        self.lib.encode_indices.argtypes = [P, P, L, L, I, I, P, S, size, size, size]
        self.lib.weights.argtypes = [P, I, L, L, S, S, P]

    def write(self, name, outputs, inputs, symbols, scales):
        """A part that `rounded` gave. With 3 bits its scales are [groups, pairs of outputs, 2], with 4 bits [groups, outputs]."""
        code = self.FOUR if scales.dim() == 2 else self.THREE
        sizes = [ctypes.c_size_t() for _ in range(3)]
        room = np.empty(outputs * inputs // 8 * 5 + (1 << 20), np.uint8)
        n = self.lib.encode_indices(symbols.contiguous().data_ptr(), scales.contiguous().data_ptr(), outputs, inputs, code, THREADS, room.ctypes.data, room.nbytes,
                                    *(ctypes.byref(s) for s in sizes))
        if not n:
            raise ValueError(f"{name} cannot be stored")
        self.bytes += n
        with open(self.folder / f"{name}.bin", "wb") as f:
            room[:n].tofile(f)
            f.write(bytes(-n % 4096))                # the engine reads whole pages
        line = [name, code, outputs, inputs, n, *(s.value for s in sizes)]
        (self.folder / f"{name}.txt").write_text(" ".join(map(str, line)))

    def has(self, name):
        return (self.folder / f"{name}.txt").exists()

    def read(self, name):
        """The values, for mixed inputs."""
        _, code, outputs, inputs, n, gap, side, _ = (self.folder / f"{name}.txt").read_text().split()
        self.bytes += int(n)
        data = np.fromfile(self.folder / f"{name}.bin", np.uint8)
        w = torch.empty(int(outputs), int(inputs))
        self.lib.weights(data.ctypes.data, int(code), int(outputs), int(inputs), int(gap), int(side), w.data_ptr())
        return w

    def layer(self, l):
        """The rounded layer, ready for products."""
        m = {k: Packed(self.read(f"L{l}.{k}"), mixed=True) for k in "qgkvo"}
        both = [self.read(f"L{l}.{k}").view(-1, 2, 16, WIDTH) for k in ("gu", "gu2") if self.has(f"L{l}.{k}")]
        for i, k in enumerate(("gate", "up")):
            m[k] = Packed(torch.cat([x[:, i].reshape(-1, WIDTH) for x in both]), mixed=True)
        del both
        m["down"] = Packed(torch.cat([self.read(f"L{l}.{k}") for k in ("d", "d2") if self.has(f"L{l}.{k}")], 1), mixed=True)
        return m
