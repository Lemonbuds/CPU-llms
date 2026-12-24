"""Rounded matrices in the engine's formats, each in a file of its own, NAME.bin, with its line for the index in NAME.txt. assemble.py puts them together."""
import ctypes
from pathlib import Path

import numpy as np
import torch

from passes import THREADS, WIDTH, Packed, here


class Store:
    class Matrix(ctypes.Structure):
        _fields_ = [("codes", ctypes.c_void_p), ("scales", ctypes.c_void_p), ("offsets", ctypes.c_void_p)]

    def __init__(self, folder):
        self.folder, self.bytes = Path(folder), 0
        self.folder.mkdir(parents=True, exist_ok=True)
        P, L, I, S = ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_size_t
        size = ctypes.POINTER(S)
        self.lib = ctypes.CDLL(str(here / "libconvert.so"))
        self.lib.encode_pairs.restype = self.lib.encode.restype = S
        self.lib.encode_pairs.argtypes = [P, P, L, L, I, P, S, size, size, size]
        self.lib.encode.argtypes = [ctypes.POINTER(self.Matrix), I, L, L, I, I, P, S, size, size, size]
        self.lib.weights.argtypes = [P, I, L, L, S, S, P]

    def write(self, name, outputs, inputs, codes, scales, offsets, fine):
        sizes = [ctypes.c_size_t() for _ in range(3)]
        room = np.empty(outputs * inputs // 8 * 5 + (1 << 20), np.uint8)
        target = (outputs, inputs), (THREADS, room.ctypes.data, room.nbytes, *(ctypes.byref(s) for s in sizes))
        if fine:
            c = codes.permute(1, 0, 2).reshape(outputs, inputs).numpy()
            c = np.ascontiguousarray(c[:, ::2] | c[:, 1::2] << 4)
            s, o = (np.ascontiguousarray(x.T.numpy()) for x in (scales, offsets))
            n = self.lib.encode(self.Matrix(c.ctypes.data, s.ctypes.data, o.ctypes.data), 1, *target[0], 0, *target[1])
        else:
            n = self.lib.encode_pairs(codes.contiguous().data_ptr(), scales.contiguous().data_ptr(), *target[0], *target[1])
        assert n, name
        self.bytes += n
        with open(self.folder / f"{name}.bin", "wb") as f:
            room[:n].tofile(f)
            f.write(bytes(-n % 4096))                # the engine reads whole pages
        line = [name, 0 if fine else 3, outputs, inputs, n, *(s.value for s in sizes)]
        (self.folder / f"{name}.txt").write_text(" ".join(map(str, line)))

    def has(self, name):
        return (self.folder / f"{name}.txt").exists()

    def read(self, name):
        _, code, outputs, inputs, n, gap, side, _ = (self.folder / f"{name}.txt").read_text().split()
        self.bytes += int(n)
        data = np.fromfile(self.folder / f"{name}.bin", np.uint8)
        w = torch.empty(int(outputs), int(inputs))
        self.lib.weights(data.ctypes.data, int(code), int(outputs), int(inputs), int(gap), int(side), w.data_ptr())
        return w

    def layer(self, l):
        """The rounded layer, ready for products."""
        m = {k: Packed(self.read(f"L{l}.{k}")) for k in "qgkvo"}
        both = [self.read(f"L{l}.{k}").view(-1, 2, 16, WIDTH) for k in ("gu", "gu2") if self.has(f"L{l}.{k}")]
        for i, k in enumerate(("gate", "up")):
            m[k] = Packed(torch.cat([x[:, i].reshape(-1, WIDTH) for x in both]))
        del both
        m["down"] = Packed(torch.cat([self.read(f"L{l}.{k}") for k in ("d", "d2") if self.has(f"L{l}.{k}")], 1))
        return m
