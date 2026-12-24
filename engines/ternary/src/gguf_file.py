"""Reads GGUF files, on the disk or straight from a web server: the metadata, the table of tensors and their bytes. Nothing in the file is executed."""
import mmap, struct, time, urllib.request
import numpy as np

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Remote:
    """A file at an https address, of which only the parts that are asked for are fetched. So a model can be converted without a copy of the original on the disk."""
    PIECE, KEPT = 32 << 20, 4                                                       # bytes of a request; how many of them stay in the memory
    def __init__(self, url): self.url, self.size, self.kept = url, None, {}; self.piece(0)
    def __len__(self): return self.size

    def piece(self, k):
        if k not in self.kept:
            out, a = bytearray(), k * self.PIECE
            for attempt in range(12):                                               # goes on where a connection was cut
                try:
                    with urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={a + len(out)}-{a + self.PIECE - 1}", "User-Agent": "gguf-file"}), timeout=60) as r:
                        if r.status != 206: raise ValueError("this server does not give parts of a file")
                        self.size = int(r.headers["Content-Range"].split("/")[1])
                        while x := r.read(1 << 20): out += x
                except OSError as e:
                    if attempt == 11: raise
                    time.sleep(min(2 ** attempt, 30))
                if self.size and len(out) == min(self.PIECE, self.size - a): break
            else: raise OSError("the file could not be read to the end")
            self.kept = {**dict(list(self.kept.items())[1 - self.KEPT:]), k: out}
        return self.kept[k]

    def __getitem__(self, s): a, b, P = s.start, s.stop, self.PIECE; return b"".join(memoryview(self.piece(k))[max(a - k * P, 0):b - k * P] for k in range(a // P, (b - 1) // P + 1))


class GGUF:
    """tensors: name -> (sizes, type, offset from base); meta: the metadata. path: a file, or its https address."""
    def __init__(self, path):
        if path.startswith("https://"): self.map = Remote(path)
        else:
            with open(path, "rb") as f: self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, count, pairs = struct.unpack("<4sIQQ", self.map[0:24]); assert magic == b"GGUF" and version in (2, 3); self.at = 24
        self.meta = {}
        for _ in range(pairs): key = self.text(); self.meta[key] = self.value(self.number("I"))
        self.tensors = {}
        for _ in range(count): name = self.text(); sizes = [self.number("Q") for _ in range(self.number("I"))]; self.tensors[name] = (sizes, self.number("I"), self.number("Q"))
        step = self.meta.get("general.alignment", 32); self.base = -(-self.at // step) * step
        order = sorted(self.tensors, key=lambda n: self.tensors[n][2]); ends = [self.tensors[n][2] for n in order[1:]] + [len(self.map) - self.base]
        self.bytes = {n: e - self.tensors[n][2] for n, e in zip(order, ends)}

    def take(self, form): n = struct.calcsize(form); v = struct.unpack(form, self.map[self.at:self.at + n]); self.at += n; return v
    def number(self, kind): return self.take("<" + kind)[0]
    def text(self): n = self.number("Q"); v = self.map[self.at:self.at + n] if n else b""; self.at += n; return v.decode("utf-8", "replace")

    def value(self, kind):
        if kind == 8: return self.text()
        if kind != 9: return self.number(SCALARS[kind])
        kind, n = self.number("I"), self.number("Q")
        if kind == 8: return [self.text() for _ in range(n)]
        return list(self.take(f"<{n}{SCALARS[kind]}")) if n else []

    def part(self, at, n): return np.frombuffer(self.map[at:at + n], np.uint8) if isinstance(self.map, Remote) else np.frombuffer(self.map, np.uint8, n, at)
    def raw(self, name): return self.part(self.base + self.tensors[name][2], self.bytes[name])

    def floats(self, name):
        sizes, kind, offset = self.tensors[name]; kind = {0: np.float32, 1: np.float16}[kind]
        return self.part(self.base + offset, int(np.prod(sizes)) * kind().itemsize).view(kind).astype(np.float32)
