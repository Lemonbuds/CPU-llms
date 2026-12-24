"""A complete weights directory in pieces below 500 MB, for a store that takes no larger files, and back.

  python pack.py cut WEIGHTS PIECES       all matrices one after the other in weights.bin.000, .001, ..., each matrix at a multiple of 4096 bytes
  python pack.py join PIECES WEIGHTS      checks every piece; needs as much disk space as the set has bytes

set.json has the index and the checksums. If PIECES holds an older set, only the pieces that differ are written. A network folder may keep in memory what it
has not sent yet, so the next piece waits until the memory is free again."""
import hashlib, json, os, sys, time
from pathlib import Path

PIECE, STEP, PAGE = 448 << 20, 16 << 20, 4096
TABLES = ("embed8.bin", "small.bin", "books.bin", "draft_head.bin", "grids.bin")


def available():
    return next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) << 10


def wait_for(memory, seconds=60):
    """Until this many bytes are available again."""
    end = time.time() + seconds
    while available() < memory and time.time() < end:
        time.sleep(0.1)


class Pieces:
    """One long file, written as NAME.000, NAME.001, ... Pieces that are there already, with the checksum in `old`, are left alone."""

    def __init__(self, folder, name, sums, old):
        self.folder, self.name, self.sums, self.old = folder, name, sums, old
        self.bytes, self.number, self.held, self.at_start = 0, 0, [], available()

    def write(self, data):
        data = memoryview(data)
        while len(data):
            x = data[:(self.number + 1) * PIECE - self.bytes]
            self.held.append(bytes(x))
            self.bytes += len(x)
            data = data[len(x):]
            if self.bytes == (self.number + 1) * PIECE:
                self.close()

    def close(self):
        if not self.held:
            return
        path, digest = self.folder / f"{self.name}.{self.number:03d}", hashlib.sha256()
        for x in self.held:
            digest.update(x)
        self.sums[path.name] = digest.hexdigest()
        there = self.old.get(path.name) == digest.hexdigest() and path.exists() and path.stat().st_size == sum(map(len, self.held))
        if not there:
            with open(path, "wb") as f:
                for x in self.held:
                    f.write(x)
                f.flush()
                os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        self.held, self.number = [], self.number + 1
        print(path.name, "was there" if there else "", flush=True)
        wait_for(self.at_start - 2 * PIECE)

    def copy(self, path, at=0, size=None):
        size = os.path.getsize(path) - at if size is None else size
        source = os.open(path, os.O_RDONLY)
        for a in range(at, at + size, STEP):
            data = os.pread(source, min(STEP, at + size - a), a)
            self.write(data)
            os.posix_fadvise(source, a, len(data), os.POSIX_FADV_DONTNEED)
        os.close(source)


def cut(weights, out):
    out.mkdir(parents=True, exist_ok=True)
    sums, index, file = {}, [], None
    old = json.loads((out / "set.json").read_text())["sha256"] if (out / "set.json").exists() else {}
    long = Pieces(out, "weights.bin", sums, old)
    for line in (l.split() for l in open(weights / "index.txt")):
        if line[0] == "file":
            file = line[1]
        elif line[0] in ("mat", "disk"):
            start = long.bytes
            long.copy(weights / file, int(line[5]), int(line[6]))
            long.write(bytes(-long.bytes % PAGE))
            index.append(" ".join(line[:5] + [str(start)] + line[6:]))
        else:
            index.append(" ".join(line))
    long.close()
    for name in TABLES:
        if (weights / name).exists():
            table = Pieces(out, name, sums, old)
            table.copy(weights / name)
            table.close()
    layers = [l for l in index if l.startswith("layers")]
    index = layers + ["file weights.bin"] + [l for l in index if l not in layers]
    (out / "set.json").write_text(json.dumps({"index": index, "sha256": sums}, indent=0))
    for name in old.keys() - sums.keys():
        (out / name).unlink(missing_ok=True)
    print(f"{long.bytes / 1e9:.3f} GB of matrices")


def join(pieces, out):
    out.mkdir(parents=True, exist_ok=True)
    about = json.loads((pieces / "set.json").read_text())
    for name in sorted({p.rsplit(".", 1)[0] for p in about["sha256"]}):
        with open(out / name, "wb") as f:
            for piece in sorted(p for p in about["sha256"] if p.rsplit(".", 1)[0] == name):
                data = (pieces / piece).read_bytes()
                if hashlib.sha256(data).hexdigest() != about["sha256"][piece]:
                    raise IOError(f"{piece} is damaged")
                f.write(data)
    (out / "index.txt").write_text("\n".join(about["index"]) + "\n")
    print(f"{out} is complete")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("cut", "join"):
        sys.exit(__doc__)
    {"cut": cut, "join": join}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
