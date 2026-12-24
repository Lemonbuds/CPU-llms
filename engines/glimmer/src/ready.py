"""Weights that somebody has published on Hugging Face in the engine's own format: index.txt and the files that it names, as rounding/assemble.py and `rounding/pack.py join` leave them.

A file comes in pieces, a few at a time, and what has arrived stays when the program is interrupted. A file gets its name only when its checksum is the published one, and index.txt comes
last, so that a directory with an index.txt is complete.
"""
import hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

from hub import HUB, PIECE, fetch

TABLES = ("books.bin", "draft_head.bin", "embed.bin", "embed8.bin", "grids.bin", "small.bin")      # what the engine opens beside the files in the index
AT_ONCE, BLOCK = 4, 16 << 20


class Ready:
    def __init__(self, name, out):
        """name: OWNER/NAME or OWNER/NAME@REVISION."""
        repo, _, revision = name.partition("@")
        about = json.loads(fetch(f"{HUB}/api/models/{repo}/revision/{revision or 'main'}?blobs=true"))
        self.at, self.out = f"{HUB}/{repo}/resolve/{about['sha']}/", out          # the files of one commit, even if the repository changes meanwhile
        self.published = {f["rfilename"]: f for f in about["siblings"]}
        if "index.txt" not in self.published:
            raise IOError(f"{name} has no index.txt, so it is not a set of weights for this engine")
        self.index = fetch(self.at + "index.txt")
        named = {l.split()[1] for l in self.index.decode().splitlines() if l.startswith("file ")}
        self.names = sorted(named | {t for t in TABLES if t in self.published}, key=self.size)
        for n in self.names:
            if n not in self.published or n != os.path.basename(n):
                raise IOError(f"{name} names the file {n} in its index and does not have it")

    def size(self, name):
        return self.published.get(name, {}).get("size", 0)

    def total(self):
        """Bytes of the whole set."""
        return sum(map(self.size, self.names))

    def missing(self):
        """Bytes that have not arrived yet."""
        return sum(self.size(n) - self.arrived(n) for n in self.names)

    def arrived(self, name):
        path = os.path.join(self.out, name)
        if os.path.exists(path) and os.path.getsize(path) == self.size(name):
            return self.size(name)
        return sum(min(PIECE, self.size(name) - k * PIECE) for k in self.pieces(path, name))

    def published_sum(self, name):
        """The checksum in the listing: SHA-256 of a large file, and for a small one that of git."""
        f = self.published[name]
        return f["lfs"]["sha256"] if f.get("lfs") else f["blobId"]

    def pieces(self, path, name):
        """The numbers of the pieces in PATH.part, from PATH.pieces, if they are of the file that is published now."""
        if not (os.path.exists(path + ".pieces") and os.path.exists(path + ".part")):
            return set()
        lines = open(path + ".pieces").read().split("\n")
        return {int(l) for l in lines[1:-1]} if lines[0] == f"{self.published_sum(name)} {PIECE}" else set()

    def check(self, name, path):
        """Whether a file is the published one."""
        large = self.published[name].get("lfs")
        sum_ = hashlib.sha256() if large else hashlib.sha1(b"blob %d\0" % self.size(name))
        with open(path, "rb") as f:
            while data := f.read(BLOCK):
                sum_.update(data)
        return sum_.hexdigest() == self.published_sum(name)

    def bring(self, name, progress):
        """One file."""
        path, size = os.path.join(self.out, name), self.size(name)
        if os.path.exists(path) and self.check(name, path):                         # it may be from an older state of the set
            return
        there = self.pieces(path, name)
        with open(path + ".part", "r+b" if there else "wb") as part, open(path + ".pieces", "a" if there else "w") as note:
            part.truncate(size)
            if not there:
                note.write(f"{self.published_sum(name)} {PIECE}\n")

            def one(k):
                data = fetch(self.at + name, k * PIECE, min(size, (k + 1) * PIECE))
                os.pwrite(part.fileno(), data, k * PIECE)
                return k, len(data)

            pool = ThreadPoolExecutor(AT_ONCE)
            try:
                for piece in as_completed([pool.submit(one, k) for k in range((size + PIECE - 1) // PIECE) if k not in there]):
                    k, n = piece.result()
                    os.fsync(part.fileno())                                       # the note must not be ahead of the data
                    note.write(f"{k}\n")
                    note.flush()
                    progress(n)
            finally:
                pool.shutdown(cancel_futures=True)
        os.remove(path + ".pieces")
        if not self.check(name, path + ".part"):
            os.remove(path + ".part")
            raise IOError(f"{name} arrived damaged. The same command fetches it again.")
        os.replace(path + ".part", path)

    def run(self):
        os.makedirs(self.out, exist_ok=True)
        total, left, start, shown = self.total(), self.missing(), time.time(), [0.0]
        got = [0]

        def progress(n):
            got[0] += n
            now = time.time()
            if now - shown[0] > (1 if sys.stdout.isatty() else 30) or got[0] == left:
                shown[0] = now
                speed = got[0] / max(1e-3, now - start)
                print(f"{'' if not sys.stdout.isatty() else chr(13)}{(total - left + got[0]) / 1e9:.1f} of {total / 1e9:.1f} GB, {speed / 1e6:.0f} MB/s, {(left - got[0]) / speed / 60:.0f} minutes left   ",
                      end="" if sys.stdout.isatty() and got[0] < left else "\n", flush=True)

        for name in self.names:
            self.bring(name, progress)
        path = os.path.join(self.out, "index.txt")
        with open(path + ".part", "wb") as f:
            f.write(self.index)
        if not self.check("index.txt", path + ".part"):
            raise IOError("index.txt arrived damaged. The same command fetches it again.")
        os.replace(path + ".part", path)
