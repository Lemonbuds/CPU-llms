#!/usr/bin/env python3
"""Puts the matrices that a run reads from the disk in every pass into a newly written file, byte for byte, and says which ones the engine may read so.

Two reasons (README, Part 13):
  * On the machines of this project a file is read at 2 to 3 GB/s for some time after it was written, and the same bytes in a file that is
    some hours old at 0.6 GB/s (O_DIRECT, 8 MB reads, one reader or 32). With keys and values of 128K tokens in memory a pass reads 0.3 to 2 GB of
    weights from the disk, so the age of that file decides whether the disk or the processor sets the pace.
  * engine/convert.py marks only the attention outputs (o) as `disk`, 0.73 GB in all. With --stream q,g,o the engine may take
    any of the 156 attention matrices from the disk, 2.18 GB: room for the keys and values of a second and a third long document.
    (serve_many --compact chooses the matrices itself and writes its own index; it needs this tool only for the copy. --copy d adds the
    52 down projections, 3.4 GB, for more documents than three.)

  python3 fresh_weights.py --from CONVERTED_DIR --out NEW_DIR [--copy q,g,o] [--stream q,g,o] [--name fresh.bin]

NEW_DIR gets the file of copies, an index.txt in the order of the first one (the order of a pass, in which the engine reads streamed matrices),
and links to the other files. --copy with an empty list copies nothing and only writes the index, for a second choice of --stream on the same files.
Every copy is read back and compared with its source.
"""
import argparse, os, time

ap = argparse.ArgumentParser(); ap.add_argument("--from", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--copy", default="q,g,o"); ap.add_argument("--stream", default="q,g,o"); ap.add_argument("--name", default="fresh.bin")
a = ap.parse_args(); src = getattr(a, "from"); os.makedirs(a.out, exist_ok=True); t0 = time.time()
copy = {x for x in a.copy.split(",") if x}; stream = {x for x in a.stream.split(",") if x}; PAGE = 4096; STEP = 128 << 20


def pages(n): return (n + PAGE - 1) // PAGE * PAGE


lines, current, moved, fds = [], None, [], {}
out = open(os.path.join(a.out, a.name), "wb") if copy else None; at = 0; since = 0
for line in open(os.path.join(src, "index.txt")):
    p = line.split()
    if not p: continue
    if p[0] == "file": current = p[1]; continue
    if p[0] not in ("mat", "disk"): lines.append((None, line.strip())); continue
    kind = p[1].rsplit(".", 1)[-1] if p[1][0] == "L" and "." in p[1] else ""
    if kind in ("q", "g", "o", "d"): p[0] = "disk" if kind in stream else "mat"  # what a step of the engine can wait for: attention matrices (14 MB) and down projections (65 MB)
    if kind not in copy: lines.append((current, " ".join(p))); continue
    if current not in fds: fds[current] = os.open(os.path.join(src, current), os.O_RDONLY)
    n = pages(int(p[6])); data = os.pread(fds[current], n, int(p[5])); data += bytes(n - len(data))       # the last matrix of a file may end before its page does
    moved.append((current, int(p[5]), at, n)); p[5] = str(at); lines.append((a.name, " ".join(p))); out.write(data); at += n; since += n
    if since >= STEP: out.flush(); os.fsync(out.fileno()); os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED); since = 0       # not through the page cache of a machine whose memory the weights fill
if out:
    out.flush(); os.fsync(out.fileno()); os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED); out.close()
    back = os.open(os.path.join(a.out, a.name), os.O_RDONLY)
    for name, was, now, n in moved:
        x = os.pread(fds[name], n, was); x += bytes(n - len(x))
        if os.pread(back, n, now) != x: raise SystemExit(f"the copy differs from {name} at {was}")
    os.posix_fadvise(back, 0, 0, os.POSIX_FADV_DONTNEED); os.close(back)
    for fd in fds.values(): os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
with open(os.path.join(a.out, "index.txt"), "w") as f:
    current = None
    for name, line in lines:
        if name is not None and name != current: f.write(f"file {name}\n"); current = name
        f.write(line + "\n")
for name in sorted({n for n, _ in lines if n and not (copy and n == a.name)} | {"embed.bin", "small.bin", "books.bin", "grids.bin"}):
    if os.path.exists(os.path.join(src, name)) and not os.path.lexists(os.path.join(a.out, name)): os.symlink(os.path.realpath(os.path.join(src, name)), os.path.join(a.out, name))
may = sum(1 for _, l in lines if l.startswith("disk "))
print(f"{len(moved)} matrices, {at / 1e9:.3f} GB, copied and compared in {time.time() - t0:.0f} s; {may} matrices may be read from the disk in every pass")
