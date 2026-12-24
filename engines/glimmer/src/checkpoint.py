"""Tensors of the published checkpoints of Muse Glimmer 1.5, read by HTTP ranges."""
import json, ssl, struct, time, urllib.error, urllib.request
import numpy as np

HUB = "https://huggingface.co/meta-models/%s/resolve/%s/%s"
TARGET, DRAFT = "Muse-Glimmer-1.5-30B-INT4", "Muse-Glimmer-1.5-30B-INT4-assistant"
PIECE = 64 << 20                                # a broken connection costs no more than this


def certificates():
    """For https: the authorities that this Python knows, or those of certifi if it knows none, as that of python.org on a Mac."""
    known = ssl.get_default_verify_paths()
    if known.cafile or known.capath: return ssl.create_default_context()
    import certifi
    return ssl.create_default_context(cafile=certifi.where())


TRUST = certificates()


def get(repo, revision, name, lo=None, hi=None):
    """Bytes [lo, hi) of a published file, or all of it. Tries again for a while when the connection breaks, and waits when the server asks for it."""
    if lo is not None and hi - lo > PIECE: return b"".join(get(repo, revision, name, a, min(hi, a + PIECE)) for a in range(lo, hi, PIECE))
    for k in range(12):
        wait = 1 + k
        try:
            h = {"User-Agent": "python"}
            if lo is not None: h["Range"] = f"bytes={lo}-{hi - 1}"
            b = urllib.request.urlopen(urllib.request.Request(HUB % (repo, revision, name), headers=h), timeout=120, context=TRUST).read()
            if lo is None or len(b) == hi - lo: return b
            err = IOError(f"{name}: {len(b)} bytes instead of {hi - lo}")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404): raise
            err, asked = e, e.headers.get("Retry-After", ""); wait = min(int(asked), 300) if asked.isdigit() else 30 if e.code == 429 else 1 + k
        except Exception as e: err = e
        time.sleep(wait)
    raise err


class Checkpoint:
    def __init__(self, repo, revision="main"):
        self.at = repo, revision; self.map = json.loads(get(repo, revision, "model.safetensors.index.json"))["weight_map"]; self.head = {}
        for f in sorted(set(self.map.values())):
            n = struct.unpack("<Q", get(repo, revision, f, 0, 8))[0]; self.head[f] = (8 + n, json.loads(get(repo, revision, f, 8, 8 + n)))
    def span(self, name):
        base, h = self.head[self.map[name]]; o = h[name]["data_offsets"]; return self.map[name], base + o[0], base + o[1], h[name]
    def read(self, name):
        f, lo, hi, h = self.span(name); return np.frombuffer(get(*self.at, f, lo, hi), {"BF16": np.uint16, "F16": np.uint16, "U8": np.uint8, "F32": np.float32}[h["dtype"]]).reshape(h["shape"])
    def bf16(self, name):
        x = self.read(name); return (x.astype(np.uint32) << 16).view(np.float32) if x.dtype == np.uint16 else x
    def int4(self, name):                       # codes, scales, offsets; one request when they are neighbours in the file
        s = [self.span(f"{name}.weight_{k}") for k in ("packed", "scale", "offset")]; lo, hi = min(x[1] for x in s), max(x[2] for x in s)
        if len({x[0] for x in s}) == 1 and hi - lo < sum(x[2] - x[1] for x in s) + (1 << 20):
            b = get(*self.at, s[0][0], lo, hi); return [np.frombuffer(b, t, (x[2] - x[1]) // np.dtype(t).itemsize, x[1] - lo).reshape(x[3]["shape"]) for x, t in zip(s, (np.uint8, np.uint16, np.uint16))]
        return [self.read(f"{name}.weight_{k}") for k in ("packed", "scale", "offset")]
