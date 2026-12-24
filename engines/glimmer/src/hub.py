"""Files that are published on Hugging Face, whole or in parts. Needs nothing beside Python, except certifi where Python knows no authorities for https."""
import os, ssl, time, urllib.error, urllib.request

HUB = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
PIECE = 64 << 20                                # a broken connection costs no more than this


def certificates():
    """For https: the authorities that this Python knows, or those of certifi if it knows none, as that of python.org on a Mac."""
    known = ssl.get_default_verify_paths()
    if known.cafile or known.capath: return ssl.create_default_context()
    import certifi
    return ssl.create_default_context(cafile=certifi.where())


TRUST = certificates()


def fetch(url, lo=None, hi=None, tries=12):
    """Bytes [lo, hi) of a published file, or all of it. Tries again for a while when the connection breaks, and waits when the server asks for it."""
    if lo is not None and hi - lo > PIECE: return b"".join(fetch(url, a, min(hi, a + PIECE), tries) for a in range(lo, hi, PIECE))
    for k in range(tries):
        wait = 1 + k
        try:
            h = {"User-Agent": "python"}
            if lo is not None: h["Range"] = f"bytes={lo}-{hi - 1}"
            b = urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120, context=TRUST).read()
            if lo is None or len(b) == hi - lo: return b
            err = IOError(f"{url}: {len(b)} bytes instead of {hi - lo}")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404): raise
            err, asked = e, e.headers.get("Retry-After", ""); wait = min(int(asked), 300) if asked.isdigit() else 30 if e.code == 429 else 1 + k
        except Exception as e: err = e
        time.sleep(wait)
    raise err


def get(repo, revision, name, lo=None, hi=None):
    """The same for a file of one of Meta's repositories."""
    return fetch(f"{HUB}/meta-models/{repo}/resolve/{revision}/{name}", lo, hi)
