#!/usr/bin/env python3
"""Does src/ready.py fetch a published set of weights rightly, also when it is interrupted, when a file arrives damaged, and when the set changes meanwhile?

  python3 test_ready.py

A web server on this computer plays Hugging Face, with a small made-up set. Takes a few seconds and needs nothing beside Python.
"""
import hashlib, http.server, json, os, random, re, shutil, sys, tempfile, threading, urllib.parse


class Hub(http.server.BaseHTTPRequestHandler):
    files, commit, large = {}, "", 50_000                                         # content by name; files above `large` bytes are listed with SHA-256, as those in git's large file storage
    asked, spoil, stop_after = [], None, None                                     # ranges that were asked for; a file of which a byte is wrong; answers until the connection fails for good

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path == "/api/models/somebody/set/revision/main":
            return self.answer(json.dumps({"sha": self.commit, "siblings": [self.about(n, d) for n, d in self.files.items()]}).encode())
        name = re.fullmatch(rf"/somebody/set/resolve/{self.commit}/(.*)", url.path)
        if not name or name[1] not in self.files:
            return self.send_error(404)
        data, part = self.files[name[1]], re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if part:
            Hub.asked.append((name[1], int(part[1])))
            if self.stop_after is not None and len(self.asked) > self.stop_after:
                return self.send_error(403)
            data = data[int(part[1]):int(part[2]) + 1]
        if self.spoil == name[1]:
            data = bytes([data[0] ^ 1]) + data[1:]
        self.answer(data, 206 if part else 200)

    def about(self, name, data):
        git = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        return {"rfilename": name, "size": len(data), "blobId": git, **({"lfs": {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}} if len(data) > self.large else {})}

    def answer(self, data, code=200):
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *words):
        pass


def publish(seed):
    """A new state of the set."""
    some = random.Random(seed)
    Hub.files = {"weights.bin": some.randbytes(1_234_567), "small.bin": some.randbytes(40_001), "books.bin": some.randbytes(300_000), "README.md": b"words",
                 "index.txt": b"layers 1\nfile weights.bin\nmat L0.q 0 32 256 0 4096\n"}
    Hub.commit, Hub.asked, Hub.spoil, Hub.stop_after = f"{seed:040x}", [], None, None


def fails(set_, words):
    try:
        set_.run()
    except Exception as e:
        assert words in str(e), (words, e)
        return True
    raise AssertionError("it did not notice: " + words)


def main():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}"
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = "127.0.0.1"
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    import ready
    ready.PIECE = 100_000
    out, wanted = tempfile.mkdtemp(), ("books.bin", "index.txt", "small.bin", "weights.bin")
    whole = lambda: sorted(os.listdir(out)) == sorted(wanted) and all(open(os.path.join(out, n), "rb").read() == Hub.files[n] for n in wanted)
    new = lambda: ready.Ready("somebody/set", out)

    publish(1)
    new().run()
    assert whole()
    print("a set arrives as it was published")

    shutil.rmtree(out)
    publish(2)
    Hub.stop_after = 9
    fails(new(), "403")
    first = new()
    assert not os.path.exists(os.path.join(out, "index.txt")) and 0 < first.missing() < first.total()
    missing, Hub.asked, Hub.stop_after = first.missing(), [], None
    new().run()
    again = sum(min(100_000, len(Hub.files[n]) - at) for n, at in Hub.asked)
    assert whole() and again == missing, (again, missing)
    print(f"after an interruption it goes on: {first.total() - missing} bytes were there, the other {again} came later")

    shutil.rmtree(out)
    publish(3)
    Hub.stop_after = 9
    fails(new(), "403")
    publish(4)
    new().run()
    assert whole()
    print("pieces of an older state of the set are not mixed with the new one")

    for name in ("weights.bin", "small.bin", "index.txt"):
        shutil.rmtree(out)
        publish(5)
        Hub.spoil = name
        fails(new(), f"{name} arrived damaged")
        assert not os.path.exists(os.path.join(out, "index.txt"))
        Hub.spoil = None
        new().run()
        assert whole()
    print("a damaged file is noticed, and fetched again the next time")

    publish(6)
    Hub.files["index.txt"] = b"layers 1\nfile ../../weights.bin\n"
    Hub.files["../../weights.bin"] = b"x"
    try:
        new()
        raise AssertionError("a file outside of the directory")
    except IOError as e:
        assert "names the file" in str(e)
    print("a file outside of the directory is refused")
    shutil.rmtree(out)


if __name__ == "__main__":
    main()
