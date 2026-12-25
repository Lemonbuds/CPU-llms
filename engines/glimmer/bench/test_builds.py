"""Do builds of the engine for different processors compute the same? Each one reads a text, takes passes over random draft trees and makes a draft, on a small
model (small_model.py); everything that comes back is compared bit for bit. Prints the times too.

    python bench/test_builds.py SMALL_MODEL_DIR LIB LIB...

To build for a processor without AMX on one that has it: g++ ... -march=native -mno-amx-tile -mno-amx-int8 -mno-amx-bf16, or -march=cascadelake. Without AVX-512:
-march=alderlake (AVX2 with VNNI) or -march=haswell (AVX2 only). To see whether the last digits depend on the compiler, compare a build with -ffp-contract=off
with one with -ffp-contract=fast, in which it may round a product and a sum once instead of twice.
"""
import hashlib, json, subprocess, sys, time

import numpy as np

from test_engine import FAR, Glimmer, bits, glimmer, random_tree, read, text

CASES = {"16-bit cache": (4096, 700, 0), "8-bit cache": (16384, 4000, 1), "packed units of 5 and 6 bits": (16384, 4000, 56)}     # positions of the cache, tokens of the text, compact


def run(weights, lib, case):
    cap, length, compact = CASES[case]
    rng = np.random.default_rng(3)
    tokens = text(rng, length + 400)
    g = Glimmer(lib, weights, cap, room=int(3.2e9), back=2048, compact=compact)

    start = time.time()
    results = [read(g, tokens[:length], 96)]
    seconds = time.time() - start

    g.rewind(0), g.tokens.clear()
    g.prefill(tokens[:length])                                                    # once more, now for the drafter too
    at = length
    for _ in range(12):
        limit = FAR - g.n % FAR if g.compact else 16
        tok, par, path = random_tree(rng, tokens[at:at + 20], limit)
        results.append(bits(*g.forward(tok, par)))
        g.commit(path)
        at += len(path)
    ids, scores = np.empty((glimmer.BLOCK - 1, glimmer.TOP), np.int32), np.empty((glimmer.BLOCK - 1, glimmer.TOP), np.float32)
    g.c.gx_draft(g.e, tokens[at], ids.ctypes.data, scores.ctypes.data)
    results.append(bits(ids, scores))

    passes = []
    for _ in range(15):
        start = time.time()
        g.forward(tokens[at:at + 16])
        passes.append(time.time() - start)
    print(json.dumps({"checksum": hashlib.sha256(b"".join(x.tobytes() for x in results)).hexdigest(), "reading, s": round(seconds, 2),
                      "a pass of 16, ms": round(1000 * float(np.median(passes)), 1)}))


def main(weights, libs):
    for case in CASES:
        found = []
        for lib in libs:
            r = subprocess.run([sys.executable, sys.argv[0], weights, lib, "--case", case], capture_output=True, text=True)
            if r.returncode:
                sys.exit(r.stderr)
            found.append(json.loads(r.stdout))
            print(case, lib, {k: v for k, v in found[-1].items() if k != "checksum"}, flush=True)
        assert len({x["checksum"] for x in found}) == 1, "the results differ"
        print(f"{case}: all the same")


if __name__ == "__main__":
    if "--case" in sys.argv:
        run(sys.argv[1], sys.argv[2], sys.argv[4])
    else:
        main(sys.argv[1], sys.argv[2:])
