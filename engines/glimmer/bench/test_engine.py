"""Tests of the whole engine on a small model (small_model.py): what must be equal is equal bit for bit.

    python bench/test_engine.py libglimmer.so SMALL_MODEL_DIR

1. A position gets the same logits alone and in a pass with others, as a path in a random draft tree, and whether the text before it was read with scores or
   without, when a pass leaves out most of the last layer.
2. A context that was saved and loaded again, in full or only its rings, goes on with the same logits, and so does one that was stepped back.
3. A text written with draft trees and copies from the context is the one that plain decoding writes, whether the drafts are right or wrong.
4. So is the answer to a long question that follows a reply in the same context.
5. A drafter that is told to look back to a position only gives the words of one whose context begins there.
6. With less memory than the weights need, matrices come from the disk in every pass, not many more than are missing, and the logits stay the same. So they do
   if the context gives up memory first.
7. Several contexts that share their passes, and the first part of whose texts is copied from one to the others, get the logits and the inputs of the drafter
   that each gets alone.
8. A question behind a long text is answered without reading the text again and with the logits of a new context, even if a grid of the 8-bit cache has become
   coarser since. If the engine could not keep what the coarser grid replaced they are close, not equal. Saved contexts follow such steps back.

1 to 5 with the 16-bit cache of short contexts, with the 8-bit cache of long ones and with packed units of 6 bits. The texts are random tokens, with passages that occur twice, in
messages.
"""
import ctypes, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import glimmer
from glimmer import FAR, Glimmer, Pick, generate


def text(rng, n):
    t = rng.integers(1000, 100000, n)
    for at in range(3000, n - 100, 1500):                                          # quotations of what the drafter no longer sees
        t[at:at + 40] = t[at - 2500:at - 2460]
    return t.tolist()


def bits(ids, z):
    """What a pass returned, as integers: a row for every position with its 64 best tokens and the bits of their logits."""
    return np.concatenate((ids, z.view(np.int32)), 1)


def read(g, tokens, step):
    """The same for every token of a text that goes on from here, `step` positions a pass."""
    rows = []
    for i in range(0, len(tokens), step):
        part = tokens[i:i + step]
        rows.append(bits(*g.forward(part)))
        g.commit(np.arange(len(part)))
    return np.concatenate(rows)


def random_tree(rng, tokens, limit):
    """A tree in which the next tokens of the text are one path, of a random length, and the other nodes are random. limit: most levels."""
    tok, par, path, depth = [tokens[0]], [-1], [0], [0]
    size, longest = int(rng.integers(2, 17)), min(int(rng.integers(1, 17)), limit)
    while len(tok) < size and limit > 1:
        if len(path) < longest and rng.random() < .7:
            node, token = path[-1], tokens[len(path)]
            path.append(len(tok))
        else:
            node, token = int(rng.integers(0, len(tok))), int(rng.integers(0, 200000))
            node = node if depth[node] + 1 < limit else 0
        tok.append(token), par.append(node), depth.append(depth[node] + 1)
    return tok, par, path


def test_trees(g, tokens, prompt, rounds, rng):
    g.prefill(tokens[:prompt], drafter=False)
    at, seen = prompt, []
    for _ in range(rounds):
        limit = FAR - g.n % FAR if g.compact else 16                               # a tree must not cross a step of the 8-bit cache
        tok, par, path = random_tree(rng, tokens[at:at + 20], limit)
        ids, z = g.forward(tok, par)
        g.commit(path)
        at += len(path)
        seen.append(bits(ids[path], z[path]))
    if not g.rewind(prompt):
        g.rewind(0), g.prefill(tokens[:prompt], drafter=False)
    alone = read(g, tokens[prompt:at], 1)
    assert np.array_equal(np.concatenate(seen), alone)
    g.rewind(0), read(g, tokens[:prompt], 96)
    assert np.array_equal(read(g, tokens[prompt:at], 16), alone), "after a text that was read with scores"
    return f"{at - prompt} positions in {rounds} trees"


def test_saved(g, tokens, prompt):
    where, more = tempfile.mkdtemp(), tokens[prompt:prompt + 600]
    try:
        g.rewind(0)
        read(g, tokens[:prompt // 2], 96), g.save(where, 0)
        read(g, tokens[prompt // 2:prompt], 96), g.save(where, prompt // 2)
        first = read(g, more, 37)
        g.load(where, ring_only=True)
        assert np.array_equal(first, read(g, more, 37)), "only the rings"
        g.load(where)
        assert np.array_equal(first, read(g, more, 37)), "in full"
        if g.rewind(prompt):
            assert np.array_equal(first, read(g, more, 37)), "stepped back"
    finally:
        shutil.rmtree(where)
    return f"{len(more)} positions after {prompt}"


def test_generate(g, tokens, prompt, count, rng):
    passes, drafts = [], glimmer.best_first

    def write(width, copies=False):
        n = []
        g.rewind(0), g.tokens.clear()
        out = generate(g, tokens[:prompt], count, width, Pick(.7), (), lambda *x: n.append(x), copies)
        passes.append(len(n))
        return out

    def knowing(children, anchor, width, depth, **options):
        """The drafter is hardly ever right about a small model on random tokens. This tree has a path with the text that plain decoding wrote."""
        right = plain[g.n - prompt + 1:][:int(rng.integers(0, min(depth, width) + 1))]
        tok, par, p = drafts(children, anchor, width - len(right), depth=depth, **options)
        return tok + right, par + [i - 1 if i > len(tok) else -1 for i in range(len(tok), len(tok) + len(right))], p

    plain = write(0)
    assert plain == write(15, True), "with the drafter and copies"
    glimmer.best_first = knowing
    try:
        assert plain == write(15), "with drafts that are often right"
    finally:
        glimmer.best_first = drafts
    return f"{count} tokens after {prompt}, passes {passes}"


def test_question(g, tokens, prompt, count):
    write = lambda text, width: generate(g, text, count, width, Pick(.7), (), lambda *x: None)
    g.rewind(0), g.tokens.clear()
    talk = tokens[:prompt] + write(tokens[:prompt], 15)
    talk += tokens[prompt:prompt + 300]                                            # the question takes several passes and goes on from the context
    held, answer = g.n, write(talk, 15)
    g.rewind(0), g.tokens.clear()
    assert answer == write(talk, 0)
    return f"{count} tokens after {held} + {len(talk) - held}"


def test_sight(g, tokens, prompt, back=300):
    def drafts(first):
        ids, scores = np.empty((glimmer.BLOCK - 1, glimmer.TOP), np.int32), np.empty((glimmer.BLOCK - 1, glimmer.TOP), np.float32)
        g.c.gx_view(g.e, first), g.c.gx_draft(g.e, tokens[prompt], ids.ctypes.data, scores.ctypes.data)
        return bits(ids, scores)

    g.look_ahead(glimmer.BLOCK)                                                    # generate() may have found that fewer positions pay
    g.rewind(0)
    g.prefill(tokens[:prompt - back], drafter=False), g.c.gx_skip_draft(g.e)
    g.prefill(tokens[prompt - back:prompt])
    want = drafts(0)
    g.rewind(0)
    g.prefill(tokens[:prompt])
    assert np.array_equal(drafts(prompt - back), want)
    assert not np.array_equal(drafts(0), want)
    return f"the last {back} of {prompt} positions"


def with_room(lib, weights, room, cap=4096):
    """An engine that may take `room` bytes: its plan, the length of its context, and a checksum of what it computes."""
    g = Glimmer(os.path.abspath(lib), weights, cap, room=room, shorter=cap > 4096)
    print(json.dumps((g.plan(), g.cap, hashlib.sha256(read(g, text(np.random.default_rng(2), 700), 96).tobytes()).hexdigest())))


def test_room(lib, weights):
    def run(weights, *numbers):
        r = subprocess.run([sys.executable, sys.argv[0], lib, weights, "room", *(str(int(n)) for n in numbers)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)

    plan, _, want = run(weights, 3.2e9)
    context = plan["context and work space, bytes"]
    unmarked, seen, lengths, full, streamed = tempfile.mkdtemp(), [], [], context, []
    try:
        for name in os.listdir(weights):
            if name != "index.txt":
                os.symlink(os.path.realpath(os.path.join(weights, name)), os.path.join(unmarked, name))
        with open(os.path.join(weights, "index.txt")) as f, open(os.path.join(unmarked, "index.txt"), "w") as to:      # no matrix is meant for the disk
            for line in f:
                to.write(line.replace("disk ", "mat "))
                if line.startswith(("mat ", "disk ")):
                    size = -(-int(line.split()[6]) // 4096) * 4096
                    full += size
                    if re.fullmatch(r"L\d+\.[oqgd]", line.split()[1]):              # the matrices that the engine can leave on the disk
                        streamed.append(size)
        most = sum(streamed) - 4 * max(streamed)                                  # the reader keeps four of the largest in memory
        for folder in (weights, unmarked):
            for missing in (5e6, 60e6, min(140e6, .9 * most)):
                plan, _, got = run(folder, full - missing)
                read_, largest = plan["read from the disk every pass, bytes"], 70e6 if missing > 1e8 else 15e6
                assert got == want, (folder, missing)
                assert missing <= read_, (folder, missing, read_)
                assert folder == weights or read_ <= missing + 8 * largest, (missing, read_)      # marked matrices may also make room for faster forms of others
                seen.append(f"{plan['streamed matrices']:.0f} ({read_ / 1e6:.0f} MB)")
        plan, _, want = run(unmarked, 3.2e9, 131072)
        full += plan["context and work space, bytes"] - context
        for missing in (1e6, 30e6, 70e6):                                          # a context of 32768 positions is 50 MB smaller here
            plan, length, got = run(unmarked, full - missing, 131072)
            assert got == want, missing
            assert (length == 32768) == (plan["read from the disk every pass, bytes"] > 0) == (missing > 5e7), (missing, length, plan)
            lengths.append(str(length))
    finally:
        shutil.rmtree(unmarked)
    return "from the disk " + ", ".join(seen) + "; contexts of " + ", ".join(lengths)


def test_many(lib, weights):
    parts, size, common = 5, 640, 70
    rng = np.random.default_rng(3)
    g = Glimmer(os.path.abspath(lib), weights, parts * size, room=int(3.2e9), back=parts * size, compact=0)
    start, texts, alone = text(rng, common), [], []
    for _ in range(parts):
        texts.append(start + text(rng, int(rng.integers(60, size - common))))
        g.rewind(0)
        rows, inputs = [], []
        for i in range(0, len(texts[-1]), 96):
            g.rewind(i)                                                            # the inputs of the drafter begin at row 0 again
            part = texts[-1][i:i + 96]
            rows.append(bits(*g.forward(part)))
            inputs.append(g.features(len(part)).copy())
            g.commit(np.arange(len(part)))
        alone.append((np.concatenate(rows), np.concatenate(inputs)))
    last, at, passes = parts - 1, [common] * parts, 1
    g.many([0] * last + [common], [0] * parts, start, [0] * common)
    for to in range(last):
        g.copy_part(parts, last, to, common)
    while any(at[s] < len(t) for s, t in enumerate(texts)):
        counts, room = [0] * parts, 96
        for s in rng.permutation(parts):
            counts[s] = min(int(rng.integers(0, 40)), len(texts[s]) - at[s], room)
            room -= counts[s]
        need = rng.random(sum(counts)) < .5
        ids, z = g.many(counts, at, [t for s in range(parts) for t in texts[s][at[s]:at[s] + counts[s]]], need)
        want = [np.concatenate([alone[s][k][at[s]:at[s] + counts[s]] for s in range(parts)]) for k in (0, 1)]
        assert np.array_equal(bits(ids, z), want[0][need])
        assert np.array_equal(g.features(sum(counts)), want[1])
        at, passes = [a + c for a, c in zip(at, counts)], passes + 1
    return f"{parts} contexts, {sum(map(len, texts))} positions in {passes} passes"


def test_back(lib, weights):
    finer, rng, seen, equal = tempfile.mkdtemp(), np.random.default_rng(5), [], []
    try:
        for name in os.listdir(weights):
            if name != "grids.bin":
                os.symlink(os.path.realpath(os.path.join(weights, name)), os.path.join(finer, name))
        grids = np.fromfile(os.path.join(weights, "grids.bin"), np.float32).reshape(-1, 3, 128)      # a layer and head: steps a unit of keys, of values, means of keys
        grids[:, :2] *= 2                                                          # so fine that many numbers do not fit
        grids.tofile(os.path.join(finer, "grids.bin"))
        g, tokens = Glimmer(os.path.abspath(lib), finer, 16384, room=int(3.2e9), compact=1), text(rng, 6000)
        g.c.gx_undo.argtypes, g.c.gx_grids.argtypes, asked = [ctypes.c_void_p, ctypes.c_size_t], [ctypes.c_void_p, ctypes.c_void_p], tokens[5900:5930]
        same = lambda x, y: all(np.array_equal(a, b) for a, b in zip(x, y))

        def leave(start, more=700):
            """Reads `more` tokens behind the first `start`. Returns whether that made a grid coarser."""
            before, after = np.zeros((26, 3, 128), np.float32), np.zeros((26, 3, 128), np.float32)
            g.c.gx_grids(g.e, before.ctypes.data)
            g.prefill(tokens[start:start + more], drafter=False)
            g.c.gx_grids(g.e, after.ctypes.data)
            return not np.array_equal(before, after)

        def ask(start, question=asked):
            """The question behind tokens[:start]. Nothing else may be read for it."""
            count, forward = [], g.forward
            g.forward = lambda part, *more, **other: count.append(len(part)) or forward(part, *more, **other)
            answer = g.prompt(tokens[:start] + question, drafter=False)
            g.forward = forward
            assert sum(count) == len(question), (start, count)
            return answer

        for start in range(700, 4300, 400):
            g.rewind(0)
            g.prefill(tokens[:start], drafter=False)
            want = g.prefill(asked, drafter=False)                                 # a new context
            g.rewind(start)
            if not leave(start):
                continue
            assert same(ask(start), want) and g.same_bits, start
            equal.append(start)
            g.rewind(start)
            leave(start)
            g.c.gx_undo(g.e, 0)                                                    # forgets what the coarser grids replaced: the older slots stay rounded to them
            there = dict(zip(want[0][0].tolist(), want[1][0].tolist()))
            ids, z = ask(start)
            seen.append(max(abs(x - there[i]) for i, x in zip(ids[0].tolist(), z[0].tolist()) if i in there))
            assert not g.same_bits
            g.c.gx_undo(g.e, 1 << 24)
        assert len(equal) > 2 and 0 < max(seen) < .3, (equal, seen)
        for start in (1, 300, 511):                                                # no slot that stays is in 8 bits: nothing has to be kept
            g.rewind(0)
            g.c.gx_undo(g.e, 0)
            g.prefill(tokens[:start], drafter=False)
            want = g.prefill(tokens[3000:3700], drafter=False)
            g.rewind(start)
            assert leave(start, 2000) and same(ask(start, tokens[3000:3700]), want) and g.same_bits, start
        # Saved, read on with coarser grids, saved there, stepped back and saved again: the file has to follow both ways
        start = equal[0]
        g.rewind(0)
        g.c.gx_undo(g.e, 1 << 24)
        g.prefill(tokens[:start], drafter=False)
        g.save(finer)
        assert leave(start)
        g.save(finer, since=start)
        want = ask(start)
        g.rewind(start)
        g.save(finer, since=start)
        for ring_only in (False, True):
            g.rewind(0) if not ring_only else leave(g.n)
            g.load(finer, ring_only)
            assert same(ask(start), want), ring_only
    finally:
        shutil.rmtree(finer)
    return (f"{len(equal)} questions behind up to {max(equal)} tokens after the grids had changed, equal to a new context; if the engine forgets what they were, "
            f"logits up to {max(seen):.3f} from it")


CASES = {"short": (2048, 100), "0": (4096, 700), "1": (16384, 4000), "66": (16384, 4000)}     # positions of the cache, tokens of the text; "1" has the 8-bit cache, "66" packed units of 6 bits (any of 44 ... 66 can be asked for by name)


def main(lib, weights, case):
    open("/proc/self/oom_score_adj", "w").write("1000")                           # if memory runs out, this process goes first
    (cap, prompt), compact = CASES.get(case, CASES["1"]), int(case) if case.isdigit() else 0
    rng = np.random.default_rng(1)
    tokens = text(rng, 6000)
    g = Glimmer(os.path.abspath(lib), weights, cap, room=int(3.2e9), back=2048, compact=compact)
    tests = [("trees", lambda: test_trees(g, tokens, prompt, 40, rng)),
             ("saved and loaded", lambda: test_saved(g, tokens, prompt)),
             ("written", lambda: test_generate(g, tokens, prompt, 48, rng)),
             ("a second question", lambda: test_question(g, tokens, prompt, 24)),
             ("what the drafter sees", lambda: test_sight(g, tokens, prompt))]
    for name, test in tests:
        if case == "short" and name in ("saved and loaded", "what the drafter sees"):     # they need a longer text
            continue
        t0 = time.time()
        print(f"{'packed ' + case if compact > 1 else '8-bit' if compact else '16-bit'} cache of {cap} positions, {name}: {test()}, equal ({time.time() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 4:
        with_room(*sys.argv[1:3], *map(int, sys.argv[4:]))
    elif len(sys.argv) > 3 and sys.argv[3] == "room":
        print(f"less room than the weights need: {test_room(*sys.argv[1:3])}, equal")
    elif len(sys.argv) > 3 and sys.argv[3] == "many":
        print(f"several contexts in a pass: {test_many(*sys.argv[1:3])}, equal")
    elif len(sys.argv) > 3 and sys.argv[3] == "back":
        print(f"back to where the grids were finer: {test_back(*sys.argv[1:3])}")
    elif len(sys.argv) > 3:
        main(*sys.argv[1:4])
    else:                                                                         # an engine for each case, in a process of its own
        sys.exit(any([subprocess.run([sys.executable, *sys.argv, case]).returncode for case in (*CASES, "room", "many", "back")]))
