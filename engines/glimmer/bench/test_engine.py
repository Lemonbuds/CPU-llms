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
9. Matrices may leave the memory and come home between any two passes. The engine lets them go when a system that needs memory takes it from the engine, no more
   of them than are missing, and brings them home when there is memory again, or when the system says that it is not short of it. If the engine may take more
   in the end than at the start (macOS), what had no room at the start comes home in the same way, up to that much.
10. Passes and drafts whose threads do not wait for each other (stages.h) give the numbers of those with barriers. So does an engine that chooses by itself (calm.h),
    and beside two busy programs it chooses stages.
11. The attention by a sample of the older slots (sample.h) gives the same numbers whatever the shape of the passes and the kind of threads, and after 1 to 4 and 8.
    With more lots it comes closer to the attention over all slots, and that one gives its own numbers again when the sample is switched off.

1 to 5 with the 16-bit cache of short contexts, with the 8-bit cache of long ones and with packed units of 6 bits. The texts are random tokens, with passages that occur twice, in
messages.
"""
import ctypes, functools, hashlib, json, math, os, re, shutil, subprocess, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import glimmer
from glimmer import FAR, Glimmer, Pick, generate

ROOM = int(4.2e9)                                                                  # bytes that an engine may take: enough for four layers of the model in every form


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


def with_room(lib, weights, room, cap=4096, later=None):
    """An engine that may take `room` bytes: its plan, the length of its context, and a checksum of what it computes."""
    g = Glimmer(os.path.abspath(lib), weights, cap, room=room, shorter=cap > 4096, later=later)
    print(json.dumps((g.plan(), g.cap, hashlib.sha256(read(g, text(np.random.default_rng(2), 700), 96).tobytes()).hexdigest())))


def plan_in_room(lib, weights, *numbers):
    """with_room() in a process of its own. None if the engine does not open because memory is missing."""
    r = subprocess.run([sys.executable, sys.argv[0], lib, weights, "room", *(str(int(n)) for n in numbers)], capture_output=True, text=True)
    if r.returncode == 1 and "GB of memory are missing" in r.stderr:
        return None
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def sizes(weights):
    """Bytes in memory of each matrix, and of each that the engine can leave on the disk."""
    lines = [line.split() for line in open(os.path.join(weights, "index.txt")) if line.startswith(("mat ", "disk "))]
    size = {name: -(-int(bytes) // 4096) * 4096 for _, name, _, _, _, _, bytes, *_ in lines}
    return list(size.values()), [size[name] for name in size if re.fullmatch(r"L\d+\.(o|q|g|d|d2|gu|gu2)", name)]


def can_leave(leaving):
    """What an engine can do without: they leave in multiples of four, and the reader keeps four of the largest in memory."""
    return sum(leaving) - (4 + len(leaving) % 4) * max(leaving)


def test_room(lib, weights):
    run = functools.partial(plan_in_room, lib)
    plan, _, want = run(weights, ROOM)
    context = plan["context and work space, bytes"]
    all_sizes, streamed = sizes(weights)
    unmarked, seen, lengths, full, most = tempfile.mkdtemp(), [], [], context + sum(all_sizes), can_leave(streamed)
    try:
        for name in os.listdir(weights):
            if name != "index.txt":
                os.symlink(os.path.realpath(os.path.join(weights, name)), os.path.join(unmarked, name))
        with open(os.path.join(weights, "index.txt")) as f, open(os.path.join(unmarked, "index.txt"), "w") as to:      # no matrix is meant for the disk
            for line in f:
                to.write(line.replace("disk ", "mat "))
        for folder in (weights, unmarked):
            for missing in (5e6, 60e6, min(140e6, .5 * most), .97 * most):           # the last one: all of them
                plan, _, got = run(folder, full - missing)
                read_, largest = plan["read from the disk every pass, bytes"], max(streamed) if missing > 1e8 else 15e6
                assert got == want, (folder, missing)
                assert missing <= read_, (folder, missing, read_)
                assert folder == weights or read_ <= missing + 8 * largest, (missing, read_)      # marked matrices may also make room for faster forms of others
                seen.append(f"{plan['streamed matrices']:.0f} ({read_ / 1e6:.0f} MB)")
        plan, _, want = run(unmarked, ROOM, 131072)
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
    g = Glimmer(os.path.abspath(lib), weights, parts * size, room=ROOM, back=parts * size, compact=0)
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


def test_back(lib, weights, lots=0):
    finer, rng, seen, equal = tempfile.mkdtemp(), np.random.default_rng(5), [], []
    try:
        for name in os.listdir(weights):
            if name != "grids.bin":
                os.symlink(os.path.realpath(os.path.join(weights, name)), os.path.join(finer, name))
        grids = np.fromfile(os.path.join(weights, "grids.bin"), np.float32).reshape(-1, 3, 128)      # a layer and head: steps a unit of keys, of values, means of keys
        grids[:, :2] *= 2                                                          # so fine that many numbers do not fit
        grids.tofile(os.path.join(finer, "grids.bin"))
        g, tokens = Glimmer(os.path.abspath(lib), finer, 16384, room=ROOM, compact=1), text(rng, 6000)
        if lots:
            g.sample(lots, FAR)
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
        assert len(equal) > 2 and 0 < max(seen) < (1.5 if lots else .3), (equal, seen)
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


def test_later(lib, weights, later):
    """The engine opens with as little as it can, though that is somewhat more than is free, and then a system without free memory stays calm. Returns the number of
    matrices that every pass reads from the disk at the start and at the end, and the bytes that the engine takes then. If much more than that is missing it must not open."""
    all_sizes, leaving = sizes(weights)
    needs = plan_in_room(lib, weights, ROOM)[0]["context and work space, bytes"] + sum(all_sizes) - can_leave(leaving)
    assert plan_in_room(lib, weights, needs - 1.3e9, 4096, later) is None
    g, rng = Glimmer(os.path.abspath(lib), weights, 4096, room=int(needs - 7e8), later=later, compact=0), np.random.default_rng(8)
    taken = lambda: int(g.plan()["weights in memory, bytes"] + g.plan()["context and work space, bytes"])
    tokens, start, least = text(rng, 200), int(g.plan()["streamed matrices"]), taken()
    want, pretend = read(g, tokens, 37), g.c.gx_pretend
    g.c.gx_thrift(g.e, 0)                                                         # only the made-up system decides here, not the real one
    pretend.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_double, ctypes.c_double]
    for i in range(200):
        pretend(g.e, 0, 0, 0, True, .1 if g.plan()["streamed matrices"] else 0, .3 * i)
        if i % 40 == 0:
            g.rewind(0)
            assert np.array_equal(read(g, tokens, 21 + i // 4), want), i
    end, most = int(g.plan()["streamed matrices"]), taken()
    # Now with real passes and the real system, which has room: a thread brings them home while the passes go on
    while g.give(1e9):
        pass
    g.c.gx_thrift(g.e, 1)
    seen, limit = [g.plan()["streamed matrices"]], time.perf_counter() + 60
    while g.plan()["streamed matrices"] > end and time.perf_counter() < limit:
        g.rewind(0)
        assert np.array_equal(read(g, tokens, 9), want), seen
        seen += [g.plan()["streamed matrices"]] * (g.plan()["streamed matrices"] != seen[-1])
    assert seen[-1] == end, (seen, "the matrices did not come home")
    return start, end, least, most


def test_give(lib, weights):
    g, rng = Glimmer(os.path.abspath(lib), weights, 4096, room=ROOM, compact=0), np.random.default_rng(6)
    tokens, moved, forward = text(rng, 400), [0, 0], g.forward
    in_memory = lambda: g.plan()["weights in memory, bytes"]
    want, full = read(g, tokens, 37), in_memory()

    def moving(*a, **more):
        """A pass, before which some matrices may leave or come home."""
        if rng.random() < .5:
            home = rng.random() < .5
            moved[home] += (g.bring_home if home else g.give)(rng.integers(1, 100e6)) > 0
        return forward(*a, **more)

    g.forward = moving
    for step in (21, 96):
        g.rewind(0)
        assert np.array_equal(read(g, tokens, step), want), step
    g.rewind(0)
    test_trees(g, tokens, 100, 8, rng), test_generate(g, tokens, 300, 12, rng)
    g.forward = forward
    while g.bring_home(1e9):
        pass
    assert min(moved) > 10 and in_memory() == full, (moved, in_memory(), full)
    while g.give(1e9):
        pass
    most = full - in_memory()                                                     # what so small a model can do without
    while g.bring_home(1e9):
        pass
    few, many = min(20e6, most / 4), min(200e6, most - 1)
    g.c.gx_thrift(g.e, 0)                                                         # from here on only the made-up system decides, not the real one
    pretend, state = g.c.gx_pretend, dict(back=0, now=0.0)
    pretend.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_double, ctypes.c_double]

    CALM, SHORT, CRITICAL = 1, 2, 4

    def passes(count, room, level=0):
        """So many passes while other programs leave `room` bytes. The system takes what has not been used for longest: if anything is missing, all of the weights
        go out and come back in every pass. level: nothing is free, and the system says how short of memory it is. Returns the bytes in memory after each."""
        seen = []
        for step in range(count):
            missing = max(0, in_memory() - room)
            state["back"] += in_memory() if missing else 0
            pretend(g.e, int(missing), int(state["back"]), 0 if level else int(max(0, room - in_memory())), level, .1 * (in_memory() < full), state["now"])
            state["now"] += .3
            seen.append(in_memory())
            assert missing == 0 or step < 5 or level, (step, missing)
        g.rewind(0)
        assert np.array_equal(read(g, tokens[:90], 45), want[:90]), (count, room, level)
        return seen

    changes = lambda seen: sum(a != b for a, b in zip(seen, seen[1:]))
    a, b, c, d = passes(10, full + 1e9), passes(50, full - few), passes(140, full - many), passes(500, full + 4e9)
    assert set(a) == {full} and b[-1] < full and c[-1] <= b[-1] and changes(b[10:]) == changes(c[10:]) == 0 and d[-1] == full, (a[-1], b[-1], c[-1], d[-1], full)
    assert c[-1] < b[-1] or b[-1] == full - most, (most, b[-1], c[-1], full)      # a model with few matrices gives all that it can at the first shortage
    # Nothing is free: if the system is calm the matrices come home all the same, and leave again when it takes them; then the next tries are ever further apart
    passes(20, full - few)
    e = passes(4000, full, CALM)
    passes(20, full - few)
    f = passes(20000, full - few, CALM)
    assert e[-1] == full and 2 <= changes(f) <= 36, (e[-1], full, changes(f))
    held = test_hold(g, passes, in_memory, full, most, (SHORT, CRITICAL))
    return (f"{moved[0]} times out and {moved[1]} times home between passes; {(full - b[-1]) / 1e6:.0f} MB given for {few / 1e6:.0f} that were missing, {(full - c[-1]) / 1e6:.0f} for {many / 1e6:.0f}; "
            f"home again from a calm system, and {changes(f)} moves in 100 minutes when it takes them; {held}")


def test_hold(g, passes, in_memory, full, most, levels):
    """The weights held in memory: they come home although the system is short of memory. Without that they do not. When its memory is critical they leave in both cases."""
    short, critical = levels
    long = 13000                                                                   # passes: over an hour, six times the longest time between two tries to bring matrices home

    def locked():
        with open("/proc/self/status") as f:
            return 1024 * int(re.search(r"VmLck:\s*(\d+)", f.read())[1])

    if not os.path.exists("/proc/self/status"):
        return "nothing held: this system does not say how much is"
    while g.bring_home(1e9):
        pass
    assert set(passes(20, full, critical)[-5:] + passes(long, full, short)) == {full - most} and locked() == 0, (in_memory(), full, most, locked())
    g.hold()
    if locked() < in_memory():
        g.hold(False)
        return "nothing held: this system does not allow it"
    seen = [in_memory(), passes(long, full, short)[-1], locked(), passes(20, full, critical)[-1], locked(), passes(long, full, short)[-1], locked()]
    g.hold(False)
    home, after, held, less, held_less, again, held_again = seen
    assert home == less == full - most and after == again == full and locked() == 0, (seen, full, most, locked())
    assert held >= full and held_again >= full and most * .9 < held - held_less, (seen, full, most)
    return f"{held / 1e6:.0f} MB held, {held_less / 1e6:.0f} when memory has run out"


def test_fading(lib, weights):
    """Weights that the system may take back between two passes (fading.h). Only macOS has such memory; a library built with -DFADING=20 pretends."""
    c = ctypes.CDLL(os.path.abspath(lib))
    pretended = hasattr(c, "gx_takes")
    if not pretended and sys.platform != "darwin":
        return "this system has no such memory"
    g, rng = Glimmer(os.path.abspath(lib), weights, 4096, room=ROOM, compact=0, fading=True), np.random.default_rng(9)
    c, tokens, lost, in_memory = g.c, text(rng, 500), [], lambda: g.plan()["weights in memory, bytes"]
    c.gx_stages(g.e, 1), c.gx_thrift(g.e, 0), c.gx_fading(g.e, 0)
    want, words = read(g, tokens, 37), drafts(g, tokens, 300, 12)
    assert c.gx_again(g.e) == 0
    c.gx_fading(g.e, 1)
    for every, length in ((40, 500), (6, 500), (1, 120)):                         # how many of the matrices that may go do so: one of 40, one of 6, all
        if pretended:
            c.gx_takes(every)
        g.rewind(0)
        assert np.array_equal(read(g, tokens[:length], 37), want[:length]), every
        lost.append(c.gx_again(g.e))
    assert not pretended or 0 < lost[0] < lost[1], lost
    if pretended:
        c.gx_takes(10)
    assert np.array_equal(drafts(g, tokens, 300, 12), words)
    g.rewind(0)
    test_trees(g, tokens, 100, 6, rng), test_generate(g, tokens, 300, 12, rng)
    # Passes that do not go layer by layer, and weights that are held: nothing may go
    c.gx_stages(g.e, 0)
    g.rewind(0)
    c.gx_again(g.e)
    assert np.array_equal(read(g, tokens, 48), want)
    c.gx_stages(g.e, 1)
    # What is lost twice in a row leaves the memory for longer
    full, before = in_memory(), 0
    if pretended:
        c.gx_takes(3), c.gx_thrift(g.e, 1)
        g.rewind(0)
        assert np.array_equal(read(g, tokens, 25), want) and in_memory() < full, (in_memory(), full)
        before = full - in_memory()
        c.gx_takes(0)
        while g.bring_home(1e9):
            pass
        assert in_memory() == full and np.array_equal(drafts(g, tokens, 300, 12), words)
    c.gx_fading(g.e, 0)
    g.rewind(0)
    assert np.array_equal(read(g, tokens, 96), want)
    return f"{', '.join(f'{x / 1e6:.0f}' for x in lost)} MB read again after the system had taken one of 40, one of 6 and all matrices; {before / 1e6:.0f} MB left the memory when it took a third in every pass"


def drafts(g, tokens, prompt, rounds):
    """What the passes and the drafter say in so many rounds over a text, as integers. A round drafts with a random number of positions and then commits up to nine
    tokens of the text, so that the drafter is given the inputs of one to nine positions at a time."""
    rng, at, ids, scores = np.random.default_rng(4), prompt, np.zeros((glimmer.BLOCK - 1, glimmer.TOP), np.int32), np.zeros((glimmer.BLOCK - 1, glimmer.TOP), np.float32)
    g.rewind(0)
    out = [bits(*g.prompt(tokens[:prompt]))]
    for _ in range(rounds):
        g.look_ahead(int(rng.integers(2, glimmer.BLOCK + 1)))
        g.c.gx_view(g.e, 0), g.c.gx_draft(g.e, tokens[at], ids.ctypes.data, scores.ctypes.data)
        levels = g.ahead - 1
        out.append(bits(ids[:levels], scores[:levels]))
        for level in rng.integers(0, levels, 3):
            words, p = g.children(int(level), int(ids[level, rng.integers(0, 4)]), glimmer.TOP)
            out.append(bits(np.array([words], np.int32), np.array([p], np.float32)))
        n = int(rng.integers(1, 10))
        out.append(bits(*g.forward(tokens[at:at + n])))
        g.commit(np.arange(n))
        at += n
    return np.concatenate(out)


def test_stages(lib, weights):
    g = Glimmer(os.path.abspath(lib), weights, 4096, room=ROOM, compact=0)
    c, tokens, count = g.c, text(np.random.default_rng(8), 900), 0
    some = np.array([48] * 4 + [24] * 4 + [12] * 8, np.int32)                      # words of a level that the small output matrix finds, as in the engine
    for look in (some, 0 * some):                                                 # with it, if the model has one, and with exact scores for all words
        c.gx_look(g.e, look.ctypes.data)
        c.gx_stages(g.e, 0)
        want = drafts(g, tokens, 300, 30)
        c.gx_stages(g.e, 1)
        for part in (3, 0, 1, 2):                                                 # what the drafter does in stages: 1 the drafts, 2 the inputs that a pass leaves for it
            c.gx_draft_stages(g.e, part)
            got = drafts(g, tokens, 300, 30)
            assert np.array_equal(got, want), (look[0], part)
            count += got.size
    c.gx_draft_stages(g.e, 3)
    assert g.give(1e9) and np.array_equal(drafts(g, tokens, 300, 30), want)      # after matrices have left the memory
    c.gx_stages(g.e, 2)                                                            # stages only while another program disturbs the threads (calm.h)
    seen, others = [c.gx_calm(g.e, None)], [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(2)]
    try:
        assert np.array_equal(drafts(g, tokens, 300, 30), want)
        seen.append(c.gx_calm(g.e, None))
    finally:
        for other in others:
            other.kill(), other.wait()
    assert seen == [0, 1], seen
    return f"{count} numbers of passes and drafts"


def test_sample(lib, weights):
    g, least = Glimmer(os.path.abspath(lib), weights, 8192, room=ROOM, compact=1), 1024
    tokens = text(np.random.default_rng(9), 5000)

    def again(step, at=0):
        g.rewind(at)
        return read(g, tokens[at:], step)

    want = again(64)                                                              # all steps here divide FAR: a pass that crossed a multiple of it would see older slots in 16 bits
    shares, error = [], []
    for lots in (32, 512, 8192, 1 << 20):
        assert g.sample(lots, least)
        got = again(64)
        same = (got == want).all(1)
        assert same[:least].all(), lots
        shares.append(same[least:].mean())
        there = [dict(zip(a[:64].tolist(), a[64:].view(np.float32).tolist())) for a in want[least:]]
        error.append(np.mean([abs(z - w[i]) for a, w in zip(got[least:], there) for i, z in zip(a[:8].tolist(), a[64:72].view(np.float32).tolist()) if i in w]))
        if lots != 512:
            continue
        digest = hashlib.md5(got.tobytes()).hexdigest()[:12]                       # the same for every processor
        usual = 1 + g.c.gx_amx()                                                  # with the processor's own tile instructions the threads meet at barriers unless they are disturbed
        g.c.gx_stages(g.e, 2 - usual)
        assert np.array_equal(again(64), got), "the threads"
        g.c.gx_stages(g.e, usual)
        assert np.array_equal(again(32), got) and np.array_equal(again(8, 8 * FAR), got[8 * FAR:]), "the shape of the passes"
        g.rewind(8 * FAR), g.sample(0)
        assert np.array_equal(read(g, tokens[8 * FAR:], 64), want[8 * FAR:]), "all slots again"
    # A million lots are exact in practice, so what is left there is the error of the search over all slots, whose weights have 8 bits. The sample's own part has to fall
    # with the root of its size: to a quarter with sixteen times the lots.
    own = [math.sqrt(max(x * x - error[-1] ** 2, 0)) for x in error[:-1]]
    assert max(shares) < .1 and all(a > 2 * b for a, b in zip(own, own[1:])), (shares, error)
    g.sample(0)
    assert np.array_equal(again(64), want), "all slots again"
    return f"{len(tokens)} positions, checksum {digest}; mean difference of the best logits from those of all slots {', '.join(f'{x:.4f}' for x in error)} with 32, 512, 8192 and a million lots"


CASES = {"short": (2048, 100), "0": (4096, 700), "1": (16384, 4000), "66": (16384, 4000), "sampled": (16384, 4000)}     # positions of the cache, tokens of the text; "1" has the 8-bit cache, "66" packed units of 6 bits (any of 44 ... 66 can be asked for by name), "sampled" that of "1" with a sample of the older slots


def main(lib, weights, case):
    open("/proc/self/oom_score_adj", "w").write("1000")                           # if memory runs out, this process goes first
    (cap, prompt), compact = CASES.get(case, CASES["1"]), int(case) if case.isdigit() else int(case == "sampled")
    rng = np.random.default_rng(1)
    tokens = text(rng, 6000)
    g = Glimmer(os.path.abspath(lib), weights, cap, room=ROOM, back=2048, compact=compact)
    if case == "sampled":
        g.sample(256, 1024)
    tests = [("trees", lambda: test_trees(g, tokens, prompt, 40, rng)),
             ("saved and loaded", lambda: test_saved(g, tokens, prompt)),
             ("written", lambda: test_generate(g, tokens, prompt, 48, rng)),
             ("a second question", lambda: test_question(g, tokens, prompt, 24)),
             ("what the drafter sees", lambda: test_sight(g, tokens, prompt))]
    for name, test in tests:
        if case == "short" and name in ("saved and loaded", "what the drafter sees"):     # they need a longer text
            continue
        t0 = time.time()
        print(f"{'packed ' + case if compact > 1 else 'sampled 8-bit' if case == 'sampled' else '8-bit' if compact else '16-bit'} cache of {cap} positions, {name}: {test()}, equal ({time.time() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[3] == "later":
        start, end, least, most = test_later(*sys.argv[1:3], int(sys.argv[4]) if len(sys.argv) > 4 else int(1e10))
        if len(sys.argv) > 4:
            assert 0 < end < start and most < int(sys.argv[4]) + 2e8, (start, end, most)
        else:
            assert start and end == 0 and least < most, (start, end, least, most)
        print(f"opened with {least / 1e6:.0f} MB, {start} matrices on the disk; when the system had been calm for a minute {most / 1e6:.0f} MB, {end} on the disk; equal", flush=True)
        if len(sys.argv) == 4:                                                    # again in a new process, which takes the place of this one, with an end between the two
            os.execv(sys.executable, [sys.executable, *sys.argv, str((3 * least + most) // 4)])
    elif len(sys.argv) > 4:
        with_room(*sys.argv[1:3], *map(int, sys.argv[4:]))
    elif len(sys.argv) > 3 and sys.argv[3] == "room":
        print(f"less room than the weights need: {test_room(*sys.argv[1:3])}, equal")
    elif len(sys.argv) > 3 and sys.argv[3] == "many":
        print(f"several contexts in a pass: {test_many(*sys.argv[1:3])}, equal")
    elif len(sys.argv) > 3 and sys.argv[3] == "give":
        print(f"memory for other programs: {test_give(*sys.argv[1:3])}, equal")
    elif len(sys.argv) > 3 and sys.argv[3] == "fading":
        print(f"weights that the system may take back: {test_fading(*sys.argv[1:3])}, equal")
    elif len(sys.argv) > 3 and sys.argv[3] == "stages":
        print(f"threads that do not wait for each other: {test_stages(*sys.argv[1:3])}, equal")
    elif len(sys.argv) > 3 and sys.argv[3] == "sample":
        print(f"attention by a sample: {test_sample(*sys.argv[1:3])}")
    elif len(sys.argv) > 3 and sys.argv[3] in ("back", "back sampled"):
        print(f"{sys.argv[3]}, to where the grids were finer: {test_back(*sys.argv[1:3], 4096 * (sys.argv[3] != 'back'))}")
    elif len(sys.argv) > 3:
        main(*sys.argv[1:4])
    else:                                                                         # an engine for each case, in a process of its own
        sys.exit(any([subprocess.run([sys.executable, *sys.argv, case]).returncode for case in (*CASES, "room", "many", "back", "back sampled", "give", "later", "fading", "stages", "sample")]))
