"""Tests of context.py and edit.h on a small model (small_model.py).

    python bench/test_context.py libglimmer.so SMALL_MODEL_DIR

In a model of four layers the three local layers never see the global one. So after any change far enough back, the local layers must give the bits that
they give without the change, and a text that is read in the middle must get the bits of the same text read at the start of a context. The global slots
are compared with what they held before they were moved. What an edit changes by design, the output of the global layer, is compared with a context that
was read from scratch, and has to be close to it.

The local layers add up in chunks of 32 positions, so their bits are only the same when a change moves the text behind it by a multiple of 32. Other
changes move the last bits, as any change of the order of a sum does; the fifth test has such a change.
"""
import os, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from context import Context
from test_engine import bits, read

HEADS = 6                                                                        # key/value heads of the three local layers; the drafter's follow them


def local(g, positions):
    """Keys and values of the local layers at some positions as the tier has them: [position][head][2][128] uint16."""
    g._sync(True); out = np.empty((len(positions), HEADS, 2, 128), np.uint16)
    with open(g.tier, "rb") as f:
        for i, p in enumerate(positions):
            f.seek(g.at[p]); c = np.frombuffer(f.read(g.chunk), np.uint16); s = g.slot[p]
            for h in range(HEADS):
                head = c[h * 64 * 128:(h + 1) * 64 * 128]
                out[i, h, 0] = head[:32 * 128].reshape(2, 64, 16, 2)[s // 16, :, s % 16].reshape(128); out[i, h, 1] = head[32 * 128:].reshape(16, 128, 2)[s // 2, :, s % 2]
    return out


def slots(g, positions, where=0):
    """Keys and values of the global layer at some positions as numbers: [position][head][2][128]."""
    out = np.empty((len(positions), 2, 2, 128), np.float32)
    for i, p in enumerate(positions):
        for h in range(2): g.c.gx_slot(g.e, h, int(p), where, out[i, h, 0].ctypes.data, out[i, h, 1].ctypes.data)
    return out


def close(x, y):
    """How far two sets of logits are apart: share of positions with the same best token, mean difference of the 64 logits where the tokens agree."""
    ix, iy = x[:, :64], y[:, :64]; zx, zy = x[:, 64:].view(np.float32), y[:, 64:].view(np.float32); same = ix == iy
    return float((ix[:, 0] == iy[:, 0]).mean()), float(np.abs(zx - zy)[same].mean()) if same.any() else 9.


def main(lib, weights):
    open("/proc/self/oom_score_adj", "w").write("1000")
    rng = np.random.default_rng(7); t = rng.integers(1000, 100000, 9000).tolist(); tier = tempfile.mktemp(suffix=".tier")
    g = Context(os.path.abspath(lib), weights, 16384, tier=tier, room=int(3.2e9), compact=1)
    g.c.gx_window(g.e, 512)                                                         # three local layers then reach 1,536 positions back, less than the texts below are long
    A, B, C, D, B2 = t[:1500], t[1500:2524], t[2524:5524], t[5524:5824], t[6000:6704]
    say = lambda name, what, t0: print(f"{name}: {what} ({time.time() - t0:.1f} s)", flush=True)

    # 1. stepping back far: the reread gives the same local layers and the same global slots, and nearly the same logits
    t0 = time.time(); g.prefill(t[:3000], drafter=False); first = read(g, t[3000:3300], 96); g.prefill(t[3300:5000], drafter=False)
    P = list(range(3000, 3300)); l1 = local(g, P); g.c.gx_flat(g.e, 0, 0); s1 = slots(g, P)
    assert g.rewind(3000) and g.n == 3000 and g.stats["restores"] == 1
    again = read(g, t[3000:3300], 96); l2 = local(g, P); g.c.gx_flat(g.e, 0, 0); s2 = slots(g, P)
    assert np.array_equal(l1, l2), "local layers after stepping back"
    step = float((np.abs(s1 - s2) * g.grids()[None, :, :2]).max()); assert step < 1.001, step       # a slot that was rounded again when its grid became coarser can differ by one step from one rounded once
    top, diff = close(first, again); assert top > .97 and diff < .02, (top, diff)
    say("stepping back 2,000 positions and reading 300 again", f"local layers equal, global slots within {step:.0f} step of their grid, best token the same at {top:.1%}, logits differ by {diff:.4f}", t0)

    # 2. a part taken out far back: what is read afterwards has the same local layers; the global slots have moved and are the same
    t0 = time.time(); g.rewind(0); g.prefill(A + B + C, drafter=False); keep = g.tokens[:]
    with_b = read(g, D, 96); n = g.n; l1 = local(g, range(n - 300, n)); g.rewind(5524); assert g.tokens == keep; g.c.gx_flat(g.e, 0, 0); before = slots(g, range(0, 5524, 41))
    g.edit(1500, 2524); assert g.tokens == A + C and g.n == 4500 and g.state()["shift"] == 1024
    after = slots(g, [p if p < 1500 else p - 1024 for p in range(0, 5524, 41) if not 1500 <= p < 2524]); kept = np.array([not 1500 <= p < 2524 for p in range(0, 5524, 41)])
    assert np.array_equal(before[kept], after), "global slots after a cut"
    cut = read(g, D, 96); n = g.n; l2 = local(g, range(n - 300, n)); assert np.array_equal(l1, l2), "local layers after a cut"
    g.rewind(0); g.prefill(A + C, drafter=False); fresh = read(g, D, 96)
    a, b = close(cut, fresh), close(cut, with_b); assert a[0] > .9, (a, b)
    say("1,024 positions taken out 3,000 before the end", f"local layers equal, slots moved intact; against a fresh read of the shorter text: best token the same at {a[0]:.1%}, logits differ by {a[1]:.4f} (with the part still there: {b[1]:.4f})", t0)

    # 3. a part replaced by another of a different length: it gets the bits of a fresh read, and what is read afterwards the local layers of before
    t0 = time.time(); g.rewind(0); g.prefill(A + B2, drafter=False); l0 = local(g, range(1500, 2204))
    g.rewind(0); g.prefill(A + B + C, drafter=False); read(g, D, 96); n = g.n; l1 = local(g, range(n - 300, n)); g.rewind(5524)
    g.edit(1500, 2524, B2); assert g.tokens == A + B2 + C and g.stats["read"] > 0
    assert np.array_equal(l0, local(g, range(1500, 2204))), "local layers of the new part"
    read(g, D, 96); n = g.n; assert np.array_equal(l1, local(g, range(n - 300, n))), "local layers after a replacement"
    say("1,024 positions replaced by 704 others", "the new part as in a fresh read, what follows as before", t0)

    # 4. keys turned for other positions: the same as keys made for them, up to the rounding of 16-bit floats
    t0 = time.time(); g.rewind(0); g.c.gx_shift(g.e, 77); g.prefill(A, drafter=False); want = local(g, range(1400, 1500)); g.rewind(0); g.prefill(A, drafter=False); g._sync(True)
    at = np.array(g.at[1400:1500], np.int64); sl = np.array(g.slot[1400:1500], np.int32); by = np.full(100, 77, np.int64); g.c.gx_tier_read(g.e, g.tier.encode(), 100, at.ctypes.data, sl.ctypes.data, by.ctypes.data, 1400)
    for p in range(1400, 1500): g.at[p] = -1
    g.synced = 1376; got = local(g, range(1400, 1500)); f = lambda x: (x.astype(np.uint32) << 16).view(np.float32)
    err = float(np.abs(f(got[:, :2, 0]) - f(want[:, :2, 0])).max() / np.abs(f(want[:, :2, 0])).max()); assert err < .01 and np.array_equal(got[:, :2, 1], want[:, :2, 1]), err       # the first layer: the others see the positions through their inputs too
    say("keys turned by 77 positions", f"largest difference from keys made there {err:.4f} of the largest key", t0)

    # 5. a part taken out so near the end that the window reaches across the gap, and a new prompt that shares pieces with the context
    t0 = time.time(); g.rewind(0); g.prefill(A + B + C[:400], drafter=False); g.edit(1500, 2524); assert g.tokens == A + C[:400]; near = read(g, D, 96)
    g.rewind(0); g.prefill(A + C[:400], drafter=False); a = close(near, read(g, D, 96)); assert a[0] > .5, a
    g.rewind(0); g.prefill(A + B + C + D, drafter=False); r0 = g.stats["read"]; new = A[:1400] + B2 + C + t[7000:7300] + D + t[8000:8100]
    ids, z = g.prompt(new, drafter=False); assert g.tokens == new and g.stats["read"] - r0 == 704 + 300 + 100, g.stats["read"] - r0
    say("a cut 400 positions before the end; a new prompt with three changes", f"best token the same as a fresh read at {a[0]:.1%}; the prompt read {g.stats['read'] - r0} of {len(new)} tokens", t0)

    # 6. saved, loaded, and changed again
    t0 = time.time(); where = tempfile.mkdtemp(); g.save(where); more = read(g, t[8200:8500], 96); g.rewind(0); g.prefill(t[:500], drafter=False); g.load(where); assert g.tokens == new
    assert np.array_equal(more, read(g, t[8200:8500], 96)), "after loading"
    g.edit(100, 200); assert g.tokens == new[:100] + new[200:] + t[8200:8500]
    say("saved, loaded, read on, changed again", "equal", t0)

    # 7. a part that was taken out comes back at another place: from the shelf, without reading
    t0 = time.time(); g.lib = tempfile.mktemp(suffix=".shelf"); g.rewind(0); g.lib_size = 0; g.shelf.clear(); g.found.clear()
    g.prefill(A + B + C, drafter=False); g.c.gx_flat(g.e, 0, 0); was = slots(g, range(1500, 2524)); g.edit(1500, 2524); assert g.tokens == A + C and len(g.shelf) == 1
    r0 = g.stats["read"]; g.match(A + C[:2000] + B + C[2000:] + D); assert g.tokens == A + C[:2000] + B + C[2000:] + D and g.stats["read"] - r0 == 300 and g.stats["attached"] == 1024
    g.rewind(len(g.tokens) - 300); g.c.gx_flat(g.e, 0, 0); step = float((np.abs(slots(g, range(3500, 4524)) - was) * g.grids()[None, :, :2]).max()); assert step < 1.001, step
    back = read(g, D, 96); g.lib = None; g.rewind(0); g.prefill(A + C[:2000] + B + C[2000:], drafter=False); a = close(back, read(g, D, 96)); assert a[0] > .9, a
    say("1,024 positions taken out and put back 2,000 positions later, from the shelf", f"none of them read, global slots within {step:.0f} step; best token the same as a fresh read at {a[0]:.1%}", t0)
    os.remove(tier)


if __name__ == "__main__":
    main(*sys.argv[1:3])
