"""A long context that can be changed without reading it again: parts taken out, put in or replaced anywhere, and any earlier state brought back.

    g = Context(lib, weights, 131072, tier="conversation.tier")
    g.prefill(tokens)                      # as Glimmer; the keys and values of the local layers also go to the tier file, 60 KB a position
    g.edit(a, b, new)                      # positions [a, b) are replaced by the tokens `new`: only `new` is read
    g.rewind(n)                            # any n, however far back; then only what follows is read again
    g.refresh(p, count)                    # reads count tokens at p again as they stand now (after an edit before them)
    g.prompt(tokens) / generate(g, ...)    # finds what the new prompt shares with the context, at any place, and reads only the rest

What is exact and what is not. Stepping back is exact as far as the 8-bit cache is: the state at n is the one that reading up to n made, with the
newest slots of the global layers already rounded to 8 bits. After an edit, the tokens behind it keep the keys and values that they got when they
were read with the old text before them. That is an approximation, and it is measured in long/README-edit.md; `refresh` buys it back for the tokens
that matter most. edit.h says why it is possible at all.

One file, the tier, holds the local layers of every position that was ever read in a conversation; saved contexts point into it. It only grows.
"""
import ctypes, os, pickle, time
import numpy as np
from glimmer import Glimmer


class Context(Glimmer):
    def __init__(self, lib, weights, cap=131072, tier=None, shelf=None, **kw):
        kw.setdefault("back", 0); super().__init__(lib, weights, cap, **kw); c = self.c; p, i, q = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
        for f, r, a in (("gx_state", None, [p, p]), ("gx_set", None, [p, i, i, i, i]), ("gx_shift", None, [p, i]), ("gx_tier_write", None, [p, ctypes.c_char_p, q, i]), ("gx_tier_read", None, [p, ctypes.c_char_p, i, p, p, p, i]),
                        ("gx_grids", i, [p, p]), ("gx_reround", None, [p, i, i, p]), ("gx_flat", None, [p, i, i]), ("gx_slots_move", None, [p, i, i, i]), ("gx_place", None, [p, i]), ("gx_slot", None, [p, i, i, i, p, p]), ("gx_window", None, [p, i]),
                        ("gx_slots_out", None, [p, ctypes.c_char_p, q, i, i]), ("gx_slots_in", None, [p, ctypes.c_char_p, q, i, i, p, i, i])):
            if hasattr(c, f): getattr(c, f).restype = r; getattr(c, f).argtypes = a      # an older library has no shelf
        s = self.state(); self.chunk = s["chunk bytes"]; self.keep = s["ring"] - 128          # positions that a restored ring holds: the window and a pass
        self.tier = tier; self.size = os.path.getsize(tier) if tier and os.path.exists(tier) else 0
        # for every position of the text: where its local keys and values are in the tier (-1: only in the ring so far) and in which slot of that chunk,
        # the position they were turned for, and whether the drafter's were there too
        self.at, self.slot, self.turned, self.drafted = [], [], [], []; self.synced = 0
        self.stats = dict(read=0, read_s=0.0, restores=0, restore_s=0.0, moved=0, move_s=0.0, attached=0, attach_s=0.0)
        # the shelf: parts that were taken out of a context, kept to be put back anywhere without reading (their global slots in a file, their local layers in the tier)
        self.shelf, self.found, self.lib, self.lib_size = [], {}, shelf, 0
        if shelf and os.path.exists(shelf + ".index"):
            self.shelf = pickle.load(open(shelf + ".index", "rb")); self.lib_size = os.path.getsize(shelf)
            for i in range(len(self.shelf)): self._index(i)

    def state(self):
        a = (ctypes.c_longlong * 14)(); self.c.gx_state(self.e, a)
        return dict(zip(("n", "n_draft", "draft_lo", "high", "feat0", "border", "coarse", "fresh", "ring", "shift", "local heads", "chunk bytes", "cap", "window"), list(a)))

    def grids(self):
        g = np.empty((26, 3, 128), np.float32); return g[:self.c.gx_grids(self.e, g.ctypes.data)].copy()

    # ---- every position that is committed gets its place in the tier
    def commit(self, nodes):
        n, shift = self.n, self.state()["shift"]; super().commit(nodes); k = len(nodes)
        self.at += [-1] * k; self.slot += [0] * k; self.turned += [n + j + shift for j in range(k)]; self.drafted += [False] * k; self._sync()

    def inject(self):
        super().inject(); self._sync()

    def draft(self, token):
        super().draft(token); self._sync()

    def _sync(self, force=False):
        """Chunks of the ring that are complete go to the tier, once the drafter has them too or will not get them. force: everything, now."""
        if not self.tier: return
        s = self.state(); n = s["n"]; limit = n if force else max(min(s["n_draft"], n), n - 192)
        for c in range(self.synced // 32, (limit + 31) // 32 if force else limit // 32):
            lo, hi = max(32 * c, n - self.keep), min(32 * c + 32, n)              # what the ring still has of this chunk
            if hi <= self.synced or lo >= hi: continue
            self.c.gx_tier_write(self.e, self.tier.encode(), self.size, c)
            for p in range(lo, hi): self.at[p] = self.size; self.slot[p] = p % 32; self.turned[p] = p + s["shift"]; self.drafted[p] = s["draft_lo"] <= p < s["n_draft"]
            self.size += self.chunk; self.synced = hi

    # ---- the engine at position n of the text as the lists describe it; all slots of the global layers below n are in the units
    def _seat(self, n):
        t0 = time.time(); lo = max(0, n - self.keep); shift = self.turned[n - 1] - (n - 1) if n else 0
        if n > lo:
            assert min(self.at[lo:n]) >= 0, "positions that are in no tier"
            at = np.array(self.at[lo:n], np.int64); slot = np.array(self.slot[lo:n], np.int32); by = np.arange(lo, n, dtype=np.int64) + shift - np.array(self.turned[lo:n], np.int64)
            self.c.gx_tier_read(self.e, self.tier.encode(), n - lo, at.ctypes.data, slot.ctypes.data, by.ctypes.data, lo)
        run = 0
        while run < n - lo and self.drafted[n - 1 - run]: run += 1                # the drafter goes on with what it had of the last positions
        self.c.gx_set(self.e, n, n if run else -1, n - run, int(shift)); self.c.gx_place(self.e, n); self.synced = min(self.synced, n)
        self.stats["restores"] += 1; self.stats["restore_s"] += time.time() - t0

    def _cut(self, n):
        del self.tokens[n:], self.at[n:], self.slot[n:], self.turned[n:], self.drafted[n:]; self.synced = min(self.synced, n)

    def rewind(self, n=0, same_bits=True):
        """Back to the first n positions, any n. Within the engine's own reach nothing is loaded."""
        if n >= len(self.tokens): return True
        if self.lib and self.tier and self.compact and len(self.tokens) - n >= self.LEAST: self._sync(True); self.c.gx_flat(self.e, 0, 0); self._shelve(n, len(self.tokens))
        if n == 0 or not self.tier:
            ok = super().rewind(n, same_bits)
            if ok: self._cut(n); n or self.c.gx_shift(self.e, 0)
            return ok
        if self.c.gx_rewind(self.e, n): self._cut(n); return True
        self._sync(True); self.c.gx_flat(self.e, 0, 0); self._cut(n); self._seat(n); return True

    # ---- the shelf
    LEAST, K = 256, 16                                                            # tokens of a part worth keeping or finding; tokens of a run by which parts are found
    lists = property(lambda s: (s.tokens, s.at, s.slot, s.turned, s.drafted))

    @staticmethod
    def _grams(x):
        x = np.asarray(x, np.int64); return np.lib.stride_tricks.sliding_window_view(x, Context.K) @ (np.int64(1000003) ** np.arange(Context.K, dtype=np.int64)) if len(x) >= Context.K else np.zeros(0, np.int64)

    def _index(self, i):
        for k, h in enumerate(self._grams(self.shelf[i]["lists"][0]).tolist()): self.found.setdefault(h, (i, k))

    def _shelve(self, a, b):
        """Positions [a, b), all in the units, also go to the shelf."""
        t = tuple(self.tokens[a:b])
        if any(tuple(x["lists"][0]) == t for x in self.shelf): return
        g = self.grids()
        for i in range(a, b, 512): self.c.gx_slots_out(self.e, self.lib.encode(), self.lib_size + (i - a) * len(g) * 256, i, min(512, b - i))      # in pieces: there is no memory to spare beside the weights
        self.shelf.append(dict(lists=[x[a:b] for x in self.lists], where=self.lib_size, grids=g)); self.lib_size += (b - a) * len(g) * 256; self._index(len(self.shelf) - 1)

    def edit(self, a, b, new=(), parts=None):
        """Positions [a, b) of the text become the tokens `new`, or the `parts`: ("read", tokens) is read after the text before it, ("shelf", i, from, to)
        is a piece of part i of the shelf and is not read. What follows b keeps its keys and values."""
        n = len(self.tokens); parts = list(parts) if parts is not None else [("read", list(new))] if len(new) else []; size = sum(len(p[1]) if p[0] == "read" else p[3] - p[2] for p in parts)
        assert 0 <= a <= b <= n and self.compact and self.tier and n - (b - a) + size + 96 <= self.cap
        if a == b and not parts: return
        self._sync(True); self.c.gx_flat(self.e, 0, 0)
        if self.lib and b - a >= self.LEAST: self._shelve(a, b)
        tail = [x[b:] for x in self.lists]; parked = a + size, a + size + n - b
        t0 = time.time(); self.c.gx_slots_move(self.e, b, parked[0], n - b); self.stats["moved"] += n - b; self.stats["move_s"] += time.time() - t0
        self._cut(a); seated = False
        for p in parts:
            if p[0] == "read":
                if not seated: self.synced = len(self.tokens); self._seat(len(self.tokens))
                before = self.grids(); self.prefill(p[1], drafter=False); self._sync(True); seated = True
                if not np.array_equal(before, self.grids()): self.c.gx_reround(self.e, *parked, before.ctypes.data)       # the parked slots follow a grid that became coarser
                self.c.gx_flat(self.e, *parked)
            else:
                t0 = time.time(); x = self.shelf[p[1]]; g = np.ascontiguousarray(x["grids"])
                for i in range(p[2], p[3], 512): self.c.gx_slots_in(self.e, self.lib.encode(), x["where"] + i * len(g) * 256, len(self.tokens) + i - p[2], min(512, p[3] - i), g.ctypes.data, *parked)
                for mine, theirs in zip(self.lists, x["lists"]): mine += theirs[p[2]:p[3]]
                seated = False; self.stats["attached"] += p[3] - p[2]; self.stats["attach_s"] += time.time() - t0
        for x, y in zip(self.lists, tail): x += y
        self.synced = len(self.tokens); self._seat(len(self.tokens))

    def refresh(self, p, count):
        """Reads the tokens [p, p + count) again, with the text before them as it is now."""
        count = min(count, len(self.tokens) - p)
        if count > 0: self.edit(p, p + count, self.tokens[p:p + count])

    def prefill(self, tokens, drafter=True, on_pass=None):
        t0 = time.time(); r = super().prefill(tokens, drafter, on_pass); self.stats["read"] += len(tokens); self.stats["read_s"] += time.time() - t0; return r

    # ---- a new prompt: keep every long piece that the context or the shelf already has, wherever it stands now
    def pieces(self, tokens, least=None):
        """Pieces of at least `least` tokens that `tokens` shares with the context, in the order of both: ("keep", place in the context, place in tokens,
        length); and with the shelf: ("shelf", part, place in it, place in tokens, length)."""
        least = least or self.LEAST; old, new = np.asarray(self.tokens, np.int64), np.asarray(tokens, np.int64); out = []; i = j = 0; K = self.K
        m = min(len(old), len(new)); same = int(np.argmin(old[:m] == new[:m])) if m and not np.array_equal(old[:m], new[:m]) else m
        if same >= least or same == len(old): out.append(("keep", 0, 0, same)); i = j = same
        ho, hn = self._grams(old).tolist(), self._grams(new).tolist(); where = {}
        for k in range(len(ho) - 1, i - 1, -1): where[ho[k]] = k                    # the first place of every run of K tokens in the rest of the context
        def length(x, k, j):
            e = 0; lim = min(len(x) - k, len(new) - j)
            while e < lim:                                                         # in strides, then token by token
                step = min(4096, lim - e); d = x[k + e:k + e + step] != new[j + e:j + e + step]
                if d.any(): return e + int(np.argmax(d))
                e += step
            return e
        while j < len(hn):
            k = where.get(hn[j], -1); e1 = length(old, k, j) if k >= i else 0
            f = self.found.get(hn[j]); e2 = length(np.asarray(self.shelf[f[0]]["lists"][0], np.int64), f[1], j) if f else 0
            if max(e1, e2) < least: j += 1
            elif e1 >= e2: out.append(("keep", k, j, e1)); i, j = k + e1, j + e1
            else: out.append(("shelf", f[0], f[1], j, e2)); j += e2
        return out

    def prompt(self, tokens, drafter=True, least=None):
        """Make the context equal to `tokens`, reading only what neither it nor the shelf has. Returns ids and logits after the last token."""
        tokens = list(tokens)
        if not (self.tier and self.compact): return super().prompt(tokens, drafter)
        at = self.match(tokens[:-1], least, False); return self.prefill(tokens[at:], drafter)

    def match(self, tokens, least=None, whole=True):
        """Make the context equal to `tokens` by edits, or, if not `whole`, to the part of it up to the end of the last piece that was there already.
        Returns the length of the context."""
        at = moved = done = 0; parts = []                                         # the context equals tokens[:at]; old pieces have shifted by `moved`; parts: what comes after `at`, up to tokens[:done]
        for p in self.pieces(tokens, least):
            j, e = p[-2:]
            if j > done: parts.append(("read", tokens[done:j]))
            if p[0] == "keep":
                if parts or p[1] + moved != at: self.edit(at, p[1] + moved, parts=parts)
                moved, at, parts = j - p[1], j + e, []
            else: parts.append(("shelf", p[1], p[2], p[2] + e))
            done = j + e
        self.rewind(at)
        if parts: self.edit(at, at, parts=parts)
        if whole and done < len(tokens): self.prefill(tokens[done:], drafter=False)
        return len(self.tokens)

    # ---- on disk: the engine's own files, and the lists
    def save(self, directory, since=0):
        self._sync(True); super().save(directory, since)
        if self.lib: pickle.dump(self.shelf, open(self.lib + ".index", "wb"))
        np.savez(os.path.join(directory, "edit.npz"), at=np.array(self.at, np.int64), slot=np.array(self.slot, np.int8), turned=np.array(self.turned, np.int64), drafted=np.array(self.drafted, bool), shift=self.state()["shift"], tier=self.tier or "")

    def load(self, directory, ring_only=False):
        super().load(directory, ring_only); f = os.path.join(directory, "edit.npz")
        if os.path.exists(f):
            z = np.load(f); self.at, self.slot, self.turned, self.drafted = z["at"].tolist(), z["slot"].tolist(), z["turned"].tolist(), z["drafted"].tolist(); self.c.gx_shift(self.e, int(z["shift"]))
            if str(z["tier"]) != (self.tier or ""): self.tier = str(z["tier"]) or None; self.size = os.path.getsize(self.tier) if self.tier else 0
            self.synced = len(self.at)
        else:                                                                     # a context of the plain engine: only its last positions can be found again
            n = len(self.tokens); self.at, self.slot, self.turned, self.drafted = [-1] * n, [0] * n, list(range(n)), [False] * n; self.synced = max(0, n - self.keep) // 32 * 32; self.c.gx_shift(self.e, 0)
            self._sync(True)
