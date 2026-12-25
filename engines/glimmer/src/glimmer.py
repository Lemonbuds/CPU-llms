"""Python side of the engine: passes of the target, drafts of the drafter, draft trees, sampling and the generation loop."""
import ctypes, heapq, math, os, re, subprocess, sys, time
import numpy as np

TOP, BLOCK, KEEP = 64, 16, 16                   # logits returned per node, drafter block, children of a node that a draft tree considers
DOUBT = 1.5                                     # the drafter is too sure of itself: this temperature on its scores gave the most accepted tokens on 12 recorded runs
KNOWN = 0.42                                    # weight of a draw's random numbers beside those scores, fitted on 12,000 places of six recorded sampled replies
WINDOW = 2048                                   # positions that the drafter sees
FAR = 512                                       # the 8-bit cache counts slots as old in steps of so many; a draft tree must not cross such a step
MULTIPLIER, CAP = 0.19611613513818404, 20.0      # of the target's logits
RESERVE = 96 << 20                              # memory left for Python and page tables
PARTS = ["embed", "norm+quant", "sweep q g k v", "barrier", "attention", "sweep o", "sweep gate up", "sweep down", "head", "draft inject", "draft layers", "draft head", "draft lattice", "waiting for the disk (part of barrier)"]


def free_memory():
    """Bytes that this process can still take without pushing other programs out: what the machine has left, or less if a control group limits it. File cache
    counts as free. On a Mac most pages that are called inactive belong to programs, so they do not."""
    if sys.platform == "darwin":
        text = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout; number = lambda name: int(re.search(name + r"\D+(\d+)", text)[1])
        return number("page size of") * sum(number(kind) for kind in ("Pages free", "Pages purgeable", "File-backed pages"))
    number = lambda path: int(open(path).read().split()[0]); table = lambda path: {l.split()[0].rstrip(":"): int(l.split()[1]) for l in open(path) if l.split()[1].isdigit()}
    free = [table("/proc/meminfo")["MemAvailable"] * 1024]
    for line in open("/proc/self/cgroup"):
        _, kind, path = line.strip().split(":", 2)
        if kind not in ("", "memory"): continue
        base, limit, used, cache = ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes", ("total_inactive_file", "total_active_file")) if kind else ("/sys/fs/cgroup", "memory.max", "memory.current", ("inactive_file", "active_file"))
        while True:
            try: stat = table(base + path + "/memory.stat"); free.append(number(base + path + "/" + limit) - number(base + path + "/" + used) + sum(stat.get(k, 0) for k in cache))
            except (OSError, ValueError): pass                                    # no such level in this container, or no limit
            if path in ("/", ""): break
            path = os.path.dirname(path)
    return min(free)


def later_memory():
    """Bytes that the engine may take in the end, from programs that rest: three quarters of the memory on a Mac, which says when it is short of it. 0: no more than
    there is at the start."""
    return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) // 4 * 3 if sys.platform == "darwin" else 0


def open_tokenizer(path):
    """The model's tokenizer, from tokenizer.json. Version 1.0 of the package `tokenizers` compiles it before use."""
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(path)
    return t.compile() if hasattr(t, "compile") else t


class Glimmer:
    def __init__(self, lib, weights, cap=4096, room=None, streamed=-1, back=2048, compact=-1, shorter=False, later=None, hold=False, fading=False):
        """cap: positions of context. room: bytes that the engine may take at the start, by default what is free but for a reserve. later: bytes that it may take in
        the end, step by step while the system is calm (balance.h), by default later_memory(), or no more than `room` if that is given. It does not open with more, and on a Mac
        leaves at first what the system keeps free for itself. streamed: matrices that every pass
        reads from the disk, -1: the engine measures the disk and decides. back: how far a context longer than the window can be rewound (memory: 60 KB a
        position); further back it has to be read again or loaded. compact: keys and values of the global layers in 8 bits instead of BF16 (7 KB a
        position instead of 13) and the faster attention for them (far.h); -1: for more than 32768 positions. It needs grids.bin beside the weights. shorter: if
        memory has no room for a context of `cap` positions beside all weights it gets fewer, down to 32768, before a pass has to read weights from the disk.
        hold: the weights stay in memory whatever other programs need, see hold(). fading: on a Mac, macOS may take back weights between two passes as soon as other
        programs need memory, and the engine reads them again from the disk (fading.h)."""
        c = self.c = ctypes.CDLL(lib); p = ctypes.c_void_p; i = ctypes.c_int
        for f, r, a in (("gx_open3", p, [ctypes.c_char_p, i, ctypes.c_size_t, ctypes.c_size_t, i, i, i]), ("gx_plan", None, [p, p]), ("gx_thrift", None, [p, i]), ("gx_hold", None, [p, i]), ("gx_give", ctypes.c_size_t, [p, ctypes.c_size_t]), ("gx_home", ctypes.c_size_t, [p, ctypes.c_size_t]), ("gx_context", i, [p]), ("gx_cap", i, [p]), ("gx_amx", i, []), ("gx_rewind", i, [p, i]), ("gx_back", i, [p, i]), ("gx_skip_draft", None, [p]), ("gx_exact", None, [p, i]), ("gx_sample", i, [p, i, i]), ("gx_stages", None, [p, i]), ("gx_draft_stages", None, [p, i]),
                        ("gx_save", None, [p, ctypes.c_char_p, i]), ("gx_load", i, [p, ctypes.c_char_p, i]), ("gx_long_calls", ctypes.c_longlong, [p]), ("gx_forward", None, [p, i, p, p, p, p, p]), ("gx_score", None, [p, i, p, p, p, p, p]), ("gx_commit", None, [p, i, p]),
                        ("gx_inject", None, [p]), ("gx_fine", None, [p, i]), ("gx_draft", None, [p, i, p, p]), ("gx_view", None, [p, i]), ("gx_ahead", None, [p, i]), ("gx_children", None, [p, i, i, ctypes.c_float, i, p, p]), ("gx_look", None, [p, p]), ("gx_many", None, [p, i, p, p, p, p, p, p]), ("gx_copy", None, [p, i, i, i, i]), ("gx_features", p, [p]), ("gx_clock", None, [p, p, i])):
            getattr(c, f).restype = r; getattr(c, f).argtypes = a
        if later is None: later = 0 if room else later_memory()
        room = room or free_memory() - RESERVE
        if later: room = min(room, later)
        if fading: c.gx_open4.restype, c.gx_open4.argtypes, c.gx_fading.restype, c.gx_fading.argtypes, c.gx_again.restype, c.gx_again.argtypes = p, [ctypes.c_char_p, i, ctypes.c_size_t, ctypes.c_size_t, i, i, i, i], None, [p, i], ctypes.c_double, [p]
        numbers = str(weights).encode(), cap, int(room), int(later), *([1] if fading else []), -2 if shorter else streamed, back, compact
        self.e = (c.gx_open4 if fading else c.gx_open3)(*numbers); self.cap = c.gx_cap(self.e); self.compact = compact > 0 or compact < 0 and cap > 32768; self.step = 96; self.tokens = []; self.same_bits = True; self.last = None; self.cost, self.reach, self.ahead = Cost(bool(c.gx_amx())), Reach(bool(c.gx_amx())), BLOCK      # tokens: what the context holds
        self.fading = fading
        if hold: self.hold()

    n = property(lambda s: s.c.gx_context(s.e))

    def plan(self):
        a = np.empty(6); self.c.gx_plan(self.e, a.ctypes.data); return dict(zip(("streamed matrices", "weights in memory, bytes", "share of the weights unpacked", "disk, bytes per second", "read from the disk every pass, bytes", "context and work space, bytes"), a.tolist()))

    def give(self, bytes):
        """Between two passes: matrices leave the memory until the engine takes at least so many bytes less, and every pass reads them from the disk. The engine does
        this by itself when the system takes its memory for other programs, and brings them home when there is room again (give.h); gx_thrift(e, 0) forbids it.
        Returns the bytes that are free now, 0 if there are not enough matrices for a change."""
        return self.c.gx_give(self.e, int(bytes))

    def hold(self, on=True):
        """The weights stay in memory, or no longer. The system then takes what other programs have not used for long, and these are slow when they need it again. On
        a Mac matrices come home even while the system is short of memory, 1 GB at a time, and leave again when it says that this is critical."""
        self.c.gx_hold(self.e, int(on))

    def again(self):
        """Bytes that had to be read again since the last call because the system had taken them back (fading)."""
        return self.c.gx_again(self.e) if self.fading else 0.0

    def bring_home(self, bytes):
        """The way back, for matrices that were in memory at the start. Returns their bytes."""
        return self.c.gx_home(self.e, int(bytes))

    def forward(self, tokens, parents=None, need=None):
        """One pass over new nodes. Returns ids and final logits, [nodes that need logits][64], best first."""
        t = self.last = np.ascontiguousarray(tokens, np.int32); m = len(t); q = m if need is None else int(np.count_nonzero(need))
        ids, z = np.empty((q, TOP), np.int32), np.empty((q, TOP), np.float32)
        par = None if parents is None else np.ascontiguousarray(parents, np.int32); nd = None if need is None else np.ascontiguousarray(need, np.uint8)
        self.c.gx_forward(self.e, m, t.ctypes.data, None if par is None else par.ctypes.data, None if nd is None else nd.ctypes.data, ids.ctypes.data, z.ctypes.data)
        return ids, np.tanh(z * np.float32(MULTIPLIER / CAP)) * np.float32(CAP)

    def many(self, counts, bases, tokens, need):
        """One pass over several contexts, each with its own part of the cache of cap / len(counts) positions, at most 2,048: part s gets its next counts[s]
        tokens after its first bases[s] positions. Returns ids and final logits of the nodes with `need`; features(len(tokens)) has a row for every node. The
        engine must have been opened with back=cap and compact=0, and its own context is gone afterwards."""
        a = [np.ascontiguousarray(x, np.int32) for x in (counts, bases, tokens)]; nd = np.ascontiguousarray(need, np.uint8); q = int(np.count_nonzero(nd))
        ids, z = np.empty((q, TOP), np.int32), np.empty((q, TOP), np.float32)
        self.c.gx_many(self.e, len(counts), *(x.ctypes.data for x in a), nd.ctypes.data, ids.ctypes.data, z.ctypes.data); self.tokens.clear()
        return ids, np.tanh(z * np.float32(MULTIPLIER / CAP)) * np.float32(CAP)

    def copy_part(self, parts, from_, to, n):
        """The first n positions of a part of the cache also become those of another one."""
        self.c.gx_copy(self.e, parts, from_, to, n)

    def fine(self, on):
        """Reference mode for tests: activations with 15 bits instead of 8, half as many positions a pass, no drafter."""
        self.c.gx_fine(self.e, int(on)); self.step = 48 if on else 96

    def score(self, tokens):
        """Log probability of every token after the first, and the best token at each place, for a text of any length that starts a new context."""
        self.rewind(0); t = np.ascontiguousarray(tokens, np.int32); lp, top = [], []
        for a in range(0, len(t) - 1, self.step):
            x = t[a:min(a + self.step, len(t) - 1)]; y = t[a + 1:a + 1 + len(x)]; m = len(x); ids, z, l = np.empty((m, TOP), np.int32), np.empty((m, TOP), np.float32), np.empty(m)
            self.c.gx_score(self.e, m, np.ascontiguousarray(x).ctypes.data, np.ascontiguousarray(y).ctypes.data, ids.ctypes.data, z.ctypes.data, l.ctypes.data); self.last = x; self.commit(np.arange(m)); lp.append(l); top.append(ids)
        return np.concatenate(lp), np.concatenate(top)

    def score_more(self, tokens):
        """Log probability and best token for every token after the first, when the text goes on after the present context. The text is committed."""
        t = np.ascontiguousarray(tokens, np.int32); lp, top = [], []
        for a in range(0, len(t) - 1, self.step):
            x = t[a:min(a + self.step, len(t) - 1)]; y = t[a + 1:a + 1 + len(x)]; m = len(x); ids, z, l = np.empty((m, TOP), np.int32), np.empty((m, TOP), np.float32), np.empty(m)
            self.c.gx_score(self.e, m, np.ascontiguousarray(x).ctypes.data, np.ascontiguousarray(y).ctypes.data, ids.ctypes.data, z.ctypes.data, l.ctypes.data); self.last = x; self.commit(np.arange(m)); lp.append(l); top.append(ids)
        return np.concatenate(lp), np.concatenate(top)

    def commit(self, nodes):
        a = np.ascontiguousarray(nodes, np.int32); self.c.gx_commit(self.e, len(a), a.ctypes.data); self.tokens += self.last[a].tolist()

    def rewind(self, n=0, same_bits=True):
        """Back to the first n positions, to the state that reading them anew gives, bit for bit. False, and nothing changes, when the context is long and n is
        further back than the engine keeps. In 8 bits the older positions share one grid, which becomes coarser when a number does not fit; the engine keeps what
        that replaced, up to 16 MB. same_bits=False: go back even if it has not kept enough. The positions before n then stay rounded to the coarser grid, by at
        most a step from what reading them again would give, and the attribute same_bits is False until the context has less than FAR tokens, none of which are
        in 8 bits."""
        exact = self.c.gx_rewind(self.e, n)
        if not exact and (same_bits or not self.c.gx_back(self.e, n)): return False
        self.same_bits = n < FAR or (self.same_bits and bool(exact)); del self.tokens[n:]; return True

    def exact(self, on):
        """Reference mode for tests: the global layers use the arithmetic of short contexts at any length (slow)."""
        self.c.gx_exact(self.e, int(on))

    def sample(self, lots=1024, least=16384):
        """The global layers look at a sample of the slots in 8 bits instead of all of them, once there are `least` of them (sample.h): 128 thousand take a bit more
        than half the time then. Slots of more than 1 / lots of a query's total weight are always in it, the others with odds in proportion to their weight; which ones
        are drawn depends only on the context. lots=0: all slots again. False if the engine keeps its context in another form."""
        return bool(self.c.gx_sample(self.e, int(lots), int(least)))

    def save(self, directory, since=0):
        """The context to a directory. since: positions that an earlier save to the same directory already wrote."""
        os.makedirs(directory, exist_ok=True); self.c.gx_save(self.e, str(directory).encode(), since); np.save(os.path.join(directory, "tokens.npy"), np.array(self.tokens, np.int32))

    def load(self, directory, ring_only=False):
        """The context from a directory. ring_only: the directory holds a start of the present context (seconds instead of reading 2 GB)."""
        if not self.c.gx_load(self.e, str(directory).encode(), int(ring_only)): raise ValueError("this context was saved by another configuration")
        self.same_bits = True
        self.tokens = np.load(os.path.join(directory, "tokens.npy")).tolist()
    def inject(self): self.c.gx_inject(self.e)

    def look_ahead(self, positions):
        """For the next drafts: the drafter fills only so many positions of its block of 16, the last token of the text and the words after it."""
        self.ahead = min(max(positions, 2), BLOCK); self.c.gx_ahead(self.e, self.ahead)

    def draft(self, token, first=0):
        """The drafter's words for the positions after `token`, the last one so far. children() gives them. first: it does not look at positions before."""
        self.c.gx_view(self.e, first); self.c.gx_draft(self.e, int(token), None, None)

    def children(self, level, before, keep=KEEP, temperature=DOUBT):
        """The `keep` best words of a level of the last draft after the word `before`, best first, with their log probabilities. keep: at most 64. None for a
        level that the drafter did not fill."""
        if level >= self.ahead - 1: return [], []
        ids, p = (ctypes.c_int * keep)(), (ctypes.c_float * keep)(); self.c.gx_children(self.e, level, int(before), temperature, keep, ids, p); return list(ids), list(p)

    def features(self, rows):
        return np.ctypeslib.as_array(ctypes.cast(self.c.gx_features(self.e), ctypes.POINTER(ctypes.c_float)), (rows, 5, 6656))

    def from_disk(self):
        """The bytes of weights that every pass reads from the disk now, and the seconds that passes have waited for them since the clock was last set to zero."""
        plan, clock = np.empty(6), np.empty(16); self.c.gx_plan(self.e, plan.ctypes.data); self.c.gx_clock(self.e, clock.ctypes.data, 0); return float(plan[4]), float(clock[13])

    def clock(self, reset=True):
        a = np.empty(16); self.c.gx_clock(self.e, a.ctypes.data, int(reset)); return dict(zip(PARTS, a))

    def prompt(self, tokens, drafter=True):
        """Make the context equal to tokens, keeping the part that it already has. Returns ids and logits after the last token."""
        n = 0
        while n < min(len(self.tokens), len(tokens) - 1) and self.tokens[n] == tokens[n]: n += 1
        if not self.rewind(n) and not self.rewind(n, same_bits=False): n = 0; self.rewind(0)
        return self.prefill(tokens[n:], drafter)

    def prefill(self, tokens, drafter=True, on_pass=None):
        """Commit tokens in passes of up to 96. Returns ids and logits after the last one. The drafter sees a window of 2048 positions, so of a long
        text it is only given the end. on_pass(positions so far) is called after every pass, for progress and saving."""
        skip = len(tokens) - 2048 - 96 if drafter else 0
        if drafter and skip < 0: self.inject()                                    # the last pass before these tokens, while its features are still there
        for i in range(0, len(tokens), 96):
            t = tokens[i:i + 96]; need = np.zeros(len(t), np.uint8); need[-1] = i + 96 >= len(tokens)
            if drafter and i <= skip < i + 96: self.c.gx_skip_draft(self.e)       # the drafter starts here
            r = self.forward(t, need=need); self.commit(np.arange(len(t)))
            if drafter and i + 96 > skip: self.inject()
            if on_pass: on_pass(self.n)
        return r


def best_first(children, anchor, width, depth=BLOCK - 1, echo=None, least=0.0, draw=None, cost=None):
    """The `width` most probable nodes of the first `depth` levels after the token `anchor`, as tokens, parents (-1: the anchor) and log probabilities; fewer
    when the next ones are less probable than `least`, but always an odd number, so that with the anchor a pass has an even number of positions (the attention
    over a long context takes them in pairs). With a cost it is the number of nodes for which the tokens to expect less the cost of the pass are most. cost: that
    of passes with 0, 1, 2 ... width + 1 positions, in tokens (Cost.times, times the tokens in a unit of it). A node's children are the drafter's words after it,
    children(level, token), of which there are none behind the levels that it filled, and, with an Echo, what followed its path elsewhere in the text.
    draw(level, words, log probabilities): the log probabilities when the random numbers of a draw are known (Pick.foresee)."""
    heap, tok, par, p, paths = [], [], [], [], [()]; gain = most = 0.0; size = 0  # gain: tokens to expect less the cost, against no nodes; the most so far, and with how many
    def grow(node, level, before, c):
        if level >= depth: return
        places, own = children(level, before); length, follow = echo.after(paths[node + 1]) if echo else (0, None)
        if length > 1:
            rest, taken = 1.0, 0.0; copied = []
            for t, share in follow:
                j = places.index(t) if t in places else -1; q = math.exp(own[j]) if j >= 0 else 0.0; taken += q
                if j >= 0: o = q / max(1 - q, 1e-9) * math.exp(share * RISE[level > 0][length]); q = o / (1 + o); own[j] = None
                else: q = share * ALONE[level > 0][length]
                rest -= q; copied.append((t, j, q))
            less = math.log(max(rest, 1e-9) / max(1 - taken, 1e-9))               # the drafter's other words share what the copies leave
            found = [(t, j, math.log(q)) for t, j, q in copied if q > 0]
        else: less, found = 0.0, []
        found += [(places[j], j, q + less) for j, q in enumerate(own) if q is not None]
        if draw and found: found = [(t, j, q) for (t, j, _), q in zip(found, draw(level, [t for t, _, _ in found], [q for _, _, q in found]))]
        for t, j, q in found: heapq.heappush(heap, (c - q, level, j, node, t))
    grow(-1, 0, anchor, 0.0)
    while heap and len(tok) < width:
        c, level, _, q, t = heapq.heappop(heap); n, chance = len(tok), math.exp(-c)
        if cost is None:
            if n % 2 and chance < least: break
        else:
            if gain + cost[n + 1] + max(chance * i - cost[n + 1 + i] for i in range(1, width - n + 1)) <= most: break      # the nodes to come are no more probable
            gain += chance + cost[n + 1] - cost[n + 2]
            if gain > most: most, size = gain, n + 1
        tok.append(t); par.append(q); p.append(-c); paths.append(paths[q + 1] + (t,))
        if len(tok) < width: grow(len(tok) - 1, level + 1, t, c)
    return (tok, par, p) if cost is None else (tok[:size], par[:size], p[:size])


class Echo:
    """A second source of drafts for long contexts. The drafter sees the last 2,048 positions. A quotation, a name or a line of code from
    further back it can only guess, but where the end of the text occurred there before, what followed is likely to follow again."""
    LONG = 24                                                                     # tokens of a match that count

    def __init__(self, tokens):
        self.n = self.indexed = n = len(tokens); self.t = np.empty(n + 4096, np.int32); self.t[:n] = tokens                # keys: every token with the one before it
        keys = self.pair(self.t[:n - 1], self.t[1:n]); self.order = np.argsort(keys, kind="stable") + 1; self.keys = keys[self.order - 1]

    @staticmethod
    def pair(before, token): return np.int64(before) << 32 | np.int64(token)

    def extend(self, tokens):
        n = self.n + len(tokens)
        if n > len(self.t): self.t = np.concatenate((self.t, np.empty(n, np.int32)))
        self.t[self.n:n] = tokens; self.n = n

    def after(self, path=()):
        """The longest match for the end of text + path among the places that the drafter cannot see: its length, at least 2, and up to 8 tokens that
        followed with their shares. 0 without a match."""
        t, end = self.t, self.n - WINDOW
        if end <= 2: return 0, None
        tail = t[self.n - self.LONG:self.n].tolist() + list(path); key = self.pair(*tail[-2:]); a, b = np.searchsorted(self.keys, (key, key + 1)); at = self.order[a:b]
        if end > self.indexed: new = np.arange(self.indexed, end); at = np.concatenate((at, new[(t[new] == tail[-1]) & (t[new - 1] == tail[-2])]))
        at = at[at < end - 1]; length = 2
        if not len(at): return 0, None
        while length < self.LONG:
            x = at[t[at - length] == tail[-1 - length]] if at[0] >= length else at[(at >= length) & (t[at - length] == tail[-1 - length])]
            if not len(x): break
            at = x; length += 1
        if len(at) == 1: return length, [(int(t[at[0] + 1]), 1.0)]
        x, c = np.unique(t[at + 1], return_counts=True); o = np.argsort(-c, kind="stable")[:8]; return length, [(int(i), j / len(at)) for i, j in zip(x[o], c[o].tolist())]


def by_length(*points):
    """A number for every length of a match, from pairs (length, number)."""
    x, y = zip(*points); return np.interp(np.arange(Echo.LONG + 1), x, y).tolist()


# What a copied token is worth, at the first level of a tree and at later ones (a round ends where the text was hard to foresee): how much the log odds rise of
# one that is among the drafter's candidates; the probability of one that is not. From 1,018 recorded rounds of 30 questions after 127,377 tokens.
RISE = by_length((1, 0), (2, 1.8), (3, 2.6), (6, 3.2), (12, 4), (24, 5)), by_length((1, 0), (2, 1.8), (3, 3), (6, 3.7), (10, 5), (24, 5.2))
ALONE = by_length((1, .003), (2, .08), (3, .2), (4, .4), (6, .55), (8, .8), (24, .85)), by_length((1, .01), (2, .1), (3, .3), (4, .5), (6, .65), (8, .8), (24, .85))


def distribution(ids, z, temperature=1.0, top_p=0.95):
    """Candidates and probabilities after top-k 64, softmax and the shortest prefix with mass top_p."""
    o = np.lexsort((ids, -z)); ids, z = ids[o], z[o].astype(np.float64) / temperature; p = np.exp(z - z[0]); p /= p.sum()
    n = int(np.searchsorted(np.cumsum(p), top_p)) + 1; return ids[:n], p[:n] / p[:n].sum()


def mix(x):
    """The next number of the generator SplitMix64 for a state or an array of states."""
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF; x = (x ^ x >> 27) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF; return x ^ x >> 31


def gumbel(seed, position, words):
    """A random number with the standard Gumbel distribution for every word, which depends on the seed, the position in the text and the word alone."""
    x = np.asarray(words, np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(mix(mix(seed & 0xFFFFFFFFFFFFFFFF) + position & 0xFFFFFFFFFFFFFFFF))
    x ^= x >> np.uint64(30); x *= np.uint64(0xBF58476D1CE4E5B9); x ^= x >> np.uint64(27); x *= np.uint64(0x94D049BB133111EB); x ^= x >> np.uint64(31)
    return -np.log(-np.log(((x >> np.uint64(12)).astype(np.float64) + .5) * 2.0 ** -52))


class Pick:
    """The next token from ids and logits. temperature 0: the best one. Otherwise a draw from distribution(). It takes the word with the highest sum of log
    probability and gumbel(), which draws every word with exactly its probability. The random numbers depend on nothing that a pass computes. So a reply does not
    depend on how passes were cut, and the drafts can be made for the numbers that the target will draw with (foresee), without any effect on the reply."""
    def __init__(self, temperature=0.0, top_p=0.95, seed=0):
        self.t, self.p, self.seed = temperature, top_p, seed

    def __call__(self, ids, z, position):
        if self.t <= 0: return int(ids[0])
        i, p = distribution(ids, z, self.t, self.p); return int(i[np.argmax(np.log(p) + gumbel(self.seed, position, i))])

    def foresee(self, position, words, logs):
        """Log probabilities that the words are drawn at a position, given its random numbers. logs: the drafter's log probabilities at the temperature DOUBT.
        If the drafter had the target's scores, the numbers would count as much as they do. It is less sure than that, so they count less (KNOWN)."""
        x = np.array(logs) + KNOWN * self.t * gumbel(self.seed, position, words); x -= x.max(); return (x - math.log(np.exp(x).sum())).tolist()

    def follow(self, tok, par, ids, z, position, most, stop):
        """The way of the reply through a draft tree: the nodes that it goes through, and its next tokens, one more than nodes. These are the target's own
        choices, as long as the tree has them. ids, z: the target's words and logits at every node; position: that of the first new token; most: tokens that
        may still come."""
        child = {(p, t): i for i, (p, t) in enumerate(zip(par, tok))}; path, new = [0], []
        while True:
            t = self(ids[path[-1]], z[path[-1]], position + len(new)); new.append(t); i = child.get((path[-1], t))
            if i is None or t in stop or len(new) >= most: return path, new
            path.append(i)


class Tilted(Pick):
    """An option that is NOT the target's own sampling: it trades a small, measured change of the distribution for tokens.

    After a pass the target's probabilities p are known at every node of the draft tree. A word that the tree has gets a bonus of price * gain on its log
    probability before the draw, where gain(w) is 1 + the value of the node for w, or 0 without such a node and for a word that ends the reply, because no token
    follows it. The value of a node is log(sum of p(w) exp(price * gain(w))) / price, from the leaves to the root: about as many tokens as will follow. No token
    gives up more than `price` nats for every token that it brings, and no word becomes more than exp(price * gain) times as likely. At temperature 0 the greatest
    takes the place of the sum: a word may be less likely than the best one by up to price * gain nats.

    For a tree that does not depend on the random numbers of the draw this is the best trade there is: whole outcomes of a round are drawn with probabilities in
    proportion to p * exp(price * tokens). The trees of a reply do depend on them, like those of Pick (foresee), because that is worth 3 to 4% more tokens with any
    price. Then a word gets its bonus mostly when it was close to being drawn anyway, and the probabilities have no simple form.

    price 0: exact. spent: the divergence so far for `total` tokens, in nats, as it would be if the trees were blind (at temperature 0 the log probability given
    up). On 5,877 recorded rounds, drawn again with fresh numbers, the real one was 5 to 30% smaller. That is a mean: where the drafter thinks too much of a
    word, it can be larger."""
    def __init__(self, temperature=0.0, top_p=0.95, seed=0, price=0.2):
        super().__init__(temperature, top_p, seed); self.price, self.spent, self.total = price, 0.0, 0

    def follow(self, tok, par, ids, z, position, most, stop):
        n = len(tok); depth, child, value, draws = [0] * n, [{} for _ in tok], [0.0] * n, [None] * n
        for i in range(1, n): depth[i] = depth[par[i]] + 1; child[par[i]][tok[i]] = i

        def look(i):
            """The words of a node with their log probabilities, exact and changed; sets the node's value."""
            if self.t > 0: words, p = distribution(ids[i], z[i], self.t, self.p); exact = np.log(p)
            else: words, exact = np.asarray(ids[i]), np.asarray(z[i], np.float64) - float(np.max(z[i]))
            changed = exact
            if child[i] and self.price and depth[i] + 1 < most:
                changed = exact + self.price * np.array([1 + value[child[i][w]] if w in child[i] and w not in stop else 0 for w in words.tolist()]); all_ = changed.max()
                if self.t > 0: all_ += math.log(np.exp(changed - all_).sum())
                value[i] = all_ / self.price; changed = changed - all_
            return words, exact, changed

        for i in range(n - 1, -1, -1):                                            # children stand after their parents
            if child[i] and not (i and tok[i] in stop): draws[i] = look(i)
        path, new = [0], []
        while True:
            words, exact, changed = draws[path[-1]] or look(path[-1])
            if self.t > 0: k = int(np.argmax(changed + gumbel(self.seed, position + len(new), words))); self.spent += float((np.exp(changed) * (changed - exact)).sum())
            else: k = int(np.lexsort((words, -changed))[0]); self.spent -= float(exact[k])
            t = int(words[k]); new.append(t); self.total += 1; i = child[path[-1]].get(t)
            if i is None or t in stop or len(new) >= most: return path, new
            path.append(i)


STOP = (200001, 200008)                         # end of text, end of turn


class Cost:
    """What a round costs by the number of positions in its pass, for the size of the draft trees. That depends on the machine and on the length of the context, so
    every round is measured. With AMX 16 positions take a fifth longer than one. Without it four take little longer than one, because the weights have to be fetched
    either way, and from there on every position has its price. So the time is a line with bends at 4 and at 8 positions: least squares over the rounds so far and
    some made-up ones, which stay, so that rounds of one size only cannot lead it astray. Each round counts by its time against that of the rounds just
    before it, because other programs make all sizes slower. The unit is the time of a round without any positions.

    If weights come from the disk, most of the round may be waiting for them. The disk needs its time whatever the threads do meanwhile, so more positions cost
    next to nothing until their work takes as long. The waiting is kept out of the line, and a round waits as much less as it has more to do, most of the time."""
    BENDS = 4, 8                                                                  # below: what a position adds, how much more behind each bend, and what every token of context adds to that
    USUAL = {True: ((0.003, 0.8e-7), (0, 0), (0, 0)), False: ((0.06, 2.5e-7), (0.03, 1e-7), (0.04, 1.5e-7))}
    RATE = {True: 2.3, False: 1.5}                                                # usual tokens in a unit
    BEGIN, KEEP, NEAR = 8, 0.998, 16                                              # weight of each made-up size, and of all rounds so far when there is a new one; rounds that tell the present pace
    HIDDEN, FORGET = 0.9, 0.995                                                   # share of the work that goes on while the disk reads; what a round without waiting leaves of the time that the disk is thought to need

    def __init__(self, amx=True):
        self.usual, self.rate, self.context, self.pace = np.array(self.USUAL[amx]), self.RATE[amx], 0, 0.0; self.products, self.sums = np.zeros((4, 4)), np.zeros(4)
        self.reading = self.streamed = 0.0                                        # how long the disk needs for a round, as far as rounds have had to wait for it; bytes that it reads meanwhile
        made = np.array([self.terms(m) for m in (2, 4, 8, 16)]); self.made = self.BEGIN * made.T @ made

    def terms(self, positions): return np.array([1, positions] + [max(positions - x, 0) for x in self.BENDS], float)

    def line(self, n):
        """Its values: at 0 positions, what a position adds, and what it adds more behind each bend."""
        usual = np.append(1, self.usual @ (1, n)); known = self.products[0] @ usual; scale = self.sums[0] / known if known else 1
        return np.linalg.solve(self.products + self.made, self.sums + scale * (self.made @ usual))

    def streams(self, bytes):
        """From now on a round reads so much from the disk."""
        if bytes != self.streamed: self.reading *= bytes / self.streamed if self.streamed else 0; self.streamed = bytes

    def times(self, n, most):
        """Of rounds with 0, 1 ... `most` positions after n tokens of context. An odd number counts as the next even one: the attention over a long context takes
        the positions in pairs."""
        line = self.line(n); times = np.maximum.accumulate([self.terms(m + m % 2) @ line for m in range(most + 1)])
        return times + np.maximum(self.reading - self.HIDDEN * times, 0)

    def add(self, n, positions, seconds, waited=0.0):
        """A round with so many positions, after n tokens, took so long, and `waited` of that for weights from the disk."""
        if abs(n - self.context) > 1000 + self.context / 4: self.products *= 0.2; self.sums *= 0.2; self.context = n       # there a position costs something else
        x = self.terms(positions); expected = float(x @ self.line(n)); pace = max(seconds - waited, 1e-9) / expected; near = self.NEAR if self.pace else 1; self.pace = self.pace or pace
        pace = min(pace, 1.5 * self.pace)                                         # a round that had to wait for something else
        self.products = self.KEEP * self.products + np.outer(x, x); self.sums = self.KEEP * self.sums + pace / self.pace * expected * x
        self.pace += (pace - self.pace) / self.NEAR
        hidden = self.HIDDEN * expected                                           # of the reading, behind the work
        if waited > 0.02 * seconds: self.reading += (waited / self.pace + hidden - self.reading) / near
        else: self.reading = min(self.reading, hidden) * self.FORGET


class Reach:
    """How many positions of its block the drafter fills. With AMX all 16 take hardly longer than one. Without it each takes a tenth of the time of a position
    of the model, and the best trees are small. Then it goes two levels further than the trees of the last rounds went. The guesses for the first levels
    suffer little from it: trees of 3 to 5 nodes hold 1 to 2% fewer right ones with 6 positions than with 16 (117 places in 40 texts)."""
    def __init__(self, amx=True): self.all, self.deepest = amx, BLOCK - 1

    def positions(self): return BLOCK if self.all else min(BLOCK, self.deepest + 3)

    def add(self, parents):
        """The tree of a round, as the parents of its nodes."""
        level = [0] * len(parents); last = self.positions() - 1
        for i in range(1, len(parents)): level[i] = level[parents[i]] + 1
        now = min(max(level), last); self.deepest = min(max(now + 3 if now == last else now, self.deepest - 1), BLOCK - 1)     # a tree that went to the end might have gone further


def generate(g, prompt, count, width=15, pick=Pick(), stop=STOP, on_round=None, copies=True, on_tokens=None):
    """Tokens after `prompt`. width: nodes of the draft tree per pass, 0 for plain decoding. copies: drafts also from the part of the text that the drafter
    does not see. The output is that of plain decoding: a draft is only kept where the target picks the same token (with Tilted it is another one).
    on_tokens(new tokens) is called when there are some."""
    ids, z = g.prompt(list(prompt), width > 0); start = len(prompt); out = [pick(ids[0], z[0], start)]; echo = Echo(list(prompt) + out) if width and copies else None; spent = 0.0
    if on_tokens: on_tokens(out[:])
    children = g.children if pick.t <= 0 else lambda level, before: g.children(level, before, TOP)    # a draw may lift a word from far down the drafter's list
    while len(out) < count and out[-1] not in stop:
        t0 = time.perf_counter(); tok, par = [out[-1]], [-1]
        if width:
            streamed, waited = g.from_disk(); g.cost.streams(streamed)
            times = g.cost.times(g.n, width + 1); rate = (16 + len(out)) / (16 / g.cost.rate + spent)       # tokens for the time so far, begun with a usual value
            at = start + len(out); draw = None if pick.t <= 0 else lambda level, words, logs: pick.foresee(at + level, words, logs)
            g.look_ahead(g.reach.positions()); g.draft(out[-1])
            a, b, _ = best_first(children, out[-1], width, depth=FAR - 1 - g.n % FAR if g.compact else BLOCK - 1, echo=echo, draw=draw, cost=(rate * times).tolist())
            tok += a; par += [i + 1 for i in b]; spent += times[len(tok)]
        t1 = time.perf_counter(); ids, z = g.forward(tok, par); path, new = pick.follow(tok, par, ids, z, start + len(out), count - len(out), stop); out += new; g.commit(path); t2 = time.perf_counter()
        if width: g.cost.add(g.n, len(tok), t2 - t0, max(g.from_disk()[1] - waited, 0)); g.reach.add(par)
        if echo: echo.extend(new)
        if on_round: on_round(len(path), t1 - t0, t2 - t1)
        if on_tokens: on_tokens(new)
    return out
