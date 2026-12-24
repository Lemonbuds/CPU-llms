"""How good the guesses of Bonsai's head are (../bonsai/next.h), by texts that the model has written before, and how fast the engine would be with them: for
choosing the numbers of Pace (bonsai.cpp) without the noise of the clock.

usage: python drafts.py MODEL_DIRECTORY LIBRARY TOKENIZER.json OUT.npz TEXTS.json [TEXTS.json ...] [--most TOKENS] [--only NAME,NAME ...] [--tasks TASKS]    records
   or: python drafts.py OUT.npz [OUT.npz ...] [--cost ASK BASE NODE]    what the guesses are worth

TEXTS.json: what prompts.py (always the likeliest word) or ../long/tasks.py (drawn, without a document) wrote. TASKS: the directory with useful.json, for the
latter. cost: the ms of a guess, of a pass and of each of its positions."""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); LEVELS = 15
KNOWN, SHARP = (.9, .7, .6) + (.5,) * 12, (1,) + (.9,) * 14                         # those of Pace


def numbers(seed, place, words):
    """The random numbers of draw.h (Dice) for words at places; both arrays of one shape."""
    full, W = (1 << 64) - 1, np.uint32
    def mix(x): x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & full; x = (x ^ x >> 27) * 0x94D049BB133111EB & full; return x ^ x >> 31
    s = mix(int(seed)); d = {p: mix((s + (int(p) + 1) * 0x9E3779B97F4A7C15) & full) for p in np.unique(place)}; a = np.vectorize(lambda p: d[p] & 0xFFFFFFFF, otypes=[W])(place); b = np.vectorize(lambda p: d[p] >> 32, otypes=[W])(place)
    turn = lambda x, k, m: (x ^ x >> W(k)) * W(m); x = (words.astype(W) + a) * W(0x9E3779B1); x = turn(x, 15, 0x85EBCA77) + b; x = turn(x, 13, 0xC2B2AE3D); x = turn(x, 16, 0x27D4EB2F); x ^= x >> W(15)
    v = np.minimum((x.astype(np.float64) + .5) / 2 ** 32, 1 - 2. ** -24); return -np.log(-np.log1p(-v))


def choose(words, scores, dice, heat, top_p=.95, top_k=20, known=KNOWN, sharp=SHARP):
    """The word that each list gives, and how likely it is right. Words that the model probably cannot draw, because of top_p and top_k, count less."""
    share = 1 - .4 * (1 - top_p)
    s = scores / heat if heat else scores.copy()
    if heat:
        p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True); o = np.argsort(-p, -1); c = np.take_along_axis(p, o, -1).cumsum(-1); keep = np.empty_like(p, bool); np.put_along_axis(keep, o, (np.concatenate([np.zeros_like(c[..., :1]), c[..., :-1]], -1) < share) & (np.arange(c.shape[-1]) < top_k), -1); s = np.where(keep, s, s - 2)
        s = s + dice * np.asarray(known)[None, :s.shape[1], None]
    s = s * (np.asarray(sharp) * (min(1, .8 * heat) if heat else 1))[None, :s.shape[1], None]; p = np.exp(s - s.max(-1, keepdims=True)); best = s.argmax(-1); return np.take_along_axis(words, best[..., None], -1)[..., 0], 1 / p.sum(-1)


def simulate(right, odds, ask, base, node):
    """What a text takes with the rule of the engine (plan): tokens a second, what a pass keeps, its positions, and how often the head is asked. odds [n][levels]: of each guess alone."""
    at = words = passes = places = asked = 0; time = 0.; usual = np.full(odds.shape[1], .75)
    while at < len(right):
        speed = (words + 10) / (time + 1000); least = node * speed; path = 1; n = 1
        while n <= odds.shape[1] and path * usual[n - 1] > least + ask * speed:
            p = odds[at, n - 1]; asked += 1; time += ask; usual[n - 1] += .05 * (p - usual[n - 1]); path *= p
            if path < least: break
            n += 1
        kept = min(n, 1 + right[at]); at += kept; words += kept; passes += 1; places += n; time += base + node * n
    return words / time * 1000, words / passes, places / passes, asked / passes


class Record:
    def __init__(self, path): d = np.load(path); self.top_p = np.full(len(d["name"]), .95); self.__dict__.update({k: d[k] for k in d.files}); self.name, self.heat = self.name.astype(str), self.heat.astype(float)
    def chains(self, **how):
        """right [n]: how many guesses of each chain come true; odds [n][LEVELS]: of each guess, if those before it are right."""
        right, odds = np.empty(len(self.name), int), np.empty(self.true.shape)
        for heat, top_p in {*zip(self.heat, self.top_p)}: k = (self.heat == heat) & (self.top_p == top_p); w, p = choose(self.words[k], self.scores[k], self.dice[k], heat, top_p, **how); right[k] = np.append(w == self.true[k], np.zeros((k.sum(), 1), bool), 1).argmin(1); odds[k] = p
        return right, odds
    def speed(self, right, odds, cost, kind=""):
        """All texts of a kind: tokens a second, kept, positions, guesses."""
        t = np.array([[*simulate(right[k], odds[k], *cost), k.sum()] for k in (self.name == x for x in dict.fromkeys(self.name) if x.startswith(kind))]); n = t[:, 4]; passes = n / t[:, 1]; return n.sum() / (n / t[:, 0]).sum(), n.sum() / passes.sum(), (t[:, 2] * passes).sum() / passes.sum(), (t[:, 3] * passes).sum() / passes.sum()


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--most", type=int, default=1 << 30); p.add_argument("--only"); p.add_argument("--tasks"); p.add_argument("--cost", type=float, nargs=3, default=(6, 100, 11.5)); a = p.parse_args()
    if not a.files[0].endswith(".npz"):
        import engines; model, library, tokenizer, out, *texts = a.files; m = engines.load("bonsai", model, library, 16384, tokenizer); rows = {k: [] for k in ("words", "scores", "dice", "true", "name", "heat", "top_p")}
        for path in texts:
            for x in json.load(open(path)):
                if a.only and x.get("name", x.get("id")) not in a.only.split(","): continue
                if "ids" in x: kind, name, ids, words, seed, draw = "greedy", x["id"], x["ids"], x["words"], 0, dict(temperature=0, top_p=1)
                else:
                    t = next(t for t in json.load(open(a.tasks + "/useful.json")) if t["name"] == x["name"]); kind, name, seed, draw = x["kind"], x["name"], x["seed"], x["draw"]
                    ids = m.prompt(t["text"].replace("This task has nothing to do with the documents.\n\n", "").replace(" whose source is in Document 3", "").replace(" in Document 3", "")); words = list(m.words.encode(x["text"]).ids); print(name, len(ids), x["prompt"], len(words), x["tokens"], flush=True)
                words = words[:a.most]; all = np.array(ids + words); start = len(ids) - 1; m.cut()
                for i in range(0, start, m.most): m.step(all[i:min(i + m.most, start)], 0)
                w, s = m.judge(all[start:]); k = np.arange(len(words) - LEVELS); next_ = start + 1 + k[:, None] + np.arange(LEVELS)
                for key, v in (("words", w[k]), ("scores", s[k]), ("dice", numbers(seed, np.repeat(next_[..., None], 32, -1), w[k]).astype(np.float32)), ("true", all[next_]), ("name", [f"{kind}/{name}"] * len(k)), ("heat", [draw["temperature"]] * len(k)), ("top_p", [draw["top_p"]] * len(k))): rows[key].append(np.asarray(v))
        np.savez(out, **{k: np.concatenate(v) for k, v in rows.items()}); a.files = [out]
    for f in a.files:
        d = Record(f); right, odds = d.chains()
        for kind in ("", *dict.fromkeys(x.split("/")[0] for x in d.name)):
            k = np.char.startswith(d.name, kind); s = d.speed(right, odds, a.cost, kind); print(f"{f} {kind or 'all'}: {k.sum()} places, the first word right {np.mean(right[k] > 0):.3f} (said {odds[k, 0].mean():.3f}), {right[k].mean():.3f} of {LEVELS} in a row (said {np.cumprod(odds[k], 1).sum(1).mean():.3f}) | {s[0]:.2f} tokens/s, a pass keeps {s[1]:.3f} of {s[2]:.2f} positions, for {s[3]:.2f} guesses")
    os._exit(0)
