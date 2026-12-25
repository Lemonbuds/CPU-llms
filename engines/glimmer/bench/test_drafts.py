"""Tests of the draft trees and of sampling (src/glimmer.py: best_first, Cost, Echo, Pick, Tilted). No model needed.

    python bench/test_drafts.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import glimmer
from glimmer import DOUBT, KEEP, KNOWN, WINDOW, Cost, Echo, Pick, Tilted, best_first, distribution


def drafter(rng):
    """Words as the drafter returns them, children(level, before): random ones, the same whenever the same question is asked."""
    known = {}

    def children(level, before):
        if (level, before) not in known:
            x = 3 * rng.standard_normal(64) / 1.5
            p = np.sort(x - np.log(np.exp(x).sum()))[::-1][:KEEP]
            known[level, before] = rng.choice(200000, KEEP, replace=False).tolist(), p.tolist()
        return known[level, before]
    return children


def nodes_by_hand(children, anchor, depth):
    """All nodes of the first levels with their log probabilities, by going through every path."""
    out, paths = [], [((), 0.0)]
    for level in range(depth):
        paths = [(p + (t,), c + q) for p, c in paths for t, q in zip(*children(level, p[-1] if p else anchor))]
        out += [(c, p) for p, c in paths]
    return sorted(out, reverse=True)


def test_trees(rng, cases=60):
    for case in range(cases):
        children, anchor = drafter(rng), int(rng.integers(0, 200000))
        width = int(rng.integers(1, 40))
        tok, par, p = best_first(children, anchor, width, depth=3)
        want = nodes_by_hand(children, anchor, 3)[:width]
        paths = []
        for i, (t, q) in enumerate(zip(tok, par)):
            assert -1 <= q < i, "a parent stands before its children"
            paths.append((paths[q] if q >= 0 else ()) + (t,))
        assert paths == [path for _, path in want], case
        assert np.allclose(p, [c for c, _ in want], atol=1e-4), case
        if width > 2:                                                             # the same tree, cut where the nodes become too unlikely
            least = float(np.exp((p[width // 2 - 1] + p[width // 2]) / 2))         # between two nodes
            short = best_first(children, anchor, width, depth=3, least=least)
            n = len(short[0])
            assert short[0] == tok[:n] and (n % 2 or n == width), case
            assert n == width or np.exp(p[n]) < least, case
        unseen = Echo(rng.integers(300000, 400000, 100).tolist())                 # too short for places that the drafter does not see
        assert best_first(children, anchor, width, depth=3, echo=unseen)[:2] == (tok, par), case
    print(f"trees: {cases} cases equal to the list of all paths")


def test_sizes(rng, cases=300):
    """With a cost for every size of a pass the tree has the best one, also where larger trees are worse at first and better later."""
    sizes = np.zeros(20, int)
    for case in range(cases):
        children, anchor, width = drafter(rng), int(rng.integers(0, 200000)), int(rng.integers(1, 20))
        tok, par, p = best_first(children, anchor, width, depth=3)
        cost = np.cumsum(rng.exponential(rng.choice([.02, .1, .3]), width + 2) * (rng.random(width + 2) < .5))
        gain = np.append(0, np.cumsum(np.exp(p))) - cost[1:]
        n = int(gain.argmax())
        assert best_first(children, anchor, width, depth=3, cost=cost.tolist()) == (tok[:n], par[:n], p[:n]), case
        sizes[n] += 1
    assert (sizes[:12] > 0).all()
    print(f"sizes: {cases} trees with the best one of all sizes, {sizes[0]} times none")


def test_costs(rng, rounds=500):
    """The time of a round by its positions, learnt while other programs make the machine up to twice as slow and some rounds wait for something."""
    even, worst = np.arange(2, 17, 2), 0
    for amx, places, times in ((True, (1, 16), (280, 335)), (False, (1, 4, 8, 16), (280, 326, 418, 736)), (False, (1, 2, 4, 8, 16), (200, 216, 264, 378, 698)), (False, (1, 16), (380, 1730))):
        true, cost, busy = np.interp(np.arange(17), places, times) / 1000, Cost(amx), 1.0
        for _ in range(rounds):
            busy, m = min(max(busy * rng.lognormal(0, .05), 1), 2), int(min(2 * rng.geometric(.3), 16))
            cost.add(127000, m, true[m] * busy * rng.lognormal(0, .1) * (3 if rng.random() < .03 else 1))
        found = cost.times(127000, 16)
        assert (found[1::2] == found[2::2]).all()
        worst = max(worst, np.abs(found[even] / found[4] / (true[even] / true[4]) - 1).max())
    assert worst < .12, worst
    same, usual = Cost(False), Cost(False).times(127000, 16)                       # rounds of one size say nothing about the others
    for _ in range(rounds): same.add(127000, 2, .2 * rng.lognormal(0, .1))
    found = same.times(127000, 16)
    assert np.allclose(found / found[2], usual / usual[2], rtol=.02)
    times = np.interp(np.arange(17), (1, 4, 8, 16), (160, 220, 370, 680)) / 1000   # and weights from the disk, which take a second and go on for nine tenths of the work: all sizes cost the same nearly
    slow = Cost(False); slow.streams(5e9)
    for _ in range(rounds):
        m = int(min(2 * rng.geometric(.3), 8)); waited = max(rng.lognormal(0, .1) - .9 * times[m], 0); slow.add(127000, m, times[m] * rng.lognormal(0, .1) + waited, waited)
    true, found = times + np.maximum(1 - .9 * times, 0), slow.times(127000, 16)
    assert np.abs(found[even] / found[4] / (true[even] / true[4]) - 1).max() < .08, found[even] / found[4]
    slow.streams(0); found = slow.times(127000, 16)                                # they are in memory again
    assert np.abs(found[even] / found[4] / (times[even] / times[4]) - 1).max() < .12, found[even] / found[4]
    print(f"costs: four machines learnt in {rounds} rounds, at most {100 * worst:.0f}% beside the truth, and one that waits for its disk")


def search_by_hand(text, path, window):
    """What Echo.after has to find: the longest match, of two tokens or more, for the end of text + path that ends before the window, and what followed."""
    s, best, follow = text + list(path), 0, {}
    for i in range(len(text) - window - 1):
        n = 0
        while n < Echo.LONG and i - n >= 0 and text[i - n] == s[-1 - n]:
            n += 1
        if n > best:
            best, follow = n, {}
        if n == best and n:
            follow[text[i + 1]] = follow.get(text[i + 1], 0) + 1
    if best < 2:
        return 0, [], 0
    return best, sorted(follow.items(), key=lambda x: (-x[1], x[0]))[:8], sum(follow.values())


def test_search(rng, cases=60, steps=6):
    window = glimmer.WINDOW
    for case in range(cases):
        glimmer.WINDOW = int(rng.integers(3, 40))
        words = int(rng.integers(2, 12))
        text = rng.integers(0, words, int(rng.integers(30, 400))).tolist()
        if case % 3 == 0:
            text += text[5:60]                                                    # a long repetition
        echo = Echo(text)
        for step in range(steps):
            more = rng.integers(0, words, int(rng.integers(0, 60))).tolist() if step else []
            text = text + more
            echo.extend(more)
            path = tuple(rng.integers(0, words, int(rng.integers(0, 5))).tolist())
            length, follow = echo.after(path)
            best, want, total = search_by_hand(text, path, glimmer.WINDOW)
            assert length == best, (case, step)
            assert not best or [(t, round(share * total)) for t, share in follow] == want, (case, step)
    glimmer.WINDOW = window
    print(f"search in the text: {cases * steps} cases equal to a plain search")


def test_copies(rng):
    """A quotation from the part of the text that the drafter does not see comes first in the tree, whatever the drafter says."""
    text = rng.integers(0, 200000, 6000).tolist()
    echo = Echo(text + text[1000:1040])
    tok, par, _ = best_first(drafter(rng), text[1039], 15, echo=echo)
    path, at = [], -1
    for t in text[1040:1055]:
        child = [i for i, (q, x) in enumerate(zip(par, tok)) if q == at and x == t]
        if not child:
            break
        at = child[0]
        path.append(t)
    assert len(path) >= 10, len(path)
    print(f"copies: {len(path)} of 15 nodes follow the quotation")


def test_short_draft(rng, cases=60, levels=3):
    """A drafter that filled only its first levels: behind them the tree holds copies from the text and nothing else, also where a place has none."""
    text = rng.integers(0, 200000, 6000).tolist()
    echo, deepest, ends = Echo(text + text[1000:1040]), 0, 0
    for case in range(cases):
        words, pick = drafter(rng), Pick(1.0, .95, case)
        tok, par, p = best_first(lambda level, before: words(level, before) if level < levels else ([], []), text[1039], 60, echo=echo,
                                 draw=lambda level, ids, logs: pick.foresee(100 + level, ids, logs))
        level = [0] * len(tok)
        for i, q in enumerate(par):
            level[i] = level[q] + 1 if q >= 0 else 0
            assert level[i] < levels or tok[i] == text[1040 + level[i]], (case, i)
        deepest, ends = max(deepest, *level), ends + sum(x == levels - 1 for x in level) - 1
    assert deepest >= levels and ends > 0
    print(f"short drafts: {cases} trees over {levels} levels of the drafter, copies down to level {deepest + 1}, {ends} places without any word")


def surprise(count, p):
    """How far counts are from their probabilities: the chi-square statistic, as standard deviations from what chance gives."""
    want = count.sum() * p
    free = p.size - 1
    return float((((count - want) ** 2 / want).sum() - free) / (2 * free) ** .5) if free else 0.0


def test_draw(rng, cases=12, places=20000):
    """Pick draws every word with its probability, and neither the draw one place before nor the one with the next seed says anything about it."""
    worst = 0.0
    for case in range(cases):
        ids = np.arange(5000, 5064) if case % 2 else np.sort(rng.choice(202048, 64, replace=False))
        z = np.sort(rng.gumbel(size=64) * 1.5)[::-1]
        temperature, top_p = (1.0, .95) if case % 3 else (.7, .9)
        words, p = distribution(ids, z, temperature, top_p)
        rank = {int(w): i for i, w in enumerate(words)}
        first, second = (np.array([rank[pick(ids, z, at)] for at in range(places)]) for pick in (Pick(temperature, top_p, case), Pick(temperature, top_p, case + 1)))
        often = p > 20 / places
        worst = max(worst, abs(surprise(np.bincount(first, minlength=len(p))[often], p[often] / p[often].sum())))
        share = np.array([p[:1].sum(), p[1:3].sum(), p[3:].sum()])
        share = share[share > 20 / places]
        group = lambda x: np.minimum(np.searchsorted([1, 3], x, side="right"), len(share) - 1)
        for a, b in ((first[:-1], first[1:]), (first, second)):
            pairs = np.zeros((len(share), len(share)))
            np.add.at(pairs, (group(a), group(b)), 1)
            worst = max(worst, abs(surprise(pairs, np.outer(share, share) / share.sum() ** 2)))
    assert worst < 5, worst
    print(f"draws: {cases} distributions with {places} places, at most {worst:.1f} standard deviations from their probabilities")


def test_known_draw(rng, cases=60, levels=15):
    """With a drafter that has the target's scores and trusts them, the first word of its list for the numbers of the draw is the word that is drawn, but for
    the few that the cut at top_p changes. Without the numbers it is only the likeliest word."""
    right, known = {True: 0, False: 0}, glimmer.KNOWN
    glimmer.KNOWN = 1 / DOUBT
    for case in range(cases):
        children, before, pick = drafter(rng), int(rng.integers(0, 200000)), Pick(1.0, .95, case)
        for level in range(levels):
            words, logs = children(level, before)
            drawn = pick(np.array(words), DOUBT * np.array(logs), 100 + level)
            seen = pick.foresee(100 + level, words, logs)
            assert abs(np.exp(seen).sum() - 1) < 1e-9
            right[True] += words[int(np.argmax(seen))] == drawn
            right[False] += words[0] == drawn
            before = drawn
    glimmer.KNOWN = known
    told, blind = right[True] / (cases * levels), right[False] / (cases * levels)
    assert told > .9 and blind < .7, (told, blind)
    print(f"known draws: the first word is the one drawn in {told:.0%} of {cases * levels} places, without the numbers in {blind:.0%}")


def answered(rng, words=12):
    """A small draft tree, and words and logits of a target at each of its nodes."""
    n, tok, par, used = int(rng.integers(3, 9)), [int(rng.integers(100))], [-1], set()
    while len(tok) < n:
        node = int(rng.integers(len(tok))), int(rng.integers(words))
        if node not in used:
            used.add(node)
            par.append(node[0])
            tok.append(node[1])
    z = np.sort(rng.normal(size=(n, words)) * 1.5)[:, ::-1].astype(np.float32)
    return tok, par, np.array([rng.permutation(words) for _ in range(n)], np.int32), z


def outcomes(tok, par, ids, z, temperature, node=0, p=1.0, new=()):
    """Everything that a round can add to the text, with the probability that exact sampling gives it."""
    child = {t: i for i, (q, t) in enumerate(zip(par, tok)) if q == node}
    for t, share in zip(*(x.tolist() for x in distribution(ids[node], z[node], temperature))):
        if t in child:
            yield from outcomes(tok, par, ids, z, temperature, child[t], p * share, new + (t,))
        else:
            yield new + (t,), p * share


def test_price(rng, cases=40, rounds=4000):
    """Tilted with trees that do not know the random numbers, against its definition: whole outcomes with probabilities in proportion to p * exp(price * tokens),
    and the divergence that it reports. With the price 0 it is Pick."""
    worst, stop = 0.0, (200001,)
    for case in range(cases):
        temperature, price = float(rng.choice([1.0, .7])), float(rng.choice([.05, .3, 1.0]))
        round_ = answered(rng)
        exact = dict(outcomes(*round_, temperature))
        assert abs(sum(exact.values()) - 1) < 1e-9
        want = np.array([p * np.exp(price * len(new)) for new, p in exact.items()])
        want /= want.sum()
        count, place, pick = np.zeros(len(exact)), {new: i for i, new in enumerate(exact)}, Tilted(temperature, seed=0, price=price)
        for pick.seed in range(rounds):
            path, new = pick.follow(*round_, 1000, 100, stop)
            assert len(path) == len(new)
            count[place[tuple(new)]] += 1
        often = want > 5 / rounds
        worst = max(worst, abs(surprise(count[often], want[often] / want[often].sum())))
        apart = float((want * np.log(want / np.array(list(exact.values())))).sum())
        assert abs(pick.spent / rounds - apart) < .15 * apart + 2e-3, (case, pick.spent / rounds, apart)
        for heat in (temperature, 0.0):
            same, free = Pick(heat, seed=5), Tilted(heat, seed=5, price=0.0)
            assert all(same.follow(*round_, at, 100, stop) == free.follow(*round_, at, 100, stop) for at in range(200)) and abs(free.spent) < 1e-9
    assert worst < 5, worst
    print(f"price: {cases} trees with {rounds} rounds, at most {worst:.1f} standard deviations from the best trade of tokens against divergence")


def test_price_drafts(rounds=20000, many=2000000):
    """Tilted with trees that are made as generate() makes them, with foresee and the seed of the draw: two words and one node. The same draw is made again here,
    with other random numbers and without the sampler's code. And a word that ends the reply, which gets no bonus."""
    worst, ids, rng = 0.0, [np.array([10, 11])] * 2, np.random.default_rng(7)
    for share, guess, price in ((.5, .5, .2), (.5, .5, 1.0), (.05, .3, 1.0), (.1, .4, 1.0), (.8, .6, .4)):
        z, logs, count, pick = [np.log([share, 1 - share])] * 2, np.log([guess, 1 - guess]), np.zeros(2), Tilted(1.0, top_p=1.0, price=price)
        order = np.argsort(-logs, kind="stable")
        for pick.seed in range(rounds):
            tok, par, _ = best_first(lambda level, before: ((10 + order).tolist(), logs[order].tolist()), 1, 1, depth=1, draw=lambda level, w, q: pick.foresee(100 + level, w, q))
            count[pick.follow([1] + tok, [-1] + [i + 1 for i in par], ids, z, 100, 100, ())[1][0] - 10] += 1
        number = rng.gumbel(size=(many, 2))
        node = np.argmax(logs + KNOWN * number, 1)
        want = np.argmax(z[0] + number + price * (node[:, None] == np.arange(2)), 1).mean()
        want = np.array([1 - want, want])
        worst = max(worst, abs(count[0] - rounds * want[0]) / (rounds * want[0] * want[1]) ** .5)
        assert (count / rounds <= np.exp(price + z[0]) * 1.1).all(), (share, guess, price)           # no word more than exp(price) times as often
        if share == guess: assert abs(count[0] - rounds / 2) < 4.5 * (rounds / 4) ** .5            # two words alike in everything: the bonus changes nothing
    pick, ends = Tilted(1.0, top_p=1.0, price=.5), 0                                 # word 11 ends the reply and stands in the tree
    for pick.seed in range(rounds): ends += pick.follow([1, 11], [-1, 0], ids, [np.log([.5, .5])] * 2, 100, 100, (11,))[1][0] == 11
    assert pick.spent == 0
    worst = max(worst, abs(ends - rounds / 2) / (rounds / 4) ** .5)
    assert worst < 4.5, worst
    print(f"price, with drafts as in a reply: 6 cases with {rounds} rounds, at most {worst:.1f} standard deviations from the same draw made another way")


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    test_trees(rng)
    test_sizes(rng)
    test_costs(rng)
    test_search(rng)
    test_copies(rng)
    test_draw(rng)
    test_known_draw(rng)
    test_price(rng)
    test_price_drafts()
    test_short_draft(rng)
