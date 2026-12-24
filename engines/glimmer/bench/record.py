#!/usr/bin/env python3
"""Replies of the target to many prompts at once, with what a drafter learns from: the states that it reads and the target's 64 best tokens at every place.

  python record.py --lib libglimmer.so --weights DIR --tokenizer tokenizer.json --prompts prompts.jsonl --out DIR
                   [--contexts 32] [--positions 832] [--reply 512] [--greedy-every 4] [--seconds N]

prompts.jsonl: a line {"id": 7, "kind": "creative", "text": "..."} for every prompt; "strength" (of the reasoning, 8) and "temperature" are optional. Without a
temperature the reply is sampled at temperature 1, but for every fourth id (--greedy-every; 0: none), which gets the best token every time. A reply ends when the
model ends it or after --reply tokens. A prompt that leaves no room for so many in --positions is left out.

For the prompt with id 7 OUT gets, once its reply has ended,
  00007.json  id, kind, temperature, n0 (tokens of the prompt), common, tokens (prompt and reply)
  00007.npz   ids, z: the 64 best tokens and their final logits for every token of the reply, [reply tokens, 64]
  00007.f16   the states before layers 2, 14, 26, 38 and 50 for the tokens from `common` to the last but one, float16 [tokens - 1 - common, 5, 6656]
and common.f16 has the states of the first `common` tokens, which all prompts share. That is 67 KB a token. Texts that OUT has already are not made again.

The drafter is not loaded. 32 contexts of 832 positions need 1.5 GB beside the weights."""
import argparse, json, os, sys, tempfile, time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "src")]
from glimmer import STOP, Glimmer, Pick, free_memory
from tasks import SYSTEM

PASS = 96                                                                          # most tokens in a pass


def without_drafter(weights):
    """A directory with links to the files of a weights directory and an index that leaves the drafter out."""
    folder = tempfile.mkdtemp()
    for name in os.listdir(weights):
        if name != "index.txt":
            os.symlink(os.path.realpath(os.path.join(weights, name)), os.path.join(folder, name))
    lines = open(os.path.join(weights, "index.txt")).readlines()
    with open(os.path.join(folder, "index.txt"), "w") as f:
        f.writelines(l for l in lines if l.split()[0] in ("layers", "file") or not l.split()[1].startswith("D"))
    return folder


class Text:
    def __init__(self, prompt, folder, common, seed):
        self.id, self.kind, self.temperature, self.prompt = prompt["id"], prompt["kind"], prompt["temperature"], prompt["ids"]
        self.path, self.common, self.read = folder / f"{self.id:05d}", common, common           # read: tokens that are in the cache
        self.reply, self.ids, self.z, self.pick = [], [], [], Pick(self.temperature, seed=seed)
        self.states = open(f"{self.path}.part", "wb")

    def coming(self, room):
        return self.reply[-1:] or self.prompt[self.read:self.read + room]

    def add(self, count, states):
        states.astype(np.float16).tofile(self.states)
        self.read += count

    def choose(self, ids, z, most):
        """The next token of the reply. True when it is the last one."""
        self.ids.append(ids.copy()), self.z.append(z.astype(np.float16))
        self.reply.append(self.pick(ids, z, len(self.reply)))
        if self.reply[-1] not in STOP and len(self.reply) < most:
            return False
        self.states.close()
        np.savez(f"{self.path}.npz", ids=np.array(self.ids), z=np.array(self.z))
        os.replace(f"{self.path}.part", f"{self.path}.f16")
        with open(f"{self.path}.json", "w") as f:
            json.dump(dict(id=self.id, kind=self.kind, temperature=self.temperature, n0=len(self.prompt), common=self.common, tokens=self.prompt + self.reply), f)
        return True


def prompts(a):
    from tokenizers import Tokenizer
    tokenizer, out = Tokenizer.from_file(a.tokenizer), []; tokenizer = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
    for p in map(json.loads, open(a.prompts)):
        p["ids"] = [200000] + tokenizer.encode(SYSTEM % (p.get("strength", 8), p["text"]), add_special_tokens=False).ids
        p.setdefault("temperature", 0.0 if a.greedy_every and p["id"] % a.greedy_every == 0 else 1.0)
        out.append(p)
    common = len(os.path.commonprefix([p["ids"] for p in out]))
    return out, min(common, min(len(p["ids"]) for p in out) - 1)


def main(a):
    a.out.mkdir(parents=True, exist_ok=True)
    todo, common = prompts(a)
    start = todo[0]["ids"][:common]
    todo = [p for p in todo if len(p["ids"]) + a.reply <= a.positions and not (a.out / f"{p['id']:05d}.json").exists()]
    parts = a.contexts + 1                                                         # the last one keeps the common start
    cap = parts * (a.positions // 32 * 32)
    g = Glimmer(os.path.abspath(a.lib), without_drafter(a.weights), cap, room=free_memory() - (300 << 20), back=cap, compact=0)
    print(len(todo), "prompts, common start", common, g.plan(), flush=True)

    def shared():
        for i in range(0, common, PASS):
            part = start[i:i + PASS]
            g.many([0] * a.contexts + [len(part)], [0] * a.contexts + [i], part, [0] * len(part))
            yield g.features(len(part)).astype(np.float16)

    np.concatenate(list(shared())).tofile(a.out / "common.f16")
    live, tokens, texts, passes = [None] * a.contexts, 0, 0, 0
    begin = shown = time.time()
    while todo or any(live):
        late = a.seconds and time.time() - begin > a.seconds
        if late:
            todo = []
        for s in range(a.contexts):
            if live[s] is None and todo:
                g.copy_part(parts, a.contexts, s, common)
                p = todo.pop(0)
                live[s] = Text(p, a.out, common, seed=p["id"])
        counts, bases, new, need, first = [0] * parts, [0] * parts, [], [], {}
        room = PASS - sum(bool(x and x.reply) for x in live)                       # one place for every reply, the rest for prompts
        for s, x in enumerate(live):
            if x is None:
                continue
            part = x.coming(room)
            if not x.reply:
                room -= len(part)
            counts[s], bases[s], first[s] = len(part), x.read, len(new)
            new += part
            need += [False] * (len(part) - 1) + [x.read + len(part) >= len(x.prompt)] * bool(part)
        ids, z = g.many(counts, bases, new, need)
        states, row, passes = g.features(len(new)), 0, passes + 1
        for s, x in enumerate(live):
            if x is None or not counts[s]:
                continue
            x.add(counts[s], states[first[s]:first[s] + counts[s]])
            if need[first[s] + counts[s] - 1]:
                if x.choose(ids[row], z[row], a.reply):
                    live[s], texts = None, texts + 1
                row, tokens = row + 1, tokens + 1
        if time.time() - shown > 20 or not (todo or any(live)):
            shown = time.time()
            print(f"{shown - begin:6.0f} s, {passes} passes, {tokens} tokens of replies ({tokens / (shown - begin):.1f} a second), {texts} texts, {len(todo)} to come", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("lib", "weights", "tokenizer", "prompts"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--contexts", type=int, default=32)
    ap.add_argument("--positions", type=int, default=832, help="of a context, at most 2,048")
    ap.add_argument("--reply", type=int, default=512, help="most tokens of a reply")
    ap.add_argument("--greedy-every", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=0, help="start no new reply after so long; 0: do all prompts")
    main(ap.parse_args())
