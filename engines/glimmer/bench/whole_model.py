#!/usr/bin/env python3
"""How fast the whole model writes and reads on this computer, after src/setup.py has put everything into DIR. 30 to 45 minutes on an M1 Max.

  python3 whole_model.py DIR [--document TEXT] [--read 16000] [--count 768] [--battery 4]

One engine and one conversation after the other: English prose with sampling (temperature 1) and programs with the best token, first with a short context.
Then it reads the beginning of TEXT, a plain text file in UTF-8, and writes behind that. Nothing that the model writes is executed.

DIR/run.json gets every token with the times, DIR/run.md the replies to read. Both are written again after every reply, so an interrupted run leaves what it has.
On a laptop the run ends by itself when the battery is down to so many percent and not charging, or when macOS reports that memory has run out.

If other programs hold much of the memory, look at the end of the lines: how long a round waited for weights from the disk, and what the computer had to bring
back from its swap file or unpack meanwhile, for this program or for others.
"""
import argparse, hashlib, json, os, platform, re, resource, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, TASKS = os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "results", "tasks.json")
SHORT = ("intervals", "story", "roman", "essay", "fix-report", "letter")          # of tasks.json: programs and prose in turn
PROSE = ("story", "essay", "letter")
BEHIND = (("next-scene", "sample", "Write the scene that could come next, in about 300 words and in the style of the text."),
          ("people", "greedy", "Who are the people in this part of the text? Write one line about each."),
          ("program", "greedy", "Write a Python function word_counts(text) that returns the ten most frequent words of a text like this one with their counts, without punctuation and in lower case."))
WAITING = "waiting for the disk (part of barrier)"                                  # of the engine's clock
CRITICAL = "4"                                                                     # macOS: there is no memory left to give


def ask(*command):
    """What a program prints, or nothing if there is no such program."""
    try:
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def brought_back():
    """Bytes that macOS has read back from the swap file and has unpacked in memory since it was started."""
    text = ask("vm_stat")
    number = lambda name: int((re.search(name + r"\D+(\d+)", text) or [0, 0])[1])
    return [number("page size of") * number(name) for name in ("Swapins", "Decompressions")]


def watch(run, least):
    """Ends the process `run` before the computer runs out of battery or memory. It is a process of its own, which was there before the model took its memory."""
    while True:
        time.sleep(10)
        try:
            os.kill(run, 0)
        except OSError:
            return
        power = ask("pmset", "-g", "batt")
        level = re.search(r"(\d+)%", power)
        reason = ""
        if level and int(level[1]) <= least and "; charging" not in power:
            reason = f"The battery is at {level[1]}% and not charging"
        elif ask("sysctl", "-n", "kern.memorystatus_vm_pressure_level") == CRITICAL:
            reason = "The computer has no memory left"
        if reason:
            print(reason + ": the run ends here.", flush=True)
            os.kill(run, signal.SIGTERM)
            return


class Run:
    def __init__(self, directory, engine, tokenizer, count):
        self.directory, self.engine, self.tokenizer, self.count = directory, engine, tokenizer, count
        self.replies, self.readings, self.start = [], [], time.perf_counter()

    def write(self, name, kind, mode, prompt, seed):
        """One reply. The prompt is read first, except for what the context already has of it."""
        from chat import shown
        from glimmer import STOP, Pick, generate
        engine, rounds, first = self.engine, [], []
        old, before, faults, waited = engine.n, brought_back(), resource.getrusage(resource.RUSAGE_SELF).ru_majflt, engine.clock(False)[WAITING]
        begin = time.perf_counter()
        tokens = generate(engine, prompt, self.count, pick=Pick(1.0 if mode == "sample" else 0.0, seed=seed),
                          on_round=lambda words, draft, check: rounds.append((words, len(engine.last), round(draft * 1e3, 1), round(check * 1e3, 1))),
                          on_tokens=lambda new: first or first.append(time.perf_counter() - begin))
        seconds = time.perf_counter() - begin
        waited, faults = engine.clock(False)[WAITING] - waited, resource.getrusage(resource.RUSAGE_SELF).ru_majflt - faults
        back = [after - x for after, x in zip(brought_back(), before)]
        text = shown(self.tokenizer.decode(tokens, skip_special_tokens=False)).strip()
        seen = len(self.tokenizer.encode(text, add_special_tokens=False).ids)
        self.replies.append(dict(name=name, kind=kind, mode=mode, context=len(prompt), had=old, reading=first[0], seconds=seconds, visible=seen, ended=tokens[-1] in STOP, tokens=tokens, rounds=rounds, text=text,
                                 waited=waited, faults=faults, swapped=back[0], unpacked=back[1]))
        writing, n = seconds - first[0], max(1, len(rounds))
        print(f"{name:12} {kind:6} {mode:6} behind {len(prompt):6} tokens: {len(tokens):4} in {seconds:6.1f} s, {len(tokens) / seconds:5.2f} a second; without the prompt ({first[0]:.1f} s) {(len(tokens) - 1) / max(writing, 1e-9):5.2f}; "
              f"{(len(tokens) - 1) / n:.2f} a round of {1e3 * writing / n:.0f} ms with {sum(r[1] for r in rounds) / n:.1f} positions; {seen} for the reader{'' if tokens[-1] in STOP else ', cut'}; {self.digest(tokens)}; "
              f"waited {1e3 * waited / n:.0f} ms a round for the disk; {back[0] / 1e6:.0f} MB back from the swap file, {back[1] / 1e6:.0f} MB unpacked, {faults} faults of this program", flush=True)
        self.save()

    def read(self, prompt):
        """Reads a long prompt without its end, which write() reads."""
        engine, state = self.engine, dict(n=0, time=time.perf_counter())
        begin = state["time"]
        engine.rewind(0)

        def on_pass(n):
            now = time.perf_counter()
            if n - state["n"] >= 2000 or n == len(prompt):
                print(f"   read {n:6} tokens, the last {n - state['n']} at {(n - state['n']) / (now - state['time']):.1f} a second", flush=True)
                state.update(n=n, time=now)

        engine.prefill(prompt, on_pass=on_pass)
        seconds = time.perf_counter() - begin
        self.readings.append(dict(tokens=len(prompt), seconds=seconds))
        print(f"{len(prompt)} tokens read in {seconds:.0f} s, {len(prompt) / seconds:.1f} a second", flush=True)
        self.save()

    @staticmethod
    def digest(tokens):
        """The same letters on another computer mean the same reply, word for word."""
        return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:12]

    def save(self):
        name = ask("sysctl", "-n", "machdep.cpu.brand_string") or platform.machine()
        with open(os.path.join(self.directory, "run.json"), "w") as f:
            json.dump(dict(computer=name, seconds=time.perf_counter() - self.start, plan={k: float(v) for k, v in self.engine.plan().items()}, parts={k: float(v) for k, v in self.engine.clock(False).items()},
                           readings=self.readings, replies=self.replies), f)
        with open(os.path.join(self.directory, "run.md"), "w", encoding="utf-8") as f:
            for r in self.replies:
                f.write(f"# {r['name']} ({r['mode']}, behind {r['context']} tokens, {len(r['tokens']) / r['seconds']:.2f} tokens a second{'' if r['ended'] else ', cut at the limit'})\n\n{r['text']}\n\n")

    def sums(self):
        print()
        for behind in sorted({r["context"] > 4096 for r in self.replies}):
            for kind in ("prose", "code", "about"):
                some = [r for r in self.replies if r["kind"] == kind and (r["context"] > 4096) == behind]
                if some:
                    tokens, seconds, seen = (sum(f(r) for r in some) for f in (lambda r: len(r["tokens"]), lambda r: r["seconds"], lambda r: r["visible"]))
                    print(f"{kind:6} {'behind the document' if behind else 'short context':20} {tokens:5} tokens in {seconds:5.0f} s: {tokens / seconds:5.2f} a second, {seen / seconds:5.2f} of them for the reader")
        parts = self.engine.clock(False)
        whole = sum(v for k, v in parts.items() if not k.startswith("waiting"))
        print("Where the time went:", ", ".join(f"{k} {100 * v / whole:.0f}%" for k, v in parts.items() if v > 0.005 * whole))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir")
    parser.add_argument("--document")
    parser.add_argument("--read", type=int, default=16000, help="tokens of the document")
    parser.add_argument("--count", type=int, default=768, help="tokens of a reply at most")
    parser.add_argument("--battery", type=int, default=4)
    parser.add_argument("--watch", type=int, help=argparse.SUPPRESS)               # the process to watch: this program has started itself
    a = parser.parse_args()
    if a.watch:
        return watch(a.watch, a.battery)
    directory = os.path.abspath(a.dir)
    try:
        import numpy, tokenizers
    except ImportError:                                                            # setup.py has put them into a Python of its own
        own = os.path.join(directory, "python", "bin", "python3")
        if not os.path.exists(own) or os.path.realpath(sys.prefix) == os.path.realpath(os.path.join(directory, "python")):
            sys.exit("numpy and tokenizers are missing: please run src/setup.py first.")
        os.execv(own, [own, os.path.abspath(__file__), *sys.argv[1:]])
    sys.path.insert(0, SRC)
    from chat import QUESTION, SYSTEM
    from glimmer import Glimmer
    watcher = subprocess.Popen([sys.executable, os.path.abspath(__file__), directory, "--watch", str(os.getpid()), "--battery", str(a.battery)])
    try:
        tokenizer = tokenizers.Tokenizer.from_file(os.path.join(directory, "tokenizer.json")); tokenizer = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer      # before the engine, which then knows how much memory is left for it
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
        with open(TASKS) as f:
            tasks = json.load(f)
        begin = time.perf_counter()
        engine = Glimmer(os.path.join(directory, "libglimmer.so"), os.path.join(directory, "model"), 131072, shorter=True)
        plan = engine.plan()
        print(f"Loaded in {time.perf_counter() - begin:.0f} s; {plan['weights in memory, bytes'] / 1e9:.2f} GB of weights in memory, {plan['read from the disk every pass, bytes'] / 1e9:.2f} GB read from the disk in every pass; room for {engine.cap} tokens", flush=True)
        engine.clock()
        run = Run(directory, engine, tokenizer, a.count)
        for name in SHORT:
            i, task = next((i, t) for i, t in enumerate(tasks) if t["name"] == name)
            run.write(name, "prose" if name in PROSE else "code", "sample" if name in PROSE else "greedy", task["ids"], i)
        if a.document:
            with open(a.document, encoding="utf-8-sig") as f:
                words = encode(f.read(12 * a.read))[:min(a.read, engine.cap - a.count - 1000)]
            start = [200000] + encode(SYSTEM.format(date="2026-12-24", effort=8)) + encode("<|start|>user<|message|>This is the beginning of a book.\n\n") + words
            run.read(start)
            for i, (name, mode, request) in enumerate(BEHIND):
                run.write(name, dict(program="code", people="about").get(name, "prose"), mode, start + encode("\n\n" + request + "<|eot|><|start|>assistant"), 100 + i)
        run.sums()
    finally:
        watcher.terminate()


if __name__ == "__main__":
    main()
