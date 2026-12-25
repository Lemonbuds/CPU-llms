#!/usr/bin/env python3
"""How fast the whole model writes and reads on this computer, after src/setup.py has put everything into DIR. 30 to 45 minutes on an M1 Max.

  python3 whole_model.py DIR [--set OWNER/NAME] [--document TEXT] [--read 16000] [--count 768] [--only NAME,NAME] [--battery 4] [--take GB] [--minutes 60]

One engine and one conversation after the other: English prose with sampling (temperature 1) and programs with the best token, first with a short context.
Then it reads the beginning of TEXT, a plain text file in UTF-8, and writes behind that. Nothing that the model writes is executed.

--set: the weights that setup.py has fetched with the same option, instead of Meta's 4-bit version.
--only story,program: a shorter run with these replies alone. With a short context there are the programs intervals, roman, fix-report and the prose story, essay,
letter; behind the document, which is read only if one of them is wanted, next-scene (prose), people (questions about it) and program.

DIR/run.json gets every token with the times, DIR/run.md the replies to read; with a set they are called run-NAME. Both are written again after every reply, so an
interrupted run leaves what it has.
On a laptop the run ends by itself when the battery is down to so many percent and not charging, or when macOS reports that memory has run out, and anywhere after
so many --minutes, if they are given.

The engine opens with the memory that is free. On a Mac it goes on to take memory from programs that rest, 1 GB at a time while macOS is calm, up to three quarters
of all memory. --take 3 allows it 3 GB more than are free at the start, and no run at all if that is too little for the model. --take -3 leaves 3 GB of what is free
to programs that may need them while the run goes on; what has no room is then read from the disk in every round. With --hold the weights stay in memory once they
are there, and more of them come even while macOS is short of memory, until it calls that critical. Then the model runs at its full speed beside other programs, but
macOS writes what these have not used for long to the disk, and they are slow when somebody comes back to them. With --fading macOS may take back whole matrices
between two rounds as soon as other programs need memory, without writing anything, and the engine reads them again from the disk (src/fading.h).

If other programs hold much of the memory, look at the end of the lines: how much of the weights every round reads from the disk by now, how long it waited for
them, and what the computer had to bring back from its swap file or unpack meanwhile, for this program or for others.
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
STREAMED = "read from the disk every pass, bytes"                                  # of its plan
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


def watch(run, least, minutes):
    """Ends the process `run` before the computer runs out of battery or memory, or when its time is over. It is a process of its own, which was there before the model
    took its memory."""
    end = time.monotonic() + 60 * minutes if minutes else float("inf")
    looks = 0                                                                      # in a row that found no memory left: the engine has 30 seconds to give some back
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
        looks = looks + 1 if ask("sysctl", "-n", "kern.memorystatus_vm_pressure_level") == CRITICAL else 0
        if looks == 3 and not reason:
            reason = "The computer has no memory left"
        if time.monotonic() > end and not reason:
            reason = f"The {minutes:g} minutes are over"
        if reason:
            print(reason + ": the run ends here.", flush=True)
            os.kill(run, signal.SIGTERM)
            return


def chosen(names):
    """The replies to write, of SHORT and of BEHIND: all of them, or those of a list with commas."""
    names, all_names = [x.strip() for x in names.split(",") if x.strip()] if names else [], [*SHORT, *(x[0] for x in BEHIND)]
    unknown = [x for x in names if x not in all_names]
    if unknown:
        sys.exit(f"There is no reply called {', '.join(unknown)}. There are {', '.join(all_names)}.")
    return [x for x in SHORT if not names or x in names], [(i, x) for i, x in enumerate(BEHIND) if not names or x[0] in names]


class Run:
    def __init__(self, path, engine, tokenizer, count):
        self.path, self.engine, self.tokenizer, self.count = path, engine, tokenizer, count
        self.replies, self.readings, self.start = [], [], time.perf_counter()

    def write(self, name, kind, mode, prompt, seed):
        """One reply. The prompt is read first, except for what the context already has of it."""
        from chat import shown
        from glimmer import STOP, Pick, generate
        engine, rounds, first = self.engine, [], []
        engine.again()
        old, before, faults, waited = engine.n, brought_back(), resource.getrusage(resource.RUSAGE_SELF).ru_majflt, engine.clock(False)[WAITING]
        begin = time.perf_counter()
        tokens = generate(engine, prompt, self.count, pick=Pick(1.0 if mode == "sample" else 0.0, seed=seed),
                          on_round=lambda words, draft, check: rounds.append((words, len(engine.last), round(draft * 1e3, 1), round(check * 1e3, 1), round(engine.plan()[STREAMED] / 1e6))),
                          on_tokens=lambda new: first or first.append(time.perf_counter() - begin))
        seconds = time.perf_counter() - begin
        waited, faults = engine.clock(False)[WAITING] - waited, resource.getrusage(resource.RUSAGE_SELF).ru_majflt - faults
        back, streamed = [after - x for after, x in zip(brought_back(), before)], engine.plan()[STREAMED]
        again = engine.again()
        text = shown(self.tokenizer.decode(tokens, skip_special_tokens=False)).strip()
        seen = len(self.tokenizer.encode(text, add_special_tokens=False).ids)
        self.replies.append(dict(name=name, kind=kind, mode=mode, context=len(prompt), had=old, reading=first[0], seconds=seconds, visible=seen, ended=tokens[-1] in STOP, tokens=tokens, rounds=rounds, text=text,
                                 waited=waited, streamed=streamed, again=again, faults=faults, swapped=back[0], unpacked=back[1], same_bits=engine.same_bits))
        writing, n = seconds - first[0], max(1, len(rounds))
        print(f"{name:12} {kind:6} {mode:6} behind {len(prompt):6} tokens: {len(tokens):4} in {seconds:6.1f} s, {len(tokens) / seconds:5.2f} a second; without the prompt ({first[0]:.1f} s) {(len(tokens) - 1) / max(writing, 1e-9):5.2f}; "
              f"{(len(tokens) - 1) / n:.2f} a round of {1e3 * writing / n:.0f} ms with {sum(r[1] for r in rounds) / n:.1f} positions; {seen} for the reader{'' if tokens[-1] in STOP else ', cut'}; {self.digest(tokens)}; "
              f"{streamed / 1e6:.0f} MB a pass from the disk, waited {1e3 * waited / n:.0f} ms a round{f', {again / 1e6:.0f} MB read again after macOS had taken them' if engine.fading else ''}; {back[0] / 1e6:.0f} MB back from the swap file, {back[1] / 1e6:.0f} MB unpacked, {faults} faults of this program{'' if engine.same_bits else '; older positions rounded more coarsely than in a new context'}", flush=True)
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
        with open(self.path + ".json", "w") as f:
            json.dump(dict(computer=name, seconds=time.perf_counter() - self.start, plan={k: float(v) for k, v in self.engine.plan().items()}, parts={k: float(v) for k, v in self.engine.clock(False).items()},
                           readings=self.readings, replies=self.replies), f)
        with open(self.path + ".md", "w", encoding="utf-8") as f:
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
    parser.add_argument("--set", metavar="OWNER/NAME")
    parser.add_argument("--document")
    parser.add_argument("--read", type=int, default=16000, help="tokens of the document")
    parser.add_argument("--count", type=int, default=768, help="tokens of a reply at most")
    parser.add_argument("--only", metavar="NAME,NAME", help="only these replies")
    parser.add_argument("--battery", type=int, default=4)
    parser.add_argument("--minutes", type=float, default=0, help="the run ends by itself after so many")
    parser.add_argument("--take", type=float, metavar="GB", help="most memory that the engine may take from other programs")
    keep = parser.add_mutually_exclusive_group()
    keep.add_argument("--hold", action="store_true", help="hold the weights in memory: the system puts away what other programs do not use")
    keep.add_argument("--fading", action="store_true", help="macOS may take back weights whenever other programs need memory; they are read again from the disk")
    parser.add_argument("--watch", type=int, help=argparse.SUPPRESS)               # the process to watch: this program has started itself
    a = parser.parse_args()
    if a.watch:
        return watch(a.watch, a.battery, a.minutes)
    short, behind = chosen(a.only)
    if a.only and behind and not a.document:
        sys.exit(f"{behind[0][1][0]} is written behind a document: please name one with --document.")
    directory = os.path.abspath(a.dir)
    model, results = (os.path.join(directory, "set-" + a.set.replace("/", "-")), "run-" + re.split("[/@]", a.set)[1]) if a.set else (os.path.join(directory, "model"), "run")
    if not os.path.exists(os.path.join(model, "index.txt")):
        sys.exit(f"There are no weights in {model}: please run src/setup.py first{' with the same --set' if a.set else ''}.")
    try:
        import numpy, tokenizers
    except ImportError:                                                            # setup.py has put them into a Python of its own
        own = os.path.join(directory, "python", "bin", "python3")
        if not os.path.exists(own) or os.path.realpath(sys.prefix) == os.path.realpath(os.path.join(directory, "python")):
            sys.exit("numpy and tokenizers are missing: please run src/setup.py first.")
        os.execv(own, [own, os.path.abspath(__file__), *sys.argv[1:]])
    sys.path.insert(0, SRC)
    from chat import QUESTION, SYSTEM
    from glimmer import Glimmer, free_memory, later_memory, open_tokenizer
    watcher = subprocess.Popen([sys.executable, os.path.abspath(__file__), directory, "--watch", str(os.getpid()), "--battery", str(a.battery), "--minutes", str(a.minutes)])
    try:
        tokenizer = open_tokenizer(os.path.join(directory, "tokenizer.json"))      # before the engine, which then knows how much memory is left for it
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
        with open(TASKS) as f:
            tasks = json.load(f)
        begin = time.perf_counter()
        later = later_memory() if a.take is None else min(later_memory(), int(free_memory() + 1e9 * a.take))
        engine = Glimmer(os.path.join(directory, "libglimmer.so"), model, 131072, shorter=True, later=later, hold=a.hold, fading=a.fading)
        plan = engine.plan()
        print(f"Loaded in {time.perf_counter() - begin:.0f} s; {plan['weights in memory, bytes'] / 1e9:.2f} GB of weights in memory, {plan['read from the disk every pass, bytes'] / 1e9:.2f} GB read from the disk in every pass; room for {engine.cap} tokens", flush=True)
        engine.clock()
        run = Run(os.path.join(directory, results), engine, tokenizer, a.count)
        for name in short:
            i, task = next((i, t) for i, t in enumerate(tasks) if t["name"] == name)
            run.write(name, "prose" if name in PROSE else "code", "sample" if name in PROSE else "greedy", task["ids"], i)
        if a.document and behind:
            with open(a.document, encoding="utf-8-sig") as f:
                words = encode(f.read(12 * a.read))[:min(a.read, engine.cap - a.count - 1000)]
            start = [200000] + encode(SYSTEM.format(date="2026-12-24", effort=8)) + encode("<|start|>user<|message|>This is the beginning of a book.\n\n") + words
            run.read(start)
            for i, (name, mode, request) in behind:
                run.write(name, dict(program="code", people="about").get(name, "prose"), mode, start + encode("\n\n" + request + "<|eot|><|start|>assistant"), 100 + i)
        run.sums()
    finally:
        watcher.terminate()


if __name__ == "__main__":
    main()
