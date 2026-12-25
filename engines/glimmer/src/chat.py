#!/usr/bin/env python3
"""Talk to the model in a terminal.

  python chat.py --weights DIR --tokenizer tokenizer.json [--lib ./libglimmer.so] [--context 16384] [--document CONTEXT]
                 [--greedy] [--price 0] [--sample 1024] [--effort 16] [--quick] [--count 4096] [--hold | --fading]

A reply appears while it is written, and after it its length and speed. The model reasons in private before it answers: that part is counted, not shown.
--context: tokens that the talk can have. If memory has no room for so many it gets fewer, down to 32768, before weights have to come from the disk for every word.
--document: the talk is about a long text whose context long/prefill.py has saved; it is loaded in seconds. Without --context there is room for 8192 tokens more than it has.
--price: Tilted sampling, faster and slightly off the model's distribution (glimmer.py); 0 is exact.
--effort: how long the model reasons: low, medium, high or xhigh as in Meta's template, or their numbers 8, 32, 256 and 512, or another one. A program of 75 lines takes a
        minute with 16 and five with 256. The strength is part of the beginning of a context, so a saved document has its own.
--quick: the model answers at once, without private reasoning. Questions about a text take a fifth of the time and stay right, programs fail their tests more often.
--sample: with room for more than 32768 tokens the attention looks at a sample of the older ones once there are 16384, in 1024 draws. That is faster, and its error is a
        hundredth of what the rounding of the weights costs (sample.h). 0: at all of them.
--hold: the weights stay in memory whatever other programs need. For a computer whose memory is full of open programs: the model keeps its speed, and what the
        programs have not used for long goes to the disk, so that they are slow for a moment when somebody comes back to them.
--fading: the opposite, on a Mac: macOS may take the weights back as soon as another program needs memory, and nothing is written to the disk for it. The next reply
        reads them again, which takes a few seconds. For a model that stays open all day while nobody asks it anything.
/new begins a new conversation, /quick and /think switch the reasoning off and on for the questions after them, /quit or the end of the input leaves. Ctrl-C ends a reply,
twice the program.
"""
import argparse, datetime, os, signal, sys, time

import numpy as np

from glimmer import STOP, Glimmer, Pick, Tilted, generate, later_memory, open_tokenizer

SYSTEM = """<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: {date}.

Reasoning strength: {effort}.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|>"""
QUESTION = "<|start|>user<|message|>{text}<|eot|><|start|>assistant"
EFFORT = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}                       # Meta's template of a conversation has these numbers
AT_ONCE = " to=user<|message|>"                                                    # how the answer in a reply begins
SHOWN = AT_ONCE, " to=commentary<|message|>"


def strength(word):
    return EFFORT.get(word) or int(word)


def shown(text):
    """The part of a reply that is for the user."""
    messages = [m.split("<|message|>", 1)[1].split("<|eom|>")[0].split("<|eot|>")[0] for m in text.split("<|start|>assistant") if m.startswith(SHOWN)]
    return "\n\n".join(messages)


class Stopped(Exception):
    """The user has seen enough of a reply."""


class Screen:
    """Prints what the user may see of a reply, as far as it has come."""

    def __init__(self, tokenizer, begun):
        self.tokenizer, self.tokens, self.printed, self.hidden = tokenizer, list(begun), 0, 0      # begun: what the prompt already has of the reply
        self.terminal, self.stopped = sys.stdout.isatty(), False

    def stop(self, *_):
        """Ctrl-C. It can come in the middle of a pass, so the reply goes on to the end of the pass; a second one ends the program."""
        if self.stopped:
            raise KeyboardInterrupt
        self.stopped = True

    def add(self, tokens):
        self.tokens += tokens
        text = shown(self.tokenizer.decode(self.tokens, skip_special_tokens=False)).rstrip("\ufffd")      # without a character of which only a part has come
        if not text:
            self.hidden += len(tokens)
        if self.terminal and not self.printed:
            print("\r\033[K" if text else f"\r[reasoning, {self.hidden} tokens]", end="", flush=True)      # so that the wait before the answer does not look like a program that hangs
        print(text[self.printed:], end="", flush=True)
        self.printed = len(text)
        if self.stopped:
            raise Stopped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--lib", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "libglimmer.so"))
    parser.add_argument("--context", type=int)
    parser.add_argument("--document")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--price", type=float, default=0.0)
    parser.add_argument("--sample", type=int, default=1024)
    parser.add_argument("--effort", type=strength, default=16)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--count", type=int, default=4096)
    keep = parser.add_mutually_exclusive_group()
    keep.add_argument("--hold", action="store_true")
    keep.add_argument("--fading", action="store_true")
    a = parser.parse_args()
    document = len(np.load(os.path.join(a.document, "tokens.npy"), mmap_mode="r")) if a.document else 0
    if a.context is None:
        a.context = max(16384, (document // 2048 + 5) * 2048)
    if a.context <= document:
        parser.error(f"the document has {document} tokens: --context has to be larger")

    tokenizer = open_tokenizer(a.tokenizer)                                         # before the engine, which then knows how much memory is left for it
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    engine = Glimmer(a.lib, a.weights, a.context, back=0 if a.document else 2048, shorter=not a.document, hold=a.hold, fading=a.fading)
    streamed = engine.plan()["read from the disk every pass, bytes"]
    if streamed and later_memory():
        print(f"{streamed / 1e9:.1f} GB of the weights are read from the disk for every word at first. They come to memory step by step, as far as other programs leave room.")
    elif streamed:
        print(f"Memory has no room for {streamed / 1e9:.1f} GB of the weights. They are read from the disk again and again, which is slow: closing other programs before the start helps.")
    elif engine.cap < a.context:
        print(f"Memory has room for a conversation of {engine.cap} tokens. With other programs closed before the start it can be longer.")
    if a.sample:
        engine.sample(a.sample)
    if a.document:
        engine.load(a.document)
        start = list(engine.tokens)
    else:
        start = [200000] + encode(SYSTEM.format(date=datetime.date.today(), effort=a.effort))
    talk, seed, quick = list(start), time.time_ns() & 0xFFFFFFFF, a.quick
    print(f"{len(start)} tokens in the context.", "/new begins again, /quick answers without reasoning first, /think with it, /quit leaves. Ctrl-C ends a reply.")

    while True:
        try:
            text = input("\n> ").strip()
        except EOFError:
            break
        if text == "/quit":
            break
        if text == "/new":
            talk = list(start)
            if a.document:
                engine.load(a.document, ring_only=True)
            continue
        if text in ("/quick", "/think"):
            quick = text == "/quick"
            continue
        if not text:
            continue
        begun = encode(AT_ONCE) if quick else []
        prompt = talk + encode(QUESTION.format(text=text)) + begun
        room = engine.cap - len(prompt) - 32
        if room < 1:
            print("The context is full: /new begins a new conversation.")
            continue
        temperature, seed = 0.0 if a.greedy else 1.0, seed + 1
        pick = Tilted(temperature, seed=seed, price=a.price) if a.price else Pick(temperature, seed=seed)
        screen, begin = Screen(tokenizer, begun), time.perf_counter()
        signal.signal(signal.SIGINT, screen.stop)
        try:
            reply = generate(engine, prompt, min(a.count, room), pick=pick, on_tokens=screen.add)
        except Stopped:
            reply = screen.tokens[len(begun):]
        signal.signal(signal.SIGINT, signal.default_int_handler)
        seconds = time.perf_counter() - begin
        before, streamed = streamed, engine.plan()["read from the disk every pass, bytes"]
        print(f"\n\n[{len(reply)} tokens, {screen.hidden} of them before the answer, in {seconds:.1f} s: {len(reply) / seconds:.1f} tokens per second; {len(prompt) + len(reply)} in the context]")
        if streamed > before:
            print(f"Other programs need memory. {streamed / 1e9:.1f} GB of the weights are now read from the disk for every word; they come back when there is room.")
        talk = prompt + reply + ([] if reply[-1] in STOP else encode("<|eot|>"))     # a reply that was cut off at --count ends here, too


if __name__ == "__main__":
    main()
