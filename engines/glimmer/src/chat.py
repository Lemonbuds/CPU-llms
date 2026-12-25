#!/usr/bin/env python3
"""Talk to the model in a terminal.

  python chat.py --weights DIR --tokenizer tokenizer.json [--lib ./libglimmer.so] [--context 16384] [--document CONTEXT]
                 [--greedy] [--price 0] [--sample 0] [--effort 8] [--count 4096] [--hold | --fading]

A reply appears while it is written, and after it its length and speed. The model reasons in private before it answers: that part is counted, not shown.
--context: tokens that the talk can have. If memory has no room for so many it gets fewer, down to 32768, before weights have to come from the disk for every word.
--document: the talk is about a long text whose context long/prefill.py has saved; it is loaded in seconds, and --context has to be that of the file (131072).
--price: Tilted sampling, faster and slightly off the model's distribution (glimmer.py); 0 is exact. --effort: the strength of the reasoning, as in the model's card.
--sample 1024: behind 16384 tokens the attention looks at a sample of the older ones, which is faster (sample.h); 0: at all of them.
--hold: the weights stay in memory whatever other programs need. For a computer whose memory is full of open programs: the model keeps its speed, and what the
        programs have not used for long goes to the disk, so that they are slow for a moment when somebody comes back to them.
--fading: the opposite, on a Mac: macOS may take the weights back as soon as another program needs memory, and nothing is written to the disk for it. The next reply
        reads them again, which takes a few seconds. For a model that stays open all day while nobody asks it anything.
/new begins a new conversation, /quit or the end of the input leaves.
"""
import argparse, datetime, os, sys, time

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
SHOWN = " to=user<|message|>", " to=commentary<|message|>"


def shown(text):
    """The part of a reply that is for the user."""
    messages = [m.split("<|message|>", 1)[1].split("<|eom|>")[0].split("<|eot|>")[0] for m in text.split("<|start|>assistant") if m.startswith(SHOWN)]
    return "\n\n".join(messages)


class Screen:
    """Prints what the user may see of a reply, as far as it has come."""

    def __init__(self, tokenizer):
        self.tokenizer, self.tokens, self.printed, self.hidden = tokenizer, [], 0, 0

    def add(self, tokens):
        self.tokens += tokens
        text = shown(self.tokenizer.decode(self.tokens, skip_special_tokens=False)).rstrip("\ufffd")      # without a character of which only a part has come
        if not text:
            self.hidden = len(self.tokens)
        print(text[self.printed:], end="", flush=True)
        self.printed = len(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--lib", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "libglimmer.so"))
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--document")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--price", type=float, default=0.0)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--effort", type=int, default=8)
    parser.add_argument("--count", type=int, default=4096)
    keep = parser.add_mutually_exclusive_group()
    keep.add_argument("--hold", action="store_true")
    keep.add_argument("--fading", action="store_true")
    a = parser.parse_args()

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
    if a.sample and not engine.sample(a.sample):
        print("--sample needs a context of more than 32768 tokens.")
    if a.document:
        engine.load(a.document)
        start = list(engine.tokens)
    else:
        start = [200000] + encode(SYSTEM.format(date=datetime.date.today(), effort=a.effort))
    talk, seed = list(start), time.time_ns() & 0xFFFFFFFF
    print(f"{len(start)} tokens in the context.", "/new begins again, /quit leaves.")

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
        if not text:
            continue
        prompt = talk + encode(QUESTION.format(text=text))
        room = engine.cap - len(prompt) - 32
        if room < 1:
            print("The context is full: /new begins a new conversation.")
            continue
        temperature, seed = 0.0 if a.greedy else 1.0, seed + 1
        pick = Tilted(temperature, seed=seed, price=a.price) if a.price else Pick(temperature, seed=seed)
        screen, begin = Screen(tokenizer), time.perf_counter()
        reply = generate(engine, prompt, min(a.count, room), pick=pick, on_tokens=screen.add)
        seconds = time.perf_counter() - begin
        before, streamed = streamed, engine.plan()["read from the disk every pass, bytes"]
        print(f"\n\n[{len(reply)} tokens, {screen.hidden} of them before the answer, in {seconds:.1f} s: {len(reply) / seconds:.1f} tokens per second; {len(prompt) + len(reply)} in the context]")
        if streamed > before:
            print(f"Other programs need memory. {streamed / 1e9:.1f} GB of the weights are now read from the disk for every word; they come back when there is room.")
        talk = prompt + reply + ([] if reply[-1] in STOP else encode("<|eot|>"))     # a reply that was cut off at --count ends here, too


if __name__ == "__main__":
    main()
