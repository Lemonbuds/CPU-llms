"""How much of what the model wrote is thinking, and which replies were cut at the length limit.

    python bench/reply_parts.py RUN.json ...

RUN.json comes from run_tasks.py or from the runs in results/. The speeds of those runs count every token. Here they are split into the last message of a reply,
which is what a reader sees, and everything before it, and into replies that ended by themselves and replies that were cut.
"""
import json
import sys

MESSAGE = 200023                     # <|message|>, the start of the text of a message
STOPS = (200001, 200008)             # the tokens that end a reply


def visible(tokens):
    """The number of tokens in the last message."""
    starts = [i for i, token in enumerate(tokens) if token == MESSAGE]
    return len(tokens) - starts[-1] - 1 if starts else 0


def show(name, runs):
    if not runs:
        return
    written = sum(len(r["tokens"]) for r in runs)
    seen = sum(visible(r["tokens"]) for r in runs)
    seconds = sum(r["end"] - r["start"] for r in runs)
    print(f"  {name:20} {len(runs):3} replies, {written:6} tokens in {seconds:6.0f} s: {written / seconds:5.2f} a second; "
          f"thinking {100 * (1 - seen / written):2.0f}%, visible {seen / seconds:5.2f} a second")


for path in sys.argv[1:]:
    with open(path) as f:
        runs = json.load(f)["runs"]
    print(path)
    show("all", runs)
    show("ended by themselves", [r for r in runs if r["tokens"][-1] in STOPS])
    show("cut at the limit", [r for r in runs if r["tokens"][-1] not in STOPS])
