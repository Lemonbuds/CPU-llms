#!/usr/bin/env python3
"""Realistic English coding and creative-writing tasks to ask after the 127,377-token document (Frankenstein, argparse.py and
statistics.py, Moby Dick). Half of them need the documents. Writes useful.json for ../ask.py; TESTS holds, for every coding task, a test program
that is run against the reply's code (see grade.py).   python tasks.py > useful.json"""
import json
CODE = "\n\nReply with one complete Python 3 file in a single ```python code block (standard library only), then at most three sentences of explanation."
T = []
def add(name, kind, text): T.append(dict(name=name, kind=kind, text=text, answers=None, position=None))

add("cli-parser", "code", "Using the argparse module whose source is in Document 2, write a module with a function build_parser() that returns the ArgumentParser of a "
    "small to-do list tool called `todo`. It has a global flag --db PATH (default 'todo.json') and -v/--verbose that can be repeated and is counted. Three subcommands, stored in "
    "the attribute `command`: `add TEXT` with --priority (an int from 1 to 5, default 3) and --tag that may be given several times (a list, default empty list); "
    "`list` with --all (a flag) and --sort with choices 'priority', 'date' (default 'date'); `done ID [ID ...]` taking one or more ints. "
    "Calling the tool without a subcommand must be an error." + CODE)
add("trimmed-mean", "code", "In the style of the statistics module in Document 2 (same error type, same handling of iterators and of empty data), write a function "
    "trimmed_mean(data, proportion=0.1) that sorts the data, drops int(n * proportion) values from each end and returns the arithmetic mean of the rest as a float. "
    "It must accept any iterable, raise statistics.StatisticsError if data is empty, and raise ValueError if proportion is not in the range 0 <= proportion < 0.5. "
    "Also write winsorized_mean(data, proportion=0.1) that replaces the dropped values by the nearest kept value instead of dropping them." + CODE)
add("ttl-cache", "code", "This task has nothing to do with the documents.\n\nWrite a class TTLCache(capacity, ttl, clock=time.monotonic): a least-recently-used cache whose entries "
    "also expire ttl seconds after they were last set. Methods: get(key, default=None) (returns default for missing or expired keys and counts as a use), set(key, value), "
    "delete(key) returning True if the key was present and not expired, __len__ (number of entries that have not expired) and __contains__. When a set would exceed capacity, "
    "expired entries are removed first and then the least recently used one. get and set must be O(1) on average. The clock argument is a function returning seconds, so tests can pass a fake one." + CODE)
add("log-report", "code", "This task has nothing to do with the documents.\n\nWrite a function summarize(lines) for web server logs. Each line looks like\n"
    "`2026-03-14T09:26:53Z GET /api/users/42 200 123ms`\n(timestamp, method, path, status, duration). Lines that do not match are counted and skipped. Return a dict with: "
    "'requests' (number of valid lines), 'malformed' (number of skipped lines), 'by_status_class' (dict such as {'2xx': 10, '5xx': 1}), 'slowest' (list of the 3 slowest "
    "requests as (path, duration_ms) tuples, slowest first, ties in input order), 'p95_ms' (the 95th percentile of the durations by the nearest-rank method, None if there are no "
    "valid lines), and 'busiest_hour' (the 'YYYY-MM-DDTHH' with most requests, the earliest one on ties, None if there are none). In paths, a segment made only of digits is "
    "replaced by ':id' before anything is reported." + CODE)
add("calculator", "code", "This task has nothing to do with the documents.\n\nWrite a function evaluate(expression: str) -> float that computes arithmetic expressions without using eval, "
    "exec or ast. It supports decimal numbers (such as 3, 2.5, .5), + - * / and ** (right-associative, binding tighter than unary minus on its left, so -2**2 is -4), unary plus and "
    "minus, parentheses, any whitespace, and the functions sqrt(x), abs(x), min(a, b, ...), max(a, b, ...). Division by zero raises ZeroDivisionError; anything malformed "
    "(unbalanced parentheses, unknown names, trailing garbage, empty input) raises ValueError." + CODE)
add("fix-bugs", "code", "This task has nothing to do with the documents.\n\nThe following module is meant to schedule meetings, but it has several bugs. Find and fix all of them and "
    "return the corrected module with the same function names and signatures. Times are minutes from midnight; intervals are half-open [start, end).\n\n```python\n"
    "def merge_busy(intervals):\n    \"\"\"Merge overlapping or touching busy intervals; return them sorted.\"\"\"\n    intervals.sort()\n    merged = []\n    for start, end in intervals:\n"
    "        if merged and start < merged[-1][1]:\n            merged[-1][1] = end\n        else:\n            merged.append([start, end])\n    return merged\n\n\n"
    "def free_slots(busy, day_start, day_end, duration):\n    \"\"\"All free gaps of at least `duration` minutes inside [day_start, day_end).\"\"\"\n    slots = []\n    cursor = day_start\n"
    "    for start, end in merge_busy(busy):\n        if start - cursor > duration:\n            slots.append((cursor, start))\n        cursor = end\n"
    "    if day_end - cursor > duration:\n        slots.append((cursor, day_end))\n    return slots\n\n\n"
    "def first_common_slot(calendars, day_start, day_end, duration):\n    \"\"\"Earliest (start, start + duration) free for everyone, or None.\"\"\"\n    everyone = []\n"
    "    for calendar in calendars:\n        everyone += calendar\n    slots = free_slots(everyone, day_start, day_end, duration)\n    return slots[0] if slots else None\n```\n\n"
    "Requirements the fixed code must meet: merge_busy must not modify its argument and returns a list of (start, end) tuples; busy intervals may lie partly or wholly outside the "
    "day; a gap of exactly `duration` minutes counts as free." + CODE)
add("sqlite-orders", "code", "This task has nothing to do with the documents.\n\nUsing the sqlite3 module, write: create_schema(conn) creating tables customers(id INTEGER PRIMARY KEY, "
    "name TEXT NOT NULL, country TEXT NOT NULL) and orders(id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id), amount_cents INTEGER NOT NULL, "
    "created TEXT NOT NULL) where created is an ISO date 'YYYY-MM-DD'; add_order(conn, customer_id, amount_cents, created) returning the new order id and raising ValueError if the "
    "customer does not exist or the amount is not positive; top_customers(conn, n, since=None) returning a list of (name, total_cents, order_count) for the n customers with the "
    "highest total, counting only orders with created >= since when since is given, highest total first, ties by name ascending, customers without counted orders left out; and "
    "monthly_revenue(conn, country) returning a dict {'YYYY-MM': total_cents} for that country's customers. Use parameterised queries only." + CODE)
add("dependency-order", "code", "This task has nothing to do with the documents.\n\nWrite a function install_order(packages: dict[str, list[str]]) -> list[str]. The dict maps a package "
    "name to the names it depends on. Return an order in which every package comes after all its dependencies; among packages that are ready at the same time the alphabetically "
    "smallest comes first, so the result is unique. A dependency that is not a key of the dict is a package without dependencies of its own and must appear in the result. "
    "If there is a cycle, raise a ValueError whose message contains one cycle written like 'a -> b -> c -> a'. It must handle 100,000 packages in a chain without hitting the recursion limit." + CODE)

add("story-clockmaker", "story", "This task has nothing to do with the documents.\n\nWrite a complete short story of 600 to 800 words about a clockmaker in a small harbour town who is "
    "brought a pocket watch that runs backwards, and discovers whose it was. Give it a title, a clear turn, and an ending that is earned rather than explained.")
add("scene-crossover", "story", "Documents 1 and 4 are two novels. Write a scene of 500 to 700 words in which Victor Frankenstein, during his pursuit across the northern ice, is taken "
    "aboard the Pequod and speaks with Captain Ahab at night on the quarter-deck. Keep each man true to how he thinks and speaks in his own book, and let the reader see what the "
    "two obsessions have in common without either of them saying it outright.")
add("letter-elizabeth", "story", "In the voice and manner of the letters in Document 1, write a letter of 300 to 400 words from Elizabeth to Victor, sent to Ingolstadt during the "
    "months in which he was building the creature and had stopped writing home. She does not know what he is doing. Use details of the family and of Geneva that Document 1 gives.")
add("sonnet-snow", "story", "This task has nothing to do with the documents.\n\nWrite a Shakespearean sonnet (14 lines of iambic pentameter, rhymed abab cdcd efef gg) about the first "
    "snow of the year falling on a city at night. No title, no commentary, only the poem.")
add("dialogue-kitchen", "story", "This task has nothing to do with the documents.\n\nWrite a scene of 400 to 500 words that is almost only dialogue: two adult siblings clear out their "
    "late mother's kitchen and argue about who keeps a chipped blue teapot. Neither says what the argument is really about, but the reader should know by the end.")
add("opening-scifi", "story", "This task has nothing to do with the documents.\n\nWrite the first 500 to 600 words of a science-fiction novel, in the first person, narrated by the "
    "night-shift caretaker of a seed vault on Svalbard on the evening the vault's inventory system reports one seed more than was ever stored. End on a line that makes the reader turn the page.")
if __name__ == "__main__": print(json.dumps(T, ensure_ascii=False, indent=1))
