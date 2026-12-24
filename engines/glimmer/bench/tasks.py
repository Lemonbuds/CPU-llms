#!/usr/bin/env python3
"""The tasks of the long run: 37 conversations of nine kinds (the published runs had three more, in a second language), half of them with an answer that a program can check.

  python tasks.py --tokenizer tokenizer.json --gsm8k test.jsonl --out tasks.json

Writes the rendered prompts with their token ids. The arithmetic problems are the first ten of the GSM8K test set whose index is a
multiple of 97; everything else is written for this test. check(task, reply) says whether a reply is right (None: nothing to check).
"""
import argparse, json, os, re, resource, subprocess, sys, tempfile

SYSTEM = """<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2026-12-22.

Reasoning strength: %d.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>%s<|eot|><|start|>assistant"""

CODE = [
 ("intervals", "Write a Python function merge_intervals(items) that takes a list of [start, end] pairs in any order and returns the merged list, sorted by start. Touching intervals such as [1, 2] and [2, 3] are merged. Do not change the input. Reply with one Python code block.",
  "assert merge_intervals([[5,7],[1,2],[2,3],[6,9]])==[[1,3],[5,9]]\nx=[[3,4],[1,2]]\nmerge_intervals(x)\nassert x==[[3,4],[1,2]]\nassert merge_intervals([])==[]\nassert [list(a) for a in merge_intervals([[1,10],[2,3]])]==[[1,10]]"),
 ("roman", "Write two Python functions, to_roman(n) for 1 <= n <= 3999 and from_roman(s), which convert between integers and Roman numerals. from_roman must raise ValueError for a string that is not a canonical numeral, such as 'IIII' or 'VX'. Reply with one Python code block.",
  "for n in range(1,4000): assert from_roman(to_roman(n))==n\nassert to_roman(1994)=='MCMXCIV'\nfor s in ('IIII','VX','IC','','ABC'):\n    try: from_roman(s)\n    except ValueError: pass\n    else: raise AssertionError(s)"),
 ("distance", "Write a Python function edit_script(a, b) that returns (distance, operations) for the Levenshtein distance between two strings. operations is a list of tuples ('keep', c), ('delete', c), ('insert', c) or ('replace', c, d) that turns a into b from left to right, with as many non-keep entries as the distance. Reply with one Python code block.",
  "def run(ops):\n    a=''.join(o[1] for o in ops if o[0]!='insert'); b=''.join(o[2] if o[0]=='replace' else o[1] for o in ops if o[0]!='delete'); return a,b\nfor a,b,d in (('kitten','sitting',3),('','abc',3),('abc','',3),('flaw','lawn',2),('same','same',0),('intention','execution',5)):\n    k,o=edit_script(a,b); assert k==d and run(o)==(a,b) and sum(x[0]!='keep' for x in o)==d"),
 ("order", "Write a Python function topological_order(edges) where edges maps each node to the list of nodes that must come after it. Return a list with every node that appears anywhere, in an order that respects all edges, and raise ValueError if there is a cycle. Reply with one Python code block.",
  "e={'a':['b','c'],'b':['d'],'c':['d'],'e':[]}\no=topological_order(e); assert sorted(o)==['a','b','c','d','e'] and all(o.index(k)<o.index(x) for k,v in e.items() for x in v)\ntry: topological_order({1:[2],2:[1]})\nexcept ValueError: pass\nelse: raise AssertionError"),
 ("cache", "Write a Python class LRUCache(capacity) with methods get(key), which returns None for a missing key, and put(key, value). When a put would exceed the capacity, the least recently used entry is dropped; both get and put count as use. Both must run in constant time. Reply with one Python code block.",
  "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2) is None and c.get(3)==3; c.put(1,5); c.put(4,4); assert c.get(3) is None and c.get(1)==5 and c.get(4)==4"),
]
FIX = [
 ("fix-search", """This function should return the index of the first element that is not smaller than x, or len(a) if there is none. It has a bug. Return the whole corrected function in one Python code block, with as few changes as possible.

```python
def lower_bound(a, x):
    lo, hi = 0, len(a) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo
```""", "import bisect\nfor a in ([],[1],[1,2,2,3],[2,4,6,8,10]):\n    for x in range(-1,12): assert lower_bound(a,x)==bisect.bisect_left(a,x)"),
 ("fix-report", """Change this program so that it skips malformed lines instead of failing, and sorts the result by total, largest first, then by name. Keep everything else as it is and return the whole program in one Python code block.

```python
def totals(lines):
    \"\"\"Sum the amounts per customer. Each line is 'name;amount'.\"\"\"
    result = {}
    for line in lines:
        name, amount = line.split(';')
        name = name.strip()
        amount = float(amount)
        if name in result:
            result[name] += amount
        else:
            result[name] = amount
    return result


def report(lines):
    \"\"\"Return one text line per customer.\"\"\"
    result = totals(lines)
    output = []
    for name in sorted(result):
        output.append('%-10s %8.2f' % (name, result[name]))
    return '\\n'.join(output)
```""", "r=report(['ann;3','bob;5','bad line','ann;x','cy;5','ann;1;2','dan;-1']).split('\\n')\nassert [x.split()[0] for x in r]==['bob','cy','ann','dan'] and r[2].split()[1]=='3.00'"),
]
JSON_ = [
 ("extract-order", "Extract the order from this message as JSON with exactly the keys customer (string), items (list of objects with name and quantity), delivery_date (YYYY-MM-DD) and express (boolean). Reply with the JSON only.\n\nHi, this is Dana Levi. Please send me three boxes of A4 paper and one stapler. I need them by the 14th of January 2027, normal shipping is fine.",
  lambda d: d["customer"] == "Dana Levi" and [i["quantity"] for i in d["items"]] == [3, 1] and d["delivery_date"] == "2027-01-14" and d["express"] is False),
 ("extract-events", "List every event in this text as a JSON array of objects with exactly the keys year (integer), place (string) and event (string), in the order of the text. Reply with the JSON only.\n\nThe bridge was opened in Porto in 1886. After the flood of 1909 in Regua the river gauge was rebuilt there in 1911, and a second gauge was added in Pinhao in 1934.",
  lambda d: [e["year"] for e in d] == [1886, 1909, 1911, 1934]),
]
OPEN = [
 ("explain-tcp", 16, "Explain how TCP congestion control works to a programmer who knows sockets but no networking theory. Cover slow start, congestion avoidance and what happens after a loss, in about 300 words."),
 ("explain-bayes", 16, "A test for a disease is 99% sensitive and 95% specific, and 1 in 200 people have the disease. Explain step by step what a positive result means, and why the answer surprises most people."),
 ("explain-sky", 8, "Why is the sky blue at noon and red at sunset? Answer for a curious twelve-year-old, in two or three paragraphs."),
 ("summary-tree", 8, "Summarise the following text in five bullet points.\n\nThe olive tree has been cultivated around the Mediterranean for at least six thousand years. It grows slowly, tolerates drought and poor soil, and can live for many centuries; several trees in Crete, Sardinia and the Galilee are thought to be more than two thousand years old. Because a young tree gives little fruit in its first years, planting an olive grove was always an investment for the next generation, and ancient laws punished those who cut trees down. The fruit is too bitter to eat fresh and has to be cured in brine or lye. Most of the harvest is pressed for oil, which served as food, lamp fuel, medicine and soap. Today Spain produces more olive oil than any other country, followed by Italy, Greece, Tunisia and Turkey. Climate change is a growing concern: warm winters disturb flowering, long droughts reduce yields, and a bacterium spread by insects has killed millions of trees in the south of Italy since 2013. Growers respond with drip irrigation, new varieties and denser planting, but those methods need more water and shorten the life of a grove."),
 ("summary-minutes", 8, "Turn these notes into a short summary with decisions and open tasks.\n\nMon 10:00, Ruth, Omar, Lea, Jan. Omar: export takes 40 s for big customers, wants to stream rows instead of building the file in memory. Ruth agrees, but the audit log must still list every export. Lea found that 3 customers use the old CSV with semicolons, we cannot drop it before March. Jan asks who tells them. Lea will. Decision: stream, keep both formats until end of March, log start and end of each export. Omar does the streaming this week, Jan reviews. Ruth checks with legal if the log needs user names. Next meeting Thursday."),
 ("translate-de", 8, "Translate into German.\n\nThe museum reopened last week after three years of renovation. Visitors can now see the entire collection of clocks, including one that has been running without interruption since 1784. Tickets are cheaper on Wednesdays, and children under twelve enter for free. The cafe on the roof is open even when the museum is closed."),
 ("translate-fr-en", 8, "Translate into English.\n\nLe marché s'installe sur la place dès six heures du matin. Les maraîchers déchargent leurs cageots dans le froid, se saluent, boivent un café debout près du camion du boulanger. Vers huit heures, les premiers clients arrivent, toujours les mêmes : une vieille dame qui choisit ses poireaux un par un, un cuisinier pressé qui discute les prix, deux étudiants encore endormis. À midi, tout est fini ; il ne reste que des feuilles de salade et l'odeur du poisson."),
 ("letter", 8, "Write a polite letter to a landlord. The heating in my flat has been broken for nine days, I reported it twice by phone, and I want a repair date this week. Mention that I would like the rent reduced for the days without heating. About 200 words."),
 ("story", 8, "Write a short story of about 350 words about a lighthouse keeper who finds a message in a bottle that was written by herself."),
 ("plan-trip", 16, "Plan a four-day trip to Lisbon for two people who like architecture and food and do not want to rent a car. Give a plan for each day with a morning, an afternoon and an evening, and one practical tip per day."),
 ("compare-db", 16, "Compare PostgreSQL, SQLite and Redis for a small web shop with 2,000 orders a day. Give a table with five criteria and then a recommendation of about 100 words."),
 ("sql", 16, "Tables: orders(id, customer_id, created_at, total) and customers(id, name, country). Write one PostgreSQL query that returns, for every country, the three customers with the highest total in 2026, with their rank and their share of the country's total. Explain the query in a few sentences."),
 ("proof", 32, "Prove that the square root of 3 is irrational, and then say where the same proof breaks down for the square root of 4."),
 ("puzzle", 32, "Three boxes are labelled 'apples', 'oranges' and 'mixed', and every label is wrong. You may take one fruit from one box without looking inside. How can you label all boxes correctly? Explain why it works."),
 ("regex", 16, "Write a regular expression that matches a date in the form YYYY-MM-DD with a month from 01 to 12 and a day from 01 to 31, and explain every part of it. Then say which invalid dates it still accepts."),
 ("history", 16, "What were the main causes of the fall of the Western Roman Empire? Give four causes with two or three sentences each, and say which of them historians disagree about."),
 ("essay", 8, "Write an essay of about 900 words on how cheap electric light changed work, sleep and cities between 1880 and 1950. Use clear paragraphs, concrete examples and a short conclusion."),
 ("cpp-to-py", 8, "Translate this C++ function to idiomatic Python with type hints and explain what it computes.\n\n```cpp\nstd::vector<int> f(const std::vector<int>& a, int k) {\n    std::deque<int> d;\n    std::vector<int> r;\n    for (int i = 0; i < (int)a.size(); i++) {\n        while (!d.empty() && a[d.back()] <= a[i]) d.pop_back();\n        d.push_back(i);\n        if (d.front() <= i - k) d.pop_front();\n        if (i >= k - 1) r.push_back(a[d.front()]);\n    }\n    return r;\n}\n```"),
]


def tasks(gsm8k):
    rows = [json.loads(x) for x in open(gsm8k, encoding="utf-8")]; out = []
    for k in range(10):
        r = rows[97 * k]; out.append(dict(name=f"math-{97 * k}", kind="math", strength=16, text=r["question"] + "\n\nGive the solution in a few short steps and end with a last line of the form 'Answer: number'.", answer=r["answer"].split("####")[1].strip().replace(",", "")))
    out += [dict(name=n, kind="code", strength=16, text=t, test=c) for n, t, c in CODE] + [dict(name=n, kind="edit", strength=16, text=t, test=c) for n, t, c in FIX] + [dict(name=n, kind="json", strength=8, text=t) for n, t, _ in JSON_]
    return out + [dict(name=n, kind="open", strength=s, text=t) for n, s, t in OPEN]


def answer_part(reply):
    """What the user sees of a decoded reply: the message to=user, without the private reasoning."""
    p = reply.split("to=user<|message|>"); return p[-1].split("<|eot|>")[0].strip() if len(p) > 1 else ""


def check(task, reply):
    a = answer_part(reply)
    if task["kind"] == "math":
        m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", a.split("Answer:")[-1]); return bool(m) and float(m[0].replace(",", "")) == float(task["answer"])
    if task["kind"] == "json":
        try: return bool(dict((n, f) for n, _, f in JSON_)[task["name"]](json.loads(re.sub(r"^```\w*|```$", "", a.strip()).strip())))
        except Exception: return False
    if "test" in task:                             # the model's code runs in its own process, in an empty directory, with limits
        b = re.findall(r"```(?:python|py)?\n(.*?)```", a, re.S)
        if not b: return False
        lim = lambda: (resource.setrlimit(resource.RLIMIT_CPU, (10, 10)), resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30)), resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0)))
        with tempfile.TemporaryDirectory() as d:
            try: return subprocess.run([sys.executable, "-I", "-c", b[0] + "\n" + task["test"]], cwd=d, env={}, stdin=subprocess.DEVNULL, capture_output=True, timeout=20, preexec_fn=lim).returncode == 0
            except subprocess.TimeoutExpired: return False
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tokenizer", required=True); ap.add_argument("--gsm8k", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from glimmer import open_tokenizer
    tok = open_tokenizer(a.tokenizer); T = tasks(a.gsm8k); bos = tok.token_to_id("<|begin_of_text|>")
    for t in T: t["ids"] = [200000] + tok.encode(SYSTEM % (t["strength"], t["text"]), add_special_tokens=False).ids
    json.dump(T, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(len(T), "tasks,", sum(len(t["ids"]) for t in T), "prompt tokens; special tokens:", {x: tok.token_to_id(x) for x in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|begin_of_text|>")}, tok.id_to_token(200000), tok.id_to_token(200001), tok.id_to_token(200008))
