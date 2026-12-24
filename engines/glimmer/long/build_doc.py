#!/usr/bin/env python3
"""A prompt of about 128,000 tokens with checkable facts in it, and the questions about it.

  python build_doc.py --tokenizer tokenizer.json --data DIR --out DIR [--tokens 128000]

DIR/data holds pg84.txt and pg2701.txt (Project Gutenberg: Frankenstein, Moby Dick). Python's own argparse.py and statistics.py are read from the standard library. The document is English prose and
Python code in turn. The one of the published runs also had encyclopedia articles in a second language. Invented facts ("needles") are put between paragraphs at even distances, so that every part of the context is asked about.
Nothing about them can be known from training. Writes prefix.npy (system message, start of the user message and the document), questions.json
(name, kind, text, answers, position of the fact in tokens) and document.txt.
"""
import argparse, json, os, random, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
import tok as TK
from tasks import SYSTEM

ap = argparse.ArgumentParser()
for n in ("tokenizer", "data", "out"): ap.add_argument("--" + n, required=True)
ap.add_argument("--tokens", type=int, default=128000)
a = ap.parse_args(); tok = TK.load(a.tokenizer); rnd = random.Random(128); os.makedirs(a.out, exist_ok=True)
count = lambda s: len(TK.ids(tok, s))


def gutenberg(name):
    t = open(os.path.join(a.data, name), encoding="utf-8").read(); s = t.find("*** START OF"); s = t.find("\n", s) + 1
    return [re.sub(r"\s*\n\s*", " ", p).strip() for p in t[s:t.find("*** END OF")].replace("\r", "").split("\n\n") if p.strip()]


def code(module):
    t = open(__import__(module).__file__, encoding="utf-8").read(); return [p for p in re.split(r"\n(?=(?:class|def) )", t) if p.strip()]


# name, kind, the sentence put into the document, the question, strings of which one must be in the reply
EN = [("vault", "The access code of vault K7 in the Halvorsen archive is 4921-ZEBRA.", "What is the access code of vault K7 in the Halvorsen archive?", ["4921-ZEBRA"]),
      ("ferry", "The night ferry from Port Almira to Skerry Island leaves at 23:40 and costs 17 crowns.", "When does the night ferry from Port Almira to Skerry Island leave, and what does it cost?", ["23:40"]),
      ("botanist", "The botanist Ilse Marrowind catalogued exactly 3,417 species of moss on the Tarn plateau.", "How many species of moss did Ilse Marrowind catalogue on the Tarn plateau?", ["3,417", "3417"]),
      ("bridge", "The Quillon bridge was finished in 1887 by the engineer Tobias Renck and is 412 metres long.", "Who finished the Quillon bridge, and in which year?", ["Renck"]),
      ("recipe", "Grandmother Odalys always added eleven cardamom pods and a spoon of quince jam to her winter stew.", "How many cardamom pods did grandmother Odalys add to her winter stew?", ["eleven", "11"]),
      ("telescope", "The Brannock telescope has a mirror of 6.3 metres and stands 2,940 metres above the sea.", "How large is the mirror of the Brannock telescope?", ["6.3"]),
      ("password", "Captain Yoren told the crew that the word to open the hold was 'saltmarigold'.", "Which word opens the hold, according to Captain Yoren?", ["saltmarigold"]),
      ("train", "Train 88 to Velmora was moved from platform 4 to platform 11 because of the flood.", "From which platform does train 88 to Velmora leave after the flood?", ["11"]),
      ("chess", "In the final of the Dunmere open, Pia Lindqvist beat Arlo Tench in 73 moves with the black pieces.", "Who won the final of the Dunmere open, and in how many moves?", ["Lindqvist"]),
      ("lighthouse", "The keeper of the Garrow lighthouse counted 1,206 steps from the door to the lamp.", "How many steps are there from the door to the lamp of the Garrow lighthouse?", ["1,206", "1206"]),
      ("comet", "Comet Weddell-Ashby returns every 76.4 years and was last seen in March 2011.", "How often does comet Weddell-Ashby return?", ["76.4"]),
      ("library", "The oldest book in the Carrow library is a psalter from 1342 bound in green goatskin.", "From which year is the oldest book in the Carrow library?", ["1342"]),
      ("river", "The river Sennet is 388 kilometres long and meets the sea at the town of Lowmoor.", "Where does the river Sennet meet the sea?", ["Lowmoor"]),
      ("violin", "The violin maker Ottoline Krag signed her instruments with a small burnt owl inside the left f-hole.", "How did Ottoline Krag sign her violins?", ["owl"])]
PY = [("py-const", "def halvorsen_checksum(data):\n    \"\"\"Checksum of the Halvorsen archive format.\"\"\"\n    total = 40961\n    for byte in data:\n        total = (total * 131 + byte) % 999983\n    return total\n", "In the Python code of the documents there is a function halvorsen_checksum. What is the initial value of `total`, and what is the modulus?", ["40961"]),
      ("py-retry", "RETRY_DELAYS_SKERRY = (0.25, 1.5, 7.0, 31.0)\n\ndef skerry_retry_delay(attempt):\n    \"\"\"Seconds to wait before retry number `attempt` of the Skerry uplink.\"\"\"\n    return RETRY_DELAYS_SKERRY[min(attempt, 3)]\n", "What does skerry_retry_delay(2) return in the Python code of the documents?", ["7.0", "7 "]),
      ("py-class", "class MarrowindSample:\n    \"\"\"One moss sample of the Tarn plateau survey.\"\"\"\n    __slots__ = ('altitude', 'species', 'ph')\n    DEFAULT_PH = 5.8\n", "Which default pH does the class MarrowindSample define?", ["5.8"])]
HARD = [("sum", "calc", "Using only the documents: add the length of the Quillon bridge in metres to the length of the river Sennet in kilometres. Show the two numbers and end with a last line of the form 'Answer: number'.", ["800"]),
        ("two-hop", "calc", "Using only the documents: the botanist who catalogued moss on the Tarn plateau shares her family name with a Python class in the code. What is the name of that class, and which attribute names does it list in __slots__?", ["altitude"]),
        ("order", "calc", "Three facts appear in the documents: the Brannock telescope, the Garrow lighthouse, and the Carrow library. Which of the three is mentioned first in the documents and which last? Answer in one sentence.", None),
        ("absent", "calc", "According to the documents, what is the access code of vault K9 in the Halvorsen archive? If the documents do not say, answer exactly 'not stated'.", ["not stated", "Not stated", "does not", "do not", "no mention", "isn't", "not mention"]),
        ("summary", "open", "Write a detailed summary, of about 800 words, of the first English story in the documents (the one told in letters by a sea captain, and then by Victor). Cover the main events in order.", None),
        ("explain-code", "open", "Explain, for a programmer who has never used it, how the ArgumentParser class in the Python code of the documents handles optional arguments versus positional arguments, with a short example of your own.", None)]

share = {"en1": 0.48, "py": 0.14, "en2": 0.38}
parts = {"en1": gutenberg("pg84.txt"), "py": code("argparse") + code("statistics"), "en2": gutenberg("pg2701.txt")[40:]}
titles = {"en1": "Document 1 (English)", "py": "Document 2 (Python source code)", "en2": "Document 3 (English)"}
needles = {"en1": EN[:8], "py": PY, "en2": EN[8:]}
doc, where = [], {}
for key in ("en1", "py", "en2"):
    budget = int(a.tokens * share[key]); ps, n = [], 0
    for p in parts[key]:
        c = count(p) + 2
        if n + c > budget: break
        ps.append(p); n += c
    slots = sorted(rnd.sample(range(2, len(ps) - 1), len(needles[key]))) if len(ps) > len(needles[key]) + 4 else list(range(1, len(needles[key]) + 1))
    for at, nd in reversed(list(zip(slots, needles[key]))): ps.insert(at, nd[1])
    doc.append("### " + titles[key] + "\n\n" + ("\n\n" if key != "py" else "\n\n\n").join(ps))
text = "\n\n\n".join(doc)
intro = "Below are three documents. Read them; a question about them follows after the documents.\n\n<documents>\n"
prefix = [200000] + TK.ids(tok, (SYSTEM % (16, intro + text + "\n</documents>\n\n")).rsplit("<|eot|><|start|>assistant", 1)[0])
Q = []
for key in needles:
    for name, sentence, question, answers in needles[key]:
        at = len(TK.ids(tok, intro + text[:text.index(sentence)])); Q.append(dict(name=name, kind="needle", text=question + " Answer briefly.", answers=answers, position=at))
Q += [dict(name=n, kind=k, text=t, answers=x, position=None) for n, k, t, x in HARD]
np.save(os.path.join(a.out, "prefix.npy"), np.array(prefix, np.int32)); json.dump(Q, open(os.path.join(a.out, "questions.json"), "w"), ensure_ascii=False, indent=1); open(os.path.join(a.out, "document.txt"), "w", encoding="utf-8").write(text)
print(len(prefix), "tokens of prefix;", len(Q), "questions; facts at", sorted(q["position"] for q in Q if q["position"]))
