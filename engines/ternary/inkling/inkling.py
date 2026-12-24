"""Inkling 2 Mini on the CPU: loads inkling.cpp's library and talks to the model."""
import ctypes, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from engines import follow

WORDS = 200058
P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
PARTS = "inputs control products attention wait out mix control2 router experts wait2 add head guess lists features".split()      # of the time that spent() reports
EFFORT = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "max": 0.99}


part = lambda who, s: f"<|message_{who}|><|content_text|>{s}<|end_message|>"
def taste(effort=None, code=False):
    """How the makers advise to draw words, code or not."""
    return dict(temperature=1.0, top_p=1.0)
def opening(text, system=None, effort=0.9):
    """The start of a conversation as the model's chat template writes it, up to a first message that goes on. effort: how much the model thinks, 0 to 0.99 or a name."""
    e = EFFORT.get(effort, effort); return (part("system", system) if system else "") + part("system", f"Thinking effort level: {'0' if e == 0 else e}") + "<|message_user|><|content_text|>" + text
def rest(text, effort=None):
    """The end of a message. effort None: the reply starts as the model likes; 0: it starts without thinking."""
    return text + "<|end_message|>" + ("<|message_model|><|content_text|>" if effort == 0 else "")


class Inkling:
    """directory: what convert.py and convert_draft.py wrote. context: tokens there is room for. library: inkling.so. tokenizer: the model's tokenizer.json."""
    def __init__(self, directory, context=16384, library=None, tokenizer=None, drafter=True):
        self.lib = L = ctypes.CDLL(library or os.path.join(directory, "inkling.so")); L.inkling_open.restype = P; L.inkling_open.argtypes = [ctypes.c_char_p, I]
        L.inkling_step.argtypes = [P, P, I, I, P]; L.inkling_cut.argtypes = [P, I]; L.inkling_keep.argtypes = [P, ctypes.c_char_p, I]; L.inkling_mark.argtypes = [P, I]; L.inkling_pos.argtypes = [P]; L.inkling_spent.argtypes = [P, P, I]; L.inkling_trace.argtypes = [P, P]
        L.inkling_write.argtypes = [P, P, I, I, F, F, F, I, ctypes.c_uint64, P, I, I, P, P, P]; L.inkling_drafter.argtypes = [P, ctypes.c_char_p]; L.inkling_pace.argtypes = [P] + [F] * 4 + [P, I]; L.inkling_guess.argtypes = [P, I, P, P]; L.inkling_record.argtypes = [P, P, I, I, P, P, P]; L.inkling_numbers.argtypes = [ctypes.c_uint64, I, P, I, P]; L.inkling_last.argtypes = [P]; L.inkling_last.restype = ctypes.POINTER(F); self.m = L.inkling_open(directory.encode(), context); self.context = context; self.report = np.zeros(26)
        if drafter: L.inkling_drafter(self.m, directory.encode())
        if tokenizer: self.read(tokenizer)

    def read(self, tokenizer): from tokenizers import Tokenizer; self.words = Tokenizer.from_file(tokenizer).compile(); self.end = [self.words.token_to_id("<|content_model_end_sampling|>")]

    most, PARTS = 1024, PARTS
    pos = property(lambda s: s.lib.inkling_pos(s.m))
    def cut(self, pos=0): assert self.lib.inkling_cut(self.m, pos) == 0, "the context cannot be cut there"

    def save(self, path): assert self.lib.inkling_keep(self.m, path.encode(), 0) == 0, "the context could not be written"
    def mark(self): self.lib.inkling_mark(self.m, 0)
    def back(self): assert self.lib.inkling_mark(self.m, 1) == 0, "there is no place to go back to"
    def load(self, path): assert self.lib.inkling_keep(self.m, path.encode(), 1) == 0, "the context could not be read"

    def pace(self, base=38, node=10, base_far=.48, node_far=.06, sharp=None, foresee=True):
        """What a pass costs, in ms (base + node for each position, and more for every 1024 tokens of context), from which follows which guesses are worth their time."""
        self.lib.inkling_pace(self.m, base, node, base_far, node_far, None if sharp is None else np.asarray(sharp, np.float32).ctypes.data, foresee)

    def step(self, tokens, want=1, later=0):
        """Appends at most 1024 tokens; the logits of the last `want` of them. later: means something to bonsai.py only."""
        a = np.ascontiguousarray(tokens, np.int32); out = np.empty((want, WORDS), np.float32); self.lib.inkling_step(self.m, a.ctypes.data, len(a), want, out.ctypes.data if want else None); return out

    def write(self, tokens, most=4096, temperature=1.0, top_p=1.0, min_p=0.0, top_k=1 << 30, seed=0, stops=None, guesses=7, live=None):
        """Appends tokens and up to `most` words of the model's own. Returns them and the time of each in seconds. guesses: words that the drafter may guess for a pass; the text is the same with any number.
        live: is told what has been written so far, about ten times a second."""
        a = np.ascontiguousarray(tokens, np.int32); s = np.array(self.end if stops is None else stops, np.int32); out, when = np.empty(most, np.int32), np.zeros(most)
        call = lambda: self.lib.inkling_write(self.m, a.ctypes.data, len(a), most, temperature, top_p, min_p, top_k, seed, s.ctypes.data, len(s), guesses, out.ctypes.data, when.ctypes.data, self.report.ctypes.data); n = follow(call, out, when, live) if live else call(); return out[:n].tolist(), when[:n]

    def prompt(self, text, system=None, effort=0.9):
        """The tokens of a first message. With effort 0 the reply starts without thinking, which the model by itself does not do."""
        return list(self.words.encode(opening(text, system, effort) + rest("", 0 if effort == 0 else None)).ids)
    def rest(self, text, effort=None):
        """The tokens of the end of a message."""
        return list(self.words.encode(rest(text, effort)).ids)

    def more(self, text, effort=None):
        """The tokens of the next message, after a reply."""
        return list(self.words.encode("<|content_model_end_sampling|><|message_user|><|content_text|>" + rest(text.strip(), effort)).ids)

    def parts(self, tokens, open=False):
        """What the model thought and what it answered, as text."""
        at = {self.words.token_to_id(f"<|content_{x}|>"): x for x in ("thinking", "text")}; out, now = {"thinking": [], "text": [[]]}, "text"
        for t in tokens:
            if t in at: now = at[t]; out[now].append([])
            elif t < 200000 and now: out[now][-1].append(t)
        return tuple("\n".join(self.words.decode(x) for x in out[k]).strip() for k in ("thinking", "text"))

    def spent(self, clear=True): s = np.zeros(32); self.lib.inkling_spent(self.m, s.ctypes.data, clear); return s
