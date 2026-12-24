"""Ternary Bonsai 2.5 27B (Qwen 3.8 27B in weights of three values) on the CPU: loads bonsai.cpp's library and talks to the model."""
import ctypes, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from engines import follow, words

WORDS = 248320
P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
PARTS = "words norms products+rates wait attention recent delta older rotate out wait4 add open wait5 silu wait6 down wait7 last head guess draw . . guess:join guess:heads guess:attention guess:out guess:open guess:down guess:words .".split()     # of the time that spent() reports; `guess` has the last ones in it
EFFORT = {"low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.", "medium": "",
          "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."}
ENOUGH = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"       # ends a thought that has become too long; Qwen's words for it


def taste(effort=None, code=False):
    """How the makers advise to draw the words of a reply, with thinking and without it. `presence` keeps a reply from going round in circles: without it a story after a long
    document repeated one sentence for 5,000 words. They advise it for code too, where words have to come back; here code goes without."""
    return dict(temperature=1.0, top_p=.95, top_k=20) if effort else dict(temperature=.7, top_p=.8, top_k=20, presence=0.0 if code else 1.5)
def opening(text, system=None, effort=None):
    """The start of a conversation as the model's chat template writes it, up to a first message that goes on. effort: "medium", "xhigh", or None for no thinking. The makers say that "low" thinks as long as "xhigh"."""
    first = "\n\n".join(x for x in (EFFORT[effort] if effort else "", (system or "").strip()) if x); return (f"<|im_start|>system\n{first}<|im_end|>\n" if first else "") + "<|im_start|>user\n" + text
def rest(text, effort=None):
    """The end of a message and the start of the reply: with thinking, unless effort is None."""
    return text.rstrip() + "<|im_end|>\n<|im_start|>assistant\n<think>\n" + ("" if effort else "\n</think>\n\n")


class Bonsai:
    """directory: what convert.py and convert_next.py wrote. context: tokens there is room for. library: bonsai.so. tokenizer: the model's tokenizer.json."""
    def __init__(self, directory, context=16384, library=None, tokenizer=None, drafter=True):
        self.lib = L = ctypes.CDLL(library or os.path.join(directory, "bonsai.so")); L.bonsai_open.restype = P; L.bonsai_open.argtypes = [ctypes.c_char_p, I]
        for name, *kinds in (("step", P, P, I, I, P, I), ("clear", P), ("keep", P, ctypes.c_char_p, I), ("mark", P, I), ("repeat", P, I), ("pos", P), ("spent", P, P, I), ("trace", P, P), ("drafter", P, ctypes.c_char_p), ("pace", P, F, F, F, F, F, P, I, I, I), ("learned", P, P), ("judge", P, P, I, I, I, P, P), ("write", P, P, I, I, F, F, F, I, F, ctypes.c_uint64, P, I, I, P, P, P)): getattr(L, "bonsai_" + name).argtypes = kinds
        self.m = L.bonsai_open(directory.encode(), context); self.context, self.most = context, L.bonsai_most(); self.report = np.zeros(50)
        if drafter: L.bonsai_drafter(self.m, directory.encode())
        if tokenizer: self.read(tokenizer)

    def read(self, tokenizer): self.words = words(tokenizer); self.end = [self.words.token_to_id(x) for x in ("<|im_end|>", "<|endoftext|>")]

    PARTS = PARTS
    pos = property(lambda s: s.lib.bonsai_pos(s.m))
    def cut(self, pos=0): assert pos == 0, "a DeltaNet cannot forget a part of the text (see mark)"; self.lib.bonsai_clear(self.m)
    def save(self, path): assert self.lib.bonsai_keep(self.m, path.encode(), 0) == 0, "the context could not be written"
    def load(self, path): assert self.lib.bonsai_keep(self.m, path.encode(), 1) == 0, "the context could not be read"
    def mark(self): self.lib.bonsai_mark(self.m, 0)
    def back(self): assert self.lib.bonsai_mark(self.m, 1) == 0, "there is no place to go back to"

    def repeat(self, pos): """The text so far, again and again until the context has `pos` tokens: a long one in a second, for measuring. Both are multiples of 2,048."""; assert self.lib.bonsai_repeat(self.m, pos) == 0, "the lengths have to be multiples of 2,048"

    def pace(self, base=100, node=11.5, base_far=.43, node_far=.055, ask=6, sharp=None, foresee=True, copies=True, learns=True):
        """What a pass costs, in ms (base + node for each position, more for every 1024 tokens of context, and `ask` for each guess of the head), from which follows which guesses are worth their time. learns: the engine corrects that by the passes that it makes (learned)."""
        self.lib.bonsai_pace(self.m, base, node, base_far, node_far, ask, None if sharp is None else np.asarray(sharp, np.float32).ctypes.data, foresee, copies, learns)

    def learned(self):
        """What a pass, each of its positions and a guess (in ms) have cost here lately; the first two relative to what pace() says."""
        x = np.zeros(3); self.lib.bonsai_learned(self.m, x.ctypes.data); return x

    def step(self, tokens, want=1, later=0):
        """Appends at most 512 tokens; the logits of the last `want` of them. later: how many tokens will certainly follow before the model writes; what only a writer needs of a place far back is then left out, which saves a twentieth of the time."""
        a = np.ascontiguousarray(tokens, np.int32); out = np.empty((want, WORDS), np.float32); self.lib.bonsai_step(self.m, a.ctypes.data, len(a), want, out.ctypes.data if want else None, later); return out

    def write(self, tokens, most=4096, temperature=1.0, top_p=.95, min_p=0.0, top_k=20, presence=0.0, seed=0, stops=None, guesses=15, think=None, live=None):
        """Appends tokens and up to `most` words of the model's own. Returns them and the time of each in seconds. guesses: words that the head may guess for a pass, or 0 for no guesses at all; the text is the same with any number.
        presence: what the logits of those words lose that the reply has already.
        think: how many words a thought may have. One that is longer is ended with ENOUGH, which then is part of the result, and the model answers with what it has.
        live: is told what has been written so far, about ten times a second."""
        if think and think < most:
            draw = dict(temperature=temperature, top_p=top_p, min_p=min_p, top_k=top_k, presence=presence, seed=seed, stops=stops, guesses=guesses); w, t = self.write(tokens, think, live=live, **draw); end = self.words.token_to_id("</think>")
            if len(w) < think or w[-1] in self.end: return w, t
            more = [] if end in w else list(self.words.encode(ENOUGH).ids); v, u = self.write([w[-1]] + more, most - think, live=live and (lambda v: live(w + more + v)), **draw); return w + more + v, np.concatenate([t, np.full(len(more), t[-1]), t[-1] + u])
        a = np.ascontiguousarray(tokens, np.int32); s = np.array(self.end if stops is None else stops, np.int32); out, when = np.empty(most, np.int32), np.zeros(most)
        call = lambda: self.lib.bonsai_write(self.m, a.ctypes.data, len(a), most, temperature, top_p, min_p, top_k, presence, seed, s.ctypes.data, len(s), guesses, out.ctypes.data, when.ctypes.data, self.report.ctypes.data); n = follow(call, out, when, live) if live else call(); return out[:n].tolist(), when[:n]

    def judge(self, tokens, every=1):
        """Appends a text and has the head guess after every `every`th token: words and scores [n][15][32] that it offers for the next places, each given the true words before it."""
        a = np.ascontiguousarray(tokens, np.int32); words, scores = np.zeros((len(a), 15, 32), np.int32), np.zeros((len(a), 15, 32), np.float32)
        for i in range(0, len(a), 512): self.lib.bonsai_judge(self.m, a[i:].ctypes.data, min(512, len(a) - i), len(a) - i, every, words[i:].ctypes.data, scores[i:].ctypes.data)
        return words, scores

    def prompt(self, text, system=None, effort=None):
        """The tokens of a first message."""
        return list(self.words.encode(opening(text.strip(), system, effort) + rest("", effort)).ids)
    def rest(self, text, effort=None):
        """The tokens of the end of a message."""
        return list(self.words.encode(rest(text, effort)).ids)

    def more(self, text, effort=None):
        """The tokens of the next message, after a reply."""
        return list(self.words.encode("<|im_end|>\n<|im_start|>user\n" + rest(text.strip(), effort)).ids)

    def parts(self, tokens, open=False):
        """What the model thought and what it answered, as text. open: it thinks first, and the thought may not have ended yet."""
        s = self.words.decode([t for t in tokens if t not in self.end], skip_special_tokens=False); a, mark, b = s.partition("</think>"); return (a.replace("<think>", "").strip(), b.strip()) if mark or open else ("", s.strip())

    def spent(self, clear=True): s = np.zeros(32); self.lib.bonsai_spent(self.m, s.ctypes.data, clear); return s
