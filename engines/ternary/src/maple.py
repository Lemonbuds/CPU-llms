"""Maple-Preview 20B-A1B on the CPU: loads maple.cpp's library and talks to the model."""
import ctypes, os, time
import numpy as np

VOCAB = 151936
P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float


class Maple:
    """directory: what convert.py wrote, and maple.so. context: tokens there is room for."""
    def __init__(self, directory, context=32768, tokenizer=None):
        self.lib = L = ctypes.CDLL(os.path.join(directory, "maple.so")); L.maple_open.restype = P; L.maple_open.argtypes = [ctypes.c_char_p, I]
        L.maple_step.argtypes = [P, P, I, I, P]; L.maple_cut.argtypes = [P, I]; L.maple_pos.argtypes = [P]; L.maple_spent.argtypes = [P, P, I]
        L.maple_write.argtypes = [P, P, I, I, F, F, I, ctypes.c_uint64, P, I, P, P]; self.m = L.maple_open(directory.encode(), context); self.context = context
        if tokenizer: from tokenizers import Tokenizer; t = Tokenizer.from_file(tokenizer); self.words = t.compile() if hasattr(t, "compile") else t; self.end = [self.words.token_to_id("<|im_end|>"), self.words.token_to_id("<|endoftext|>")]

    pos = property(lambda s: s.lib.maple_pos(s.m))
    def cut(self, pos=0): self.lib.maple_cut(self.m, pos)

    def step(self, tokens, want=1):
        """Appends tokens; the logits of the last `want` of them."""
        a = np.ascontiguousarray(tokens, np.int32); out = np.empty((want, VOCAB), np.float32); self.lib.maple_step(self.m, a.ctypes.data, len(a), want, out.ctypes.data); return out

    def write(self, tokens, most=4096, temperature=1.0, top_p=0.95, top_k=1 << 30, seed=0, stops=None):
        """Appends tokens and up to `most` words of the model's own. Returns them and the time of each in seconds."""
        a = np.ascontiguousarray(tokens, np.int32); s = np.array(self.end if stops is None else stops, np.int32); out, when = np.empty(most, np.int32), np.empty(most)
        n = self.lib.maple_write(self.m, a.ctypes.data, len(a), most, temperature, top_p, top_k, seed, s.ctypes.data, len(s), out.ctypes.data, when.ctypes.data); return out[:n].tolist(), when[:n]

    def prompt(self, text, system=None, think=True):
        """The tokens of a first message. think: leave room for the model's reasoning, as its template does."""
        head = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
        return list(self.words.encode(f"{head}<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n" + ("" if think else "\n</think>\n\n")).ids)

    def spent(self, clear=True): s = np.zeros(8); self.lib.maple_spent(self.m, s.ctypes.data, clear); return s
