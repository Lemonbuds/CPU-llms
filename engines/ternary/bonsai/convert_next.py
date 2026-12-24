"""The head for the word after the next one (MTP) of Ternary-Bonsai-2.5-27B-PTQ1_0-mtp (GGUF) to the file of next.h. Its weights stay exactly those of the file.

usage: python -I convert_next.py MODEL.gguf DIRECTORY FREQUENT.txt    (0.24 GB, a few seconds; MODEL.gguf may be its https address)

DIRECTORY/next.bin: the vectors in FP32, then the matrices with 4 bits a weight (kinds.h). DIRECTORY/frequent.bin: the words of FREQUENT.txt (../inkling/frequent.py)."""
import ctypes, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "inkling")]
import frequent
from gguf_file import GGUF

g, to, C, P = GGUF(sys.argv[1]), sys.argv[2], ctypes.CDLL(os.path.join(HERE, "convert.so")), ctypes.c_void_p; os.makedirs(to, exist_ok=True)
with open(f"{to}/next.bin", "wb") as f:
    for name in ("nextn.enorm", "nextn.hnorm", "attn_norm", "post_attention_norm", "nextn.shared_head_norm", "attn_q_norm", "attn_k_norm"): f.write(g.raw(f"blk.64.{name}.weight").tobytes())
    f.write(b"\0" * (-f.tell() % 4096))
    for name in ("nextn.eh_proj", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        (inputs, rows), kind = g.tensors[f"blk.64.{name}.weight"][:2]; assert kind == 2, "the head is expected in Q4_0"; raw = np.ascontiguousarray(g.raw(f"blk.64.{name}.weight")); out = np.zeros(rows // 16 * (inputs // 64) * 576, np.uint8)
        C.pack_four(P(raw.ctypes.data), rows, inputs, P(out.ctypes.data)); f.write(out.tobytes())
frequent.read(sys.argv[3]).tofile(f"{to}/frequent.bin")
