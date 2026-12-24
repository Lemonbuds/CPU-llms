"""Prepares the weights of Maple-Preview 20B-A1B for maple.cpp.

usage: python -I convert.py maple-preview-TQ2_0-head-F16.gguf OUT_DIR

The GGUF file is DeepGrove's own (https://huggingface.co/deepgrove/maple-preview-GGUF): the three-value weights as published, and the embeddings and the
output matrix in FP16. OUT_DIR gets `weights.bin` (convert.cpp packs it), `small.bin` (norms and routers, FP32), `embeddings.f16` and `head.f16`."""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_file import GGUF

LAYERS = 24
if __name__ == "__main__":
    source, out = sys.argv[1:3]; here = os.path.dirname(os.path.abspath(__file__)); os.makedirs(out, exist_ok=True); g = GGUF(source)
    subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++17", "-pthread", "-o", f"{out}/convert", f"{here}/convert.cpp"])
    assert all(g.tensors[f"blk.{l}.{n}.weight"][1] == 35 for l in range(LAYERS) for n in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))
    listing = "".join(f"{n} {g.base + t[2]}\n" for n, t in g.tensors.items())
    subprocess.run([f"{out}/convert", source, f"{out}/weights.bin"], input=listing.encode(), check=True)
    with open(f"{out}/small.bin", "wb") as f:
        for l in range(LAYERS):
            for n, size in ("attn_norm", 2048), ("attn_q_norm", 128), ("attn_k_norm", 128), ("ffn_norm", 2048), ("ffn_gate_inp", 256 * 2048):
                a = g.floats(f"blk.{l}.{n}.weight"); assert a.size == size, (n, a.size); a.tofile(f)
        a = g.floats("output_norm.weight"); assert a.size == 2048; a.tofile(f)
    for name, to in ("token_embd.weight", "embeddings.f16"), ("output.weight", "head.f16"):
        a = g.raw(name); assert g.tensors[name][1] == 1; a[:151936 * 2048 * 2].tofile(f"{out}/{to}")
    print("done")
