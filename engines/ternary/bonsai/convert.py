"""Ternary-Bonsai-2.5-27B-PTQ1_0 (GGUF) to the files of bonsai.cpp.

usage: python -I convert.py MODEL.gguf DIRECTORY    (6.5 GB, two minutes). MODEL.gguf may be its https address: then the original never lies on the disk.

DIRECTORY/weights.bin: the layers (layout.h), then the output matrix. DIRECTORY/words.bin: the embeddings as they are in the GGUF file. DIRECTORY/small.bin
and small.txt: all vectors and small matrices in FP32, and their names."""
import ctypes, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "src")]
from reference import Reference, LAYERS, D, WORDS

own = os.path.join(HERE, "convert.so"); r, to, t0 = Reference(sys.argv[1], own), sys.argv[2], time.time(); g = r.g; C = ctypes.CDLL(own); C.pack_sizes.restype = ctypes.c_size_t; P = ctypes.c_void_p; os.makedirs(to, exist_ok=True); small, names = [], []
ptr = lambda a, at=0: P(a.ctypes.data + int(at))


def matrix(parts, out, at):                                                         # several matrices of the file, one under the other
    row = 0
    for name in parts: (inputs, rows), raw = g.tensors[name][0], np.ascontiguousarray(g.raw(name)); C.pack_triple(ptr(raw), rows, inputs, row, ptr(out, at)); row += rows


with open(f"{to}/weights.bin", "wb") as f:
    for l in range(LAYERS):
        b = f"blk.{l}."; s = np.zeros(5, np.uint64); out = np.zeros(C.pack_sizes(l, ptr(s)), np.uint8); s = s.astype(np.int64); kind = l % 4 == 3
        matrix([b + n for n in (("attn_q.weight", "attn_k.weight", "attn_v.weight") if kind else ("attn_qkv.weight", "attn_gate.weight"))], out, s[0]); matrix([b + ("attn_output.weight" if kind else "ssm_out.weight")], out, s[1]); matrix([b + "ffn_gate.weight", b + "ffn_up.weight"], out, s[2]); matrix([b + "ffn_down.weight"], out, s[3])
        if not kind: w = np.ascontiguousarray(np.concatenate([r.matrix(b + "ssm_alpha.weight"), r.matrix(b + "ssm_beta.weight")])); C.pack_rate(ptr(w), len(w), D, ptr(out, s[4]))
        f.write(out.tobytes())
        for n in (("attn_norm.weight", "post_attention_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight") if kind else ("attn_norm.weight", "post_attention_norm.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight", "ssm_conv1d.weight")):
            w = r.matrix(b + n); w = w.T if "conv" in n else w; names.append((b + n, w.size)); small.append(np.ascontiguousarray(w).ravel())      # the weights of the convolution: [4][channels]
        if l % 8 == 7: print(f"layer {l} {time.time() - t0:.0f} s", flush=True)
    out = np.zeros(WORDS // 128 * (D // 128) * 59 * 64, np.uint8); matrix(["output.weight"], out, 0); f.write(out.tobytes())
w = r.matrix("output_norm.weight"); names.append(("output_norm.weight", w.size)); small.append(w.ravel())
for n, w in r.signs.items(): names.append((f"signs.{n}", w.size)); small.append(w)
open(f"{to}/words.bin", "wb").write(g.raw("token_embd.weight").tobytes()); np.concatenate(small).astype(np.float32).tofile(f"{to}/small.bin"); open(f"{to}/small.txt", "w").write("".join(f"{n} {k}\n" for n, k in names)); print(f"done, {time.time() - t0:.0f} s")
