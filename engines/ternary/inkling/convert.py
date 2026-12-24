"""T-Inkling2-Mini-GGUF to the files of inkling.cpp.

usage: python -I convert.py MODEL.gguf DIRECTORY    (7.6 GB, two minutes)

DIRECTORY/weights.bin: the layers (layout.h), then the output matrix in panels of 5 bits. DIRECTORY/words.bin: the embeddings as they are in the GGUF file.
DIRECTORY/small.bin and small.txt: all vectors and small matrices in FP32, and their names. DIRECTORY/layers.txt: offset and the two kinds of weights of every layer."""
import ctypes, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "src")]
from reference import Reference, D, HEADS, KV, HD, REL, EXPERTS, FF, LAYERS, START, END

r, to, t0 = Reference(sys.argv[1]), sys.argv[2], time.time(); g = r.g; C = ctypes.CDLL(os.path.join(HERE, "convert.so")); C.pack_sizes.restype = ctypes.c_size_t; P = ctypes.c_void_p
os.makedirs(to, exist_ok=True); ptr = lambda a, at=0: P(a.ctypes.data + int(at)); rows = lambda *parts: np.concatenate([np.arange(a, b, dtype=np.int32) for a, b in parts])


def five(name, order, out, at): sizes = g.tensors[name][0]; raw = np.ascontiguousarray(g.raw(name)); order = np.ascontiguousarray(order, np.int32); C.pack_five(ptr(raw), sizes[0], ptr(order), len(order) // 16, ptr(out, at)); return at + len(order) // 16 * (sizes[0] // 64) * 704
def byte(w, order, out, at): w = np.ascontiguousarray(w, np.float32); order = np.ascontiguousarray(order, np.int32); C.pack_byte(ptr(w), w.shape[1], ptr(order), len(order) // 16, ptr(out, at)); return at + len(order) // 16 * (w.shape[1] // 64) * 1088


kinds = {63: 3, 64: 5}; at, table, small, names = 0, [], [], []
with open(f"{to}/weights.bin", "wb") as f:
    for l in range(LAYERS):
        b = f"blk.{l}."; up, down = (g.tensors[b + n][1] for n in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight")); s = np.zeros(11, np.uint64); size = C.pack_sizes(l, kinds[up], kinds[down], ptr(s)); s = s.astype(np.int64)
        out = np.zeros(size, np.uint8); p = s[0]
        for i in range(4):                                                          # a pair of key heads: 6 query heads, their gates, keys, values
            for name, a, n in (("attn_q", 768, 768), ("attn_gate", 768, 768), ("attn_k", 256, 256), ("attn_v", 256, 256)): p = five(f"{b}{name}.weight", rows((i * a, i * a + n)), out, p)
        assert p == s[1]; w = np.concatenate([r.w(b + "attn_rel"), r.w(b + "attn_sink_proj")])
        for i in range(4): p = byte(w, np.concatenate([rows((96 * i, 96 * i + 96), (384 + 6 * i, 390 + 6 * i)), np.full(10, -1, np.int32)]), out, p)
        assert p == s[2]; p = five(b + "attn_output.weight", rows((0, D)), out, p)
        if START <= l < END:
            for c, name in enumerate(("q", "k", "v", "ffn")):
                assert p == s[3 + c]; h = f"{b}loop_{name}_ctrl_"; p = byte(r.w(h + "down"), rows((0, 64)), out, p); p = byte(r.w(h + "forget"), rows((0, D)), out, p); p = byte(r.w(h + "gain"), rows((0, D)), out, p)
        assert p == s[7]; w = np.ascontiguousarray(r.w(b + "ffn_gate_inp")); C.pack_router(ptr(w), ptr(out, p)); u, d = np.ascontiguousarray(g.raw(b + "ffn_gate_up_exps.weight")), np.ascontiguousarray(g.raw(b + "ffn_down_exps.weight")); nu, nd = len(u) // EXPERTS, len(d) // EXPERTS
        def expert(e): C.pack_expert(up, ptr(u, e * nu), 2 * FF, D, ptr(out, s[8] + e * s[9])); C.pack_expert(down, ptr(d, e * nd), D, FF, ptr(out, s[8] + e * s[9] + s[10]))
        with ThreadPoolExecutor(os.cpu_count()) as pool: list(pool.map(expert, range(EXPERTS)))
        f.write(out.tobytes()); table.append(f"{at} {kinds[up]} {kinds[down]}"); at += size; print(f"layer {l} {time.time() - t0:.0f} s, {size / 1e6:.0f} MB, experts of {kinds[up]} and {kinds[down]} values", flush=True)
        for n in [n for n in g.tensors if n.startswith(b) and n.split(".")[2] in ("attn_norm", "attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm", "attn_res_query", "ffn_res_query", "ffn_norm", "attn_q_clip", "attn_rel_clip", "attn_rel_bias", "attn_k_conv", "attn_v_conv", "attn_post_conv", "ffn_post_conv", "attn_k_conv_proj", "attn_v_conv_proj", "exp_probs_b", "ffn_rot_lat_signs", "ffn_rot_ff_signs", "loop_msg_query")]:
            w = r.matrix(n); w = w.T if "conv." in n or "rel_bias" in n else w; names.append((n, w.size)); small.append(np.ascontiguousarray(w).ravel())       # the weights of a convolution: [4][channels]; of the distances: [16][1024]
        r.kept.clear()
    out = np.zeros(r.g.tensors["output.weight"][0][1] // 16 * (D // 64) * 704, np.uint8); five("output.weight", np.arange(r.g.tensors["output.weight"][0][1]), out, 0); f.write(out.tobytes()); table.append(f"{at} 0 0")
for n in ("token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"): w = r.matrix(n); names.append((n, w.size)); small.append(w.ravel())
open(f"{to}/words.bin", "wb").write(g.raw("token_embd.weight").tobytes()); np.concatenate(small).astype(np.float32).tofile(f"{to}/small.bin"); open(f"{to}/small.txt", "w").write("".join(f"{n} {k}\n" for n, k in names)); open(f"{to}/layers.txt", "w").write("\n".join(table) + "\n")
print(f"done, {time.time() - t0:.0f} s")
