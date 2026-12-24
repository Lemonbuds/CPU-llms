"""A DFlash-2 drafter in BF16 to the file of draft.h: huggingface.co/incoai/Inkling-2-Mini-DFlash2.

usage: python -I convert_draft.py MODEL.safetensors DIRECTORY FREQUENT.txt [LOW HIGH GROUP]    (the large matrices: whole numbers from LOW to HIGH and a scale
for every GROUP weights; -16 15 32 by default)

DIRECTORY/draft.bin: the matrices in panels (layout.h), small vectors in FP32, the two word tables in BF16. DIRECTORY/draft.txt: for each its name, offset, kind
(704: 5 bits, 1088: 8 bits, 4: FP32, 2: BF16), panels or numbers, and inputs. DIRECTORY/frequent.bin: the words of FREQUENT.txt (frequent.py)."""
import ctypes, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import frequent
from reference_draft import Tensors, LAYERS

t, to, form, t0 = Tensors(sys.argv[1]), sys.argv[2], [int(x) for x in sys.argv[4:7]] or [-16, 15, 32], time.time(); os.makedirs(to, exist_ok=True); C = ctypes.CDLL(os.path.join(HERE, "convert.so")); P = ctypes.c_void_p; at, table = 0, []
with open(f"{to}/draft.bin", "wb") as f:
    def write(name, a, kind, count, inputs):
        global at
        f.write(a.tobytes()); f.write(b"\0" * (-a.nbytes % 4096)); table.append(f"{name} {at} {kind} {count} {inputs}"); at += a.nbytes + -a.nbytes % 4096
    def matrix(name, w, order=None, bits=5):
        w = np.ascontiguousarray(w, np.float32); order = np.arange(len(w), dtype=np.int32) if order is None else np.ascontiguousarray(order, np.int32); kind = 704 if bits == 5 else 1088; out = np.zeros(len(order) // 16 * (w.shape[1] // 64) * kind, np.uint8)
        (C.pack_round if bits == 5 else C.pack_byte)(P(w.ctypes.data), w.shape[1], P(order.ctypes.data), len(order) // 16, *(form if bits == 5 else []), P(out.ctypes.data)); write(name, out, kind, len(order) // 16, w.shape[1])
    def vector(name, *w): w = np.concatenate([np.ravel(x) for x in w]).astype(np.float32); write(name, w, 4, w.size, 0)
    threads = lambda *sizes: np.concatenate([np.arange(first + n // 4 * i, first + n // 4 * (i + 1)) for i in range(4) for first, n in zip(np.cumsum([0, *sizes[:-1]]), sizes)])       # every thread's rows of several matrices together
    matrix("fc", t("fc.weight"), bits=8); vector("fc_norm", t("hidden_norm.weight")); vector("norm", t("norm.weight")); matrix("turn", t("candidate_selector.hidden_projection.weight"), bits=8)
    width = t.head["layers.0.mlp.gate_proj.weight"]["shape"][0]
    for l in range(LAYERS):
        b, n = f"layers.{l}.", f"{l}."; a = b + "self_attn."
        for name, part, norm in (("attention", "attention_conv", "input_layernorm"), ("forward", "mlp_conv", "post_attention_layernorm")): matrix(f"{n}{name}.mix", t(f"{b}{part}.kernel_projection.weight"), bits=8); vector(f"{n}{name}.base", t(f"{b}{part}.base_kernel")); vector(f"{n}{name}.norm", t(f"{b}{norm}.weight"))
        matrix(n + "qkv", np.concatenate([t(f"{a}{x}_proj.weight") for x in "qkv"]), threads(4096, 1024, 1024)); vector(n + "q_norm", t(a + "q_norm.weight")); vector(n + "k_norm", t(a + "k_norm.weight")); matrix(n + "out", t(a + "o_proj.weight"))
        matrix(n + "open", np.concatenate([t(f"{b}mlp.{x}_proj.weight") for x in ("gate", "up")]), threads(width, width)); matrix(n + "down", t(b + "mlp.down_proj.weight"))
    for name, key in (("before", "predecessor"), ("after", "successor")): h = t.head[f"candidate_selector.{key}_codebook"]; a, z = h["data_offsets"]; write(name, np.asarray(t.raw[a:z]), 2, h["shape"][0], h["shape"][1])
frequent.read(sys.argv[3]).tofile(f"{to}/frequent.bin"); open(f"{to}/draft.txt", "w").write("\n".join(table) + "\n"); print(f"{at / 1e6:.0f} MB, {time.time() - t0:.0f} s")
