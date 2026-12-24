"""Python driver for bitnet_x86.c: build the library, load microsoft/bitnet-b1.58-2B-4T, run it."""
import ctypes as C, json, os, struct, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ("q", "k", "v", "o", "gate", "up", "down")
NAMES = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
         "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
NORMS = ("input_layernorm", "self_attn.attn_sub_norm", "post_attention_layernorm", "mlp.ffn_sub_norm")
PHASES = ("qkv", "attention", "o", "gate_up", "down", "head", "norm")
TWO, THREE = 0, 1


def build(src, out=None, extra=()):
    """Compile a C file of this folder into a shared library when it is older than its sources."""
    src = os.path.join(HERE, src); out = out or os.path.join(os.environ.get("X86_BUILD", "/tmp"), os.path.basename(src)[:-2] + ".so")
    deps = [src] + [os.path.join(HERE, f) for f in os.listdir(HERE) if f.endswith(".h")]
    if not os.path.exists(out) or os.path.getmtime(out) < max(map(os.path.getmtime, deps)):
        subprocess.check_call(["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-shared", "-fPIC", "-pthread", *extra, src, "-o", out, "-lm"])
    return out


class Safetensors:
    """Read-only view of one .safetensors file; tensors come back as raw numpy arrays (BF16 as uint16)."""
    TYPES = {"BF16": np.uint16, "U8": np.uint8, "F32": np.float32}

    def __init__(self, path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; self.head = json.loads(f.read(n))
        self.base, self.map = 8 + n, np.memmap(path, np.uint8, "r")

    def __getitem__(self, key):
        m = self.head[key]; a, b = m["data_offsets"]
        return self.map[self.base + a:self.base + b].view(self.TYPES[m["dtype"]]).reshape(m["shape"])


def bf16(u):
    return (np.asarray(u, np.uint32) << 16).view(np.float32)


def ptr(a):
    return np.ascontiguousarray(a).ctypes.data_as(C.c_void_p)


class BitNet:
    D, V = 2560, 128256

    def __init__(self, model_dir, threads=4, kv_cap=1024):
        L = self.L = C.CDLL(build("bitnet_x86.c"))
        for f in ("bn_new", "bn_pool", "bn_embed_ptr", "head_new"):
            getattr(L, f).restype = C.c_void_p
        L.head_bytes.restype = C.c_long
        st = Safetensors(os.path.join(model_dir, "model.safetensors"))
        m = self.m = C.c_void_p(L.bn_new(threads, kv_cap)); self.kv_cap, self.threads = kv_cap, threads
        for li in range(30):
            p = f"model.layers.{li}."
            for k, name in enumerate(NAMES[x] for x in KINDS):
                w = np.ascontiguousarray(st[p + name + ".weight"])
                L.bn_weight(m, li, k, ptr(w), C.c_float(float(bf16(st[p + name + ".weight_scale"])[0])))
            for k, name in enumerate(NORMS):
                g = np.ascontiguousarray(st[p + name + ".weight"]); L.bn_norm(m, li, k, ptr(g))
        g = np.ascontiguousarray(st["model.norm.weight"]); L.bn_norm(m, -1, 0, ptr(g))
        self.E = st["model.embed_tokens.weight"]; L.bn_embed(m, ptr(self.E), self.V)
        self.head = C.c_void_p(L.head_new(C.c_void_p(L.bn_embed_ptr(m)), self.V, self.D)); L.bn_head(m, self.head)
        self.pool = C.c_void_p(L.bn_pool(m))

    def certify(self, sample, s=320, g=10, k=128, gauge=None, **kw):
        """Build the certified head (mode 2) from a sample of final states."""
        import cert
        E = np.ctypeslib.as_array(C.cast(self.L.bn_embed_ptr(self.m), C.POINTER(C.c_uint16)), (self.V, self.D))
        self.cert = cert.Head(self.L, self.pool, E, gauge or cert.fit(E, sample, (k,)), s, g, k, threads=self.threads, **kw)
        self.L.head_set_cert(self.head, self.cert.c)

    def mode(self, fmt=THREE, skip=1, head=0, ahead=12):
        self.L.bn_mode(self.m, fmt, skip, head, ahead)

    def states(self, ids):
        """Final states after each token of ids, starting from an empty context."""
        ids = np.asarray(ids, np.int32); out = np.empty((len(ids), self.D), np.float32)
        self.L.bn_reset(self.m); self.L.bn_feed(self.m, ptr(ids), len(ids), ptr(out)); return out

    def generate(self, prompt, n):
        """Greedy tokens, wall time per token (ms), phase times (ms per token), counts per token."""
        prompt = np.asarray(prompt, np.int32); out = np.empty(n, np.int32); ms = np.empty(n)
        assert len(prompt) + n <= self.kv_cap
        self.L.bn_generate(self.m, ptr(prompt), len(prompt), n, ptr(out), ptr(ms))
        t = np.empty(len(PHASES)); c = np.empty(3); self.L.bn_stats(self.m, ptr(t), ptr(c))
        return out, ms, dict(zip(PHASES, (t * 1e3 / n).round(4).tolist())), dict(up_rows=c[0] / c[2] / 30, down_columns=c[1] / c[2] / 30)

    def decide(self, H, mode):
        """Head decisions for given states: token ids and ms per decision."""
        H = np.ascontiguousarray(H, np.float32); out = np.empty(len(H), np.int32); ms = np.empty(len(H))
        self.L.head_run(self.head, self.pool, ptr(H), len(H), mode, ptr(out), ptr(ms)); return out, ms
