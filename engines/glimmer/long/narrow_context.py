#!/usr/bin/env python3
"""A context saved with INT8 keys and values of the global layers, written again with 4 bits a number (the engine's compact=2 format).

  python narrow_context.py FROM_DIR TO_DIR [keys]

With `keys` only the keys become 4 bits (compact=3), the values stay INT8.

Each number becomes round(x * 7 / 127) and the scale of its vector grows by 127 / 7: the same as storing with 4 bits in the first place, but for
the rare number that the two roundings move by one step. Used to test the narrow format on a context that took an hour to read.
"""
import os, shutil, sys
import numpy as np
src, dst = sys.argv[1:3]; both = len(sys.argv) < 4; os.makedirs(dst, exist_ok=True); st = np.fromfile(os.path.join(src, "state.bin"), np.int32); cap, chunk = int(st[8]), int(st[9]); assert chunk == 8448, chunk
size = os.path.getsize(os.path.join(src, "global.bin")); per = cap // 32 * chunk; heads = -(-size // per); n = (int(st[1]) + 31) // 32; new = 4352 if both else 6400
out = np.lib.format.open_memmap(os.path.join(dst, "global.tmp"), "w+", np.uint8, ((heads - 1) * (cap // 32) * new + n * new,)); f = np.memmap(os.path.join(src, "global.bin"), np.uint8, "r")
for h in range(heads):
    a = np.array(f[h * per:h * per + n * chunk]).reshape(n, chunk); o = np.zeros((n, new), np.uint8)
    sc = a[:, 8192:].copy().view(np.float32)
    for side in range(2 if both else 1):
        q = np.rint(a[:, side * 4096:(side + 1) * 4096].view(np.int8).astype(np.float32) * (7 / 127)).astype(np.int16) + 8
        o[:, side * 2048:(side + 1) * 2048] = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8); sc[:, side * 32:(side + 1) * 32] *= np.float32(127 / 7)
    if not both: o[:, 2048:6144] = a[:, 4096:8192]
    o[:, new - 256:] = sc.view(np.uint8)
    out[h * (cap // 32) * new:h * (cap // 32) * new + n * new] = o.reshape(-1)
out.flush(); del out
with open(os.path.join(dst, "global.tmp"), "rb") as g, open(os.path.join(dst, "global.bin"), "wb") as w:      # drop the .npy header
    np.lib.format.read_magic(g); np.lib.format.read_array_header_1_0(g); shutil.copyfileobj(g, w, 1 << 24)
os.remove(os.path.join(dst, "global.tmp")); st[9] = new; st.tofile(os.path.join(dst, "state.bin"))
for name in os.listdir(src):
    if name not in ("global.bin", "state.bin") and not os.path.exists(os.path.join(dst, name)): shutil.copy(os.path.join(src, name), os.path.join(dst, name))
print(f"{heads} heads, {n} chunks each: {size / 1e9:.2f} GB to {os.path.getsize(os.path.join(dst, 'global.bin')) / 1e9:.2f} GB")
