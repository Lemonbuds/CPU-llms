#!/usr/bin/env python3
"""A context saved with the 8-bit cache that has a scale for every slot -> the cache of far.h (one grid for each dimension and head, units of 64 slots).

  python convert_far.py --dir CONTEXT --grids GRIDS --out FILE [--context 131072]

GRIDS: float32 [26][4][128] (far_tool grids). Writes FILE: for each of the 26 heads the units of all slots, [units][16384] int8.
The numbers are rounded a second time, which the measure against the old arithmetic does not see (long/README.md).
"""
import argparse, os, numpy as np
HD, SL = 128, 64
def places():
    s = np.arange(SL)[:, None]; i = np.arange(HD)[None]
    key = s // 16 * 2048 + i // 64 * 1024 + i % 64 // 4 * 64 + s % 16 * 4 + i % 4
    val = SL * HD + i // 16 * 1024 + (s // 4 % 4 * 4 + s // 16) * 64 + i % 16 * 4 + s % 4
    return key, val
def old_places():
    s = np.arange(32)[:, None]; i = np.arange(HD)[None]; return s // 16 * 2048 + i // 4 * 64 + s % 16 * 4 + (i & 3), s // 2 * 256 + 2 * i + s % 2
def decode(chunks):                                                                # [n][8448] int8 -> keys, values [n * 32][128] float32
    kp, vp = old_places(); sc = chunks[:, 8192:].copy().view(np.float32).reshape(-1, 64)
    return (chunks[:, :4096][:, kp].astype(np.float32) * sc[:, :32, None]).reshape(-1, HD), (chunks[:, 4096:8192][:, vp].astype(np.float32) * sc[:, 32:, None]).reshape(-1, HD)
def units(k, v, g):                                                                # as far.h put(): [n][128] float32 -> [n / 64][16384] int8 (n is filled up with zeros)
    n = len(k); m = -(-n // SL) * SL; key, val = places(); r = lambda x: np.clip(np.rint(x), -127, 127).astype(np.int8)
    K = np.zeros((m, HD), np.int8); V = np.zeros((m, HD), np.int8); K[:n] = r((k - g[3]) * g[1]); V[:n] = r(v * g[2]); u = np.zeros((m // SL, 2 * SL * HD), np.int8)
    u[:, key.ravel()] = K.reshape(-1, SL * HD); u[:, val.ravel()] = V.reshape(-1, SL * HD); return u
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--grids", required=True); ap.add_argument("--out", required=True); ap.add_argument("--context", type=int, default=131072); a = ap.parse_args()
    n = len(np.load(os.path.join(a.dir, "tokens.npy"))); G = np.fromfile(a.grids, np.float32).reshape(-1, 4, HD); head = a.context // 32 * 8448; mm = np.memmap(os.path.join(a.dir, "global.bin"), np.int8, "r"); N = -(-n // 32); clipped = 0
    with open(a.out, "wb") as f:
        for h in range(len(G)):
            k, v = decode(np.array(mm[h * head:h * head + N * 8448]).reshape(N, 8448)); k, v = k[:n], v[:n]; g = G[h]
            clipped += int((np.abs((k - g[3]) * g[1]) > 127.5).sum() + (np.abs(v * g[2]) > 127.5).sum()); units(k, v, g).tofile(f)
    print(n, "slots,", len(G), "heads; numbers beyond the grid:", clipped)
