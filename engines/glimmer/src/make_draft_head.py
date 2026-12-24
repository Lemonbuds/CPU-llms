"""The drafter's small output matrix, `draft_head.bin`: for finding in a millisecond the few hundred words that are worth an exact score.

usage: make_draft_head.py HEAD.safetensors MOMENTS.npy OUT.bin [THREADS]

HEAD: lm_head.weight of the model in BF16. MOMENTS: [6656, 6656], the mean of h h' over the drafter's last hidden states h on texts of many kinds, each h
divided by its root mean square. All words are kept, but in the 832 directions that carry most of the energy of their scores on such states (95%), 8 bits
a number for the first 128 directions and 4 for the others: 98 MB instead of 689. What all words have in common is left out, it does not change their order.

The file: a page with the sizes; the projection, BF16, [52 columns of 16][3328 pairs of inputs][16][2], which also carries the scale of every block of 64
directions; then for every 64 words 30976 bytes: for each of the 13 blocks four tiles of 16 words, [16][words][4 directions], where a byte of a 4-bit block
holds two numbers plus 8 (the low half is that of the even line of the tile, the high half that of the line after it), and at the end their 64 scales."""
import sys, time
import numpy as np, torch
from safetensors import safe_open

V, D, R, WIDE, BF = 202048, 6656, 832, 2, torch.bfloat16; N = R // 64; t0 = time.time()
torch.set_grad_enabled(False); torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 4); torch.manual_seed(1)
W = safe_open(sys.argv[1], "pt").get_slice("lm_head.weight"); say = lambda *a: print(f"{time.time() - t0:4.0f} s ", *a, flush=True)


def basis():
    """rows [D, R], states [D, R], mean row: score(word, h) is about (word - mean) @ rows @ (h @ states)."""
    H, m = torch.zeros(D, D), torch.zeros(D, dtype=torch.float64)
    for a in range(0, V, 16384): w = W[a:a + 16384].contiguous(); H += (w.T.contiguous() @ w).float(); m += w.float().sum(0).double()
    m = (m / V).float(); H -= V * torch.outer(m, m); C = torch.from_numpy(np.load(sys.argv[2])); C.diagonal().add_(.02 * float(C.diagonal().mean()))
    L = torch.linalg.cholesky(C); M = L.T @ (H @ L); del H, C; Q = torch.linalg.qr(torch.randn(D, R + 136))[0]; say("moments")
    for _ in range(5): Q = torch.linalg.qr(M @ Q)[0]                              # the main directions of the scores of all words on such states
    S, U = torch.linalg.eigh(Q.T @ M @ Q); U = (Q @ U.flip(1))[:, :R]; say(f"{float(S.flip(0)[:R].sum() / M.diagonal().sum()):.4f} of the energy")
    return L @ U, torch.linalg.solve_triangular(L.T, U, upper=True), m


rows, states, mean = basis(); shift = mean @ rows; piece = lambda a, n=8192: (W[a:a + n].contiguous() @ rows.to(BF)).float() - shift
f = torch.stack([piece(a).view(-1, N, 64).pow(2).mean((0, 2)) for a in range(0, V, 40960)]).mean(0).sqrt(); g = torch.tensor([1.] * WIDE + [16.] * (N - WIDE))        # a 4-bit step is worth 16 of the 8-bit ones
with open(sys.argv[3], "wb") as o:
    o.write(np.array([0x31444844, V, D, R, WIDE], np.int32).tobytes().ljust(4096, b"\0"))
    p = (states.view(D, N, 64) * (f * g)[None, :, None]).reshape(D // 2, 2, R // 16, 16).permute(2, 0, 3, 1).contiguous(); o.write(p.to(BF).view(torch.int16).numpy().tobytes())
    for a in range(0, V, 8192):
        x = piece(a).view(-1, N, 64) / f[:, None]; s = x[:, :WIDE].abs().amax((1, 2)) / 127; top = torch.tensor([127.] * WIDE + [7.] * (N - WIDE))[:, None]
        k = torch.round(x / (s[:, None, None] * g[:, None])); k = torch.maximum(torch.minimum(k, top), -top).to(torch.int8)
        k = k.view(-1, 4, 16, N, 16, 4).permute(0, 3, 1, 4, 2, 5).reshape(-1, N, 4, 16, 64).numpy(); wide, slim = k[:, :WIDE], (k[:, WIDE:] + 8).astype(np.uint8)
        slim = slim[:, :, :, 0::2] | slim[:, :, :, 1::2] << 4; n = len(k); o.write(np.concatenate([wide.reshape(n, -1).view(np.uint8), slim.reshape(n, -1), s.view(n, 64).numpy().view(np.uint8).reshape(n, -1)], 1).tobytes())
say("written")
