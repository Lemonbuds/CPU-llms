"""Builds the vocabulary head of cert.h for any BF16 output matrix and a sample of final states.

Only the speed depends on the sample: the gauge fitted to it is applied to the rows through its exact inverse, so the
bound, as far as it goes (README.md), does not depend on the query. To check a build, compare its decisions with the argmax of the full float64 product (check_head.py).
"""
import ctypes as C, math, time
import numpy as np
import torch
from scipy.linalg import qr, solve
from scipy.stats import norm

TAIL = 2 * math.e ** 3 / 9                                   # Pinelis: P(Rademacher-type sum > x) <= TAIL * Q(x)
P_ = lambda a: a.ctypes.data_as(C.c_void_p)


def tail(delta):
    return float(norm.isf(delta / TAIL))


def codebook(g, n=120000, sweeps=40, seed=0):
    """32 words of g coordinates for a Gaussian source, used with both signs (Lloyd iterations). Returns g x 32."""
    r = torch.Generator().manual_seed(seed); x = torch.randn(n, g, generator=r); c = x[torch.randperm(n, generator=r)[:32]].clone()
    for _ in range(sweeps):
        p = x @ c.T; h = 0.5 * c.square().sum(1); a = (p.abs() - h).argmax(1); s = p.gather(1, a[:, None])[:, 0].sign()
        c = torch.zeros(32, g).index_add_(0, a, x * s[:, None]) / torch.bincount(a, minlength=32).clamp(min=1)[:, None]
    return c.T.contiguous().numpy().astype(np.float32)


def bf16_round(a):
    """Nearest BF16 numbers, as uint16."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32); return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_rows(E, a, b, dtype=torch.float32):
    return torch.from_numpy((np.asarray(E[a:b], np.uint32) << 16).view(np.float32)).to(dtype)


def moments(E, C_):
    """Mean row, second moment of the centred rows, second moment of the sample states."""
    V, d = E.shape; mu = torch.zeros(d, dtype=torch.float64); M = torch.zeros(d, d); S = torch.zeros(d, d)
    for i in range(0, V, 8192): mu += bf16_rows(E, i, min(i + 8192, V)).double().sum(0)
    mu /= V
    for i in range(0, V, 8192): x = bf16_rows(E, i, min(i + 8192, V)) - mu.float(); M += x.T @ x
    for i in range(0, len(C_), 4096): x = torch.from_numpy(np.ascontiguousarray(C_[i:i + 4096], np.float32)); S += x.T @ x
    return mu, M / V, S / len(C_)


def fit(E, sample, ranks=(128,), ridge=1e-3, log=print):
    """Mean row and, for every k in ranks, a gauge G = a (I + k rank-one terms) that nearly minimises E|G x|^2 E|G^-1 h|^2.

    The unrestricted minimiser is G^2 = M^-1/2 (M^1/2 S M^1/2)^1/2 M^-1/2. Keep the k eigenvectors whose eigenvalue is
    furthest from the median in log scale and give the rest one common factor. Returns dict(mu, size, k -> (U, uc, a)) with
    G^-1 = (I + U' diag(uc) U) / a.
    """
    t0 = time.time(); mu, M, S = moments(E, sample); log(f"moments {time.time() - t0:.0f} s"); d = len(M); size = math.sqrt(torch.trace(M).item() / d)
    M.diagonal().add_(1e-5 * torch.trace(M).item() / d); S.diagonal().add_(ridge * torch.trace(S).item() / d)
    L = torch.linalg.cholesky(M); w, W = torch.linalg.eigh(L.T @ S @ L); Y = torch.linalg.solve_triangular(L.T, W * w.clamp(min=0).pow(0.25), upper=True); del W, L
    a2, U = torch.linalg.eigh(Y @ Y.T); del Y; lw = a2.clamp(min=1e-30).log(); order = (lw - lw.median()).abs().argsort(descending=True)
    s, m = (U * (S @ U)).sum(0).double(), (U * (M @ U)).sum(0).double(); out = dict(mu=mu.numpy(), size=size)
    for k in ranks:
        keep, rest = order[:k], order[k:]; a = (s[rest].sum() / m[rest].sum()).sqrt().item(); out[k] = (U[:, keep].T.double().numpy(), (a2[keep].double().numpy() / a) ** -0.5 - 1, math.sqrt(a))
    log(f"gauge {time.time() - t0:.0f} s"); return out


class Head:
    """One encoded output matrix. E is V x d BF16 (uint16) and must stay alive; `lib` is the library with cert.h in it.
    gauge comes from `fit`."""

    def __init__(self, lib, pool, E, gauge, s, g, k, planes, threads=4, delta=(0.7e-12, 0.1e-12), seed=None, log=print):
        """s: rotation block, g: coordinates per 6-bit index, k: rank of the gauge, planes: 64-byte lines per row in each
        bit plane, delta: the chance aimed at that the bound of stage 1, or of any one plane, fails for a given query."""
        t0 = time.time(); V, d = E.shape; m = d // s; self.lib, self.pool, self.E, self.V, self.d = lib, pool, E, V, d
        assert d % s == 0 and s % g == 0 and d // g % 4 == 0 and s % 64 == 0 and all(64 < 512 * n <= d + 511 for n in planes)
        self.mu, size, (U, uc, a) = gauge["mu"], gauge["size"], gauge[k]
        rng = np.random.default_rng(np.random.SeedSequence(seed))            # private: fresh entropy unless a seed is given
        sg = rng.integers(0, 2, d) * 2.0 - 1; Ub = bf16_round(U * sg); Uf = (Ub.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        mix = qr(rng.standard_normal((m, m)))[0]; mix_f = mix.astype(np.float32); eps = 0.0; P16 = np.empty((m, s, s), np.float16)
        P = np.empty((m, s, s))
        for b in range(m):
            q, r = qr(rng.standard_normal((s, s))); P[b] = q * np.sign(np.diag(r)); P16[b] = P[b]; eps = max(eps, np.linalg.norm(P16[b].astype(np.float64) - P[b], 2))
        # q = P' mix (I + U' uc U) (sg / a) h, so X = P' mix (I + U' uc U)^-1 (sg a) (e - mu); then rows are scaled to unit size
        z = a * size                                        # typical size of a row coordinate
        dg = (sg / a * z).astype(np.float32); inv = sg * a / z; uc32 = uc.astype(np.float32); K = np.diag(1 / uc32.astype(np.float64)) + Uf @ Uf.T
        back = solve(K, Uf)                                                 # Woodbury: (I + U' C U)^-1 = I - U' K^-1 U
        # plane bits walk through the coordinates block by block in turn, so every plane takes an equal share of each block
        cb = codebook(g); walk = np.arange(d).reshape(m, s).T.ravel(); perm, at = [], 0
        for n in planes:
            q = np.full(512 * n, -1, np.int32); c = min(512 * n - 64, d); q[64:64 + c] = walk[(at + np.arange(c)) % d]; at += c; perm.append(q)
        perm = np.concatenate(perm) if planes else np.zeros(0, np.int32); du = np.minimum(rng.random(d // g + len(perm)).astype(np.float32), np.float32(1 - 2 ** -12)); lines = np.array(planes, np.int32)
        self.planes, self.eps = tuple(planes), eps; f = C.c_float; lib.cert_new.restype = C.c_void_p
        self.c = C.c_void_p(lib.cert_new(V, d, s, g, k, len(planes), P_(lines), P_(E), P_(self.mu), P_(dg), P_(Ub), P_(uc32), P_(mix_f), P_(P16), P_(cb), P_(perm), P_(du), f(tail(delta[0])), f(tail(delta[1])), f(eps), threads))
        self.map = (inv, Uf, back, mix, P); cos = np.zeros(len(planes) + 1); self.cos2 = cos * 0
        for i in range(0, V, 8192):
            X = self.rows(i, min(i + 8192, V)); lib.cert_encode(self.c, pool, P_(X), i, len(X), P_(cos)); self.cos2 += cos * len(X) / V
        self.build_s = time.time() - t0; self.stage1_bytes = (V + 63) // 64 * (d // g // 4 * 192 + 256); self.code_bytes = self.stage1_bytes + V * 64 * sum(planes)
        log(f"encoded in {self.build_s:.0f} s; cos2 after each stage {self.cos2.round(4).tolist()}; rounding of P {eps:.1e}; codes {self.code_bytes / 1e6:.0f} MB")

    def rows(self, a, b):
        """Transformed rows a..b as float32, computed in float64."""
        inv, Uf, back, mix, P = self.map; m, s, _ = P.shape
        x = (bf16_rows(self.E, a, b, torch.float64) - torch.from_numpy(self.mu)) * torch.from_numpy(inv); x -= (x @ torch.from_numpy(Uf).T) @ torch.from_numpy(back)
        x = torch.einsum("oe,nei->noi", torch.from_numpy(mix), x.reshape(b - a, m, s))
        return np.ascontiguousarray(torch.einsum("noi,oij->noj", x, torch.from_numpy(P)).reshape(b - a, -1).float().numpy())

    def run(self, H, hints=None):
        """Token ids, ms, and per decision: bytes read, rows left after stage 1, rows scored exactly."""
        H = np.ascontiguousarray(H, np.float32); n = len(H); out = np.empty(n, np.int32); ms = np.empty(n); info = np.empty((n, 3))
        hi = None if hints is None else np.ascontiguousarray(hints, np.int32)
        self.lib.cert_run(self.c, self.pool, P_(H), n, None if hi is None else P_(hi), P_(out), P_(ms), P_(info)); return out, ms, info
