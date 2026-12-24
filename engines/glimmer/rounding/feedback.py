"""Rounding of a matrix with error feedback (GPTQ) and coordinate descent, and the fit of its weights to inputs that are not those of the original any more.

A matrix is [outputs, inputs]; H is the mean of x x^T over the calibration tokens, x its inputs."""
import ctypes

import numpy as np
import torch
from scipy.linalg import lapack

from passes import BF16, THREADS, here, products, products8

P, L, I = ctypes.c_void_p, ctypes.c_long, ctypes.c_int
pairs = ctypes.CDLL(str(here / "libpairs.so")).pairs
pairs.argtypes = [P, L, L, P, P, L, I, P, P, P, P, I, I, I, I]
pairs.restype = ctypes.c_double
levels = ctypes.CDLL(str(here / "liblevels.so")).singles
levels.argtypes = [P, L, L, P, I, P, P, P, P, I, I]
levels.restype = ctypes.c_double
refine = ctypes.CDLL(str(here / "librefine.so"))
refine.refine_levels.argtypes = [P, P, L, P, P, L, P, P, P, I, I]
refine.refine_pairs.argtypes = [P, P, L, P, P, P, L, L, P, P, P, I, I]
refine.errors_to_tiles.argtypes = [P, L, L, L, L, P, I]
refine.slopes.argtypes = [P, L, L, P, L, P, I]
GROUP = 256                                         # inputs that share a scale
KEPT = 4                                            # candidates for scale and offset that are followed to the end
BOOK = torch.tensor([int(v) for v in (here.parent / "src/pairs.inc").read_text().replace("\n", " ").split(",") if v.strip()], dtype=torch.uint8)      # 64 pairs of values


def reversed_(h):
    """Both axes reversed, in place."""
    flat = h.view(-1)
    n, step = len(flat), 1 << 24
    for a in range(0, n // 2, step):
        b = min(step, n // 2 - a)
        x, y = flat[a:a + b].flip(0), flat[n - a - b:n - a].flip(0)
        flat[a:a + b], flat[n - a - b:n - a] = y, x
    return h


def in_place(routine, h, **options):
    """A LAPACK routine on the memory of h, whose rows are LAPACK's columns."""
    c = h.numpy().T
    r = routine(c, **options)
    if r[-1] != 0 or not np.shares_memory(r[0], c):
        raise ArithmeticError(f"LAPACK: {r[-1]}")


def factor_(h, damp):
    """The upper triangular U with (h + damp)^-1 = U^T U, in the memory of h. damp: share of the mean of the diagonal."""
    d = torch.diagonal(h).clone()
    reversed_(h)
    torch.diagonal(h).copy_(d.flip(0) + damp * d.mean())
    in_place(lapack.spotrf, h, lower=0, overwrite_a=1, clean=1)
    in_place(lapack.strtri, h, lower=0, overwrite_c=1)
    return reversed_(h)


def ridge(h, c, strength):
    """c^T (h + strength * diagonal of h)^-1, for c [inputs, outputs]. h is the same afterwards."""
    d = torch.diagonal(h).clone()
    torch.diagonal(h).copy_(d * (1 + strength) + 1e-3 * d.mean())
    x = c.T.contiguous()
    in_place(lapack.spotrf, h, lower=0, overwrite_a=1, clean=0)
    b = x.numpy().T
    r, info = lapack.spotrs(h.numpy().T, b, lower=0, overwrite_b=1)
    if info != 0 or not np.shares_memory(r, b):
        raise ArithmeticError(f"LAPACK: {info}")
    products8.mirror(h.data_ptr(), len(h), THREADS)
    torch.diagonal(h).copy_(d)
    return x


def explained(x, y, fit):
    """The share of y, summed squares over held-out tokens, that x fit^T gives."""
    rest = all_ = 0.0
    for i in range(0, len(x), 1024):
        target = y[i:i + 1024].float()
        all_ += float(target.pow(2).sum())
        rest += float((target - x[i:i + 1024].float() @ fit.T).pow_(2).sum())
    return 1 - rest / all_ if all_ else 0.0


def unexplained(u, x):
    """By group of inputs, the squared part of every input that those after it do not give: on the held-out inputs x, and on the calibration texts. This times
    the mean squared rounding error of a group is what the rounding costs at the output."""
    v = torch.zeros(len(u))
    for i in range(0, len(x), 1024):
        v += (x[i:i + 1024].float() @ u.T).pow_(2).sum(0)
    c = 1 / torch.diagonal(u) ** 2
    return (c * v / len(x)).view(-1, GROUP).sum(1), c.view(-1, GROUP).sum(1)


def missed(weights, values, x):
    """The squared error at the output of the inputs x when `values` take the place of `weights`, summed over the outputs."""
    change = values - weights
    return sum(float((part.float() @ change.T).pow_(2).sum()) for part in x.split(512)) / len(x)


def mean_square(weights):
    """[outputs, groups]"""
    return weights.view(len(weights), -1, GROUP).pow(2).sum(2) / GROUP


def rounded(weights, u, fine, apart=16):
    """The matrix with its first `fine` groups of inputs in 16 even levels (4 bits a weight) and the others in pairs from the book (3 bits; the outputs n and
    n + apart make a pair). The error of every input is made up for by the inputs after it.

    Returns the values, and codes, scales and offsets of both parts as the engine's encoder takes them."""
    w = weights.clone().contiguous()
    n, k = w.shape
    coarse, short = k // GROUP - fine, torch.int16
    even = [torch.empty(fine, n, GROUP, dtype=torch.uint8), torch.empty(fine, n, dtype=short), torch.empty(fine, n, dtype=short)]
    pair = [torch.empty(coarse, n // 2, GROUP, dtype=torch.uint8), torch.empty(coarse, n // 2, 2, dtype=short), torch.empty(coarse, n // 2, 2, dtype=short)]
    error = torch.zeros(n, GROUP)
    for g in range(k // GROUP):
        a = GROUP * g
        e = a + GROUP
        inner = u[a:e, a:e].contiguous()
        where = w.data_ptr() + 4 * a, n, k, inner.data_ptr()
        if g < fine:
            levels(*where, 1, *(x[g].data_ptr() for x in even), error.data_ptr(), THREADS, 1)
        else:
            pairs(*where, BOOK.data_ptr(), apart, 1, *(x[g - fine].data_ptr() for x in pair), error.data_ptr(), THREADS, 0, 1, 1)
        if e < k:
            w[:, e:].addmm_(error, u[a:e, e:], alpha=-1)
    return w, even, pair


def refined(weights, values, h, damp, even, pair, apart=16, sweeps=4, rounds=2):
    """Coordinate descent from the result of `rounded`: every weight is chosen again for the errors of all the others, `sweeps` times over the matrix. The values,
    codes and scales change in place; h and damp as they were for `factor_`, but h before that."""
    n, k = weights.shape
    fine, diagonal, start = len(even[0]), torch.diagonal(h), torch.diagonal(h).clone()
    diagonal += damp * start.mean()
    moments = torch.empty(2, k * k, dtype=BF16)       # h as the sum of two BF16 matrices, ready for products
    for a in range(0, k, GROUP):
        x = h[a:a + GROUP]
        high = x.to(BF16)
        for part, y in zip(moments, (high, (x - high.float()).to(BF16))):
            products.pack(y.data_ptr(), GROUP, k, part.data_ptr() + 2 * a * k, THREADS)
    error, slope, parts = values.sub_(weights), torch.empty(n, GROUP), torch.empty(2, n * k, dtype=BF16)
    refine.errors_to_tiles(error.data_ptr(), n, k, 0, k, parts.data_ptr(), THREADS)
    for _ in range(sweeps):
        for g in range(k // GROUP):
            a, e = GROUP * g, GROUP * (g + 1)
            refine.slopes(parts.data_ptr(), n, k, moments.data_ptr(), a, slope.data_ptr(), THREADS)
            inner = h[a:e, a:e].contiguous()
            where = weights.data_ptr() + 4 * a, error.data_ptr() + 4 * a, k, slope.data_ptr(), inner.data_ptr()
            if g < fine:
                refine.refine_levels(*where, n, *(x[g].data_ptr() for x in even), rounds, THREADS)
            else:
                refine.refine_pairs(*where, BOOK.data_ptr(), n, apart, *(x[g - fine].data_ptr() for x in pair), rounds, THREADS)
            refine.errors_to_tiles(error.data_ptr(), n, k, a, e, parts.data_ptr(), THREADS)
    diagonal.copy_(start)
    return error.add_(weights)
