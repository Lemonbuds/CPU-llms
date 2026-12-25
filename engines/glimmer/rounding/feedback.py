"""Rounding of a matrix to a trellis code with error feedback, and the fit of its weights to inputs that are not those of the original any more.

A matrix is [outputs, inputs]; H is the mean of x x^T over the calibration tokens, x its inputs. `rounded` and `refined` want all of them mixed (passes.py)."""
import ctypes

import numpy as np
import torch
from scipy.linalg import lapack

from passes import BF16, THREADS, here, products, products8

P, L, I = ctypes.c_void_p, ctypes.c_long, ctypes.c_int
trellis = ctypes.CDLL(str(here / "libtrellis.so")).trellis
trellis.argtypes = [P, L, L, P, P, I, L, I, P, I, I, P, P, I]
trellis.restype = ctypes.c_double
slopes = ctypes.CDLL(str(here / "libslopes.so"))
slopes.errors_to_tiles.argtypes = [P, L, L, L, L, P, I]
slopes.slopes.argtypes = [P, L, L, P, L, P, I]
GROUP = 256                                         # inputs that share a scale
CHAINS = [4 * i + chain for chain in range(4) for i in range(GROUP // 4)]       # the inputs of a group in the order of the code
_numbers = np.array([int(v) for v in (here.parent / "src/trellis.inc").read_text().replace("\n", " ").split(",") if v.strip()], np.float32)
TABLES = {4: _numbers[:32], 3: _numbers[32:]}
# The survivors of a search, and the scales that it is tried with, as multiples of the one with which all values of the code have the energy of the weights. What
# is best differs by row. Twice the scales leave 1% less error
SURVIVORS, SCALES = {4: 16, 3: 32}, {4: (1.05, 1.15, 1.25, 1.35, 1.45), 3: (1.05, 1.15, 1.25, 1.35)}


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
    """By group of inputs, the squared part of every input that those after it do not give, on the held-out inputs x. This times the mean squared rounding error of
    a group is what the rounding costs at the output."""
    v = torch.zeros(len(u))
    for i in range(0, len(x), 1024):
        v += (x[i:i + 1024].float() @ u.T).pow_(2).sum(0)
    return (v / len(x) / torch.diagonal(u) ** 2).view(-1, GROUP).sum(1)


def missed(weights, values, x):
    """The squared error at the output of the inputs x when `values` take the place of `weights`, summed over the outputs."""
    change = values - weights
    return sum(float((part.float() @ change.T).pow_(2).sum()) for part in x.split(512)) / len(x)


def mean_square(weights):
    """[outputs, groups]"""
    return weights.view(len(weights), -1, GROUP).pow(2).sum(2) / GROUP


def chains(s):
    """The upper triangular V with V^T V = s, for the inputs in the order of the code."""
    return torch.linalg.cholesky(s[CHAINS][:, CHAINS], upper=True).float().contiguous()


def search(x, v, symbols, scales, apart, tries=None):
    """The wanted weights x of a group become values of the code, with the least error that is found in the measure v. symbols, scales: where the choice goes. With
    `tries` it is a choice already, and these multiples of its scales are tried."""
    bits = 4 if scales.dim() == 1 else 3
    scale = np.array(tries or SCALES[bits], np.float32)
    trellis(x.data_ptr(), x.stride(0), len(x), v.data_ptr(), TABLES[bits].ctypes.data, bits, apart, SURVIVORS[bits], scale.ctypes.data, len(scale), bool(tries),
            symbols.data_ptr(), scales.data_ptr(), THREADS)


def rounded(weights, u, fine, apart=16):
    """The matrix with its first `fine` groups of inputs in the code of 4 bits a weight and the others in that of 3 bits, where the outputs n and n + apart share
    their symbols. The error of every input is made up for by the inputs after it.

    Returns the values, and symbols and scales of both parts as the engine's encoder takes them."""
    w = weights.clone().contiguous()
    n, k = w.shape
    rest = k // GROUP - fine
    four = torch.empty(fine, n, GROUP, dtype=torch.uint8), torch.empty(fine, n, dtype=torch.int16)
    three = torch.empty(rest, n // 2, GROUP, dtype=torch.uint8), torch.empty(rest, n // 2, 2, dtype=torch.int16)
    for g in range(k // GROUP):
        a, e = GROUP * g, GROUP * (g + 1)
        inner, wanted = u[a:e, a:e].double(), w[:, a:e].clone()
        search(w[:, a:e], chains(inner.T @ inner), *(x[g] if g < fine else y[g - fine] for x, y in zip(four, three)), apart)
        if e < k:
            error = (wanted - w[:, a:e]) @ torch.linalg.solve_triangular(inner, torch.eye(GROUP, dtype=torch.double), upper=True).float()
            w[:, e:].addmm_(error, u[a:e, e:], alpha=-1)
    return w, four, three


def refined(weights, values, h, damp, four, three, apart=16):
    """From the result of `rounded`: every group is searched once more, now for the errors of all the others. That leaves 2% less error with the many inputs of
    down, and half a percent less elsewhere. The symbols and scales change in place; h and damp as they were for `factor_`, but h before that."""
    n, k = weights.shape
    fine, diagonal, start = len(four[0]), torch.diagonal(h), torch.diagonal(h).clone()
    diagonal += damp * start.mean()
    moments = torch.empty(2, k * k, dtype=BF16)       # h as the sum of two BF16 matrices, ready for products
    for a in range(0, k, GROUP):
        x = h[a:a + GROUP]
        high = x.to(BF16)
        for part, y in zip(moments, (high, (x - high.float()).to(BF16))):
            products.pack(y.data_ptr(), GROUP, k, part.data_ptr() + 2 * a * k, THREADS)
    error, slope, parts = values.sub_(weights), torch.empty(n, GROUP), torch.empty(2, n * k, dtype=BF16)
    slopes.errors_to_tiles(error.data_ptr(), n, k, 0, k, parts.data_ptr(), THREADS)
    for g in range(k // GROUP):
        a, e = GROUP * g, GROUP * (g + 1)
        slopes.slopes(parts.data_ptr(), n, k, moments.data_ptr(), a, slope.data_ptr(), THREADS)
        inverse = torch.linalg.inv(h[a:e, a:e].double())
        x = weights[:, a:e] + error[:, a:e] - slope @ inverse.float()          # what would be best here
        search(x, chains((inverse + inverse.T) / 2), *(x[g] if g < fine else y[g - fine] for x, y in zip(four, three)), apart, tries=(1,))
        error[:, a:e] = x - weights[:, a:e]
        slopes.errors_to_tiles(error.data_ptr(), n, k, a, e, parts.data_ptr(), THREADS)
    diagonal.copy_(start)
    return error.add_(weights)
