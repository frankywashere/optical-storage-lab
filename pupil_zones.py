"""Equal area ring integration. Each ring has its own radial quadrature."""

from functools import lru_cache
import numpy as np
from scipy.special import j1, roots_legendre
from medium import NA, WL


@lru_cache(maxsize=None)
def nodes(order):
    q, w = roots_legendre(max(2, (order + 2) // 3))
    t, h = roots_legendre(order)
    theta = (t + 1) * np.pi / 4
    edges = np.sqrt(np.arange(5) / 4)
    X, Y, W = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        r = (q + 1) * (b - a) / 2 + a
        for sign in (-1, 1):
            X.append(np.outer(r, sign * np.cos(theta)).ravel())
            Y.append(np.outer(r, np.sin(theta)).ravel())
            W.append(np.outer(r * w * (b - a), h).ravel() / 8)
    return np.concatenate(X), np.concatenate(Y), np.array(W).reshape(4, -1)


def pupil_transfer(x, y, area, order):
    u, v, _ = nodes(order)
    f = NA / WL
    z = 2 * np.pi * f * np.hypot(x, y)
    airy = np.divide(2 * j1(z), z, out=np.ones_like(z), where=z != 0)
    phase = 2 * np.pi * f * (x[..., None] * u + y[..., None] * v)
    return (np.pi * f * f * area * airy)[..., None] * np.exp(-1j * phase)


def integrate(values, weights):
    parts = values.reshape(*values.shape[:-1], 2, 4, -1)
    return np.einsum("...kij,ij->...i", parts, weights)
