"""Blind 32-shade decoder using calibrated per-shade likelihoods and tile counts."""

from struct import unpack
from zlib import crc32
import numpy as np
from scipy.ndimage import gaussian_filter1d

import balance_codec as base
import balance_ldpc as ecc
import balance_map as mapper
from shade_codec import Codec

C = Codec(32)
BITS = C.gray.astype(float)
TARGET = np.arange(1, 32) * 8


def soft_train(known, estimates):
    """Fit only the public training patch. Shrink sparse class estimates."""
    x = np.asarray(estimates, dtype=float).reshape(12, 170)
    y = np.asarray(known).reshape(12, 170)
    row = np.mean(x - y, axis=1)
    offset = 0.9 * (row - row.mean()).repeat(170)
    flat = y.ravel().astype(int)
    values = x.ravel() - offset
    count = np.bincount(flat, minlength=32)
    center = (np.bincount(flat, values, minlength=32) + 12 * C.l) / (count + 12)
    sq = (values - center[flat]) ** 2
    var = np.bincount(flat, sq, minlength=32) / np.maximum(count, 1)
    var = 0.35 * var + 0.65 * gaussian_filter1d(var, 1.0)
    return center, np.sqrt(np.maximum(var, 0.14**2)), offset


def _prob(loglike):
    a = np.exp(loglike - loglike.max(axis=1, keepdims=True))
    return a / a.sum(axis=1, keepdims=True)


def _counts(probs):
    """Cavity approximation for the number of data sites below each threshold."""
    cdf = np.cumsum(probs[base.DATA], axis=2)[:, :, :-1]
    var = cdf * (1.0 - cdf)
    # The other 255 sites must contribute target-1 if this site is below
    # the split, or target otherwise. Approximate that count as Gaussian.
    span = var.sum(axis=1, keepdims=True) - var
    gap = TARGET - 0.5 - (cdf.sum(axis=1, keepdims=True) - cdf)
    adjust = np.clip(gap / np.maximum(0.15, span), -5.0, 5.0)
    shift = np.zeros_like(probs)
    shift[base.DATA.ravel(), 1:] = -np.cumsum(adjust, axis=2).reshape(-1, 31)
    return shift


def _finish(fixed):
    words = C.to_labels(fixed[C.inv]).reshape(6, 256)
    try:
        bits = np.concatenate([mapper.decode(w, 32) for w in words])
    except ValueError:
        return None
    n = (C.b + 12) * 8
    if bits[n:].any():
        return None
    block = (np.packbits(bits[:n]) ^ C.white).tobytes()
    length, check = unpack(">QI", block[:12])
    payload = block[12:]
    return payload if length == len(payload) and check == crc32(payload) else None


def _margins(probs):
    p1 = np.einsum("ij,jk->ik", probs, BITS).clip(1e-10, 1 - 1e-10)
    return np.log1p(-p1) - np.log(p1)


def _ordered(scores):
    raw = scores[base.ORDER].ravel()
    raw[: C.k] = raw[: C.k][C.perm]
    return raw


def _physical(raw):
    u = raw.copy()
    u[: C.k] = u[: C.k][C.inv]
    scores = np.empty((base.N, 5))
    scores[base.ORDER] = u.reshape(-1, 5)
    return scores


def soft_read(rx, z):
    """Return a full patch or None. No expected payload or labels required."""
    center, sd, offset = rx
    values = np.asarray(z, dtype=float).reshape(-1) - offset
    if not np.all(np.isfinite(values)):
        return None
    logp = -0.5 * ((values[:, None] - center) / sd) ** 2 - np.log(sd)
    extra = np.zeros_like(logp)
    graph = ecc._graph(C.k, C.n)
    for steps in (15, 18, 30):
        counts = _counts(_prob(logp + extra))
        scores = _margins(_prob(logp + counts * 0.78))
        llr = _ordered(scores)
        post = llr.copy()
        if ecc._iterate(post, *graph, steps):
            return _finish((post[: C.k] < 0).astype("u1"))
        extrinsic = _physical(post - llr).clip(-8.0, 8.0)
        extra = -np.einsum("ij,kj->ik", extrinsic, BITS)
    return None
