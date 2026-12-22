"""One simulated BDXL patch. Keep the optical simulation outside the decoder."""

from functools import lru_cache
from struct import pack, unpack
from zlib import crc32
import numpy as np
from scipy.ndimage import gaussian_filter
import balance_map as mapper
import balance_ldpc as ecc
from review_drift import recenter

NY, NX = 12, 170
N = NX * NY
B = 544
HEADER = 12
L = np.arange(8)
GBITS = ((L[:, None] ^ (L[:, None] >> 1)) >> np.arange(3) & 1).astype("u1")
# The interleavers are fixed for the entire format, independent of the files.
rng = np.random.default_rng(19418)
tiles = np.arange(N).reshape(3, 4, 2, 85).transpose(0, 2, 1, 3).reshape(6, 4, 85)
cols = np.arange(64) * 85 // 64
DATA = np.stack([rng.permutation(t[:, cols].ravel()) for t in tiles])
PAR = rng.permutation(tiles[:, :, np.setdiff1d(np.arange(85), cols)].ravel())
TILE = tiles.reshape(6, -1)
K = DATA.size * 3
PERM = rng.permutation(K)
INV = np.argsort(PERM)
ORDER = np.r_[DATA.ravel(), PAR]
WHITE = np.frombuffer(rng.bytes(N * 3 // 8), dtype="u1")


def gray_to_shades(x):
    g = np.asarray(x).reshape(-1, 3) @ np.array([1, 2, 4], dtype="u1")
    return (g ^ (g >> 1) ^ (g >> 2)).astype("u1")


def frame(file, budget):
    if len(file) > budget:
        raise ValueError("oversize payload")
    block = pack(">QI", len(file), crc32(file)) + file.ljust(budget, b"\0")
    return np.unpackbits(np.frombuffer(block, dtype="u1") ^ WHITE[: len(block)])


def unframe(bits, budget):
    if len(bits) != (budget + HEADER) * 8:
        return None
    block = (np.packbits(bits) ^ WHITE[: len(bits) // 8]).tobytes()
    size, check = unpack(">QI", block[:HEADER])
    file = block[HEADER : HEADER + size]
    if size > budget or any(block[HEADER + size :]) or check != crc32(file):
        return None
    return file


@lru_cache(None)
def unbalanced_order(budget):
    return np.random.default_rng(822 + budget).permutation(3 * N)


def write(file, mode="balanced", budget=B):
    bits = frame(file, budget)
    if mode == "plain":
        wire = np.empty(3 * N, dtype="u1")
        wire[unbalanced_order(budget)] = ecc.encode(bits, 3 * N)
        return gray_to_shades(wire).reshape(NY, NX)
    if mode != "balanced" or budget != B:
        raise ValueError("unsupported format")
    pieces = np.pad(bits, (0, 4)).reshape(6, mapper.capacity())
    states = np.empty(N, dtype="u1")
    labels = np.stack([mapper.encode(b) for b in pieces])
    states[DATA] = labels
    word = ecc.encode(GBITS[labels].ravel()[PERM], 3 * N)
    states[PAR] = gray_to_shades(word[K:])
    return states.reshape(NY, NX)


def unrank(labels):
    try:
        bits = np.concatenate([mapper.decode(x) for x in labels.reshape(6, 256)])
    except ValueError:
        return None
    return None if np.any(bits[-4:]) else unframe(bits[:-4], B)


def soft(z):
    """Max-log distance margins. Positive values favor zero."""
    sq = (z[:, None] - L) ** 2

    def closest(i, value):
        return sq[:, GBITS[:, i] == value].min(axis=1)

    return np.clip(
        np.column_stack([closest(i, 1) - closest(i, 0) for i in range(3)])
        / (2 * 0.24**2),
        -16,
        16,
    )


def restore(z, mode, budget, correct=True):
    llr = soft(z)
    if mode == "plain":
        k = 8 * (budget + HEADER)
        pp = llr.ravel()[unbalanced_order(budget)]
        fixed = ecc.decode(pp, k) if correct else (pp[:k] < 0).astype("u1")
        return None if fixed is None else unframe(fixed, budget)
    if mode != "balanced" or budget != B:
        raise ValueError("unsupported format")
    pp = llr[ORDER].ravel()
    pp[:K] = pp[:K][PERM]
    fixed = ecc.decode(pp, K) if correct else (pp[:K] < 0).astype("u1")
    return None if fixed is None else unrank(gray_to_shades(fixed[INV]))


def centers(z, mode):
    out = np.empty_like(z)
    for t, dots in zip(TILE, DATA):
        if mode == "balanced":
            c = np.sort(z[dots]).reshape(8, 32).mean(axis=1)
            out[t] = np.interp(z[t], c, L)
        else:
            out[t] = recenter(z[t], 8, minimum=12)
    return out


def sorted_only(z):
    order = np.argsort(z[DATA], axis=1)
    return unrank((np.argsort(order, axis=1) // 32).astype("u1"))


def attempts(z, mode):
    local = centers(z, mode)
    yield "local", local
    # Use the average error of nearby marks to estimate smoothly varying drift.
    residual = local - np.rint(local).clip(0, 7)
    yield (
        "smooth",
        local
        - gaussian_filter(residual.reshape(NY, NX), (0.8, 6), mode="reflect").ravel(),
    )
    yield "patch", recenter(z, 8)
    yield "fixed", z


def read(z, mode="balanced", budget=B):
    z = np.asarray(z, dtype=float).reshape(N)
    if not np.all(np.isfinite(z)):
        return None, "failed"
    for name, values in attempts(z, mode):
        file = restore(values, mode, budget)
        if file is not None:
            return file, name
    return None, "failed"
