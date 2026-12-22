"""Additional code rates using confidence.py's same three-check construction."""

from functools import lru_cache
import numpy as np
import packet

# Seven full outer words per block align to a 32 KiB file (147 outer words).
K = 7 * packet.N * 8
ROWS = 3


@lru_cache(maxsize=6)
def wiring(degree):
    if K % degree:
        raise ValueError("degree must evenly divide K")
    WIDTH = K // degree
    M = ROWS * WIDTH
    N = K + M
    # Each source bit visits one check in each of three check groups.
    rng = np.random.default_rng(451)
    pos = np.vstack([rng.permutation(K).reshape(WIDTH, degree) for _ in range(ROWS)])
    diag = np.arange(M) + K
    prev = diag - 1
    prev[0] = N  # a known zero
    return np.column_stack([pos, diag, prev]), rng.permutation(N)


def protect(bits, degree):
    src = np.pad(bits, (0, -len(bits) % K)).reshape(-1, K)
    w, order = wiring(degree)
    syndrome = np.bitwise_xor.reduce(src[:, w[:, :degree]], axis=2)
    parity = np.bitwise_xor.accumulate(syndrome, axis=1)
    return np.concatenate([src, parity], axis=1)[:, order].ravel()


def repair(llr, degree, steps=20):
    N = K + ROWS * (K // degree)
    w, order = wiring(degree)
    ids = w.ravel()
    fixed = []
    for block in llr.reshape(-1, N):
        prior = np.empty(N + 1)
        prior[order] = block
        prior[-1] = 1e6
        posterior = prior.copy()
        edges = np.zeros_like(w, dtype=float)
        for _ in range(steps):
            if not np.bitwise_xor.reduce(posterior[w] < 0, axis=1).any():
                break
            incoming = posterior[w] - edges
            sign = np.where(incoming < 0, -1.0, 1.0)
            mag = np.abs(incoming)
            first = mag.min(axis=1, keepdims=True)
            second = np.partition(mag, 1, axis=1)[:, 1:2]
            out = np.where(mag == first, second, first)
            edges = 0.75 * out * sign * sign.prod(axis=1, keepdims=True)
            posterior = prior + np.bincount(ids, weights=edges.ravel(), minlength=N + 1)
        fixed.append(posterior[:K] < 0)
    return np.concatenate(fixed).astype(np.uint8)
