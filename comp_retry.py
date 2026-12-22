"""Retry failed LDPC blocks with a quantized sum-product decoder. No new scans."""

import numpy as np
from numba import njit
import balance_ldpc as ecc
from comp_joint import TOTAL, N

# The function phi(x) = -log(tanh(x/2)) is its own inverse for positive x.
# We round input magnitudes to the nearest 1/4096 and cap at 16.
_SCALE = 4096
_PHI = -np.log(np.tanh(np.maximum(0.125, np.arange(16 * _SCALE + 1)) / (2 * _SCALE)))


@njit(cache=True)
def _phi(x):
    return _PHI[int(min(abs(x), 16.0) * _SCALE + 0.5)]


@njit(cache=True, nogil=True)
def _sum_product(posterior, begin, edges, limit):
    messages = np.zeros(len(edges))
    scratch = np.zeros(len(edges))
    for _ in range(limit):
        for r in range(len(begin) - 1):
            sign = False
            total = 0.0
            for i in range(begin[r], begin[r + 1]):
                v = edges[i]
                posterior[v] -= messages[i]
                sign ^= posterior[v] < 0
                scratch[i] = _phi(posterior[v])
                total += scratch[i]
            for i in range(begin[r], begin[r + 1]):
                v = edges[i]
                magnitude = _phi(total - scratch[i])
                messages[i] = -magnitude if sign ^ (posterior[v] < 0) else magnitude
                posterior[v] += messages[i]
        if ecc._valid(posterior, begin, edges):
            return True
    return False


def retry(codec, obs, pieces, limit=100):
    # Aim for all blocks on the retry, including those covered by outer parity.
    rows = obs.reshape(-1, TOTAL, 5).transpose(1, 0, 2).reshape(TOTAL, N)
    graph = ecc._graph(codec.k, N)
    recovered = list(pieces)
    for i, block in enumerate(pieces):
        if block is not None:
            continue
        posterior = rows[i, codec.inv].astype("f8")
        if np.any(posterior) and _sum_product(posterior, *graph, limit):
            recovered[i] = codec.unframe(i, (posterior[: codec.k] < 0).astype("u1"))
    return recovered
