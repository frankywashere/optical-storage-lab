"""Systematic experimental IRA LDPC for soft optical readback.

For each payload bit the graph chooses several checks. Neighboring
checks share one parity bit, so encoding needs a single XOR accumulator.
This is a reproducible research code, not a standardized disc format.
A valid syndrome alone cannot detect a wrong codeword. Check a payload
CRC at the caller as well.
"""

from functools import lru_cache
from operator import index

import numpy as np
from numba import njit


@njit(cache=True)
def _wire(degree, proposals, m):
    """Assign rows to each column, avoiding repeated pairs where possible."""
    # Two rows sharing two columns form a short cycle. For each new
    # column, mark prior neighbors of the selected rows as unavailable.
    # The parity accumulator already links consecutive rows.
    edges = len(proposals)
    head = np.full(m, -1, np.int32)
    link = np.empty(6 * edges, np.int32)
    target = np.empty_like(link)
    load = np.zeros(m, np.int32)
    picked = np.full(m, -1, np.int32)
    avoid = np.full(m, -1, np.int32)
    wire = np.empty(edges, np.int32)
    loc = count = 0
    for bit in range(len(degree)):
        first = loc
        for _ in range(degree[bit]):
            chosen = -1
            best_load = edges + 1
            for r in proposals[loc]:
                if avoid[r] != bit and load[r] < best_load:
                    chosen = r
                    best_load = load[r]
            if chosen < 0:
                # Handle tiny codes and unusually high rates too. Always
                # use distinct checks within one column, even if there
                # are too few pairs to remove all four-cycles.
                for r in range(m):
                    if picked[r] == bit:
                        continue
                    score = load[r] + (edges + 1 if avoid[r] == bit else 0)
                    if chosen < 0 or score < best_load:
                        chosen, best_load = r, score
            picked[chosen] = bit
            load[chosen] += 1
            for r in range(max(0, chosen - 1), min(m, chosen + 2)):
                avoid[r] = bit
            a = head[chosen]
            while a != -1:
                avoid[target[a]] = bit
                a = link[a]
            for j in range(first, loc):
                prev = wire[j]
                target[count], link[count] = prev, head[chosen]
                head[chosen] = count
                count += 1
                target[count], link[count] = chosen, head[prev]
                head[prev] = count
                count += 1
            wire[loc] = chosen
            loc += 1
    return wire


@lru_cache(maxsize=32)
def _graph(k, n):
    """Sparse check matrix in compressed row form with systematic columns first."""
    if not 0 < k < n:
        raise ValueError("need 0 < payload length < code length")
    m = n - k
    rng = np.random.Generator(np.random.PCG64([731, k, n]))
    degree = np.full(k, min(m, 3), np.int32)
    if m >= 14:
        degree[rng.permutation(k)[: k // 8]] = 7
    proposals = rng.integers(0, m, size=(int(degree.sum()), 16), dtype=np.int32)
    rows = _wire(degree, proposals, m)
    checks = np.arange(m, dtype=np.int32)
    cols = np.repeat(np.arange(k, dtype=np.int32), degree)
    rows = np.concatenate((rows, checks[1:], checks))
    cols = np.concatenate((cols, k + checks[:-1], k + checks))
    begin = np.r_[0, np.bincount(rows, minlength=m).cumsum()].astype(np.int32)
    edge = cols[np.argsort(rows, kind="stable")]
    begin.flags.writeable = edge.flags.writeable = False
    return begin, edge


def encode(bits, n):
    """Return n uint8 bits. Input information occupies the first k positions."""
    data = np.asarray(bits)
    n = index(n)
    if data.ndim != 1 or not np.all((data == 0) | (data == 1)):
        raise ValueError("expected a 1D binary payload")
    k = len(data)
    begin, edge = _graph(k, n)
    result = np.zeros(n, dtype=np.uint8)
    result[:k] = data
    sums = np.bitwise_xor.reduceat(result[edge], begin[:-1])
    result[k:] = np.bitwise_xor.accumulate(sums)
    return result


@njit(cache=True)
def _valid(posterior, begin, edge):
    for i in range(len(begin) - 1):
        parity = False
        for j in range(begin[i], begin[i + 1]):
            parity ^= posterior[edge[j]] < 0
        if parity:
            return False
    return True


@njit(cache=True, nogil=True)
def _iterate(posterior, begin, edge, iterations):
    """Layered normalized min-sum. Update totals as soon as each check finishes."""
    if _valid(posterior, begin, edge):
        return True
    message = np.zeros(len(edge), np.float64)
    for _ in range(iterations):
        for i in range(len(begin) - 1):
            start, end = begin[i], begin[i + 1]
            least, second = np.inf, np.inf
            arg = -1
            parity = False
            for j in range(start, end):
                v = edge[j]
                extrinsic = posterior[v] - message[j]
                posterior[v] = extrinsic
                parity ^= extrinsic < 0.0
                mag = abs(extrinsic)
                if mag < least:
                    least, second, arg = mag, least, j
                elif mag < second:
                    second = mag
            for j in range(start, end):
                v = edge[j]
                strength = min(1.0e8, 0.8 * (second if j == arg else least))
                message[j] = -strength if parity ^ (posterior[v] < 0.0) else strength
                posterior[v] += message[j]
        if _valid(posterior, begin, edge):
            return True
    return False


def decode(llrs, k, iterations=30):
    """Return k decoded bits, or None if any parity check still fails.

    A positive input favors zero. Zero means unknown. LLRs should be
    finite, with larger absolute values for more reliable observations.
    """
    soft = np.asarray(llrs, dtype=np.float64)
    k, iterations = index(k), index(iterations)
    if soft.ndim != 1 or not np.isfinite(soft).all() or iterations < 0:
        raise ValueError("expected finite 1D LLRs and nonnegative iterations")
    begin, edge = _graph(k, len(soft))
    if not np.any(soft):
        return None
    posterior = np.clip(soft, -1.0e6, 1.0e6)
    if _iterate(posterior, begin, edge, iterations):
        return (posterior[:k] < 0).astype(np.uint8)
    return None
