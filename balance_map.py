"""Exact constant-composition coding of a 256-dot block.

Input bits give a zero-based lexicographic rank, most significant bit first.
Only the first 2**capacity balanced words form the codebook. This choice
biases the first few positions even though every block is exactly balanced.
The mapping provides no guarantee of error detection or correction.
"""

from math import factorial
from operator import index

import numpy as np


DOTS = 256
_WORDS = {
    levels: factorial(DOTS) // factorial(DOTS // levels) ** levels
    for levels in (4, 8, 16, 32)
}


def _parameters(levels):
    try:
        levels = index(levels)
        words = _WORDS[levels]
    except (TypeError, KeyError):
        raise ValueError("levels must be 4, 8, 16 or 32") from None
    return levels, words, words.bit_length() - 1


def capacity(levels=8):
    """Return the number of payload bits per block (500, 742, 975 or 1194)."""
    return _parameters(levels)[2]


def _vector(values, name, size, limit):
    a = np.asarray(values)
    if a.shape != (size,) or a.dtype.kind not in "biu":
        raise ValueError(f"{name} must be a 1D vector of {size} integers")
    if a.min() < 0 or a.max() >= limit:
        raise ValueError(f"{name} must be in [0, {limit})")
    return a.astype(np.uint8, copy=False)


def encode(bits, levels=8):
    """Map a bit vector to 256 uint8 symbols with identical shade counts."""
    levels, words, k = _parameters(levels)
    bits = _vector(bits, "bits", k, 2)
    rank = int.from_bytes(np.packbits(bits).tobytes(), "big") >> (-k % 8)
    remaining = [DOTS // levels] * levels
    symbols = np.empty(DOTS, dtype=np.uint8)
    for i in range(DOTS):
        n = DOTS - i
        # With W completions and n slots, shade s begins W*before/n
        # ranks into the interval and occupies W*remaining[s]/n ranks.
        slot = rank * n // words
        before = 0
        for s, count in enumerate(remaining):
            if slot < before + count:
                break
            before += count
        rank -= words * before // n
        words = words * count // n
        remaining[s] -= 1
        symbols[i] = s
    return symbols


def decode(symbols, levels=8):
    """Recover uint8 bits. Reject invalid counts and unused balanced words."""
    levels, words, k = _parameters(levels)
    symbols = _vector(symbols, "symbols", DOTS, levels)
    remaining = [DOTS // levels] * levels
    rank = 0
    for i, s in enumerate(symbols.tolist()):
        count = remaining[s]
        if not count:
            raise ValueError("unequal shade counts")
        n = DOTS - i
        rank += words * sum(remaining[:s]) // n
        words = words * count // n
        remaining[s] -= 1
    if rank >= 1 << k:
        raise ValueError("balanced word falls outside the codebook")
    packed = (rank << (-k % 8)).to_bytes((k + 7) // 8, "big")
    return np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=k)
