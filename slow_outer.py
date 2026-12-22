"""Recover rejected optical patches from a systematic Cauchy erasure code.

A region holds 48 ordered patches of 544 bytes after the two calibration
patches. By default 44 carry data and four carry check bytes. Each patch,
including parity, must still go through the ordinary inner codec and CRC.
Pass None at the original position of each rejected patch. This code assumes
the surviving bytes and positions are correct. With all checks consumed by
erasures, a silently corrupted survivor can produce incorrect output.
"""

from operator import index

import numpy as np

from packet import _INV, _MUL  # Existing GF(256) tables, polynomial 0x11D.

PATCHES = 48
WIDTH = 544
PARITY = 4


def _matrix(parity, total=PATCHES):
    if not 1 <= total <= 256:
        raise ValueError("expected 1 to 256 patches")
    parity = index(parity)
    if not 0 <= parity < total:
        raise ValueError("expected fewer parity patches than the group size")
    k = total - parity
    # Distinct, disjoint labels make every square submatrix invertible.
    # GF(256) addition and subtraction both use XOR.
    return _INV[np.arange(k, total)[:, None] ^ np.arange(k)]


def _checks(matrix, rows):
    return np.bitwise_xor.reduce(_MUL[matrix[:, :, None], rows], axis=1)


def _valid(row, width):
    return isinstance(row, bytes) and len(row) == width


def encode(
    data: list[bytes], parity: int = PARITY, *, total=PATCHES, width=WIDTH
) -> list[bytes]:
    """Append parity patches to a complete region of fixed-width data."""
    matrix = _matrix(parity, total)
    if width < 1:
        raise ValueError("expected positive width")
    k = matrix.shape[1]
    if len(data) != k or not all(_valid(row, width) for row in data):
        raise ValueError(f"expected {k} data patches of {width} bytes")
    rows = np.frombuffer(b"".join(data), dtype=np.uint8).reshape(k, width)
    return [*data, *(row.tobytes() for row in _checks(matrix, rows))]


def decode(
    pieces: list[bytes | None], parity: int = PARITY, *, total=PATCHES, width=WIDTH
) -> list[bytes] | None:
    """Return original data or None on malformed, insufficient or inconsistent input."""
    matrix = _matrix(parity, total)
    if width < 1:
        raise ValueError("expected positive width")
    k = matrix.shape[1]
    if len(pieces) != total or any(
        p is not None and not _valid(p, width) for p in pieces
    ):
        return None
    missing = [i for i in range(k) if pieces[i] is None]
    checks = [i for i in range(total - k) if pieces[k + i] is not None]
    if len(checks) < len(missing):
        return None
    if not checks:
        return list(pieces[:k])

    # Subtract each known row's contribution from every surviving check.
    raw = b"".join(p if p is not None else bytes(width) for p in pieces)
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(total, width)
    matrix = matrix[checks]
    residual = rows[k:][checks] ^ _checks(matrix, rows[:k])
    system = np.column_stack((matrix[:, missing], residual))
    # All leading square minors are nonsingular, so pivoting is unnecessary.
    # Solve all byte positions at once and check the unused equations.
    for j in range(len(missing)):
        system[j] = _MUL[_INV[system[j, j]], system[j]]
        factors = system[:, j].copy()
        factors[j] = 0
        system ^= _MUL[factors[:, None], system[j]]
    if system[len(missing) :].any():
        return None
    result = list(pieces[:k])
    for j, i in enumerate(missing):
        result[i] = system[j, len(missing) :].tobytes()
    return result
