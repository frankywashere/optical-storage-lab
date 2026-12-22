"""Hard-decision file framing for the optical simulation.

One frame contains an 8-byte length, 4-byte CRC32 of length and payload,
the payload, then zero padding. Integers and bit order are big-endian.
Each 223 bytes gets 32 Reed–Solomon check bytes. The resulting 255-byte
rows are sent column-first to spread scratches across rows, then whitened.
The receiver needs the frame boundaries, but no copy of the original data.
"""

import struct
import zlib

import numpy as np

K, N = 223, 255
R = N - K
HEADER = struct.Struct(">QI")


def encoded_bits(nbytes: int) -> int:
    """Size including the header, padding and error correction."""
    if nbytes < 0:
        raise ValueError("negative file size")
    return ((nbytes + HEADER.size + K - 1) // K) * N * 8


def _tables():
    # GF(256), primitive polynomial x^8 + x^4 + x^3 + x^2 + 1, alpha = 2.
    powers = np.empty(N, dtype=np.uint8)
    x = 1
    for i in range(N):
        powers[i] = x
        x <<= 1
        if x & 256:
            x ^= 0x11D
    logs = np.zeros(256, dtype=int)
    logs[powers] = np.arange(N)
    mul = powers[(logs[:, None] + logs) % N]
    mul[0, :] = mul[:, 0] = 0
    inv = powers[(-logs) % N]
    inv[0] = 0

    # Systematic RS(255,223), generator roots alpha^0 through alpha^31.
    gen = np.ones(1, dtype=np.uint8)
    for root in powers[:R]:
        gen = np.pad(gen, (0, 1)) ^ np.pad(mul[root, gen], (1, 0))
    # Column i holds the powers of X_i = alpha^(254-i).
    check = powers[(np.arange(R)[:, None] * np.arange(N - 1, -1, -1)) % N]
    return mul, inv, gen, check


_MUL, _INV, _GEN, _CHECK = _tables()


def _protect(data):
    """Polynomial long division, with all rows processed in parallel."""
    words = np.pad(data, ((0, 0), (0, R)))
    for i in range(K):
        words[:, i : i + R + 1] ^= _MUL[words[:, i, None], _GEN]
    words[:, :K] = data
    return words


def _syndrome(word):
    return np.bitwise_xor.reduce(_MUL[_CHECK, word], axis=1)


def _repair(word):
    """Repair at most 16 erroneous bytes anywhere in one word, in place."""
    syn = _syndrome(word)
    if not syn.any():
        return
    # Berlekamp–Massey finds the shortest recurrence for the syndromes.
    loc = np.zeros(R + 1, dtype=np.uint8)
    loc[0] = 1
    prev = loc.copy()
    degree, shift, scale = 0, 1, 1
    for i in range(R):
        d = np.bitwise_xor.reduce(
            _MUL[loc[: degree + 1], syn[i - degree : i + 1][::-1]]
        )
        if d == 0:
            shift += 1
            continue
        old = loc.copy()
        loc[shift:] ^= _MUL[_MUL[d, _INV[scale]], prev[:-shift]]
        if 2 * degree <= i:
            degree, prev, scale, shift = i + 1 - degree, old, d, 1
        else:
            shift += 1
    if degree > R // 2:
        raise ValueError("too many damaged bytes")

    # The reversed locator polynomial vanishes at the damaged X_i.
    poly = _MUL[loc[: degree + 1, None], _CHECK[degree::-1]]
    positions = np.flatnonzero(np.bitwise_xor.reduce(poly, axis=0) == 0)
    if len(positions) != degree:
        raise ValueError("uncorrectable error locations")

    # Solve the Vandermonde system for the damage at each location.
    a = np.column_stack((_CHECK[:degree, positions], syn[:degree]))
    for j in range(degree):
        a[j] = _MUL[_INV[a[j, j]], a[j]]
        factors = a[:, j].copy()
        factors[j] = 0
        a ^= _MUL[factors[:, None], a[j]]
    word[positions] ^= a[:, -1]
    if _syndrome(word).any():
        raise ValueError("uncorrectable word")


def _whiten(wire):
    # Fixed, reversible bit scrambling keeps blank padding from biasing marks.
    mask = np.random.Generator(np.random.PCG64(405)).bytes(wire.size)
    return wire ^ np.frombuffer(mask, dtype=np.uint8)


def _crc(payload):
    return zlib.crc32(payload, zlib.crc32(struct.pack(">Q", len(payload))))


def encode(payload: bytes) -> np.ndarray:
    """Encode one complete file to a flat array of uint8 bits."""
    packet = HEADER.pack(len(payload), _crc(payload)) + payload
    data = np.frombuffer(packet + bytes(-len(packet) % K), dtype=np.uint8)
    wire = _protect(data.reshape(-1, K)).T.ravel()
    return np.unpackbits(_whiten(wire))


def decode(bits: np.ndarray) -> bytes:
    """Recover one file or raise ValueError for detected corruption."""
    bits = np.asarray(bits)
    if bits.ndim != 1 or bits.size == 0 or bits.size % (N * 8):
        raise ValueError("invalid frame size")
    if bits.dtype.kind not in "biuf" or not np.all((bits == 0) | (bits == 1)):
        raise ValueError("expected binary decisions")
    wire = _whiten(np.packbits(bits.astype(np.uint8, copy=False)))
    words = wire.reshape(N, -1).T.copy()
    for word in words:
        _repair(word)
    packet = words[:, :K].tobytes()
    length, crc = HEADER.unpack_from(packet)
    if encoded_bits(length) != bits.size or any(packet[HEADER.size + length :]):
        raise ValueError("invalid length or padding")
    payload = packet[HEADER.size : HEADER.size + length]
    if _crc(payload) != crc:
        raise ValueError("file checksum mismatch")
    return payload
