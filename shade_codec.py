"""Variable-level version of the balanced codec. Same 256 data + 84 parity sites per tile."""

from struct import pack, unpack
from zlib import crc32
import numpy as np
from scipy.ndimage import gaussian_filter
import balance_map as mapper
import balance_ldpc as ecc
import balance_codec as base
import slow_outer as outer
from slow_mac import capacity
from slow_group import PAYLOAD
from review_drift import recenter

PITCH = (175, 160, 160, 150)
COUNTS = (44, 48, 48, 52)
LAYOUT = [
    j for i in range(max(COUNTS) - 4) for j, n in enumerate(COUNTS) if i < n - 4
] + list(range(4)) * 4


class Codec:
    def __init__(self, levels):
        if levels not in (8, 16, 32):
            raise ValueError("Expected 8, 16 or 32 shades")
        self.levels = levels
        self.bits = levels.bit_length() - 1
        self.rank = mapper.capacity(levels)
        self.b = 6 * self.rank // 8 - 12
        self.payload = (self.b - 8) * 176 - 8
        self.gb = capacity(PITCH) * self.payload / PAYLOAD
        self.k = base.DATA.size * self.bits
        self.n = base.N * self.bits
        self.l = np.arange(levels)
        self.gray = (
            ((self.l ^ (self.l >> 1))[:, None] >> np.arange(self.bits)) & 1
        ).astype("u1")
        self.lookup = np.argsort(self.gray @ (1 << np.arange(self.bits))).astype("u1")
        rng = np.random.default_rng([612, levels])
        self.perm = base.PERM if levels == 8 else rng.permutation(self.k)
        self.inv = np.argsort(self.perm)
        self.white = np.r_[base.WHITE, rng.integers(0, 256, 200, dtype="u1")][
            : self.b + 12
        ]

    def to_labels(self, bits):
        return self.lookup[bits.reshape(-1, self.bits) @ (1 << np.arange(self.bits))]

    def encode(self, file):
        if len(file) != self.b:
            raise ValueError("Incorrect packet length")
        block = pack(">QI", len(file), crc32(file)) + file
        bits = np.unpackbits(np.frombuffer(block, dtype="u1") ^ self.white)
        chunks = np.pad(bits, (0, 6 * self.rank - len(bits))).reshape(6, self.rank)
        data = np.stack([mapper.encode(chunk, self.levels) for chunk in chunks])
        labels = np.empty(base.N, dtype="u1")
        labels[base.DATA] = data
        word = ecc.encode(self.gray[data].ravel()[self.perm], self.n)
        labels[base.PAR] = self.to_labels(word[self.k :])
        return labels.reshape(base.NY, base.NX)

    def normalize(self, z):
        a = np.empty_like(z, dtype=float)
        for pixels, data in zip(base.TILE, base.DATA):
            centers = np.sort(z[data]).reshape(self.levels, -1).mean(1)
            a[pixels] = np.interp(z[pixels], centers, self.l)
        return a

    def restore(self, z):
        sq = (z[:, None] - self.l) ** 2

        def dist(i, v):
            return np.min(sq[:, self.gray[:, i] == v], axis=1)

        # Scale confidence with the narrowing of shade intervals.
        sd = 0.24 * (self.levels - 1) / 7
        scores = np.clip(
            np.column_stack([dist(i, 1) - dist(i, 0) for i in range(self.bits)])
            / (2 * sd**2),
            -16,
            16,
        )
        llr = scores[base.ORDER].ravel()
        llr[: self.k] = llr[: self.k][self.perm]
        fixed = ecc.decode(llr, self.k)
        if fixed is None:
            return None
        words = self.to_labels(fixed[self.inv]).reshape(6, 256)
        try:
            bits = np.concatenate([mapper.decode(w, self.levels) for w in words])
        except ValueError:
            return None
        n = (self.b + 12) * 8
        if bits[n:].any():
            return None
        block = (np.packbits(bits[:n]) ^ self.white).tobytes()
        length, check = unpack(">QI", block[:12])
        file = block[12:]
        if length != len(file) or check != crc32(file):
            return None
        return file

    def attempts(self, z):
        local = self.normalize(z)
        yield local
        residual = local - np.rint(local).clip(0, self.levels - 1)
        yield (
            local
            - gaussian_filter(
                residual.reshape(base.NY, base.NX), (0.8, 6), mode="reflect"
            ).ravel()
        )
        yield recenter(z, self.levels)
        yield z

    def read(self, z):
        for candidate in self.attempts(z):
            out = self.restore(candidate)
            if out is not None:
                return out
        # Same blind row-baseline recovery as the previous 8-bit receiver.
        rows = z.reshape(base.NY, base.NX)
        ordered = np.sort(rows, axis=1)
        c = (ordered[:, :15].mean(1) + ordered[:, -15:].mean(1)) / 2
        for candidate in self.attempts((rows + (c.mean() - c)[:, None]).ravel()):
            out = self.restore(candidate)
            if out is not None:
                return out
        return None

    def group(self, file, gid):
        if len(file) != self.payload:
            raise ValueError("Expected full payload")
        w = self.b - 8
        buf = pack(">II", len(file), crc32(file)) + file
        rows = outer.encode(
            [buf[j : j + w] for j in range(0, len(buf), w)], 16, total=192, width=w
        )
        return [pack(">II", gid, i) + v for i, v in enumerate(rows)]

    def recover(self, parts):
        rows = [None] * 192
        gid = None
        for part in parts:
            if part is None:
                continue
            if len(part) != self.b:
                return None
            group, i = unpack(">II", part[:8])
            if gid is None:
                gid = group
            if gid != group or i >= 192 or rows[i] is not None:
                return None
            rows[i] = part[8:]
        repaired = outer.decode(rows, 16, total=192, width=self.b - 8)
        if repaired is None:
            return None
        block = b"".join(repaired)
        n, check = unpack(">II", block[:8])
        file = block[8:]
        if n != len(file) or check != crc32(file):
            return None
        return gid, file
