"""One long inner code striped over all four layers. No balance constraint."""

from struct import pack, unpack
from zlib import crc32
import numpy as np
import balance_ldpc as ecc
import slow_outer as outer
from shade_codec import Codec
from soft_rx import _prob, _margins, soft_train
from align_rx import train_align, align_estimate

C = Codec(32)
N = 4 * 2040 * 5
TOTAL = 48


class Joint:
    def __init__(self, width=3348, parity=2):
        if not 1 <= parity < TOTAL or not 1 <= width < N // 8 - 12:
            raise ValueError("Bad format")
        self.width = width
        self.parity = parity
        self.k = (width + 12) * 8
        self.payload = width * (TOTAL - parity) - 8
        rng = np.random.default_rng([2026, width, parity])
        self.order = rng.permutation(N)
        self.inv = np.argsort(self.order)
        self.white = rng.integers(0, 256, (TOTAL, width + 12), dtype="u1")

    def blocks(self, data):
        if len(data) != self.payload:
            raise ValueError("Unexpected length")
        buf = pack(">II", len(data), crc32(data)) + data
        return outer.encode(
            [buf[t : t + self.width] for t in range(0, len(buf), self.width)],
            self.parity,
            total=TOTAL,
            width=self.width,
        )

    def encode(self, data, gid):
        result = []
        for i, payload in enumerate(self.blocks(data)):
            body = pack(">II", gid, i) + payload
            word = body + pack(">I", crc32(body))
            bits = np.unpackbits(np.frombuffer(word, dtype="u1") ^ self.white[i])
            stream = ecc.encode(bits, N)
            result.append(C.to_labels(stream[self.order]))
        # Each 48 consecutive sites span the 48 distinct codewords. Every
        # word includes equal shares of each layer's recorded surface.
        return np.array(result).T.reshape(192, 12, 170)

    def unframe(self, i, bits):
        if bits is None:
            return None
        raw = (np.packbits(bits) ^ self.white[i]).tobytes()
        gid, index = unpack(">II", raw[:8])
        if index != i or crc32(raw[:-4]) != unpack(">I", raw[-4:])[0]:
            return None
        return gid, raw[8:-4]

    def recover(self, pieces):
        ids = set(t[0] for t in pieces if t is not None)
        if len(ids) != 1:
            return None
        fixed = outer.decode(
            [x[1] if x is not None else None for x in pieces],
            self.parity,
            total=TOTAL,
            width=self.width,
        )
        if fixed is None:
            return None
        buf = b"".join(fixed)
        n, check = unpack(">II", buf[:8])
        if n != self.payload or crc32(buf[8:]) != check:
            return None
        return (ids.pop(), buf[8:])

    def decode(self, observations, iterations=75):
        # Desired index order is [physical site, word number, Gray bit].
        rows = observations.reshape(-1, TOTAL, 5).transpose(1, 0, 2).reshape(TOTAL, N)
        pieces = [
            self.unframe(i, ecc.decode(row[self.inv], self.k, iterations))
            for i, row in enumerate(rows)
        ]
        return pieces


def likelihoods(z, rx):
    center, sd, offset = rx
    a = (z - offset)[:, None]
    ll = -0.5 * ((a - center) / sd) ** 2 - np.log(sd)
    return _margins(_prob(ll))


def read_layer(d, labels, obs):
    model = train_align(d, labels, obs[0])
    rx = soft_train(labels, align_estimate(d, model, obs[0]))
    return np.asarray([likelihoods(align_estimate(d, model, s), rx) for s in obs[1:]])
