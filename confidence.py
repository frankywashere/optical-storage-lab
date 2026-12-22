"""Optional rate-17/20 repeat-accumulate inner code. Positive LLR means zero."""

from functools import lru_cache
import numpy as np
import packet
from medium import GB_TICK, T, V, medium_for
from optics import Read, observe
from channel import estimate, pilot

# Each block contains exactly 8 RS words' worth of bits.
ROWS = 3
K = 8 * packet.N * 8
WIDTH = K // 17
M = ROWS * WIDTH
N = K + M


@lru_cache(maxsize=1)
def wiring():
    # Each source bit visits one check in each of three check groups.
    rng = np.random.default_rng(451)
    pos = np.vstack([rng.permutation(K).reshape(WIDTH, 17) for _ in range(ROWS)])
    diag = np.arange(M) + K
    prev = diag - 1
    prev[0] = N  # a known zero
    return np.column_stack([pos, diag, prev]), rng.permutation(N)


def protect(bits):
    src = np.pad(bits, (0, -len(bits) % K)).reshape(-1, K)
    w, order = wiring()
    syndrome = np.bitwise_xor.reduce(src[:, w[:, :17]], axis=2)
    parity = np.bitwise_xor.accumulate(syndrome, axis=1)
    return np.concatenate([src, parity], axis=1)[:, order].ravel()


def soft_read(samples, fmt, training):
    """Use equalized coordinates and pilot spread to approximate bit confidence."""
    p = estimate(samples, fmt, training)
    refs = fmt.attributes()
    known = refs[pilot(fmt, training)]
    raw = p[training:]
    table = fmt.bit_table()
    # Residual variance is conditional on approximate mark size.
    magidx = np.argmin((raw[:, 0, None] - refs[:, 0]) ** 2, axis=1)
    sd = np.empty_like(raw)
    error = (known - p[:training]) ** 2
    for a in np.unique(refs[:, 0]):
        sd[refs[magidx, 0] == a] = np.maximum(
            0.03, np.sqrt(error[10:-10][known[10:-10, 0] == a].mean(axis=0))
        )
    dist = np.zeros((len(raw), len(refs)))
    for j in range(3):
        dist += ((raw[:, j, None] - refs[:, j]) / sd[:, j, None]) ** 2
    llr = []
    for b in table.T:
        llr.append(0.5 * (dist[:, b == 1].min(axis=1) - dist[:, b == 0].min(axis=1)))
    return np.clip(np.stack(llr, axis=-1).ravel(), -16, 16)


def repair(llr, steps=20):
    w, order = wiring()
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


def run_frame(data, fmt, seed, training=2048, read=Read(), saved=None, medium=None):
    # Frame length in outer RS words is assumed known for removing inner padding.
    code = packet.encode(data)
    wire = protect(code)
    s = np.concatenate([pilot(fmt, training), fmt.pack(wire)])
    y = observe(fmt, medium or medium_for(fmt), read, s, seed)
    if saved:
        np.savez_compressed(
            saved,
            samples=y.astype("float32"),
            name=fmt.name,
            training=training,
            outer_bits=len(code),
        )
        y = y.astype("float32").astype(float)
    llr = soft_read(y, fmt, training)
    bits = repair(llr)[: len(code)]
    try:
        out = packet.decode(bits)
    except ValueError:
        out = None
    u = len(data) * 8 / (len(y) * fmt.ticks)
    return dict(
        name=fmt.name,
        seed=seed,
        bytes=len(data),
        symbols=len(y),
        training=training,
        inner_wire_bits=len(wire),
        outer_bits=len(code),
        errors_before=int(((llr < 0) != wire).sum()),
        errors_after_inner=int((bits != code).sum()),
        exact=data == out,
        projected_GB=round(u * GB_TICK, 3),
        projected_MB_s=round(u * V / T * 1e3 / 8, 3),
    ), out
