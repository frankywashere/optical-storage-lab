"""Training, hard decisions and checked file recovery for a fixed-clock experiment."""

import numpy as np
from medium import GB_TICK, V, T, medium_for
from optics import Read, observe, multiply
import packet


def pilot(fmt, n):
    return np.random.default_rng(888).integers(fmt.count, size=n)


def send(payload, fmt, medium=None, read=Read(), seed=42, training=2048):
    code = packet.encode(payload)
    if len(code) % fmt.bits:
        raise ValueError("Code length must be divisible by bits per cell")
    stream = np.r_[pilot(fmt, training), fmt.pack(code)]
    return observe(fmt, medium or medium_for(fmt), read, stream, seed)


def signals(Y):
    # Sum, diagonal difference, left-right, top-bottom. Absolute blank-normalized
    # units preserve the available brightness information.
    a, b, c, d = np.moveaxis(Y, -1, 0)
    return np.stack(
        [a + b + c + d, a - b + c - d, a - b - c + d, a + b - c - d], axis=-1
    )


def features(Y, window, quadrants=True):
    s = signals(Y) if quadrants else signals(Y)[:, :, :1]
    return np.concatenate(
        [np.roll(s, k, axis=0).reshape(len(s), -1) for k in range(-window, window + 1)],
        axis=1,
    )


def fit(X, target, training, ridge=0.001, guard=10):
    # No payload labels or neighbour symbols. Guard the pilot edges.
    train = slice(guard, training - guard)
    z = (X - X[train].mean(axis=0)) / np.maximum(X[train].std(axis=0), 1e-5)
    a = z[train]
    b = target[train]
    mean = b.mean(axis=0)
    L = multiply(a.T, a) + len(a) * ridge * np.eye(a.shape[1])
    beta = np.linalg.solve(L, multiply(a.T, b - mean))
    return multiply(z, beta) + mean


def estimate(Y, fmt, training=2048, window=2, quadrants=True, nonlinear=True):
    ref = fmt.attributes()
    target = ref[pilot(fmt, training)]
    X = features(Y, window, quadrants)
    pred = fit(X, target, training)
    # Conditional equalizer. A larger mark changes the apparent displacement
    # and sensitivity to tracking errors. Fit this only from pilot observations.
    if nonlinear and fmt.bits > 1:
        terms = [pred, np.roll(pred, -1, axis=0), np.roll(pred, 1, axis=0)]
        z = np.concatenate(terms, axis=1)
        i, j = np.triu_indices(z.shape[1])
        pred = fit(np.c_[X, z[:, i] * z[:, j]], target, training, guard=window + 8)
    return pred


def decide(Y, fmt, training=2048, **kwargs):
    ref = fmt.attributes()
    pred = estimate(Y, fmt, training, **kwargs)
    idx = np.argmin(np.sum((pred[training:, None] - ref[None]) ** 2, axis=2), axis=1)
    return fmt.bit_table()[idx].ravel()


def recover(samples, fmt, training=2048, **kwargs):
    decisions = decide(samples, fmt, training, **kwargs)
    try:
        recovered = packet.decode(decisions)
    except ValueError:
        recovered = None
    return decisions, recovered


def evaluate(payload, fmt, Y, training=2048, **kwargs):
    # Score only after the blind decoder has returned.
    decisions, out = recover(Y, fmt, training, **kwargs)
    diff = decisions != packet.encode(payload)
    words = np.packbits(diff).reshape(packet.N, -1).T
    counts = np.count_nonzero(words, axis=1)
    user_rate = len(payload) * 8 / (len(Y) * fmt.ticks)
    return dict(
        name=fmt.name,
        symbols=len(Y),
        coded_bits=diff.size,
        errors=int(diff.sum()),
        ber=float(diff.mean()),
        worst_word_bytes=int(counts.max()),
        bad_words=int((counts > 16).sum()),
        exact=payload == out,
        raw_GB=round(GB_TICK * fmt.bits / fmt.ticks, 3),
        projected_GB=round(GB_TICK * user_rate, 3),
        projected_MB_s=round(user_rate * V / T * 1e3 / 8, 3),
    ), out
