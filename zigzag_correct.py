"""Learn residual distortion from neighbouring staggered sites in a known patch."""

import numpy as np
from drive_channel import regression


def features(row):
    x = np.clip(row.reshape(12, 170) / 31 - 0.5, -0.8, 0.8)
    z = [x, np.roll(x, 1, 1), np.roll(x, -1, 1)]
    # The two nearest neighbours on each adjacent half-track switch sides
    # on odd rows. Correct for the offset before fitting one shared response.
    for delta in (-1, 1):
        a = np.roll(x, delta, 0)
        b = a.copy()
        b[::2] = np.roll(a[::2], 1, 1)
        a[1::2] = np.roll(a[1::2], -1, 1)
        z.extend([a, b])
    z = np.stack(z, axis=-1).reshape(-1, 7)
    i, j = np.triu_indices(7)
    return np.column_stack([np.ones(len(z)), z, z[:, i] * z[:, j], z**3, z**4])


def correct_levels(levels, train):
    fit = regression(features(levels[0]), train.ravel().astype(float) - levels[0])
    return np.stack([v + np.einsum("ij,j->i", features(v), fit) for v in levels])
