"""Decision-directed compensation for row-wise timing errors in four-pass writing."""

import numpy as np
from medium import multiply
from drive_channel import train, estimate, regression


def _features(q):
    """Learn a smooth finite response from the existing calibration pattern."""
    x = np.column_stack([np.roll(q, i, axis=1).ravel() for i in range(-4, 5)])
    nearby = np.column_stack(
        [
            np.roll(np.roll(q, j, axis=0), i, axis=1).ravel()
            for j in (-1, 1)
            for i in range(-2, 3)
        ]
    )
    i, j = np.triu_indices(5)
    return np.column_stack(
        (
            np.ones(q.size),
            x,
            nearby,
            x[:, 2 + i] * x[:, 2 + j],
            x[:, 2:7] ** 3,
            x[:, 2:7] ** 4,
            nearby**2,
        )
    )


def _fit_forward(z, obs):
    q = z.reshape(len(obs), -1) / 31.0 - 0.5
    params = regression(_features(q), obs.reshape(-1, 4))
    # Local derivative of the reconstructed waveform at a level near mid-scale.
    kernel = np.zeros((q.shape[1], 4))
    kernel[np.arange(-4, 5)] = params[1:10]
    h = np.fft.fft(kernel, axis=0)
    p = (
        h[:, :, None]
        * h[:, None, :].conj()
        / (np.sum(abs(h) ** 2, axis=1)[:, None, None] + 1e-12)
    )
    return params, kernel, p


def _project(x, p):
    spec = np.fft.fft(x.reshape(*x.shape[:-1], -1, 4), axis=-2)
    y = spec - np.einsum("fij,...fj->...fi", p, spec)
    return np.fft.ifft(y, axis=-2).real.reshape(x.shape)


def _align(d, model, obs, z):
    params, kernel, p = model
    q = z.reshape(len(obs), -1) / 31.0
    expected = multiply(_features(q - 0.5), params).reshape(obs.shape)
    residual = _project(obs - expected, p)
    gates = np.stack(
        [np.clip((q * 31 - k + 0.5) / 2 + 0.5, 0, 1) for k in (1, 9, 17, 25, 33)],
        axis=1,
    )
    gates[:, -1] = 0
    membership = (gates[:, :-1] - gates[:, 1:]) * np.clip(q[:, None], 0.0, 1.0)
    # Derivative of each pass's contribution, with respect to position in nm.
    f = np.fft.rfftfreq(obs.shape[1])
    deriv = (-2j * np.pi * 4 * f / d.pitch) * np.fft.rfft(kernel.ravel())
    responses = np.fft.irfft(
        deriv * np.fft.fft(membership, axis=-1)[..., np.arange(len(f)) % q.shape[1]]
    )
    templates = _project(responses, p)
    gram = np.einsum("ijk,ilk->ijl", templates, templates)
    rhs = np.einsum("ijk,ik->ij", templates, residual)
    shifts = np.linalg.solve(gram + 1e-6 * np.eye(4), rhs[:, :, None])[:, :, 0]
    return obs - np.sum(np.clip(0.85 * shifts, -10, 10)[:, :, None] * responses, axis=1)


def train_align(d, known, training):
    inverse = train(d, records=[(training, known)])
    z = estimate(d, inverse, training)
    forward = _fit_forward(z, training)
    clean = _align(d, forward, training, z)
    refined = train(d, records=[(clean, known)])
    r = estimate(d, refined, clean).reshape(known.shape) - known
    offset = (r.mean(axis=1) - r.mean()).repeat(known.shape[1])
    return inverse, forward, refined, offset


def align_estimate(d, model, observation):
    inverse, forward, refined, offset = model
    z = estimate(d, inverse, observation)
    clean = _align(d, forward, observation, z)
    return estimate(d, refined, clean) - offset
