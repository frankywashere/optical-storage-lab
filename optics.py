"""Coherent scalar return-pupil simulation. Normalized to a blank track."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import j1, roots_legendre
from medium import WL, NA, T, V, PITCH, grid, basis, projected_tiles, multiply

H, C = 6.62607015e-34, 299792458.0


@dataclass(frozen=True)
class Read:
    watts: float = 0.0012
    blank: float = 0.025
    efficiency: float = 0.25
    amplitude: complex = 0.5  # complex mark/blank field ratio
    track_rms: float = 10.0  # nm standard scale before clipping
    timing_rms: float = 3.0  # nm RMS
    read_noise: float = 20.0  # electrons per quadrant per T
    threshold_rms: float = 0.01  # independent relative variation per tile
    shot: bool = True
    sides: bool = True
    order: int = 4  # Gauss nodes per radial and angular dimension
    reach: int = 2  # neighbour cells to include on each side
    samples: int = 2  # integrate power across one clock period
    side_phase: float = 0.0  # stationary stagger as a fraction of a slot

    @property
    def electrons(self):
        return (
            self.watts
            * self.blank
            * self.efficiency
            * (T / V * 1e-9)
            / (H * C / (WL * 1e-9))
        )


def pupil(order):
    g, w = roots_legendre(order)
    radius = (g + 1) / 2
    angle = (g + 1) * np.pi / 4
    u, v = [np.outer(radius, f(angle)).ravel() for f in (np.cos, np.sin)]
    weights = np.outer(radius * w, w).ravel() / 8
    # Upper two quadrants. Fields in lower two follow by conjugate symmetry
    # of the *real-valued mark map*, before applying complex contrast.
    return np.r_[-u, u], np.r_[v, v], weights


def transfer(x, y, area, order):
    u, v, _ = pupil(order)
    f = NA / WL
    z = 2 * np.pi * f * np.hypot(x, y)
    airy = np.divide(2 * j1(z), z, out=np.ones_like(z), where=z != 0)
    phase = 2 * np.pi * f * (x[..., None] * u + y[..., None] * v)
    return (np.pi * f * f * area * airy)[..., None] * np.exp(-1j * phase)


@lru_cache(maxsize=8)
def kernels(fmt, medium, order, reach, samples, sides, side_phase):
    """Integrate pixel kernels once for every basis shape and position.
    Quadratic interpolation through three radial positions near track centre.
    """
    B, _, _ = basis(fmt, medium)
    x, y, area = grid(fmt, medium)
    positions = ((np.arange(samples * fmt.ticks) + 0.5) / samples - fmt.ticks / 2) * T
    blocks = []
    for track in (0, -1, 1) if sides else (0,):
        for j in range(-reach, reach + 1):
            for rad in (0.0, -22.0, 22.0):
                xrel = (
                    x[None, :]
                    + (j + track * side_phase) * fmt.width
                    - positions[:, None]
                )
                yrel = y[None, :] + track * PITCH - rad
                F = transfer(xrel, yrel, area, order)
                mat = F.transpose(1, 0, 2).reshape(len(x), -1)
                blocks.append(multiply(B, mat))
    g = np.array(blocks).reshape(-1, 3, len(B), len(positions) * 2 * order**2)
    return tuple(
        a.astype("complex64")
        for a in (
            g[:, 0],
            (g[:, 2] - g[:, 1]) / 44,
            (g[:, 2] + g[:, 1] - 2 * g[:, 0]) / (2 * 22**2),
        )
    )


def power(field, read):
    """Return four sector powers in NW, NE, SE, SW order."""
    weights = pupil(read.order)[-1]
    # For q=(a+ib), mark contrast c, |1+cq|^2 and |1+c q*|^2.
    c = read.amplitude - 1.0
    a, b = field.real, field.imag
    even = 1 + 2 * c.real * a + abs(c) ** 2 * (a * a + b * b)
    odd = -2 * c.imag * b

    def integrate(a):
        return np.einsum("...ij,j->...i", a.reshape(*a.shape[:-1], 2, -1), weights)

    A = integrate(even)
    D = integrate(odd)
    return np.concatenate([A + D, A - D], axis=-1)


def drift(n, rng, read):
    # Low-frequency tracking drift plus residual clock jitter. The decoder
    # receives neither the true shift nor the actual tracking trajectory.
    t = np.arange(n)
    y = np.interp(
        t, np.arange(0, n + 128, 128), rng.normal(size=len(range(0, n + 128, 128)))
    )
    y = np.clip(y * np.sqrt(1.5) * read.track_rms, -25, 25)
    dt = np.clip(rng.normal(0, read.timing_rms, n), -T / 3, T / 3)
    return y, dt


def observe(fmt, medium, read, symbols, seed, shifts=None):
    """Simulated sampled currents. The only input passed on to the reader."""
    rng = np.random.default_rng(seed)
    n = len(symbols)
    B, _, res = basis(fmt, medium)
    if res > 0.002:
        raise ValueError("inaccurate shape compression")
    tracks = [symbols]
    if read.sides:
        tracks += [rng.integers(fmt.count, size=n) for _ in range(2)]
    if medium.jitter:
        tracks = [s + fmt.count * rng.integers(2, size=n) for s in tracks]
    coeff = [
        projected_tiles(s, fmt, medium, rng.normal(0, read.threshold_rms, n))
        for s in tracks
    ]
    g, d, e = kernels(
        fmt, medium, read.order, read.reach, read.samples, read.sides, read.side_phase
    )
    dims = (fmt.ticks * read.samples, 2 * read.order**2)
    G = g.reshape(-1, np.prod(dims))
    D = d.reshape(G.shape)
    E = e.reshape(G.shape)
    # Stack the three interpolation terms for one matrix product.
    M = np.concatenate([G.real, G.imag, D.real, D.imag, E.real, E.imag], axis=1)
    y, dt = drift(n, rng, read) if shifts is None else shifts
    currents = np.empty((n, *dims[:1], 4))
    for i in range(0, n, 1024):
        ix = np.arange(i, min(n, i + 1024))
        v = np.concatenate(
            [
                s[(ix + j) % n]
                for s in coeff
                for j in range(-read.reach, read.reach + 1)
            ],
            axis=1,
        )
        a, b, ax, bx, axx, bxx = np.split(multiply(v.astype(np.float32), M), 6, axis=1)
        radial = y[ix, None].astype(np.float32)
        field = (
            (a + (ax + axx * radial) * radial) + 1j * (b + (bx + bxx * radial) * radial)
        ).reshape(-1, *dims)
        currents[ix] = power(field, read)
    # Shift the read clock in physical space, using quadratic interpolation.
    flat = currents.reshape(-1, 4)
    delta = np.repeat(dt * read.samples / T, dims[0])[:, None]
    left, right = np.roll(flat, 1, axis=0), np.roll(flat, -1, axis=0)
    shifted = flat + 0.5 * delta * ((right - left) + delta * (right + left - 2 * flat))
    mu = shifted.reshape(-1, read.samples, 4).mean(axis=1) * read.electrons
    if np.min(mu) < 0 or not np.isfinite(mu).all():
        raise ValueError("nonphysical detector output")
    counts = rng.poisson(mu) if read.shot else mu
    counts = counts + rng.normal(0, read.read_noise, mu.shape)
    return (counts / read.electrons).reshape(n, fmt.ticks, 4)
