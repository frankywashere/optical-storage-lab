"""Free-pitch writing on one existing groove. Distances in nm and time in ns."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from numba import njit
from scipy.optimize import brentq
from medium import WL, NA, AREA, PITCH, V
from land500 import pack, unpack
import packet

OUT = Path(__file__).parent / "drive_results"
OUT.mkdir(exist_ok=True)
LENGTH = 4 * AREA * 1e12 / PITCH
NX, NY = 170, 12
N = NX * NY
assert N == packet.encoded_bits(211)
SIGMA = 0.514 * WL / NA / 2.35482
# These are nominal calibration values, not measured levels for stored bits.
MOD = (0.410, 0.390, 0.375, 0.420)
OPC = (17.05, 19.60, 19.80, 16.35)
# Photon scenarios borrow relative reflectance from an experimental stack.
REF = (0.025, 0.033, 0.032, 0.036)


@dataclass(frozen=True)
class Design:
    pitch: float = 160.0
    bits: int = 2
    speed: float = 15.38
    width: float = 5.0
    top: float = 1.15
    gamma: float = 1
    read_speed: float = 15.38
    stagger: bool = False
    strategy: str = "power"
    layer: int = 2
    res: int = 8
    dt: float = 0.25
    noise: float = 0.01
    jitter: float = 3.0
    cooling: float = 2.5
    diffusion: float = 300.0
    gain: float = 1.0
    blur: float = 1.0
    phase: float = 0.0
    read_hole: float = 0.0
    bandwidth: float = 95.0
    extra: float = 0.0
    read_offset: float = 0.0
    tracks: int = 1
    relief: float = 0.0
    land_gain: float = 1.0
    row_shift: float = 0.0
    check: int = 32
    training: int = 2
    reserve: float = 0.04

    @property
    def bytes_per_site(self):
        return (243 - self.check) * self.bits / N * (1 - self.reserve)

    @property
    def gb(self):
        return self.tracks * LENGTH / self.pitch * self.bytes_per_site / 1.0e9

    @property
    def rate(self):
        return self.bytes_per_site * min(self.read_speed, self.speed) * 1e3 / self.pitch

    @property
    def size(self):
        return 1 << self.bits


@lru_cache(24)
def heat_table(speed, width, dt, tau, diff, sigma):
    # Moving Gaussian, finite rectangular pulse. Unit peak power, no cooling
    # other than exponential vertical loss and in-plane diffusion.
    n = round(width / dt)
    assert np.isclose(n * dt, width)
    x = np.arange(-280, 281, 4)
    y = np.arange(0, 197, 4)
    age = dt * np.arange(round((width + 15) / dt))
    h = np.zeros((len(x), len(y), len(age)))
    for j in range(n):
        t = age[: len(age) - j]
        pos = ((j + 0.5) * dt - width / 2) * speed
        v = sigma**2 + 2 * diff * t
        a = (sigma**2 / v) * np.exp(-t / tau) * dt
        xx = np.exp(-0.5 * (x[:, None] - pos) ** 2 / v)
        yy = np.exp(-0.5 * y[:, None] ** 2 / v)
        h[:, :, j:] += xx[:, None, :] * yy[None, :, :] * a
    return h.astype(np.float32)


@lru_cache(None)
def reference():
    # Chosen conversion scale. Equate the axial 50% length in a 6.625 ns
    # exposure to 2T. This does not establish absolute thermal response.
    h = heat_table(V, 6.625, 0.125, 2.5, 300.0, SIGMA)[:, 0]

    def f(p):
        c = 1 - np.exp(-np.maximum(h * p - 1, 0).sum(axis=1) * 0.125 / 0.5)
        sel = np.flatnonzero(c >= 0.5)
        if len(sel) < 2:
            return -116.52
        i, j = sel[0], sel[-1]
        left = i - (c[i] - 0.5) / (c[i] - c[i - 1])
        right = j + (c[j] - 0.5) / (c[j] - c[j + 1])
        return (right - left) * 4 - 116.52

    return brentq(f, 0.3, 0.9)


@lru_cache(128)
def levels(speed, width, dt, top, gamma, bits, strategy, tau, diff, blur):
    h = heat_table(speed, width, dt, tau, diff, SIGMA * blur)
    peak = reference() * top
    keep = h.max(axis=2) * peak >= 1.0
    hh = h[keep]
    weights = np.where(np.where(keep)[1] == 0, 1.0, 2.0)

    def area(p):
        val = -np.expm1(-np.maximum(hh * p - 1.0, 0).sum(axis=1) * dt / 0.5)
        return 16 * float(np.sum(val * weights))

    a = area(peak)
    if a < 1000:
        raise ValueError("no appreciable mark at this normalised power")
    if strategy == "linear":
        return np.linspace(0, peak, 2**bits), a
    # Choose equal changes in integrated optical conversion, including zero.
    grid = np.linspace(0.0, 1.0, 2**bits) ** gamma
    p = (
        [0.0]
        + [brentq(lambda z: area(z) - a * v, 0, peak, xtol=1e-7) for v in grid[1:-1]]
        + [peak]
    )
    if strategy == "equal_hot":
        p[1:] = np.linspace(p[1], p[-1], len(p) - 1)
    return np.array(p), a


def program(d):
    return levels(
        d.speed,
        d.width,
        d.dt,
        d.top,
        d.gamma,
        d.bits,
        d.strategy,
        d.cooling,
        d.diffusion,
        d.blur,
    )


@njit
def local(h, x, y, t):
    i = int(x)
    j = int(y)
    fx = x - i
    fy = y - j
    return ((1 - fx) * h[i, j, t] + fx * h[i + 1, j, t]) * (1 - fy) + (
        (1 - fx) * h[i, j + 1, t] + fx * h[i + 1, j + 1, t]
    ) * fy


@njit
def add_profile(
    dest, h, energy, xerr, yerr, dx, s, step, width, dt, speed, stagger, tracks
):
    # For each new pulse, integrate its incremental reaction above threshold.
    # Preserve the residual heat from the preceding pulse at the same location.
    # Where two pulses act on the same material the dose adds before saturation.
    lim = int((width + 6) / dt)
    for row in range(energy.shape[0]):
        shift = s // 2 if stagger and row % 2 == 1 else 0
        for col in range(energy.shape[1]):
            p = energy[row, col]
            if p <= 0:
                continue
            prev = (col - 1) % energy.shape[1]
            q = energy[row, prev]
            x0 = xerr[row, col]
            sep = dx + x0 - xerr[row, prev]
            lag = sep / speed / dt
            delay = int(lag)
            f = lag - delay
            for iy in range(-s * tracks // 2, s * tracks // 2):
                ys = iy * 320 / (s * tracks)
                y = abs(ys - yerr[row, col]) / step
                yp = abs(ys - yerr[row, prev]) / step
                if y >= h.shape[1] - 1:
                    continue
                for ix in range(-int(215 * s / dx), int(215 * s / dx) + 1):
                    u = ix * dx / s - x0
                    x = (u + 280) / step
                    xp = x + sep / step
                    if x < 0 or x >= h.shape[0] - 1:
                        continue
                    height = 0.0
                    for t in range(lim):
                        v = local(h, x, y, t) * p
                        old = 0.0
                        if (
                            q > 0
                            and xp >= 0
                            and xp < h.shape[0] - 1
                            and yp < h.shape[1] - 1
                            and delay + t + 1 < h.shape[2]
                        ):
                            old = q * (
                                (1 - f) * local(h, xp, yp, t + delay)
                                + f * local(h, xp, yp, t + delay + 1)
                            )
                        height += max(0.0, v + old - 1.0) - max(0.0, old - 1.0)
                    dest[
                        (row * s + iy) % dest.shape[0],
                        (col * s + shift + ix) % dest.shape[1],
                    ] += height * dt / 0.5


def write(d, states, rng):
    s = d.res
    assert s % 2 == 0
    h = heat_table(d.speed, d.width, d.dt, d.cooling, d.diffusion, d.blur * SIGMA)
    power, a = program(d)
    x, y = rng.normal(0, d.jitter, (2, NY, NX))
    if d.tracks == 2:
        x[1::2] += d.row_shift
    # The laser moves in x, so timing displacement also changes pulse separation.
    if (d.pitch + x - np.roll(x, 1, axis=1)).min() < d.width * d.speed:
        raise ValueError("two pulse envelopes overlap")
    w = power[states] * d.gain * rng.normal(1, d.noise, (NY, NX))
    if d.tracks == 2:
        w[1::2] *= d.land_gain
    rho = np.zeros((NY * s, NX * s))
    add_profile(
        rho, h, w, x, y, d.pitch, s, 4, d.width, d.dt, d.speed, d.stagger, d.tracks
    )
    return -np.expm1(-rho)


def sample(d, seed):
    rng = np.random.default_rng(seed)
    source = [rng.bytes(243 - d.check) for _ in range(d.bits)]
    assert d.check == packet.R
    bits = np.column_stack([packet.encode(b) for b in source])
    states = pack(bits).reshape(NY, NX)
    return source, bits, states, write(d, states, rng), rng


def bits_from(states, k):
    return unpack(np.asarray(states, dtype=int), k)
