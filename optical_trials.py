"""Paired readout experiments on fixed realizations of simulated tracks.

The original simulator is left unchanged. Detector readings, fixed training sequence,
format, and frame-length metadata are the only inputs to the recovery path.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
from scipy.special import expit
import pupil_zones
from medium import (
    FORMATS,
    Format,
    T,
    V,
    GB_TICK,
    PITCH,
    medium_for,
    grid,
    basis,
    projected_tiles,
    multiply,
)
from optics import Read, transfer, pupil, drift
import packet
import denser_code
from confidence import protect, repair, soft_read
from channel import pilot

# Additional custom formats concentrate on a physically independent radial offset,
# or push the size + timing scheme into shorter slots.
CASES = {
    **FORMATS,
    "fast32": Format(
        "fast32", 4, (8, 1, 4), (1.46, 2.4), timing=37, log_steps=True, taper=9
    ),
    "split32": Format(
        "split32",
        4,
        (8, 2, 2),
        (1.48, 2.04),
        lateral=0.63,
        timing=25,
        log_steps=True,
        taper=10,
    ),
    "split16": Format(
        "split16", 3, (8, 2, 1), (1.40, 1.97), lateral=0.65, log_steps=True
    ),
    "lateral16": Format(
        "lateral16", 4, (8, 2, 1), (1.4, 2.03), lateral=0.7, log_steps=True
    ),
    "tight4": Format("tight4", 2, (4, 1, 1), (1.3, 1.9), log_steps=True),
}
TRAIN = 2048
SINGLE = ((0.0, 0.0),)
REPEAT = SINGLE * 2
INTERLACE = ((-T / 4, 0.0), (T / 4, 0.0))
RADIAL = ((0.0, -48.0), (0.0, 48.0))
DIAGONAL = ((-T / 4, -48.0), (T / 4, 48.0))


@dataclass(frozen=True)
class Layout:
    base: str
    phase_bit: bool = False
    degree: int = 17

    def wire(self, bits):
        if self.degree == 0:
            return bits
        return (
            protect(bits)
            if self.degree == 17
            else denser_code.protect(bits, self.degree)
        )

    def correct(self, llr):
        if self.degree == 0:
            return (llr < 0).astype(np.uint8)
        return (
            repair(llr) if self.degree == 17 else denser_code.repair(llr, self.degree)
        )

    @property
    def fmt(self):
        return CASES[self.base]

    @property
    def labels(self):
        f = self.fmt
        if not self.phase_bit:
            return f
        a, b, c = f.levels
        if b != 1:
            raise ValueError("radial label already occupied")
        return replace(f, levels=(a, 2, c))

    def split(self, s):
        if not self.phase_bit:
            return s, None
        m = self.fmt.levels[-1]
        return (s // (2 * m)) * m + s % m, (2 * ((s // m) % 2) - 1).astype(float)


@dataclass(frozen=True)
class Settings:
    # Angle of the conditional phase marks in radians. 0 forces identical marks.
    angle: float = 0.0
    # All marks have a common complex reflectance relative to blank.
    ratio: complex = 0.5
    reference: bool = False
    rings: bool = False
    ref_rms: float = 0.0
    local: float = 3.0
    scans: tuple = SINGLE
    # Signal photons per pass relative to one ordinary scan.
    dose: float = 1.0


def dominant(tables, seq):
    a, b, c = tables
    i, j, k = np.roll(seq, 1), seq, np.roll(seq, -1)
    u, v, w = a[i], b[i, j], c[j, k]
    return np.maximum(np.maximum(u, v), w), np.where(
        (u > v) & (u > w), -1, np.where(w > v, 1, 0)
    )


@lru_cache(maxsize=4)
def spatial(fmt, med, signed):
    B, tables, res = basis(fmt, med)
    if res > 0.002:
        raise ArithmeticError("inadequate basis")
    if not signed:
        return B
    # Also span signed, cropped shapes where two footprints touch.
    rng = np.random.default_rng(1729)
    seq = rng.integers(len(tables[0]), size=4096)
    heat, owner = dominant(tables, seq)
    mask = expit(
        (heat - med.threshold * (1 + rng.normal(0, 0.014, (len(seq), 1))))
        / med.transition
    )
    tails = np.concatenate([mask * (owner == -1), mask * (owner == 1)])
    residual = tails - multiply(multiply(tails, B.T), B)
    vals, U = np.linalg.eigh(multiply(residual.T, residual))
    large = U[:, vals > 1e-7].T
    if not len(large):
        return B
    return np.linalg.qr(np.vstack([B, large]).T, mode="reduced")[0].T


def track_coeffs(layout, med, seq, noise, B, phase):
    f = layout.fmt
    if not layout.phase_bit:
        return [projected_tiles(seq, f, med, noise)]
    tables = basis(f, med)[1]
    amp = np.empty((len(seq), len(B)), np.float32)
    signed = np.empty_like(amp)
    for start in range(0, len(seq), 1024):
        end = min(len(seq), start + 1024)
        ix = np.arange(start - 1, end + 1) % len(seq)
        heat, own = dominant(tables, seq[ix])
        mask = expit(
            (heat[1:-1] - med.threshold * (1 + noise[start:end, None])) / med.transition
        )
        rel = phase[(ix[1:-1, None] + own[1:-1]) % len(seq)]
        amp[start:end] = multiply(mask, B.T)
        signed[start:end] = multiply(mask * rel, B.T)
    return [amp, signed]


class Recorded:
    def __init__(self, data, layout, seed, read=Read(), med=None):
        self.layout = layout
        self.seed = seed
        self.read = read
        fmt = layout.fmt
        self.med = med or medium_for(fmt)
        labels = layout.labels
        wire = layout.wire(packet.encode(data))
        self.outer_bits = packet.encoded_bits(len(data))
        symbols = np.r_[pilot(labels, TRAIN), labels.pack(wire)]
        self.n = len(symbols)
        # Separate, reproducible material RNG. It is never called during rereads.
        rng = np.random.default_rng(seed)
        B = spatial(fmt, self.med, layout.phase_bit)
        seqs = [symbols]
        if read.sides:
            seqs.extend(rng.integers(labels.count, size=self.n) for _ in range(2))
        self.tracks = []
        for states in seqs:
            seq, phase = layout.split(states)
            if self.med.jitter:
                seq = seq + fmt.count * rng.integers(2, size=self.n)
            noise = rng.normal(0, read.threshold_rms, self.n)
            self.tracks.append(track_coeffs(layout, self.med, seq, noise, B, phase))


@lru_cache(maxsize=5)
def projected(layout, med, order, reach, samples, sides, side_phase, offset, rings):
    """Use actual shifted illumination and collection, no digital upsampling."""
    fmt = layout.fmt
    B = spatial(fmt, med, layout.phase_bit)
    x, y, area = grid(fmt, med)
    X, Y = offset
    centres = ((np.arange(samples * fmt.ticks) + 0.5) / samples - fmt.ticks / 2) * T + X
    matrices = []
    integral = pupil_zones.pupil_transfer if rings else transfer
    for track in (0, -1, 1) if sides else (0,):
        for j in range(-reach, reach + 1):
            x0 = x[None, :] + (j + track * side_phase) * fmt.width - centres[:, None]
            vals = []
            for dy in (0.0, -22.0, 22.0):
                F = integral(x0, y[None, :] + track * PITCH - Y - dy, area, order)
                vals.append(multiply(B, F.transpose(1, 0, 2).reshape(len(x), -1)))
            a, b, c = vals
            matrices.append(
                np.concatenate(
                    [
                        a.real,
                        a.imag,
                        (c - b).real / 44,
                        (c - b).imag / 44,
                        (b + c - 2 * a).real / (2 * 22**2),
                        (b + c - 2 * a).imag / (2 * 22**2),
                    ],
                    axis=1,
                ).astype(np.float32)
            )
    return np.vstack(matrices)


def field(v, M, radial, dims):
    a, b, d, e, p, q = np.split(multiply(v, M), 6, axis=1)
    z = radial[:, None].astype(np.float32)
    return (a + z * (d + z * p) + 1j * (b + z * (e + z * q))).reshape(-1, *dims)


def sectors(values, weights):
    if weights.ndim == 2:
        return pupil_zones.integrate(values, weights)
    return np.einsum(
        "...ij,j->...i", values.reshape(*values.shape[:-1], 4, -1), weights
    )


def integrals(F, G, cfg, weights):
    # An optional extra bit changes only the argument of the written field.
    # The lower half of the pupil must be conjugated BEFORE complex contrast.
    A = np.concatenate([F, F.conj()], axis=-1)
    E = 1 + (cfg.ratio * np.cos(cfg.angle) - 1) * A
    if cfg.angle and G is not None:
        E += 1j * cfg.ratio * np.sin(cfg.angle) * np.concatenate([G, G.conj()], axis=-1)
    energy = sectors(abs(E) ** 2, weights)
    if not cfg.reference:
        return energy
    coherent = sectors(E, weights)
    return np.concatenate([energy, coherent.real, coherent.imag], axis=-1)


def optical_pass(disc, offset, cfg, index):
    """Return noiseless sector integrals before detector shot noise."""
    r = disc.read
    fmt = disc.layout.fmt
    n = disc.n
    jitter_rng = np.random.default_rng([disc.seed, 153, index])
    radial, dt = drift(n, jitter_rng, r)
    M = projected(
        disc.layout,
        disc.med,
        r.order,
        r.reach,
        r.samples,
        r.sides,
        r.side_phase,
        offset,
        cfg.rings,
    )
    nodes = pupil_zones.nodes if cfg.rings else pupil
    u, _, beta = nodes(r.order)
    dims = (fmt.ticks * r.samples, len(u))
    nc = 12 if cfg.reference else 4
    samples = np.empty((n, dims[0], nc))
    for start in range(0, n, 1024):
        ix = np.arange(start, min(n, start + 1024))

        def part(k):
            V = np.concatenate(
                [
                    track[k][(ix + j) % n]
                    for track in disc.tracks
                    for j in range(-r.reach, r.reach + 1)
                ],
                axis=1,
            )
            return field(V, M, radial[ix], dims)

        F = part(0)
        G = part(1) if disc.layout.phase_bit and cfg.angle else None
        samples[ix] = integrals(F, G, cfg, beta)
    flat = samples.reshape(-1, nc)
    d = np.repeat(dt * r.samples / T, dims[0])[:, None]
    left, right = np.roll(flat, 1, axis=0), np.roll(flat, -1, axis=0)
    shifted = flat + 0.5 * d * ((right - left) + d * (right + left - 2 * flat))
    return shifted.reshape(n, fmt.ticks, r.samples, nc).mean(axis=2)


def detect(integrated, disc, cfg, index):
    r = disc.read
    rng = np.random.default_rng([disc.seed, 541, index])
    photons = r.electrons * cfg.dose

    def counts(expect):
        if np.any(expect < 0) or not np.isfinite(expect).all():
            raise ArithmeticError("invalid light level")
        X = rng.poisson(expect) if r.shot else expect
        return X + rng.normal(0, r.read_noise, expect.shape)

    power = integrated[:, :, :4]
    if not cfg.reference:
        return counts(photons * power) / photons
    # Ideal 90-degree optical hybrid: 50/50 split for I and Q, then
    # two balanced ports per arm. A separate local oscillator supplies light.
    corr = integrated[:, :, 4:8] + 1j * integrated[:, :, 8:]
    ref = np.random.default_rng([disc.seed, 253, index])
    drift_phase = ref.normal(0, cfg.ref_rms, (disc.n, 1, 1))
    corr = corr * np.exp(-1j * drift_phase)
    out = []
    for quad in [corr.real, corr.imag]:
        dc = power + cfg.local**2 / 4
        signal = 2 * cfg.local * quad
        a = counts(photons * (dc + signal) / 4)
        b = counts(photons * (dc - signal) / 4)
        out.append((a - b) / (photons * cfg.local))
    return np.concatenate(out, axis=1)


def readout(disc, cfg):
    if cfg.angle and not disc.layout.phase_bit:
        raise ValueError("phase marks require a second writable state")
    return np.concatenate(
        [
            detect(optical_pass(disc, offset, cfg, i), disc, cfg, i)
            for i, offset in enumerate(cfg.scans)
        ],
        axis=1,
    )


def decode(obs, layout, outer_bits):
    llr = soft_read(obs, layout.labels, TRAIN)
    bits = layout.correct(llr)[:outer_bits]
    try:
        recovered = packet.decode(bits)
    except ValueError:
        recovered = None
    return recovered, llr, bits


def score(obs, layout, outer_bits, data, passes):
    out, llr, bits = decode(obs, layout, outer_bits)
    outer = packet.encode(data)
    error = (llr < 0) != layout.wire(outer)
    f = layout.labels
    rate = len(data) * 8 / (len(obs) * f.ticks)
    q = rate * V / T * 1e3 / 8
    return dict(
        exact=out == data,
        bytes=len(data),
        cells=len(obs),
        bits=len(llr),
        raw_errors=int(error.sum()),
        after_inner=int((bits != outer).sum()),
        ber_percent=round(100 * float(error.mean()), 4),
        per_bit_percent=(error.reshape(-1, f.bits).mean(axis=0) * 100)
        .round(3)
        .tolist(),
        projected_GB=round(rate * GB_TICK, 3),
        write_MBps=round(q, 3),
        read_MBps=round(q / passes, 3),
    )
