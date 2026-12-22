"""Hypothetical write-once track. Units are nm, ns, and a normalized heat threshold."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.special import expit

T = 58.26
PITCH = 320.0
NA = 0.85
WL = 405.0
V = 15.38  # nm/ns at nominal 4x
AREA = np.pi * (58**2 - 24**2)  # square mm per layer
PATH = 4 * AREA * 1e12 / PITCH  # nm for four ideal annuli
GB_TICK = PATH / T / 8e9


@dataclass(frozen=True)
class Medium:
    diffusivity: float = 300.0  # nm^2/ns, lateral diffusivity
    cooling: float = 2.5  # ns, effective vertical loss
    sigma: float = 0.514 * WL / NA / 2.35482  # approximate Airy intensity FWHM
    threshold: float = 1.0
    transition: float = 0.018
    separation: float = 55.0  # centres of the two incoherent spots at +/- this
    slices: int = 5
    quantize: bool = False  # round burst centres to T/16
    jitter: float = 0.0  # random +/- offset in nm, constant over a symbol
    grid: int = 4  # samples per T on the material


@dataclass(frozen=True)
class Format:
    name: str
    ticks: int
    # (number of energy, lateral, timing states) for one burst
    levels: tuple = (1, 2, 1)
    energy: tuple = (1.52, 1.52)
    lateral: float = 0.85  # relative power imbalance
    timing: float = 0.0  # nm
    slant: bool = False
    log_steps: bool = False
    taper: float = 0.0  # reduce displacement at higher energy, nm

    @property
    def count(self):
        return int(np.prod(self.levels))

    @property
    def bits(self):
        assert self.count.bit_count() == 1
        return self.count.bit_length() - 1

    @property
    def width(self):
        return T * self.ticks

    def attributes(self):
        return np.array(
            list(
                product(
                    *[np.linspace(-1, 1, n) if n > 1 else [0.0] for n in self.levels]
                )
            )
        )

    def bursts(self):
        """Each row is a symbol. Each burst is (x, energy, radial imbalance).
        A burst spans half a clock period. Absolute dose remains uncalibrated.
        """
        p, y, x = self.attributes().T
        if self.slant:
            # Use a centred preamble and steer only the last burst.
            return np.array(
                [
                    [
                        (-1.40 * T, 1.82, 0.0),
                        (0.0, 1.68, 0.0),
                        (1.40 * T, 1.55, s * self.lateral),
                    ]
                    for s in y
                ]
            )
        lo, hi = self.energy
        power = (
            lo * (hi / lo) ** ((p + 1) / 2)
            if self.log_steps
            else lo + (p + 1) * (hi - lo) / 2
        )
        return np.stack(
            [x * (self.timing - self.taper * p), power, y * self.lateral], axis=-1
        )[:, None, :]

    def bit_table(self):
        """Gray-code each physical dimension independently."""
        table = []
        for levels in product(*(range(n) for n in self.levels)):
            row = []
            for index, n in zip(levels, self.levels):
                g = index ^ (index >> 1)
                row += [(g >> b) & 1 for b in reversed(range(n.bit_length() - 1))]
            table.append(row)
        return np.array(table, dtype=np.uint8)

    def pack(self, bits):
        mult = 2 ** np.arange(self.bits)[::-1]
        lookup = np.argsort(self.bit_table() @ mult)
        return lookup[np.asarray(bits).reshape(-1, self.bits) @ mult]


FORMATS = {
    f.name: f
    for f in [
        Format("slant", 8, slant=True),
        Format("power4", 5, (4, 1, 1), (1.65, 2.22)),
        Format("pair4", 5, (2, 2, 1), (1.52, 1.90)),
        Format("mix8", 5, (4, 2, 1), (1.49, 1.93)),
        Format("time8", 5, (2, 2, 2), (1.52, 1.88), 0.85, 24),
        Format("time16", 5, (4, 2, 2), (1.49, 1.93), 0.85, 24),
        Format("dense8", 4, (2, 2, 2), (1.51, 1.81), 0.82, 19),
        Format("dense16", 4, (4, 2, 2), (1.48, 1.84), 0.82, 19),
        Format("tight8", 3, (2, 2, 2), (1.47, 1.67), 0.78, 14),
    ]
}


def grid(fmt, m):
    dx = T / m.grid
    dy = PITCH / round(PITCH / dx)
    x = (np.arange(fmt.ticks * m.grid) + 0.5) * dx - fmt.width / 2
    y = (np.arange(round(PITCH / dx)) + 0.5) * dy - PITCH / 2
    return (*[v.ravel() for v in np.meshgrid(x, y)], dx * dy)


def deposits(fmt, m):
    # Common normalized dose scale of 1.15, independent of the time grid.
    parts = []
    for x, p, s in fmt.bursts().transpose(1, 2, 0):
        if m.quantize:
            x = np.round(x / (T / 16)) * (T / 16)
        for i in range(m.slices):
            xx = x + T * 0.5 * ((i + 0.5) / m.slices - 0.5)
            parts.append(np.stack([xx, 1.15 * p / m.slices, s], axis=1))
    pulses = np.stack(parts, axis=1)
    if m.jitter:
        diff = np.array([m.jitter, 0, 0])
        pulses = np.concatenate([pulses - diff, pulses + diff])
    assert np.all(np.diff(pulses[:, :, 0], axis=1) > 0)
    assert np.max(abs(pulses[:, :, 0])) < fmt.width / 2
    return pulses


def response(x, y, dx, energy, balance, age, m):
    """2D heat kernel for a Gaussian pulse, including leakage into the stack."""
    var = m.sigma**2 + 2 * m.diffusivity * age
    amp = energy * (m.sigma**2 / var) * np.exp(-age / m.cooling)
    xp = (x - dx) ** 2
    return (
        0.5
        * amp
        * (
            (1 + balance) * np.exp(-0.5 * (xp + (y - m.separation) ** 2) / var)
            + (1 - balance) * np.exp(-0.5 * (xp + (y + m.separation) ** 2) / var)
        )
    )


def exposure(fmt, m, shift, prior=True):
    """Peak within the central tile during one symbol, conditioned on its predecessor."""
    x, y, _ = grid(fmt, m)
    pulses = deposits(fmt, m)
    origin = fmt.width * shift
    peak = np.zeros((len(pulses) if prior else 1, len(pulses), len(x)))
    for j in range(pulses.shape[1]):
        now = pulses[None, :, j, 0, None] + origin + 0.25 * T / m.slices
        heat = np.zeros_like(peak)
        for sym in [-1, 0] if prior else [0]:
            bank = pulses[:, None] if sym else pulses[None, :]
            for i in range(pulses.shape[1] if sym else j + 1):
                dx, p, s = np.moveaxis(bank[:, :, i, :], -1, 0)[:, :, :, None]
                dx = dx + origin + sym * fmt.width
                heat += response(x, y, dx, p, s, (now - dx) / V, m)
        np.maximum(peak, heat, out=peak)
    return peak


def heat_tables(fmt, m):
    # Tile extends half a symbol either side. Include neighbouring bursts that
    # spill across both boundaries. Retain one symbol of previous heat history.
    a = exposure(fmt, m, -1, False)[0]
    b = exposure(fmt, m, 0)
    c = exposure(fmt, m, 1)
    return a, b, c


def tile_heat(tables, i, j, k):
    a, b, c = tables
    return np.maximum(np.maximum(a[i], b[i, j]), c[j, k])


def peaks(fmt, m):
    if m.jitter:
        raise ValueError("Specify individual jitter states when building the full map")
    indexes = np.arange(fmt.count**3)
    i, j, k = np.unravel_index(indexes, (fmt.count,) * 3)
    return tile_heat(heat_tables(fmt, m), i, j, k)


def patterns(fmt, m):
    return expit((peaks(fmt, m) - m.threshold) / m.transition)


def multiply(a, b):
    # The Accelerate BLAS in some macOS NumPy builds raises spurious FPE
    # flags. Check every matrix product for finite outputs explicitly.
    with np.errstate(all="ignore"):
        v = a @ b
    if not np.isfinite(v).all():
        raise ValueError("nonfinite matrix product")
    return v


@lru_cache(maxsize=5)
def basis(fmt, m):
    """Low-rank representation of the tile shapes for fast optical integration."""
    tables = heat_tables(fmt, m)
    # The codebook is independent of frame data. Include local threshold shifts.
    n = len(tables[0])
    ids = np.random.default_rng(8432).choice(n**3, min(1536, n**3), replace=False)
    h = tile_heat(tables, *np.unravel_index(ids, (n,) * 3))
    masks = np.concatenate(
        [
            expit((h - m.threshold * r) / m.transition)
            for r in (0.965, 0.98, 0.99, 1.0, 1.01, 1.02, 1.035)
        ]
    )
    if len(masks) < masks.shape[1]:
        vals, U = np.linalg.eigh(multiply(masks, masks.T))
        U = U[:, vals > vals[-1] * 1e-11]
        if U.shape[1] == 0:
            raise ValueError("no written marks")
        B = multiply(U.T, masks) / np.sqrt(vals[-U.shape[1] :, None])
    else:
        vals, U = np.linalg.eigh(multiply(masks.T, masks))
        B = U[:, vals > vals[-1] * 1e-11].T
    coeff = multiply(masks, B.T)
    residual = float(np.max(np.abs(masks - multiply(coeff, B))))
    return B, tables, residual


def projected_tiles(symbols, fmt, m, drifts):
    # Local fractional variation in the reaction threshold. Constant across
    # each cell, independent between cells. This is a material stress test.
    B, tables, _ = basis(fmt, m)
    out = np.empty((len(symbols), len(B)), dtype=np.float32)
    pre, post = np.roll(symbols, 1), np.roll(symbols, -1)
    for j in range(0, len(symbols), 2048):
        sl = slice(j, j + 2048)
        heat = tile_heat(tables, pre[sl], symbols[sl], post[sl])
        values = expit((heat - m.threshold * (1 + drifts[sl, None])) / m.transition)
        out[sl] = multiply(values, B.T)
    return out


def tile_ids(s, n):
    return (np.roll(s, 1) * n + s) * n + np.roll(s, -1)


def stats(fmt, m):
    x, y, area = grid(fmt, m)
    patterns_all = patterns(fmt, m)
    ids = np.arange(fmt.count) * (1 + fmt.count + fmt.count**2)
    masks = patterns_all[ids]
    motion = fmt.bursts()[:, :, [0, 1, 2]].tolist()
    weights = masks / masks.sum(axis=1, keepdims=True)
    # The last above-threshold point in each half measures tail asymmetry.
    edges = []
    for mask in masks:
        row = []
        for keep in [y > 0, y < 0]:
            region = x[keep & (mask > 0.5)]
            row.append(round(float(region.max()), 2) if region.size else None)
        edges.append(row)
    width = fmt.width
    return dict(
        area_nm2=(masks.sum(axis=1) * area).round(1).tolist(),
        cx_nm=multiply(weights, x).round(2).tolist(),
        cy_nm=multiply(weights, y).round(2).tolist(),
        last_x_top_bottom_nm=edges,
        bursts=motion,
        max_radial_edge=float(patterns_all[:, abs(y) == max(abs(y))].max()),
        min_peak=float(patterns_all.max(axis=1).min()),
        slot_nm=width,
    )


# Additional single-spot formats. Parameters frozen before the file trials.
FORMATS.update(
    {
        f.name: f
        for f in [
            Format("size8", 4, (8, 1, 1), (1.32, 2.37), log_steps=True),
            Format("early16", 5, (8, 1, 2), (1.415, 2.40), timing=28, log_steps=True),
            Format(
                "adaptive16",
                5,
                (8, 1, 2),
                (1.415, 2.40),
                timing=30,
                log_steps=True,
                taper=15,
            ),
            Format(
                "crowded16",
                4,
                (8, 1, 2),
                (1.415, 2.40),
                timing=23,
                log_steps=True,
                taper=12,
            ),
            Format(
                "extra32",
                5,
                (8, 1, 4),
                (1.46, 2.4),
                timing=46,
                log_steps=True,
                taper=10,
            ),
            Format("small8", 3, (8, 1, 1), (1.32, 2.37), log_steps=True),
            Format("bright16", 4, (16, 1, 1), (1.32, 2.37), log_steps=True),
        ]
    }
)


def medium_for(fmt):
    return Medium(separation=0.0) if fmt.levels[1] == 1 else Medium()
