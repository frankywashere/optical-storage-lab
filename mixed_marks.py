"""Simulate independently set mark dimensions and a 16-sector return pupil.

One rectangular mark per timed slot. Synthetic, write-once ideal mastering.
The receiver uses detector counts, a clock and a separate optical model only.
"""

from dataclasses import dataclass, asdict, replace
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
import pupil_zones
from medium import WL, PITCH, AREA, multiply
import packet

OUT = Path(__file__).parent / "combo_results"
GEOMETRIES = {25: (74.50, 1), 50: (74.50, 2), 100: (55.87, 3), 128: (58.26, 4)}
INDEX = 1.60
BYTES = 211
SYMS = 2040
FEATURES = ("length", "width", "offset", "depth", "reflectance")


@dataclass(frozen=True)
class Format:
    ticks: int = 5
    short: float = 2.0
    long: float = 3.0
    timing: float = 0.45
    narrow: float = 100.0
    wide: float = 196.0
    lateral: float = 42.0
    phase: float = 1.0
    low: float = 0.40
    high: float = 0.98
    mode: str = "five"
    parity: tuple = ()


@dataclass(frozen=True)
class Run:
    order: int = 4
    reach: int = 2
    neighbors: bool = True
    sector: str = "split"
    depth_noise: float = 0.0
    amp_noise: float = 0.0
    placement: float = 0.0
    size: float = 0.0
    full_count: float = 50000.0
    iterations: int = 3
    # A rectangular-pit reader cannot create an extra symbol if reflectivity
    # is physically determined by another variable.
    coupled: bool = False
    depth_link: bool = False
    rotate: bool = False
    stagger: float = 0.0


def codebook(fmt):
    if fmt.mode in ("width2", "width4"):
        return ("length", "width", "time") + (
            ("width2",) if fmt.mode == "width4" else ()
        )
    return (
        FEATURES
        + dict(five=(), depth4=("depth2",), time=("time",), both=("depth2", "time"))[
            fmt.mode
        ]
    )


def labels(fmt):
    n = len(codebook(fmt))
    return (np.arange(1 << n)[:, None] >> np.arange(n)) & 1


def parameters(fmt):
    b = labels(fmt)
    length = np.where(b[:, 0], fmt.long, fmt.short)
    width = np.where(b[:, 1], fmt.wide, fmt.narrow)
    if fmt.mode in ("width2", "width4"):
        if fmt.mode == "width4":
            gray = 2 * b[:, 1] + (b[:, 1] ^ b[:, 3])
            width = fmt.narrow + (fmt.wide - fmt.narrow) * gray / 3.0
        zero = np.zeros(len(b))
        return length, width, zero, zero, zero + fmt.low, (2 * b[:, 2] - 1) * fmt.timing
    center = (2 * b[:, 2] - 1) * fmt.lateral
    angle = np.pi + fmt.phase * (2 * b[:, 3] - 1)
    if "depth2" in codebook(fmt):
        # Gray levels from negative to positive around pi
        angle = np.pi + (angle - np.pi) * np.where(b[:, 5], 0.55, 1.65)
    amp = np.where(b[:, 4], fmt.high, fmt.low)
    shift = (
        (2 * b[:, -1] - 1) * fmt.timing
        if "time" in codebook(fmt)
        else np.zeros(len(length))
    )
    if fmt.parity:
        if "time" in codebook(fmt):
            raise ValueError("Timing already occupied")
        parity = b[:, fmt.parity].sum(axis=1) % 2
        shift = (2 * parity - 1) * fmt.timing
    return length, width, center, angle, amp, shift


def scale(cap, fmt):
    t, n = GEOMETRIES[cap]
    bits = 8 * BYTES * len(codebook(fmt)) / SYMS
    track = n * AREA * 1e12 / PITCH
    return dict(
        nominal_gb=cap,
        tick_nm=t,
        layers=n,
        net_gb=track / (fmt.ticks * t) * bits / 8e9,
        raw_gb=track / (fmt.ticks * t) * len(codebook(fmt)) / 8e9,
        at_15_38_m_s_MBps=15.38e3 / (fmt.ticks * t) * bits / 8,
        min_gap_ticks=fmt.ticks
        - fmt.long
        - (2 * fmt.timing if "time" in codebook(fmt) or fmt.parity else 0.0),
    )


@lru_cache(maxsize=640)
def shape(tick, ticks, length, width, center, shift, track, reach, order):
    # Use 2-D Gauss quadrature within each reflecting pit. A pupil half has
    # all four annuli, with each annulus split along the track.
    q, w = roots_legendre(5 if order <= 4 else 7)
    x, y = np.meshgrid(
        q * length * tick / 2 + shift * tick, q * width / 2 + center + track * PITCH
    )
    sample = tick * (np.arange(ticks) - (ticks - 1) / 2)
    dx = np.arange(-reach, reach + 1)[:, None] * ticks * tick - sample[None, :]
    f = pupil_zones.pupil_transfer(x.ravel() + dx[..., None], y.ravel(), 1.0, order)
    wt = np.outer(w, w).ravel() * length * tick * width / 4
    return np.einsum("...ij,i->...j", f, wt).astype(np.complex64)


def build(cap, fmt, run):
    tick = GEOMETRIES[cap][0]
    le, wi, ce, an, am, sh = parameters(fmt)
    if scale(cap, fmt)["min_gap_ticks"] < 2.0 - 1e-7:
        raise ValueError("gap below 2T")
    if max(wi) + 2 * fmt.lateral > PITCH:
        raise ValueError("tracks overlap")
    tables = {}
    for tr in [0, -1, 1] if run.neighbors else [0]:
        tables[tr] = np.stack(
            [
                shape(
                    tick,
                    fmt.ticks,
                    length,
                    w,
                    y,
                    x + tr * run.stagger * fmt.ticks,
                    tr,
                    run.reach,
                    run.order,
                )
                for length, w, y, x in zip(le, wi, ce, sh)
            ]
        )
    return tables


def coeffs(fmt, s, depth, amplitude, coupled=False, depth_link=False):
    angle, amp = parameters(fmt)[3:5]
    b = labels(fmt)
    ref = np.where(b[s, 1], fmt.high, fmt.low) if coupled else amp[s]
    if depth_link:
        ref = np.where(b[s, 3], fmt.high, fmt.low)
    return (
        np.clip(ref + amplitude, 0.0, 1.0)
        * np.exp(1j * (angle[s] + 4 * np.pi * INDEX * depth / WL))
        - 1.0
    ).astype(np.complex64)


def intensity(upper, lower, order):
    # For a real mask geometry, lower half is the conjugate of the opposite
    # upper location BEFORE multiplying by each complex reflection coefficient.
    w = pupil_zones.nodes(order)[2]

    def bins(x):
        return np.einsum(
            "...rsk,rsk->...rs", x.reshape(*x.shape[:-1], 4, 2, -1), w.reshape(4, 2, -1)
        )

    u = bins(abs(upper) ** 2)
    d = bins(abs(lower) ** 2)
    return np.concatenate([u, d[..., ::-1]], axis=-1)


def reduce_counts(values, sector):
    if sector == "rings":
        return values.sum(axis=-1)
    if sector == "quad":
        return values.sum(axis=-2)
    if sector == "sum":
        return values.sum(axis=(-1, -2))
    if sector == "split":
        return values
    raise ValueError(sector)


def rotate_bits(bits, inverse=False):
    # Permute which packet uses which mark feature at each location.
    n, columns = bits.shape
    i = np.arange(n)[:, None]
    return bits[i, (np.arange(columns)[None, :] + (-i if inverse else i)) % columns]


class Optics:
    def __init__(self, cap, fmt, run):
        self.fmt, self.run, self.cap = fmt, run, cap
        self.table = build(cap, fmt, run)
        self.states = labels(fmt)
        self.ideal = coeffs(fmt, np.arange(len(self.states)), 0.0, 0.0)
        size = self.table[0].shape[2:]
        self.sky = np.ones((2, *size), np.complex64)
        self.sides = np.zeros_like(self.sky)
        for tr, g in self.table.items():
            for col, j in enumerate(range(-run.reach, run.reach + 1)):
                a = g[:, col]
                value = np.stack(
                    [
                        np.mean(x * self.ideal[:, None, None], axis=0)
                        for x in (a, a.conj())
                    ]
                )
                if tr:
                    self.sides += value
                if tr or j:
                    self.sky += value
        core = self.table[0][:, run.reach]
        a, b = [
            v[None] + x * self.ideal[:, None, None]
            for v, x in zip(self.sky, (core, core.conj()))
        ]
        self.templates = intensity(a, b, run.order)

    def derivatives(self):
        # Differentiate each complex kernel with respect to length, width, x and y.
        # The nominal states always share one cached shape for all phase/contrast levels.
        f, r = self.fmt, self.run
        le, wi, ce, an, am, sh = parameters(f)
        t = GEOMETRIES[self.cap][0]
        derivatives = {}
        for tr in self.table:
            for k in range(4):
                delta = np.eye(4)[k] * [1 / t, 1.0, 1.0, 1 / t]  # 1 nm either way

                def perturbed(sign):
                    a, b, c, d = delta * sign
                    return np.stack(
                        [
                            shape(
                                t,
                                f.ticks,
                                length + a,
                                w + b,
                                y + c,
                                x + d + tr * r.stagger * f.ticks,
                                tr,
                                r.reach,
                                r.order,
                            )
                            for length, w, y, x in zip(le, wi, ce, sh)
                        ]
                    )

                derivatives[tr, k] = (perturbed(1) - perturbed(-1)) * 0.5
        return derivatives

    def render(self, tracks):
        # Add complex fields before integrating. Unknown side tracks are
        # represented by their average field during inference only.
        n = len(tracks[0][0])
        a, b = np.ones((2, n, *self.sky.shape[1:]), np.complex64)
        if len(tracks) == 1:
            a += self.sides[0]
            b += self.sides[1]
        for tr, item in tracks.items():
            states, contrast = item[:2]
            for col, j in enumerate(range(-self.run.reach, self.run.reach + 1)):
                g = self.table[tr][np.roll(states, -j), col]
                if len(item) == 3:
                    for k, variation in enumerate(item[2]):
                        g += (
                            self.deriv[tr, k][np.roll(states, -j), col]
                            * np.roll(variation, -j)[:, None, None]
                        )
                c = np.roll(contrast, -j)[:, None, None]
                a += g * c
                b += g.conj() * c
        return intensity(a, b, self.run.order)

    def acquire(self, seed, stack=False):
        fmt, run = self.fmt, self.run
        files = [
            np.random.default_rng([seed, 200 + i]).bytes(BYTES)
            for i in range(len(codebook(fmt)))
        ]
        bits = np.stack([packet.encode(file) for file in files], axis=1)
        encoded = rotate_bits(bits) if run.rotate else bits
        s = encoded @ (1 << np.arange(bits.shape[1]))
        tracks = {}
        if (run.size or run.placement) and not hasattr(self, "deriv"):
            self.deriv = self.derivatives()
        for tr in range(-2, 3) if stack else self.table:
            rng = np.random.default_rng([seed, 20 + tr])
            k = s if tr == 0 else rng.integers(0, len(self.states), size=SYMS)
            c = coeffs(
                fmt,
                k,
                rng.normal(0, run.depth_noise, SYMS),
                rng.normal(0, run.amp_noise, SYMS),
                run.coupled,
                run.depth_link,
            )
            tracks[tr] = (k, c)
            if run.size or run.placement:
                deviations = (
                    rng.normal(size=(4, SYMS))
                    * np.array([run.size, run.size, run.placement, run.placement])[
                        :, None
                    ]
                )
                tracks[tr] += (deviations.astype(np.float32),)

        def scan(i):
            light = self.render({j: tracks[i + j] for j in self.table})
            return np.random.default_rng([seed, 51 + i]).poisson(light * run.full_count)

        counts = {i: scan(i) for i in (-1, 0, 1)} if stack else scan(0)
        return counts, bits, files

    def decode(self, counts, sector, sides=None, raw=False):
        def features(y):
            return np.sqrt(reduce_counts(y, sector).reshape(len(y), -1).clip(0))

        ref = features(self.templates)

        def match(x):
            return np.argmin(np.sum(ref * ref, axis=1) - 2 * multiply(x, ref.T), axis=1)

        obs = features(counts / self.run.full_count)
        est = match(obs)
        for _ in range(self.run.iterations):
            # Estimate interference from the decoded neighbours, without access
            # to their true labels. Reclassify after subtracting that estimate.
            tracks = {0: (est, self.ideal[est])}
            if sides:
                tracks.update(
                    {j: (value, self.ideal[value]) for j, value in sides.items()}
                )
            pred = self.render(tracks)
            nxt = match(obs - features(pred) + ref[est])
            if np.array_equal(nxt, est):
                break
            est = nxt
        if raw:
            return est
        return self.states[est].astype(np.uint8)

    def check(self, seed, detectors=None, stack=False):
        counts, bits, files = self.acquire(seed, stack)
        results = []
        for sector in detectors or [self.run.sector]:
            if stack:
                side_est = {
                    j: self.decode(counts[j], sector, raw=True) for j in (-1, 1)
                }
                got = self.decode(counts[0], sector, side_est)
            else:
                got = self.decode(counts, sector)
            if self.run.rotate:
                got = rotate_bits(got, inverse=True)
            flags = {}
            features = codebook(self.fmt)
            for name, stream, data in zip(features, got.T, files):
                try:
                    flags[name] = packet.decode(stream) == data
                except ValueError:
                    flags[name] = False
            results.append(
                dict(
                    seed=seed,
                    read_adjacent=stack,
                    config=asdict(self.fmt),
                    reader=asdict(replace(self.run, sector=sector)),
                    **scale(self.cap, self.fmt),
                    exact=all(flags.values()),
                    files=flags,
                    errors=dict(zip(features, (got != bits).sum(axis=0).tolist())),
                )
            )
        return results
