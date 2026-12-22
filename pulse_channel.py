"""Moving-source thermal model and file channel. No measured reaction constants.

Distances in nm, times in ns. One unit of energy would raise the peak of a
stationary instantaneous Gaussian from ambient to the reaction threshold.
"""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import packet
from medium import Medium, V, PITCH, AREA, multiply
from mixed_marks import GEOMETRIES, SYMS, BYTES, Run, Optics, rotate_bits, intensity
from pupil_zones import pupil_transfer


@dataclass(frozen=True)
class Physics:
    cooling: float = 2.5
    diffusion: float = 300.0
    reaction: float = 0.5
    power: int = 1
    sigma: float = Medium().sigma
    dt: float = 0.1


# (pulse centre in ns, duration in ns, fraction of total energy)
PULSES = {
    "short": ((0.0, 0.8, 1.0),),
    "long": ((0.0, 5.6, 1.0),),
    "pair": ((-3.2, 0.8, 0.5), (3.2, 0.8, 0.5)),
    "wide": ((-4.4, 0.8, 0.5), (4.4, 0.8, 0.5)),
    "early": ((-3.2, 0.8, 0.6), (3.2, 0.8, 0.4)),
    "late": ((-3.2, 0.8, 0.4), (3.2, 0.8, 0.6)),
}


def impulses(name, phys):
    times, frac = [], []
    for centre, width, share in PULSES[name]:
        n = round(width / phys.dt)
        if not np.isclose(phys.dt * n, width):
            raise ValueError("Choose a timestep dividing the pulse.")
        times.extend(centre + (np.arange(n) - (n - 1) / 2) * phys.dt)
        frac.extend([share / n] * n)
    return np.array(times), np.array(frac)


def heat(x, y, phys, events):
    """Sum all impulses *before* thresholding, including any earlier mark.
    Each event is (recipe, energy, position). Position includes arrival time.
    """
    dt = phys.dt
    x, y = np.broadcast_arrays(x, y)
    events = [
        (t + pos / V, w * energy)
        for name, energy, pos in events
        for t, w in [impulses(name, phys)]
    ]
    low = min(t.min() for t, w in events)
    high = max(t.max() for t, w in events)
    times = np.arange(low, high + 8 * phys.cooling, dt)
    H = np.zeros((len(times), x.size))
    for t, w in events:
        for ti, wi in zip(t, w):
            age = times - ti
            # Deposit at the nearest simulation tick, then diffuse.
            i = np.searchsorted(age, -dt * 0.5)
            age = age[i:].clip(0)
            var = phys.sigma**2 + 2 * phys.diffusion * age
            r2 = (x.ravel() - V * ti) ** 2 + y.ravel() ** 2
            H[i:] += (wi * phys.sigma**2 / var * np.exp(-age / phys.cooling))[
                :, None
            ] * np.exp(-0.5 * r2[None, :] / var[:, None])
    return H.reshape((len(times),) + x.shape)


def changed(H, phys, energy=1.0):
    above = np.maximum(H * energy - 1.0, 0.0)
    return -np.expm1(-phys.dt / phys.reaction * np.sum(above**phys.power, axis=0))


def fit_energy(H, phys):
    # Find the exposure where some point on a horizontal slice reaches C=0.5.
    lo, hi = 0.0, 12.0
    if changed(H, phys, hi).max() < 0.5:
        raise ValueError("width outside calibration range")
    for _ in range(27):
        mid = (hi + lo) * 0.5
        if changed(H, phys, mid).max() >= 0.5:
            hi = mid
        else:
            lo = mid
    return hi


@lru_cache(maxsize=256)
def calibrate(name, width, phys):
    # C>=0.5 at y=width/2. Centre mark by the midline's weighted centroid.
    x = np.arange(-200.0, 201.0, 2.0)
    H = heat(x, 0.0, phys, [(name, 1.0, 0.0)])
    side = heat(x, width * 0.5, phys, [(name, 1.0, 0.0)])
    energy = fit_energy(side, phys)
    m = changed(H, phys, energy)
    return float(energy), float(np.sum(x * m) / np.sum(m))


@lru_cache(maxsize=128)
def equal_recipe(name, width, phys):
    """Keep integral of C and its centre fixed, while changing shape."""
    q = np.arange(-237.5, 240.0, 5.0)
    x, y = np.meshgrid(q, q[q > 0])
    ref = calibrate("short", width, phys)[0]
    h = heat(x, y, phys, [("short", ref, 0.0)])
    target = changed(h, phys).sum()
    h = heat(x, y, phys, [(name, 1.0, 0.0)])
    # Exclude time samples that cannot cross threshold, even at the upper limit.
    lo, hi = 0.0, 12.0
    h = h[h.max(axis=(1, 2)) * hi >= 1.0]
    for _ in range(26):
        mid = (hi + lo) * 0.5
        if changed(h, phys, mid).sum() >= target:
            hi = mid
        else:
            lo = mid
    m = changed(h, phys, hi)
    return float(hi), float((m * x).sum() / m.sum())


def profile(name, energy, phys):
    x = np.arange(-240.0, 241.0, 1.0)
    H = heat(x, 0.0, phys, [(name, 1.0, 0.0)])
    c = changed(H, phys, energy)
    y = np.arange(0.0, 215.0, 1.0)
    i = x[c.argmax()]
    cold = changed(heat(i, y, phys, [(name, energy, 0.0)]), phys)
    span = x[c >= 0.5]
    return dict(
        name=name,
        normalized_energy=energy,
        peak_heat=float(H.max() * energy),
        max_conversion=float(c.max()),
        length50_nm=float(np.ptp(span)) if span.size else 0.0,
        width50_nm=float(2 * np.interp(0.5, cold[::-1], y[::-1], right=0.0)),
        centre_nm=float((x * c).sum() / c.sum()) if c.sum() > 0 else None,
    )


@dataclass(frozen=True)
class Book:
    widths: tuple = (76.0, 108.0, 140.0, 172.0)
    shifts: tuple = (-36.0, -12.0, 12.0, 36.0)
    shapes: tuple = ("short",)
    ticks: int = 5
    cap: int = 128
    equal_area: bool = False
    gain: float = 1.0

    def recipe(self, name, width, phys):
        e, c = (equal_recipe if self.equal_area else calibrate)(name, width, phys)
        return self.gain * e, c

    @property
    def tick(self):
        return GEOMETRIES[self.cap][0]

    @property
    def pitch(self):
        return self.ticks * self.tick

    @property
    def bits(self):
        return sum(
            len(x).bit_length() - 1 for x in (self.widths, self.shifts, self.shapes)
        )

    def rows(self):
        def gray(n):
            if n.bit_count() != 1:
                raise ValueError("need powers of two")
            return [i ^ (i >> 1) for i in range(n)]

        def ranked(values):
            return list(zip(gray(len(values)), values))

        for k, name in ranked(self.shapes):
            for j, pos in ranked(self.shifts):
                for i, width in ranked(self.widths):
                    yield (
                        i + len(self.widths) * (j + len(self.shifts) * k),
                        name,
                        width,
                        pos,
                    )

    def projection(self):
        annuli = GEOMETRIES[self.cap][1]
        slots = annuli * AREA * 1e12 / PITCH / self.pitch
        per_bit = slots * BYTES / SYMS / 1e9
        rate = V * 1e3 / self.pitch * BYTES / SYMS * self.bits
        return dict(
            net_GB=self.bits * per_bit,
            net_MBps_single=rate,
            net_MBps_three_pass=rate / 3,
            bits_needed_for_one_TB=1000 / per_bit,
        )


def mesh(book, res):
    # Extend beyond the slot edges to account for soft tails.
    width = book.pitch + 100.0
    q = (np.arange(res) + 0.5) / res - 0.5
    x, y = np.meshgrid(q * width, q * PITCH)
    return x, y, width * PITCH / res**2


@lru_cache(maxsize=24)
def maps(book, phys, cal, res):
    x, y, area = mesh(book, res)
    out = np.zeros((4, 2**book.bits, res, res))
    for index, name, width, shift in book.rows():
        energy, centre = book.recipe(name, width, cal)
        H = heat(x, y, phys, [(name, energy, shift - centre)])
        m = changed(H, phys)
        gy, gx = np.gradient(m, y[1, 0] - y[0, 0], x[0, 1] - x[0, 0])
        out[:, index] = [
            m,
            (changed(H, phys, 1.005) - changed(H, phys, 0.995)) / 0.01,
            -gx,
            -gy,
        ]
    return out


@lru_cache(maxsize=2)
def transfer(tick, ticks, res, reach, order):
    book = Book(
        cap=next(cap for cap, (t, _) in GEOMETRIES.items() if t == tick), ticks=ticks
    )
    x, y, area = mesh(book, res)
    sample = tick * (np.arange(ticks) - (ticks - 1) / 2)
    dx = np.arange(-reach, reach + 1)[:, None] * book.pitch - sample[None, :]

    def build(tr):
        f = pupil_transfer(
            x.ravel() + dx[..., None], y.ravel() + tr * PITCH, area, order
        )
        return np.ascontiguousarray(
            f.transpose(2, 0, 1, 3).reshape(x.size, -1), dtype=np.complex64
        )

    return {tr: build(tr) for tr in (0, -1, 1)}


@lru_cache(maxsize=20)
def tables(book, phys, cal, res, reach, order):
    masks = (
        maps(book, phys, cal, res).reshape(4 * 2**book.bits, -1).astype(np.complex64)
    )
    ff = transfer(book.tick, book.ticks, res, reach, order)
    return {
        tr: multiply(masks, F).reshape(4, 2**book.bits, 2 * reach + 1, book.ticks, -1)
        for tr, F in ff.items()
    }


@dataclass(frozen=True)
class Noise:
    dose: float = 0.01
    placement: float = 3.0
    bias: float = 0.0


class Reader(Optics):
    """All mark properties derive from a single irreversible conversion map.
    A fully converted pixel returns r exp(i phase), unconverted returns 1.
    """

    def __init__(
        self,
        book=Book(),
        phys=Physics(),
        cal=Physics(),
        run=Run(),
        res=32,
        phase=0.31 * np.pi,
        r=0.60,
        estimated_bias=0.0,
    ):
        self.book, self.run, self.cap = book, run, book.cap
        tbl = tables(book, phys, cal, res, run.reach, run.order)
        self.table = {
            tr: t[0] + estimated_bias * t[1] if estimated_bias else t[0]
            for tr, t in tbl.items()
        }
        self.deriv = {(tr, k): t[k + 1] for tr, t in tbl.items() for k in range(3)}
        self.states = (np.arange(2**book.bits)[:, None] >> np.arange(book.bits)) & 1
        self.ideal = np.full(len(self.states), r * np.exp(1j * phase) - 1, np.complex64)
        self.sky = np.ones((2, *self.table[0].shape[2:]), np.complex64)
        self.sides = np.zeros_like(self.sky)
        for tr, g in self.table.items():
            for col, j in enumerate(range(-run.reach, run.reach + 1)):
                a = g[:, col].mean(axis=0)
                field = np.stack([a, a.conj()]) * self.ideal[0]
                if tr:
                    self.sides += field
                if tr or j:
                    self.sky += field
        core = self.table[0][:, run.reach]
        self.templates = intensity(
            self.sky[0] + core * self.ideal[0],
            self.sky[1] + core.conj() * self.ideal[0],
            run.order,
        )

    def write_read(self, seed, noise=Noise(), stack=True, prefix=()):
        data = [
            np.random.default_rng([seed, 200 + i]).bytes(BYTES)
            for i in range(self.book.bits)
        ]
        bits = np.stack([packet.encode(file) for file in data], axis=1)
        encoded = rotate_bits(bits)
        s = encoded @ (1 << np.arange(bits.shape[1]))
        if len(prefix):
            s = np.concatenate((prefix, s))
        tracks = {}
        for tr in range(-2, 3) if stack else self.table:
            rng = np.random.default_rng([seed, 20 + tr])
            k = s if tr == 0 else rng.integers(0, len(self.states), size=len(s))
            jitter = (
                rng.normal(size=(3, len(s)))
                * np.array([noise.dose, noise.placement, noise.placement])[:, None]
            )
            jitter[0] += noise.bias
            tracks[tr] = (k, self.ideal[k], jitter.astype(np.float32))
        counts = {}
        for i in (-1, 0, 1) if stack else (0,):
            light = self.render({j: tracks[i + j] for j in self.table})
            counts[i] = np.random.default_rng([seed, 51 + i]).poisson(
                light * self.run.full_count
            )
        return counts, data, encoded

    def recover(self, counts, sector="split"):
        sides = {
            j: self.decode(val, sector, raw=True) for j, val in counts.items() if j
        }
        return self.decode(counts[0], sector, sides)

    def trial(self, seed, noise=Noise(), stack=True, receiver=None, sector="split"):
        counts, data, encoded = self.write_read(seed, noise, stack)
        got = (receiver or self).recover(counts, sector)
        ok = []
        for row, file in zip(rotate_bits(got, inverse=True).T, data):
            try:
                ok.append(packet.decode(row) == file)
            except ValueError:
                ok.append(False)
        return dict(
            seed=seed,
            all_files=all(ok),
            files_recovered=sum(ok),
            errors_by_dimension=(got != encoded).sum(axis=0).tolist(),
        )
