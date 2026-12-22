"""Two-dimensional land/groove experiment. All material and noise values are hypotheses."""

from dataclasses import dataclass, asdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy import fft, ndimage, special
import packet
from medium import AREA, WL, NA, PITCH, V

SHAPE = (20, 102)
B = 211
N = np.prod(SHAPE).item()
assert N == packet.encoded_bits(B)
OUT = Path(__file__).parent / "bdxl500_results" / "land500.json"


@dataclass(frozen=True)
class Case:
    gb: float = 500
    bits: int = 4
    layers: int = 4
    rows: int = 2
    stagger: bool = False
    write_hole: float = 0.0
    read_hole: float = 0.0
    jitter: float = 3.0  # uniform plus/minus nm
    dose: float = 0.01  # uniform plus/minus fraction
    photons: float = (
        50000  # detected per blank site in a clear pupil, 0 gives noiseless
    )
    size: float = 0.5
    res: int = 8
    land_gain: float = 1.0
    relief_deg: float = 0.0  # static phase difference between neighbouring stripes

    @property
    def dy(self):
        return PITCH / self.rows

    @property
    def dx(self):
        return (
            self.layers
            * AREA
            * 1.0e12
            * B
            * self.bits
            / (self.dy * N * self.gb * 1.0e9)
        )

    @property
    def radius(self):
        return min(110.0, min(self.dx, self.dy) * self.size)

    @property
    def rate(self):
        return V * 1.0e3 * B * self.bits / (self.dx * N)

    @property
    def counts(self):
        return self.photons * (1 - self.read_hole**2)


def rotate(a, sign):
    shifts = np.arange(len(a))[:, None] * sign
    return np.take_along_axis(a, (np.arange(a.shape[1]) + shifts) % a.shape[1], axis=1)


def pack(streams):
    k = streams.shape[1]
    idx = rotate(streams, 1) @ (1 << np.arange(k))
    vals = np.arange(2**k)
    return np.argsort(vals ^ (vals >> 1))[idx].reshape(SHAPE)


def unpack(x, k):
    a = x.ravel().astype(int)
    return rotate(((a ^ (a >> 1))[:, None] >> np.arange(k)) & 1, -1).astype(np.uint8)


def airy(t):
    return np.divide(2 * special.j1(t), t, out=np.ones_like(t), where=t != 0)


@lru_cache(None)
def chemistry(hole):
    """Reaction integral after an impulse, tabulated in 1 nm and .005 dose steps."""
    # Peak incident heat normalized to one. Integrate a hypothetical response
    # to excess heat at 0.10 ns steps, with complete cooling between writes.
    coords = np.arange(-400.0, 401.0, 4.0)
    r = np.hypot(coords[:, None], coords[None, :])
    t = 2 * np.pi * NA * r / WL
    psf = ((airy(t) - hole**2 * airy(hole * t)) / (1 - hole**2)) ** 2
    energies = np.arange(801) * 0.005
    radii = np.arange(301.0)
    rho = np.zeros((len(energies), len(radii)))
    for time in np.arange(0.05, 5.0, 0.10):
        h = ndimage.gaussian_filter(psf, np.sqrt(2 * 300 * time) / 4)
        line = np.interp(radii, coords, h[100]) * np.exp(-time / 2.5)
        rho += 0.10 / 0.5 * np.maximum(0, energies[:, None] * line - 1)
    assert np.all(rho[:, -1] == 0)
    areas = 2 * np.pi * np.trapezoid(-np.expm1(-rho) * radii, axis=1)
    return energies, areas, rho


@lru_cache(256)
def calibration(hole, radius, bits):
    energies, areas, _ = chemistry(hole)
    target = np.linspace(0, np.pi * radius**2, 1 << bits)
    if target[-1] > areas[-1]:
        raise ValueError("response outside lookup table")
    settings = np.interp(target, areas, energies)
    settings[0] = 0.0
    return settings


@lru_cache(128)
def patches(dx, dy, res, hole, limit, jitter):
    # Every pixel affected by an exposure is accumulated even across a row boundary.
    _, _, table = chemistry(hole)
    rmax = np.flatnonzero(table[int(np.ceil(limit / 0.005))] > 0)[-1] + 2 + jitter
    ry = int(np.ceil(rmax * res / dy))
    rx = int(np.ceil(rmax * res / dx))
    y, x = np.mgrid[-ry : ry + 1, -rx : rx + 1]
    return y.ravel(), x.ravel()


def write(case, symbols, rng):
    settings = calibration(case.write_hole, case.radius, case.bits)
    energy = settings[symbols.ravel()] * rng.uniform(1 - case.dose, 1 + case.dose, N)
    if case.rows == 2:
        energy.reshape(SHAPE)[1::2] *= case.land_gain
    _, _, table = chemistry(case.write_hole)
    s = case.res
    assert s % 2 == 0 and SHAPE[0] % 2 == 0
    limit = settings[-1] * (1 + case.dose) * max(1.0, case.land_gain)
    if limit >= 4:
        raise ValueError("unmodelled dose")
    y, x = patches(case.dx, case.dy, s, case.write_hole, limit, case.jitter)
    dy, dx = rng.uniform(-case.jitter, case.jitter, (2, N, 1))
    r = np.hypot(x * (case.dx / s) - dx, y * (case.dy / s) - dy)
    rho = ndimage.map_coordinates(
        table, [np.broadcast_to(energy[:, None] / 0.005, r.shape), r], order=1
    )
    row, col = np.indices(SHAPE).reshape(2, N, 1)
    height, width = SHAPE[0] * s, SHAPE[1] * s
    yy = (row * s + y) % height
    xx = (col * s + (row % 2) * case.stagger * (s // 2) + x) % width
    exposure = np.bincount(
        (yy * width + xx).ravel(), weights=rho.ravel(), minlength=height * width
    )
    return -np.expm1(-exposure.reshape(height, width))


@lru_cache(24)
def response(dx, dy, s, hole):
    """2D matched optical field transfer with a circular or annular pupil."""
    h, w = SHAPE[0] * s, SHAPE[1] * s
    f = np.hypot(fft.fftfreq(h, dy / s)[:, None], fft.fftfreq(w, dx / s))
    pupil = (f <= NA / WL) & (f >= hole * NA / WL)
    psf = abs(fft.ifft2(pupil)) ** 2
    return fft.rfft2(psf / psf.sum()).real


def relief_field(case, mask):
    """Equal-width land and groove stripes with a hypothesized phase offset."""
    s = case.res
    h = response(case.dx, case.dy, s, case.read_hole)
    phase = np.exp(1j * np.deg2rad(case.relief_deg))

    def filter2(a):
        d = fft.irfft2(fft.rfft2(a) * h)
        samples = d[::s, ::s].copy()
        if case.stagger:
            samples[1::2] = d[s :: 2 * s, s // 2 :: s]
        return samples

    # Split boundary pixels symmetrically across both bands.
    row = np.arange(len(mask)) % (2 * s)
    fit = np.clip(s / 2 + 0.5 - abs(row - s), 0, 1)[:, None]

    def reflect(a):
        return filter2(a) + (phase - 1) * filter2(fit * a)

    blank = reflect(np.ones_like(mask))
    return blank, reflect(mask)


def read(case, mask, rng):
    if case.relief_deg:
        blank, marked = relief_field(case, mask)
        c = 0.6 * np.exp(0.31j * np.pi) - 1
        brightness = abs(blank + c * marked) ** 2
        if case.counts:
            brightness = rng.poisson(case.counts * brightness) / case.counts
        return invert(brightness / abs(blank) ** 2, c)
    s = case.res
    blurred = fft.irfft2(
        fft.rfft2(mask) * response(case.dx, case.dy, s, case.read_hole)
    )
    a = blurred[::s, ::s].copy()
    if case.stagger:
        a[1::2] = blurred[s :: 2 * s, s // 2 :: s]
    # One coupled complex change, with only intensity measured.
    c = 0.6 * np.exp(0.31j * np.pi) - 1
    brightness = abs(1 + c * a) ** 2
    if case.counts:
        brightness = rng.poisson(case.counts * brightness) / case.counts
    return invert(brightness, c)


def invert(brightness, c):
    # Invert the monotone portion of the blank-to-written intensity curve.
    u = -c.real
    return (u - np.sqrt(np.maximum(0, u * u - abs(c) ** 2 * (1 - brightness)))) / abs(
        c
    ) ** 2


def sample(case, seed):
    rng = np.random.default_rng(seed)
    files = [rng.bytes(B) for _ in range(case.bits)]
    bits = np.column_stack([packet.encode(b) for b in files])
    x = pack(bits)
    return files, bits, x, read(case, write(case, x, rng), rng)


def split_fft(a):
    # Separate even and odd rows so the reader can learn a half-step stagger.
    return np.moveaxis(fft.fft2(np.stack((a[::2], a[1::2]))), 0, -1)


def train(case, n=10):
    # Unconstrained two-input, two-output spatial equalizer at each frequency.
    pairs = [sample(case, 10200 + i)[2:] for i in range(n)]
    y = np.stack([split_fft(p[1]) for p in pairs], axis=2)
    x = np.stack([split_fft(p[0]) for p in pairs], axis=2)
    return np.linalg.pinv(y, rcond=1e-9) @ x


def estimate_levels(y, weights):
    pair = (split_fft(y)[..., None, :] @ weights)[..., 0, :]
    twin = fft.ifft2(np.moveaxis(pair, -1, 0)).real
    x = np.empty(SHAPE)
    x[::2], x[1::2] = twin
    return x


def predict(y, weights, bits, correction=None):
    x = estimate_levels(y, weights)
    if correction is not None:
        x = correction(x)
    return unpack(np.rint(x).clip(0, 2**bits - 1), bits)


def trial(case, weights, seed, correction=None):
    files, bits, _, y = sample(case, seed)
    decoded = predict(y, weights, case.bits, correction)
    good = 0
    for file, stream in zip(files, decoded.T):
        try:
            good += int(packet.decode(stream) == file)
        except ValueError:
            pass
    return dict(
        seed=seed,
        errors=int((decoded != bits).sum()),
        files_ok=good,
        exact=good == case.bits,
    )


def run(case, n=5, first=50400):
    eq = train(case)
    results = [trial(case, eq, first + i) for i in range(n)]
    return dict(
        **asdict(case),
        dx_nm=case.dx,
        dy_nm=case.dy,
        single_pass_MB_s=case.rate,
        write_power_multiplier=(1 - case.write_hole**2) ** -2,
        error_rate=sum(t["errors"] for t in results) / (n * N * case.bits),
        recovered=sum(t["exact"] for t in results),
        trials=results,
    )


def survey():
    # First inspect several distinct 500 GB designs. Controls isolate optical
    # blur, shot noise, placement variation and the effect of narrow tracks.
    for k in [2, 3, 4, 5]:
        for stagger in [False, True]:
            for wh, rh in [(0, 0), (0.68, 0), (0, 0.68), (0.68, 0.68)]:
                yield (
                    "target",
                    Case(500, k, stagger=stagger, write_hole=wh, read_hole=rh),
                )
        for j, d, p in [(0, 0, 0), (0, 0, 50000), (3, 0.01, 0)]:
            yield "isolate", Case(500, k, jitter=j, dose=d, photons=p)
        for rows, layers in [(1, 4), (2, 3)]:
            yield "geometry", Case(500, k, layers=layers, rows=rows)
    for gb in [200, 225, 250, 275, 300, 350]:
        for k in [2, 3]:
            for s in [False, True]:
                for wh, rh in [(0, 0), (0.68, 0), (0, 0.68), (0.68, 0.68)]:
                    yield "lower", Case(gb, k, stagger=s, write_hole=wh, read_hole=rh)
    for gb in [128, 160, 200, 250]:
        for k in [2, 3, 4]:
            yield "single", Case(gb, k, rows=1)


def main():
    results = []
    for name, case in survey():
        rec = dict(group=name, **run(case))
        results.append(rec)
        if rec["recovered"] == 5 or name == "isolate":
            print(
                name,
                case.gb,
                case.bits,
                case.stagger,
                case.write_hole,
                case.read_hole,
                rec["recovered"],
                round(rec["error_rate"], 6),
            )
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
