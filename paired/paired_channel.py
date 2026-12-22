"""Simulated paired write and scan. Unit of power is each layer model's 50% onset."""

from thermal import (
    table,
    MAP,
    NP,
    P0,
    DP,
    NW,
    stamp,
    design,
    observation,
    ch,
    NX,
    NY,
    PATH,
    STRESS,
    NOMINAL,
    power_ref,
)
from dataclasses import replace, dataclass
from functools import lru_cache
import numpy as np
from scipy.special import j0
from levels import encoded, decode, labels
from medium import multiply
from broad import selected

N = NY * NX


@dataclass(frozen=True)
class Plan:
    mid: int
    pitch: float = 180.0
    size: int = 425
    rule: str = "area"
    cap: float = 1.0
    gamma: float = 1.0
    looks: int = 4
    tracks: int = 2
    stagger: bool = True
    bits: int = 3
    land: float = 1.0
    res: int = 8
    dx: int = 8
    noise: str = "base"
    relief: float = 0.0
    drift: float = 0.0
    rx: str = "wide"
    optics: str = "grid"
    radial: float = 0.0
    adc: int = 0
    strip: float = 1.0
    phasewalk: float = 0.0

    @property
    def j(self):
        return MAP[self.mid]["layer"]

    @property
    def d(self):
        return replace(
            design(self.pitch, self.j, self.res),
            bits=self.bits,
            tracks=self.tracks,
            stagger=self.stagger and self.tracks == 2,
            relief=self.relief,
        )

    @property
    def gb(self):
        # Total payload if all four layers use the same format.
        return (
            int(PATH / 4 * self.tracks / (self.pitch * N * 125))
            * 4
            * 120
            * self.size
            / 1e9
        )


@lru_cache(128)
def response(mid, dx):
    g = table(mid, dx)[NW]
    y, x = np.indices(g.shape[1:])
    x = x - (g.shape[-1] // 2)
    r = np.hypot(x, y) * dx
    # Mild spatial weighting approximates contrast at the read head.
    w = j0(2 * np.pi * 0.002 * r) * (1 + (y > 0).astype(float))
    c = -np.expm1(-g)
    amp = np.einsum("ijk,jk->i", c, w) * dx**2
    area = np.einsum("ijk,jk->i", c, 1.0 + (y > 0)) * dx**2
    return P0 + DP * np.arange(NP), area, amp, c.max(axis=(1, 2))


@lru_cache(None)
def direct(mid):
    m = MAP[mid]
    return selected(m, 2.0, m["reaction"] >= 8.0)


def powers(plan):
    p, area, amp, peak = response(plan.mid, plan.dx)
    n = 2**plan.bits - 1
    if plan.rule == "old":
        a, b = direct(plan.mid)
        return np.r_[0.0, a + (b - a) * np.linspace(0, 1, n) ** plan.gamma]
    if plan.rule == "tuned":
        factor = np.interp(
            np.log2(MAP[plan.mid]["reaction"]),
            np.arange(-3, 5),
            [1.55, 1.5, 1.4, 1.35, 1.25, 1.05, 0.80, 0.55],
        )
        hi = np.interp(plan.cap * 20000.0 * factor, area, p)
    elif plan.rule == "top":
        hi = plan.cap
    elif plan.rule == "area":
        hi = np.interp(plan.cap * 20000.0, area, p)
    elif plan.rule == "peak":
        hi = np.interp(plan.cap, peak, p)
    else:
        raise ValueError(plan.rule)
    hi = min(1.78, hi)
    grid = np.maximum.accumulate(amp)
    return np.r_[
        0.0,
        np.interp(
            np.interp(hi, p, grid) * (np.arange(1, n + 1) / n) ** plan.gamma, grid, p
        ),
    ]


@lru_cache(24)
def clear_pupil(pitch, s, hole, off, tracks):
    """Analytic overlap of two clear circular pupils on the periodic patch."""
    assert not hole and not off
    f = np.hypot(
        np.fft.fftfreq(NY * s, 320 / (s * tracks))[:, None],
        np.fft.rfftfreq(NX * s, pitch / s),
    )
    u = np.clip(f * 405 / 1.7, 0.0, 1.0)
    return (2 / np.pi) * (np.arccos(u) - u * np.sqrt(1 - u**2))


def scan(plan, d, mask, rng):
    original = ch.pupil
    try:
        if plan.optics == "analytic":
            ch.pupil = clear_pupil
        if plan.adc == 0:
            return observation(d, mask, rng, plan.looks)
        # Convert each scan before averaging. Normalize to a full scale of 1.05.
        signal = ch.observe(d, mask, None)
        electrons = ch.electrons(d) / 4
        n = 2**plan.adc - 1
        result = np.zeros_like(signal)
        for k in range(plan.looks):
            noisy = rng.poisson(electrons * signal) / electrons + rng.normal(
                0, 0.001, signal.shape
            )
            result += np.round(np.clip(noisy / 1.05, 0, 1) * n)
        return result * 1.05 / (n * plan.looks)
    finally:
        ch.pupil = original


def record(plan, power, seed, payload, matched=False):
    rng = np.random.default_rng(seed)
    d = plan.d
    if payload:
        src = rng.bytes(plan.size)
        x, code = encoded(src, d.bits)
    else:
        src = code = None
        x = rng.integers(d.size, size=(NY, NX))
        if matched:
            x[1::2] = rng.permutation(x[::2].ravel()).reshape(NY // 2, NX)
    pw, wd, offset = dict(
        base=NOMINAL,
        stress=STRESS,
        ideal=(0.0, 0.0, 0.0),
        position=(0.01, 0.01, 6.0),
        power=(0.02, 0.01, 3.0),
    )[plan.noise]
    a, b, h, v = rng.normal(size=(4, NY, NX))
    p = power[x] * (1 + pw * a)
    sx = offset * h
    sy = offset * v
    if d.tracks == 2:
        if d.stagger:
            sx[1::2] += d.pitch / 2
        p[1::2] *= plan.land
        if payload:
            sx[1::2] += plan.drift
            sy[1::2] += plan.radial
        if plan.phasewalk:
            offsets = rng.normal(0, plan.phasewalk, (2, NY, 1))
            sx += offsets[0]
            sy += offsets[1]
    m = MAP[plan.mid]
    mask, clip = stamp(
        table(plan.mid, plan.dx),
        NY,
        NX,
        d.res,
        d.pitch,
        plan.dx,
        x,
        p,
        wd * b,
        sx,
        sy,
        320.0 / d.tracks,
    )
    if plan.strip != 1:
        # Separate scenario: contrast in the land strip changes even for a mark's edge.
        q = np.arange(mask.shape[0]) % (d.res * 2)
        region = np.clip(d.res / 2 + 0.5 - abs(q - d.res), 0, 1)
        mask *= 1.0 + (plan.strip - 1.0) * region[:, None]
    mask *= -m["field"] / ch.coefficient(d.layer, 0.0).real
    return scan(plan, d, mask, rng), x, src, clip, code


def neighbors(arr, d, step):
    z = np.roll(arr, step, axis=0)
    if d.stagger and step % 2:
        z[::2] = np.roll(z[::2], 2, axis=1)
        z[1::2] = np.roll(z[1::2], -2, axis=1)
    return z


def features(sig, d, mode):
    # sqrt linearizes the reflected intensity. Both row types are sampled.
    a = np.sqrt(np.maximum(sig, 0.0))
    side = 3 if mode == "wide" else 1
    cols = []
    for i in range(-side, side + 1):
        z = neighbors(a, d, i)
        reach = 12 if abs(i) <= 1 else 8
        cols.extend(
            np.roll(z, k, axis=1)[:, ::4].ravel() for k in range(-reach, reach + 1, 2)
        )
    return np.stack(cols, axis=1)


def nearby(z, d):
    arr = z.reshape(NY, NX)
    cols = [
        arr.ravel(),
        np.roll(arr, 1, axis=1).ravel(),
        np.roll(arr, -1, axis=1).ravel(),
    ]
    for dr in (-1, 1):
        ray = np.roll(arr, dr, axis=0)
        off = ray.copy()
        off[::2] = np.roll(off[::2], 1, axis=1)
        off[1::2] = np.roll(off[1::2], -1, axis=1)
        if not d.stagger:
            off = (np.roll(ray, 1, axis=1) + np.roll(ray, -1, axis=1)) / 2
        cols.extend([ray.ravel(), off.ravel()])
    m = np.stack(cols, axis=1)
    i, j = np.triu_indices(m.shape[1])
    return np.column_stack(
        (np.ones(len(m)), m, m[:, i] * m[:, j], m**3, m * m[:, :1] ** 2, m[:, :1] ** 4)
    )


def ridge(x, y, reg):
    with np.errstate(all="ignore"):
        return np.linalg.solve(
            multiply(x.T, x) + reg * np.eye(x.shape[1]), multiply(x.T, y)
        )


@lru_cache(None)
def parity(tracks):
    return np.repeat(np.arange(NY) % tracks, NX)


def learn(plan, pilots):
    d = plan.d
    inputs = [features(r[0], d, plan.rx) for r in pilots]
    target = [r[1].ravel() for r in pilots]
    n = 3
    x = np.vstack(inputs[:n])
    y = np.concatenate(target[:n]) / (d.size - 1) - 0.5
    pick = np.tile(parity(d.tracks), n)
    coeff = []
    z = np.empty(len(y))
    for b in range(d.tracks):
        use = pick == b
        avg = x[use].mean(axis=0)
        base = y[use].mean()
        a = x[use] - avg
        coef = ridge(a, y[use] - base, 1.0e-5)
        z[use] = multiply(a, coef) + base
        coeff.append((avg, coef, base))
    corr = ridge(np.vstack([nearby(i, d) for i in np.split(z, n)]), y - z, 1e-3)
    model = (coeff, corr)
    vals = np.concatenate([estimate(d, model, i) for i in inputs[n:]])
    classes = np.concatenate(target[n:])
    pick = np.tile(parity(d.tracks), len(pilots) - n)
    bins = pick * d.size + classes
    freq = np.bincount(bins)
    means = np.bincount(bins, weights=vals) / freq
    sd = np.sqrt(np.bincount(bins, weights=(vals - means[bins]) ** 2) / freq).clip(
        0.002
    )
    return model, means.reshape(d.tracks, -1), sd.reshape(d.tracks, -1)


def estimate(d, model, x):
    coeff, corr = model
    z = np.empty(N)
    for b, (avg, coef, base) in enumerate(coeff):
        use = parity(d.tracks) == b
        z[use] = multiply(x[use] - avg, coef) + base
    return z + multiply(nearby(z, d), corr)


def read(plan, model, sig):
    rx, means, sd = model
    d = plan.d
    z = estimate(d, rx, features(sig, d, plan.rx))
    idx = parity(d.tracks)
    ll = -0.5 * ((z[:, None] - means[idx]) / sd[idx]) ** 2 - np.log(sd[idx])
    e = np.exp(ll - ll.max(axis=1, keepdims=True))
    lab = labels(d.bits)[1]
    margin = (
        np.log(
            (1e-18 + np.einsum("ij,jk->ik", e, ~lab))
            / (1e-18 + np.einsum("ij,jk->ik", e, lab))
        )
        .ravel()
        .clip(-25.0, 25.0)
    )
    return margin


def evaluate(plan, n, seed, scout=False):
    from dataclasses import asdict

    p = powers(plan)
    assert len(p) == 2**plan.bits and (np.diff(p) > 0).all()
    pilots = [record(plan, p, seed + i, False) for i in range(5)]
    model = learn(plan, pilots)
    err = np.zeros(2, dtype=int)
    correct = wrong = 0
    clips = sum(i[3] for i in pilots)
    gmi = []
    for i in range(n):
        sig, x, f, cl, code = record(plan, p, seed + 10 + i, True)
        margin = read(plan, model, sig)
        misses = ((margin < 0) != code).reshape(NY, -1)
        err += misses.reshape(NY // 2, 2, -1).sum(axis=(0, 2))
        clips += cl
        gmi.append(
            1 - np.mean(np.logaddexp(0.0, margin * (2.0 * code - 1))) / np.log(2)
        )
        if not scout:
            out = decode(margin, plan.bits, plan.size)
            correct += int(out == f)
            wrong += int(out != f and out is not None)
    den = n * N * plan.bits
    return dict(
        **asdict(plan),
        layer=plan.j,
        gb=plan.gb,
        seed=seed,
        files=n if not scout else 0,
        exact=correct,
        wrong=wrong,
        clips=clips,
        ber=err.sum() / den,
        even=err[0] * 2 / den,
        odd=err[1] * 2 / den,
        gmi=np.mean(gmi),
        min_gmi=min(gmi),
        peak=p[-1] * power_ref(plan.mid),
        powers=" ".join("%.6f" % v for v in p),
    )
