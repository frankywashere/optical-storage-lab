"""A simulated strip containing explicit reference marks and three adjacent codewords.
All delays are in samples except where explicitly in sites or nm. Four samples/site.
"""

import sys
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from numba import njit
from scipy import fft

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paired"))
from run import chosen, DEV as DEV
from thermal import MAP, STRESS, NOMINAL, table, stamp, ch, power_ref
from paired_channel import features, ridge, labels, encoded, decode
from medium import multiply, PATH

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
NY, NX = 12, 170
MARK = np.array([int(v) * 7 for v in "00011100011001111000"])
GUARD = 5


@dataclass(frozen=True)
class Frame:
    span: int = 1  # number of codewords in each time interval
    height: int = 1  # radial codewords

    @property
    def anchors(self):
        return GUARD + np.arange(4) * (NX * self.span + len(MARK))

    @property
    def shape(self):
        return NY * self.height, int(self.anchors[-1] + len(MARK) + GUARD)

    @property
    def slices(self):
        return [
            (slice(h * NY, (h + 1) * NY), slice(i + j * NX, i + (j + 1) * NX))
            for h in range(self.height)
            for i in self.anchors[:-1] + len(MARK)
            for j in range(self.span)
        ]

    @property
    def keep(self):
        out = np.zeros(self.shape, bool)
        for s in self.slices:
            out[s] = True
        return out

    def gb(self, plan, extra):
        # Complete sets only, on each layer. 4 bytes within each payload identify a packet.
        sets = int(PATH / 4 * 2 / (plan.pitch * np.prod(self.shape) * (125 + extra)))
        return sets * 4 * 120 * len(self.slices) * (plan.size - 4) / 1e9


def layout(mid, profile, fine=False):
    extra = dict(res=16 if fine else 12, dx=5 if fine else 8, optics="analytic")
    if profile == "dense":
        return chosen(mid, 165, 640, 32, **extra)
    if profile == "buffered":
        return chosen(mid, 165, 600, 32, **extra)
    if profile == "stress":
        return chosen(
            mid,
            210,
            460,
            16,
            **extra,
            noise="stress",
            land=0.9,
            phasewalk=3.0,
            relief=30.0,
        )
    raise ValueError(profile)


def fill(frame, seq, rng):
    x = np.zeros(frame.shape, int)
    for i in frame.anchors:
        x[:, i : i + len(MARK)] = MARK
    chunks = []
    for j, s in enumerate(frame.slices):
        if seq is None:
            x[s] = rng.integers(8, size=(NY, NX))
        else:
            size, start = seq
            u = (start + j).to_bytes(4, "big") + rng.bytes(size - 4)
            x[s], bits = encoded(u, 3)
            chunks.append((u, bits))
    return x, chunks


@lru_cache(6)
def mtf(shape, pitch, s):
    fy = fft.fftfreq(shape[0], 160 / s)
    fx = fft.rfftfreq(shape[1], pitch / s)
    u = np.minimum(1, np.hypot(fy[:, None], fx) * 405 / 1.7)
    return 2 / np.pi * (np.arccos(u) - u * np.sqrt(1 - u**2))


def optics(mask, d, radial=0.0):
    # drive_channel.observe with a variable array size, analytic pupil, no phase advance.
    # For the offset sweep only, radial in nm is a fixed read displacement.
    s = d.res
    f = mtf(mask.shape, d.pitch, s)
    if radial:
        f = f * np.exp(2j * np.pi * radial * fft.fftfreq(len(mask), 160 / s)[:, None])

    def low(a):
        return fft.irfft2(fft.rfft2(a) * f)[::s].copy()

    c = ch.coefficient(d.layer, d.phase)
    if d.relief:
        lift = np.clip(0.5 + s / 2 - abs(np.arange(len(mask)) % (2 * s) - s), 0, 1)[
            :, None
        ]
        a = (1 + c * mask) * (1 + (np.exp(1j * np.deg2rad(d.relief)) - 1) * lift)
        field = low(a.real) + 1j * low(a.imag)
    else:
        field = 1 + c * low(mask)
    freq = fft.rfftfreq(mask.shape[1], d.pitch / (s * d.read_speed)) * 1000
    h = np.sinc(freq * 0.001 * d.pitch / d.read_speed / 4) / np.sqrt(
        1 + (freq / d.bandwidth) ** 4
    )
    return fft.irfft(fft.rfft(abs(field) ** 2) * h)[:, :: s // 4].copy()


def write(plan, frame, x, commands, rng, radial=0.0):
    """Only this forward channel is allowed the hidden coating and power conversion."""
    d = plan.d
    pw, wd, pos = STRESS if plan.noise == "stress" else NOMINAL
    a, b, h, v = rng.normal(size=(4, *x.shape))
    p = commands / power_ref(plan.mid) * (1 + pw * a)
    p[1::2] *= plan.land
    sx = h * pos
    sy = v * pos
    sx[1::2] += frame.keep[1::2] * d.pitch / 2
    if plan.phasewalk:
        walk = rng.normal(0, plan.phasewalk, size=(2, len(x), 1))
        sx += walk[0]
        sy += walk[1]
    mask, cl = stamp(
        table(plan.mid, plan.dx),
        *x.shape,
        d.res,
        d.pitch,
        plan.dx,
        x,
        p,
        b * wd,
        sx,
        sy,
        160.0,
    )
    mask *= -MAP[plan.mid]["field"] / ch.coefficient(d.layer, 0.0).real
    return optics(mask, d, radial), cl


@njit(cache=True)
def interp(a, x):
    # Cubic interpolation, no wraparound of the acquisition window.
    if x < 1:
        return a[0]
    if x >= a.size - 2:
        return a[-1]
    k = int(x)
    t = x - k
    p, q, r, s = a[k - 1], a[k], a[k + 1], a[k + 2]
    return q + 0.5 * t * (
        r - p + t * (2 * p - 5 * q + 4 * r - s + t * (3 * (q - r) + s - p))
    )


@njit(cache=True)
def acquire(base, delays):
    runs, ny, n = delays.shape
    out = np.empty_like(delays)
    for r in range(runs):
        for y in range(ny):
            for i in range(n):
                out[r, y, i] = interp(base[y], i - delays[r, y, i])
    return out


def capture(plan, signal, rng, bow=0.03, span=1):
    """Independent start and speed offsets on each pass. Common and independent wow."""
    looks, ny, n = plan.looks, *signal.shape
    t = np.linspace(-0.5, 0.5, n)
    shape = (looks, ny, 1)
    start = rng.uniform(-3, 3, size=shape)
    slope = rng.uniform(-0.75, 0.75, size=shape) * span
    common = rng.uniform(-np.pi, np.pi, (1, ny, 1))
    indep = rng.uniform(-np.pi, np.pi, shape)
    u = (2 * np.pi * 1.35 * span) * t
    drift = 0.75 * np.sin(common + u) + 0.25 * np.sin(indep + u)
    delta = 4 * (start + slope * t + bow * drift)
    moved = acquire(signal, delta)
    scale = ch.electrons(plan.d) / 4
    samples = rng.poisson(np.maximum(moved, 0) * scale) / scale + rng.normal(
        0, 0.001, delta.shape
    )
    return samples, delta


def reference(pitch):
    # Centred normalized correlation of strong header marks with a coarse blurred template.
    t = np.arange(-2, (len(MARK) - 1) * 4 + 3) / 4
    sigma = 110 / pitch
    tmpl = -np.exp(-0.5 * ((t[:, None] - np.flatnonzero(MARK)) / sigma) ** 2).sum(
        axis=1
    )
    tmpl -= tmpl.mean()
    return tmpl / np.linalg.norm(tmpl)


@njit(cache=True)
def locate(samples, anchors, template):
    nr, ny, n = samples.shape
    where = np.empty((nr, ny, len(anchors)))
    strength = np.empty_like(where)
    for r in range(nr):
        for y in range(ny):
            for i in range(len(anchors)):
                c = np.empty(37)
                for k in range(-18, 19):
                    v = 0.0
                    av = 0.0
                    av2 = 0.0
                    for j in range(len(template)):
                        b = samples[r, y, anchors[i] * 4 - 2 + k + j]
                        v += template[j] * b
                        av += b
                        av2 += b * b
                    c[k + 18] = v / np.sqrt(max(1e-14, av2 - av * av / len(template)))
                p = np.argmax(c)
                sub = 0.0
                if 0 < p < 36:
                    sub = (
                        0.5
                        * (c[p - 1] - c[p + 1])
                        / min(-1e-14, c[p - 1] + c[p + 1] - 2 * c[p])
                    )
                where[r, y, i] = p - 18 + sub
                strength[r, y, i] = c[p]
    return where, strength


@njit(cache=True)
def register(samples, centres, where):
    nr, ny, n = samples.shape
    out = np.zeros((ny, n))
    for y in range(ny):
        for r in range(nr):
            for i in range(n):
                k = 0
                while k + 2 < len(centres) and i > centres[k + 1]:
                    k += 1
                q = max(0.0, min(1.0, (i - centres[k]) / (centres[k + 1] - centres[k])))
                x = i + where[r, y, k] * (1 - q) + where[r, y, k + 1] * q
                out[y, i] += interp(samples[r, y], x)
    return out / nr


@njit(cache=True)
def perfect(samples, delta):
    nr, ny, n = samples.shape
    out = np.zeros((ny, n))
    for r in range(nr):
        for y in range(ny):
            for i in range(n):
                x = i + delta[r, y, i]
                x = i + interp(delta[r, y], x)
                out[y, i] += interp(samples[r, y], x)
    return out / nr


def advance(a):
    # Nominal half-slot stagger is known. Only the data area uses it.
    z = a.copy()
    z[1::2] = np.roll(z[1::2], -2, axis=1)
    return z


def align(raw, frame, pitch):
    where, strength = locate(raw, frame.anchors, reference(pitch))
    centres = frame.anchors * 4 + (len(MARK) - 1) * 2
    return advance(register(raw, centres, where)), where, strength


def adjacent(z, shape):
    arr = z.reshape(shape)
    cols = [arr.ravel(), np.roll(arr, 1, 1).ravel(), np.roll(arr, -1, 1).ravel()]
    for dr in (-1, 1):
        ray = np.roll(arr, dr, axis=0)
        off = ray.copy()
        off[::2] = np.roll(off[::2], 1, axis=1)
        off[1::2] = np.roll(off[1::2], -1, axis=1)
        cols.extend([ray.ravel(), off.ravel()])
    m = np.stack(cols, axis=1)
    i, j = np.triu_indices(m.shape[1])
    return np.column_stack(
        (np.ones(len(m)), m, m[:, i] * m[:, j], m**3, m * m[:, :1] ** 2, m[:, :1] ** 4)
    )


@dataclass(frozen=True)
class Receiver:
    # Does not know material ID, thermal parameters, write powers or true clock.
    frame: Frame
    stagger: bool = True

    @property
    def row(self):
        return np.repeat(np.arange(self.frame.shape[0]) % 2, self.frame.shape[1])

    def linear(self, a, coeff):
        z = np.empty(len(a))
        for b, (avg, c, base) in enumerate(coeff):
            pick = self.row == b
            z[pick] = multiply(a[pick] - avg, c) + base
        return z

    def fit(self, pilots):
        valid = self.frame.keep.ravel()
        inputs = [features(r[0], self, "wide") for r in pilots]
        targets = [r[1].ravel() for r in pilots]
        x = np.vstack(inputs[:3])
        y = np.concatenate(targets[:3]) / 7 - 0.5
        idx = np.tile(self.row, 3)
        use = np.tile(valid, 3)
        coeff = []
        for b in range(2):
            k = (idx == b) & use
            avg = x[k].mean(0)
            base = y[k].mean()
            c = ridge(x[k] - avg, y[k] - base, 1.0e-5)
            coeff.append((avg, c, base))
        z = [self.linear(a, coeff) for a in inputs[:3]]
        correction = ridge(
            np.vstack([adjacent(v, self.frame.shape) for v in z])[use],
            (y - np.concatenate(z))[use],
            1.0e-3,
        )
        vals = np.concatenate(
            [self.refine(a, coeff, correction)[valid] for a in inputs[3:]]
        )
        bins = np.concatenate([(8 * self.row + t)[valid] for t in targets[3:]])
        freq = np.bincount(bins, minlength=16)
        assert freq.min() > 0
        m = np.bincount(bins, weights=vals) / freq
        sd = np.sqrt(np.bincount(bins, weights=(vals - m[bins]) ** 2) / freq).clip(
            0.002
        )
        return coeff, correction, m.reshape(2, 8), sd.reshape(2, 8)

    def refine(self, a, coeff, correction):
        z = self.linear(a, coeff)
        return z + multiply(adjacent(z, self.frame.shape), correction)

    def margins(self, signal, model):
        coeff, corr, m, sd = model
        z = self.refine(features(signal, self, "wide"), coeff, corr)
        idx = self.row
        ll = -0.5 * ((z[:, None] - m[idx]) / sd[idx]) ** 2 - np.log(sd[idx])
        e = np.exp(ll - ll.max(axis=1, keepdims=True))
        lab = labels(3)[1]
        odds = np.log(
            (1e-18 + np.einsum("ij,jk->ik", e, ~lab))
            / (1e-18 + np.einsum("ij,jk->ik", e, lab))
        )
        cube = odds.reshape(*self.frame.shape, 3).clip(-25, 25)
        margins = [cube[s].ravel() for s in self.frame.slices]
        return margins

    def read(self, signal, model, size):
        return [(decode(a, 3, size), a) for a in self.margins(signal, model)]
