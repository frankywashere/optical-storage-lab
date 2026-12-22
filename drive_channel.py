"""Analogue readout and file decoding for the independent-pitch format."""

from functools import lru_cache
import numpy as np
from scipy import fft
from scipy.special import j1
from drive_write import MOD, REF, NY, NX, WL, NA, sample, bits_from
from medium import multiply
import packet


@lru_cache(None)
def coefficient(layer, phase):
    # Choose the weaker field change giving the assigned modulation in the
    # centre of a rectangular 8T reference mark, using a clear matched pupil.
    x, y = np.meshgrid(np.arange(-232, 233, 2), np.arange(-100, 101, 2))
    t = 2 * np.pi * NA * np.hypot(x, y) / WL
    q = (
        4
        * np.pi
        * (NA / WL) ** 2
        * np.sum(np.divide(2 * j1(t), t, out=np.ones_like(t), where=t > 0) ** 2)
    )
    base = 1 - q
    r = (
        np.sqrt(1 - MOD[layer] - base**2 * np.sin(phase) ** 2) - base * np.cos(phase)
    ) / q
    return r * np.exp(1j * phase) - 1


def electrons(d):
    # Inferred scenario at 1 mW incident, overall conversion to measured
    # electrons 0.22. Relative returns from example patent, no double attenuation.
    return (
        1e-3
        * REF[d.layer]
        * 0.22
        * (d.pitch / d.read_speed)
        * 1e-9
        / (6.62607015e-34 * 299792458 / (WL * 1.0e-9))
        * (1 - d.read_hole**2)
    )


@lru_cache(maxsize=36)
def pupil(pitch, s, hole, off, tracks):
    # Real-space array has NY rows instead of the historic 20-row layout.
    h, w = NY * s, NX * s
    f = np.hypot(fft.fftfreq(h, 320 / (s * tracks))[:, None], fft.fftfreq(w, pitch / s))
    pupil = (f <= NA / WL) & (f >= hole * NA / WL)
    psf = abs(fft.ifft2(pupil)) ** 2
    mtf = fft.rfft2(psf / psf.sum()).real
    if off != 0:
        mtf = mtf * np.exp(
            2j * np.pi * off * fft.fftfreq(h, 320 / (s * tracks))[:, None]
        )
    return mtf


def observe(d, mask, rng):
    s = d.res
    f = pupil(d.pitch, s, d.read_hole, d.read_offset, d.tracks)

    def filt(a):
        return fft.irfft2(fft.rfft2(a) * f)[::s].copy()

    c = coefficient(d.layer, d.phase)
    if d.relief:
        assert d.tracks == 2
        lift = np.clip(0.5 + s / 2 - abs(np.arange(len(mask)) % (2 * s) - s), 0, 1)[
            :, None
        ]
        reflect = (1 + c * mask) * (1 + (np.exp(1j * np.deg2rad(d.relief)) - 1) * lift)
        a = filt(reflect.real) + 1j * filt(reflect.imag)
    else:
        a = 1 + c * filt(mask)
    if d.stagger:
        a[1::2] = np.roll(a[1::2], -s // 2, axis=1)
    brightness = abs(a) ** 2
    # Filter the optical signal before adding conservative independent detector noise.
    freq = fft.rfftfreq(NX * s, d.pitch / (s * d.read_speed)) * 1000.0
    aperture = np.sinc(freq * 0.001 * d.pitch / d.read_speed / 4)
    bandwidth = 1 / np.sqrt(1 + (freq / d.bandwidth) ** 4)
    signal = fft.irfft(fft.rfft(brightness) * aperture * bandwidth)[:, :: s // 4]
    if rng is None:
        return signal
    n = electrons(d) / 4
    val = rng.poisson(np.maximum(signal * n, 0)) / n
    val += rng.normal(0, np.hypot(0.001, d.extra), val.shape)
    return val


def capture(d, seed):
    files, bits, x, mask, rng = sample(d, seed)
    return observe(d, mask, rng), x, files, bits


def inputs(d, signal, side):
    # Samples at centre and every quarter slot, plus neighbouring groove samples.
    core = [np.roll(signal, -i, axis=1)[:, ::4].ravel() for i in range(-12, 13)]
    if side:
        for k in (-1, 1):
            z = np.roll(signal, k, axis=0)
            if d.stagger:
                z[::2] = np.roll(z[::2], 2, axis=1)
                z[1::2] = np.roll(z[1::2], -2, axis=1)
            core.extend(np.roll(z, -i, axis=1)[:, ::4].ravel() for i in range(-6, 7, 2))
    return np.column_stack(core)


def regression(x, y):
    return np.linalg.solve(
        multiply(x.T, x) + 1.0e-4 * np.eye(x.shape[1]), multiply(x.T, y)
    )


def extra(z):
    # Learn a correction from neighbouring *estimates*. No true data at test time.
    v = z.reshape(NY, NX)
    a = np.column_stack([np.roll(v, i, 1).ravel() for i in range(-2, 3)])
    i, j = np.triu_indices(5)
    return np.column_stack(
        [np.ones(len(z)), a, a[:, i] * a[:, j], a**3, a[:, 1:4] ** 4]
    )


def train(d, side=True, records=None):
    if records is None:
        records = [capture(d, i) for i in range(21100, 21100 + d.training)]
    a = np.vstack([inputs(d, t[0], side) for t in records])
    y = np.hstack([t[1].ravel() for t in records]) / (d.size - 1) - 0.5
    if d.tracks == 2:
        select = np.tile((np.arange(NY) % 2).repeat(NX), len(records))
        means = np.stack([a[select == j].mean(0) for j in [0, 1]])
        a = a - means[select]
    else:
        means = np.zeros((2, a.shape[1]))
    mean = a.mean(0)
    w = regression(a - mean, y - y.mean())
    pred = multiply(a - mean, w) + y.mean()
    fs = np.vstack([extra(z) for z in np.split(pred, len(records))])
    coef = regression(fs, y - pred)
    return dict(means=means, mean=mean, w=w, avg=y.mean(), correction=coef, side=side)


def estimate(d, rx, signal, correct=True):
    x = inputs(d, signal, bool(rx["side"]))
    x -= rx["means"][(np.arange(NY) % 2).repeat(NX)]
    z = multiply(x - rx["mean"], rx["w"]) + rx["avg"]
    if correct:
        z += multiply(extra(z), rx["correction"])
    return (z + 0.5) * (d.size - 1)


def decide(d, values):
    return bits_from(np.clip(np.rint(values), 0, d.size - 1), d.bits)


def decode(d, estimated):
    bits = decide(d, estimated)
    files = []
    for stream in bits.T:
        try:
            files.append(packet.decode(stream))
        except ValueError:
            files.append(None)
    return files


def test(d, rx, record, correct=True):
    s, x, files, bits = record
    z = estimate(d, rx, s, correct)
    res = decide(d, z)
    ok = decode(d, z) == files
    return dict(
        errors=int((res != bits).sum()), ok=ok, sigma=float(np.std(z - x.ravel()))
    )
