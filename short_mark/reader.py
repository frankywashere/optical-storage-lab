"""Calibrated binary recording at several pitches, including thermal skirts.

Slow, interleaved writing with full cooling between nearby marks. Duration,
power and clock displacement are separate errors. Interpolate the local
reaction dose in all four dimensions before combining nearby exposures.
The decoder knows only the public training captures and received signal.
"""

from formation import OUT, NOMINAL, STRESS, required, pcrit, unit, profile, save
from functools import lru_cache
import math, sys, time
import numpy as np
from numba import njit
from scipy.optimize import brentq
import packet, drive_channel as ch
from drive_write import NX, NY, Design

# Table extent in nm and increments in normalized power and duration.
R = 160.0
P0 = 0.84
DP = 0.005
NP = 225
WD = 0.01
NW = 10


@njit(cache=True)
def library_plane(h, w, pc):
    # For a given point and pulse width the unsaturated dose is piecewise
    # linear in power. Accumulate the breakpoints so all powers cost one pass.
    out = np.empty((NP, h.shape[1]), dtype=np.float32)
    for j in range(h.shape[1]):
        a = np.zeros(NP)
        b = np.zeros(NP)
        for i in range(h.shape[0]):
            v = h[i, j] * pc
            if v * (P0 + (NP - 1) * DP) <= 1.0:
                continue
            k = max(0, math.ceil((1 / v - P0) / DP))
            if k < NP:
                a[k] += v * w[i]
                b[k] += w[i]
        slope = 0.0
        intercept = 0.0
        for k in range(NP):
            slope += a[k]
            intercept += b[k]
            out[k, j] = max(0.0, slope * (P0 + k * DP) - intercept)
    return out


def cache_path(d, dx=5):
    return OUT / "cache" / f"lookup_{d:.8f}_{dx}_{NP}.npy"


def build(d, dx=5):
    pc = pcrit(d)
    x, y = np.meshgrid(np.arange(-R, R + 0.01, dx), np.arange(0, R + 0.01, dx))
    path = cache_path(d, dx)
    path.parent.mkdir(exist_ok=True)
    z = np.empty((2 * NW + 1, NP, *x.shape), np.float32)
    # Include wider uncertainty tests. Sub-0.25 ns pulses only in formation scan.
    for i in range(-NW, NW + 1):
        h, w = unit(x, y, d + i * WD, dt=0.02 if dx == 5 else 0.01)
        z[i + NW] = library_plane(h, w, pc).reshape(NP, *x.shape)
    np.save(path, z)


@lru_cache(3)
def lookup(d, dx):
    if not cache_path(d, dx).exists():
        build(d, dx)
    return np.load(cache_path(d, dx), mmap_mode="r")


@njit(cache=True)
def stamp(g, ny, nx, s, pitch, dx, bits, ps, ws, xs, ys):
    radius = dx * (g.shape[-2] - 1)
    rho = np.zeros((ny * s, nx * s))
    clip = 0
    for i in range(ny):
        for j in range(nx):
            if bits[i, j] == 0:
                continue
            p = (ps[i, j] - P0) / DP
            w = ws[i, j] / WD + NW
            if p < 0 or p >= NP - 1 or w < 0 or w >= 2 * NW:
                clip += 1
                p = max(0.0, min(NP - 1.0000001, p))
                w = max(0.0, min(2 * NW - 0.0000001, w))
            a = int(p)
            b = int(w)
            fp = p - a
            fw = w - b
            for ii in range(-s, s + 1):
                y = abs(ii * 320.0 / s - ys[i, j]) / dx
                if y >= g.shape[-2] - 1:
                    continue
                iy = int(y)
                fy = y - iy
                r = (i * s + ii) % (ny * s)
                half = math.ceil((radius + abs(xs[i, j])) * s / pitch)
                for jj in range(-half, half + 1):
                    x = (jj * pitch / s - xs[i, j] + radius) / dx
                    if x < 0 or x >= g.shape[-1] - 1:
                        continue
                    ix = int(x)
                    fx = x - ix
                    inc = 0.0
                    for l in range(2):
                        for m in range(2):
                            q = g[b + l, a + m]
                            u = (1 - fx) * q[iy, ix] + fx * q[iy, ix + 1]
                            v = (1 - fx) * q[iy + 1, ix] + fx * q[iy + 1, ix + 1]
                            inc += (
                                ((1 - fy) * u + fy * v)
                                * (fw if l else 1 - fw)
                                * (fp if m else 1 - fp)
                            )
                    rho[r, (j * s + jj) % (nx * s)] += inc
    return -np.expm1(-rho), clip


def design(pitch, layer, s=8):
    return Design(
        pitch=float(pitch), bits=1, layer=layer, read_speed=3.845, res=s, reserve=0.04
    )


def observation(d, mask, rng, looks):
    # Use the workspace's layer-specific return, matched pupil and bandwidth.
    # Average multiple independent reads of the exact same noisy write.
    signal = ch.observe(d, mask, None)
    n = ch.electrons(d) * looks / 4
    return rng.poisson(signal * n) / n + rng.normal(
        0, 0.001 / np.sqrt(looks), signal.shape
    )


def capture(d, duration, p, noise, seed, looks=4, dx=5):
    rng = np.random.default_rng(seed)
    file = rng.bytes(211)
    x = packet.encode(file).reshape(NY, NX)
    power, width, pos = noise
    a, b, u, v = rng.normal(size=(4, NY, NX))
    mask, clip = stamp(
        lookup(duration, dx),
        NY,
        NX,
        d.res,
        d.pitch,
        dx,
        x,
        p * (1 + power * a),
        width * b,
        pos * u,
        pos * v,
    )
    return observation(d, mask, rng, looks), x, file, clip


def fit_power(dur, target):
    x = np.arange(-190.0, 190.1, 0.5)
    h, w = unit(x, 0.0, dur)
    pc = pcrit(dur)
    if target in ("nominal", "stress", "power_only"):
        n = {"nominal": NOMINAL, "stress": STRESS, "power_only": (0.01, 0.0, 3.0)}[
            target
        ]
        p = required(dur, n)
    else:
        p = brentq(
            lambda p: profile(x, h, w, p)["length_nm"] - float(target), pc, pc * 1.81
        )
    return float(p / pc), profile(x, h, w, p)


@lru_cache(None)
def setting(dur, target):
    return fit_power(dur, target)


def trial(job):
    dur, target, pitch, layer, case, count, seed, res, dx, looks = job
    noise = {
        "nominal": NOMINAL,
        "stress": STRESS,
        "placement": (0.01, 0.010, 6.0),
        "power": (0.02, 0.010, 3.0),
        "duration": (0.01, 0.020, 3.0),
        "ideal": (0.0, 0.0, 0.0),
    }[case]
    d = design(pitch, layer, res)
    p, shape = setting(dur, target)
    start = seed + layer * 10000

    def rec(i):
        return capture(d, dur, p, noise, start + i, looks, dx)

    # Independent calibration slots. Each receiver sees 3 known frames.
    calibration = [rec(i) for i in range(3)]
    rx = ch.train(d, records=calibration)
    good = bad = bits = clip = 0
    errors = []
    for i in range(count):
        trace, x, file, cl = rec(10 + i)
        clip += cl
        z = ch.estimate(d, rx, trace)
        hard = (z >= 0.5).astype("u1")
        ne = int((x.ravel() != hard).sum())
        bits += ne
        errors.append(ne)
        try:
            out = packet.decode(hard)
            good += int(out == file)
            bad += int(out != file)
        except ValueError:
            pass
    return dict(
        d_ns=dur,
        target=target,
        pitch_nm=pitch,
        layer=layer,
        condition=case,
        files=count,
        exact=good,
        wrong=bad,
        bit_errors=bits,
        raw_ber=bits / (count * 2040),
        worst_errors=max(errors),
        clips=clip,
        gb=d.gb,
        seed=start,
        res=res,
        dx=dx,
        looks=looks,
        **shape,
    )


def run(name, jobs, workers=4):
    from multiprocessing import get_context

    before = time.perf_counter()
    print(name, len(jobs), flush=True)
    with get_context("spawn").Pool(workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap(trial, jobs, chunksize=2)):
            rows.append(r)
            if i % 80 == 0:
                print(i, round(time.perf_counter() - before, 2), flush=True)
    save(name + ".csv", rows)
    print(
        "finished", name, round(time.perf_counter() - before, 2), "seconds", flush=True
    )


DS = (0.25, 0.5, 1.0, 2.0, 2.5, 2.8410273081924577)
if __name__ == "__main__":
    from multiprocessing import get_context

    name = sys.argv[1]
    if name == "prepare":
        with get_context("spawn").Pool(4) as pool:
            pool.map(build, DS)
        print(trial((2.0, "nominal", 110, 2, "nominal", 8, 110000, 8, 5, 4)))
    if name == "screen":
        jobs = [
            (d, t, p, 2, "nominal", 5, 110000, 8, 5, 4)
            for d in DS
            for t in (20, 40, "nominal", 80, 110)
            for p in (60, 70, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 150)
        ]
        run(name, jobs)
    if name == "confirm":
        jobs = [
            (d, t, p, j, c, 32, 510000, 12, 5, 4)
            for d in (1.0, 2.0, DS[-1])
            for t, c, plist in [
                ("nominal", "nominal", [110, 115, 120, 125]),
                ("stress", "stress", [115, 120, 125, 130]),
            ]
            for p in plist
            for j in range(4)
        ]
        run(name, jobs)
