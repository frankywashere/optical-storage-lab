"""Single moving exposure in the workspace's synthetic thermal model.

Power is relative to the fixed 1.85 setting in symbols_tight.csv. Integrate
temperature continuously over the time the laser is on, then integrate
excess temperature over time. No guessed physical wattage conversion.
"""

from pathlib import Path
import sys, math, csv
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, roots_hermitenorm
from functools import lru_cache
from numpy.polynomial.legendre import leggauss

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parent))
from medium import V, T, Medium

OUT = HOME / "results"
OUT.mkdir(exist_ok=True)
REF = 1.85 / (9 * T / V / 16)
SIG = Medium().sigma
NOMINAL = (0.01, 0.010, 3.0)
STRESS = (0.02, 0.020, 6.0)
DURATIONS = (
    0.10,
    0.15,
    0.20,
    0.25,
    0.35,
    0.5,
    0.625,
    0.8,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.125,
    2.25,
    2.375,
    2.5,
    2.625,
    2.75,
    12 * T / V / 16,
    3.0,
    3.5,
)


@lru_cache(None)
def quadrature(n):
    return leggauss(n)


def unit(x, y, d, dt=0.02, order=8, tau=2.5, diffusion=300.0, reaction=0.5):
    """Return sampled instantaneous temperature for unit relative power.
    The two time intervals meet exactly at pulse end. Midpoint rule in the
    reaction integral, Gauss-Legendre quadrature inside the source integral.
    """
    if d <= 0:
        raise ValueError("pulse width must be positive")
    x, y = np.broadcast_arrays(x, y)

    def interval(a, b):
        n = max(8, math.ceil((b - a) / dt))
        step = (b - a) / n
        return a + (np.arange(n) + 0.5) * step, np.full(n, step)

    t0, w0 = interval(0.0, d)
    t1, w1 = interval(d, d + 6.0)
    times = np.r_[t0, t1][:, None]
    half = 0.5 * np.minimum(times, d)
    heat = np.zeros((len(times), x.size))
    for knot, w in zip(*quadrature(order)):
        born = half * (knot + 1.0)
        var = SIG**2 + 2 * diffusion * (times - born)
        a = w * half * REF * SIG**2 / var * np.exp(-(times - born) / tau)
        heat += a * np.exp(
            -0.5 * ((x.ravel() - V * (born - d / 2)) ** 2 + y.ravel() ** 2) / var
        )
    return heat, np.r_[w0, w1] / reaction


def dose(h, w, p):
    return np.einsum("t,tx->x", w, np.maximum(p * h - 1.0, 0.0))


def span(x, c, level=0.5):
    j = np.flatnonzero(c >= level)
    if not len(j):
        return 0.0
    a, b = j[0], j[-1]
    if a == 0 or b == len(x) - 1:
        return float("nan")
    return float(
        x[b]
        - x[a]
        + (c[a] - level) * (x[a] - x[a - 1]) / (c[a] - c[a - 1])
        + (c[b] - level) * (x[b + 1] - x[b]) / (c[b] - c[b + 1])
    )


def profile(x, h, w, p):
    c = -np.expm1(-dose(h, w, p))
    return dict(
        power_ratio=p,
        peak=float(c.max()),
        length_nm=span(x, c),
        half_peak_nm=span(x, c, 0.5 * c.max()) if c.max() > 0 else 0.0,
        halo10_nm=span(x, c, 0.1),
    )


@lru_cache(None)
def pcrit(d, dt=0.02):
    # position of the maximum changes with the exposure time
    x = np.arange(-2.0, 12.001, 0.25)
    h, w = unit(x, 0.0, d, dt)
    return brentq(lambda p: dose(h, w, p).max() - math.log(2), 0, 5.0 / d + 2)


def required(d, noise=NOMINAL, miss=0.001, dt=0.02):
    """Threshold for Pr(the centre never reaches half-conversion) <= miss.
    Integrate over independent Gaussian power and pulse-duration errors.
    """
    sd, js, _ = noise
    z, wg = roots_hermitenorm(64)
    ps = np.array([pcrit(d + js * zz, dt) if d + js * zz > 0 else np.inf for zz in z])

    def fail(p):
        return np.dot(wg, ndtr((ps / p - 1) / sd)) / np.sqrt(2 * np.pi)

    base = pcrit(d, dt)
    if fail(3 * base) > miss:
        return None
    return brentq(lambda p: fail(p) - miss, base * 0.8, 3 * base)


def save(file, rows):
    with (OUT / file).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sweep():
    result, scan = [], []
    for d in DURATIONS:
        x = np.arange(-220.0, 220.01, 0.5)
        h, w = unit(x, 0.0, d)
        pc = pcrit(d)
        for ratio in np.linspace(0.94, 1.36, 211):
            scan.append(
                dict(
                    duration_ns=d,
                    relative_threshold=ratio,
                    **profile(x, h, w, pc * ratio),
                )
            )
        for key, noise in [
            ("same_power", None),
            ("power_only", (0.01, 0.0, 3.0)),
            ("nominal", NOMINAL),
            ("stress", STRESS),
        ]:
            p = 1.0 if noise is None else required(d, noise)
            if p is None:
                continue
            result.append(
                dict(
                    duration_ns=d,
                    case=key,
                    critical_power_ratio=pc,
                    **profile(x, h, w, p),
                )
            )
    save("formation.csv", result)
    save("grid.csv", scan)
    for key in ("power_only", "nominal", "stress"):
        print(
            key,
            min((r for r in result if r["case"] == key), key=lambda r: r["length_nm"]),
        )


if __name__ == "__main__":
    sweep()
