"""Single-pulse thermal sensitivity for the retained SONY-NQ1-001 hypotheses.
No device I/O. Run with Python 3 and numpy + scipy, one CPU thread.
"""

import os

for v in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
]:
    os.environ[v] = "1"
from pathlib import Path
import sys
import csv
import json
import math
import time
from itertools import groupby
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from bdxl_calibration import records

PIND = np.array([r[2] / 20 for r in records[8::2]])
MODELS = json.loads((OUT.parent / "calib_results/survivors.json").read_text())
V = 15.38  # nm/ns
SIGMA = 0.514 * 405 / 0.85 / 2.35482
DURATIONS = [0.1, 0.25, 0.5, 1.0, 2.0, 2.84]
TARGETS = [20, 30, 40, 50, 60]
SHIFTS = [-3, -2, -1, 1, 2, 3]


def heat(d, tau, diff, dx=1.0, step=0.02, extent=210.0, speed=V):
    """One pulse, y=0, ideal edges. Temperature at bin ends, energy from bin centers."""
    n = int(np.ceil(d / min(step, 0.01 if d < 0.8 else 0.02)))
    dt = d / n
    m = n + int(np.ceil(8 * tau / dt))
    x = np.arange(-extent, extent + dx / 2, dx)
    age = dt * (np.arange(m) + 0.5)
    var = SIGMA**2 + 2 * diff * age
    amp = dt * np.exp(-age / tau) * SIGMA**2 / var
    h = np.zeros((len(x), m))
    for j in range(n):
        loc = speed * ((j + 0.5) * dt - d / 2)
        h[:, j:] += np.exp(-0.5 * (x[:, None] - loc) ** 2 / var[: m - j]) * amp[: m - j]
    return x, dt, h


def p50(cumulative, dt, reaction):
    """Find the heating scale P at which each site's conversion first reaches 50%.
    For n hottest thermal samples sufficiency is P sum(h[:n]) - n >= dose.
    Taking the least P over all n is equivalent to applying positive part per sample.
    """
    return np.min(
        (np.arange(1, cumulative.shape[1] + 1) + math.log(2) * reaction / dt)
        / cumulative,
        axis=1,
    )


def sorted_cumulative(h):
    return np.cumsum(np.sort(h, axis=1)[:, ::-1], axis=1)


class Curve:
    def __init__(self, x, p):
        i = p.argmin()
        assert i > 0 and i + 1 < len(p)
        assert np.all(np.diff(p[: i + 1]) <= 0) and np.all(np.diff(p[i:]) >= 0)
        self.left = (p[i::-1], x[i::-1])
        self.right = (p[i:], x[i:])
        self.threshold = p[i]
        self.hi = min(p[0], p[-1])

    def length(self, power):
        assert np.max(power) <= self.hi, (power, self.hi)
        return np.interp(power, *self.right) - np.interp(power, *self.left)

    def tune(self, size):
        return brentq(
            lambda a: self.length(a) - size, self.threshold, self.hi, xtol=1e-10
        )


def curve_bank(models, d, dx, step):
    out = {}

    def key(r):
        return (r["tau"], r["diff"])

    for (tau, diff), g in groupby(sorted(models, key=key), key):
        rows = list(g)
        x, dt, h = heat(d, tau, diff, dx, step)
        c = sorted_cumulative(h)
        curves = {k: Curve(x, p50(c, dt, k)) for k in set(r["reaction"] for r in rows)}
        for r in rows:
            out[r["id"]] = curves[r["reaction"]]
    return out


def simulate(d, models, dx=1.0, step=0.02):
    bank = curve_bank(models, d, dx, step)
    earlier = curve_bank(models, d - 0.01, dx, step)
    later = curve_bank(models, d + 0.01, dx, step)
    best = {
        j: min((r for r in models if r["layer"] == j), key=lambda r: r["score"])
        for j in set(r["layer"] for r in models)
    }
    out = []
    for r in models:
        c = bank[r["id"]]
        j = r["layer"]
        ref = best[j]
        for target in TARGETS:
            p = c.tune(target)
            ref_p = bank[ref["id"]].tune(target) / ref["gain"]
            rel = p / r["gain"] / PIND[j]
            row = dict(
                id=r["id"],
                layer=j,
                strict=int(r["strict_score"] <= 1),
                duration_ns=d,
                target_nm=target,
                power_ratio=rel,
                norm_energy_ns=rel * d,
                reference_id=ref["id"],
                closest_recipe_nm=c.length(ref_p * r["gain"]),
                minus10ps_nm=earlier[r["id"]].length(p),
                plus10ps_nm=later[r["id"]].length(p),
                margin_pct=100 * (1 - c.threshold / p),
                miss_1pct=ndtr((c.threshold / p - 1) / 0.01),
                miss_2pct=ndtr((c.threshold / p - 1) / 0.02),
                one_in_million_floor_nm=c.length(
                    c.threshold / (1 + 0.01 * ndtri(1e-6))
                ),
                one_in_million_floor_2pct_nm=c.length(
                    c.threshold / (1 + 0.02 * ndtri(1e-6))
                ),
            )
            row.update(
                {f"power{v:+d}pct_nm": c.length(p * (1 + v / 100)) for v in SHIFTS}
            )
            out.append(row)
    return out


def summary(data):
    def f(k):
        return np.array([r[k] for r in data])

    def span(k):
        a = f(k)
        return [float(a.min()), float(np.median(a)), float(a.max())]

    keys = [
        "power_ratio",
        "minus10ps_nm",
        "plus10ps_nm",
        "closest_recipe_nm",
        "margin_pct",
        "miss_1pct",
        "miss_2pct",
        "one_in_million_floor_nm",
        "one_in_million_floor_2pct_nm",
    ] + [f"power{v:+d}pct_nm" for v in SHIFTS]
    res = {k: span(k) for k in keys}
    res.update(
        n=len(data),
        miss_when_1pct_lower=int(sum(f("power-1pct_nm") == 0)),
        miss_when_2pct_lower=int(sum(f("power-2pct_nm") == 0)),
        miss_when_3pct_lower=int(sum(f("power-3pct_nm") == 0)),
        miss_using_closest_recipe=int(sum(f("closest_recipe_nm") == 0)),
        within_ten_pct_using_closest_recipe=int(
            sum(np.abs(f("closest_recipe_nm") / f("target_nm") - 1) <= 0.10000001)
        ),
        within_ten_pct_reference_power=int(
            sum(np.abs(f("power_ratio") - 1) <= 0.10000001)
        ),
        passes_1pct_tail=int(sum(f("miss_1pct") <= 1e-6)),
        passes_2pct_tail=int(sum(f("miss_2pct") <= 1e-6)),
    )
    return res


def write_csv(rows, name):
    with (OUT / name).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    start = time.monotonic()
    assert len(MODELS) == 257 and np.allclose(PIND, [17.05, 19.6, 19.8, 16.35])
    rows = []
    for d in DURATIONS:
        rows += simulate(d, MODELS)
        print(d, len(rows), round(time.monotonic() - start, 2), flush=True)
    write_csv(rows, "by_model.csv")
    result = []
    for d in DURATIONS:
        for t in TARGETS:
            group = [r for r in rows if r["duration_ns"] == d and r["target_nm"] == t]
            result.append(
                dict(
                    duration_ns=d,
                    target_nm=t,
                    all=summary(group),
                    layers=[
                        summary([r for r in group if r["layer"] == j]) for j in range(4)
                    ],
                    strict=summary([r for r in group if r["strict"]]),
                )
            )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
