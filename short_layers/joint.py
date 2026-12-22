"""Approximate 0.001 chance of losing the half-converted core, with both error sources."""

import sensitivity as s
import json
import numpy as np
from scipy.special import ndtr, roots_hermitenorm
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
from itertools import groupby

DURATIONS = [1.0, 2.0, 2.84]
SD_POWER = 0.01
SD_TIME = 0.01
GOAL = 0.001


def solve(times, critical, curve, step):
    # Interpolate *relative* threshold near nominal. The contribution from
    # duration errors beyond 8 standard deviations is below 1.3e-15.
    z, w = roots_hermitenorm(48)
    w = w / w.sum()
    r = CubicSpline(times, critical / critical[2])(np.clip(z * SD_TIME, -0.08, 0.08))
    # Independent linearized comparison, using the local slope only.
    ratio = 1 / (
        1
        + s.ndtri(GOAL)
        * np.hypot(
            SD_POWER, SD_TIME * (critical[3] - critical[1]) / (2 * step * critical[2])
        )
    )

    def residual(x):
        return w @ ndtr((r / x - 1) / SD_POWER) - GOAL

    power = brentq(residual, 1.0, 1.2)
    assert abs(residual(power)) < 1e-10
    return (
        power * curve.threshold,
        curve.length(power * curve.threshold),
        curve.length(ratio * curve.threshold),
    )


def run(duration, models, dt=0.02, dx=1.0, step=0.04):
    bank = s.curve_bank(models, duration, dx, dt)
    offsets = step * np.arange(-2, 3)
    rows = []

    def key(r):
        return (r["tau"], r["diff"])

    for (tau, diff), group in groupby(sorted(models, key=key), key):
        group = list(group)
        samples = {r["reaction"]: [] for r in group}
        for eps in offsets:
            # Only the centre is needed when tracking the onset of conversion.
            x, ds, h = s.heat(duration + eps, tau, diff, dx=0.5, step=dt, extent=16.0)
            H = s.sorted_cumulative(h)
            for reaction in samples:
                p = s.p50(H, ds, reaction)
                assert abs(x[p.argmin()]) < 15.5
                samples[reaction].append(p.min())
        for model in group:
            m = model["id"]
            curve = bank[m]
            critical = np.array(samples[model["reaction"]])
            assert np.max(abs(curve.threshold / critical[2] - 1)) < 0.0001
            p, length, linear = solve(offsets, critical, curve, step)
            rows.append(
                dict(
                    id=m,
                    layer=model["layer"],
                    duration_ns=duration,
                    length_nm=length,
                    linear_estimate_nm=linear,
                    power_ratio=p / model["gain"] / s.PIND[model["layer"]],
                )
            )
    return rows


def summarize(rows):
    def bounds(k):
        a = np.array([row[k] for row in rows])
        return [float(a.min()), float(np.median(a)), float(a.max())]

    return dict(
        n=len(rows),
        length_nm=bounds("length_nm"),
        power_ratio=bounds("power_ratio"),
        max_linear_diff_nm=max(
            abs(r["length_nm"] - r["linear_estimate_nm"]) for r in rows
        ),
    )


def main():
    data = []
    stats = []
    closest = [
        min((r for r in s.MODELS if r["layer"] == j), key=lambda r: r["score"])
        for j in range(4)
    ]
    for d in DURATIONS:
        rows = run(d, s.MODELS)
        data += rows
        stat = dict(
            duration_ns=d,
            all=summarize(rows),
            layers=[summarize([r for r in rows if r["layer"] == j]) for j in range(4)],
        )
        print(stat, flush=True)
        stats.append(stat)
    s.write_csv(data, "joint.csv")
    for d, stat in zip(DURATIONS, stats):
        fine = run(d, closest, 0.01, 0.5)
        baseline = {r["id"]: r["length_nm"] for r in data if r["duration_ns"] == d}
        err = max(abs(baseline[r["id"]] - r["length_nm"]) for r in fine)
        print("Finer grid, max change in nominal length (nm)", d, err, flush=True)
        assert err < 0.3
        stat["fine_check_max_nm"] = err
    (s.OUT / "joint_summary.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
