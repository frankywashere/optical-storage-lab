"""Test what happens to an isolated mark if land sensitivity is lower than expected.

The initial and revised paired palettes are copied to local CSV files for replay. No real material model is assumed known.
"""

from pathlib import Path
import csv, json, sys
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import j1
from scipy.special import ndtr
from scipy.special import roots_hermitenorm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "short_mark"))
from formation import unit, dose, SIG, V, quadrature


def responses(m, powers, peak):
    kwargs = dict(tau=m["tau"], diffusion=m["diff"], reaction=m["reaction"])
    x = np.arange(-6, 18.01, 0.125)
    h, w = unit(x, 0.0, 2.0, 0.01, **kwargs)
    pc = brentq(lambda p: dose(h, w, p).max() - np.log(2), 0.0, 40.0)
    y = np.arange(-300.0, 300.1, 6.0)
    xx, yy = np.meshgrid(y, y[y >= 0])
    f, g = unit(xx, yy, 2.0, 0.02, **kwargs)
    z = np.hypot(xx, yy) * 2 * np.pi * 0.85 / 405
    weights = np.divide(2 * j1(z), z, where=z != 0, out=np.ones_like(z)) ** 2
    # Integral over the optical plane has value lambda² / (pi * NA²).
    weights[1:] *= 2.0
    weights *= 6.0**2 * np.pi * (0.85 / 405) ** 2
    z, wg = roots_hermitenorm(24)

    # Exact time of maximum temperature is at pulse end. In the moving
    # frame every prior contribution is positive, and after shutoff the
    # maximum decays. Optimize over along-track position at pulse end.
    def onset(delta):
        d = 2.0 + delta
        u, v = quadrature(16)
        a = (u + 1.0) * (d / 2.0)
        var = SIG**2 + 2 * m["diff"] * a
        amp = pc * (d / 2.0) * v * np.exp(-a / m["tau"]) * SIG**2 / var
        from formation import REF

        def minus_heat(q):
            return -REF * np.sum(amp * np.exp(-0.5 * (q - V * (d / 2 - a)) ** 2 / var))

        optimum = minimize_scalar(
            minus_heat, bounds=(-V * d / 2, V * d / 2), method="bounded"
        )
        assert optimum.success
        return -1.0 / optimum.fun

    tmin = onset(0.0)
    assert 0 <= 1.0 - pc * h.max() * tmin < 0.005
    crits = np.array([onset(0.01 * t) for t in z])

    def miss(mult):
        return np.clip(
            np.dot(wg, ndtr((crits / (mult * powers[1]) - 1) / 0.01))
            / np.sqrt(2 * np.pi),
            0.0,
            1.0,
        )

    for gain in [1.0, 0.98, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5]:
        q = np.array(
            [
                np.sum(weights.ravel() * -np.expm1(-dose(f, g, p * gain * pc)))
                for p in powers
            ]
        )
        intensity = (1.0 - m["field"] * q) ** 2
        yield dict(
            model=m["id"],
            land_gain=gain,
            lowest_p50=powers[1],
            min_gain_for_any_reaction=tmin / powers[1],
            no_reaction_probability=miss(gain),
            distinct_levels=int(np.sum(powers * gain > tmin)) + 1,
            first_contrast=1 - intensity[1],
            min_intensity_step=np.min(-np.diff(intensity)),
            peak_if_compensated=peak / gain,
        )


def write(name, rows):
    with (HERE / name).open("w", newline="") as out:
        w = csv.DictWriter(out, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    models = {
        int(m["id"]): m
        for m in json.loads((ROOT / "calib_results" / "survivors.json").read_text())
    }
    label = {"screen": "", "compare": "revised_"}[
        sys.argv[1] if len(sys.argv) > 1 else "compare"
    ]
    source = HERE / (label + "input.csv")
    if not source.exists():
        with (
            ROOT / "paired" / "results" / ("compare.csv" if label else "screen.csv")
        ).open() as f:
            palette = {}
            for r in csv.DictReader(f):
                palette.setdefault(
                    r["mid"],
                    {
                        k: r[k]
                        for k in ["mid", "rule", "cap", "gamma", "powers", "peak"]
                    },
                )
        write(label + "input.csv", list(palette.values()))
    rows = []
    for r in csv.DictReader(source.open()):
        m = models[int(r["mid"])]
        p = np.fromstring(r["powers"], sep=" ")
        assert len(p) == 8 and p[0] == 0 and np.all(np.diff(p) > 0)
        cur = list(responses(m, p, float(r["peak"])))
        assert cur[0]["distinct_levels"] == 8
        assert all(
            a["no_reaction_probability"] <= b["no_reaction_probability"]
            for a, b in zip(cur[:-1], cur[1:])
        )
        rows.extend(cur)
        print(
            m["id"],
            round(cur[0]["min_gain_for_any_reaction"], 3),
            [
                (
                    r["land_gain"],
                    r["distinct_levels"],
                    round(float(r["no_reaction_probability"]), 4),
                    round(float(100 * r["first_contrast"]), 4),
                )
                for r in cur[:7]
            ],
        )
    write(label + "low_end.csv", rows)
