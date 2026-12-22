"""Check analytic inversion, no-motion symmetry, mesh sensitivity and saved summary."""

import sensitivity as s
import json
import csv
import numpy as np

x, dt, h = s.heat(0.25, 2.0, 2400.0, speed=0)
assert np.allclose(h, h[::-1])
for tau in [0.125, 1.0, 16.0]:
    p = s.p50(s.sorted_cumulative(h), dt, tau)
    fraction = -np.expm1(-dt / tau * np.maximum(h * p[:, None] - 1, 0).sum(1))
    assert np.allclose(fraction, 0.5, rtol=1e-10)
print("Thermal inversion and stationary symmetry passed.")

rows = list(csv.DictReader((s.OUT / "by_model.csv").open()))
summary = json.loads((s.OUT / "summary.json").read_text())
assert len(rows) == len(s.TARGETS) * len(s.DURATIONS) * 257
assert len(set((r["duration_ns"], r["target_nm"], r["id"]) for r in rows)) == len(rows)
for r in rows:
    m = [float(r[f"power{v:+d}pct_nm"]) for v in s.SHIFTS]
    assert np.all(np.diff(m) >= 0)
    assert m[2] < float(r["target_nm"]) < m[3]
    assert float(r["minus10ps_nm"]) < float(r["target_nm"]) < float(r["plus10ps_nm"])
    assert float(r["miss_1pct"]) < float(r["miss_2pct"])
    if r["id"] == r["reference_id"]:
        assert np.isclose(float(r["target_nm"]), float(r["closest_recipe_nm"]))
for g in summary:
    cut = [
        r
        for r in rows
        if float(r["duration_ns"]) == g["duration_ns"]
        and int(r["target_nm"]) == g["target_nm"]
    ]
    assert g["all"]["n"] == len(cut) == 257
    assert [y["n"] for y in g["layers"]] == [30, 60, 85, 82]
    assert g["strict"]["n"] == 23
    assert g["all"]["miss_when_2pct_lower"] == sum(
        float(r["power-2pct_nm"]) == 0 for r in cut
    )
print("All saved rows, layer counts, nominal-target inversion and monotonicity passed.")

chosen = [
    min((r for r in s.MODELS if r["layer"] == j), key=lambda r: r["score"])
    for j in range(4)
]
print("Finer grid check on closest fits", [r["id"] for r in chosen])
p_err = []
floor_err = []
l_err = []
for d in s.DURATIONS:
    fine = s.curve_bank(chosen, d, 0.5, 0.005 if d < 0.8 else 0.01)
    for r in rows:
        modelid = int(r["id"])
        if float(r["duration_ns"]) != d or modelid not in fine:
            continue
        c = fine[modelid]
        model = next(m for m in chosen if m["id"] == modelid)
        a = c.tune(float(r["target_nm"]))
        old = float(r["power_ratio"]) * model["gain"] * s.PIND[model["layer"]]
        p_err.append(abs(a / old - 1))
        floor_err.append(
            abs(
                c.length(c.threshold / (1 + 0.01 * s.ndtri(1e-6)))
                - float(r["one_in_million_floor_nm"])
            )
        )
        l_err.append(abs(c.length(old) - float(r["target_nm"])))
print("Max relative power discrepancy", max(p_err))
print("Max discrepancy in nominal length for unchanged power (nm)", max(l_err))
print("Max discrepancy in length for 1 ppm criterion (nm)", max(floor_err))
assert max(p_err) < 0.002 and max(l_err) < 2 and max(floor_err) < 0.2
