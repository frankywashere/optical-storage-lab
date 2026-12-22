"""Recount paired trials using only saved optical result tables."""

from pathlib import Path
from math import isclose
import csv
from collections import defaultdict

HERE = Path(__file__).resolve().parent
GROUPS = {
    "screen": (
        7,
        4400000,
        [("constant", 0), ("ramp", 1), ("ramp", 2), ("ramp", -2), ("step", 1)],
    ),
    "verify": (8, 4500000, [("ramp", 3), ("ramp", -3), ("step", -1), ("step", 2)]),
    "hard": (4, 4600000, [("step", -3), ("step", 5), ("step", -5)]),
}


def audit():
    with (HERE / "occupancy.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 6
    for r in rows:
        b = list(map(int, r["counts"].split()))
        assert len(b) == 8 and sum(b) == int(r["sites"]) == 18360
        assert min(b) == int(r["min_bin"]) and max(b) == int(r["max_bin"])
        assert isclose(max(b) / 18360, float(r["modal_share"]))
    results = []
    count = 0
    for stage, (n, seed, specs) in GROUPS.items():
        with (HERE / (stage + ".csv")).open() as f:
            data = list(csv.DictReader(f))
        assert len(data) == n * 4 * len(specs)
        count += len(data)
        series = defaultdict(list)
        for r in data:
            j = int(r["layer"])
            mid = [140, 141, 152, 255][j]
            assert mid == int(r["mid"]) and int(r["seed"]) == seed + mid
            strip = int(r["strip"])
            assert 0 <= strip < n and int(r["packets"]) == 9
            mode = r["pattern"]
            pct = float(r["end_pct"])
            assert (mode, pct) in specs
            assert isclose(
                float(r["gain_pct"]),
                pct * (strip + 1) / n if mode == "ramp" else pct,
                abs_tol=1e-12,
            )
            assert int(r["wrong"]) == int(r["clips"]) == 0 and int(r["slips"]) >= 0
            for c in ("stale", "refresh", "retry"):
                assert 0 <= int(r[c]) <= 9
            assert int(r["fallback"]) in (0, 1)
            if not strip:
                assert r["stale"] == r["refresh"] and int(r["retry"]) >= int(r["stale"])
            if not int(r["fallback"]):
                assert int(r["retry"]) == 9
            series[mode, pct].append(r)
        for mode, pct in specs:
            rows = series[mode, pct]
            assert sorted((int(r["layer"]), int(r["strip"])) for r in rows) == [
                (i, j) for i in range(4) for j in range(n)
            ]
            # Before the first fallback, the two updating readers must match.
            for layer in range(4):
                use = sorted(
                    (r for r in rows if int(r["layer"]) == layer),
                    key=lambda r: int(r["strip"]),
                )
                for r in use:
                    if int(r["fallback"]):
                        assert int(r["refresh"]) < 9 and int(r["retry"]) >= int(
                            r["refresh"]
                        )
                        break
                    assert r["refresh"] == r["retry"]

            def total(key):
                return sum(int(r[key]) for r in rows)

            results.append(
                dict(
                    stage=stage,
                    pattern=mode,
                    end_pct=pct,
                    strips_per_layer=n,
                    packets=total("packets"),
                    stale=total("stale"),
                    refresh=total("refresh"),
                    retry=total("retry"),
                    retried_strips=total("fallback"),
                    wrong=total("wrong"),
                    clips=total("clips"),
                    slips=total("slips"),
                )
            )
    with (HERE / "summary.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(
        count,
        "matched strips in",
        len(results),
        "comparisons. All packet and trial checks passed.",
    )


if __name__ == "__main__":
    audit()
