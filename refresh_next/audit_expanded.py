"""Independent checks for the wider packets and moving dual views."""

from pathlib import Path
import math, csv

HERE = Path(__file__).resolve().parent
WIDTHS = [632, 636, 616, 616]


def check():
    capacity = (
        int(math.pi * (58**2 - 24**2) * 10**12 / (160 * 155 * 12 * 1596 * 367))
        * 18
        * 177
        * sum(WIDTHS)
        / 10**9
    )
    assert math.isclose(capacity, 400.217355)
    with (HERE / "expanded.csv").open() as f:
        results = list(csv.DictReader(f))
    assert len(results) == 60
    summary = []
    matched = {}
    for mode in ["steady", "ramp", "step"]:
        rows = [r for r in results if r["scenario"] == mode]
        assert sorted((int(r["layer"]), int(r["j"])) for r in rows) == [
            (l, j) for l in range(4) for j in range(120, 125)
        ]
        for r in rows:
            l, j = int(r["layer"]), int(r["j"])
            assert int(r["mid"]) == [140, 141, 152, 255][l]
            assert (
                int(r["seed"]) == 4690000 + int(r["mid"])
                and int(r["width"]) == WIDTHS[l]
            )
            assert math.isclose(
                float(r["power_pct"]),
                dict(steady=0, ramp=3 * (j - 119) / 5, step=2)[mode],
            )
            assert -10 <= float(r["offset_nm"]) <= 10
            assert matched.setdefault((l, j), r["offset_nm"]) == r["offset_nm"]
            assert int(r["packets"]) == 9 and int(r["wrong"]) == int(r["clips"]) == 0
            assert (
                int(r["slips"]) >= 0
                and 0 <= int(r["stale"]) <= 9
                and 0 <= int(r["refreshed"]) <= 9
            )
            assert r["retry"] in ("0", "1") and r["update"] in ("0", "1")
            assert int(r["retry"]) or int(r["refreshed"]) == 9
            if j == 120:
                assert int(r["refreshed"]) >= int(r["stale"])
        summary.append(
            dict(
                scenario=mode,
                **{
                    k: sum(int(r[k]) for r in rows)
                    for k in [
                        "packets",
                        "stale",
                        "refreshed",
                        "retry",
                        "update",
                        "wrong",
                        "clips",
                        "slips",
                    ]
                },
            )
        )
    with (HERE / "expanded_summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=summary[0])
        w.writeheader()
        w.writerows(summary)
    print("Passed 60 comparison rows, matched offsets and 400.217355 GB geometry.")


if __name__ == "__main__":
    check()
