"""Audit saved comparisons, counts and erased packet positions. No optics required."""

import csv, math
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent


def load(stage):
    with (HERE / f"{stage}.csv").open() as fp:
        return list(csv.DictReader(fp))


def check():
    output = []
    screen = {}
    for stage in ("screen", "fresh", "long"):
        results = load(stage)
        m = {"screen": 45, "fresh": 72, "long": 1080}[stage]
        assert len(results) == {"screen": 48, "fresh": 24, "long": 4}[stage]
        groups = defaultdict(list)
        for r in results:
            layer = int(r["layer"])
            assert int(r["mid"]) == [140, 141, 152, 255][layer]
            assert int(r["pitch"]) == [155, 155, 160, 160][layer]
            assert int(r["seed"]) == int(r["mid"]) + (
                3650000 if stage == "fresh" else 2010000
            )
            assert int(r["shift"]) == (-8 if stage == "fresh" else 5) * (-1) ** layer
            assert not int(r["wrong"])
            assert 0 <= float(r["fit_gain"]) <= 0.5 and abs(int(r["fit_shift"])) <= 14
            assert int(r["fit_sigma"]) in [0, 2, 4, 8]
            for key in ("raw", "corrected"):
                assert 0 <= int(r[key]) <= int(r["packets"]) == m
                if stage == "long":
                    missed = [int(k) for k in r[key + "_losses"].split()]
                    assert len(missed) == 9 and all(0 <= v <= 120 for v in missed)
                    assert sum(missed) == m - int(r[key])
                    assert sum(k <= 2 for k in missed) == int(r[key + "_groups"])
                    assert int(r[key + "_silent"]) == 0
            group = (float(r["gain"]), int(r["sigma"]), int(r["walk"]))
            groups[group].append(r)
            if stage == "screen":
                screen[(*group, layer)] = r
        for group, rows in groups.items():
            assert sorted(int(r["layer"]) for r in rows) == [0, 1, 2, 3]

            def total(key):
                return sum(int(r[key]) for r in rows)

            output.append(
                dict(
                    stage=stage,
                    gain=group[0],
                    sigma=group[1],
                    walk=group[2],
                    packets=total("packets"),
                    raw=total("raw"),
                    corrected=total("corrected"),
                    following="",
                    raw_groups=total("raw_groups") if stage == "long" else "",
                    corrected_groups=total("corrected_groups")
                    if stage == "long"
                    else "",
                )
            )
    follow = load("follow")
    assert len(follow) == 16
    for w in (0, 1, 2, 4):
        rows = [r for r in follow if int(r["walk"]) == w]
        assert sorted(int(r["layer"]) for r in rows) == [0, 1, 2, 3]
        for r in rows:
            before = screen[0.1, 0, w, int(r["layer"])]
            assert all(r[k] == before[k] for k in ("seed", "packets", "gain"))
            assert int(r["wrong"]) == 0 and 0 <= int(r["follow"]) <= 45
            assert list(map(int, r["actual"].split())) == [
                round(w * math.cos(2 * math.pi * i / 7)) for i in range(5)
            ]
            est = list(map(int, r["estimated"].split()))
            assert len(est) == 5 and all(-4 <= v <= 4 for v in est)
        row = next(
            r
            for r in output
            if r["stage"] == "screen"
            and r["gain"] == 0.1
            and r["sigma"] == 0
            and r["walk"] == w
        )
        row["following"] = sum(int(r["follow"]) for r in rows)
    with (HERE / "summary.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=output[0])
        w.writeheader()
        w.writerows(output)
    print(
        "Passed 92 rows. Four layers per condition. No accepted incorrect packet or group recorded."
    )


if __name__ == "__main__":
    check()
