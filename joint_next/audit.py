"""Independent, CSV-only checks, with no thermal table or experiment required."""

import csv, math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(filename):
    with (HERE / filename).open() as f:
        return list(csv.DictReader(f))


def gb(row):
    area = math.pi * (58**2 - 24**2) * 1e12
    groups = int(area / (160 * int(row["pitch"]) * 12 * 1620 * 127))
    return groups * 4 * 120 * 9 * int(row["user"]) / 1e9


def prior(row):
    return tuple(row[k] for k in ["mid", "seed", "profile", "pitch", "user"])


ref = {prior(r): r for r in load("../density_next/results/boundary.csv")}

for stage, n in [("boundary", 20), ("check", 8)]:
    rows = load(stage + ".csv")
    assert len(rows) == n and len(set(map(prior, rows))) == n
    for r in rows:
        assert r["wrong0"] == r["wrong1"] == r["clips"] == "0"
        assert math.isclose(float(r["gb"]), gb(r), rel_tol=1e-10)
        if stage == "boundary":
            old = ref[prior(r)]
            assert old["exact"] == r["baseline"] and old["files"] == r["packets"]
            assert abs(float(old["ber"]) - float(r["first_ber"])) < 1e-14
        assert int(r["joint"]) - int(r["baseline"]) == int(r["rescued"])
        counts = [
            int(r[k]) for k in ["baseline", "after1", "after2", "joint", "packets"]
        ]
        assert counts == sorted(counts)
        assert sum(map(int, r["failed_per_strip"].split())) == counts[-1] - counts[-2]
    for profile, pitch in sorted(set((r["profile"], r["pitch"]) for r in rows)):
        sub = [r for r in rows if (r["profile"], r["pitch"]) == (profile, pitch)]
        assert len({r["mid"] for r in sub}) == len(sub) == 4
        print(
            stage,
            profile,
            pitch,
            "baseline/+1/+2/+3/total",
            [
                sum(int(r[k]) for r in sub)
                for k in ["baseline", "after1", "after2", "joint", "packets"]
            ],
            "GB",
            round(gb(sub[0]), 4),
            "reserved GB",
            round(gb(sub[0]) * 118 / 120, 4),
        )
rows = load("protected.csv")
assert len(rows) == 8
for kind in ["baseline", "joint"]:
    sub = [r for r in rows if r["reader"] == kind]
    assert len(sub) == 4 and {int(r["layer"]) for r in sub} == {0, 1, 2, 3}
    for r in sub:
        assert r["wrong"] == r["silent"] == r["clips"] == "0"
        assert int(r["packets"]) == 120 * 9
        assert math.isclose(float(r["protected_gb"]), gb(r) * 118 / 120, rel_tol=1e-10)
        missing = [tuple(map(int, v.split("/"))) for v in r["erased"].split()]
        for lane, pos in missing:
            assert 0 <= lane < 9 and 0 <= pos < 120
        assert len(missing) == len(set(missing)) == int(r["missing"])
        lost = [sum(a == lane for a, b in missing) for lane in range(9)]
        assert max(lost) == int(r["max_in_lane"])
        groups = sum(u <= 2 for u in lost)
        assert groups == int(r["ok_lanes"])
        assert groups * 118 * 596 == int(r["correct_group_bytes"])
    print(
        kind,
        "direct",
        sum(int(r["packets"]) - int(r["missing"]) for r in sub),
        "groups",
        sum(int(r["ok_lanes"]) for r in sub),
        "group bytes",
        sum(int(r["correct_group_bytes"]) for r in sub),
    )
for mid in {r["mid"] for r in rows}:
    a, b = [r for r in rows if r["mid"] == mid]
    assert a["seed"] == b["seed"]
    assert set(b["erased"].split()) <= set(a["erased"].split())
print("All checks passed.")
