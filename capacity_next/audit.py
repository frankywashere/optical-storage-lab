"""Recount payload, grouped repairs and selective reads from the saved long trial."""

from collections import Counter
from pathlib import Path
from math import pi, floor
import csv

OUT = Path(__file__).resolve().parent / "results"


def rows(file):
    with (OUT / file).open() as fp:
        return list(csv.DictReader(fp))


def cell(j, lane):
    # A different derivation of the physical-to-logical interleave.
    return (2 * lane + 6 * (j // 120) + j % 2) % 18, j // 2


def count(n, widths):
    area = pi * (58**2 - 24**2) * 1e12
    sets = floor(area / (155 * 160 * 12 * (1530 + 4 * 14 + 10) * (n + 7)))
    return sets, sets * (n * 59 // 60) * 9 * sum(widths)


def check():
    widths = (632, 636, 616, 616)
    sets, total = count(360, widths)
    assert sets == 50247 and total == 400217355000
    assert count(120, [616] * 4)[1] == 379959947136
    assert count(360, [616] * 4)[1] == 394454225088
    assert count(120, widths)[1] == 385511310000
    assert {cell(j, l) for j in range(360) for l in range(9)} == {
        (g, k) for g in range(18) for k in range(180)
    }
    all_bad = set()
    recovered = groups = first = found = 0
    print("Layer  First  Joint  Lost  Worst group  Recovered groups  Verified bytes")
    for layer, (mid, w) in enumerate(zip([140, 141, 152, 255], widths, strict=True)):
        seed = 2820000 + mid
        (a,) = rows(f"{seed}.csv")
        for key, val in dict(
            layer=layer,
            seed=seed,
            mid=mid,
            pitch=155,
            cols=1596,
            sets=sets,
            strips=360,
            width=w,
            packets=3240,
            wrong=0,
            clips=0,
            bytes_per_layer=sets * 3186 * w,
            offset_nm=25,
        ).items():
            assert int(a[key]) == val, (key, a[key], val)
        assert a["drift_nm"] == "moving"
        losses = [tuple(map(int, k.split("/"))) for k in a["erased"].split()]
        assert len(losses) == len(set(losses)) and all(
            0 <= j < 360 and 0 <= l < 9 for j, l in losses
        )
        by_group = Counter(cell(j, l)[0] for j, l in losses)
        assert [by_group[i] for i in range(18)] == list(map(int, a["losses"].split()))
        by_third = [1080 - sum(j // 120 == r for j, l in losses) for r in range(3)]
        assert by_third == list(map(int, a["by_region"].split()))
        assert (
            0
            <= int(a["first"])
            <= int(a["decoded"])
            == sum(by_third)
            == 3240 - len(losses)
        )
        good = sum(by_group[g] <= 3 for g in range(18))
        assert good == int(a["groups"]) and int(a["bytes_verified"]) == good * 177 * w
        recovered += good * 177 * w
        groups += good
        first += int(a["first"])
        found += int(a["decoded"])
        all_bad.update((layer, j, l) for j, l in losses)
        print(
            layer,
            a["first"],
            a["decoded"],
            len(losses),
            max(by_group.values(), default=0),
            good,
            good * 177 * w,
        )
    print(
        "Main run",
        first,
        "initial,",
        found,
        "of 12960 after retries,",
        groups,
        "of 72 groups,",
        recovered,
        "verified user bytes",
    )
    all_rows = rows("rereads.csv")
    fields = ("first", "nearest", "avg2", "avg3", "avg4", "either")
    left = {label: set() for label in fields}
    extra = 0
    keys = set()
    for a in all_rows:
        L, j = int(a["layer"]), int(a["strip"])
        assert (L, j) not in keys
        keys.add((L, j))

        def lost(k):
            return {(L, j, int(ch)) for ch in a[k] if ch != "-"}

        for k in fields:
            left[k].update(lost(k))
        assert lost("avg4") <= lost("avg3") <= lost("avg2") <= lost("first")
        assert lost("nearest") <= lost("first") and lost("either") == lost(
            "avg4"
        ) & lost("nearest")
        assert int(a["extra"]) == 1 + bool(lost("avg2")) + bool(lost("avg3"))
        extra += int(a["extra"])
    assert left["first"] == all_bad and keys == {(L, j) for L, j, _ in all_bad}
    print("Remaining losses", {k: len(v) for k, v in left.items()})
    print(
        "Affected strips", len(keys), "extra 64-pass reads", extra, "over 1440 strips"
    )
    print(
        "Max losses if grouped in the prior 3 x 120 layout (mask only)",
        max(Counter((L, j // 120, l) for L, j, l in all_bad).values(), default=0),
    )
    print("Projected bytes", total, "excess over 400 GB", total - 400 * 10**9)
    for reserve in (0, 0.001, 0.01):
        print(
            "Reserve",
            100 * reserve,
            "percent, complete sets",
            floor(sets * (1 - reserve)),
            "capacity GB",
            floor(sets * (1 - reserve)) * (total // sets) / 1e9,
        )
    assert (OUT / "reference.bin").stat().st_size == 67500
    print("Geometry, mapping, losses, repairs and extra-read counts verified.")


if __name__ == "__main__":
    check()
