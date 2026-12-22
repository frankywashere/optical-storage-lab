"""Independent decimal capacity, read-count and erasure arithmetic. Standard library only."""

from pathlib import Path
import sys, math, csv
from collections import Counter, defaultdict
from functools import lru_cache

OUT = Path(__file__).resolve().parent / "results"
BASE = (632, 636, 616, 616)
IDS = (140, 141, 152, 255)


def load(name):
    with (OUT / (name + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


@lru_cache(None)
def packing(p):
    strip = 1596 * p
    band = 12 * 160
    a = math.floor(math.pi * ((58e6) ** 2 - (24e6) ** 2) / (band * strip * 367))
    b = (
        sum(
            int(math.tau * r / strip)
            for r in range(24000000, 58000000 - band + 1, band)
        )
        // 367
    )
    assert a >= b
    return a, b, b * 99 // 100


def capacity(p, widths):
    unit = 18 * 177 * sum(widths)
    return [round(n * unit / 1e9, 6) for n in packing(p)]


def short():
    data = []
    for table, n in [
        ("compare", 36),
        ("controls", 16),
        ("band", 12),
        ("challenge", 28),
        ("edge", 24),
        ("holdout", 12),
        ("strongest", 4),
    ]:
        groups = defaultdict(list)
        r = load(table)
        assert len(r) == n
        for a in r:
            assert int(a["wrong"]) == 0
            tag = a.get("tag", a.get("scenario", a["pitch"]))
            groups[tag, a.get("mode", "")].append(a)
        for (name, mode), items in groups.items():
            items.sort(key=lambda a: int(a["layer"]))
            assert [int(r["layer"]) for r in items] == list(range(4))
            for attr in ("pitch", "slow", "scale", "drift"):
                assert len(set(r.get(attr) for r in items)) == 1
            p = int(items[0]["pitch"])
            widths = tuple(int(r["width"]) for r in items)
            area, bands, reserve = capacity(p, widths)
            correct = [int(r.get("good", r.get("correct"))) for r in items]
            for i, row in enumerate(items):
                assert int(row["seed"]) % 10000 == IDS[i]
                assert 0 <= correct[i] <= int(row.get("total", row.get("packets")))
                if table in ("band", "holdout", "strongest"):
                    assert int(row["rows"]) == 24
            total = sum(int(r.get("total", r.get("packets"))) for r in items)
            data.append(
                dict(
                    table=table,
                    case=name,
                    mode=mode,
                    pitch=p,
                    widths=" ".join(map(str, widths)),
                    area_GB=area,
                    circular_GB=bands,
                    reserve_GB=reserve,
                    scatter=items[0]["scale"],
                    read_duration=4 if table == "edge" else items[0]["slow"],
                    ramp=items[0].get("drift", 0),
                    packets=total,
                    correct=sum(correct),
                    by_layer=" ".join(map(str, correct)),
                    bytes_correct=sum(x * y for x, y in zip(widths, correct)),
                    complete=int(sum(correct) == total),
                )
            )
    assert len(load("grid")) == 52 and len(load("timing")) == 20
    assert all(
        math.isfinite(float(a[key]))
        for a in load("grid")
        for key in ("regular", "wide")
    )
    return data


def long_run():
    assert packing(145) == (53712, 53685, 53148)
    assert packing(155) == (50247, 50220, 49717)
    rows = load("endurance")
    totals = load("recovery")
    assert len(rows) == 1440 and len(totals) == 4
    masks = set()
    for L, r in enumerate(totals):
        chunk = rows[360 * L : 360 * (L + 1)]
        init = raw = slips = extra = 0
        bad = Counter()
        for j, a in enumerate(chunk):
            assert (
                int(a["layer"]) == L and int(a["j"]) == j and int(a["width"]) == BASE[L]
            )
            assert int(a["seed"]) == 8520000 + IDS[L]
            assert abs(float(a["drift"]) - (j + 1) / 18000) < 1e-10
            assert abs(int(a["estimated"])) <= 15
            lost = a["missing"].replace("-", "")
            assert len(lost) == len(set(lost)) and set(lost) <= set("012345678")
            assert len(lost) <= int(a["misses"]) <= int(a["first_gap"]) <= 9
            assert 0 <= int(a["extra"]) <= 2 and bool(int(a["extra"])) == bool(
                int(a["misses"])
            )
            if int(a["misses"]) or j < 2:
                masks.add((L, j))
            for lane in lost:
                bad[(int(lane) + 3 * (j // 120)) % 9, j % 2] += 1
            slips += int(a["slips"])
            extra += int(a["extra"])
            init += int(a["misses"])
            raw += int(a["first_gap"])
        good = 18 - sum(v > 3 for v in bad.values())
        for field, expected in dict(
            layer=L,
            width=BASE[L],
            before_extra=3240 - init,
            reads=extra,
            direct=3240 - sum(bad.values()),
            groups=good,
            verified=good * 177 * BASE[L],
            wrong=0,
            slips=slips,
        ).items():
            assert int(r[field]) == expected, (field, r, expected)
        print(
            "Layer",
            L,
            "packets missing after initial, fallback, rereads",
            raw,
            init,
            sum(bad.values()),
            "max per group",
            max(bad.values(), default=0),
            "groups",
            good,
            "extra scans x64",
            extra,
        )
    assert sum(int(r["verified"]) for r in totals) == 7965000
    assert (OUT / "file.bin").stat().st_size == 7965000
    after = load("recalibrate")
    assert (
        len(masks) == len(after)
        and {(int(a["layer"]), int(a["j"])) for a in after} == masks
    )
    for a in after:
        b = rows[360 * int(a["layer"]) + int(a["j"])]
        assert int(a["old_first"]) == 9 - int(b["misses"])
        assert int(a["old_good"]) == 9 - len(b["missing"].replace("-", ""))
        assert int(a["views"]) == 1 + int(b["extra"])
    print(
        "Offset check on original observations",
        len(after),
        "strips",
        *[
            sum(int(a[key]) for a in after)
            for key in ("old_first", "new_first", "old_good", "new_good")
        ],
    )
    final = {
        (int(a["layer"]), int(a["j"])): a["missing"]
        for a in rows
        if a["missing"] != "-"
    }
    checks = load("refine")
    assert len(checks) == len(final)
    assert {(int(a["layer"]), int(a["j"])): a["initial"] for a in checks} == final
    for a in checks:
        assert (
            set(a["after"].replace("-", "")) <= set(a["initial"])
            and int(a["wrong"]) == 0
        )
    print(
        "Supplemental rescue",
        sum(len(a["initial"]) - len(a["after"].replace("-", "")) for a in checks),
    )
    ref = load("reference")
    assert len(ref) == 12
    assert sum(int(a["old_good"]) for a in ref) == sum(
        int(a["correct"]) for a in load("edge") if a["tag"] == "joint"
    )
    print(
        "441 GB drift reference comparison",
        *[sum(int(a[key]) for a in ref) for key in ("old_good", "new_good")],
    )
    for key in (
        "before_extra",
        "direct",
        "groups",
        "verified",
        "reads",
        "slips",
        "pilot_slips",
    ):
        print(key, sum(int(a[key]) for a in totals))
    print("Projected GB, ideal annulus / circular / 1% reserve", *capacity(145, BASE))
    print(
        "Short comparisons, corrected timing, geometry and full region accounting passed."
    )


if __name__ == "__main__":
    data = short()
    if sys.argv[1:] == ["summary"]:
        with (OUT / "summary.csv").open("w") as fp:
            wr = csv.DictWriter(fp, fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    else:
        assert load("summary") == [
            {k: str(v) for k, v in item.items()} for item in data
        ]
        long_run()
