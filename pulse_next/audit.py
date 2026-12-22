"""Check exact matches, matching seeds, the spacing rule and the short-test geometry."""

from collections import defaultdict
from pathlib import Path
import csv
import math
import sys

HERE = Path(__file__).resolve().parent
SETTINGS = dict(
    base=(0.70, 1.18),
    pale=(0.55, 1.18),
    strong=(0.85, 1.18),
    even=(0.70, 1.00),
    steep=(0.70, 1.35),
    space=(0.70, 1.18),
    boost=(0.70, 1.18),
    trim=(0.70, 1.18),
)
MIDS = [140, 141, 152, 255]
WIDTHS = [632, 636, 616, 616]


def load(name):
    with (HERE / (name + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def lin(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    k = next(i for i in range(1, len(xs)) if x <= xs[i])
    return ys[k - 1] + (ys[k] - ys[k - 1]) * (x - xs[k - 1]) / (xs[k] - xs[k - 1])


def equalized():
    out = [0.0] * 7
    for row in load("screen"):
        if row["style"] != "base" or int(row["strip"]):
            continue
        for i in (0, 8):
            m = [float(x) for x in row["mean"].split()][i : i + 8]
            s = [float(x) for x in row["sd"].split()][i : i + 8]
            gaps = [s[k - 1] + s[k] for k in range(1, 8)]
            old = [(v / 7) ** 1.18 for v in range(8)]
            for j in range(7):
                pos = m[0] + (m[-1] - m[0]) * sum(gaps[: j + 1]) / sum(gaps)
                out[j] += lin(pos, m, old) / 8
    return [round(v, 3) for v in out]


def summarize():
    stages = ["screen", "widen", "confirm"]
    best = {}
    baseline = {}
    for stage in stages:
        options = list(SETTINGS)[:5] if stage == "screen" else list(SETTINGS)[5:]
        factors = [1.25]
        n = 2
        seed = 5910000
        if stage == "confirm":
            factors = [1.25, 1.10]
            options = ["base", max(best, key=best.get)]
            n = 3
            seed = 5920000
        seen = set()
        trials = defaultdict(list)
        for row in load(stage):
            layer = int(row["layer"])
            j = int(row["strip"])
            name = row["style"]
            factor = float(row["factor"])
            assert (layer, j, name, factor) not in seen
            seen.add((layer, j, name, factor))
            assert (
                0 <= j < n and 0 <= layer <= 3 and name in options and factor in factors
            )
            assert (
                int(row["seed"]) == seed + MIDS[layer]
                and int(row["mid"]) == MIDS[layer]
                and int(row["width"]) == WIDTHS[layer]
            )
            assert (float(row["cap"]), float(row["gamma"])) == SETTINGS[name]
            assert int(row["offset_nm"]) == 25 and row["drift_nm"] == "moving"
            assert (
                int(row["clips"]) == int(row["wrong"]) == 0 and int(row["slips"]) >= 0
            )
            assert len(row["mask"]) == 9 and set(row["mask"]) <= {"0", "1"}
            assert 0 <= int(row["first"]) <= int(row["exact"]) == row["mask"].count("1")
            assert math.isfinite(float(row["score"])) and float(row["score"]) <= 1
            for key in ["power", "mean", "sd"]:
                a = [float(x) for x in row[key].split()]
                assert len(a) == 16 and all(map(math.isfinite, a))
                if key == "sd":
                    assert min(a) > 0
                else:
                    assert all(a[k] < a[k + 1] for k in range(15) if k != 7)
                    if key == "power":
                        assert a[0] == a[8] == 0.0
            trials[name, factor].append(row)
        assert len(seen) == 4 * n * len(factors) * len(options)

        def key(row):
            return row["seed"], row["strip"], row["factor"]

        for (name, factor), group in trials.items():
            if name == "base":
                baseline.update({key(r): r for r in group})
            gained = lost = 0
            for r in group:
                base = baseline[key(r)]
                if name in ("trim", "boost"):
                    assert r["power"] == base["power"]
                for a, b in zip(base["mask"], r["mask"], strict=True):
                    gained += int(a < b)
                    lost += int(a > b)
            total = sum(int(r["exact"]) for r in group)
            assert (
                total
                == sum(int(baseline[key(r)]["exact"]) for r in group) + gained - lost
            )
            by_layer = [
                sum(int(r["exact"]) for r in group if int(r["layer"]) == i)
                for i in range(4)
            ]
            score = sum(float(r["score"]) for r in group)
            slips = sum(int(r["slips"]) for r in group if int(r["strip"]) == 0)
            if stage != "confirm" and name != "base":
                best[name] = (total, score)
            yield [
                stage,
                name,
                factor,
                len(group) * 9,
                *by_layer,
                total,
                sum(a * b for a, b in zip(by_layer, WIDTHS)),
                f"{score / len(group):.6f}",
                slips,
                gained,
                lost,
            ]


def main():
    assert equalized() == [0.111, 0.239, 0.376, 0.522, 0.675, 0.833, 1.0]
    assert (
        math.floor(math.pi * (58**2 - 24**2) * 1e12 / (155 * 160 * 12 * 1596 * 367))
        * 18
        * 177
        * sum(WIDTHS)
        == 400217355000
    )
    records = [
        [
            "stage",
            "style",
            "jitter_factor",
            "packets",
            "layer_0",
            "layer_1",
            "layer_2",
            "layer_3",
            "exact",
            "matched_bytes",
            "bit_score",
            "timing_slips",
            "gained",
            "lost",
        ],
        *summarize(),
    ]
    if sys.argv[1:] == ["write"]:
        with (HERE / "summary.csv").open("w") as fp:
            csv.writer(fp).writerows(records)
    with (HERE / "summary.csv").open() as fp:
        assert list(csv.reader(fp)) == [list(map(str, line)) for line in records]
    print(
        "Checked",
        sum(r[3] for r in records[1:]),
        "packet comparisons, spacing derived from pilots, geometry and matched seeds.",
    )


if __name__ == "__main__":
    main()
