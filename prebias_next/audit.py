"""Independent checks of the proposed packet budget, stage counts and input pairing."""

import csv, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


TRIALS = {
    "sweep": {"nine": ("gain", 0.09), "sixteen": ("gain", 0.16)},
    "follow": {"faint": ("cap", 0.53), "small": ("gain", 0.035)},
    "reverse": {"reverse": ("gain", -0.025)},
}
WIDTHS = [684, 684, 676, 676]


def check_common(row):
    L = int(row["layer"])
    assert int(row["seed"]) == 8820000 + [140, 141, 152, 255][L]
    assert int(row["width"]) == WIDTHS[L]
    assert int(row["packets"]) == 36 and int(row["wrong"]) == 0
    assert 0 <= int(row["correct"]) <= 36 and int(row["slips"]) >= 0


def counts(tag, rows):
    assert [int(r["layer"]) for r in rows] == list(range(4))
    n = [int(r["correct"]) for r in rows]
    first = sum(int(r["basic" if tag == "original" else "first"]) for r in rows)
    return [
        tag,
        *n,
        first,
        sum(n),
        sum(v * w for v, w in zip(n, WIDTHS)),
        sum(int(r["slips"]) for r in rows),
    ]


def summary():
    control = read(HERE.parent / "aperture_next" / "results" / "strongest.csv")
    for r in control:
        check_common(r)
        assert (
            int(r["pitch"]),
            float(r["scale"]),
            int(r["slow"]),
            float(r["drift"]),
            int(r["rows"]),
        ) == (148, 1.25, 4, 0, 24)
    yield counts("original", control)
    for stage, choices in TRIALS.items():
        rows = read(HERE / (stage + ".csv"))
        assert len(rows) == 4 * len(choices)
        for name, (kind, val) in choices.items():
            sub = [r for r in rows if r["setting"] == name]
            for r in sub:
                check_common(r)
                assert r["kind"] == kind and float(r["amount"]) == val
                assert len(r["mask"]) == 36 and set(r["mask"]) <= {"0", "1"}
                assert 0 <= int(r["first"]) <= int(r["correct"]) == r["mask"].count("1")
            yield counts(name, sub)


def main():
    sets = (
        sum(
            math.floor(math.tau * r / (148 * 1596))
            for r in range(24_000_000, 58_000_000 - 1920 + 1, 1920)
        )
        // 367
    )
    gb = sets * sum(WIDTHS) * 18 * 177 / 1e9
    assert round(gb, 2) == 455.79
    rows = [
        [
            "command",
            "layer0",
            "layer1",
            "layer2",
            "layer3",
            "before_expanded",
            "correct",
            "matched_user_bytes",
            "slips",
        ],
        *summary(),
    ]
    if sys.argv[1:] == ["write"]:
        with (HERE / "summary.csv").open("w") as fp:
            csv.writer(fp).writerows(rows)
    with (HERE / "summary.csv").open() as fp:
        assert list(csv.reader(fp)) == [list(map(str, r)) for r in rows]
    print(
        "Checked",
        len(rows) - 1,
        "settings at",
        gb,
        "GB, 144 packets each, including reused control.",
    )


if __name__ == "__main__":
    main()
