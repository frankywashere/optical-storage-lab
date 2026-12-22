"""A discrete packing sensitivity estimate, independent of the optical decoder."""

from pathlib import Path
from math import pi, floor
import csv
import sys

OUT = Path(__file__).resolve().parent / "results" / "rings.csv"


def table():
    lo, hi = 24_000_000, 58_000_000
    band = 160 * 12
    strip = 155 * 1596
    size = 18 * 177 * (632 + 636 + 616 + 616)
    bands = (hi - lo) // band
    available = [floor(2 * pi * (lo + i * band) / strip) for i in range(bands)]
    assert (bands, min(available), max(available)) == (17708, 609, 1473)
    assert sum(available) * band * strip <= pi * (hi * hi - lo * lo)
    yield [
        "allow_crossing",
        "extra_unused_strips_per_band",
        "reserve_per_1000",
        "bands",
        "whole_strips",
        "sets_per_layer",
        "user_bytes",
        "GB",
    ]
    for allow in (1, 0):
        for gap in (0, 1, 2, 4):
            kept = [k - gap for k in available]
            for reserve in (0, 1, 10):
                sets = sum(kept) // 367 if allow else sum(k // 367 for k in kept)
                sets = sets * (1000 - reserve) // 1000
                yield [
                    allow,
                    gap,
                    reserve,
                    bands,
                    sum(kept),
                    sets,
                    sets * size,
                    sets * size / 1e9,
                ]


if __name__ == "__main__":
    rows = list(table())
    assert [rows[i][-1] for i in [1, 4, 13]] == [400.0023, 399.61998, 323.371035]
    if sys.argv[1:] == ["check"]:
        with OUT.open() as f:
            assert list(csv.reader(f)) == [list(map(str, row)) for row in rows]
        print("24 circular packing estimates verified.")
    else:
        with OUT.open("w") as f:
            csv.writer(f).writerows(rows)
