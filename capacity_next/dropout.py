"""Check the packet budget after a consecutive run of unreadable data strips."""

from audit import cell, rows, OUT
from collections import Counter
import csv
import sys


def can_recover(layout, mask):
    if layout == "original":
        losses = Counter((j // 120, lane) for j, lane in mask)
        return max(losses.values(), default=0) <= 2
    losses = Counter(cell(j, lane)[0] for j, lane in mask)
    return max(losses.values(), default=0) <= 3


def simulate():
    masks = [set() for _ in range(4)]
    extra = [set() for _ in range(4)]
    for row in rows("rereads.csv"):
        L, j = int(row["layer"]), int(row["strip"])
        for target, field in ((masks, "first"), (extra, "avg4")):
            target[L].update((j, int(i)) for i in row[field] if i != "-")
    single = [layer.copy() for layer in masks]
    over = {k for k, v in Counter(cell(j, i)[0] for j, i in masks[0]).items() if v > 3}
    first = min(j for j, i in masks[0] if cell(j, i)[0] in over)
    (a,) = [
        a
        for a in rows("rereads.csv")
        if int(a["layer"]) == 0 and int(a["strip"]) == first
    ]
    assert a["avg2"] == "-"
    single[0] = {pair for pair in single[0] if pair[0] != first}
    for name, layout, lost in [
        ("earlier groups on current mask", "original", masks),
        ("360 strips", "pooled", masks),
        ("360 strips plus first repair scan", "pooled", single),
        ("360 strips plus targeted scans", "pooled", extra),
    ]:
        all_good = [can_recover(layout, s) for s in lost]
        for length in range(8):
            locations = 361 - length if length else 1
            clean = []
            for L in range(4):
                passed = 0
                if all(ok for i, ok in enumerate(all_good) if i != L):
                    for j in range(locations):
                        obscured = {
                            (k, p) for k in range(j, j + length) for p in range(9)
                        }
                        passed += can_recover(layout, lost[L] | obscured)
                clean.append(passed)
            yield [name, length, locations * 4, sum(clean), *clean]


if __name__ == "__main__":
    path = OUT / "dropout.csv"
    table = [
        [
            "layout",
            "extra_strips_lost",
            "positions",
            "all_recovered",
            "layer0",
            "layer1",
            "layer2",
            "layer3",
        ],
        *simulate(),
    ]
    if sys.argv[1:] == ["check"]:
        with path.open() as fp:
            assert list(csv.reader(fp)) == [list(map(str, line)) for line in table]
        print("All 32 burst-loss rows match the saved erasure patterns.")
    else:
        with path.open("w") as fp:
            csv.writer(fp).writerows(table)
