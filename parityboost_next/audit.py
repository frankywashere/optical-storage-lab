"""Compare matched decoder counts, missing packet locations and layer totals."""

from pathlib import Path
import csv, sys

HERE = Path(__file__).resolve().parent
methods = {
    "baseline": 0,
    "min": 20,
    "sum": 20,
    "high": 20,
    "low": 20,
    "long": 45,
    "soft": 20,
    "flat": 24,
    "full": 24,
    "large": 24,
    "mild": 32,
    "trial": 32,
}


def read(p):
    with p.open() as fp:
        return list(csv.DictReader(fp))


def stats():
    old = read(HERE.parent / "aperture_next/results/strongest.csv")
    base = read(HERE / "baseline.csv")
    found = set()
    for name, n in methods.items():
        rows = read(HERE / f"{name}.csv")
        assert len(rows) == 16
        good = set()
        for idx, (r, z) in enumerate(zip(rows, base, strict=True)):
            L, j = divmod(idx, 4)
            assert [int(r[f]) for f in ("layer", "strip", "shift")] == [
                L,
                j,
                int(z["shift"]),
            ]
            assert abs(int(z["shift"])) <= 15 and int(z["basic"]) == 0
            assert int(z["width"]) == [684, 684, 676, 676][L]
            miss = r["miss"].replace("-", "")
            assert miss == "".join(sorted(set(miss))) and set(miss) <= set("012345678")
            count = 9 - len(miss)
            if n:
                assert (
                    r["method"] == name
                    and int(r["wrong"]) == 0
                    and int(r["correct"]) == count
                )
                hist = list(map(int, r["history"].split()))
                assert sorted(hist) == hist and min(hist) >= 0 and hist[-1] == count
                assert 1 <= len(hist) <= n + 1 and (len(hist) == n + 1 or count == 9)
            else:
                assert int(r["base"]) == count
            good.update((L, j, i) for i in range(9) if str(i) not in miss)
        if not n:
            assert len(good) == 27
            original = good
            for L in range(4):
                assert int(old[L]["correct"]) == sum(z[0] == L for z in good)
                assert (
                    int(old[L]["packets"]) == 36
                    and int(old[L]["wrong"]) == 0
                    and int(old[L]["slips"]) == 0
                )
        found.update(good)
        yield [
            name,
            *[sum(z[0] == L for z in good) for L in range(4)],
            len(good),
            sum([684, 684, 676, 676][z[0]] for z in good),
            len(good - original),
            len(original - good),
        ]
    yield [
        "union",
        *[sum(z[0] == L for z in found) for L in range(4)],
        len(found),
        sum([684, 684, 676, 676][z[0]] for z in found),
        len(found - original),
        len(original - found),
    ]


if __name__ == "__main__":
    output = [
        [
            "method",
            "L0",
            "L1",
            "L2",
            "L3",
            "packets",
            "user_bytes",
            "extra_vs_baseline",
            "lost_vs_baseline",
        ],
        *stats(),
    ]
    if sys.argv[1:] == ["save"]:
        with (HERE / "summary.csv").open("w") as fp:
            csv.writer(fp).writerows(output)
    with (HERE / "summary.csv").open() as fp:
        assert list(csv.reader(fp)) == [list(map(str, r)) for r in output]
    print("Matched 144 packet locations for the baseline and 11 decoder variants.")
