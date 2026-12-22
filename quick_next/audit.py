"""Recount timed strip runs and numerical kernel comparisons, standard library only."""

import csv
from pathlib import Path
from statistics import median
import sys
from math import isfinite

HERE = Path(__file__).resolve().parent


def read(stem):
    with (HERE / (stem + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def summarize():
    rows = read("benchmark")
    assert len(rows) == 160 and {r["tag"] for r in rows} == {"lean", "verify"}
    for tag in ("lean", "verify", "combined"):
        group = [r for r in rows if tag == "combined" or r["tag"] == tag]
        assert len(group) == (160 if tag == "combined" else 80)
        assert {(int(r["layer"]), int(r["j"])) for r in group} == {
            (i, j) for i in range(4) for j in range(20)
        }
        result = dict(tag=tag, strips=len(group))
        for op in ("fft", "quick"):
            times = [float(r[op + "_s"]) for r in group]
            assert all(isfinite(t) and t > 0 for t in times)
            assert all(
                len(r[op + "_mask"]) == 9
                and not set(r[op + "_mask"]) - set("01")
                and 0 <= int(r[op + "_rounds"]) <= 32
                and -15 <= int(r[op + "_shift"]) <= 15
                for r in group
            )
            result[op + "_s"] = f"{sum(times):.6f}"
            result[op + "_median_ms"] = f"{1000 * median(times):.3f}"
            result[op + "_packets"] = sum(r[op + "_mask"].count("1") for r in group)
            result[op + "_failed_groups"] = sum(
                sum(
                    r[op + "_mask"].count("0")
                    for r in group
                    if int(r["layer"]) == L and r["tag"] == t
                )
                > 3
                for L in range(4)
                for t in ("lean", "verify")
            )
        result["speedup"] = f"{float(result['fft_s']) / float(result['quick_s']):.3f}"
        for k in ("mask", "shift", "rounds"):
            result["different_" + k] = sum(
                r["fft_" + k] != r["quick_" + k] for r in group
            )
        yield result


def main():
    now = list(summarize())
    if sys.argv[1:] == ["write"]:
        with (HERE / "summary.csv").open("w") as fp:
            wr = csv.DictWriter(fp, fieldnames=now[0])
            wr.writeheader()
            wr.writerows(now)
    assert read("summary") == [{k: str(v) for k, v in row.items()} for row in now]
    numbers = read("numerics")
    assert [int(x["n"]) for x in numbers] == [
        1000001,
        6 * 12 * 1596 * 8,
        6 * 12 * 1596 * 8,
        6 * 9 * 6120,
    ]
    assert all(
        0 <= float(r["max_abs"]) < (1.0e-10 if i == 0 else 1.0e-8)
        for i, r in enumerate(numbers)
    )
    print(
        "Verified counts, masks, error tolerances and timings for",
        now[-1]["strips"],
        "matched strips.",
    )


if __name__ == "__main__":
    main()
