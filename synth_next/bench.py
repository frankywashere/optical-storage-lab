"""Alternating, warmed paired acquisition timings. Compare before rounding the averages."""

from pathlib import Path
from time import perf_counter
import csv
import hashlib
import sys
from sensor import Sensor, Baseline, np
import area_rx

HERE = Path(__file__).resolve().parent


def digest(z):
    return hashlib.sha256(z.tobytes(order="C")).hexdigest()


def make(L, slow=1):
    original = area_rx.folder
    area_rx.folder = lambda *_: HERE / "fixtures" / f"l{L}"
    try:
        return Baseline("full", 3, L, slow), Sensor("full", 3, L, slow)
    finally:
        area_rx.folder = original


def compare(L, levels=(64, 144), slow=1):
    sensors = make(L, slow)
    index = 59 * L
    prev = 0
    for i, n in enumerate(levels):
        r = dict(
            layer=L,
            index=index,
            old=prev,
            total=n,
            order="reference" if (i + L) % 2 == 0 else "fast",
        )
        vals = {}
        for j in (0, 1) if r["order"] == "reference" else (1, 0):
            t = perf_counter()
            vals[j] = sensors[j].read(index, n)
            r[["reference_s", "fast_s"][j]] = perf_counter() - t
        a, b = sensors
        assert np.array_equal(vals[0], vals[1]) and digest(vals[0]) == digest(vals[1])
        z = a.sums[index][1]
        assert np.array_equal(z, b.sums[index][1]) and digest(z) == digest(
            b.sums[index][1]
        )
        assert a.slips == b.slips
        r.update(
            slips=a.slips,
            view_sha256=digest(np.load(a.base / f"view{index}.npy")),
            sum_sha256=digest(z),
            average_sha256=digest(vals[0]),
        )
        yield r
        prev = n


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["save"])
    list(compare(0, (2, 4)))
    list(compare(1, (2, 4), 16))
    rows = []
    for L in range(4):
        for r in compare(L):
            rows.append(r)
            print(L, r["total"], r["reference_s"], r["fast_s"], r["slips"], flush=True)
    if sys.argv[1:]:
        with (HERE / "benchmark.csv").open("w") as fp:
            w = csv.DictWriter(fp, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    print(sum(r["reference_s"] for r in rows) / sum(r["fast_s"] for r in rows))
