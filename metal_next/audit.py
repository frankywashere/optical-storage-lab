"""Check saved observations without importing Metal or loading GPU routines."""

from pathlib import Path
import csv, sys
from statistics import median

HERE = Path(__file__).resolve().parent
AREA = HERE.parent / "region_next"
sys.path.insert(0, str(HERE.parent))
from region_next.audit import expected, position


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def score():
    data = read("measurements.csv")
    assert len(data) == 15
    for n in (9, 72, 288):
        rows = [r for r in data if int(r["packets"]) == n]
        assert [int(r["repeat"]) for r in rows] == list(range(1, 6))
        for r in rows:
            assert r["device"] == "Apple M5"
            assert (
                float(r["gpu_s"]) > 0
                and float(r["cpu_s"]) > 0
                and float(r["kernel_s"]) >= 0
            )
            assert float(r["rms"]) < 0.00001 and float(r["max_abs"]) < 0.0001
            assert int(r["disagree"]) == 0
        c, g = [median(float(r[k]) for r in rows) * 1000 for k in ["cpu_s", "gpu_s"]]
        print(
            n,
            "packets, ms",
            c,
            g,
            "speedup",
            c / g,
            "different signs",
            max(int(x["sign_errors"]) for x in rows),
        )
    rows = read("packets.csv")
    assert len(rows) == len(set(r["strip"] for r in rows)) == 32
    _, truth = expected(2, 18)
    timing = read("timings.csv")
    assert len(timing) == 4
    seconds = []
    for variant in ["baseline", "tile"]:
        data = (HERE / (variant + ".bin")).read_bytes()
        assert len(data) == 288 * 692
        count = 0
        for s, r in enumerate(rows):
            j = int(r["strip"])
            assert 0 <= j < 360
            gaps = ""
            for i in range(9):
                a, b = position(j, i, 18)
                t = (s * 9 + i) * 692
                x = data[t : t + 692]
                if x == bytes(692):
                    gaps += str(i)
                else:
                    assert x == (2000000 + 9 * j + i).to_bytes(4, "big") + truth[a][b]
                    count += 1
            assert r[variant + "_gaps"] == (gaps or "-")
        trials = [r for r in timing if r["version"] == variant]
        assert len(trials) == 2 and all(int(r["accepted"]) == count for r in trials)
        seconds.append(median(float(r["seconds"]) for r in trials))
        print(variant, count, "packets, seconds", seconds[-1])
    print("Loop speedup", seconds[0] / seconds[1])


def layer():
    src, truth = expected(0, 18)
    schedule = read("layer.csv")
    assert [int(r["start"]) for r in schedule] == list(range(0, 360, 32))
    assert sum(int(r["count"]) for r in schedule) == 360
    keep = set()
    gains = read("repair.csv")
    for name, step in [("initial", gains[0]), ("assisted", gains[-1])]:
        data = (HERE / (name + ".bin")).read_bytes()
        assert len(data) == 3240 * 689
        hits = set()
        losses = [180] * 18
        for q in range(3240):
            a, b = position(q // 9, q % 9, 18)
            x = data[q * 689 : q * 689 + 689]
            if x != bytes(689):
                assert x == b"\1" + truth[a][b]
                hits.add(q)
                losses[a] -= 1
        assert keep <= hits
        keep = hits
        assert sum(losses) == int(step["gaps"]) and max(losses) == int(step["hardest"])
        if name == "initial":
            for r in schedule:
                start = int(r["start"])
                assert sum(
                    q in hits for q in range(9 * start, 9 * (start + int(r["count"])))
                ) == int(r["accepted"])
    assert max(losses) <= 3
    data = (HERE / "recovered.bin").read_bytes()
    assert data == b"".join(b"".join(row) for row in src)
    assert len(data) == int(read("total.csv")[0]["decoded"])
    print("Layer zero, all 18 groups and", len(data), "bytes verified")


if __name__ == "__main__":
    score()
    layer()
