"""Account for the CPU and scan times separately. Use the alternating comparison for speedup."""

from check_replay import HERE, DEST, read
import csv
import sys
import math


def main():
    measurements = read(HERE / "fast/benchmark.csv")
    assert len(measurements) == len({r["strip"] for r in measurements}) == 32
    for r in measurements:
        for k in ["ref", "fast"]:
            assert 0 <= int(r["prior"]) <= int(r[k + "_packets"]) <= 9
            assert float(r[k + "_s"]) > 0

    def total(k):
        return sum(float(r[k]) for r in measurements)

    print(
        "Paired first software repair, 32 strips, counts before and after",
        total("prior"),
        total("ref_packets"),
        total("fast_packets"),
    )
    print(
        "Baseline and compiled, seconds and speedup",
        total("ref_s"),
        total("fast_s"),
        total("ref_s") / total("fast_s"),
    )
    rows = []
    for name, log in [
        ("first", DEST / "replay.txt"),
        ("repeat", DEST / "repeat.txt"),
        ("compiled", HERE / "fast/replay.txt"),
    ]:
        lines = log.read_text().splitlines()
        assert lines[-1].startswith("decoded 8729640 in seconds ")
        seconds = float(lines[-1].split()[-1])
        assert math.isfinite(seconds) and seconds > 0
        assert {
            int(x.split()[2]) for x in lines if x.startswith("replayed range5 ")
        } == set(range(4))
        rows.append(
            dict(
                trial=name,
                seconds=round(seconds, 4),
                bytes=8729640,
                decimal_kB_s=round(8729.64 / seconds, 3),
                linear_days=round(54436 * seconds / 86400, 3),
            )
        )
    p = HERE / "fast/timing.csv"
    if sys.argv[1:] == ["build"]:
        with p.open("w") as fp:
            w = csv.DictWriter(fp, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    assert read(p) == [{k: str(v) for k, v in r.items()} for r in rows]
    print(p.read_text())


if __name__ == "__main__":
    main()
