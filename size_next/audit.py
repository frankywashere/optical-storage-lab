"""Verify recorded packet counts. Compute geometric projections independently."""

from pathlib import Path
import math, csv

HERE = Path(__file__).resolve().parent
MODELS = (140, 141, 152, 255)
CUSTOM = (632, 636, 616, 616)


def read(name):
    with (HERE / (name + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def gb(widths, blocks):
    area = math.pi * (58**2 - 24**2) * 1e12
    strip_size = 12 * (1530 + 4 * 14 + 10) * 155 * 160
    count = math.floor(area / (strip_size * (7 + 120 * blocks)))
    return count * 118 * blocks * 9 * sum(widths) / 1e9


def audit():
    rows = []
    for test, opts, n, base in [
        ("screen", [(w,) * 4 for w in (624, 632, 640, 648)], 4, 3190000),
        ("fresh", [CUSTOM], 12, 3210000),
    ]:
        data = read(test)
        assert len(data) == len(opts) * 4
        for widths in opts:
            sample = []
            for layer, (m, w) in enumerate(zip(MODELS, widths, strict=True)):
                (r,) = [d for d in data if int(d["mid"]) == m and int(d["width"]) == w]
                assert int(r["layer"]) == layer and int(r["seed"]) == base + m
                for k, v in dict(
                    shift=25,
                    offset_nm=25,
                    pitch=155,
                    marker=14,
                    looks=64,
                    strips=n,
                    packets=9 * n,
                    wrong=0,
                    clips=0,
                    slips=0,
                    groups=-1,
                ).items():
                    assert int(r[k]) == v, (r, k, v)
                assert (
                    r["profile"] == "nominal"
                    and r["drift_nm"] == "moving"
                    and float(r["rule"]) == 0.7
                )
                assert abs(float(r["projected"]) - gb([w] * 4, 1)) < 1e-9
                losses = list(map(int, r["losses"].split()))
                assert len(losses) == 9 and min(losses) >= 0 and max(losses) <= n
                assert (
                    0
                    <= int(r["basic"])
                    <= int(r["final"])
                    == 9 * n - sum(losses)
                    <= 9 * n
                )
                offsets = list(map(int, r["estimated"].split()))
                assert len(offsets) == int(r["retried"]) <= n and all(
                    abs(o) <= 15 for o in offsets
                )
                sample.append(r)
            rows.append(
                dict(
                    test=test,
                    widths=" ".join(map(str, widths)),
                    layers=" ".join(r["final"] for r in sample),
                    packets=n * 9 * 4,
                    first=sum(int(r["basic"]) for r in sample),
                    recovered=sum(int(r["final"]) for r in sample),
                    exact_payload_bytes=sum(
                        int(r["width"]) * int(r["final"]) for r in sample
                    ),
                    attempted_120_GB=gb(widths, 1),
                    assumed_240_GB=gb(widths, 2),
                    assumed_360_GB=gb(widths, 3),
                )
            )
    with (HERE / "summary.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    status = [
        "Passed all checks. Calibration sharing and recovery packets are included only in the arithmetic."
    ]
    for b in (1, 2, 3):
        status.append(
            f"At {b * 120} strips per calibration, a projected 400 GB requires {400 / gb([1] * 4, b):.6f} mean payload bytes per packet."
        )
    print(*status, sep="\n")
    (HERE / "verification.txt").write_text("\n".join(status) + "\n")


if __name__ == "__main__":
    audit()
