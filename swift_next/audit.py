"""Audit the timing study from source signatures and packet-level gaps."""

from pathlib import Path
import csv, sys, hashlib
from math import floor, pi

HERE = Path(__file__).resolve().parent
LAYERS = (140, 141, 152, 255)
WIDTHS = (688, 676, 688, 688)
MAIN = [(32, 64), (8, 64), (32, 8)]


def read(path):
    with (HERE / path).open() as fp:
        return list(csv.DictReader(fp))


def verify():
    signatures = {}
    data = {}
    rows = read("trials.csv")
    assert len(rows) == 4 * len(MAIN)
    for r in rows:
        case = (int(r["slow"]), int(r["looks"]))
        assert case in MAIN
        L = int(r["layer"])
        assert 0 <= L < 4 and L not in data.setdefault(case, {})
        w = WIDTHS[L]
        for col, val in dict(
            mid=LAYERS[L],
            width=w,
            pitch=143,
            noise=1,
            drift=0.02,
            rows=24,
            seed=11130000 + LAYERS[L],
            speed=3.845 / case[0],
            packets=36,
            wrong=0,
        ).items():
            assert float(r[col]) == val, (col, r[col], val)
        sig = r["written"]
        assert len(bytes.fromhex(sig)) == 32 and signatures.setdefault(L, sig) == sig
        file = HERE.parent / "robust_next" / "results" / "edge" / f"file{L}.bin"
        ref = file.read_bytes()
        assert len(ref) == 177 * w
        blob = b"".join(
            (L * 1000000 + j).to_bytes(4, "big") + ref[w * j : w * j + w]
            for j in range(36)
        )
        assert hashlib.sha256(blob).hexdigest() == r["source"]
        gaps = list(map(int, r["lost"].split()))
        assert sorted(set(gaps)) == gaps and set(gaps) <= set(range(36))
        good = set(range(36)) - set(gaps)
        assert int(r["user_bytes"]) == w * len(good)
        assert len(good) == int(r["correct"])
        assert int(r["slips"]) >= 0
        data[case][L] = (good, int(r["slips"]))
    assert len(set(signatures.values())) == 4
    return data


def summarize():
    data = verify()
    width = 160 * 12
    length = 1596 * 143
    bands = 34_000_000 // width
    sets = (
        sum(floor(2 * pi * (24_000_000 + i * width) / length) for i in range(bands))
        // 367
    )
    assert sets == 54436 and sets * 177 * 18 * sum(WIDTHS) == 475206683040
    assert 36 * sum(WIDTHS) == 98640
    for s, n in sorted(data, key=lambda z: -z[0] * z[1]):
        result = data[s, n]
        hits = {(l, i) for l in range(4) for i in result[l][0]}
        if (s, n) == (32, 64):
            ref = hits
        core = length * 1e-9 * 12 * n * s / 3.845
        fixture = 4 * (9 * 2 * core + 2 * length * 1e-9 * 12 * 32 / 3.845)
        layout = sets * 360 * 4 * core
        yield dict(
            slow=s,
            passes=n,
            read_m_s=3.845 / s,
            relative_scan_rate=2048 / (s * n),
            layer0=len(result[0][0]),
            layer1=len(result[1][0]),
            layer2=len(result[2][0]),
            layer3=len(result[3][0]),
            recovered=len(hits),
            of=144,
            exact_bytes=sum(WIDTHS[l] for l, i in hits),
            lost_from_reference=len(ref - hits),
            new_vs_reference=len(hits - ref),
            union_with_reference=len(hits | ref),
            timing_slips=sum(result[l][1] for l in range(4)),
            sample_serial_core_seconds=round(core * 16, 6),
            sample_serial_all_seconds=round(fixture, 6),
            full_disc_serial_core_days=round(layout / 86400, 6),
        )


if __name__ == "__main__":
    rows = list(summarize())
    if sys.argv[1:] == ["build"]:
        with (HERE / "summary.csv").open("w") as fp:
            wr = csv.DictWriter(fp, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    assert read("summary.csv") == [{k: str(v) for k, v in r.items()} for r in rows]
    print(
        "Verified 12 layer trials, optical mask identities, file prefix signatures, gap totals, scan times and geometry."
    )
