"""Check optical sweep counts, matched-seed tests and geometry with the standard library."""

from collections import defaultdict
from pathlib import Path
from math import floor, pi
import csv, sys

HERE = Path(__file__).resolve().parent
TOTAL = 108
LAYERS = [140, 141, 152, 255]
WIDTH = [632, 636, 616, 616]
COARSE = {("usual", p) for p in (124, 140, 150, 155)} | {
    ("combined", 155),
    ("combined", 150),
}
EXTRA = {("usual", p) for p in (150, 152, 153, 154)} | {("combined", 155)}


def read(name):
    with (HERE / name).open() as fp:
        return list(csv.DictReader(fp))


def gaps(label):
    assert label == "-" or all(a in "012345678" for a in label)
    assert label != "" and sorted(set(label)) == list(label)
    return set(label) - {"-"}


def geometry(nm):
    w = 160 * 12
    length = nm * 1596
    area = pi * (58**2 - 24**2) * 10**12
    capacity = 177 * 18 * sum(WIDTH)
    ideal = floor(area / (w * length * 367))
    bands = (58_000_000 - 24_000_000) // w
    actual = (
        sum(floor(2 * pi * (24_000_000 + j * w) / length) for j in range(bands)) // 367
    )
    assert actual <= ideal
    return [round(x * capacity / 1e9, 9) for x in [ideal, actual, actual * 99 // 100]]


def load(name, conditions):
    rec = defaultdict(dict)
    for row in read(name):
        l = int(row["layer"])
        j = int(row["strip"])
        assert l in range(4) and j in range(3)
        assert LAYERS[l] == int(row["mid"]) and WIDTH[l] == int(row["width"])
        assert int(row["seed"]) == 4780000 + LAYERS[l]
        trial = rec[(row["noise"], int(row["pitch"]))]
        assert (l, j) not in trial
        trial[l, j] = row
    assert set(rec) == conditions
    assert all(len(v) == 12 for v in rec.values())
    return rec


def summary():
    sweep = load("sweep.csv", COARSE)
    repeat = load("repeat.csv", EXTRA)
    displacements = {}
    for (noise, pitch), trial in sweep.items():
        for k, r in trial.items():
            assert (
                int(r["passes"]) == 64
                and float(r["contrast"]) == 0.70
                and int(r["marker"]) == 14
            )
            assert int(r["offset_nm"]) == 25 and r["drift"] == "moving"
            assert abs(float(r["displacement_nm"])) <= 10
            assert (
                displacements.setdefault(k, r["displacement_nm"])
                == r["displacement_nm"]
            )
            assert [float(r[x]) for x in ["power", "duration_ns", "placement_nm"]] == (
                [0.01, 0.01, 3] if noise == "usual" else [0.0125, 0.0125, 3.75]
            )
            assert int(r["clips"]) == int(r["wrong"]) == 0
            assert int(r["slips"]) >= 0
            assert (
                0
                <= int(r["first"])
                <= int(r["recovered"])
                == 9 - len(gaps(r["missing"]))
                <= int(r["packets"])
                == 9
            )
            assert 0 <= int(r["raw_errors"]) <= int(r["bits"]) == 6120 * 9
    for condition, trial in repeat.items():
        for k, r in trial.items():
            m = gaps(r["miss64"])
            if condition in sweep:
                assert m == gaps(sweep[condition][k]["missing"])
            n = 64
            for tries in (128, 192, 256):
                if m:
                    n += 64
                new = gaps(r[f"miss{tries}"])
                assert new <= m
                m = new
            assert n == int(r["total_passes"])
    for cond in sorted(COARSE | EXTRA, key=lambda k: (k[0] != "usual", -k[1])):
        rec = sweep.get(cond)
        extra = repeat.get(cond)
        level, nm = cond
        ideal, circ, reserve = geometry(nm)
        detail = [
            sum(
                9 - len(gaps(rec[l, j]["missing"] if rec else extra[l, j]["miss64"]))
                for j in range(3)
            )
            for l in range(4)
        ]
        total = sum(detail)
        row = dict(
            noise=level,
            pitch_nm=nm,
            area_GB=ideal,
            band_GB=circ,
            reserve_GB=reserve,
            payload_needed_for_500_over_bands=round(625 * 500 / circ, 5),
            no_inner_repair_limit_GB=round(753 * circ / 625, 9),
            tested_packets=TOTAL,
            exact64=total,
            layer0=detail[0],
            layer1=detail[1],
            layer2=detail[2],
            layer3=detail[3],
            user_bytes64=sum(a * b for a, b in zip(detail, WIDTH, strict=True)),
            raw_error_pct=round(
                100 * sum(int(r["raw_errors"]) for r in rec.values()) / (TOTAL * 6120),
                4,
            )
            if rec
            else "",
            slips=sum(int(r["slips"]) for r in rec.values()) if rec else "",
        )
        for n in (128, 192, 256):
            row[f"exact_up_to_{n}"] = (
                TOTAL - sum(len(gaps(r[f"miss{n}"])) for r in extra.values())
                if extra
                else ""
            )
        row["user_bytes_up_to_256"] = (
            sum(WIDTH[l] * (9 - len(gaps(r["miss256"]))) for (l, j), r in extra.items())
            if extra
            else ""
        )
        row["total_strip_passes"] = (
            sum(int(r["total_passes"]) for r in extra.values()) if extra else ""
        )
        yield row


if __name__ == "__main__":
    rows = list(summary())
    if sys.argv[1:] == ["build"]:
        with (HERE / "summary.csv").open("w") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    assert read("summary.csv") == [{k: str(v) for k, v in row.items()} for row in rows]
    assert geometry(155) == [400.217355, 400.0023, 395.995905]
    print(
        "Pitch sweep verified: 72 initial strips, 60 repeat-study strips, 24 identical erasure masks on shared 64-pass readings."
    )
