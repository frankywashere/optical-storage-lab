"""Read experiment CSVs and independently verify payload geometry, timing and counts."""

from pathlib import Path
from collections import defaultdict
import csv, math, sys

HERE = Path(__file__).resolve().parent


def read(stage):
    with (HERE / (stage + ".csv")).open() as f:
        return list(csv.DictReader(f))


def choose():
    rows = read("screen")
    assert len(rows) == 48
    options = []
    for marker in set(r["pattern"] for r in rows):
        obs = [r for r in rows if r["pattern"] == marker]
        assert len(obs) == 8
        if all(
            int(r["slips"]) == int(r["wrong"]) == int(r["clips"]) == 0
            and float(r["worst_nm"]) < 0.3 * int(r["pitch"])
            and int(r["joint"]) == int(r["packets"])
            for r in obs
        ):
            options.append(marker[1:])
    return min(options, key=len)


def summary(stage):
    markers = defaultdict(list)
    for row in read(stage):
        m = row["pattern"][1:]
        assert len(m) == int(row["length"]) and set(m) == {"0", "1"}
        if stage != "screen":
            assert m == choose()
        case = row["case"]
        idx = int(row["layer"])
        if case == "nominal":
            mids = [140, 141, 152, 255]
            pitch = [155, 155, 160, 160][idx]
            width = 596
            looks = 32
        else:
            assert case == "stress"
            mids = [275, 269, 264, 256]
            pitch = 165
            width = 456
            looks = 16
        assert (
            int(row["mid"]) == mids[idx]
            and int(row["pitch"]) == pitch
            and int(row["bytes"]) == width
        )
        cols = 1530 + 4 * len(m) + 10
        assert cols == int(row["cols"])
        n = {"screen": 2, "fresh": 8, "full": 120, "stress": 120}[stage]
        offset = {
            "screen": 6110000,
            "full": 6120000,
            "fresh": 6130000,
            "stress": 6140000,
        }[stage]
        assert int(row["seed"]) == offset + 1000 * (case == "stress") + mids[idx]
        assert 0 <= int(row["slips"]) <= int(row["positions"])
        assert 0 <= float(row["rms_nm"]) <= float(row["worst_nm"])
        assert (int(row["slips"]) > 0) == (float(row["worst_nm"]) > 0.5 * pitch)
        assert 0 <= int(row["raw_bits_wrong"]) <= n * 9 * 6120
        assert int(row["positions"]) == looks * 12 * (n + 5) * 4
        assert int(row["packets"]) == n * 9
        assert int(row["wrong"]) == int(row["clips"]) == 0
        assert 0 <= int(row["first"]) <= int(row["joint"]) <= n * 9
        losses = [int(k) for k in row["losses"].split()]
        assert len(losses) == 9 and all(0 <= k <= n for k in losses)
        assert sum(losses) == n * 9 - int(row["joint"])
        assert int(row["groups"]) == (sum(k <= 2 for k in losses) if n == 120 else -1)
        gb = (
            math.floor(
                math.pi * (58**2 - 24**2) * 1e12 / (cols * 12 * 160 * pitch * 127)
            )
            * 118
            * 9
            * width
            * 4
            / 1e9
        )
        assert math.isclose(gb, float(row["gb_equiv"]), rel_tol=1e-12)
        markers[m, case].append(row)
    assert len(markers) == dict(screen=12, fresh=2, full=1, stress=1)[stage]
    for (m, case), rows in markers.items():
        assert sorted(int(r["layer"]) for r in rows) == [0, 1, 2, 3]

        def count(k):
            return sum(int(r[k]) for r in rows)

        def high(k):
            return max(float(r[k]) for r in rows)

        g = count("groups")
        yield dict(
            trial=stage,
            case=case,
            marker="b" + m,
            length=len(m),
            projected_gb=sum(float(r["gb_equiv"]) for r in rows) / 4,
            anchors=count("positions"),
            slips=count("slips"),
            max_layer_rms_nm=high("rms_nm"),
            worst_nm=high("worst_nm"),
            packets=count("packets"),
            raw_ber=count("raw_bits_wrong") / (count("packets") * 6120),
            first=count("first"),
            joint=count("joint"),
            completed=g if g >= 0 else "",
            user_bytes=g * 118 * int(rows[0]["bytes"]) if g >= 0 else "",
        )


if __name__ == "__main__":
    if "--choose" in sys.argv:
        print(choose())
    else:
        rows = [a for stage in ("screen", "full", "fresh") for a in summary(stage)]
        with (HERE.parent / "adaptive_next" / "results" / "split.csv").open() as f:
            prev = list(csv.DictReader(f))
        assert len(prev) == 4
        baseline = sum(float(row["gb_equiv"]) for row in prev) / 4
        assert math.isclose(rows[0]["projected_gb"], baseline, rel_tol=1e-12)
        assert (
            len({r["seed"] for r in read("screen") + read("fresh") + read("full")})
            == 20
        )
        assert set(x["seed"] for x in prev).isdisjoint(x["seed"] for x in read("full"))
        with (HERE / "summary.csv").open("w") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("All checks passed. Selected", choose())
