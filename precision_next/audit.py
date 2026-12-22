"""Count checked payload packets from the two matched trials."""

import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def load(stem):
    with (HERE / f"{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def check(stage, n, prefix):
    base = load(stage)
    extra = {mode: load(f"{stage}_{mode}") for mode in ["control", "retry", "long"]}
    assert len(base) == n * 4 and all(len(v) == len(base) for v in extra.values())
    summary = []
    for pos, r in enumerate(base):
        layer, j = divmod(pos, n)
        mid = [140, 141, 152, 255][layer]
        assert (int(r["layer"]), int(r["strip"]), int(r["mid"]), int(r["seed"])) == (
            layer,
            j,
            mid,
            prefix + mid,
        )
        assert (
            int(r["width"]) == [632, 636, 616, 616][layer] and int(r["run_slips"]) == 0
        )
        assert -15 <= int(r["shift"]) <= 15
        missing = r["gaps"].replace("-", "")
        assert missing == "".join(sorted(set(missing))) and set(missing) <= set(
            "012345678"
        )
        assert int(r["base"]) == 9 - len(missing)
        for mode, rows in extra.items():
            row = rows[pos]
            assert all(row[k] == v for k, v in r.items())
            assert (
                int(row["wrong"]) == 0 and int(r["base"]) <= int(row["improved"]) <= 9
            )
            maximum = 7 if mode == "retry" else 15
            assert 0 <= int(row["attempts"]) <= maximum
            if int(row["improved"]) < 9:
                assert int(row["attempts"]) == maximum
            if int(r["base"]) == 9:
                assert int(row["attempts"]) == 0
        assert int(extra["retry"][pos]["improved"]) <= int(
            extra["long"][pos]["improved"]
        )
    for layer in [0, 1, 2, 3, "all"]:
        where = [
            i for i, r in enumerate(base) if layer == "all" or int(r["layer"]) == layer
        ]
        values = {
            mode: sum(int(rows[i]["improved"]) for i in where)
            for mode, rows in extra.items()
        }
        summary.append(
            dict(
                stage=stage,
                layer=layer,
                packets=len(where) * 9,
                baseline=sum(int(base[i]["base"]) for i in where),
                narrow15=values["control"],
                wide7=values["retry"],
                wide15=values["long"],
                wide15_bytes=sum(
                    int(base[i]["width"]) * int(extra["long"][i]["improved"])
                    for i in where
                ),
            )
        )
    return summary


if __name__ == "__main__":
    summary = check("pilot", 2, 5810000) + check("fresh", 4, 5820000)
    misses = [
        (stage, row)
        for stage in ("pilot", "fresh")
        for row in load(stage + "_long")
        if int(row["improved"]) < 9
    ]
    for (stage, row), result in zip(misses, load("shifts"), strict=True):
        assert stage == result["stage"]
        assert all(
            row[k] == result[k] for k in ["layer", "strip", "seed", "shift", "wrong"]
        )
        assert all(
            row["improved"] == result[k]
            for k in ["centre", "minus2", "plus2", "minus4", "plus4"]
        )
    assert len(misses) == 5
    if sys.argv[1:] == ["save"]:
        with (HERE / "summary.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=summary[0])
            w.writeheader()
            w.writerows(summary)
    assert [{k: str(v) for k, v in row.items()} for row in summary] == load("summary")
    assert (HERE / "reference.bin").stat().st_size == 9 * 632
    print("24 strips, 216 packets checked for the baseline and three matched retries.")
