"""Recount matched simulated strips and bit errors using only the standard library."""

import math, csv, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
IDS = (140, 141, 152, 255)
W = (688, 676, 688, 688)
SETTINGS = {
    "base": (2.0, 0.70, 1.18),
    "steep": (2.0, 0.70, 1.35),
    "raise": (2.0, 0.86, 1.35),
    "top": (2.0, 0.90, 1.50),
    "short": (1.55, 0.70, 1.18),
    "long": (2.60, 0.70, 1.18),
}


def file(name):
    with (HERE / f"{name}.csv").open() as fp:
        return list(csv.DictReader(fp))


def summarize():
    trials = defaultdict(dict)
    for stage in ("screen", "check"):
        seed = 11130000 if stage == "screen" else 17470000
        layers = (0, 2) if stage == "screen" else (1, 3)
        for r in file(stage):
            L = int(r["L"])
            j = int(r["j"])
            assert L in layers and j in (0, 1)
            assert (
                int(r["mid"]) == IDS[L]
                and int(r["seed"]) == seed + IDS[L]
                and int(r["width"]) == W[L]
            )
            assert (
                -15 <= int(r["shift"]) <= 15
                and math.isfinite(float(r["gmi"]))
                and float(r["gmi"]) <= 1.0
            )
            assert int(r["slips"]) >= 0
            key = r["name"]
            if stage == "screen":
                assert (float(r["ns"]), float(r["cap"]), float(r["gamma"])) == SETTINGS[
                    key
                ]
            else:
                assert int(r["bits"]) == 9 * W[L] * 8
                assert int(r["bad"]) == 0
                assert len(r["mask"]) == 9 and set(r["mask"]) <= {"0", "1"}
                assert r["mask"].count("1") == int(r["correct"])
                assert 0 <= int(r["errors"]) <= (9 - int(r["correct"])) * W[L] * 8
            assert (L, j) not in trials[stage, key]
            trials[stage, key][L, j] = r
    assert {k for s, k in trials if s == "screen"} == set(SETTINGS)

    def mean(stage, k):
        return sum(float(r["gmi"]) for r in trials[stage, k].values()) / len(
            trials[stage, k]
        )

    choice = max([k for k in SETTINGS if k != "base"], key=lambda k: mean("screen", k))
    assert {k for s, k in trials if s == "check"} == {"base", choice}
    for (stage, name), group in trials.items():
        check = stage == "check"
        layers = (1, 3) if check else (0, 2)
        assert set(group) == {(L, j) for L in layers for j in (0, 1)}
        for L in layers:
            assert group[L, 0]["slips"] == group[L, 1]["slips"]
        deltas = [
            float(r["gmi"]) - float(trials[stage, "base"][index]["gmi"])
            for index, r in group.items()
        ]

        def tot(k):
            return sum(int(row[k]) for row in group.values())

        out = [
            stage,
            name,
            *SETTINGS[name],
            len(group),
            f"{mean(stage, name):.8f}",
            f"{sum(deltas) / len(deltas):.8f}",
            sum(v > 0 for v in deltas),
            sum(int(v["slips"]) for (L, j), v in group.items() if j == 0),
        ]
        if check:
            out.extend(
                [
                    tot("correct"),
                    len(group) * 9,
                    tot("errors"),
                    tot("bits"),
                    f"{tot('errors') / tot('bits'):.8f}",
                ]
            )
        else:
            out.extend([""] * 5)
        yield out


def main():
    sets = (
        sum(
            math.floor(math.tau * r / (143 * 1596))
            for r in range(24000000, 58000000 - 1920 + 1, 1920)
        )
        // 367
    )
    cap = sets * sum(W) * 18 * 177 / 1e9
    assert sets == 54436 and cap == 475.20668304
    rows = [
        [
            "stage",
            "name",
            "ns",
            "cap",
            "gamma",
            "strips",
            "bit_score",
            "lift",
            "improved_strips",
            "slips",
            "exact",
            "total",
            "residual_errors",
            "bits",
            "residual_ber",
        ],
        *summarize(),
    ]
    if sys.argv[1:] == ["write"]:
        with (HERE / "summary.csv").open("w") as fp:
            csv.writer(fp).writerows(rows)
    with (HERE / "summary.csv").open() as fp:
        assert list(csv.reader(fp)) == [list(map(str, r)) for r in rows]
    print(
        "Settings, matched seeds, selection, packet counts, residual errors and",
        cap,
        "GB geometry verified.",
    )


if __name__ == "__main__":
    main()
