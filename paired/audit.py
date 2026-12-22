"""Audit the measured recovery fractions, capacity math and transfer checks."""

import csv, math
from collections import defaultdict
import numpy as np
from thermal import OUT, MAP
from replay import check as replay_check

counts = dict(
    scout=126,
    palette=324,
    screen=252,
    full=771,
    upper=257,
    compare=216,
    target=126,
    stress=144,
    control=72,
    hold=24,
    challenge=192,
    robust=514,
    gain=96,
)


def summary():
    rows = []
    for name, expected in counts.items():
        with (OUT / (name + ".csv")).open() as f:
            trials = list(csv.DictReader(f))
        assert len(trials) == expected, (name, expected, len(trials))
        group = defaultdict(list)
        for r in trials:
            mid = int(r["mid"])
            bits = int(r["bits"])
            assert int(r["layer"]) == MAP[mid]["layer"]
            p = np.fromstring(r["powers"], sep=" ")
            assert len(p) == 2**bits and p[0] == 0.0 and np.all(np.diff(p) > 0)
            assert int(r["wrong"]) == 0 and 0 <= int(r["exact"]) <= int(r["files"])
            assert math.isclose(
                (float(r["even"]) + float(r["odd"])) / 2,
                float(r["ber"]),
                abs_tol=1.0e-12,
            )
            bytes_ = int(r["size"])
            assert bytes_ + 8 < 2040 * bits / 8
            pitch = int(r["pitch"])
            tracks = int(r["tracks"])
            extra = int(r.get("extra", 0))
            area = math.pi * (58**2 - 24**2) * 1e12
            groups = math.floor(area / (320 / tracks * pitch * 2040 * (125 + extra)))
            gb = groups * 4 * 120 * bytes_ / 1e9
            assert math.isclose(gb, float(r["gb"]), abs_tol=1.0e-9)
            if name in ["scout", "palette"]:
                continue
            flags = []
            for k, default in dict(
                rule="tuned",
                stagger="True",
                noise="base",
                relief="0.0",
                radial="0.0",
                drift="0.0",
                adc="0",
                strip="1.0",
                phasewalk="0.0",
            ).items():
                if r.get(k, default) != default:
                    flags.append(k + "=" + r[k])
            gain = float(r.get("true_gain", r["land"]))
            if name == "gain":
                assert abs(float(r["command"]) * gain - float(r["land"])) < 1.0e-8
                assert extra in (0, 2)
            group[
                (
                    gb,
                    pitch,
                    bytes_,
                    bits,
                    tracks,
                    int(r["looks"]),
                    gain,
                    extra,
                    ",".join(flags) or "base",
                )
            ].append(r)
        for (gb, pitch, size, bits, tracks, looks, gain, extra, case), tr in sorted(
            group.items()
        ):
            assert len({x["mid"] for x in tr}) == len(tr)
            assert len({x["seed"] for x in tr}) == len(tr)
            assert {x["layer"] for x in tr} == set("0123")
            if name in ("full", "upper", "robust"):
                assert set(int(x["mid"]) for x in tr) == set(MAP)

            def total(key):
                return sum(int(r[key]) for r in tr)

            def avg(key):
                return np.mean([float(r[key]) for r in tr])

            rows.append(
                dict(
                    trial=name,
                    GB=gb,
                    spacing_nm=pitch,
                    payload_bytes=size,
                    levels=2**bits,
                    rows_per_groove=tracks,
                    scans=looks,
                    land=gain,
                    extra_calibration=extra,
                    case=case,
                    models=len(tr),
                    passing_models=sum(x["files"] == x["exact"] for x in tr),
                    files=total("files"),
                    exact=total("exact"),
                    tested_bytes=size * total("files"),
                    raw_bit_error=avg("ber"),
                    even_error=avg("even"),
                    odd_error=avg("odd"),
                    wrong=total("wrong"),
                    clips=total("clips"),
                    maximum_peak=max(
                        float(x.get("command_peak", x["peak"])) for x in tr
                    ),
                )
            )
    with (OUT / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        "Rows verified",
        sum(counts.values()),
        "tested formats and conditions summarized",
        len(rows),
    )
    print(
        "Lookup clips",
        sum(r["clips"] for r in rows),
        "undetected corrupt files",
        sum(r["wrong"] for r in rows),
    )
    for r in rows:
        if r["trial"] in ("full", "upper", "hold", "robust", "gain"):
            print(
                r["trial"],
                round(r["GB"], 2),
                r["land"],
                r["case"],
                r["exact"],
                r["files"],
            )


if __name__ == "__main__":
    summary()
    replay_check()
