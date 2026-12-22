"""Recalculate projections, validate controls and check near-threshold sensitivity."""

import csv, json, math
from sweep import OUT, STEP, calibrate, measure, norm


def check_rows():
    records = []
    groups = [
        "screen",
        "confirm",
        "regular",
        "margin",
        "freq",
        "robust",
        "fast",
        "bright",
        "limit",
    ]
    for group in groups:
        data = json.loads((OUT / f"{group}.json").read_text())
        for r in data:
            n = r["trials"]
            cases = r["cases"]
            assert n == len(cases) and len({c["seed"] for c in cases}) == n
            bits = int(math.log2(len(r["schedule"])))
            assert all(c["exact"] == (c["files"] == bits) for c in cases)
            assert sum(c["exact"] for c in cases) == r["ok"]
            assert sum(c["bit_errors"] for c in cases) == round(
                r["raw_ber"] * 2040 * bits * n
            )
            assert sum(c["short_wrong"] for c in cases) == r["short_wrong"]
            assert sum(c["short"] for c in cases) == r["short_total"]
            assert len(r["schedule"]) == 2**bits
            assert (
                abs(min(s["length"] for s in r["schedule"]) - r["short_length"]) < 1e-6
            )
            ticks = 6 if type(r["spec"][0]) == str else r["spec"][0]
            assert all(
                0 <= s["start"] <= ticks * 16 - s["steps"] for s in r["schedule"]
            )
            groups_per_layer = math.floor(
                math.pi * (58000**2 - 24000**2) / 0.32 / 0.05826 / ticks / 2104
            )
            bytes_per_group = bits * (255 - r["checks"] - 12)
            assert r["bytes"] == n * bytes_per_group
            assert abs(4 * groups_per_layer * bytes_per_group / 1e9 - r["gb"]) < 1e-10
            records.append(
                dict(
                    test=group,
                    **{
                        k: v
                        for k, v in r.items()
                        if k not in ("cases", "schedule", "noise")
                    },
                    longest=max(s["length"] for s in r["schedule"]),
                    power_min=min(s["power"] for s in r["schedule"]),
                    power_max=max(s["power"] for s in r["schedule"]),
                )
            )
    with (OUT / "rates.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(
        "Validated",
        len(records),
        "settings and",
        sum(r["trials"] for r in records),
        "batches with repeated seeds across settings.",
    )


def check_threshold():
    out = []
    for d in [2, 6, 9]:
        for fine in (1, 4, 8):
            p = calibrate(d, 54, fine)
            t = calibrate(d, 0, fine)
            v = measure(d, calibrate(d, 54, 1), fine)[0]
            out.append(
                dict(
                    duration_ns=STEP * d,
                    steps_per_tick=fine * 32,
                    nominal_length_nm=54,
                    recalibrated_power=p,
                    nominal_power_length_nm=v,
                    drop_1pct=norm.cdf((t / p - 1) / 0.01),
                    drop_2pct=norm.cdf((t / p - 1) / 0.02),
                )
            )
    with (OUT / "sensitivity.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("Calculated", len(out), "time-step checks.")


if __name__ == "__main__":
    check_threshold()
    check_rows()
