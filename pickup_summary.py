"""Calculate per-layer timing and tabulate the physical-interface sensitivity runs."""

import csv
import json
from pathlib import Path
from pickup_trial import PITCH, RATE, OUT

ROOT = Path(__file__).resolve().parent


def timing():
    for j, nm in enumerate(PITCH):
        yield dict(
            layer=j,
            spacing_nm=nm,
            interval_ns=round(nm / RATE, 3),
            MillionSitesPerSecond=round(1000 * RATE / nm, 3),
            DetectorMegabytesPerSecond=round(4000 * RATE / nm, 3),
        )


def cases():
    for key in ("read", "grid", "relative", "passes", "fresh"):
        data = json.loads((OUT / (key + ".json")).read_text())
        for r in data:
            for method, v in r["cases"].items():
                assert v["total"] == sum(v["rejected"])
                assert v["accepted_wrong"] == 0
                assert v["exact"] == (v["total"] <= 16)
                assert tuple(r["positions_nm"]) == PITCH
                yield dict(
                    study=key,
                    seed=r["seed"],
                    mode=method,
                    laser_bits=r["command_bits"] or "continuous",
                    distinct_commands="/".join(str(m["distinct"]) for m in r["layers"]),
                    relative_calibration=r["relative_calibration"],
                    write_power_sd_pct=100 * r["noise"],
                    added_pass_sd_nm=r.get("registration_nm"),
                    L0=v["rejected"][0],
                    L1=v["rejected"][1],
                    L2=v["rejected"][2],
                    L3=v["rejected"][3],
                    rejected=v["total"],
                    exact_file=v["exact"],
                    clipped_samples=v["clips"],
                )


def save(path, rows):
    with path.open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    trials = list(cases())
    save(OUT / "hardware.csv", list(timing()))
    save(OUT / "summary.csv", trials)
    print(len(trials), "comparisons including paired reads and retries")
    for offset in (0, 1, 3):
        for variation in (0.5, 1):
            rs = [
                v
                for v in trials
                if v["added_pass_sd_nm"] == offset
                and v["write_power_sd_pct"] == variation
                and v["mode"] == "training_retry"
            ]
            if rs:
                print(
                    offset,
                    "nm",
                    variation,
                    "%",
                    sum(v["exact_file"] for v in rs),
                    "of",
                    len(rs),
                    "verified. Rejects",
                    [v["rejected"] for v in rs],
                )
