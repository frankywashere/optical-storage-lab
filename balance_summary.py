"""Summarize the simulated trials, validating the projected throughput and size."""

from collections import defaultdict
import csv
import json
from balance_study import OUT, metric


def summarize():
    results = []
    for name in "screen edge holdout confirm films fine outlier slower stress power weaker margin broad".split():
        groups = defaultdict(list)
        for r in json.loads((OUT / f"{name}.json").read_text()):
            cost = metric(r["pitch"], r["budget"], r["speed"])
            assert all(abs(r[k] - v) < 1e-8 for k, v in cost.items())
            key = (
                name,
                r["mode"],
                r["pitch"],
                r["budget"],
                r["noise"],
                r["speed"],
                r["gb"],
                r["mbps"],
                r["msps"],
            )
            for t in r["trials"]:
                assert (t["method"] != "failed") == (t["ok"] or t["wrong"])
                groups[key].append(t)
        for key, ts in groups.items():
            results.append(
                (
                    *key,
                    len(ts),
                    *(sum(t[k] for t in ts) for k in ("ok", "wrong", "raw")),
                    sum(t["local_errors"] for t in ts) / (2040 * len(ts)),
                )
            )
    with open(OUT / "summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "experiment format pitch_nm file_bytes rms_power_fraction metres_per_second ideal_GB ideal_MBps MSamples_per_s trials exact wrong_accepted raw_exact local_shade_error_fraction".split()
        )
        writer.writerows(results)
    print(
        "Trials, exact recoveries, incorrect files accepted",
        *(sum(row[i] for row in results) for i in (9, 10, 11)),
    )


if __name__ == "__main__":
    summarize()
